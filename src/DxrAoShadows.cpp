#include "DxrAoShadows.hpp"

#include "Dx12Context.hpp"

#include <d3dx12.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

using Microsoft::WRL::ComPtr;

constexpr uint32_t kContactShadowFlagSunMaskEarlyOut = 1u << 0u;
constexpr uint32_t kRtaoFlagHistoryValid = 1u << 0u;
constexpr uint32_t kRtaoFlagEnableTemporal = 1u << 1u;

struct DxrContactShadowRootConstants {
    uint32_t sceneCbvIndex;
    uint32_t eternaPolyCbvIndex;
    uint32_t tlasSrvIndex;
    uint32_t depthSrvIndex;
    uint32_t gbufCSrvIndex;
    uint32_t sunShadowMaskSrvIndex;
    uint32_t outputUavIndex;
    uint32_t rayMaxDistanceBits;
    uint32_t normalBiasBits;
    uint32_t rayOriginBiasBits;
    uint32_t flags;
    uint32_t reserved[5];
};
static_assert(sizeof(DxrContactShadowRootConstants) == 16u * sizeof(uint32_t), "Must match 16 DWORD root signature.");

struct DxrRtaoRootConstants {
    uint32_t sceneCbvIndex;
    uint32_t eternaPolyCbvIndex;
    uint32_t tlasSrvIndex;
    uint32_t depthSrvIndex;
    uint32_t gbufCSrvIndex;
    uint32_t inputSrvIndex;
    uint32_t historySrvIndex;
    uint32_t outputUavIndex;
    uint32_t frameIndex;
    uint32_t sampleCount;
    uint32_t radiusBits;
    uint32_t normalBiasBits;
    uint32_t stepWidth;
    uint32_t temporalAlphaBits;
    uint32_t flags;
    uint32_t reserved;
};
static_assert(sizeof(DxrRtaoRootConstants) == 16u * sizeof(uint32_t), "Must match 16 DWORD root signature.");

uint64_t AlignUp(uint64_t value, uint64_t alignment) noexcept {
    return (value + alignment - 1u) & ~(alignment - 1u);
}

std::filesystem::path GetExecutableDir() {
    std::wstring pathBuffer(MAX_PATH, L'\0');
    for (;;) {
        const DWORD length = GetModuleFileNameW(nullptr, pathBuffer.data(), static_cast<DWORD>(pathBuffer.size()));
        if (length == 0) {
            return {};
        }
        if (length < pathBuffer.size() - 1) {
            pathBuffer.resize(length);
            return std::filesystem::path(pathBuffer).parent_path();
        }
        pathBuffer.resize(pathBuffer.size() * 2);
    }
}

bool ReadShaderBytecode(const std::filesystem::path& filePath, std::vector<uint8_t>& outBytes) {
    std::ifstream file(filePath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::fprintf(stderr, "[DXR ERROR] Failed to open shader binary: %s\n", filePath.string().c_str());
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size <= 0) {
        std::fprintf(stderr, "[DXR ERROR] Shader binary is empty: %s\n", filePath.string().c_str());
        return false;
    }
    outBytes.resize(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(outBytes.data()), size)) {
        std::fprintf(stderr, "[DXR ERROR] Failed to read shader binary: %s\n", filePath.string().c_str());
        return false;
    }
    return true;
}

bool CreateComputePso(
    Dx12Context& dx12,
    const wchar_t* filename,
    const wchar_t* debugName,
    ComPtr<ID3D12PipelineState>& outPso) {
    const std::filesystem::path exeDir = GetExecutableDir();
    if (exeDir.empty()) {
        return false;
    }

    std::vector<uint8_t> bytecode;
    if (!ReadShaderBytecode(exeDir / L"shaders" / filename, bytecode)) {
        return false;
    }

    struct alignas(void*) ComputeStream {
        CD3DX12_PIPELINE_STATE_STREAM_ROOT_SIGNATURE pRootSignature;
        CD3DX12_PIPELINE_STATE_STREAM_CS CS;
    } stream{
        .pRootSignature = dx12.GetUniversalRootSignature(),
        .CS = D3D12_SHADER_BYTECODE{ bytecode.data(), bytecode.size() },
    };

    const D3D12_PIPELINE_STATE_STREAM_DESC desc{
        .SizeInBytes = sizeof(stream),
        .pPipelineStateSubobjectStream = &stream,
    };

    const HRESULT hr = dx12.GetDevice()->CreatePipelineState(&desc, IID_PPV_ARGS(&outPso));
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DXR ERROR] CreatePipelineState(%ls) failed (0x%08lX)\n", debugName, static_cast<unsigned long>(hr));
        return false;
    }
    outPso->SetName(debugName);
    return true;
}

void WriteInstanceTransform3x4(const DirectX::XMFLOAT4X4& m, float (&dst)[3][4]) noexcept {
    // Row-major DirectXMath matrix -> row-major 3x4 affine transform for D3D12_RAYTRACING_INSTANCE_DESC
    // Transpose because DirectXMath stores row vectors (v * M), while DXR expects column-vector mul (M * v).
    dst[0][0] = m._11; dst[0][1] = m._21; dst[0][2] = m._31; dst[0][3] = m._41;
    dst[1][0] = m._12; dst[1][1] = m._22; dst[1][2] = m._32; dst[1][3] = m._42;
    dst[2][0] = m._13; dst[2][1] = m._23; dst[2][2] = m._33; dst[2][3] = m._43;
}

} // namespace

DxrAoShadows::~DxrAoShadows() {
    m_contactShadowPso.Reset();
    m_rtaoTracePso.Reset();
    m_rtaoDenoisePso.Reset();
    m_mergedPositionsBuffer.allocation.Reset();
    m_mergedIndicesBuffer.allocation.Reset();
    m_blasMetaBuffer.allocation.Reset();
    m_instanceMetaBuffer.allocation.Reset();
    m_blasBuffers.clear();
    m_tlasBuffer.allocation.Reset();
    m_instanceDescBuffer.allocation.Reset();
    m_contactShadowTex.allocation.Reset();
    m_rtaoRawTex.allocation.Reset();
    for (auto& h : m_rtaoHistoryTex) {
        h.allocation.Reset();
    }
}

bool DxrAoShadows::IsSupported(ID3D12Device16* device) noexcept {
    if (!device) {
        return false;
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS5 options5{};
    const HRESULT hr = device->CheckFeatureSupport1(
        D3D12_FEATURE_D3D12_OPTIONS5,
        &options5,
        sizeof(options5),
        D3D12_SDK_VERSION);
    return SUCCEEDED(hr) && options5.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1;
}

bool DxrAoShadows::Initialize(Dx12Context& dx12, uint32_t width, uint32_t height) {
    Shutdown(dx12);

    m_supported = IsSupported(dx12.GetDevice());
    if (!m_supported) {
        // Graceful fallback: no RT resources allocated, no errors logged.
        return true;
    }

    if (!CreatePipelines(dx12)) {
        Shutdown(dx12);
        return false;
    }

    if (!CreateScreenResources(dx12, width, height)) {
        Shutdown(dx12);
        return false;
    }

    m_initialized = true;
    return true;
}

void DxrAoShadows::Shutdown(Dx12Context& dx12) {
    ReleaseAccelerationStructures(dx12);
    ReleaseScreenResources(dx12);
    m_contactShadowPso.Reset();
    m_rtaoTracePso.Reset();
    m_rtaoDenoisePso.Reset();
    m_supported = false;
    m_initialized = false;
}

bool DxrAoShadows::Resize(Dx12Context& dx12, uint32_t width, uint32_t height) {
    if (!m_supported || !m_initialized) {
        return true;
    }
    if (width == 0u || height == 0u) {
        return true;
    }
    if (width == m_width && height == m_height) {
        return true;
    }
    ReleaseScreenResources(dx12);
    return CreateScreenResources(dx12, width, height);
}

bool DxrAoShadows::CreatePipelines(Dx12Context& dx12) {
    if (!CreateComputePso(dx12, L"dxr_contact_shadows.dxil", L"DxrContactShadowCS", m_contactShadowPso)) {
        return false;
    }
    if (!CreateComputePso(dx12, L"dxr_rtao_trace.dxil", L"DxrRtaoTraceCS", m_rtaoTracePso)) {
        return false;
    }
    if (!CreateComputePso(dx12, L"dxr_rtao_denoise.dxil", L"DxrRtaoDenoiseCS", m_rtaoDenoisePso)) {
        return false;
    }
    return true;
}

bool DxrAoShadows::CreateDefaultBuffer(
    Dx12Context& dx12,
    uint64_t sizeBytes,
    D3D12_RESOURCE_FLAGS flags,
    D3D12_BARRIER_LAYOUT initialLayout,
    const wchar_t* debugName,
    GpuBuffer& outBuffer) {
    outBuffer = {};
    if (sizeBytes == 0u) {
        return true;
    }

    const D3D12_RESOURCE_DESC1 desc = CD3DX12_RESOURCE_DESC1::Buffer(sizeBytes, flags);
    D3D12MA::ALLOCATION_DESC allocDesc{};
    allocDesc.HeapType = D3D12_HEAP_TYPE_DEFAULT;

    const HRESULT hr = dx12.GetAllocator()->CreateResource3(
        &allocDesc,
        &desc,
        initialLayout,
        nullptr,
        0,
        nullptr,
        outBuffer.allocation.ReleaseAndGetAddressOf(),
        IID_NULL,
        nullptr);
    if (FAILED(hr) || !outBuffer.allocation) {
        std::fprintf(stderr, "[DXR ERROR] CreateResource3(%ls) failed (0x%08lX)\n", debugName, static_cast<unsigned long>(hr));
        return false;
    }

    outBuffer.allocation->GetResource()->SetName(debugName);
    outBuffer.sizeBytes = sizeBytes;
    return true;
}

bool DxrAoShadows::CreateUploadBuffer(
    Dx12Context& dx12,
    uint64_t sizeBytes,
    const void* initialData,
    const wchar_t* debugName,
    GpuBuffer& outBuffer) {
    outBuffer = {};
    if (sizeBytes == 0u) {
        return true;
    }

    const D3D12_RESOURCE_DESC1 desc = CD3DX12_RESOURCE_DESC1::Buffer(sizeBytes, D3D12_RESOURCE_FLAG_NONE);
    D3D12MA::ALLOCATION_DESC allocDesc{};
    allocDesc.HeapType = D3D12_HEAP_TYPE_UPLOAD;

    const HRESULT hr = dx12.GetAllocator()->CreateResource3(
        &allocDesc,
        &desc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        outBuffer.allocation.ReleaseAndGetAddressOf(),
        IID_NULL,
        nullptr);
    if (FAILED(hr) || !outBuffer.allocation) {
        std::fprintf(stderr, "[DXR ERROR] CreateResource3 upload(%ls) failed (0x%08lX)\n", debugName, static_cast<unsigned long>(hr));
        return false;
    }

    ID3D12Resource* res = outBuffer.allocation->GetResource();
    res->SetName(debugName);

    if (initialData) {
        void* mapped = nullptr;
        const D3D12_RANGE readRange{ 0, 0 };
        if (FAILED(res->Map(0, &readRange, &mapped)) || !mapped) {
            std::fprintf(stderr, "[DXR ERROR] Failed to map upload buffer (%ls)\n", debugName);
            outBuffer.allocation.Reset();
            return false;
        }
        std::memcpy(mapped, initialData, static_cast<size_t>(sizeBytes));
        res->Unmap(0, nullptr);
    }

    outBuffer.sizeBytes = sizeBytes;
    return true;
}

bool DxrAoShadows::CreateR8UnormTexture(
    Dx12Context& dx12,
    uint32_t width,
    uint32_t height,
    const wchar_t* debugName,
    GpuTexture& outTex) {
    outTex = {};

    const D3D12_RESOURCE_DESC1 desc = CD3DX12_RESOURCE_DESC1::Tex2D(
        DXGI_FORMAT_R8_UNORM,
        width,
        height,
        1,
        1,
        1,
        0,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

    D3D12MA::ALLOCATION_DESC allocDesc{};
    allocDesc.HeapType = D3D12_HEAP_TYPE_DEFAULT;

    const HRESULT hr = dx12.GetAllocator()->CreateResource3(
        &allocDesc,
        &desc,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        nullptr,
        0,
        nullptr,
        outTex.allocation.ReleaseAndGetAddressOf(),
        IID_NULL,
        nullptr);
    if (FAILED(hr) || !outTex.allocation) {
        std::fprintf(stderr, "[DXR ERROR] CreateResource3(%ls) failed (0x%08lX)\n", debugName, static_cast<unsigned long>(hr));
        return false;
    }

    ID3D12Resource* res = outTex.allocation->GetResource();
    res->SetName(debugName);
    outTex.layout = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;

    outTex.srvIndex = dx12.AllocateBindlessSlot();
    outTex.uavIndex = dx12.AllocateBindlessSlot();
    if (outTex.srvIndex == Dx12Context::kInvalidDescriptorIndex ||
        outTex.uavIndex == Dx12Context::kInvalidDescriptorIndex) {
        if (outTex.srvIndex != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(outTex.srvIndex);
            outTex.srvIndex = UINT32_MAX;
        }
        if (outTex.uavIndex != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(outTex.uavIndex);
            outTex.uavIndex = UINT32_MAX;
        }
        outTex.allocation.Reset();
        return false;
    }

    D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{};
    srvDesc.Format = DXGI_FORMAT_R8_UNORM;
    srvDesc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srvDesc.Texture2D.MipLevels = 1;
    dx12.GetDevice()->CreateShaderResourceView(res, &srvDesc, dx12.GetBindlessCpuHandle(outTex.srvIndex));

    D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
    uavDesc.Format = DXGI_FORMAT_R8_UNORM;
    uavDesc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    dx12.GetDevice()->CreateUnorderedAccessView(res, nullptr, &uavDesc, dx12.GetBindlessCpuHandle(outTex.uavIndex));

    return true;
}

bool DxrAoShadows::CreateScreenResources(Dx12Context& dx12, uint32_t width, uint32_t height) {
    if (width == 0u || height == 0u) {
        return false;
    }
    if (!CreateR8UnormTexture(dx12, width, height, L"DXR Contact Shadows", m_contactShadowTex)) {
        return false;
    }
    if (!CreateR8UnormTexture(dx12, width, height, L"DXR RTAO Raw", m_rtaoRawTex)) {
        return false;
    }
    if (!CreateR8UnormTexture(dx12, width, height, L"DXR RTAO History 0", m_rtaoHistoryTex[0])) {
        return false;
    }
    if (!CreateR8UnormTexture(dx12, width, height, L"DXR RTAO History 1", m_rtaoHistoryTex[1])) {
        return false;
    }
    m_width = width;
    m_height = height;
    m_historyWriteIndex = 0u;
    m_historyValid = false;
    return true;
}

void DxrAoShadows::ReleaseScreenResources(Dx12Context& dx12) {
    auto releaseTex = [&dx12](GpuTexture& tex) {
        if (tex.srvIndex != UINT32_MAX) {
            dx12.FreeBindlessSlot(tex.srvIndex);
            tex.srvIndex = UINT32_MAX;
        }
        if (tex.uavIndex != UINT32_MAX) {
            dx12.FreeBindlessSlot(tex.uavIndex);
            tex.uavIndex = UINT32_MAX;
        }
        tex.allocation.Reset();
        tex.layout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    };

    releaseTex(m_contactShadowTex);
    releaseTex(m_rtaoRawTex);
    for (auto& h : m_rtaoHistoryTex) {
        releaseTex(h);
    }
    m_width = 0u;
    m_height = 0u;
    m_historyValid = false;
}

void DxrAoShadows::ReleaseAccelerationStructures(Dx12Context& dx12) {
    auto freeSlot = [&dx12](uint32_t& slot) {
        if (slot != UINT32_MAX) {
            dx12.FreeBindlessSlot(slot);
            slot = UINT32_MAX;
        }
    };
    freeSlot(m_tlasSrvIndex);
    freeSlot(m_mergedPositionsSrvIndex);
    freeSlot(m_mergedIndicesSrvIndex);
    freeSlot(m_blasMetaSrvIndex);
    freeSlot(m_instanceMetaSrvIndex);
    m_tlasBuffer.allocation.Reset();
    m_instanceDescBuffer.allocation.Reset();
    m_blasBuffers.clear();
    m_mergedPositionsBuffer.allocation.Reset();
    m_mergedIndicesBuffer.allocation.Reset();
    m_blasMetaBuffer.allocation.Reset();
    m_instanceMetaBuffer.allocation.Reset();
    m_hasAccelerationStructures = false;
}

bool DxrAoShadows::BuildAccelerationStructures(
    Dx12Context& dx12,
    const MeshletScene::CpuSceneData& cpuScene,
    uint32_t stressGridSize) {
    if (!m_supported || !m_initialized) {
        return true;
    }
    if (cpuScene.primitives.empty() || cpuScene.instances.empty()) {
        return true;
    }

    std::vector<DxrBlasGeometry> geometries;
    geometries.reserve(cpuScene.primitives.size());
    for (const auto& prim : cpuScene.primitives) {
        bool opaque = true;
        if (prim.defaultMaterialIndex < cpuScene.materials.size()) {
            const uint32_t matFlags = cpuScene.materials[prim.defaultMaterialIndex].flags;
            if ((matFlags & (kMaterialFlagAlphaMask | kMaterialFlagAlphaBlend)) != 0u) {
                opaque = false;
            }
        }
        geometries.push_back(DxrBlasGeometry{
            .positions = prim.positions,
            .indices = prim.indices,
            .opaque = opaque,
        });
    }

    const uint32_t grid = std::max(stressGridSize, 1u);
    std::vector<DxrTlasInstance> instances;
    instances.reserve(cpuScene.instances.size() * grid * grid);

    // Match simple grid spacing when stressGridSize > 1; for grid == 1 offset is zero.
    float spacing = 0.0f;
    if (grid > 1u) {
        DirectX::XMFLOAT3 minP{ 1e30f, 1e30f, 1e30f };
        DirectX::XMFLOAT3 maxP{ -1e30f, -1e30f, -1e30f };
        for (const auto& inst : cpuScene.instances) {
            if (inst.primitiveIndex >= cpuScene.primitives.size()) {
                continue;
            }
            const auto& prim = cpuScene.primitives[inst.primitiveIndex];
            const DirectX::XMMATRIX W = DirectX::XMLoadFloat4x4(&inst.worldMatrix);
            for (const auto& corner : {
                     prim.posOffset,
                     DirectX::XMFLOAT3{ prim.posOffset.x + prim.posScale.x, prim.posOffset.y + prim.posScale.y, prim.posOffset.z + prim.posScale.z } }) {
                DirectX::XMFLOAT3 wc{};
                DirectX::XMStoreFloat3(&wc, DirectX::XMVector3TransformCoord(DirectX::XMLoadFloat3(&corner), W));
                minP.x = std::min(minP.x, wc.x);
                minP.y = std::min(minP.y, wc.y);
                minP.z = std::min(minP.z, wc.z);
                maxP.x = std::max(maxP.x, wc.x);
                maxP.y = std::max(maxP.y, wc.y);
                maxP.z = std::max(maxP.z, wc.z);
            }
        }
        spacing = std::max(maxP.x - minP.x, maxP.z - minP.z) * 1.15f;
    }

    const float halfSpan = 0.5f * static_cast<float>(grid - 1u) * spacing;
    for (uint32_t gz = 0u; gz < grid; ++gz) {
        for (uint32_t gx = 0u; gx < grid; ++gx) {
            const float ox = static_cast<float>(gx) * spacing - halfSpan;
            const float oz = static_cast<float>(gz) * spacing - halfSpan;
            for (const auto& inst : cpuScene.instances) {
                if (inst.primitiveIndex >= cpuScene.primitives.size()) {
                    continue;
                }
                DirectX::XMFLOAT4X4 world = inst.worldMatrix;
                world._41 += ox;
                world._43 += oz;
                instances.push_back(DxrTlasInstance{
                    .blasIndex = inst.primitiveIndex,
                    .materialIndex = inst.materialIndex,
                    .worldMatrix = world,
                    .instanceMask = 0xFFu,
                    .flipWinding = inst.flipWinding,
                });
            }
        }
    }

    return BuildAccelerationStructures(dx12, geometries, instances);
}

bool DxrAoShadows::BuildAccelerationStructures(
    Dx12Context& dx12,
    std::span<const DxrBlasGeometry> geometries,
    std::span<const DxrTlasInstance> instances) {
    if (!m_supported || !m_initialized) {
        return true;
    }
    if (geometries.empty() || instances.empty()) {
        return true;
    }

    ReleaseAccelerationStructures(dx12);

    ID3D12Device16* device = dx12.GetDevice();
    ID3D12CommandQueue* queue = dx12.GetCommandQueue();

    ComPtr<ID3D12CommandAllocator> cmdAlloc;
    if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&cmdAlloc)))) {
        return false;
    }

    ComPtr<ID3D12GraphicsCommandList10> cmdList;
    if (FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, cmdAlloc.Get(), nullptr, IID_PPV_ARGS(&cmdList)))) {
        return false;
    }

    std::vector<GpuBuffer> uploadKeepAlive;
    std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> geomDescs(geometries.size());
    std::vector<D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS> blasInputs(geometries.size());
    std::vector<D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO> blasPrebuilds(geometries.size());
    m_blasBuffers.resize(geometries.size());

    // Merge all BLAS vertex positions and indices into single contiguous buffers (shared by BLAS build & inline DXR hit shading).
    std::vector<DirectX::XMFLOAT3> allPositions;
    std::vector<uint32_t> allIndices;
    std::vector<DxrBlasMeta> blasMeta(geometries.size());
    size_t totalVerts = 0;
    size_t totalIndices = 0;
    for (const auto& g : geometries) {
        totalVerts += g.positions.size();
        totalIndices += g.indices.size();
    }
    if (totalVerts == 0 || totalIndices == 0) {
        ReleaseAccelerationStructures(dx12);
        return true;
    }
    allPositions.reserve(totalVerts);
    allIndices.reserve(totalIndices);
    for (size_t i = 0; i < geometries.size(); ++i) {
        blasMeta[i].vertexOffset = static_cast<uint32_t>(allPositions.size());
        blasMeta[i].indexOffset = static_cast<uint32_t>(allIndices.size());
        allPositions.insert(allPositions.end(), geometries[i].positions.begin(), geometries[i].positions.end());
        allIndices.insert(allIndices.end(), geometries[i].indices.begin(), geometries[i].indices.end());
    }

    const uint64_t allVbBytes = allPositions.size() * sizeof(DirectX::XMFLOAT3);
    const uint64_t allIbBytes = allIndices.size() * sizeof(uint32_t);
    const uint64_t blasMetaBytes = blasMeta.size() * sizeof(DxrBlasMeta);

    GpuBuffer vbUpload, ibUpload, blasMetaUpload;
    if (!CreateUploadBuffer(dx12, allVbBytes, allPositions.data(), L"DXR Merged VB Upload", vbUpload) ||
        !CreateUploadBuffer(dx12, allIbBytes, allIndices.data(), L"DXR Merged IB Upload", ibUpload) ||
        !CreateUploadBuffer(dx12, blasMetaBytes, blasMeta.data(), L"DXR BLAS Meta Upload", blasMetaUpload) ||
        !CreateDefaultBuffer(dx12, allVbBytes, D3D12_RESOURCE_FLAG_NONE, D3D12_BARRIER_LAYOUT_UNDEFINED, L"DXR Merged VB", m_mergedPositionsBuffer) ||
        !CreateDefaultBuffer(dx12, allIbBytes, D3D12_RESOURCE_FLAG_NONE, D3D12_BARRIER_LAYOUT_UNDEFINED, L"DXR Merged IB", m_mergedIndicesBuffer) ||
        !CreateDefaultBuffer(dx12, blasMetaBytes, D3D12_RESOURCE_FLAG_NONE, D3D12_BARRIER_LAYOUT_UNDEFINED, L"DXR BLAS Meta", m_blasMetaBuffer)) {
        ReleaseAccelerationStructures(dx12);
        return false;
    }

    cmdList->CopyBufferRegion(m_mergedPositionsBuffer.allocation->GetResource(), 0, vbUpload.allocation->GetResource(), 0, allVbBytes);
    cmdList->CopyBufferRegion(m_mergedIndicesBuffer.allocation->GetResource(), 0, ibUpload.allocation->GetResource(), 0, allIbBytes);
    cmdList->CopyBufferRegion(m_blasMetaBuffer.allocation->GetResource(), 0, blasMetaUpload.allocation->GetResource(), 0, blasMetaBytes);
    uploadKeepAlive.push_back(std::move(vbUpload));
    uploadKeepAlive.push_back(std::move(ibUpload));
    uploadKeepAlive.push_back(std::move(blasMetaUpload));

    std::vector<D3D12_BUFFER_BARRIER> copyToAsBarriers;
    copyToAsBarriers.reserve(5u);
    copyToAsBarriers.push_back(CD3DX12_BUFFER_BARRIER(
        D3D12_BARRIER_SYNC_COPY,
        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE | D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_ACCESS_COPY_DEST,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        m_mergedPositionsBuffer.allocation->GetResource()));
    copyToAsBarriers.push_back(CD3DX12_BUFFER_BARRIER(
        D3D12_BARRIER_SYNC_COPY,
        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE | D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_ACCESS_COPY_DEST,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        m_mergedIndicesBuffer.allocation->GetResource()));
    copyToAsBarriers.push_back(CD3DX12_BUFFER_BARRIER(
        D3D12_BARRIER_SYNC_COPY,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_ACCESS_COPY_DEST,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        m_blasMetaBuffer.allocation->GetResource()));

    const D3D12_GPU_VIRTUAL_ADDRESS mergedVbVa = m_mergedPositionsBuffer.allocation->GetResource()->GetGPUVirtualAddress();
    const D3D12_GPU_VIRTUAL_ADDRESS mergedIbVa = m_mergedIndicesBuffer.allocation->GetResource()->GetGPUVirtualAddress();
    uint64_t maxScratchBytes = 0u;

    for (size_t i = 0; i < geometries.size(); ++i) {
        const auto& g = geometries[i];
        if (g.positions.empty() || g.indices.empty()) {
            continue;
        }

        D3D12_RAYTRACING_GEOMETRY_DESC& gd = geomDescs[i];
        gd.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
        gd.Flags = g.opaque ? D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE : D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
        gd.Triangles.Transform3x4 = 0;
        gd.Triangles.IndexFormat = DXGI_FORMAT_R32_UINT;
        gd.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
        gd.Triangles.IndexCount = static_cast<UINT>(g.indices.size());
        gd.Triangles.VertexCount = static_cast<UINT>(g.positions.size());
        gd.Triangles.IndexBuffer = mergedIbVa + static_cast<uint64_t>(blasMeta[i].indexOffset) * sizeof(uint32_t);
        gd.Triangles.VertexBuffer.StartAddress = mergedVbVa + static_cast<uint64_t>(blasMeta[i].vertexOffset) * sizeof(DirectX::XMFLOAT3);
        gd.Triangles.VertexBuffer.StrideInBytes = sizeof(DirectX::XMFLOAT3);

        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS& bi = blasInputs[i];
        bi.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
        bi.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
        bi.NumDescs = 1;
        bi.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
        bi.pGeometryDescs = &geomDescs[i];

        device->GetRaytracingAccelerationStructurePrebuildInfo(&bi, &blasPrebuilds[i]);
        const uint64_t blasBytes = AlignUp(std::max<uint64_t>(blasPrebuilds[i].ResultDataMaxSizeInBytes, 256u), D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT);
        maxScratchBytes = std::max(maxScratchBytes, AlignUp(blasPrebuilds[i].ScratchDataSizeInBytes, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT));

        if (!CreateDefaultBuffer(
                dx12,
                blasBytes,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                L"DXR BLAS",
                m_blasBuffers[i])) {
            ReleaseAccelerationStructures(dx12);
            return false;
        }
    }

    // Build TLAS instance descriptor array + matching DxrInstanceMeta array
    std::vector<D3D12_RAYTRACING_INSTANCE_DESC> rtInstances;
    std::vector<DxrInstanceMeta> instanceMeta;
    rtInstances.reserve(instances.size());
    instanceMeta.reserve(instances.size());
    for (size_t i = 0; i < instances.size(); ++i) {
        const auto& src = instances[i];
        if (src.blasIndex >= m_blasBuffers.size() || !m_blasBuffers[src.blasIndex].allocation) {
            continue;
        }
        const uint32_t rtIdx = static_cast<uint32_t>(rtInstances.size());
        D3D12_RAYTRACING_INSTANCE_DESC dst{};
        WriteInstanceTransform3x4(src.worldMatrix, dst.Transform);
        dst.InstanceID = rtIdx & 0xFFFFFFu;
        dst.InstanceMask = src.instanceMask;
        dst.InstanceContributionToHitGroupIndex = 0;
        dst.Flags = D3D12_RAYTRACING_INSTANCE_FLAG_NONE;
        dst.AccelerationStructure = m_blasBuffers[src.blasIndex].allocation->GetResource()->GetGPUVirtualAddress();
        rtInstances.push_back(dst);
        instanceMeta.push_back(DxrInstanceMeta{
            .blasIndex = src.blasIndex,
            .materialIndex = src.materialIndex,
            .flags = src.flipWinding ? 1u : 0u,
            .pad = 0u,
        });
    }

    if (rtInstances.empty()) {
        ReleaseAccelerationStructures(dx12);
        return true;
    }

    const uint64_t instBytes = rtInstances.size() * sizeof(D3D12_RAYTRACING_INSTANCE_DESC);
    const uint64_t instMetaBytes = instanceMeta.size() * sizeof(DxrInstanceMeta);
    GpuBuffer instUpload, instMetaUpload;
    if (!CreateUploadBuffer(dx12, instBytes, rtInstances.data(), L"DXR Instance Desc Upload", instUpload) ||
        !CreateDefaultBuffer(dx12, instBytes, D3D12_RESOURCE_FLAG_NONE, D3D12_BARRIER_LAYOUT_UNDEFINED, L"DXR Instance Descs", m_instanceDescBuffer) ||
        !CreateUploadBuffer(dx12, instMetaBytes, instanceMeta.data(), L"DXR Instance Meta Upload", instMetaUpload) ||
        !CreateDefaultBuffer(dx12, instMetaBytes, D3D12_RESOURCE_FLAG_NONE, D3D12_BARRIER_LAYOUT_UNDEFINED, L"DXR Instance Meta", m_instanceMetaBuffer)) {
        ReleaseAccelerationStructures(dx12);
        return false;
    }
    cmdList->CopyBufferRegion(m_instanceDescBuffer.allocation->GetResource(), 0, instUpload.allocation->GetResource(), 0, instBytes);
    cmdList->CopyBufferRegion(m_instanceMetaBuffer.allocation->GetResource(), 0, instMetaUpload.allocation->GetResource(), 0, instMetaBytes);
    copyToAsBarriers.push_back(CD3DX12_BUFFER_BARRIER(
        D3D12_BARRIER_SYNC_COPY,
        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
        D3D12_BARRIER_ACCESS_COPY_DEST,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        m_instanceDescBuffer.allocation->GetResource()));
    copyToAsBarriers.push_back(CD3DX12_BUFFER_BARRIER(
        D3D12_BARRIER_SYNC_COPY,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_ACCESS_COPY_DEST,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        m_instanceMetaBuffer.allocation->GetResource()));
    uploadKeepAlive.push_back(std::move(instUpload));
    uploadKeepAlive.push_back(std::move(instMetaUpload));

    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS tlasInputs{};
    tlasInputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
    tlasInputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
    tlasInputs.NumDescs = static_cast<UINT>(rtInstances.size());
    tlasInputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY;
    tlasInputs.InstanceDescs = m_instanceDescBuffer.allocation->GetResource()->GetGPUVirtualAddress();

    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO tlasPrebuild{};
    device->GetRaytracingAccelerationStructurePrebuildInfo(&tlasInputs, &tlasPrebuild);
    const uint64_t tlasBytes = AlignUp(std::max<uint64_t>(tlasPrebuild.ResultDataMaxSizeInBytes, 256u), D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT);
    maxScratchBytes = std::max(maxScratchBytes, AlignUp(tlasPrebuild.ScratchDataSizeInBytes, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT));

    if (!CreateDefaultBuffer(
            dx12,
            tlasBytes,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            L"DXR TLAS",
            m_tlasBuffer)) {
        ReleaseAccelerationStructures(dx12);
        return false;
    }

    // Shared scratch buffer (builds are serialized with Enhanced Barriers)
    GpuBuffer scratchBuffer;
    if (!CreateDefaultBuffer(
            dx12,
            std::max<uint64_t>(maxScratchBytes, 256u),
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            L"DXR AS Scratch",
            scratchBuffer)) {
        ReleaseAccelerationStructures(dx12);
        return false;
    }

    // Barrier: Copy -> AS build input reads
    const CD3DX12_BARRIER_GROUP copyBarrierGroup(static_cast<UINT>(copyToAsBarriers.size()), copyToAsBarriers.data());
    cmdList->Barrier(1, &copyBarrierGroup);

    // Build each BLAS sequentially reusing scratch buffer with Enhanced Barriers
    std::vector<D3D12_BUFFER_BARRIER> blasToTlasBarriers;
    blasToTlasBarriers.reserve(geometries.size());
    const D3D12_GPU_VIRTUAL_ADDRESS scratchVa = scratchBuffer.allocation->GetResource()->GetGPUVirtualAddress();

    for (size_t i = 0; i < geometries.size(); ++i) {
        if (!m_blasBuffers[i].allocation) {
            continue;
        }
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC blasBuildDesc{};
        blasBuildDesc.DestAccelerationStructureData = m_blasBuffers[i].allocation->GetResource()->GetGPUVirtualAddress();
        blasBuildDesc.Inputs = blasInputs[i];
        blasBuildDesc.ScratchAccelerationStructureData = scratchVa;
        cmdList->BuildRaytracingAccelerationStructure(&blasBuildDesc, 0, nullptr);

        // Serialize scratch reuse between BLAS builds
        const D3D12_BUFFER_BARRIER scratchBarrier = CD3DX12_BUFFER_BARRIER(
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            scratchBuffer.allocation->GetResource());
        const CD3DX12_BARRIER_GROUP scratchGroup(1, &scratchBarrier);
        cmdList->Barrier(1, &scratchGroup);

        blasToTlasBarriers.push_back(CD3DX12_BUFFER_BARRIER(
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
            m_blasBuffers[i].allocation->GetResource()));
    }

    if (!blasToTlasBarriers.empty()) {
        const CD3DX12_BARRIER_GROUP blasGroup(static_cast<UINT>(blasToTlasBarriers.size()), blasToTlasBarriers.data());
        cmdList->Barrier(1, &blasGroup);
    }

    // Build TLAS
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC tlasBuildDesc{};
    tlasBuildDesc.DestAccelerationStructureData = m_tlasBuffer.allocation->GetResource()->GetGPUVirtualAddress();
    tlasBuildDesc.Inputs = tlasInputs;
    tlasBuildDesc.ScratchAccelerationStructureData = scratchVa;
    cmdList->BuildRaytracingAccelerationStructure(&tlasBuildDesc, 0, nullptr);

    // Barrier: TLAS build write -> Compute shader inline RayQuery read
    const D3D12_BUFFER_BARRIER tlasReadyBarrier = CD3DX12_BUFFER_BARRIER(
        D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
        D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
        m_tlasBuffer.allocation->GetResource());
    const CD3DX12_BARRIER_GROUP tlasReadyGroup(1, &tlasReadyBarrier);
    cmdList->Barrier(1, &tlasReadyGroup);

    if (FAILED(cmdList->Close())) {
        ReleaseAccelerationStructures(dx12);
        return false;
    }

    ID3D12CommandList* lists[] = { cmdList.Get() };
    queue->ExecuteCommandLists(1, lists);
    if (!dx12.WaitForGpu()) {
        ReleaseAccelerationStructures(dx12);
        return false;
    }

    // Place TLAS + hit-metadata SRVs in global bindless ResourceDescriptorHeap
    m_tlasSrvIndex = dx12.AllocateBindlessSlot();
    m_mergedPositionsSrvIndex = dx12.AllocateBindlessSlot();
    m_mergedIndicesSrvIndex = dx12.AllocateBindlessSlot();
    m_blasMetaSrvIndex = dx12.AllocateBindlessSlot();
    m_instanceMetaSrvIndex = dx12.AllocateBindlessSlot();
    if (m_tlasSrvIndex == Dx12Context::kInvalidDescriptorIndex ||
        m_mergedPositionsSrvIndex == Dx12Context::kInvalidDescriptorIndex ||
        m_mergedIndicesSrvIndex == Dx12Context::kInvalidDescriptorIndex ||
        m_blasMetaSrvIndex == Dx12Context::kInvalidDescriptorIndex ||
        m_instanceMetaSrvIndex == Dx12Context::kInvalidDescriptorIndex) {
        ReleaseAccelerationStructures(dx12);
        return false;
    }

    D3D12_SHADER_RESOURCE_VIEW_DESC tlasSrv{};
    tlasSrv.Format = DXGI_FORMAT_UNKNOWN;
    tlasSrv.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
    tlasSrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    tlasSrv.RaytracingAccelerationStructure.Location = m_tlasBuffer.allocation->GetResource()->GetGPUVirtualAddress();
    device->CreateShaderResourceView(nullptr, &tlasSrv, dx12.GetBindlessCpuHandle(m_tlasSrvIndex));

    auto createStructuredSrv = [&](ID3D12Resource* res, uint32_t count, uint32_t stride, uint32_t slot) {
        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format = DXGI_FORMAT_UNKNOWN;
        srv.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Buffer.NumElements = count;
        srv.Buffer.StructureByteStride = stride;
        device->CreateShaderResourceView(res, &srv, dx12.GetBindlessCpuHandle(slot));
    };
    createStructuredSrv(m_mergedPositionsBuffer.allocation->GetResource(), static_cast<uint32_t>(allPositions.size()), sizeof(DirectX::XMFLOAT3), m_mergedPositionsSrvIndex);
    createStructuredSrv(m_mergedIndicesBuffer.allocation->GetResource(), static_cast<uint32_t>(allIndices.size()), sizeof(uint32_t), m_mergedIndicesSrvIndex);
    createStructuredSrv(m_blasMetaBuffer.allocation->GetResource(), static_cast<uint32_t>(blasMeta.size()), sizeof(DxrBlasMeta), m_blasMetaSrvIndex);
    createStructuredSrv(m_instanceMetaBuffer.allocation->GetResource(), static_cast<uint32_t>(instanceMeta.size()), sizeof(DxrInstanceMeta), m_instanceMetaSrvIndex);

    m_hasAccelerationStructures = true;
    return true;
}

void DxrAoShadows::RecordContactShadows(
    ID3D12GraphicsCommandList10* commandList,
    const DxrContactShadowParams& params) {
    if (!IsAvailable() || !commandList || !m_contactShadowTex.allocation) {
        return;
    }

    auto MakeTexBarrier = [](
        D3D12_BARRIER_SYNC syncBefore,
        D3D12_BARRIER_SYNC syncAfter,
        D3D12_BARRIER_ACCESS accessBefore,
        D3D12_BARRIER_ACCESS accessAfter,
        D3D12_BARRIER_LAYOUT layoutBefore,
        D3D12_BARRIER_LAYOUT layoutAfter,
        ID3D12Resource* resource) noexcept -> D3D12_TEXTURE_BARRIER {
        return D3D12_TEXTURE_BARRIER{
            .SyncBefore = syncBefore,
            .SyncAfter = syncAfter,
            .AccessBefore = (layoutBefore == D3D12_BARRIER_LAYOUT_UNDEFINED) ? D3D12_BARRIER_ACCESS_NO_ACCESS : accessBefore,
            .AccessAfter = accessAfter,
            .LayoutBefore = layoutBefore,
            .LayoutAfter = layoutAfter,
            .pResource = resource,
            .Subresources = {
                .IndexOrFirstMipLevel = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                .NumMipLevels = 0,
                .FirstArraySlice = 0,
                .NumArraySlices = 0,
                .FirstPlane = 0,
                .NumPlanes = 0,
            },
            .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
        };
    };

    if (m_contactShadowTex.layout != D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS) {
        const D3D12_TEXTURE_BARRIER toUav = MakeTexBarrier(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            m_contactShadowTex.layout,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            m_contactShadowTex.allocation->GetResource());
        const CD3DX12_BARRIER_GROUP group(1, &toUav);
        commandList->Barrier(1, &group);
        m_contactShadowTex.layout = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    }

    const DxrContactShadowRootConstants rc{
        .sceneCbvIndex = params.sceneCbvIndex,
        .eternaPolyCbvIndex = params.eternaPolyCbvIndex,
        .tlasSrvIndex = m_tlasSrvIndex,
        .depthSrvIndex = params.depthSrvIndex,
        .gbufCSrvIndex = params.gbufCSrvIndex,
        .sunShadowMaskSrvIndex = params.sunShadowMaskSrvIndex,
        .outputUavIndex = m_contactShadowTex.uavIndex,
        .rayMaxDistanceBits = std::bit_cast<uint32_t>(params.rayMaxDistance),
        .normalBiasBits = std::bit_cast<uint32_t>(params.normalBias),
        .rayOriginBiasBits = std::bit_cast<uint32_t>(params.rayOriginBias),
        .flags = params.useSunShadowEarlyOut ? kContactShadowFlagSunMaskEarlyOut : 0u,
        .reserved = {},
    };

    commandList->SetPipelineState(m_contactShadowPso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &rc, 0);
    commandList->Dispatch((m_width + 7u) / 8u, (m_height + 7u) / 8u, 1u);

    const D3D12_TEXTURE_BARRIER toSrv = MakeTexBarrier(
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        m_contactShadowTex.allocation->GetResource());
    const CD3DX12_BARRIER_GROUP outGroup(1, &toSrv);
    commandList->Barrier(1, &outGroup);
    m_contactShadowTex.layout = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
}

void DxrAoShadows::RecordRtao(
    ID3D12GraphicsCommandList10* commandList,
    const DxrRtaoParams& params) {
    if (!IsAvailable() || !commandList || !m_rtaoRawTex.allocation) {
        return;
    }

    auto MakeTexBarrier = [](
        D3D12_BARRIER_SYNC syncBefore,
        D3D12_BARRIER_SYNC syncAfter,
        D3D12_BARRIER_ACCESS accessBefore,
        D3D12_BARRIER_ACCESS accessAfter,
        D3D12_BARRIER_LAYOUT layoutBefore,
        D3D12_BARRIER_LAYOUT layoutAfter,
        ID3D12Resource* resource) noexcept -> D3D12_TEXTURE_BARRIER {
        return D3D12_TEXTURE_BARRIER{
            .SyncBefore = syncBefore,
            .SyncAfter = syncAfter,
            .AccessBefore = (layoutBefore == D3D12_BARRIER_LAYOUT_UNDEFINED) ? D3D12_BARRIER_ACCESS_NO_ACCESS : accessBefore,
            .AccessAfter = accessAfter,
            .LayoutBefore = layoutBefore,
            .LayoutAfter = layoutAfter,
            .pResource = resource,
            .Subresources = {
                .IndexOrFirstMipLevel = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                .NumMipLevels = 0,
                .FirstArraySlice = 0,
                .NumArraySlices = 0,
                .FirstPlane = 0,
                .NumPlanes = 0,
            },
            .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
        };
    };

    const uint32_t dispatchX = (m_width + 7u) / 8u;
    const uint32_t dispatchY = (m_height + 7u) / 8u;

    // 1. Transition raw AO texture to UAV
    if (m_rtaoRawTex.layout != D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS) {
        const D3D12_TEXTURE_BARRIER rawToUav = MakeTexBarrier(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            m_rtaoRawTex.layout,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            m_rtaoRawTex.allocation->GetResource());
        const CD3DX12_BARRIER_GROUP g(1, &rawToUav);
        commandList->Barrier(1, &g);
        m_rtaoRawTex.layout = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    }

    // 2. Trace noisy RTAO
    const DxrRtaoRootConstants traceRc{
        .sceneCbvIndex = params.sceneCbvIndex,
        .eternaPolyCbvIndex = params.eternaPolyCbvIndex,
        .tlasSrvIndex = m_tlasSrvIndex,
        .depthSrvIndex = params.depthSrvIndex,
        .gbufCSrvIndex = params.gbufCSrvIndex,
        .inputSrvIndex = UINT32_MAX,
        .historySrvIndex = UINT32_MAX,
        .outputUavIndex = m_rtaoRawTex.uavIndex,
        .frameIndex = params.frameIndex,
        .sampleCount = params.sampleCount,
        .radiusBits = std::bit_cast<uint32_t>(params.radius),
        .normalBiasBits = std::bit_cast<uint32_t>(params.normalBias),
        .stepWidth = params.denoiseStepWidth,
        .temporalAlphaBits = std::bit_cast<uint32_t>(params.temporalAlpha),
        .flags = 0u,
        .reserved = 0u,
    };

    commandList->SetPipelineState(m_rtaoTracePso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &traceRc, 0);
    commandList->Dispatch(dispatchX, dispatchY, 1u);

    // 3. Ping-pong history textures
    const uint32_t readIdx = m_historyWriteIndex;
    const uint32_t writeIdx = 1u - m_historyWriteIndex;
    GpuTexture& historyRead = m_rtaoHistoryTex[readIdx];
    GpuTexture& historyWrite = m_rtaoHistoryTex[writeIdx];

    D3D12_TEXTURE_BARRIER preDenoiseBarriers[3]{};
    UINT preDenoiseBarrierCount = 0u;

    preDenoiseBarriers[preDenoiseBarrierCount++] = MakeTexBarrier(
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        m_rtaoRawTex.allocation->GetResource());
    m_rtaoRawTex.layout = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;

    if (historyWrite.layout != D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS) {
        preDenoiseBarriers[preDenoiseBarrierCount++] = MakeTexBarrier(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            historyWrite.layout,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            historyWrite.allocation->GetResource());
        historyWrite.layout = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    }

    if (m_historyValid && historyRead.layout != D3D12_BARRIER_LAYOUT_SHADER_RESOURCE) {
        preDenoiseBarriers[preDenoiseBarrierCount++] = MakeTexBarrier(
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            historyRead.layout,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            historyRead.allocation->GetResource());
        historyRead.layout = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
    }

    const CD3DX12_BARRIER_GROUP preDenoiseGroup(preDenoiseBarrierCount, preDenoiseBarriers);
    commandList->Barrier(1, &preDenoiseGroup);

    // 4. Denoise (5x5 A-Trous + optional temporal accumulation)
    uint32_t denoiseFlags = 0u;
    if (params.enableTemporal) {
        denoiseFlags |= kRtaoFlagEnableTemporal;
    }
    if (m_historyValid) {
        denoiseFlags |= kRtaoFlagHistoryValid;
    }

    const DxrRtaoRootConstants denoiseRc{
        .sceneCbvIndex = params.sceneCbvIndex,
        .eternaPolyCbvIndex = params.eternaPolyCbvIndex,
        .tlasSrvIndex = m_tlasSrvIndex,
        .depthSrvIndex = params.depthSrvIndex,
        .gbufCSrvIndex = params.gbufCSrvIndex,
        .inputSrvIndex = m_rtaoRawTex.srvIndex,
        .historySrvIndex = m_historyValid ? historyRead.srvIndex : UINT32_MAX,
        .outputUavIndex = historyWrite.uavIndex,
        .frameIndex = params.frameIndex,
        .sampleCount = params.sampleCount,
        .radiusBits = std::bit_cast<uint32_t>(params.radius),
        .normalBiasBits = std::bit_cast<uint32_t>(params.normalBias),
        .stepWidth = params.denoiseStepWidth,
        .temporalAlphaBits = std::bit_cast<uint32_t>(params.temporalAlpha),
        .flags = denoiseFlags,
        .reserved = 0u,
    };

    commandList->SetPipelineState(m_rtaoDenoisePso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &denoiseRc, 0);
    commandList->Dispatch(dispatchX, dispatchY, 1u);

    // 5. Transition written denoised AO to SRV for deferred lighting
    const D3D12_TEXTURE_BARRIER outToSrv = MakeTexBarrier(
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        historyWrite.allocation->GetResource());
    const CD3DX12_BARRIER_GROUP outGroup(1, &outToSrv);
    commandList->Barrier(1, &outGroup);
    historyWrite.layout = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;

    m_historyWriteIndex = writeIdx;
    m_historyValid = true;
}
