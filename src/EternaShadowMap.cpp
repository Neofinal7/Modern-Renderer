#include "EternaShadowMap.hpp"

#include "Camera.hpp"
#include "Dx12Context.hpp"
#include "EternaPolyScene.hpp"

#include <d3dx12.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

constexpr uint32_t kAlignedEternaShadowCbSize =
    (sizeof(EternaShadowFrameConstantsData) + D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT - 1u) &
    ~(D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT - 1u);

struct EternaShadowPagesRootConstants {
    uint32_t sceneCbvIndex;
    uint32_t eternaShadowCbvIndex;
    uint32_t depthSrvIndex;
    uint32_t prevPageTableSrvIndex;
    uint32_t currPageTableUavIndex;
    uint32_t physMetaUavIndex;
    uint32_t freeListUavIndex;
    uint32_t evictListUavIndex;
    uint32_t dirtyPagesUavIndex;
    uint32_t countersUavIndex;
    uint32_t physicalPoolUavIndex;
    uint32_t indirectArgsUavIndex;
    uint32_t dirtyRowMasksUavIndex;
    uint32_t levelDirtyFlagsUavIndex;
    uint32_t reserved0;
    uint32_t reserved1;
};
static_assert(sizeof(EternaShadowPagesRootConstants) == 16 * sizeof(uint32_t));

struct EternaShadowCullRootConstants {
    uint32_t eternaShadowCbvIndex;
    uint32_t instancesSrvIndex;
    uint32_t primInfoSrvIndex;
    uint32_t bvhNodesSrvIndex;
    uint32_t groupsSrvIndex;
    uint32_t clustersSrvIndex;
    uint32_t groupResidencySrvIndex;
    uint32_t dirtyRowMasksSrvIndex;
    uint32_t levelDirtyFlagsSrvIndex;
    uint32_t srcQueueUavIndex;
    uint32_t dstQueueUavIndex;
    uint32_t candidateGroupsUavIndex;
    uint32_t opaqueDrawQueueUavIndex;
    uint32_t maskDrawQueueUavIndex;
    uint32_t countersUavIndex;
    uint32_t auxIndex;
};
static_assert(sizeof(EternaShadowCullRootConstants) == 16 * sizeof(uint32_t));

struct EternaShadowRasterRootConstants {
    uint32_t eternaShadowCbvIndex;
    uint32_t pagePoolSrvIndex;
    uint32_t pageTableSrvIndex;
    uint32_t clustersSrvIndex;
    uint32_t instancesSrvIndex;
    uint32_t drawQueueSrvIndex;
    uint32_t materialsSrvIndex;
    uint32_t pageTableUavOrSrvIndex;
    uint32_t physicalPoolUavIndex;
    uint32_t countersSrvIndex;
    uint32_t counterIndex;
    uint32_t reserved0;
    uint32_t reserved1[4];
};
static_assert(sizeof(EternaShadowRasterRootConstants) == 16 * sizeof(uint32_t));

enum EternaShadowCounterSlot : uint32_t {
    kEternaShadowCtrRequestedPages = 4u,
    kEternaShadowCtrCachedHits = 5u,
    kEternaShadowCtrDirtyPages = 3u,
    kEternaShadowCtrOpaqueClusters = 9u,
    kEternaShadowCtrMaskClusters = 10u,
    kEternaShadowCtrLocalReqPages = 11u,
    kEternaShadowCtrLocalDirtyPages = 12u,
    kEternaShadowCtrLocalOpaqueClusters = 16u,
    kEternaShadowCtrLocalMaskClusters = 17u,
    kEternaShadowCtrSunDirtyPages = 21u,
    kEternaShadowCtrLocalCachedHits = 22u,
    kEternaShadowCtrLocalAllocFails = 23u,
};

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
        std::fprintf(stderr, "[EternaShadow ERROR] Failed to open shader: %s\n", filePath.string().c_str());
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size <= 0) {
        std::fprintf(stderr, "[EternaShadow ERROR] Shader binary empty: %s\n", filePath.string().c_str());
        return false;
    }
    outBytes.resize(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    return static_cast<bool>(file.read(reinterpret_cast<char*>(outBytes.data()), size));
}

bool CreateComputePso(
    Dx12Context& dx12,
    const std::filesystem::path& path,
    const wchar_t* name,
    Microsoft::WRL::ComPtr<ID3D12PipelineState>& outPso) {
    std::vector<uint8_t> bytecode;
    if (!ReadShaderBytecode(path, bytecode)) {
        return false;
    }

    struct alignas(void*) Stream {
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
        std::fprintf(stderr, "[EternaShadow ERROR] CreatePipelineState(%ls) failed (0x%08lX)\n", name, static_cast<unsigned long>(hr));
        return false;
    }
    outPso->SetName(name);
    return true;
}

bool CreateUavOnlyMeshPso(
    Dx12Context& dx12,
    const std::filesystem::path& msPath,
    const std::filesystem::path& psPath,
    const wchar_t* name,
    Microsoft::WRL::ComPtr<ID3D12PipelineState>& outPso,
    bool depthClipEnable = false) {
    std::vector<uint8_t> msCode;
    std::vector<uint8_t> psCode;
    if (!ReadShaderBytecode(msPath, msCode) || !ReadShaderBytecode(psPath, psCode)) {
        return false;
    }

    D3D12_RT_FORMAT_ARRAY noRtFormats{};
    noRtFormats.NumRenderTargets = 0;

    CD3DX12_RASTERIZER_DESC rasterDesc(D3D12_DEFAULT);
    rasterDesc.CullMode = D3D12_CULL_MODE_NONE;
    rasterDesc.DepthClipEnable = depthClipEnable ? TRUE : FALSE;

    CD3DX12_DEPTH_STENCIL_DESC depthDesc(D3D12_DEFAULT);
    depthDesc.DepthEnable = FALSE;
    depthDesc.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
    depthDesc.StencilEnable = FALSE;

    struct alignas(void*) MeshStream {
        CD3DX12_PIPELINE_STATE_STREAM_ROOT_SIGNATURE pRootSignature;
        CD3DX12_PIPELINE_STATE_STREAM_MS MS;
        CD3DX12_PIPELINE_STATE_STREAM_PS PS;
        CD3DX12_PIPELINE_STATE_STREAM_RASTERIZER Rasterizer;
        CD3DX12_PIPELINE_STATE_STREAM_DEPTH_STENCIL DepthStencil;
        CD3DX12_PIPELINE_STATE_STREAM_DEPTH_STENCIL_FORMAT DSVFormat;
        CD3DX12_PIPELINE_STATE_STREAM_RENDER_TARGET_FORMATS RTVFormats;
        CD3DX12_PIPELINE_STATE_STREAM_PRIMITIVE_TOPOLOGY PrimitiveTopologyType;
        CD3DX12_PIPELINE_STATE_STREAM_SAMPLE_DESC SampleDesc;
    } stream{
        .pRootSignature = dx12.GetUniversalRootSignature(),
        .MS = D3D12_SHADER_BYTECODE{ msCode.data(), msCode.size() },
        .PS = D3D12_SHADER_BYTECODE{ psCode.data(), psCode.size() },
        .Rasterizer = rasterDesc,
        .DepthStencil = depthDesc,
        .DSVFormat = DXGI_FORMAT_UNKNOWN,
        .RTVFormats = noRtFormats,
        .PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        .SampleDesc = DXGI_SAMPLE_DESC{ 1, 0 },
    };

    const D3D12_PIPELINE_STATE_STREAM_DESC desc{
        .SizeInBytes = sizeof(stream),
        .pPipelineStateSubobjectStream = &stream,
    };
    const HRESULT hr = dx12.GetDevice()->CreatePipelineState(&desc, IID_PPV_ARGS(&outPso));
    if (FAILED(hr)) {
        std::fprintf(stderr, "[EternaShadow ERROR] CreatePipelineState(%ls) failed (0x%08lX)\n", name, static_cast<unsigned long>(hr));
        return false;
    }
    outPso->SetName(name);
    return true;
}

float Dot3(const DirectX::XMFLOAT3& a, const DirectX::XMFLOAT3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

DirectX::XMFLOAT3 Normalize3(const DirectX::XMFLOAT3& v, const DirectX::XMFLOAT3& fallback) noexcept {
    const float lenSq = Dot3(v, v);
    if (lenSq <= 1e-12f) {
        return fallback;
    }
    const float inv = 1.0f / std::sqrt(lenSq);
    return DirectX::XMFLOAT3{ v.x * inv, v.y * inv, v.z * inv };
}

DirectX::XMFLOAT3 Cross3(const DirectX::XMFLOAT3& a, const DirectX::XMFLOAT3& b) noexcept {
    return DirectX::XMFLOAT3{
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

} // namespace

EternaShadowMap::~EternaShadowMap() {
    for (uint32_t i = 0; i < kFrameCount; ++i) {
        if (m_frameConstantsAlloc[i] && m_frameConstantsMapped[i]) {
            m_frameConstantsAlloc[i]->GetResource()->Unmap(0, nullptr);
            m_frameConstantsMapped[i] = nullptr;
        }
        if (m_statsReadbackAlloc[i] && m_statsReadbackMapped[i]) {
            const D3D12_RANGE wr{ 0, 0 };
            m_statsReadbackAlloc[i]->GetResource()->Unmap(0, &wr);
            m_statsReadbackMapped[i] = nullptr;
        }
        m_frameConstantsAlloc[i].Reset();
        m_statsReadbackAlloc[i].Reset();
    }
}

void EternaShadowMap::BuildClipmapLevels(
    const DirectX::XMFLOAT3& sunDir,
    const DirectX::XMFLOAT3& cameraPos,
    const DirectX::XMFLOAT3& sceneCenter,
    float sceneRadius,
    const std::array<EternaShadowPageOrigin, kClipmapLevels>& prevOrigins,
    bool hasPrevOrigins,
    std::array<EternaShadowClipmapLevel, kClipmapLevels>& outLevels,
    std::array<EternaShadowPageOrigin, kClipmapLevels>& outNewOrigins,
    DirectX::XMFLOAT3& outLightRight,
    DirectX::XMFLOAT3& outLightUp,
    DirectX::XMFLOAT3& outLightForward,
    float& outDepthOriginZ,
    float& outDepthHalfRange,
    float baseClipmapExtent) noexcept {
    const DirectX::XMFLOAT3 nSun = Normalize3(sunDir, DirectX::XMFLOAT3{ 0.0f, 1.0f, 0.0f });
    // Forward points FROM sun TOWARD scene (light ray direction).
    outLightForward = DirectX::XMFLOAT3{ -nSun.x, -nSun.y, -nSun.z };

    const DirectX::XMFLOAT3 worldUp = (std::abs(outLightForward.y) > 0.99f)
        ? DirectX::XMFLOAT3{ 0.0f, 0.0f, 1.0f }
        : DirectX::XMFLOAT3{ 0.0f, 1.0f, 0.0f };
    outLightRight = Normalize3(Cross3(worldUp, outLightForward), DirectX::XMFLOAT3{ 1.0f, 0.0f, 0.0f });
    outLightUp = Normalize3(Cross3(outLightForward, outLightRight), DirectX::XMFLOAT3{ 0.0f, 1.0f, 0.0f });

    // Scene-anchored depth bounds keep cached page depths bit-exact across camera translation.
    outDepthOriginZ = Dot3(sceneCenter, outLightForward);
    outDepthHalfRange = std::max(sceneRadius * 2.5f, 512.0f);

    const float camLx = Dot3(cameraPos, outLightRight);
    const float camLy = Dot3(cameraPos, outLightUp);
    const float sz = -1.0f / (2.0f * outDepthHalfRange);
    const float tz = (outDepthOriginZ + outDepthHalfRange) / (2.0f * outDepthHalfRange);
    const float safeBaseExtent = std::max(baseClipmapExtent, 4.0f);

    for (uint32_t level = 0; level < kClipmapLevels; ++level) {
        const float worldExtent = safeBaseExtent * static_cast<float>(1u << level);
        const float pageWorldSize = worldExtent / static_cast<float>(kPagesPerAxis);
        const float texelWorldSize = worldExtent / static_cast<float>(kVirtualSize);

        const int32_t originX = static_cast<int32_t>(std::round(camLx / pageWorldSize));
        const int32_t originY = static_cast<int32_t>(std::round(camLy / pageWorldSize));
        outNewOrigins[level] = EternaShadowPageOrigin{ originX, originY };

        const float centerLx = static_cast<float>(originX) * pageWorldSize;
        const float centerLy = static_cast<float>(originY) * pageWorldSize;
        const float sx = 2.0f / worldExtent;
        const float sy = 2.0f / worldExtent;

        EternaShadowClipmapLevel cl{};
        // Row-vector mul(float4(wp, 1), viewProj) layout:
        cl.viewProj = DirectX::XMFLOAT4X4{
            outLightRight.x * sx, outLightUp.x * sy, outLightForward.x * sz, 0.0f,
            outLightRight.y * sx, outLightUp.y * sy, outLightForward.y * sz, 0.0f,
            outLightRight.z * sx, outLightUp.z * sy, outLightForward.z * sz, 0.0f,
            -centerLx * sx,       -centerLy * sy,    tz,                     1.0f,
        };
        cl.worldExtent = worldExtent;
        cl.texelWorldSize = texelWorldSize;
        cl.deltaPageX = hasPrevOrigins ? (originX - prevOrigins[level].x) : 0;
        cl.deltaPageY = hasPrevOrigins ? (originY - prevOrigins[level].y) : 0;
        outLevels[level] = cl;
    }
}

bool EternaShadowMap::Initialize(Dx12Context& dx12) {
    if (m_initialized) {
        return true;
    }
    m_frameConstantsCbvIndices.fill(Dx12Context::kInvalidDescriptorIndex);
    m_statsReadbackValid.fill(false);
    m_statsReadbackUsedOnce.fill(false);

    if (!CreateResources(dx12) || !CreatePipelines(dx12)) {
        Shutdown(dx12);
        return false;
    }

    m_shadowCmpSamplerIndex = dx12.GetSamplerManager().GetDefaultShadowCmpLinearClampIndex();
    m_initialized = true;
    std::fprintf(stderr, "[ETERNASHADOW] Initialized EternaShadow Maps (%u sun levels %ux%u + %u local views <=%ux%u, %ux%u partitioned pool = %u sun + %u local pages).\n",
        kClipmapLevels, kVirtualSize, kVirtualSize, kMaxLocalShadowViews, kLocalVirtualSize, kLocalVirtualSize,
        kPhysicalPoolWidth, kPhysicalPoolHeight, kSunMaxPhysicalPages, kLocalMaxPhysicalPages);
    return true;
}

void EternaShadowMap::Shutdown(Dx12Context& dx12) {
    if (m_physicalPoolSrvIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_physicalPoolSrvIndex);
        m_physicalPoolSrvIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    if (m_physicalPoolUavIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_physicalPoolUavIndex);
        m_physicalPoolUavIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    m_physicalPoolAlloc.Reset();
    m_physicalPoolLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    m_physicalPoolSync = D3D12_BARRIER_SYNC_NONE;
    m_physicalPoolAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;

    ReleaseBuffer(dx12, m_pageTableBuffers[0]);
    ReleaseBuffer(dx12, m_pageTableBuffers[1]);
    ReleaseBuffer(dx12, m_physMetaBuffer);
    ReleaseBuffer(dx12, m_freeListBuffer);
    ReleaseBuffer(dx12, m_evictListBuffer);
    ReleaseBuffer(dx12, m_dirtyPagesBuffer);
    ReleaseBuffer(dx12, m_dirtyRowMasksBuffer);
    ReleaseBuffer(dx12, m_levelDirtyFlagsBuffer);
    ReleaseBuffer(dx12, m_localDirtyMasksBuffer);
    ReleaseBuffer(dx12, m_localViewDirtyFlagsBuffer);
    ReleaseBuffer(dx12, m_localDirtyViewIndicesBuffer);
    ReleaseBuffer(dx12, m_bvhQueueA);
    ReleaseBuffer(dx12, m_bvhQueueB);
    ReleaseBuffer(dx12, m_candidateGroups);
    ReleaseBuffer(dx12, m_opaqueDrawQueue);
    ReleaseBuffer(dx12, m_alphaMaskDrawQueue);
    ReleaseBuffer(dx12, m_countersBuffer);
    ReleaseBuffer(dx12, m_indirectArgsBuffer);

    for (uint32_t i = 0; i < kFrameCount; ++i) {
        if (m_frameConstantsCbvIndices[i] != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(m_frameConstantsCbvIndices[i]);
            m_frameConstantsCbvIndices[i] = Dx12Context::kInvalidDescriptorIndex;
        }
        if (m_frameConstantsAlloc[i] && m_frameConstantsMapped[i]) {
            m_frameConstantsAlloc[i]->GetResource()->Unmap(0, nullptr);
            m_frameConstantsMapped[i] = nullptr;
        }
        m_frameConstantsAlloc[i].Reset();

        if (m_statsReadbackAlloc[i] && m_statsReadbackMapped[i]) {
            const D3D12_RANGE wr{ 0, 0 };
            m_statsReadbackAlloc[i]->GetResource()->Unmap(0, &wr);
            m_statsReadbackMapped[i] = nullptr;
        }
        m_statsReadbackAlloc[i].Reset();
        m_statsReadbackValid[i] = false;
        m_statsReadbackUsedOnce[i] = false;
    }

    m_clearCountersPso.Reset();
    m_cacheShiftPso.Reset();
    m_localCacheShiftPso.Reset();
    m_markPagesPso.Reset();
    m_markLocalPagesPso.Reset();
    m_buildFreeListPso.Reset();
    m_assignPagesPso.Reset();
    m_buildClearIndPso.Reset();
    m_clearDirtyPso.Reset();
    m_buildDirtyMaskPso.Reset();
    m_buildLocalDirtyMaskPso.Reset();
    m_instanceCullPso.Reset();
    m_localInstanceCullPso.Reset();
    m_bvhTraversePso.Reset();
    m_localBvhTraversePso.Reset();
    m_groupCutPso.Reset();
    m_localGroupCutPso.Reset();
    m_buildIndirectPso.Reset();
    m_localBuildIndirectPso.Reset();
    m_rasterOpaquePso.Reset();
    m_rasterMaskPso.Reset();
    m_localRasterOpaquePso.Reset();
    m_localRasterMaskPso.Reset();
    m_dispatchCmdSig.Reset();
    m_dispatchMeshCmdSig.Reset();

    m_hasPrevState = false;
    m_lastFrameEnabled = false;
    m_executedThisFrame = false;
    m_lastStats = {};
    m_initialized = false;
}

bool EternaShadowMap::CreateBuffer(
    Dx12Context& dx12,
    GpuBuffer& outBuf,
    uint64_t numElements,
    uint32_t strideBytes,
    bool createSrv,
    bool createUav,
    const wchar_t* debugName) {
    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();

    const D3D12MA::ALLOCATION_DESC allocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_DEFAULT,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    const D3D12_RESOURCE_DESC1 bufDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = numElements * static_cast<uint64_t>(strideBytes),
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = createUav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    const HRESULT hr = allocator->CreateResource3(
        &allocDesc, &bufDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
        &outBuf.allocation, IID_NULL, nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[EternaShadow ERROR] CreateResource3(%ls) failed (0x%08lX)\n", debugName, static_cast<unsigned long>(hr));
        return false;
    }
    outBuf.allocation->SetName(debugName);
    outBuf.allocation->GetResource()->SetName(debugName);

    if (createSrv) {
        outBuf.srvIndex = dx12.AllocateBindlessSlot();
        if (outBuf.srvIndex == Dx12Context::kInvalidDescriptorIndex) {
            return false;
        }
        const D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{
            .Format = DXGI_FORMAT_UNKNOWN,
            .ViewDimension = D3D12_SRV_DIMENSION_BUFFER,
            .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            .Buffer = {
                .FirstElement = 0,
                .NumElements = static_cast<UINT>(numElements),
                .StructureByteStride = strideBytes,
                .Flags = D3D12_BUFFER_SRV_FLAG_NONE,
            },
        };
        device->CreateShaderResourceView(outBuf.allocation->GetResource(), &srvDesc, dx12.GetBindlessCpuHandle(outBuf.srvIndex));
    }

    if (createUav) {
        outBuf.uavIndex = dx12.AllocateBindlessSlot();
        if (outBuf.uavIndex == Dx12Context::kInvalidDescriptorIndex) {
            return false;
        }
        const D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{
            .Format = DXGI_FORMAT_UNKNOWN,
            .ViewDimension = D3D12_UAV_DIMENSION_BUFFER,
            .Buffer = {
                .FirstElement = 0,
                .NumElements = static_cast<UINT>(numElements),
                .StructureByteStride = strideBytes,
                .CounterOffsetInBytes = 0,
                .Flags = D3D12_BUFFER_UAV_FLAG_NONE,
            },
        };
        device->CreateUnorderedAccessView(outBuf.allocation->GetResource(), nullptr, &uavDesc, dx12.GetBindlessCpuHandle(outBuf.uavIndex));
    }

    outBuf.sync = D3D12_BARRIER_SYNC_NONE;
    outBuf.access = D3D12_BARRIER_ACCESS_NO_ACCESS;
    return true;
}

void EternaShadowMap::ReleaseBuffer(Dx12Context& dx12, GpuBuffer& buf) {
    if (buf.srvIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(buf.srvIndex);
        buf.srvIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    if (buf.uavIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(buf.uavIndex);
        buf.uavIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    buf.allocation.Reset();
    buf.sync = D3D12_BARRIER_SYNC_NONE;
    buf.access = D3D12_BARRIER_ACCESS_NO_ACCESS;
}

bool EternaShadowMap::CreateResources(Dx12Context& dx12) {
    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();

    // 8192x4096 R32_UINT physical shadow page pool (2048 pages = 128 MB)
    const D3D12MA::ALLOCATION_DESC poolAllocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_DEFAULT,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    const D3D12_RESOURCE_DESC1 poolDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        .Alignment = 0,
        .Width = kPhysicalPoolWidth,
        .Height = kPhysicalPoolHeight,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_R32_TYPELESS,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN,
        .Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };
    if (FAILED(allocator->CreateResource3(
            &poolAllocDesc, &poolDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
            &m_physicalPoolAlloc, IID_NULL, nullptr))) {
        std::fprintf(stderr, "[EternaShadow ERROR] CreateResource3(EternaShadowPhysicalPool) failed.\n");
        return false;
    }
    m_physicalPoolAlloc->SetName(L"EternaShadowPhysicalPool");
    m_physicalPoolAlloc->GetResource()->SetName(L"EternaShadowPhysicalPool");

    m_physicalPoolSrvIndex = dx12.AllocateBindlessSlot();
    m_physicalPoolUavIndex = dx12.AllocateBindlessSlot();
    if (m_physicalPoolSrvIndex == Dx12Context::kInvalidDescriptorIndex ||
        m_physicalPoolUavIndex == Dx12Context::kInvalidDescriptorIndex) {
        return false;
    }
    const D3D12_SHADER_RESOURCE_VIEW_DESC poolSrv{
        .Format = DXGI_FORMAT_R32_FLOAT,
        .ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D,
        .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        .Texture2D = { .MostDetailedMip = 0, .MipLevels = 1, .PlaneSlice = 0, .ResourceMinLODClamp = 0.0f },
    };
    const D3D12_UNORDERED_ACCESS_VIEW_DESC poolUav{
        .Format = DXGI_FORMAT_R32_UINT,
        .ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D,
        .Texture2D = { .MipSlice = 0, .PlaneSlice = 0 },
    };
    device->CreateShaderResourceView(m_physicalPoolAlloc->GetResource(), &poolSrv, dx12.GetBindlessCpuHandle(m_physicalPoolSrvIndex));
    device->CreateUnorderedAccessView(m_physicalPoolAlloc->GetResource(), nullptr, &poolUav, dx12.GetBindlessCpuHandle(m_physicalPoolUavIndex));

    if (!CreateBuffer(dx12, m_pageTableBuffers[0], kTotalVirtualPages, 4, true, true, L"EternaShadowPageTable_0") ||
        !CreateBuffer(dx12, m_pageTableBuffers[1], kTotalVirtualPages, 4, true, true, L"EternaShadowPageTable_1") ||
        !CreateBuffer(dx12, m_physMetaBuffer, kMaxPhysicalPages, sizeof(EternaShadowPhysicalPageMeta), false, true, L"EternaShadowPhysPageMeta") ||
        !CreateBuffer(dx12, m_freeListBuffer, kMaxPhysicalPages, 4, false, true, L"EternaShadowFreeList") ||
        !CreateBuffer(dx12, m_evictListBuffer, kMaxPhysicalPages, 4, false, true, L"EternaShadowEvictList") ||
        !CreateBuffer(dx12, m_dirtyPagesBuffer, kMaxPhysicalPages, 4, false, true, L"EternaShadowDirtyPages") ||
        !CreateBuffer(dx12, m_dirtyRowMasksBuffer, kClipmapLevels * kPagesPerAxis, 4, true, true, L"EternaShadowDirtyRowMasks") ||
        !CreateBuffer(dx12, m_levelDirtyFlagsBuffer, kClipmapLevels, 4, true, true, L"EternaShadowLevelDirtyFlags") ||
        !CreateBuffer(dx12, m_localDirtyMasksBuffer, kMaxLocalShadowViews, 8, true, true, L"EternaShadowLocalDirtyMasks") ||
        !CreateBuffer(dx12, m_localViewDirtyFlagsBuffer, kMaxLocalShadowViews, 4, true, true, L"EternaShadowLocalViewDirtyFlags") ||
        !CreateBuffer(dx12, m_localDirtyViewIndicesBuffer, kMaxLocalShadowViews, 4, true, true, L"EternaShadowLocalDirtyViewIndices") ||
        !CreateBuffer(dx12, m_bvhQueueA, kMaxBvhQueueCapacity, 8, false, true, L"EternaShadowBvhQueueA") ||
        !CreateBuffer(dx12, m_bvhQueueB, kMaxBvhQueueCapacity, 8, false, true, L"EternaShadowBvhQueueB") ||
        !CreateBuffer(dx12, m_candidateGroups, kMaxCandidateGroupCapacity, 8, false, true, L"EternaShadowCandidateGroups") ||
        !CreateBuffer(dx12, m_opaqueDrawQueue, kMaxDrawClusterCapacity, 8, true, true, L"EternaShadowOpaqueDrawQueue") ||
        !CreateBuffer(dx12, m_alphaMaskDrawQueue, kMaxDrawClusterCapacity, 8, true, true, L"EternaShadowMaskDrawQueue") ||
        !CreateBuffer(dx12, m_countersBuffer, kCounterCount, 4, true, true, L"EternaShadowCounters") ||
        !CreateBuffer(dx12, m_indirectArgsBuffer, 16 * 3, 4, false, true, L"EternaShadowIndirectArgs")) {
        return false;
    }

    // Per-frame constant buffers & readback buffers
    const D3D12_HEAP_TYPE cbHeap = allocator->IsGPUUploadHeapSupported()
        ? D3D12_HEAP_TYPE_GPU_UPLOAD
        : D3D12_HEAP_TYPE_UPLOAD;
    const D3D12MA::ALLOCATION_DESC cbAllocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = cbHeap,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    const D3D12_RESOURCE_DESC1 cbDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = kAlignedEternaShadowCbSize,
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    const D3D12MA::ALLOCATION_DESC rbAllocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_READBACK,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    const uint64_t rbBytes = static_cast<uint64_t>(kCounterCount) * sizeof(uint32_t);
    const D3D12_RESOURCE_DESC1 rbDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = rbBytes,
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    for (uint32_t i = 0; i < kFrameCount; ++i) {
        if (FAILED(allocator->CreateResource3(
                &cbAllocDesc, &cbDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
                &m_frameConstantsAlloc[i], IID_NULL, nullptr))) {
            return false;
        }
        const D3D12_RANGE noRead{ 0, 0 };
        if (FAILED(m_frameConstantsAlloc[i]->GetResource()->Map(0, &noRead, reinterpret_cast<void**>(&m_frameConstantsMapped[i])))) {
            return false;
        }
        m_frameConstantsCbvIndices[i] = dx12.AllocateBindlessSlot();
        if (m_frameConstantsCbvIndices[i] == Dx12Context::kInvalidDescriptorIndex) {
            return false;
        }
        const D3D12_CONSTANT_BUFFER_VIEW_DESC cbvDesc{
            .BufferLocation = m_frameConstantsAlloc[i]->GetResource()->GetGPUVirtualAddress(),
            .SizeInBytes = kAlignedEternaShadowCbSize,
        };
        device->CreateConstantBufferView(&cbvDesc, dx12.GetBindlessCpuHandle(m_frameConstantsCbvIndices[i]));

        if (FAILED(allocator->CreateResource3(
                &rbAllocDesc, &rbDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
                &m_statsReadbackAlloc[i], IID_NULL, nullptr))) {
            return false;
        }
        const D3D12_RANGE fullRead{ 0, static_cast<SIZE_T>(rbBytes) };
        if (FAILED(m_statsReadbackAlloc[i]->GetResource()->Map(0, &fullRead, reinterpret_cast<void**>(&m_statsReadbackMapped[i])))) {
            return false;
        }
    }

    return true;
}

bool EternaShadowMap::CreatePipelines(Dx12Context& dx12) {
    const std::filesystem::path dir = GetExecutableDir() / L"shaders";
    if (!CreateComputePso(dx12, dir / L"eterna_shadow_clear_counters.cs.dxil", L"EternaShadowClearCountersPSO", m_clearCountersPso) ||
        !CreateComputePso(dx12, dir / L"eterna_shadow_cache_shift.cs.dxil", L"EternaShadowCacheShiftPSO", m_cacheShiftPso) ||
        !CreateComputePso(dx12, dir / L"eterna_shadow_local_cache_shift.cs.dxil", L"EternaShadowLocalCacheShiftPSO", m_localCacheShiftPso) ||
        !CreateComputePso(dx12, dir / L"eterna_shadow_mark_pages.cs.dxil", L"EternaShadowMarkPagesPSO", m_markPagesPso) ||
        !CreateComputePso(dx12, dir / L"eterna_shadow_mark_local_pages.cs.dxil", L"EternaShadowMarkLocalPagesPSO", m_markLocalPagesPso) ||
        !CreateComputePso(dx12, dir / L"eterna_shadow_build_free_list.cs.dxil", L"EternaShadowBuildFreeListPSO", m_buildFreeListPso) ||
        !CreateComputePso(dx12, dir / L"eterna_shadow_assign_pages.cs.dxil", L"EternaShadowAssignPagesPSO", m_assignPagesPso) ||
        !CreateComputePso(dx12, dir / L"eterna_shadow_build_clear_indirect.cs.dxil", L"EternaShadowBuildClearIndPSO", m_buildClearIndPso) ||
        !CreateComputePso(dx12, dir / L"eterna_shadow_clear_dirty_pages.cs.dxil", L"EternaShadowClearDirtyPSO", m_clearDirtyPso) ||
        !CreateComputePso(dx12, dir / L"eterna_shadow_build_dirty_mask.cs.dxil", L"EternaShadowBuildDirtyMaskPSO", m_buildDirtyMaskPso) ||
        !CreateComputePso(dx12, dir / L"eterna_shadow_build_local_dirty_mask.cs.dxil", L"EternaShadowBuildLocalDirtyMaskPSO", m_buildLocalDirtyMaskPso) ||
        !CreateComputePso(dx12, dir / L"eterna_shadow_instance_cull.cs.dxil", L"EternaShadowInstanceCullPSO", m_instanceCullPso) ||
        !CreateComputePso(dx12, dir / L"eterna_shadow_local_instance_cull.cs.dxil", L"EternaShadowLocalInstanceCullPSO", m_localInstanceCullPso) ||
        !CreateComputePso(dx12, dir / L"eterna_shadow_bvh_traverse.cs.dxil", L"EternaShadowBvhTraversePSO", m_bvhTraversePso) ||
        !CreateComputePso(dx12, dir / L"eterna_shadow_local_bvh_traverse.cs.dxil", L"EternaShadowLocalBvhTraversePSO", m_localBvhTraversePso) ||
        !CreateComputePso(dx12, dir / L"eterna_shadow_group_cut.cs.dxil", L"EternaShadowGroupCutPSO", m_groupCutPso) ||
        !CreateComputePso(dx12, dir / L"eterna_shadow_local_group_cut.cs.dxil", L"EternaShadowLocalGroupCutPSO", m_localGroupCutPso) ||
        !CreateComputePso(dx12, dir / L"eterna_shadow_build_indirect.cs.dxil", L"EternaShadowBuildIndirectPSO", m_buildIndirectPso) ||
        !CreateComputePso(dx12, dir / L"eterna_shadow_local_build_indirect.cs.dxil", L"EternaShadowLocalBuildIndirectPSO", m_localBuildIndirectPso) ||
        !CreateUavOnlyMeshPso(dx12, dir / L"eterna_shadow_raster.ms.dxil", dir / L"eterna_shadow_raster.ps.dxil", L"EternaShadowRasterOpaquePSO", m_rasterOpaquePso, false) ||
        !CreateUavOnlyMeshPso(dx12, dir / L"eterna_shadow_raster_mask.ms.dxil", dir / L"eterna_shadow_raster_mask.ps.dxil", L"EternaShadowRasterMaskPSO", m_rasterMaskPso, false) ||
        !CreateUavOnlyMeshPso(dx12, dir / L"eterna_shadow_local_raster.ms.dxil", dir / L"eterna_shadow_local_raster.ps.dxil", L"EternaShadowLocalRasterOpaquePSO", m_localRasterOpaquePso, true) ||
        !CreateUavOnlyMeshPso(dx12, dir / L"eterna_shadow_local_raster_mask.ms.dxil", dir / L"eterna_shadow_local_raster_mask.ps.dxil", L"EternaShadowLocalRasterMaskPSO", m_localRasterMaskPso, true)) {
        return false;
    }

    const D3D12_INDIRECT_ARGUMENT_DESC dispatchArg{ .Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH };
    const D3D12_COMMAND_SIGNATURE_DESC dispatchDesc{
        .ByteStride = sizeof(uint32_t) * 3,
        .NumArgumentDescs = 1,
        .pArgumentDescs = &dispatchArg,
        .NodeMask = 0,
    };
    if (FAILED(dx12.GetDevice()->CreateCommandSignature(&dispatchDesc, nullptr, IID_PPV_ARGS(&m_dispatchCmdSig)))) {
        return false;
    }
    m_dispatchCmdSig->SetName(L"EternaShadowDispatchCmdSig");

    const D3D12_INDIRECT_ARGUMENT_DESC meshArg{ .Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH };
    const D3D12_COMMAND_SIGNATURE_DESC meshDesc{
        .ByteStride = sizeof(uint32_t) * 3,
        .NumArgumentDescs = 1,
        .pArgumentDescs = &meshArg,
        .NodeMask = 0,
    };
    if (FAILED(dx12.GetDevice()->CreateCommandSignature(&meshDesc, nullptr, IID_PPV_ARGS(&m_dispatchMeshCmdSig)))) {
        return false;
    }
    m_dispatchMeshCmdSig->SetName(L"EternaShadowDispatchMeshCmdSig");

    return true;
}

void EternaShadowMap::TransitionBuffer(
    ID3D12GraphicsCommandList10* commandList,
    GpuBuffer& buf,
    D3D12_BARRIER_SYNC syncAfter,
    D3D12_BARRIER_ACCESS accessAfter,
    bool forceBarrier) {
    if (!buf.allocation) {
        return;
    }
    if (!forceBarrier && buf.sync == syncAfter && buf.access == accessAfter) {
        return;
    }
    const D3D12_BUFFER_BARRIER barrier{
        .SyncBefore = buf.sync,
        .SyncAfter = syncAfter,
        .AccessBefore = buf.access,
        .AccessAfter = accessAfter,
        .pResource = buf.allocation->GetResource(),
        .Offset = 0,
        .Size = UINT64_MAX,
    };
    const D3D12_BARRIER_GROUP group{
        .Type = D3D12_BARRIER_TYPE_BUFFER,
        .NumBarriers = 1,
        .pBufferBarriers = &barrier,
    };
    commandList->Barrier(1, &group);
    buf.sync = syncAfter;
    buf.access = accessAfter;
}

void EternaShadowMap::TransitionBuffers(
    ID3D12GraphicsCommandList10* commandList,
    std::initializer_list<BufferTransition> transitions) {
    D3D12_BUFFER_BARRIER barriers[16]{};
    UINT32 count = 0;
    for (const BufferTransition& t : transitions) {
        if (!t.buffer || !t.buffer->allocation || count >= 16u) {
            continue;
        }
        GpuBuffer& buf = *t.buffer;
        if (!t.forceBarrier && buf.sync == t.syncAfter && buf.access == t.accessAfter) {
            continue;
        }
        barriers[count++] = D3D12_BUFFER_BARRIER{
            .SyncBefore = buf.sync,
            .SyncAfter = t.syncAfter,
            .AccessBefore = buf.access,
            .AccessAfter = t.accessAfter,
            .pResource = buf.allocation->GetResource(),
            .Offset = 0,
            .Size = UINT64_MAX,
        };
        buf.sync = t.syncAfter;
        buf.access = t.accessAfter;
    }
    if (count > 0) {
        const D3D12_BARRIER_GROUP group{
            .Type = D3D12_BARRIER_TYPE_BUFFER,
            .NumBarriers = count,
            .pBufferBarriers = barriers,
        };
        commandList->Barrier(1, &group);
    }
}

void EternaShadowMap::TransitionPhysicalPool(
    ID3D12GraphicsCommandList10* commandList,
    D3D12_BARRIER_LAYOUT layoutAfter,
    D3D12_BARRIER_SYNC syncAfter,
    D3D12_BARRIER_ACCESS accessAfter,
    bool forceBarrier) {
    if (!m_physicalPoolAlloc) {
        return;
    }
    if (!forceBarrier &&
        m_physicalPoolLayout == layoutAfter &&
        m_physicalPoolSync == syncAfter &&
        m_physicalPoolAccess == accessAfter) {
        return;
    }
    const D3D12_TEXTURE_BARRIER barrier{
        .SyncBefore = m_physicalPoolSync,
        .SyncAfter = syncAfter,
        .AccessBefore = m_physicalPoolAccess,
        .AccessAfter = accessAfter,
        .LayoutBefore = m_physicalPoolLayout,
        .LayoutAfter = layoutAfter,
        .pResource = m_physicalPoolAlloc->GetResource(),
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
    const D3D12_BARRIER_GROUP group{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 1,
        .pTextureBarriers = &barrier,
    };
    commandList->Barrier(1, &group);
    m_physicalPoolLayout = layoutAfter;
    m_physicalPoolSync = syncAfter;
    m_physicalPoolAccess = accessAfter;
}

EternaShadowSceneBindings EternaShadowMap::BeginFrame(
    uint32_t backBufferIndex,
    const Camera& camera,
    const SunLightSettings& sunSettings,
    const EternaPolyScene& scene,
    uint32_t screenWidth,
    uint32_t screenHeight,
    ShadowQuality sunShadowQuality,
    ShadowQuality localShadowQuality,
    uint32_t localShadowViewsSrvIndex,
    uint32_t activeLocalViewCount,
    bool localInvalidateAll,
    bool enablePcss) {
    m_executedThisFrame = false;
    const bool sunEnabled = (sunShadowQuality != ShadowQuality::Off);
    const bool localEnabled = (localShadowQuality != ShadowQuality::Off && activeLocalViewCount > 0u);
    const bool anyEnabled = sunEnabled || localEnabled;
    if (!m_initialized || !anyEnabled || screenWidth == 0 || screenHeight == 0) {
        m_lastFrameEnabled = false;
        m_activeLocalViewCount = 0u;
        m_sunQuality = sunShadowQuality;
        m_localQuality = localShadowQuality;
        return EternaShadowSceneBindings{};
    }

    const uint32_t slot = backBufferIndex % kFrameCount;
    if (m_statsReadbackValid[slot] && m_statsReadbackMapped[slot]) {
        const uint32_t* ctrs = reinterpret_cast<const uint32_t*>(m_statsReadbackMapped[slot]);
        m_lastStats = EternaShadowStats{
            .requestedPages = ctrs[kEternaShadowCtrRequestedPages],
            .cachedHits = ctrs[kEternaShadowCtrCachedHits],
            .dirtyPages = ctrs[kEternaShadowCtrDirtyPages],
            .sunDirtyPages = ctrs[kEternaShadowCtrSunDirtyPages],
            .opaqueClusters = ctrs[kEternaShadowCtrOpaqueClusters],
            .maskClusters = ctrs[kEternaShadowCtrMaskClusters],
            .localRequestedPages = ctrs[kEternaShadowCtrLocalReqPages],
            .localCachedHits = ctrs[kEternaShadowCtrLocalCachedHits],
            .localDirtyPages = ctrs[kEternaShadowCtrLocalDirtyPages],
            .localAllocFails = ctrs[kEternaShadowCtrLocalAllocFails],
            .localOpaqueClusters = ctrs[kEternaShadowCtrLocalOpaqueClusters],
            .localMaskClusters = ctrs[kEternaShadowCtrLocalMaskClusters],
            .activeLocalViews = m_activeLocalViewCount,
            .valid = true,
        };
        m_statsReadbackValid[slot] = false;
    }

    ++m_frameId;
    if (m_frameId == 0) {
        m_frameId = 1;
    }
    m_currPageTableIdx = 1u - m_currPageTableIdx;
    m_screenWidth = screenWidth;
    m_screenHeight = screenHeight;

    const SunShadowTierConfig sunTier = GetSunShadowTierConfig(sunShadowQuality);
    const LocalShadowTierConfig localTier = GetLocalShadowTierConfig(localShadowQuality);

    const bool wasReady = m_hasPrevState && m_lastFrameEnabled;
    const bool sunQualityChanged = wasReady && (m_sunQuality != sunShadowQuality);
    const bool localQualityChanged = wasReady && (m_localQuality != localShadowQuality);

    const DirectX::XMFLOAT3 sunDir = sunSettings.ComputeDirection();
    const bool sunChanged = m_hasPrevState && (Dot3(sunDir, m_prevSunDir) < 0.999999f);
    const bool invalidateSun = (!wasReady || sunChanged || sunQualityChanged || !sunEnabled);
    const bool invalidateLocal = (!wasReady || localInvalidateAll || localQualityChanged || !localEnabled);

    EternaShadowFrameConstantsData fc{};
    DirectX::XMFLOAT3 lr{}, lu{}, lf{};
    std::array<EternaShadowPageOrigin, kClipmapLevels> newOrigins{};
    BuildClipmapLevels(
        sunDir,
        camera.GetPosition(),
        scene.GetBoundsCenter(),
        scene.GetBoundsRadius(),
        m_prevOrigins,
        !invalidateSun,
        fc.clipmaps,
        newOrigins,
        lr,
        lu,
        lf,
        fc.depthOriginZ,
        fc.depthHalfRange,
        sunEnabled ? sunTier.baseClipmapExtent : kBaseClipmapExtent);

    m_prevOrigins = newOrigins;
    m_prevSunDir = sunDir;
    m_sunQuality = sunShadowQuality;
    m_localQuality = localShadowQuality;
    m_hasPrevState = true;
    m_lastFrameEnabled = true;

    const DirectX::XMFLOAT3 camPos = camera.GetPosition();
    DirectX::XMFLOAT4X4 proj{};
    DirectX::XMStoreFloat4x4(&proj, camera.GetProjectionMatrix());
    const float proj11 = std::max(std::abs(proj._22), 0.1f);

    fc.lightRight = DirectX::XMFLOAT4{ lr.x, lr.y, lr.z, 0.0f };
    fc.lightUp = DirectX::XMFLOAT4{ lu.x, lu.y, lu.z, 0.0f };
    fc.lightForward = DirectX::XMFLOAT4{ lf.x, lf.y, lf.z, 0.0f };
    fc.cameraPos = DirectX::XMFLOAT4{ camPos.x, camPos.y, camPos.z, 1.0f };
    fc.pixelFootprintScale = (2.0f / proj11) / static_cast<float>(screenHeight);
    fc.shadowErrorThresholdPx = sunEnabled ? sunTier.errorThresholdPx : 2.0f;
    fc.screenWidth = screenWidth;
    fc.screenHeight = screenHeight;
    fc.frameId = m_frameId;
    fc.invalidateAll = invalidateSun ? 1u : 0u;
    fc.instanceCount = scene.GetInstanceCount();
    fc.pageSizeBytes = kEternaPolyPageSizeBytes;
    fc.maxBvhQueue = kMaxBvhQueueCapacity;
    fc.maxCandidateGroups = kMaxCandidateGroupCapacity;
    fc.maxDrawClusters = kMaxDrawClusterCapacity;
    fc.shadowCmpSamplerIndex = m_shadowCmpSamplerIndex;
    fc.twoTanSunRadius = 2.0f * std::tan(std::max(sunSettings.angularRadius, 0.001f));
    fc.localShadowViewsSrvIndex = localShadowViewsSrvIndex;
    fc.activeLocalViewCount = localEnabled ? std::min(activeLocalViewCount, kMaxLocalShadowViews) : 0u;
    fc.localInvalidateAll = invalidateLocal ? 1u : 0u;
    fc.localShadowErrorThresholdPx = localEnabled ? localTier.errorThresholdPx : 2.0f;
    fc.activeClipmapLevels = sunEnabled ? sunTier.activeClipmapLevels : 0u;
    fc.sunFilterMode = (!enablePcss && sunTier.filterMode >= kShadowFilterPcssHigh)
        ? kShadowFilterPcf8
        : sunTier.filterMode;
    fc.sunPageMargin = static_cast<uint32_t>(std::max(0, sunTier.pageMarginTexels));
    fc.sunPhysPageBudget = sunTier.physicalPageBudget;
    fc.sunFadeStartRatio = sunTier.fadeStartRatio;
    fc.sunSearchMaxWorld = sunTier.searchMaxWorld;
    fc.localFilterMode = (!enablePcss && localTier.filterMode >= kShadowFilterPcssHigh)
        ? kShadowFilterPcf4
        : localTier.filterMode;
    fc.localPageMargin = static_cast<uint32_t>(std::max(0, localTier.pageMarginTexels));
    fc.localPhysPageBudget = localTier.physicalPageBudget;
    fc.localMarkStridePx = std::max(1u, localTier.markStridePx);
    fc.localDirtyViewIndicesSrvIndex = m_localDirtyViewIndicesBuffer.srvIndex;
    fc.localPcssMinVirtualSize = enablePcss ? localTier.pcssMinVirtualSize : 0u;
    m_activeLocalViewCount = fc.activeLocalViewCount;

    std::memcpy(m_frameConstantsMapped[slot], &fc, sizeof(fc));
    m_currentCbvIndex = m_frameConstantsCbvIndices[slot];

    return EternaShadowSceneBindings{
        .cbvIndex = m_currentCbvIndex,
        .pageTableSrvIndex = m_pageTableBuffers[m_currPageTableIdx].srvIndex,
        .physicalPoolSrvIndex = m_physicalPoolSrvIndex,
        .flags = kFlagEnabled,
    };
}

void EternaShadowMap::Execute(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    uint32_t sceneCbvIndex,
    uint32_t depthSrvIndex,
    const EternaPolyScene& scene) {
    const bool sunEnabled = (m_sunQuality != ShadowQuality::Off);
    const bool localEnabled = (m_localQuality != ShadowQuality::Off && m_activeLocalViewCount > 0u);
    if (!m_initialized || (!sunEnabled && !localEnabled) || m_currentCbvIndex == Dx12Context::kInvalidDescriptorIndex) {
        return;
    }

    const LocalShadowTierConfig localTier = GetLocalShadowTierConfig(m_localQuality);

    GpuBuffer& prevPT = m_pageTableBuffers[1u - m_currPageTableIdx];
    GpuBuffer& currPT = m_pageTableBuffers[m_currPageTableIdx];

    commandList->SetComputeRootSignature(rootSignature);

    const EternaShadowPagesRootConstants pageRc{
        .sceneCbvIndex = sceneCbvIndex,
        .eternaShadowCbvIndex = m_currentCbvIndex,
        .depthSrvIndex = depthSrvIndex,
        .prevPageTableSrvIndex = prevPT.srvIndex,
        .currPageTableUavIndex = currPT.uavIndex,
        .physMetaUavIndex = m_physMetaBuffer.uavIndex,
        .freeListUavIndex = m_freeListBuffer.uavIndex,
        .evictListUavIndex = m_evictListBuffer.uavIndex,
        .dirtyPagesUavIndex = m_dirtyPagesBuffer.uavIndex,
        .countersUavIndex = m_countersBuffer.uavIndex,
        .physicalPoolUavIndex = m_physicalPoolUavIndex,
        .indirectArgsUavIndex = m_indirectArgsBuffer.uavIndex,
        .dirtyRowMasksUavIndex = m_dirtyRowMasksBuffer.uavIndex,
        .levelDirtyFlagsUavIndex = m_levelDirtyFlagsBuffer.uavIndex,
        .reserved0 = (sunEnabled ? 1u : 0u) | (localEnabled ? 2u : 0u),
        .reserved1 = 0u,
    };

    // 1. Batch pre-transitions for ClearCounters & CacheShift (disjoint buffers, zero barrier between them)
    TransitionBuffers(commandList, {
        { &m_countersBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &m_levelDirtyFlagsBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &m_localViewDirtyFlagsBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &m_localDirtyMasksBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &m_localDirtyViewIndicesBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &prevPT, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, false },
        { &currPT, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &m_physMetaBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
    });
    commandList->SetPipelineState(m_clearCountersPso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &pageRc, 0);
    commandList->Dispatch(1, 1, 1);

    // 2. Cache shift from previous page table (skip disabled domains entirely!)
    if (sunEnabled) {
        commandList->SetPipelineState(m_cacheShiftPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &pageRc, 0);
        commandList->Dispatch(kPagesPerAxis / 8u, kPagesPerAxis / 8u, kClipmapLevels);
    }
    if (localEnabled) {
        // Sub-pass 0: coalesced 1D clear of the compact 16K-entry local page table (64 KB)
        EternaShadowPagesRootConstants localShiftRc = pageRc;
        localShiftRc.reserved1 = 0u;
        commandList->SetPipelineState(m_localCacheShiftPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &localShiftRc, 0);
        commandList->Dispatch((kLocalVirtualPages + 63u) / 64u, 1, 1);

        TransitionBuffer(commandList, currPT, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true);
        // Sub-pass 1: copy retained active views from prevPageTable -> currPageTable
        localShiftRc.reserved1 = 1u;
        commandList->SetComputeRoot32BitConstants(0, 16, &localShiftRc, 0);
        commandList->Dispatch(1, 1, m_activeLocalViewCount);
    }

    // 3. Mark requested pages from resolved screen depth buffer (sun + local mark disjoint virtual ranges)
    TransitionBuffer(commandList, currPT, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true);
    if (sunEnabled) {
        commandList->SetPipelineState(m_markPagesPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &pageRc, 0);
        commandList->Dispatch((m_screenWidth + 15u) / 16u, (m_screenHeight + 15u) / 16u, 1);
    }
    if (localEnabled) {
        const uint32_t stride = std::max(1u, localTier.markStridePx);
        const uint32_t groupSpan = (stride == 1u) ? 16u : (stride * 8u); // 2x2 quad coalescing when stride == 1
        commandList->SetPipelineState(m_markLocalPagesPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &pageRc, 0);
        commandList->Dispatch((m_screenWidth + groupSpan - 1u) / groupSpan, (m_screenHeight + groupSpan - 1u) / groupSpan, 1);
    }

    // 4. Build free & evict lists independently per pool partition
    TransitionBuffers(commandList, {
        { &currPT, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &m_physMetaBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &m_countersBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &m_freeListBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &m_evictListBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
    });
    commandList->SetPipelineState(m_buildFreeListPso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &pageRc, 0);
    commandList->Dispatch((kMaxPhysicalPages + 63u) / 64u, 1, 1);

    // 5. Assign physical pages from each domain's dedicated pool partition
    //    Pass 0: Sun + high-priority local (128px base fallback & 1024px/dynamic hero views)
    //    Pass 1: Remaining local (256px & 512px views)
    TransitionBuffers(commandList, {
        { &m_freeListBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &m_evictListBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &m_countersBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &m_dirtyPagesBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
    });
    {
        EternaShadowPagesRootConstants assignRc = pageRc;
        assignRc.reserved1 = 0u;
        commandList->SetPipelineState(m_assignPagesPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &assignRc, 0);
        commandList->Dispatch((kTotalVirtualPages + 63u) / 64u, 1, 1);
        if (localEnabled) {
            TransitionBuffers(commandList, {
                { &currPT, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
                { &m_countersBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
                { &m_dirtyPagesBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
            });
            assignRc.reserved1 = 1u;
            commandList->SetComputeRoot32BitConstants(0, 16, &assignRc, 0);
            commandList->Dispatch((kLocalVirtualPages + 63u) / 64u, 1, 1);
        }
    }

    // 6. Build clear-dirty indirect args (works even when sunEnabled == false) + compact dirty-page bitmasks
    TransitionBuffers(commandList, {
        { &currPT, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &m_countersBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &m_indirectArgsBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &m_dirtyRowMasksBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &m_levelDirtyFlagsBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
    });
    commandList->SetPipelineState(m_buildClearIndPso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &pageRc, 0);
    commandList->Dispatch(1, 1, 1);

    if (sunEnabled) {
        commandList->SetPipelineState(m_buildDirtyMaskPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &pageRc, 0);
        commandList->Dispatch(1, 1, 1);
    }

    if (localEnabled) {
        EternaShadowPagesRootConstants localPageRc = pageRc;
        localPageRc.dirtyRowMasksUavIndex = m_localDirtyMasksBuffer.uavIndex;
        localPageRc.levelDirtyFlagsUavIndex = m_localViewDirtyFlagsBuffer.uavIndex;
        localPageRc.reserved0 = m_localDirtyViewIndicesBuffer.uavIndex;
        commandList->SetPipelineState(m_buildLocalDirtyMaskPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &localPageRc, 0);
        commandList->Dispatch((m_activeLocalViewCount + 63u) / 64u, 1, 1);
    }

    // 7. Clear dirty physical pages
    TransitionBuffers(commandList, {
        { &m_indirectArgsBuffer, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT, false },
        { &m_dirtyPagesBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &m_dirtyRowMasksBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, false },
        { &m_levelDirtyFlagsBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, false },
        { &m_bvhQueueA, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &m_bvhQueueB, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &m_candidateGroups, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &m_opaqueDrawQueue, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        { &m_alphaMaskDrawQueue, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
    });
    TransitionPhysicalPool(commandList, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true);
    commandList->SetPipelineState(m_clearDirtyPso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &pageRc, 0);
    commandList->ExecuteIndirect(m_dispatchCmdSig.Get(), 1, m_indirectArgsBuffer.allocation->GetResource(), 0, nullptr, 0);

    // 8. GPU-driven EternaPoly sun shadow culling + rasterization (skipped entirely when sun shadows Off)
    EternaShadowCullRootConstants cullRc{
        .eternaShadowCbvIndex = m_currentCbvIndex,
        .instancesSrvIndex = scene.GetInstancesSrvIndex(),
        .primInfoSrvIndex = scene.GetPrimInfoSrvIndex(),
        .bvhNodesSrvIndex = scene.GetBvhNodesSrvIndex(),
        .groupsSrvIndex = scene.GetGroupsSrvIndex(),
        .clustersSrvIndex = scene.GetClustersSrvIndex(),
        .groupResidencySrvIndex = scene.GetGroupResidencySrvIndex(),
        .dirtyRowMasksSrvIndex = m_dirtyRowMasksBuffer.srvIndex,
        .levelDirtyFlagsSrvIndex = m_levelDirtyFlagsBuffer.srvIndex,
        .srcQueueUavIndex = m_bvhQueueA.uavIndex,
        .dstQueueUavIndex = m_bvhQueueA.uavIndex,
        .candidateGroupsUavIndex = m_candidateGroups.uavIndex,
        .opaqueDrawQueueUavIndex = m_opaqueDrawQueue.uavIndex,
        .maskDrawQueueUavIndex = m_alphaMaskDrawQueue.uavIndex,
        .countersUavIndex = m_countersBuffer.uavIndex,
        .auxIndex = 0u,
    };

    const EternaShadowRasterRootConstants opqRc{
        .eternaShadowCbvIndex = m_currentCbvIndex,
        .pagePoolSrvIndex = scene.GetPagePoolSrvIndex(),
        .pageTableSrvIndex = scene.GetPageTableSrvIndex(),
        .clustersSrvIndex = scene.GetClustersSrvIndex(),
        .instancesSrvIndex = scene.GetInstancesSrvIndex(),
        .drawQueueSrvIndex = m_opaqueDrawQueue.srvIndex,
        .materialsSrvIndex = scene.GetMaterialsSrvIndex(),
        .pageTableUavOrSrvIndex = currPT.srvIndex,
        .physicalPoolUavIndex = m_physicalPoolUavIndex,
        .countersSrvIndex = m_countersBuffer.srvIndex,
        .counterIndex = kEternaShadowCtrOpaqueClusters,
        .reserved0 = 0u,
        .reserved1 = {},
    };

    const uint32_t maxDepth = std::max(1u, scene.GetMaxBvhTreeDepth());

    if (sunEnabled && scene.GetInstanceCount() > 0u) {
        commandList->SetPipelineState(m_instanceCullPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &cullRc, 0);
        commandList->ExecuteIndirect(m_dispatchCmdSig.Get(), 1, m_indirectArgsBuffer.allocation->GetResource(), 6u * 12u, nullptr, 0);

        for (uint32_t level = 0; level < maxDepth; ++level) {
            const bool srcIsB = (level & 1u) != 0u;
            TransitionBuffers(commandList, {
                { &m_countersBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
                { &m_indirectArgsBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
            });
            cullRc.srcQueueUavIndex = srcIsB ? 2u : 1u;
            cullRc.auxIndex = m_indirectArgsBuffer.uavIndex;
            commandList->SetPipelineState(m_buildIndirectPso.Get());
            commandList->SetComputeRoot32BitConstants(0, 16, &cullRc, 0);
            commandList->Dispatch(1, 1, 1);

            TransitionBuffers(commandList, {
                { &m_indirectArgsBuffer, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT, false },
                { &m_bvhQueueA, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
                { &m_bvhQueueB, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
                { &m_candidateGroups, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
            });
            cullRc.srcQueueUavIndex = srcIsB ? m_bvhQueueB.uavIndex : m_bvhQueueA.uavIndex;
            cullRc.dstQueueUavIndex = srcIsB ? m_bvhQueueA.uavIndex : m_bvhQueueB.uavIndex;
            cullRc.auxIndex = srcIsB ? 1u : 0u;
            commandList->SetPipelineState(m_bvhTraversePso.Get());
            commandList->SetComputeRoot32BitConstants(0, 16, &cullRc, 0);
            const UINT64 argOffset = static_cast<UINT64>(srcIsB ? 2u : 1u) * 12u;
            commandList->ExecuteIndirect(m_dispatchCmdSig.Get(), 1, m_indirectArgsBuffer.allocation->GetResource(), argOffset, nullptr, 0);
        }

        TransitionBuffers(commandList, {
            { &m_countersBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
            { &m_indirectArgsBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        });
        cullRc.srcQueueUavIndex = 0u;
        cullRc.auxIndex = m_indirectArgsBuffer.uavIndex;
        commandList->SetPipelineState(m_buildIndirectPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &cullRc, 0);
        commandList->Dispatch(1, 1, 1);

        TransitionBuffers(commandList, {
            { &m_indirectArgsBuffer, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT, false },
            { &m_candidateGroups, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        });
        commandList->SetPipelineState(m_groupCutPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &cullRc, 0);
        commandList->ExecuteIndirect(m_dispatchCmdSig.Get(), 1, m_indirectArgsBuffer.allocation->GetResource(), 3u * 12u, nullptr, 0);

        TransitionBuffers(commandList, {
            { &m_countersBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
            { &m_indirectArgsBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        });
        commandList->SetPipelineState(m_buildIndirectPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &cullRc, 0);
        commandList->Dispatch(1, 1, 1);

        TransitionBuffers(commandList, {
            { &m_indirectArgsBuffer, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT, false },
            { &m_countersBuffer, D3D12_BARRIER_SYNC_VERTEX_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, false },
            { &m_opaqueDrawQueue, D3D12_BARRIER_SYNC_VERTEX_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, false },
            { &m_alphaMaskDrawQueue, D3D12_BARRIER_SYNC_VERTEX_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, false },
            { &currPT, D3D12_BARRIER_SYNC_PIXEL_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, false },
        });
        TransitionPhysicalPool(commandList, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_PIXEL_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

        const D3D12_VIEWPORT vp{ 0.0f, 0.0f, static_cast<float>(kVirtualSize), static_cast<float>(kVirtualSize), 0.0f, 1.0f };
        const D3D12_RECT scissor{ 0, 0, static_cast<LONG>(kVirtualSize), static_cast<LONG>(kVirtualSize) };
        commandList->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
        commandList->RSSetViewports(1, &vp);
        commandList->RSSetScissorRects(1, &scissor);
        commandList->SetGraphicsRootSignature(rootSignature);

        commandList->SetPipelineState(m_rasterOpaquePso.Get());
        commandList->SetGraphicsRoot32BitConstants(0, 16, &opqRc, 0);
        commandList->ExecuteIndirect(m_dispatchMeshCmdSig.Get(), 1, m_indirectArgsBuffer.allocation->GetResource(), 4u * 12u, nullptr, 0);

        EternaShadowRasterRootConstants maskRc = opqRc;
        maskRc.drawQueueSrvIndex = m_alphaMaskDrawQueue.srvIndex;
        maskRc.counterIndex = kEternaShadowCtrMaskClusters;
        commandList->SetPipelineState(m_rasterMaskPso.Get());
        commandList->SetGraphicsRoot32BitConstants(0, 16, &maskRc, 0);
        commandList->ExecuteIndirect(m_dispatchMeshCmdSig.Get(), 1, m_indirectArgsBuffer.allocation->GetResource(), 5u * 12u, nullptr, 0);
    }

    // 10b. Local perspective light shadow cull + UAV-only HW raster (128/256/512/1024 virtual, SV_ClipDistance0)
    if (localEnabled && scene.GetInstanceCount() > 0u) {
        TransitionBuffers(commandList, {
            { &m_localDirtyMasksBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, false },
            { &m_localViewDirtyFlagsBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, false },
            { &m_localDirtyViewIndicesBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, false },
            { &m_bvhQueueA, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
            { &m_bvhQueueB, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
            { &m_candidateGroups, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
            { &m_opaqueDrawQueue, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
            { &m_alphaMaskDrawQueue, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
            { &m_countersBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
            { &currPT, D3D12_BARRIER_SYNC_PIXEL_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, false },
        });

        EternaShadowCullRootConstants localCullRc = cullRc;
        localCullRc.dirtyRowMasksSrvIndex = m_localDirtyMasksBuffer.srvIndex;
        localCullRc.levelDirtyFlagsSrvIndex = m_localViewDirtyFlagsBuffer.srvIndex;
        localCullRc.srcQueueUavIndex = m_bvhQueueA.uavIndex;
        localCullRc.dstQueueUavIndex = m_bvhQueueA.uavIndex;
        localCullRc.auxIndex = 0u;

        commandList->SetComputeRootSignature(rootSignature);
        commandList->SetPipelineState(m_localInstanceCullPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &localCullRc, 0);
        commandList->ExecuteIndirect(m_dispatchCmdSig.Get(), 1, m_indirectArgsBuffer.allocation->GetResource(), 12u * 12u, nullptr, 0);

        for (uint32_t level = 0; level < maxDepth; ++level) {
            const bool srcIsB = (level & 1u) != 0u;
            TransitionBuffers(commandList, {
                { &m_countersBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
                { &m_indirectArgsBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
            });
            localCullRc.srcQueueUavIndex = srcIsB ? 2u : 1u;
            localCullRc.auxIndex = m_indirectArgsBuffer.uavIndex;
            commandList->SetPipelineState(m_localBuildIndirectPso.Get());
            commandList->SetComputeRoot32BitConstants(0, 16, &localCullRc, 0);
            commandList->Dispatch(1, 1, 1);

            TransitionBuffers(commandList, {
                { &m_indirectArgsBuffer, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT, false },
                { &m_bvhQueueA, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
                { &m_bvhQueueB, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
                { &m_candidateGroups, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
            });
            localCullRc.srcQueueUavIndex = srcIsB ? m_bvhQueueB.uavIndex : m_bvhQueueA.uavIndex;
            localCullRc.dstQueueUavIndex = srcIsB ? m_bvhQueueA.uavIndex : m_bvhQueueB.uavIndex;
            localCullRc.auxIndex = srcIsB ? 1u : 0u;
            commandList->SetPipelineState(m_localBvhTraversePso.Get());
            commandList->SetComputeRoot32BitConstants(0, 16, &localCullRc, 0);
            const UINT64 argOffset = static_cast<UINT64>(srcIsB ? 8u : 7u) * 12u;
            commandList->ExecuteIndirect(m_dispatchCmdSig.Get(), 1, m_indirectArgsBuffer.allocation->GetResource(), argOffset, nullptr, 0);
        }

        TransitionBuffers(commandList, {
            { &m_countersBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
            { &m_indirectArgsBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        });
        localCullRc.srcQueueUavIndex = 0u;
        localCullRc.auxIndex = m_indirectArgsBuffer.uavIndex;
        commandList->SetPipelineState(m_localBuildIndirectPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &localCullRc, 0);
        commandList->Dispatch(1, 1, 1);

        TransitionBuffers(commandList, {
            { &m_indirectArgsBuffer, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT, false },
            { &m_candidateGroups, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        });
        commandList->SetPipelineState(m_localGroupCutPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &localCullRc, 0);
        commandList->ExecuteIndirect(m_dispatchCmdSig.Get(), 1, m_indirectArgsBuffer.allocation->GetResource(), 9u * 12u, nullptr, 0);

        TransitionBuffers(commandList, {
            { &m_countersBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
            { &m_indirectArgsBuffer, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true },
        });
        commandList->SetPipelineState(m_localBuildIndirectPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &localCullRc, 0);
        commandList->Dispatch(1, 1, 1);

        TransitionBuffers(commandList, {
            { &m_indirectArgsBuffer, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT, D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT, false },
            { &m_countersBuffer, D3D12_BARRIER_SYNC_VERTEX_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, false },
            { &m_opaqueDrawQueue, D3D12_BARRIER_SYNC_VERTEX_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, false },
            { &m_alphaMaskDrawQueue, D3D12_BARRIER_SYNC_VERTEX_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE, false },
        });
        TransitionPhysicalPool(commandList, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_PIXEL_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, true);

        const D3D12_VIEWPORT localVp{ 0.0f, 0.0f, static_cast<float>(kLocalVirtualSize), static_cast<float>(kLocalVirtualSize), 0.0f, 1.0f };
        const D3D12_RECT localScissor{ 0, 0, static_cast<LONG>(kLocalVirtualSize), static_cast<LONG>(kLocalVirtualSize) };
        commandList->OMSetRenderTargets(0, nullptr, FALSE, nullptr);
        commandList->RSSetViewports(1, &localVp);
        commandList->RSSetScissorRects(1, &localScissor);
        commandList->SetGraphicsRootSignature(rootSignature);

        EternaShadowRasterRootConstants localOpqRc = opqRc;
        localOpqRc.counterIndex = kEternaShadowCtrLocalOpaqueClusters;
        commandList->SetPipelineState(m_localRasterOpaquePso.Get());
        commandList->SetGraphicsRoot32BitConstants(0, 16, &localOpqRc, 0);
        commandList->ExecuteIndirect(m_dispatchMeshCmdSig.Get(), 1, m_indirectArgsBuffer.allocation->GetResource(), 10u * 12u, nullptr, 0);

        EternaShadowRasterRootConstants localMaskRc = localOpqRc;
        localMaskRc.drawQueueSrvIndex = m_alphaMaskDrawQueue.srvIndex;
        localMaskRc.counterIndex = kEternaShadowCtrLocalMaskClusters;
        commandList->SetPipelineState(m_localRasterMaskPso.Get());
        commandList->SetGraphicsRoot32BitConstants(0, 16, &localMaskRc, 0);
        commandList->ExecuteIndirect(m_dispatchMeshCmdSig.Get(), 1, m_indirectArgsBuffer.allocation->GetResource(), 11u * 12u, nullptr, 0);
    }

    // 11. Transition physical pool & current page table to SHADER_RESOURCE for VisShadeCS + AlphaBlendPS
    TransitionPhysicalPool(
        commandList,
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_PIXEL_SHADING,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
    TransitionBuffer(
        commandList,
        currPT,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_PIXEL_SHADING,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE);

    m_executedThisFrame = true;
}

void EternaShadowMap::RecordStatsReadback(ID3D12GraphicsCommandList10* commandList, uint32_t backBufferIndex) {
    if (!m_initialized || !m_executedThisFrame) {
        return;
    }
    const uint32_t slot = backBufferIndex % kFrameCount;
    if (!m_statsReadbackAlloc[slot]) {
        return;
    }

    TransitionBuffer(commandList, m_countersBuffer, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE);
    const D3D12_BUFFER_BARRIER rbBarrier{
        .SyncBefore = m_statsReadbackUsedOnce[slot] ? D3D12_BARRIER_SYNC_COPY : D3D12_BARRIER_SYNC_NONE,
        .SyncAfter = D3D12_BARRIER_SYNC_COPY,
        .AccessBefore = m_statsReadbackUsedOnce[slot] ? D3D12_BARRIER_ACCESS_COPY_DEST : D3D12_BARRIER_ACCESS_NO_ACCESS,
        .AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST,
        .pResource = m_statsReadbackAlloc[slot]->GetResource(),
        .Offset = 0,
        .Size = UINT64_MAX,
    };
    const D3D12_BARRIER_GROUP rbGroup{
        .Type = D3D12_BARRIER_TYPE_BUFFER,
        .NumBarriers = 1,
        .pBufferBarriers = &rbBarrier,
    };
    commandList->Barrier(1, &rbGroup);
    commandList->CopyBufferRegion(
        m_statsReadbackAlloc[slot]->GetResource(),
        0,
        m_countersBuffer.allocation->GetResource(),
        0,
        static_cast<UINT64>(kCounterCount) * sizeof(uint32_t));
    m_statsReadbackUsedOnce[slot] = true;
    m_statsReadbackValid[slot] = true;
}
