#include "RestirGiReflections.hpp"

#include "Camera.hpp"
#include "Dx12Context.hpp"
#include "DxrAoShadows.hpp"
#include "GpuProfiler.hpp"
#include "HdrPipeline.hpp"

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

constexpr UINT64 kAlignedRestirCbSize =
    (sizeof(RestirConstantsData) + D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT - 1u) &
    ~(static_cast<UINT64>(D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT) - 1u);

constexpr uint32_t kRestirFlagHistoryValid       = 1u << 0u;
constexpr uint32_t kRestirFlagPrevRadianceValid  = 1u << 1u;
constexpr uint32_t kRestirFlagEnableGi           = 1u << 2u;
constexpr uint32_t kRestirFlagEnableRefl         = 1u << 3u;
constexpr uint32_t kRestirFlagDxrActive          = 1u << 4u;
constexpr uint32_t kRestirFlagPrevRadianceFresh  = 1u << 5u;

uint32_t ComputeGroups8(uint32_t dim) noexcept {
    return (dim + 7u) / 8u;
}

uint32_t ComputeGroups16(uint32_t dim) noexcept {
    return (dim + 15u) / 16u;
}

uint32_t ComputePyramidMipCount(uint32_t width, uint32_t height, uint32_t maxMips) noexcept {
    uint32_t count = 1u;
    uint32_t w = width;
    uint32_t h = height;
    while (count < maxMips && (w > 1u || h > 1u)) {
        w = std::max(1u, w >> 1u);
        h = std::max(1u, h >> 1u);
        ++count;
    }
    return count;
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
        std::fprintf(stderr, "[RESTIR ERROR] Failed to open shader binary: %s\n", filePath.string().c_str());
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size <= 0) {
        std::fprintf(stderr, "[RESTIR ERROR] Shader binary is empty: %s\n", filePath.string().c_str());
        return false;
    }
    outBytes.resize(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(outBytes.data()), size)) {
        std::fprintf(stderr, "[RESTIR ERROR] Failed to read shader binary: %s\n", filePath.string().c_str());
        return false;
    }
    return true;
}

bool CreateComputePso(
    Dx12Context& dx12,
    const wchar_t* filename,
    const wchar_t* debugName,
    Microsoft::WRL::ComPtr<ID3D12PipelineState>& outPso) {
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
        std::fprintf(stderr, "[RESTIR ERROR] CreatePipelineState(%ls) failed (0x%08lX)\n", debugName, static_cast<unsigned long>(hr));
        return false;
    }
    outPso->SetName(debugName);
    return true;
}

} // namespace

RestirGiReflections::~RestirGiReflections() {
    m_buildMaxHzbPso.Reset();
    m_buildMaxHzbTailPso.Reset();
    m_buildRadianceMipPso.Reset();
    m_giInitialSsPso.Reset();
    m_giSpatialSsPso.Reset();
    m_reflInitialSsPso.Reset();
    m_reflSpatialSsPso.Reset();
    for (auto& p : m_giDenoisePso) { p.Reset(); }
    for (auto& p : m_reflDenoisePso) { p.Reset(); }
    for (auto& p : m_fusedDenoisePso) { p.Reset(); }
    m_giInitialDxrPso.Reset();
    m_giSpatialDxrPso.Reset();
    m_reflInitialDxrPso.Reset();
    m_reflSpatialDxrPso.Reset();

    m_maxHzb.allocation.Reset();
    m_prevRadiance.allocation.Reset();
    for (auto& t : m_traceDepthNormal) { t.allocation.Reset(); }
    for (auto& b : m_giReservoirs) { b.allocation.Reset(); }
    for (auto& b : m_reflReservoirs) { b.allocation.Reset(); }
    m_giRaw.allocation.Reset();
    for (auto& t : m_giHistory) { t.allocation.Reset(); }
    m_reflRaw.allocation.Reset();
    for (auto& t : m_reflHistory) { t.allocation.Reset(); }
    m_denoiseTemp.allocation.Reset();
    m_denoiseTempRefl.allocation.Reset();

    for (uint32_t i = 0; i < kFrameCount; ++i) {
        if (m_cbAlloc[i] && m_cbMapped[i]) {
            m_cbAlloc[i]->GetResource()->Unmap(0, nullptr);
            m_cbMapped[i] = nullptr;
        }
        m_cbAlloc[i].Reset();
    }
}

bool RestirGiReflections::Initialize(Dx12Context& dx12, uint32_t width, uint32_t height, uint32_t initialResShift) {
    Shutdown(dx12);
    if (width == 0u || height == 0u) {
        return false;
    }

    m_dxrSupported = DxrAoShadows::IsSupported(dx12.GetDevice());
    m_resShift = std::min(initialResShift, 2u);

    if (!CreatePipelines(dx12)) {
        Shutdown(dx12);
        return false;
    }
    if (!CreateConstantBuffers(dx12)) {
        Shutdown(dx12);
        return false;
    }
    if (!CreateFullResPyramids(dx12, width, height)) {
        Shutdown(dx12);
        return false;
    }

    const uint32_t traceW = std::max(1u, width >> m_resShift);
    const uint32_t traceH = std::max(1u, height >> m_resShift);
    if (!CreateTraceResources(dx12, traceW, traceH)) {
        Shutdown(dx12);
        return false;
    }

    m_width = width;
    m_height = height;
    m_traceWidth = traceW;
    m_traceHeight = traceH;
    m_currHistoryIdx = 0u;
    m_lastHistoryIdx = 0u;
    m_historyValid = false;
    m_prevRadianceValid = false;
    m_initialized = true;
    return true;
}

bool RestirGiReflections::Resize(Dx12Context& dx12, uint32_t width, uint32_t height) {
    if (!m_initialized || width == 0u || height == 0u) {
        return true;
    }
    if (width == m_width && height == m_height) {
        return true;
    }

    ReleaseTraceResources(dx12);
    ReleaseFullResPyramids(dx12);

    if (!CreateFullResPyramids(dx12, width, height)) {
        return false;
    }
    const uint32_t traceW = std::max(1u, width >> m_resShift);
    const uint32_t traceH = std::max(1u, height >> m_resShift);
    if (!CreateTraceResources(dx12, traceW, traceH)) {
        return false;
    }

    m_width = width;
    m_height = height;
    m_traceWidth = traceW;
    m_traceHeight = traceH;
    m_historyValid = false;
    m_prevRadianceValid = false;
    return true;
}

bool RestirGiReflections::SetResolutionShift(Dx12Context& dx12, uint32_t resShift) {
    const uint32_t clamped = std::min(resShift, 2u);
    if (!m_initialized || clamped == m_resShift) {
        return true;
    }
    if (!dx12.WaitForGpu()) {
        return false;
    }
    ReleaseTraceResources(dx12);
    m_resShift = clamped;
    const uint32_t traceW = std::max(1u, m_width >> m_resShift);
    const uint32_t traceH = std::max(1u, m_height >> m_resShift);
    if (!CreateTraceResources(dx12, traceW, traceH)) {
        return false;
    }
    m_traceWidth = traceW;
    m_traceHeight = traceH;
    m_historyValid = false;
    return true;
}

void RestirGiReflections::Shutdown(Dx12Context& dx12) {
    ReleaseTraceResources(dx12);
    ReleaseFullResPyramids(dx12);
    ReleaseConstantBuffers(dx12);

    m_buildMaxHzbPso.Reset();
    m_buildMaxHzbTailPso.Reset();
    m_buildRadianceMipPso.Reset();
    m_giInitialSsPso.Reset();
    m_giSpatialSsPso.Reset();
    m_reflInitialSsPso.Reset();
    m_reflSpatialSsPso.Reset();
    for (auto& p : m_giDenoisePso) { p.Reset(); }
    for (auto& p : m_reflDenoisePso) { p.Reset(); }
    for (auto& p : m_fusedDenoisePso) { p.Reset(); }
    m_giInitialDxrPso.Reset();
    m_giSpatialDxrPso.Reset();
    m_reflInitialDxrPso.Reset();
    m_reflSpatialDxrPso.Reset();

    m_width = 0u;
    m_height = 0u;
    m_traceWidth = 0u;
    m_traceHeight = 0u;
    m_historyValid = false;
    m_prevRadianceValid = false;
    m_dxrSupported = false;
    m_initialized = false;
}

bool RestirGiReflections::CreatePipelines(Dx12Context& dx12) {
    if (!CreateComputePso(dx12, L"restir_build_max_hzb.cs.dxil", L"RestirBuildMaxHzbCS", m_buildMaxHzbPso)) return false;
    if (!CreateComputePso(dx12, L"restir_build_max_hzb_tail.cs.dxil", L"RestirBuildMaxHzbTailCS", m_buildMaxHzbTailPso)) return false;
    if (!CreateComputePso(dx12, L"restir_build_radiance_mip.cs.dxil", L"RestirBuildRadianceMipCS", m_buildRadianceMipPso)) return false;
    if (!CreateComputePso(dx12, L"restir_gi_initial_ss.cs.dxil", L"RestirGiInitialTemporalSsCS", m_giInitialSsPso)) return false;
    if (!CreateComputePso(dx12, L"restir_gi_spatial_ss.cs.dxil", L"RestirGiSpatialSsCS", m_giSpatialSsPso)) return false;
    if (!CreateComputePso(dx12, L"restir_refl_initial_ss.cs.dxil", L"RestirReflInitialTemporalSsCS", m_reflInitialSsPso)) return false;
    if (!CreateComputePso(dx12, L"restir_refl_spatial_ss.cs.dxil", L"RestirReflSpatialSsCS", m_reflSpatialSsPso)) return false;
    if (!CreateComputePso(dx12, L"restir_denoise_gi_s1.cs.dxil",    L"RestirDenoiseGiS1CS",    m_giDenoisePso[0])) return false;
    if (!CreateComputePso(dx12, L"restir_denoise_gi_s2.cs.dxil",    L"RestirDenoiseGiS2CS",    m_giDenoisePso[1])) return false;
    if (!CreateComputePso(dx12, L"restir_denoise_gi_s4t.cs.dxil",   L"RestirDenoiseGiS4tCS",   m_giDenoisePso[2])) return false;
    if (!CreateComputePso(dx12, L"restir_denoise_refl_s1.cs.dxil",  L"RestirDenoiseReflS1CS",  m_reflDenoisePso[0])) return false;
    if (!CreateComputePso(dx12, L"restir_denoise_refl_s2.cs.dxil",  L"RestirDenoiseReflS2CS",  m_reflDenoisePso[1])) return false;
    if (!CreateComputePso(dx12, L"restir_denoise_refl_s4t.cs.dxil", L"RestirDenoiseReflS4tCS", m_reflDenoisePso[2])) return false;
    if (!CreateComputePso(dx12, L"restir_denoise_fused_s1.cs.dxil",  L"RestirDenoiseFusedS1CS",  m_fusedDenoisePso[0])) return false;
    if (!CreateComputePso(dx12, L"restir_denoise_fused_s2.cs.dxil",  L"RestirDenoiseFusedS2CS",  m_fusedDenoisePso[1])) return false;
    if (!CreateComputePso(dx12, L"restir_denoise_fused_s4t.cs.dxil", L"RestirDenoiseFusedS4tCS", m_fusedDenoisePso[2])) return false;

    if (m_dxrSupported) {
        if (!CreateComputePso(dx12, L"restir_gi_initial_dxr.cs.dxil", L"RestirGiInitialTemporalDxrCS", m_giInitialDxrPso)) return false;
        if (!CreateComputePso(dx12, L"restir_gi_spatial_dxr.cs.dxil", L"RestirGiSpatialDxrCS", m_giSpatialDxrPso)) return false;
        if (!CreateComputePso(dx12, L"restir_refl_initial_dxr.cs.dxil", L"RestirReflInitialTemporalDxrCS", m_reflInitialDxrPso)) return false;
        if (!CreateComputePso(dx12, L"restir_refl_spatial_dxr.cs.dxil", L"RestirReflSpatialDxrCS", m_reflSpatialDxrPso)) return false;
    }

    return true;
}

bool RestirGiReflections::CreateConstantBuffers(Dx12Context& dx12) {
    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();
    const D3D12_HEAP_TYPE heapType = allocator->IsGPUUploadHeapSupported()
        ? D3D12_HEAP_TYPE_GPU_UPLOAD
        : D3D12_HEAP_TYPE_UPLOAD;

    for (uint32_t i = 0; i < kFrameCount; ++i) {
        const D3D12_RESOURCE_DESC1 bufDesc = CD3DX12_RESOURCE_DESC1::Buffer(kAlignedRestirCbSize, D3D12_RESOURCE_FLAG_NONE);
        D3D12MA::ALLOCATION_DESC allocDesc{};
        allocDesc.HeapType = heapType;

        if (FAILED(allocator->CreateResource3(
                &allocDesc,
                &bufDesc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                nullptr,
                0,
                nullptr,
                m_cbAlloc[i].ReleaseAndGetAddressOf(),
                IID_NULL,
                nullptr))) {
            return false;
        }
        wchar_t name[64];
        swprintf_s(name, L"RestirConstantsCB_%u", i);
        m_cbAlloc[i]->GetResource()->SetName(name);

        const D3D12_RANGE readRange{ 0, 0 };
        if (FAILED(m_cbAlloc[i]->GetResource()->Map(0, &readRange, reinterpret_cast<void**>(&m_cbMapped[i])))) {
            return false;
        }

        m_cbvIndices[i] = dx12.AllocateBindlessSlot();
        if (m_cbvIndices[i] == Dx12Context::kInvalidDescriptorIndex) {
            return false;
        }
        D3D12_CONSTANT_BUFFER_VIEW_DESC cbvDesc{};
        cbvDesc.BufferLocation = m_cbAlloc[i]->GetResource()->GetGPUVirtualAddress();
        cbvDesc.SizeInBytes = static_cast<UINT>(kAlignedRestirCbSize);
        device->CreateConstantBufferView(&cbvDesc, dx12.GetBindlessCpuHandle(m_cbvIndices[i]));
    }
    return true;
}

void RestirGiReflections::ReleaseConstantBuffers(Dx12Context& dx12) {
    for (uint32_t i = 0; i < kFrameCount; ++i) {
        if (m_cbvIndices[i] != UINT32_MAX) {
            dx12.FreeBindlessSlot(m_cbvIndices[i]);
            m_cbvIndices[i] = UINT32_MAX;
        }
        if (m_cbAlloc[i] && m_cbMapped[i]) {
            m_cbAlloc[i]->GetResource()->Unmap(0, nullptr);
            m_cbMapped[i] = nullptr;
        }
        m_cbAlloc[i].Reset();
    }
}

bool RestirGiReflections::CreateSingleTexture(
    Dx12Context& dx12,
    TextureTarget& outTex,
    uint32_t width,
    uint32_t height,
    DXGI_FORMAT format,
    const wchar_t* debugName) {
    outTex = {};
    const D3D12_RESOURCE_DESC1 desc = CD3DX12_RESOURCE_DESC1::Tex2D(
        format, width, height, 1, 1, 1, 0, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    D3D12MA::ALLOCATION_DESC allocDesc{};
    allocDesc.HeapType = D3D12_HEAP_TYPE_DEFAULT;

    if (FAILED(dx12.GetAllocator()->CreateResource3(
            &allocDesc,
            &desc,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            nullptr,
            0,
            nullptr,
            outTex.allocation.ReleaseAndGetAddressOf(),
            IID_NULL,
            nullptr))) {
        std::fprintf(stderr, "[RESTIR ERROR] CreateResource3(%ls) failed.\n", debugName);
        return false;
    }
    ID3D12Resource* res = outTex.allocation->GetResource();
    res->SetName(debugName);
    outTex.layout = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    outTex.sync = D3D12_BARRIER_SYNC_NONE;
    outTex.access = D3D12_BARRIER_ACCESS_NO_ACCESS;

    outTex.srvIndex = dx12.AllocateBindlessSlot();
    outTex.uavIndex = dx12.AllocateBindlessSlot();
    if (outTex.srvIndex == Dx12Context::kInvalidDescriptorIndex ||
        outTex.uavIndex == Dx12Context::kInvalidDescriptorIndex) {
        ReleaseSingleTexture(dx12, outTex);
        return false;
    }

    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    srv.Format = format;
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.Texture2D.MipLevels = 1;
    dx12.GetDevice()->CreateShaderResourceView(res, &srv, dx12.GetBindlessCpuHandle(outTex.srvIndex));

    D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
    uav.Format = format;
    uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    dx12.GetDevice()->CreateUnorderedAccessView(res, nullptr, &uav, dx12.GetBindlessCpuHandle(outTex.uavIndex));
    return true;
}

void RestirGiReflections::ReleaseSingleTexture(Dx12Context& dx12, TextureTarget& tex) {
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
    tex.sync = D3D12_BARRIER_SYNC_NONE;
    tex.access = D3D12_BARRIER_ACCESS_NO_ACCESS;
}

bool RestirGiReflections::CreatePyramidTexture(
    Dx12Context& dx12,
    PyramidTarget& outPyr,
    uint32_t width,
    uint32_t height,
    DXGI_FORMAT format,
    uint32_t maxMips,
    const wchar_t* debugName) {
    outPyr = {};
    outPyr.mipUavIndices.fill(UINT32_MAX);
    const uint32_t mipCount = ComputePyramidMipCount(width, height, std::min(maxMips, kPyramidMips));

    const D3D12_RESOURCE_DESC1 desc = CD3DX12_RESOURCE_DESC1::Tex2D(
        format, width, height, 1, static_cast<UINT16>(mipCount), 1, 0, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    D3D12MA::ALLOCATION_DESC allocDesc{};
    allocDesc.HeapType = D3D12_HEAP_TYPE_DEFAULT;

    if (FAILED(dx12.GetAllocator()->CreateResource3(
            &allocDesc,
            &desc,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            nullptr,
            0,
            nullptr,
            outPyr.allocation.ReleaseAndGetAddressOf(),
            IID_NULL,
            nullptr))) {
        std::fprintf(stderr, "[RESTIR ERROR] CreateResource3(%ls) failed.\n", debugName);
        return false;
    }

    ID3D12Resource* res = outPyr.allocation->GetResource();
    res->SetName(debugName);
    outPyr.mipCount = mipCount;
    outPyr.layout = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    outPyr.sync = D3D12_BARRIER_SYNC_NONE;
    outPyr.access = D3D12_BARRIER_ACCESS_NO_ACCESS;

    outPyr.fullSrvIndex = dx12.AllocateBindlessSlot();
    if (outPyr.fullSrvIndex == Dx12Context::kInvalidDescriptorIndex) {
        ReleasePyramidTexture(dx12, outPyr);
        return false;
    }

    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    srv.Format = format;
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.Texture2D.MipLevels = mipCount;
    dx12.GetDevice()->CreateShaderResourceView(res, &srv, dx12.GetBindlessCpuHandle(outPyr.fullSrvIndex));

    for (uint32_t m = 0; m < mipCount; ++m) {
        outPyr.mipUavIndices[m] = dx12.AllocateBindlessSlot();
        if (outPyr.mipUavIndices[m] == Dx12Context::kInvalidDescriptorIndex) {
            ReleasePyramidTexture(dx12, outPyr);
            return false;
        }
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
        uav.Format = format;
        uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        uav.Texture2D.MipSlice = m;
        dx12.GetDevice()->CreateUnorderedAccessView(res, nullptr, &uav, dx12.GetBindlessCpuHandle(outPyr.mipUavIndices[m]));
    }
    if (mipCount > 4u) {
        outPyr.mip3SrvIndex = dx12.AllocateBindlessSlot();
        if (outPyr.mip3SrvIndex == Dx12Context::kInvalidDescriptorIndex) {
            ReleasePyramidTexture(dx12, outPyr);
            return false;
        }
        D3D12_SHADER_RESOURCE_VIEW_DESC m3srv{};
        m3srv.Format = format;
        m3srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        m3srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        m3srv.Texture2D.MostDetailedMip = 3;
        m3srv.Texture2D.MipLevels = 1;
        dx12.GetDevice()->CreateShaderResourceView(res, &m3srv, dx12.GetBindlessCpuHandle(outPyr.mip3SrvIndex));
    }
    return true;
}

void RestirGiReflections::ReleasePyramidTexture(Dx12Context& dx12, PyramidTarget& pyr) {
    if (pyr.fullSrvIndex != UINT32_MAX) {
        dx12.FreeBindlessSlot(pyr.fullSrvIndex);
        pyr.fullSrvIndex = UINT32_MAX;
    }
    if (pyr.mip3SrvIndex != UINT32_MAX) {
        dx12.FreeBindlessSlot(pyr.mip3SrvIndex);
        pyr.mip3SrvIndex = UINT32_MAX;
    }
    for (uint32_t& u : pyr.mipUavIndices) {
        if (u != UINT32_MAX) {
            dx12.FreeBindlessSlot(u);
            u = UINT32_MAX;
        }
    }
    pyr.allocation.Reset();
    pyr.mipCount = 0u;
    pyr.layout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    pyr.sync = D3D12_BARRIER_SYNC_NONE;
    pyr.access = D3D12_BARRIER_ACCESS_NO_ACCESS;
}

bool RestirGiReflections::CreateReservoirTexture(
    Dx12Context& dx12,
    ReservoirTexture& outTex,
    uint32_t width,
    uint32_t height,
    const wchar_t* debugName) {
    outTex = {};
    // Side-by-side (width * 2, height) keeps both uint4 halves in the exact same 32B/128B hardware cache line!
    const D3D12_RESOURCE_DESC1 desc = CD3DX12_RESOURCE_DESC1::Tex2D(
        DXGI_FORMAT_R32G32B32A32_UINT, width * 2u, height, 1, 1, 1, 0, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    D3D12MA::ALLOCATION_DESC allocDesc{};
    allocDesc.HeapType = D3D12_HEAP_TYPE_DEFAULT;

    if (FAILED(dx12.GetAllocator()->CreateResource3(
            &allocDesc,
            &desc,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            nullptr,
            0,
            nullptr,
            outTex.allocation.ReleaseAndGetAddressOf(),
            IID_NULL,
            nullptr))) {
        std::fprintf(stderr, "[RESTIR ERROR] CreateResource3(%ls) failed.\n", debugName);
        return false;
    }

    ID3D12Resource* res = outTex.allocation->GetResource();
    res->SetName(debugName);
    outTex.layout = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    outTex.sync = D3D12_BARRIER_SYNC_NONE;
    outTex.access = D3D12_BARRIER_ACCESS_NO_ACCESS;

    outTex.srvIndex = dx12.AllocateBindlessSlot();
    outTex.uavIndex = dx12.AllocateBindlessSlot();
    if (outTex.srvIndex == Dx12Context::kInvalidDescriptorIndex ||
        outTex.uavIndex == Dx12Context::kInvalidDescriptorIndex) {
        ReleaseReservoirTexture(dx12, outTex);
        return false;
    }

    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    srv.Format = DXGI_FORMAT_R32G32B32A32_UINT;
    srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srv.Texture2D.MipLevels = 1;
    dx12.GetDevice()->CreateShaderResourceView(res, &srv, dx12.GetBindlessCpuHandle(outTex.srvIndex));

    D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
    uav.Format = DXGI_FORMAT_R32G32B32A32_UINT;
    uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    dx12.GetDevice()->CreateUnorderedAccessView(res, nullptr, &uav, dx12.GetBindlessCpuHandle(outTex.uavIndex));
    return true;
}

void RestirGiReflections::ReleaseReservoirTexture(Dx12Context& dx12, ReservoirTexture& tex) {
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
    tex.sync = D3D12_BARRIER_SYNC_NONE;
    tex.access = D3D12_BARRIER_ACCESS_NO_ACCESS;
}

bool RestirGiReflections::CreateFullResPyramids(Dx12Context& dx12, uint32_t width, uint32_t height) {
    // Max-Hzb starts at half-res with EXACTLY 4 mips in R16_FLOAT (~1.26 MB at 1920x991 -> 100% L2-resident on GTX 1660 Super!).
    // Values are conservatively biased up to guarantee exact empty-space skipping; hits refine against FP32 srcDepth.
    const uint32_t hzbW = std::max(1u, width >> 1u);
    const uint32_t hzbH = std::max(1u, height >> 1u);
    if (!CreatePyramidTexture(dx12, m_maxHzb, hzbW, hzbH, DXGI_FORMAT_R16_FLOAT, kPyramidMips, L"RestirMaxHzbPyramid")) {
        return false;
    }
    if (!CreatePyramidTexture(dx12, m_prevRadiance, width, height, DXGI_FORMAT_R16G16B16A16_FLOAT, kRadianceMips, L"RestirPrevRadiancePyramid")) {
        return false;
    }
    return true;
}

void RestirGiReflections::ReleaseFullResPyramids(Dx12Context& dx12) {
    ReleasePyramidTexture(dx12, m_maxHzb);
    ReleasePyramidTexture(dx12, m_prevRadiance);
}

bool RestirGiReflections::CreateTraceResources(Dx12Context& dx12, uint32_t traceW, uint32_t traceH) {
    if (!CreateSingleTexture(dx12, m_traceDepthNormal[0], traceW, traceH, DXGI_FORMAT_R32G32B32A32_UINT, L"RestirTraceGbuf_0")) return false;
    if (!CreateSingleTexture(dx12, m_traceDepthNormal[1], traceW, traceH, DXGI_FORMAT_R32G32B32A32_UINT, L"RestirTraceGbuf_1")) return false;
    if (!CreateReservoirTexture(dx12, m_giReservoirs[0], traceW, traceH, L"RestirGiReservoirs_0")) return false;
    if (!CreateReservoirTexture(dx12, m_giReservoirs[1], traceW, traceH, L"RestirGiReservoirs_1")) return false;
    if (!CreateReservoirTexture(dx12, m_reflReservoirs[0], traceW, traceH, L"RestirReflReservoirs_0")) return false;
    if (!CreateReservoirTexture(dx12, m_reflReservoirs[1], traceW, traceH, L"RestirReflReservoirs_1")) return false;
    if (!CreateSingleTexture(dx12, m_giRaw, traceW, traceH, DXGI_FORMAT_R16G16B16A16_FLOAT, L"RestirGiRaw")) return false;
    if (!CreateSingleTexture(dx12, m_giHistory[0], traceW, traceH, DXGI_FORMAT_R16G16B16A16_FLOAT, L"RestirGiHistory_0")) return false;
    if (!CreateSingleTexture(dx12, m_giHistory[1], traceW, traceH, DXGI_FORMAT_R16G16B16A16_FLOAT, L"RestirGiHistory_1")) return false;
    if (!CreateSingleTexture(dx12, m_reflRaw, traceW, traceH, DXGI_FORMAT_R16G16B16A16_FLOAT, L"RestirReflRaw")) return false;
    if (!CreateSingleTexture(dx12, m_reflHistory[0], traceW, traceH, DXGI_FORMAT_R16G16B16A16_FLOAT, L"RestirReflHistory_0")) return false;
    if (!CreateSingleTexture(dx12, m_reflHistory[1], traceW, traceH, DXGI_FORMAT_R16G16B16A16_FLOAT, L"RestirReflHistory_1")) return false;
    if (!CreateSingleTexture(dx12, m_denoiseTemp, traceW, traceH, DXGI_FORMAT_R16G16B16A16_FLOAT, L"RestirDenoiseTemp")) return false;
    if (!CreateSingleTexture(dx12, m_denoiseTempRefl, traceW, traceH, DXGI_FORMAT_R16G16B16A16_FLOAT, L"RestirDenoiseTempRefl")) return false;
    return true;
}

void RestirGiReflections::ReleaseTraceResources(Dx12Context& dx12) {
    ReleaseSingleTexture(dx12, m_traceDepthNormal[0]);
    ReleaseSingleTexture(dx12, m_traceDepthNormal[1]);
    ReleaseReservoirTexture(dx12, m_giReservoirs[0]);
    ReleaseReservoirTexture(dx12, m_giReservoirs[1]);
    ReleaseReservoirTexture(dx12, m_reflReservoirs[0]);
    ReleaseReservoirTexture(dx12, m_reflReservoirs[1]);
    ReleaseSingleTexture(dx12, m_giRaw);
    ReleaseSingleTexture(dx12, m_giHistory[0]);
    ReleaseSingleTexture(dx12, m_giHistory[1]);
    ReleaseSingleTexture(dx12, m_reflRaw);
    ReleaseSingleTexture(dx12, m_reflHistory[0]);
    ReleaseSingleTexture(dx12, m_reflHistory[1]);
    ReleaseSingleTexture(dx12, m_denoiseTemp);
    ReleaseSingleTexture(dx12, m_denoiseTempRefl);
}

void RestirGiReflections::TransitionTex(
    ID3D12GraphicsCommandList10* commandList,
    TextureTarget& tex,
    D3D12_BARRIER_LAYOUT layoutAfter,
    D3D12_BARRIER_SYNC syncAfter,
    D3D12_BARRIER_ACCESS accessAfter) noexcept {
    if (!tex.allocation) {
        return;
    }
    if (tex.layout == layoutAfter && tex.sync == syncAfter && tex.access == accessAfter &&
        accessAfter != D3D12_BARRIER_ACCESS_UNORDERED_ACCESS) {
        return;
    }
    const D3D12_TEXTURE_BARRIER b{
        .SyncBefore = tex.sync,
        .SyncAfter = syncAfter,
        .AccessBefore = (tex.sync == D3D12_BARRIER_SYNC_NONE) ? D3D12_BARRIER_ACCESS_NO_ACCESS : tex.access,
        .AccessAfter = accessAfter,
        .LayoutBefore = tex.layout,
        .LayoutAfter = layoutAfter,
        .pResource = tex.allocation->GetResource(),
        .Subresources = { D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, 0, 0, 0, 0 },
        .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
    };
    const D3D12_BARRIER_GROUP g{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 1,
        .pTextureBarriers = &b,
    };
    commandList->Barrier(1, &g);
    tex.layout = layoutAfter;
    tex.sync = syncAfter;
    tex.access = accessAfter;
}

void RestirGiReflections::TransitionPyramid(
    ID3D12GraphicsCommandList10* commandList,
    PyramidTarget& pyr,
    D3D12_BARRIER_LAYOUT layoutAfter,
    D3D12_BARRIER_SYNC syncAfter,
    D3D12_BARRIER_ACCESS accessAfter) noexcept {
    if (!pyr.allocation) {
        return;
    }
    if (pyr.layout == layoutAfter && pyr.sync == syncAfter && pyr.access == accessAfter &&
        accessAfter != D3D12_BARRIER_ACCESS_UNORDERED_ACCESS) {
        return;
    }
    const D3D12_TEXTURE_BARRIER b{
        .SyncBefore = pyr.sync,
        .SyncAfter = syncAfter,
        .AccessBefore = (pyr.sync == D3D12_BARRIER_SYNC_NONE) ? D3D12_BARRIER_ACCESS_NO_ACCESS : pyr.access,
        .AccessAfter = accessAfter,
        .LayoutBefore = pyr.layout,
        .LayoutAfter = layoutAfter,
        .pResource = pyr.allocation->GetResource(),
        .Subresources = { D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, 0, 0, 0, 0 },
        .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
    };
    const D3D12_BARRIER_GROUP g{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 1,
        .pTextureBarriers = &b,
    };
    commandList->Barrier(1, &g);
    pyr.layout = layoutAfter;
    pyr.sync = syncAfter;
    pyr.access = accessAfter;
}

void RestirGiReflections::TransitionResTex(
    ID3D12GraphicsCommandList10* commandList,
    ReservoirTexture& tex,
    D3D12_BARRIER_LAYOUT layoutAfter,
    D3D12_BARRIER_SYNC syncAfter,
    D3D12_BARRIER_ACCESS accessAfter) noexcept {
    if (!tex.allocation) {
        return;
    }
    if (tex.layout == layoutAfter && tex.sync == syncAfter && tex.access == accessAfter &&
        accessAfter != D3D12_BARRIER_ACCESS_UNORDERED_ACCESS) {
        return;
    }
    const D3D12_TEXTURE_BARRIER b{
        .SyncBefore = tex.sync,
        .SyncAfter = syncAfter,
        .AccessBefore = (tex.sync == D3D12_BARRIER_SYNC_NONE) ? D3D12_BARRIER_ACCESS_NO_ACCESS : tex.access,
        .AccessAfter = accessAfter,
        .LayoutBefore = tex.layout,
        .LayoutAfter = layoutAfter,
        .pResource = tex.allocation->GetResource(),
        .Subresources = { D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, 0, 0, 0, 0, 0 },
        .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
    };
    const D3D12_BARRIER_GROUP g{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 1,
        .pTextureBarriers = &b,
    };
    commandList->Barrier(1, &g);
    tex.layout = layoutAfter;
    tex.sync = syncAfter;
    tex.access = accessAfter;
}

void RestirGiReflections::Render(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    const Camera& camera,
    uint32_t backBufferIndex,
    uint32_t sceneCbvIndex,
    uint32_t skyViewLutSrvIndex,
    uint32_t depthSrvIndex,
    uint32_t prevDepthSrvIndex,
    uint32_t gbufASrvIndex,
    uint32_t gbufBSrvIndex,
    uint32_t gbufCSrvIndex,
    uint32_t sunShadowSrvIndex,
    uint32_t materialsSrvIndex,
    uint32_t pointClampSamplerIndex,
    uint32_t linearClampSamplerIndex,
    const DxrAoShadows* dxr,
    const RestirGiReflectionsParams& params,
    GpuProfiler* profiler) {
    if (!m_initialized || !commandList || (!params.enableGi && !params.enableReflections)) {
        if (profiler) {
            profiler->Timestamp(commandList, GpuProfiler::SlotAfterRestirGi);
            profiler->Timestamp(commandList, GpuProfiler::SlotAfterRestirRefl);
        }
        return;
    }

    const uint32_t frameSlot = backBufferIndex % kFrameCount;
    const uint32_t currIdx = m_currHistoryIdx;
    const uint32_t prevIdx = 1u - m_currHistoryIdx;

    const bool useDxr = m_dxrSupported && dxr && dxr->IsAvailable() &&
        m_giInitialDxrPso && m_giSpatialDxrPso && m_reflInitialDxrPso && m_reflSpatialDxrPso;

    // 1. Build 5-mip Conservative Max-Depth Hi-Z Pyramid + Packed Trace Depth/Normal
    TransitionPyramid(commandList, m_maxHzb,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
    TransitionTex(commandList, m_traceDepthNormal[currIdx],
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

    const uint32_t mip1W = std::max(1u, m_width >> 1u);
    const uint32_t mip1H = std::max(1u, m_height >> 1u);
    const uint32_t maxHzbRc[16]{
        depthSrvIndex,
        gbufCSrvIndex,
        m_traceDepthNormal[currIdx].uavIndex,
        m_maxHzb.mipUavIndices[0],
        m_maxHzb.mipUavIndices[1],
        m_maxHzb.mipUavIndices[2],
        m_maxHzb.mipUavIndices[3],
        pointClampSamplerIndex,
        m_width,
        m_height,
        std::min(m_maxHzb.mipCount, 4u),
        m_resShift,
        gbufASrvIndex,
        0u,
        0u,
        0u,
    };

    commandList->SetComputeRootSignature(rootSignature);
    commandList->SetPipelineState(m_buildMaxHzbPso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, maxHzbRc, 0);
    commandList->Dispatch(ComputeGroups16(mip1W), ComputeGroups16(mip1H), 1u);

    if (m_maxHzb.mipCount > 4u && m_maxHzb.mip3SrvIndex != UINT32_MAX) {
        // Transition ONLY mip 3 (UAV -> SRV) so TailCS can reduce mip 3 -> mips 4..6!
        const D3D12_TEXTURE_BARRIER m3ToSrv{
            .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            .LayoutBefore = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            .LayoutAfter = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            .pResource = m_maxHzb.allocation->GetResource(),
            .Subresources = { 3u, 1u, 0u, 1u, 0u, 1u },
            .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
        };
        const D3D12_BARRIER_GROUP m3Group{ .Type = D3D12_BARRIER_TYPE_TEXTURE, .NumBarriers = 1, .pTextureBarriers = &m3ToSrv };
        commandList->Barrier(1, &m3Group);

        const uint32_t mip3W = std::max(1u, mip1W >> 3u);
        const uint32_t mip3H = std::max(1u, mip1H >> 3u);
        const uint32_t mip4W = std::max(1u, mip3W >> 1u);
        const uint32_t mip4H = std::max(1u, mip3H >> 1u);
        const uint32_t tailMips = std::min(m_maxHzb.mipCount - 4u, 3u);
        const uint32_t tailRc[16]{
            m_maxHzb.mip3SrvIndex,
            m_maxHzb.mipUavIndices[4],
            (tailMips >= 2u) ? m_maxHzb.mipUavIndices[5] : UINT32_MAX,
            (tailMips >= 3u) ? m_maxHzb.mipUavIndices[6] : UINT32_MAX,
            mip3W,
            mip3H,
            tailMips,
            0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        };
        commandList->SetPipelineState(m_buildMaxHzbTailPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, tailRc, 0);
        commandList->Dispatch(ComputeGroups16(mip4W), ComputeGroups16(mip4H), 1u);

        // Transition remaining UAV subresources (0..2 and 4..mipCount-1) to SHADER_RESOURCE.
        D3D12_TEXTURE_BARRIER remBarriers[2]{
            {
                .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                .LayoutBefore = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                .LayoutAfter = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                .pResource = m_maxHzb.allocation->GetResource(),
                .Subresources = { 0u, 3u, 0u, 1u, 0u, 1u },
                .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
            },
            {
                .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                .LayoutBefore = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                .LayoutAfter = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                .pResource = m_maxHzb.allocation->GetResource(),
                .Subresources = { 4u, tailMips, 0u, 1u, 0u, 1u },
                .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
            },
        };
        const D3D12_BARRIER_GROUP remGroup{ .Type = D3D12_BARRIER_TYPE_TEXTURE, .NumBarriers = 2, .pTextureBarriers = remBarriers };
        commandList->Barrier(1, &remGroup);
        m_maxHzb.layout = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
        m_maxHzb.sync = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        m_maxHzb.access = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
    } else {
        TransitionPyramid(commandList, m_maxHzb,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
    }
    TransitionTex(commandList, m_traceDepthNormal[currIdx],
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
    if (m_historyValid) {
        TransitionTex(commandList, m_traceDepthNormal[prevIdx],
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
    }
    if (m_prevRadianceValid) {
        TransitionPyramid(commandList, m_prevRadiance,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
    }

    // 2. Upload per-frame RestirConstants CBV
    const DirectX::XMMATRIX vp = camera.GetViewProjectionMatrix();
    const DirectX::XMMATRIX invVp = DirectX::XMMatrixInverse(nullptr, vp);
    const DirectX::XMFLOAT3 camPos = camera.GetPosition();

    RestirConstantsData cb{};
    DirectX::XMStoreFloat4x4(&cb.viewProj, vp);
    DirectX::XMStoreFloat4x4(&cb.invViewProj, invVp);
    cb.prevViewProj = m_historyValid ? m_prevViewProj : cb.viewProj;
    cb.prevInvViewProj = m_historyValid ? m_prevInvViewProj : cb.invViewProj;
    cb.prevRadViewProj = m_prevRadianceValid ? m_prevRadViewProj : cb.prevViewProj;
    cb.cameraPos = DirectX::XMFLOAT4(camPos.x, camPos.y, camPos.z, 1.0f);
    cb.sunDirectionAndPreExp = DirectX::XMFLOAT4(
        params.sunDirection.x, params.sunDirection.y, params.sunDirection.z, params.preExposure);
    cb.fullResolution[0] = m_width;
    cb.fullResolution[1] = m_height;
    cb.traceResolution[0] = m_traceWidth;
    cb.traceResolution[1] = m_traceHeight;
    cb.invFullResolution[0] = 1.0f / static_cast<float>(m_width);
    cb.invFullResolution[1] = 1.0f / static_cast<float>(m_height);
    cb.invTraceResolution[0] = 1.0f / static_cast<float>(m_traceWidth);
    cb.invTraceResolution[1] = 1.0f / static_cast<float>(m_traceHeight);
    cb.resShift = m_resShift;
    cb.frameIndex = params.frameIndex;
    cb.hzbMipCount = m_maxHzb.mipCount;
    cb.radMipCount = m_prevRadiance.mipCount;
    cb.preExposure = std::max(params.preExposure, 1e-6f);
    cb.prevPreExposure = std::max(m_prevPreExposure, 1e-6f);
    cb.preExposureRatio = m_prevRadianceValid ? std::clamp(cb.preExposure / cb.prevPreExposure, 0.05f, 20.0f) : 1.0f;
    cb.giIntensity = params.giIntensity;
    cb.reflIntensity = params.reflIntensity;
    cb.maxRayDistance = params.maxRayDistance;
    cb.giBounceDamping = params.giBounceDamping;
    cb.reflRoughnessCutoff = params.reflRoughnessCutoff;
    cb.flags =
        (m_historyValid ? kRestirFlagHistoryValid : 0u) |
        (m_prevRadianceValid ? kRestirFlagPrevRadianceValid : 0u) |
        (params.enableGi ? kRestirFlagEnableGi : 0u) |
        (params.enableReflections ? kRestirFlagEnableRefl : 0u) |
        (useDxr ? kRestirFlagDxrActive : 0u) |
        ((m_prevRadianceValid && m_prevRadianceFresh) ? kRestirFlagPrevRadianceFresh : 0u);
    cb.sceneCbvIndex = sceneCbvIndex;
    cb.skyViewLutSrvIndex = skyViewLutSrvIndex;
    cb.linearClampSamplerIndex = linearClampSamplerIndex;
    cb.pointClampSamplerIndex = pointClampSamplerIndex;
    cb.depthSrvIndex = depthSrvIndex;
    cb.prevDepthSrvIndex = prevDepthSrvIndex;
    cb.gbufASrvIndex = gbufASrvIndex;
    cb.gbufBSrvIndex = gbufBSrvIndex;
    cb.gbufCSrvIndex = gbufCSrvIndex;
    cb.maxHzbFullSrvIndex = m_maxHzb.fullSrvIndex;
    cb.prevRadianceFullSrvIndex = m_prevRadianceValid ? m_prevRadiance.fullSrvIndex : UINT32_MAX;
    cb.currTraceDepthNormalSrvIndex = m_traceDepthNormal[currIdx].srvIndex;
    cb.prevTraceDepthNormalSrvIndex = m_historyValid ? m_traceDepthNormal[prevIdx].srvIndex : UINT32_MAX;
    cb.tlasSrvIndex = useDxr ? dxr->GetTlasSrvIndex() : UINT32_MAX;
    cb.dxrPositionsSrvIndex = useDxr ? dxr->GetMergedPositionsSrvIndex() : UINT32_MAX;
    cb.dxrIndicesSrvIndex = useDxr ? dxr->GetMergedIndicesSrvIndex() : UINT32_MAX;
    cb.dxrBlasMetaSrvIndex = useDxr ? dxr->GetBlasMetaSrvIndex() : UINT32_MAX;
    cb.dxrInstanceMetaSrvIndex = useDxr ? dxr->GetInstanceMetaSrvIndex() : UINT32_MAX;
    cb.materialsSrvIndex = materialsSrvIndex;
    cb.currJitterUv[0] = params.jitterPixels.x * cb.invFullResolution[0];
    cb.currJitterUv[1] = params.jitterPixels.y * cb.invFullResolution[1];
    cb.prevJitterUv[0] = m_historyValid ? m_prevJitterUv.x : cb.currJitterUv[0];
    cb.prevJitterUv[1] = m_historyValid ? m_prevJitterUv.y : cb.currJitterUv[1];
    cb.sunShadowSrvIndex = sunShadowSrvIndex;
    cb.reservedPad[0] = 0u;
    cb.reservedPad[1] = 0u;
    cb.reservedPad[2] = 0u;
    for (uint32_t m = 0u; m < 7u; ++m) {
        const uint32_t mw = std::max(1u, m_width >> (m + 1u));
        const uint32_t mh = std::max(1u, m_height >> (m + 1u));
        cb.hzbMipDimsInv[m] = DirectX::XMFLOAT4(
            static_cast<float>(mw),
            static_cast<float>(mh),
            1.0f / static_cast<float>(mw),
            1.0f / static_cast<float>(mh));
    }

    std::memcpy(m_cbMapped[frameSlot], &cb, sizeof(cb));
    const uint32_t restirCbv = m_cbvIndices[frameSlot];
    const uint32_t gx = ComputeGroups8(m_traceWidth);
    const uint32_t gy = ComputeGroups8(m_traceHeight);
    const uint32_t gx16 = ComputeGroups16(m_traceWidth);
    const uint32_t gy16 = ComputeGroups16(m_traceHeight);

    const bool fusedDenoise = params.enableGi && params.enableReflections &&
        m_fusedDenoisePso[0] && m_fusedDenoisePso[1] && m_fusedDenoisePso[2];

    // 3. ReSTIR GI (Initial+Temporal -> Spatial [-> standalone 3-pass LDS A-Trous if Reflections disabled])
    if (params.enableGi) {
        if (m_historyValid) {
            TransitionResTex(commandList, m_giReservoirs[prevIdx],
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
        }
        TransitionResTex(commandList, m_giReservoirs[currIdx],
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

        const uint32_t giInitRc[16]{
            restirCbv,
            m_historyValid ? m_giReservoirs[prevIdx].srvIndex : UINT32_MAX,
            m_giReservoirs[currIdx].uavIndex,
            UINT32_MAX,
            0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        };
        commandList->SetPipelineState(useDxr ? m_giInitialDxrPso.Get() : m_giInitialSsPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, giInitRc, 0);
        commandList->Dispatch(gx, gy, 1u);

        TransitionResTex(commandList, m_giReservoirs[currIdx],
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
        TransitionTex(commandList, m_giRaw,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

        const uint32_t giSpatialRc[16]{
            restirCbv,
            UINT32_MAX,
            m_giReservoirs[currIdx].srvIndex,
            m_giRaw.uavIndex,
            0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        };
        commandList->SetPipelineState(useDxr ? m_giSpatialDxrPso.Get() : m_giSpatialSsPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, giSpatialRc, 0);
        commandList->Dispatch(gx, gy, 1u);

        if (!fusedDenoise) {
            // Denoise pass 1 (step = 1 + 3x3 LDS clamp): m_giRaw -> m_denoiseTemp
            TransitionTex(commandList, m_giRaw,
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
            TransitionTex(commandList, m_denoiseTemp,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

            const uint32_t giDenoise1Rc[16]{
                restirCbv, m_giRaw.srvIndex, UINT32_MAX, m_denoiseTemp.uavIndex,
                1u, 0u, 0u, std::bit_cast<uint32_t>(0.08f),
                0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
            };
            commandList->SetPipelineState(m_giDenoisePso[0].Get());
            commandList->SetComputeRoot32BitConstants(0, 16, giDenoise1Rc, 0);
            commandList->Dispatch(gx16, gy16, 1u);

            // Denoise pass 2 (step = 2 LDS): m_denoiseTemp -> m_giRaw
            TransitionTex(commandList, m_denoiseTemp,
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
            TransitionTex(commandList, m_giRaw,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

            const uint32_t giDenoise2Rc[16]{
                restirCbv, m_denoiseTemp.srvIndex, UINT32_MAX, m_giRaw.uavIndex,
                2u, 0u, 0u, std::bit_cast<uint32_t>(0.08f),
                0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
            };
            commandList->SetPipelineState(m_giDenoisePso[1].Get());
            commandList->SetComputeRoot32BitConstants(0, 16, giDenoise2Rc, 0);
            commandList->Dispatch(gx16, gy16, 1u);

            // Denoise pass 3 (step = 4 + variance-clamped temporal blend, 16x16 LDS): m_giRaw -> m_giHistory[currIdx]
            TransitionTex(commandList, m_giRaw,
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
            if (m_historyValid) {
                TransitionTex(commandList, m_giHistory[prevIdx],
                    D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
            }
            TransitionTex(commandList, m_giHistory[currIdx],
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

            const uint32_t giDenoise3Rc[16]{
                restirCbv, m_giRaw.srvIndex, m_historyValid ? m_giHistory[prevIdx].srvIndex : UINT32_MAX, m_giHistory[currIdx].uavIndex,
                4u, 0u, 1u, std::bit_cast<uint32_t>(0.06f),
                0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
            };
            commandList->SetPipelineState(m_giDenoisePso[2].Get());
            commandList->SetComputeRoot32BitConstants(0, 16, giDenoise3Rc, 0);
            commandList->Dispatch(gx16, gy16, 1u);

            TransitionTex(commandList, m_giHistory[currIdx],
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
        }
    }
    if (profiler) {
        profiler->Timestamp(commandList, GpuProfiler::SlotAfterRestirGi);
    }

    // 4. ReSTIR Reflections (Initial+Temporal -> Spatial [-> standalone 3-pass LDS A-Trous if GI disabled])
    if (params.enableReflections) {
        if (m_historyValid) {
            TransitionResTex(commandList, m_reflReservoirs[prevIdx],
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
        }
        TransitionResTex(commandList, m_reflReservoirs[currIdx],
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

        const uint32_t reflInitRc[16]{
            restirCbv,
            m_historyValid ? m_reflReservoirs[prevIdx].srvIndex : UINT32_MAX,
            m_reflReservoirs[currIdx].uavIndex,
            UINT32_MAX,
            0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        };
        commandList->SetPipelineState(useDxr ? m_reflInitialDxrPso.Get() : m_reflInitialSsPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, reflInitRc, 0);
        commandList->Dispatch(gx, gy, 1u);

        TransitionResTex(commandList, m_reflReservoirs[currIdx],
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
        TransitionTex(commandList, m_reflRaw,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

        const uint32_t reflSpatialRc[16]{
            restirCbv,
            UINT32_MAX,
            m_reflReservoirs[currIdx].srvIndex,
            m_reflRaw.uavIndex,
            0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        };
        commandList->SetPipelineState(useDxr ? m_reflSpatialDxrPso.Get() : m_reflSpatialSsPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, reflSpatialRc, 0);
        commandList->Dispatch(gx, gy, 1u);

        if (!fusedDenoise) {
            // Denoise pass 1 (step = 1 + 3x3 LDS clamp): m_reflRaw -> m_denoiseTemp
            TransitionTex(commandList, m_reflRaw,
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
            TransitionTex(commandList, m_denoiseTemp,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

            const uint32_t reflDenoise1Rc[16]{
                restirCbv, m_reflRaw.srvIndex, UINT32_MAX, m_denoiseTemp.uavIndex,
                1u, 1u, 0u, std::bit_cast<uint32_t>(0.09f),
                0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
            };
            commandList->SetPipelineState(m_reflDenoisePso[0].Get());
            commandList->SetComputeRoot32BitConstants(0, 16, reflDenoise1Rc, 0);
            commandList->Dispatch(gx16, gy16, 1u);

            // Denoise pass 2 (step = 2 LDS): m_denoiseTemp -> m_reflRaw
            TransitionTex(commandList, m_denoiseTemp,
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
            TransitionTex(commandList, m_reflRaw,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

            const uint32_t reflDenoise2Rc[16]{
                restirCbv, m_denoiseTemp.srvIndex, UINT32_MAX, m_reflRaw.uavIndex,
                2u, 1u, 0u, std::bit_cast<uint32_t>(0.09f),
                0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
            };
            commandList->SetPipelineState(m_reflDenoisePso[1].Get());
            commandList->SetComputeRoot32BitConstants(0, 16, reflDenoise2Rc, 0);
            commandList->Dispatch(gx16, gy16, 1u);

            // Denoise pass 3 (step = 4 roughness-gated + variance-clamped temporal blend, 16x16 LDS): m_reflRaw -> m_reflHistory[currIdx]
            TransitionTex(commandList, m_reflRaw,
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
            if (m_historyValid) {
                TransitionTex(commandList, m_reflHistory[prevIdx],
                    D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
            }
            TransitionTex(commandList, m_reflHistory[currIdx],
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

            const uint32_t reflDenoise3Rc[16]{
                restirCbv, m_reflRaw.srvIndex, m_historyValid ? m_reflHistory[prevIdx].srvIndex : UINT32_MAX, m_reflHistory[currIdx].uavIndex,
                4u, 1u, 1u, std::bit_cast<uint32_t>(0.06f),
                0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
            };
            commandList->SetPipelineState(m_reflDenoisePso[2].Get());
            commandList->SetComputeRoot32BitConstants(0, 16, reflDenoise3Rc, 0);
            commandList->Dispatch(gx16, gy16, 1u);

            TransitionTex(commandList, m_reflHistory[currIdx],
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
        }
    }

    // 5. Fused Dual-Output 3-Pass Separable LDS A-Trous + Temporal Denoiser (reads currTraceDepthNormal ONCE!)
    if (fusedDenoise) {
        // Pass 0 (step = 1 + 3x3 LDS clamp): (giRaw, reflRaw) -> (denoiseTemp, denoiseTempRefl)
        TransitionTex(commandList, m_giRaw, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
        TransitionTex(commandList, m_reflRaw, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
        TransitionTex(commandList, m_denoiseTemp, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        TransitionTex(commandList, m_denoiseTempRefl, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

        const uint32_t fused1Rc[16]{
            restirCbv,
            m_giRaw.srvIndex, UINT32_MAX, m_denoiseTemp.uavIndex,
            m_reflRaw.srvIndex, UINT32_MAX, m_denoiseTempRefl.uavIndex,
            0u, std::bit_cast<uint32_t>(0.06f), std::bit_cast<uint32_t>(0.06f),
            0u, 0u, 0u, 0u, 0u, 0u,
        };
        commandList->SetPipelineState(m_fusedDenoisePso[0].Get());
        commandList->SetComputeRoot32BitConstants(0, 16, fused1Rc, 0);
        commandList->Dispatch(gx16, gy16, 1u);

        // Pass 1 (step = 2 LDS): (denoiseTemp, denoiseTempRefl) -> (giRaw, reflRaw)
        TransitionTex(commandList, m_denoiseTemp, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
        TransitionTex(commandList, m_denoiseTempRefl, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
        TransitionTex(commandList, m_giRaw, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        TransitionTex(commandList, m_reflRaw, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

        const uint32_t fused2Rc[16]{
            restirCbv,
            m_denoiseTemp.srvIndex, UINT32_MAX, m_giRaw.uavIndex,
            m_denoiseTempRefl.srvIndex, UINT32_MAX, m_reflRaw.uavIndex,
            0u, std::bit_cast<uint32_t>(0.06f), std::bit_cast<uint32_t>(0.06f),
            0u, 0u, 0u, 0u, 0u, 0u,
        };
        commandList->SetPipelineState(m_fusedDenoisePso[1].Get());
        commandList->SetComputeRoot32BitConstants(0, 16, fused2Rc, 0);
        commandList->Dispatch(gx16, gy16, 1u);

        // Pass 2 (step = 4 + shared reprojection + temporal blend): (giRaw, reflRaw) -> (giHistory, reflHistory)
        TransitionTex(commandList, m_giRaw, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
        TransitionTex(commandList, m_reflRaw, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
        if (m_historyValid) {
            TransitionTex(commandList, m_giHistory[prevIdx], D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
            TransitionTex(commandList, m_reflHistory[prevIdx], D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
        }
        TransitionTex(commandList, m_giHistory[currIdx], D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        TransitionTex(commandList, m_reflHistory[currIdx], D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

        const uint32_t fused3Rc[16]{
            restirCbv,
            m_giRaw.srvIndex, m_historyValid ? m_giHistory[prevIdx].srvIndex : UINT32_MAX, m_giHistory[currIdx].uavIndex,
            m_reflRaw.srvIndex, m_historyValid ? m_reflHistory[prevIdx].srvIndex : UINT32_MAX, m_reflHistory[currIdx].uavIndex,
            1u, std::bit_cast<uint32_t>(0.06f), std::bit_cast<uint32_t>(0.06f),
            0u, 0u, 0u, 0u, 0u, 0u,
        };
        commandList->SetPipelineState(m_fusedDenoisePso[2].Get());
        commandList->SetComputeRoot32BitConstants(0, 16, fused3Rc, 0);
        commandList->Dispatch(gx16, gy16, 1u);

        TransitionTex(commandList, m_giHistory[currIdx], D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
        TransitionTex(commandList, m_reflHistory[currIdx], D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
    }
    if (profiler) {
        profiler->Timestamp(commandList, GpuProfiler::SlotAfterRestirRefl);
    }

    m_prevViewProj = cb.viewProj;
    m_prevInvViewProj = cb.invViewProj;
    m_prevJitterUv = DirectX::XMFLOAT2(cb.currJitterUv[0], cb.currJitterUv[1]);
    m_lastHistoryIdx = currIdx;
    m_currHistoryIdx = 1u - currIdx;
    m_historyValid = true;
    if (!params.preservePrevRadiance) {
        m_prevRadianceFresh = false;
    }
}

void RestirGiReflections::CapturePrevFrameRadiance(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    HdrPipeline& hdrPipeline,
    const DirectX::XMMATRIX& viewProj,
    float currentPreExposure) {
    if (!m_initialized || !commandList || !m_prevRadiance.allocation) {
        return;
    }

    hdrPipeline.TransitionHdrToSrv(commandList);
    TransitionPyramid(commandList, m_prevRadiance,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

    const uint32_t mip1W = std::max(1u, m_width >> 1u);
    const uint32_t mip1H = std::max(1u, m_height >> 1u);
    const uint32_t rc[16]{
        hdrPipeline.GetHdrSrvIndex(),
        m_prevRadiance.mipUavIndices[0],
        m_prevRadiance.mipUavIndices[1],
        m_prevRadiance.mipUavIndices[2],
        m_prevRadiance.mipUavIndices[3],
        m_prevRadiance.mipUavIndices[4],
        m_width,
        m_height,
        m_prevRadiance.mipCount,
        mip1W,
        mip1H,
        0u, 0u, 0u, 0u, 0u,
    };

    commandList->SetComputeRootSignature(rootSignature);
    commandList->SetPipelineState(m_buildRadianceMipPso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, rc, 0);
    commandList->Dispatch(ComputeGroups16(mip1W), ComputeGroups16(mip1H), 1u);

    TransitionPyramid(commandList, m_prevRadiance,
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);

    DirectX::XMStoreFloat4x4(&m_prevRadViewProj, viewProj);
    m_prevPreExposure = std::max(currentPreExposure, 1e-6f);
    m_prevRadianceValid = true;
    m_prevRadianceFresh = true;
}
