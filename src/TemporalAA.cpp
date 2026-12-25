#include "TemporalAA.hpp"

#include "Dx12Context.hpp"
#include "HdrPipeline.hpp"

#include <d3dx12.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

constexpr uint32_t kTaaFlagHistoryValid = 1u << 0u;
constexpr uint32_t kTaaFlagSharpenEnable = 1u << 1u;
constexpr uint32_t kTaaDebugViewShift = 8u;
constexpr uint32_t kTaaDebugViewMask = 0xFFu;

constexpr UINT64 kAlignedCbSize =
    (sizeof(TemporalAAConstantsData) + D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT - 1) &
    ~(static_cast<UINT64>(D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT) - 1);

float Halton(uint32_t index, uint32_t base) noexcept {
    float f = 1.0f;
    float r = 0.0f;
    while (index > 0u) {
        f /= static_cast<float>(base);
        r += f * static_cast<float>(index % base);
        index /= base;
    }
    return r;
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
        std::fprintf(stderr, "[TAA ERROR] Failed to open shader binary: %s\n", filePath.string().c_str());
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size <= 0) {
        std::fprintf(stderr, "[TAA ERROR] Shader binary is empty or unreadable: %s\n", filePath.string().c_str());
        return false;
    }
    outBytes.resize(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(outBytes.data()), size)) {
        std::fprintf(stderr, "[TAA ERROR] Failed to read shader binary: %s\n", filePath.string().c_str());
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
        std::fprintf(stderr, "[TAA ERROR] CreatePipelineState(%ls) failed (0x%08lX)\n", debugName, static_cast<unsigned long>(hr));
        return false;
    }
    outPso->SetName(debugName);
    return true;
}

} // namespace

TemporalAA::~TemporalAA() {
    for (uint32_t i = 0; i < kFrameCount; ++i) {
        if (m_cbAlloc[i] && m_cbMapped[i]) {
            m_cbAlloc[i]->GetResource()->Unmap(0, nullptr);
            m_cbMapped[i] = nullptr;
        }
        m_cbAlloc[i].Reset();
    }
    for (auto& h : m_history) {
        h.allocation.Reset();
    }
    m_debugTarget.allocation.Reset();
    m_resolvePso.Reset();
    m_sharpenPso.Reset();
}

bool TemporalAA::Initialize(Dx12Context& dx12, uint32_t width, uint32_t height) {
    if (m_initialized) {
        return true;
    }
    m_cbvIndices.fill(Dx12Context::kInvalidDescriptorIndex);
    m_cbMapped.fill(nullptr);

    if (!CreatePipelines(dx12) || !CreateConstantBuffers(dx12) || !CreateTargets(dx12, width, height)) {
        Shutdown(dx12);
        return false;
    }

    m_historyValid = false;
    m_currHistoryIndex = 0u;
    m_jitterPhase = 0u;
    m_initialized = true;
    return true;
}

bool TemporalAA::Resize(Dx12Context& dx12, uint32_t width, uint32_t height) {
    if (!m_initialized || width == 0u || height == 0u) {
        return true;
    }
    if (width == m_width && height == m_height) {
        return true;
    }

    ReleaseTargets(dx12);
    if (!CreateTargets(dx12, width, height)) {
        return false;
    }
    m_historyValid = false;
    return true;
}

void TemporalAA::Shutdown(Dx12Context& dx12) {
    ReleaseTargets(dx12);
    ReleaseConstantBuffers(dx12);
    m_resolvePso.Reset();
    m_sharpenPso.Reset();
    m_historyValid = false;
    m_initialized = false;
}

bool TemporalAA::CreatePipelines(Dx12Context& dx12) {
    return CreateComputePso(dx12, L"temporal_aa_resolve.cs.dxil", L"TaaResolvePSO", m_resolvePso) &&
           CreateComputePso(dx12, L"temporal_aa_sharpen.cs.dxil", L"TaaSharpenPSO", m_sharpenPso);
}

bool TemporalAA::CreateConstantBuffers(Dx12Context& dx12) {
    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();
    if (!device || !allocator) {
        return false;
    }

    const D3D12_HEAP_TYPE heapType = allocator->IsGPUUploadHeapSupported()
        ? D3D12_HEAP_TYPE_GPU_UPLOAD
        : D3D12_HEAP_TYPE_UPLOAD;

    const D3D12_RESOURCE_DESC1 bufDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = kAlignedCbSize,
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    const D3D12MA::ALLOCATION_DESC allocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = heapType,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };

    for (uint32_t i = 0; i < kFrameCount; ++i) {
        const HRESULT hr = allocator->CreateResource3(
            &allocDesc,
            &bufDesc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            nullptr,
            0,
            nullptr,
            &m_cbAlloc[i],
            IID_NULL,
            nullptr);
        if (FAILED(hr)) {
            std::fprintf(stderr, "[TAA ERROR] CreateResource3(TaaCB_%u) failed (0x%08lX)\n", i, static_cast<unsigned long>(hr));
            return false;
        }
        wchar_t name[64];
        swprintf_s(name, L"TemporalAAConstants_%u", i);
        m_cbAlloc[i]->SetName(name);
        m_cbAlloc[i]->GetResource()->SetName(name);

        const D3D12_RANGE readRange{ 0, 0 };
        if (FAILED(m_cbAlloc[i]->GetResource()->Map(0, &readRange, reinterpret_cast<void**>(&m_cbMapped[i])))) {
            std::fprintf(stderr, "[TAA ERROR] Map(TaaCB_%u) failed.\n", i);
            return false;
        }

        const uint32_t slot = dx12.AllocateBindlessSlot();
        if (slot == Dx12Context::kInvalidDescriptorIndex) {
            std::fprintf(stderr, "[TAA ERROR] Bindless descriptor heap exhausted for TemporalAA CBV.\n");
            return false;
        }
        m_cbvIndices[i] = slot;

        const D3D12_CONSTANT_BUFFER_VIEW_DESC cbvDesc{
            .BufferLocation = m_cbAlloc[i]->GetResource()->GetGPUVirtualAddress(),
            .SizeInBytes = static_cast<UINT>(kAlignedCbSize),
        };
        device->CreateConstantBufferView(&cbvDesc, dx12.GetBindlessCpuHandle(slot));
    }

    return true;
}

void TemporalAA::ReleaseConstantBuffers(Dx12Context& dx12) {
    for (uint32_t i = 0; i < kFrameCount; ++i) {
        if (m_cbvIndices[i] != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(m_cbvIndices[i]);
            m_cbvIndices[i] = Dx12Context::kInvalidDescriptorIndex;
        }
        if (m_cbAlloc[i] && m_cbMapped[i]) {
            m_cbAlloc[i]->GetResource()->Unmap(0, nullptr);
            m_cbMapped[i] = nullptr;
        }
        m_cbAlloc[i].Reset();
    }
}

bool TemporalAA::CreateTargets(Dx12Context& dx12, uint32_t width, uint32_t height) {
    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();
    if (!device || !allocator || width == 0u || height == 0u) {
        return false;
    }

    const D3D12MA::ALLOCATION_DESC allocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_DEFAULT,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };

    const D3D12_RESOURCE_DESC1 texDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        .Alignment = 0,
        .Width = width,
        .Height = height,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = kHistoryFormat,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN,
        .Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    for (uint32_t i = 0; i < 2u; ++i) {
        const HRESULT hr = allocator->CreateResource3(
            &allocDesc,
            &texDesc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            nullptr,
            0,
            nullptr,
            &m_history[i].allocation,
            IID_NULL,
            nullptr);
        if (FAILED(hr)) {
            std::fprintf(stderr, "[TAA ERROR] CreateResource3(TaaHistory_%u) failed (0x%08lX)\n", i, static_cast<unsigned long>(hr));
            ReleaseTargets(dx12);
            return false;
        }
        wchar_t name[64];
        swprintf_s(name, L"TemporalAAHistory_%u", i);
        m_history[i].allocation->SetName(name);
        m_history[i].allocation->GetResource()->SetName(name);

        m_history[i].srvIndex = dx12.AllocateBindlessSlot();
        m_history[i].uavIndex = dx12.AllocateBindlessSlot();
        if (m_history[i].srvIndex == Dx12Context::kInvalidDescriptorIndex ||
            m_history[i].uavIndex == Dx12Context::kInvalidDescriptorIndex) {
            std::fprintf(stderr, "[TAA ERROR] Bindless descriptor heap exhausted for TemporalAA history.\n");
            ReleaseTargets(dx12);
            return false;
        }

        const D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{
            .Format = kHistoryFormat,
            .ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D,
            .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            .Texture2D = {
                .MostDetailedMip = 0,
                .MipLevels = 1,
                .PlaneSlice = 0,
                .ResourceMinLODClamp = 0.0f,
            },
        };
        device->CreateShaderResourceView(
            m_history[i].allocation->GetResource(),
            &srvDesc,
            dx12.GetBindlessCpuHandle(m_history[i].srvIndex));

        const D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{
            .Format = kHistoryFormat,
            .ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D,
            .Texture2D = { .MipSlice = 0, .PlaneSlice = 0 },
        };
        device->CreateUnorderedAccessView(
            m_history[i].allocation->GetResource(),
            nullptr,
            &uavDesc,
            dx12.GetBindlessCpuHandle(m_history[i].uavIndex));

        m_history[i].layout = D3D12_BARRIER_LAYOUT_UNDEFINED;
        m_history[i].sync = D3D12_BARRIER_SYNC_NONE;
        m_history[i].access = D3D12_BARRIER_ACCESS_NO_ACCESS;
    }

    // Separate debug visualization target so AA debug views never corrupt real HDR history.
    {
        const HRESULT hr = allocator->CreateResource3(
            &allocDesc,
            &texDesc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            nullptr,
            0,
            nullptr,
            &m_debugTarget.allocation,
            IID_NULL,
            nullptr);
        if (FAILED(hr)) {
            std::fprintf(stderr, "[TAA ERROR] CreateResource3(TaaDebug) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
            ReleaseTargets(dx12);
            return false;
        }
        m_debugTarget.allocation->SetName(L"TemporalAADebug");
        m_debugTarget.allocation->GetResource()->SetName(L"TemporalAADebug");

        m_debugTarget.srvIndex = dx12.AllocateBindlessSlot();
        m_debugTarget.uavIndex = dx12.AllocateBindlessSlot();
        if (m_debugTarget.srvIndex == Dx12Context::kInvalidDescriptorIndex ||
            m_debugTarget.uavIndex == Dx12Context::kInvalidDescriptorIndex) {
            std::fprintf(stderr, "[TAA ERROR] Bindless descriptor heap exhausted for TemporalAA debug target.\n");
            ReleaseTargets(dx12);
            return false;
        }

        const D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{
            .Format = kHistoryFormat,
            .ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D,
            .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            .Texture2D = {
                .MostDetailedMip = 0,
                .MipLevels = 1,
                .PlaneSlice = 0,
                .ResourceMinLODClamp = 0.0f,
            },
        };
        device->CreateShaderResourceView(
            m_debugTarget.allocation->GetResource(),
            &srvDesc,
            dx12.GetBindlessCpuHandle(m_debugTarget.srvIndex));

        const D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{
            .Format = kHistoryFormat,
            .ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D,
            .Texture2D = { .MipSlice = 0, .PlaneSlice = 0 },
        };
        device->CreateUnorderedAccessView(
            m_debugTarget.allocation->GetResource(),
            nullptr,
            &uavDesc,
            dx12.GetBindlessCpuHandle(m_debugTarget.uavIndex));

        m_debugTarget.layout = D3D12_BARRIER_LAYOUT_UNDEFINED;
        m_debugTarget.sync = D3D12_BARRIER_SYNC_NONE;
        m_debugTarget.access = D3D12_BARRIER_ACCESS_NO_ACCESS;
    }

    m_width = width;
    m_height = height;
    return true;
}

void TemporalAA::ReleaseTargets(Dx12Context& dx12) {
    auto releaseTarget = [&dx12](HistoryTarget& h) {
        if (h.srvIndex != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(h.srvIndex);
            h.srvIndex = UINT32_MAX;
        }
        if (h.uavIndex != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(h.uavIndex);
            h.uavIndex = UINT32_MAX;
        }
        h.allocation.Reset();
        h.layout = D3D12_BARRIER_LAYOUT_UNDEFINED;
        h.sync = D3D12_BARRIER_SYNC_NONE;
        h.access = D3D12_BARRIER_ACCESS_NO_ACCESS;
    };
    for (auto& h : m_history) {
        releaseTarget(h);
    }
    releaseTarget(m_debugTarget);
    m_width = 0u;
    m_height = 0u;
}

void TemporalAA::TransitionHistory(
    ID3D12GraphicsCommandList10* commandList,
    HistoryTarget& target,
    D3D12_BARRIER_LAYOUT layoutAfter,
    D3D12_BARRIER_SYNC syncAfter,
    D3D12_BARRIER_ACCESS accessAfter) noexcept {
    if (!target.allocation) {
        return;
    }
    if (target.layout == layoutAfter && target.sync == syncAfter && target.access == accessAfter) {
        return;
    }
    const D3D12_TEXTURE_BARRIER barrier{
        .SyncBefore = target.sync,
        .SyncAfter = syncAfter,
        .AccessBefore = target.access,
        .AccessAfter = accessAfter,
        .LayoutBefore = target.layout,
        .LayoutAfter = layoutAfter,
        .pResource = target.allocation->GetResource(),
        .Subresources = {
            .IndexOrFirstMipLevel = 0,
            .NumMipLevels = 1,
            .FirstArraySlice = 0,
            .NumArraySlices = 1,
            .FirstPlane = 0,
            .NumPlanes = 1,
        },
        .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
    };
    const D3D12_BARRIER_GROUP group{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 1,
        .pTextureBarriers = &barrier,
    };
    commandList->Barrier(1, &group);
    target.layout = layoutAfter;
    target.sync = syncAfter;
    target.access = accessAfter;
}

DirectX::XMFLOAT2 TemporalAA::ComputeJitterPixels(uint32_t frameIndex) const noexcept {
    const uint32_t idx = (frameIndex % kJitterSequenceLength) + 1u;
    return DirectX::XMFLOAT2{
        Halton(idx, 2u) - 0.5f,
        Halton(idx, 3u) - 0.5f,
    };
}

void TemporalAA::Execute(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    HdrPipeline& hdrPipeline,
    uint32_t depthSrvIndex,
    uint32_t prevDepthSrvIndex,
    uint32_t linearClampSamplerIndex,
    uint32_t pointClampSamplerIndex,
    uint32_t backBufferIndex,
    const DirectX::XMMATRIX& unjitteredViewProj,
    const DirectX::XMFLOAT2& jitterPixels,
    float currPreExposure,
    float manualExposure,
    const TaaSettings& settings) {
    if (!m_initialized || !commandList || !rootSignature || !settings.enabled ||
        m_width == 0u || m_height == 0u || depthSrvIndex == UINT32_MAX) {
        return;
    }

    const uint32_t slot = backBufferIndex % kFrameCount;
    if (!m_cbMapped[slot]) {
        return;
    }

    const uint32_t exposureSrvIndex = hdrPipeline.PrepareExposureForComputeRead(commandList);

    DirectX::XMVECTOR det{};
    const DirectX::XMMATRIX invViewProj = DirectX::XMMatrixInverse(&det, unjitteredViewProj);

    TemporalAAConstantsData cb{};
    DirectX::XMStoreFloat4x4(&cb.viewProj, unjitteredViewProj);
    DirectX::XMStoreFloat4x4(&cb.invViewProj, invViewProj);
    if (m_historyValid) {
        cb.prevViewProj = m_prevUnjitteredViewProj;
        cb.prevInvViewProj = m_prevUnjitteredInvViewProj;
    } else {
        DirectX::XMStoreFloat4x4(&cb.prevViewProj, unjitteredViewProj);
        DirectX::XMStoreFloat4x4(&cb.prevInvViewProj, invViewProj);
    }
    cb.invResolution = DirectX::XMFLOAT2{
        1.0f / static_cast<float>(m_width),
        1.0f / static_cast<float>(m_height),
    };
    cb.resolution = DirectX::XMFLOAT2{
        static_cast<float>(m_width),
        static_cast<float>(m_height),
    };
    cb.jitterUv = DirectX::XMFLOAT2{
        jitterPixels.x * cb.invResolution.x,
        jitterPixels.y * cb.invResolution.y,
    };
    cb.prevJitterUv = m_historyValid ? m_prevJitterUv : cb.jitterUv;
    cb.preExposure = std::max(currPreExposure, 1e-12f);
    cb.manualExposure = std::max(manualExposure, 1e-4f);
    cb.prevDepthSrvIndex = m_historyValid ? prevDepthSrvIndex : UINT32_MAX;
    cb.exposureSrvIndex = exposureSrvIndex;
    std::memcpy(m_cbMapped[slot], &cb, sizeof(cb));

    const float safePrevExp = std::max(m_prevPreExposure, 1e-12f);
    const float preExposureRatio = m_historyValid
        ? std::clamp(cb.preExposure / safePrevExp, 0.01f, 100.0f)
        : 1.0f;

    HistoryTarget& prevHistory = m_history[1u - m_currHistoryIndex];
    HistoryTarget& currHistory = m_history[m_currHistoryIndex];

    // Prepare textures:
    //  - HDR target -> SRV (read current frame)
    //  - prevHistory -> SRV (if valid)
    //  - currHistory -> UAV (write resolved frame)
    hdrPipeline.TransitionHdrToSrv(commandList);
    if (m_historyValid) {
        TransitionHistory(
            commandList,
            prevHistory,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
    }
    const bool debugActive = (settings.debugViewMode & kTaaDebugViewMask) != 0u;

    TransitionHistory(
        commandList,
        currHistory,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
    if (debugActive) {
        TransitionHistory(
            commandList,
            m_debugTarget,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
    }

    uint32_t taaFlags = (settings.debugViewMode & kTaaDebugViewMask) << kTaaDebugViewShift;
    if (m_historyValid) {
        taaFlags |= kTaaFlagHistoryValid;
    }
    if (settings.sharpenEnabled && settings.sharpenStrength > 1e-4f) {
        taaFlags |= kTaaFlagSharpenEnable;
    }

    commandList->SetComputeRootSignature(rootSignature);

    const TaaRootConstants resolveRc{
        .cbvIndex = m_cbvIndices[slot],
        .currHdrSrvIndex = hdrPipeline.GetHdrSrvIndex(),
        .depthSrvIndex = depthSrvIndex,
        .prevHistorySrvIndex = prevHistory.srvIndex,
        .currHistoryUavIndex = currHistory.uavIndex,
        .outputHdrUavIndex = debugActive ? m_debugTarget.uavIndex : hdrPipeline.GetHdrUavIndex(),
        .linearClampSamplerIndex = linearClampSamplerIndex,
        .pointClampSamplerIndex = pointClampSamplerIndex,
        .width = m_width,
        .height = m_height,
        .flags = taaFlags,
        .sharpenStrength = settings.sharpenStrength,
        .feedbackMin = settings.feedbackMin,
        .feedbackMax = settings.feedbackMax,
        .varianceGamma = settings.varianceGamma,
        .preExposureRatio = preExposureRatio,
    };
    commandList->SetPipelineState(m_resolvePso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &resolveRc, 0);
    commandList->Dispatch(ComputeThreadGroups(m_width), ComputeThreadGroups(m_height), 1);

    // Pass 2: Sharpen / Copy resolved unsharpened history (or debug vis) -> HDR target.
    if (debugActive) {
        TransitionHistory(
            commandList,
            m_debugTarget,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
    } else {
        TransitionHistory(
            commandList,
            currHistory,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
    }
    hdrPipeline.TransitionHdrToUav(commandList);

    const TaaRootConstants sharpenRc{
        .cbvIndex = m_cbvIndices[slot],
        .currHdrSrvIndex = hdrPipeline.GetHdrSrvIndex(),
        .depthSrvIndex = depthSrvIndex,
        .prevHistorySrvIndex = debugActive ? m_debugTarget.srvIndex : currHistory.srvIndex,
        .currHistoryUavIndex = currHistory.uavIndex,
        .outputHdrUavIndex = hdrPipeline.GetHdrUavIndex(),
        .linearClampSamplerIndex = linearClampSamplerIndex,
        .pointClampSamplerIndex = pointClampSamplerIndex,
        .width = m_width,
        .height = m_height,
        .flags = taaFlags,
        .sharpenStrength = settings.sharpenStrength,
        .feedbackMin = settings.feedbackMin,
        .feedbackMax = settings.feedbackMax,
        .varianceGamma = settings.varianceGamma,
        .preExposureRatio = preExposureRatio,
    };
    commandList->SetPipelineState(m_sharpenPso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &sharpenRc, 0);
    commandList->Dispatch(ComputeThreadGroups(m_width), ComputeThreadGroups(m_height), 1);

    // Store unjittered VP, invVP, jitter, and exposure for next frame, flip ping-pong index.
    DirectX::XMStoreFloat4x4(&m_prevUnjitteredViewProj, unjitteredViewProj);
    DirectX::XMStoreFloat4x4(&m_prevUnjitteredInvViewProj, invViewProj);
    m_prevJitterUv = cb.jitterUv;
    m_prevPreExposure = cb.preExposure;
    m_historyValid = true;
    m_currHistoryIndex = 1u - m_currHistoryIndex;
}
