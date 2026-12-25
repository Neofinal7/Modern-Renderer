#include "HdrPipeline.hpp"

#include "Dx12Context.hpp"
#include "GpuProfiler.hpp"

#include <d3dx12.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

constexpr uint32_t kAutoExposureFlagEnabled = 1u << 0u;
constexpr uint32_t kAutoExposureFlagSnapInstant = 1u << 1u;

constexpr uint32_t kTonemapFlagBypass = 1u << 0u;
constexpr uint32_t kTonemapFlagEnableBloom = 1u << 1u;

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
        std::fprintf(stderr, "[DX12 ERROR] Failed to open shader binary: %s\n", filePath.string().c_str());
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size <= 0) {
        std::fprintf(stderr, "[DX12 ERROR] Shader binary is empty or unreadable: %s\n", filePath.string().c_str());
        return false;
    }
    outBytes.resize(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(outBytes.data()), size)) {
        std::fprintf(stderr, "[DX12 ERROR] Failed to read shader binary: %s\n", filePath.string().c_str());
        return false;
    }
    return true;
}

D3D12_TEXTURE_BARRIER MakeSubresourceBarrier(
    ID3D12Resource* resource,
    uint32_t mipLevel,
    D3D12_BARRIER_SYNC syncBefore,
    D3D12_BARRIER_SYNC syncAfter,
    D3D12_BARRIER_ACCESS accessBefore,
    D3D12_BARRIER_ACCESS accessAfter,
    D3D12_BARRIER_LAYOUT layoutBefore,
    D3D12_BARRIER_LAYOUT layoutAfter) noexcept {
    return D3D12_TEXTURE_BARRIER{
        .SyncBefore = syncBefore,
        .SyncAfter = syncAfter,
        .AccessBefore = accessBefore,
        .AccessAfter = accessAfter,
        .LayoutBefore = layoutBefore,
        .LayoutAfter = layoutAfter,
        .pResource = resource,
        .Subresources = {
            .IndexOrFirstMipLevel = mipLevel,
            .NumMipLevels = 1,
            .FirstArraySlice = 0,
            .NumArraySlices = 1,
            .FirstPlane = 0,
            .NumPlanes = 1,
        },
        .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
    };
}

} // namespace

HdrPipeline::~HdrPipeline() {
    if (m_exposureReadbackAllocation && m_exposureReadbackMapped) {
        const D3D12_RANGE writtenRange{ 0, 0 };
        m_exposureReadbackAllocation->GetResource()->Unmap(0, &writtenRange);
        m_exposureReadbackMapped = nullptr;
    }
    m_histogramClearPso.Reset();
    m_exposureHistogramPso.Reset();
    m_exposureAdaptPso.Reset();
    m_bloomDownsamplePso.Reset();
    m_bloomUpsamplePso.Reset();
    m_tonemapPipelineState.Reset();
    m_histogramAllocation.Reset();
    m_exposureAllocation.Reset();
    m_exposureReadbackAllocation.Reset();
    m_bloomDownAllocation.Reset();
    m_bloomUpAllocation.Reset();
    m_hdrAllocation.Reset();
    m_ldrAllocation.Reset();
    m_hdrRtvHeap.Reset();
}

bool HdrPipeline::Initialize(Dx12Context& dx12, uint32_t width, uint32_t height) {
    static_assert(kExposureReadbackSlots == Dx12Context::kBackBufferCount,
        "HdrPipeline exposure readback slots must match swapchain back buffer count.");

    if (m_initialized) {
        return true;
    }
    m_bloomDownSrvIndices.fill(Dx12Context::kInvalidDescriptorIndex);
    m_bloomDownUavIndices.fill(Dx12Context::kInvalidDescriptorIndex);
    m_bloomUpSrvIndices.fill(Dx12Context::kInvalidDescriptorIndex);
    m_bloomUpUavIndices.fill(Dx12Context::kInvalidDescriptorIndex);
    m_bloomDownLayouts.fill(D3D12_BARRIER_LAYOUT_UNDEFINED);
    m_bloomUpLayouts.fill(D3D12_BARRIER_LAYOUT_UNDEFINED);
    m_exposureReadbackValid.fill(false);

    ID3D12Device16* device = dx12.GetDevice();
    if (!device || !dx12.GetAllocator() || width == 0 || height == 0) {
        return false;
    }

    const D3D12_DESCRIPTOR_HEAP_DESC rtvHeapDesc{
        .Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        .NumDescriptors = 1,
        .Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        .NodeMask = 0,
    };
    const HRESULT hr = device->CreateDescriptorHeap(&rtvHeapDesc, IID_PPV_ARGS(&m_hdrRtvHeap));
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreateDescriptorHeap(HDR RTV) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        Shutdown(dx12);
        return false;
    }
    m_hdrRtvHeap->SetName(L"HdrTargetRtvHeap");

    if (!CreatePipeline(dx12) || !CreateAutoExposureResources(dx12) || !CreateTargets(dx12, width, height)) {
        Shutdown(dx12);
        return false;
    }

    m_initialized = true;
    return true;
}

bool HdrPipeline::Resize(Dx12Context& dx12, uint32_t width, uint32_t height) {
    if (!m_initialized || width == 0 || height == 0) {
        return true;
    }
    if (width == m_width && height == m_height && m_hdrAllocation && m_ldrAllocation) {
        return true;
    }

    ReleaseTargets(dx12);
    return CreateTargets(dx12, width, height);
}

void HdrPipeline::Shutdown(Dx12Context& dx12) {
    ReleaseTargets(dx12);
    ReleaseAutoExposureResources(dx12);
    m_histogramClearPso.Reset();
    m_exposureHistogramPso.Reset();
    m_exposureAdaptPso.Reset();
    m_bloomDownsamplePso.Reset();
    m_bloomUpsamplePso.Reset();
    m_tonemapPipelineState.Reset();
    m_hdrRtvHeap.Reset();
    m_initialized = false;
}

bool HdrPipeline::CreateAutoExposureResources(Dx12Context& dx12) {
    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();
    if (!device || !allocator) {
        return false;
    }

    const D3D12MA::ALLOCATION_DESC defaultAllocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_DEFAULT,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };

    const D3D12_RESOURCE_DESC1 histDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = static_cast<uint64_t>(kHistogramBinCount) * sizeof(uint32_t),
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    HRESULT hr = allocator->CreateResource3(
        &defaultAllocDesc,
        &histDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &m_histogramAllocation,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreateResource3(HdrLuminanceHistogram) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        return false;
    }
    m_histogramAllocation->SetName(L"HdrLuminanceHistogram");
    m_histogramAllocation->GetResource()->SetName(L"HdrLuminanceHistogram");

    m_histogramUavIndex = dx12.AllocateBindlessSlot();
    if (m_histogramUavIndex == Dx12Context::kInvalidDescriptorIndex) {
        std::fprintf(stderr, "[DX12 ERROR] Bindless descriptor heap exhausted for HDR histogram UAV.\n");
        return false;
    }
    const D3D12_UNORDERED_ACCESS_VIEW_DESC histUavDesc{
        .Format = DXGI_FORMAT_UNKNOWN,
        .ViewDimension = D3D12_UAV_DIMENSION_BUFFER,
        .Buffer = {
            .FirstElement = 0,
            .NumElements = kHistogramBinCount,
            .StructureByteStride = sizeof(uint32_t),
            .CounterOffsetInBytes = 0,
            .Flags = D3D12_BUFFER_UAV_FLAG_NONE,
        },
    };
    device->CreateUnorderedAccessView(
        m_histogramAllocation->GetResource(),
        nullptr,
        &histUavDesc,
        dx12.GetBindlessCpuHandle(m_histogramUavIndex));

    const D3D12_RESOURCE_DESC1 exposureDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = sizeof(GpuExposureState),
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    hr = allocator->CreateResource3(
        &defaultAllocDesc,
        &exposureDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &m_exposureAllocation,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreateResource3(HdrExposureState) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        return false;
    }
    m_exposureAllocation->SetName(L"HdrExposureState");
    m_exposureAllocation->GetResource()->SetName(L"HdrExposureState");

    m_exposureUavIndex = dx12.AllocateBindlessSlot();
    if (m_exposureUavIndex == Dx12Context::kInvalidDescriptorIndex) {
        std::fprintf(stderr, "[DX12 ERROR] Bindless descriptor heap exhausted for HDR exposure UAV.\n");
        return false;
    }
    const D3D12_UNORDERED_ACCESS_VIEW_DESC exposureUavDesc{
        .Format = DXGI_FORMAT_UNKNOWN,
        .ViewDimension = D3D12_UAV_DIMENSION_BUFFER,
        .Buffer = {
            .FirstElement = 0,
            .NumElements = 1,
            .StructureByteStride = sizeof(GpuExposureState),
            .CounterOffsetInBytes = 0,
            .Flags = D3D12_BUFFER_UAV_FLAG_NONE,
        },
    };
    device->CreateUnorderedAccessView(
        m_exposureAllocation->GetResource(),
        nullptr,
        &exposureUavDesc,
        dx12.GetBindlessCpuHandle(m_exposureUavIndex));

    m_exposureSrvIndex = dx12.AllocateBindlessSlot();
    if (m_exposureSrvIndex == Dx12Context::kInvalidDescriptorIndex) {
        std::fprintf(stderr, "[DX12 ERROR] Bindless descriptor heap exhausted for HDR exposure SRV.\n");
        return false;
    }
    const D3D12_SHADER_RESOURCE_VIEW_DESC exposureSrvDesc{
        .Format = DXGI_FORMAT_UNKNOWN,
        .ViewDimension = D3D12_SRV_DIMENSION_BUFFER,
        .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        .Buffer = {
            .FirstElement = 0,
            .NumElements = 1,
            .StructureByteStride = sizeof(GpuExposureState),
            .Flags = D3D12_BUFFER_SRV_FLAG_NONE,
        },
    };
    device->CreateShaderResourceView(
        m_exposureAllocation->GetResource(),
        &exposureSrvDesc,
        dx12.GetBindlessCpuHandle(m_exposureSrvIndex));

    const uint64_t readbackSize = static_cast<uint64_t>(kExposureReadbackSlots) * sizeof(GpuExposureState);
    const D3D12_RESOURCE_DESC1 readbackDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = readbackSize,
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };
    const D3D12MA::ALLOCATION_DESC readbackAllocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_READBACK,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    hr = allocator->CreateResource3(
        &readbackAllocDesc,
        &readbackDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &m_exposureReadbackAllocation,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreateResource3(HdrExposureReadback) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        return false;
    }
    m_exposureReadbackAllocation->SetName(L"HdrExposureReadback");
    m_exposureReadbackAllocation->GetResource()->SetName(L"HdrExposureReadback");

    const D3D12_RANGE readRange{ 0, static_cast<SIZE_T>(readbackSize) };
    hr = m_exposureReadbackAllocation->GetResource()->Map(0, &readRange, reinterpret_cast<void**>(&m_exposureReadbackMapped));
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] Map(HdrExposureReadback) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        return false;
    }

    m_histogramSync = D3D12_BARRIER_SYNC_NONE;
    m_histogramAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;
    m_histogramClearedOnce = false;
    m_exposureSync = D3D12_BARRIER_SYNC_NONE;
    m_exposureAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;
    m_exposureReadbackHasCopied = false;
    m_exposureResetPending = true;
    m_pendingExposureCopySlot = UINT32_MAX;
    m_exposureReadbackValid.fill(false);
    m_lastExposureTelemetry = {};
    return true;
}

void HdrPipeline::ReleaseAutoExposureResources(Dx12Context& dx12) {
    if (m_histogramUavIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_histogramUavIndex);
        m_histogramUavIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    if (m_exposureUavIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_exposureUavIndex);
        m_exposureUavIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    if (m_exposureSrvIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_exposureSrvIndex);
        m_exposureSrvIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    if (m_exposureReadbackAllocation && m_exposureReadbackMapped) {
        const D3D12_RANGE writtenRange{ 0, 0 };
        m_exposureReadbackAllocation->GetResource()->Unmap(0, &writtenRange);
        m_exposureReadbackMapped = nullptr;
    }
    m_exposureReadbackAllocation.Reset();
    m_exposureAllocation.Reset();
    m_histogramAllocation.Reset();
    m_histogramSync = D3D12_BARRIER_SYNC_NONE;
    m_histogramAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;
    m_histogramClearedOnce = false;
    m_exposureSync = D3D12_BARRIER_SYNC_NONE;
    m_exposureAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;
    m_exposureReadbackHasCopied = false;
    m_exposureResetPending = true;
    m_pendingExposureCopySlot = UINT32_MAX;
    m_exposureReadbackValid.fill(false);
    m_lastExposureTelemetry = {};
}

void HdrPipeline::ReleaseTargets(Dx12Context& dx12) {
    if (m_hdrSrvIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_hdrSrvIndex);
        m_hdrSrvIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    if (m_hdrUavIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_hdrUavIndex);
        m_hdrUavIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    if (m_ldrUavIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_ldrUavIndex);
        m_ldrUavIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    for (uint32_t m = 0; m < kMaxBloomMips; ++m) {
        if (m_bloomDownSrvIndices[m] != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(m_bloomDownSrvIndices[m]);
            m_bloomDownSrvIndices[m] = Dx12Context::kInvalidDescriptorIndex;
        }
        if (m_bloomDownUavIndices[m] != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(m_bloomDownUavIndices[m]);
            m_bloomDownUavIndices[m] = Dx12Context::kInvalidDescriptorIndex;
        }
        if (m_bloomUpSrvIndices[m] != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(m_bloomUpSrvIndices[m]);
            m_bloomUpSrvIndices[m] = Dx12Context::kInvalidDescriptorIndex;
        }
        if (m_bloomUpUavIndices[m] != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(m_bloomUpUavIndices[m]);
            m_bloomUpUavIndices[m] = Dx12Context::kInvalidDescriptorIndex;
        }
        m_bloomDownLayouts[m] = D3D12_BARRIER_LAYOUT_UNDEFINED;
        m_bloomUpLayouts[m] = D3D12_BARRIER_LAYOUT_UNDEFINED;
        m_bloomMipWidths[m] = 0;
        m_bloomMipHeights[m] = 0;
    }
    m_bloomMipCount = 0;
    m_bloomDownAllocation.Reset();
    m_bloomUpAllocation.Reset();
    m_hdrAllocation.Reset();
    m_ldrAllocation.Reset();
    m_hdrLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    m_hdrSync = D3D12_BARRIER_SYNC_NONE;
    m_hdrAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;
    m_ldrLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    m_exposureResetPending = true;
    m_width = 0;
    m_height = 0;
}

bool HdrPipeline::CreateBloomTargets(Dx12Context& dx12, uint32_t width, uint32_t height) {
    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();
    if (!device || !allocator) {
        return false;
    }

    const uint32_t w0 = std::max(1u, width / 2u);
    const uint32_t h0 = std::max(1u, height / 2u);
    const uint32_t mipCount = ComputeBloomMipCount(width, height);

    const D3D12MA::ALLOCATION_DESC allocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_DEFAULT,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    const D3D12_RESOURCE_DESC1 bloomDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        .Alignment = 0,
        .Width = w0,
        .Height = h0,
        .DepthOrArraySize = 1,
        .MipLevels = static_cast<UINT16>(mipCount),
        .Format = kHdrFormat,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN,
        .Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    HRESULT hr = allocator->CreateResource3(
        &allocDesc,
        &bloomDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &m_bloomDownAllocation,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreateResource3(BloomDownChain) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        return false;
    }
    m_bloomDownAllocation->SetName(L"HdrBloomDownChain");
    m_bloomDownAllocation->GetResource()->SetName(L"HdrBloomDownChain");

    hr = allocator->CreateResource3(
        &allocDesc,
        &bloomDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &m_bloomUpAllocation,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreateResource3(BloomUpChain) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        return false;
    }
    m_bloomUpAllocation->SetName(L"HdrBloomUpChain");
    m_bloomUpAllocation->GetResource()->SetName(L"HdrBloomUpChain");

    m_bloomMipCount = mipCount;
    uint32_t mipW = w0;
    uint32_t mipH = h0;
    for (uint32_t m = 0; m < mipCount; ++m) {
        m_bloomMipWidths[m] = mipW;
        m_bloomMipHeights[m] = mipH;
        m_bloomDownLayouts[m] = D3D12_BARRIER_LAYOUT_UNDEFINED;
        m_bloomUpLayouts[m] = D3D12_BARRIER_LAYOUT_UNDEFINED;

        const D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{
            .Format = kHdrFormat,
            .ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D,
            .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            .Texture2D = {
                .MostDetailedMip = m,
                .MipLevels = 1,
                .PlaneSlice = 0,
                .ResourceMinLODClamp = 0.0f,
            },
        };
        const D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{
            .Format = kHdrFormat,
            .ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D,
            .Texture2D = {
                .MipSlice = m,
                .PlaneSlice = 0,
            },
        };

        m_bloomDownSrvIndices[m] = dx12.AllocateBindlessSlot();
        m_bloomDownUavIndices[m] = dx12.AllocateBindlessSlot();
        m_bloomUpSrvIndices[m] = dx12.AllocateBindlessSlot();
        m_bloomUpUavIndices[m] = dx12.AllocateBindlessSlot();
        if (m_bloomDownSrvIndices[m] == Dx12Context::kInvalidDescriptorIndex ||
            m_bloomDownUavIndices[m] == Dx12Context::kInvalidDescriptorIndex ||
            m_bloomUpSrvIndices[m] == Dx12Context::kInvalidDescriptorIndex ||
            m_bloomUpUavIndices[m] == Dx12Context::kInvalidDescriptorIndex) {
            std::fprintf(stderr, "[DX12 ERROR] Bindless descriptor heap exhausted for Bloom mip %u.\n", m);
            return false;
        }

        device->CreateShaderResourceView(
            m_bloomDownAllocation->GetResource(), &srvDesc, dx12.GetBindlessCpuHandle(m_bloomDownSrvIndices[m]));
        device->CreateUnorderedAccessView(
            m_bloomDownAllocation->GetResource(), nullptr, &uavDesc, dx12.GetBindlessCpuHandle(m_bloomDownUavIndices[m]));
        device->CreateShaderResourceView(
            m_bloomUpAllocation->GetResource(), &srvDesc, dx12.GetBindlessCpuHandle(m_bloomUpSrvIndices[m]));
        device->CreateUnorderedAccessView(
            m_bloomUpAllocation->GetResource(), nullptr, &uavDesc, dx12.GetBindlessCpuHandle(m_bloomUpUavIndices[m]));

        mipW = std::max(1u, mipW / 2u);
        mipH = std::max(1u, mipH / 2u);
    }

    return true;
}

bool HdrPipeline::CreateTargets(Dx12Context& dx12, uint32_t width, uint32_t height) {
    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();
    if (!device || !allocator) {
        return false;
    }

    const D3D12MA::ALLOCATION_DESC allocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_DEFAULT,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };

    const D3D12_RESOURCE_DESC1 hdrDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        .Alignment = 0,
        .Width = width,
        .Height = height,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = kHdrFormat,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN,
        .Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    const D3D12_CLEAR_VALUE hdrClear{
        .Format = kHdrFormat,
        .Color = { kClearColor[0], kClearColor[1], kClearColor[2], kClearColor[3] },
    };

    HRESULT hr = allocator->CreateResource3(
        &allocDesc,
        &hdrDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        &hdrClear,
        0,
        nullptr,
        &m_hdrAllocation,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreateResource3(HdrTarget) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        return false;
    }
    m_hdrAllocation->SetName(L"HdrColorTarget");
    m_hdrAllocation->GetResource()->SetName(L"HdrColorTarget");

    const D3D12_RENDER_TARGET_VIEW_DESC rtvDesc{
        .Format = kHdrFormat,
        .ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D,
        .Texture2D = { .MipSlice = 0, .PlaneSlice = 0 },
    };
    device->CreateRenderTargetView(
        m_hdrAllocation->GetResource(),
        &rtvDesc,
        m_hdrRtvHeap->GetCPUDescriptorHandleForHeapStart());

    m_hdrSrvIndex = dx12.AllocateBindlessSlot();
    if (m_hdrSrvIndex == Dx12Context::kInvalidDescriptorIndex) {
        std::fprintf(stderr, "[DX12 ERROR] Bindless descriptor heap exhausted for HdrTarget SRV.\n");
        ReleaseTargets(dx12);
        return false;
    }
    const D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{
        .Format = kHdrFormat,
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
        m_hdrAllocation->GetResource(),
        &srvDesc,
        dx12.GetBindlessCpuHandle(m_hdrSrvIndex));

    m_hdrUavIndex = dx12.AllocateBindlessSlot();
    if (m_hdrUavIndex == Dx12Context::kInvalidDescriptorIndex) {
        std::fprintf(stderr, "[DX12 ERROR] Bindless descriptor heap exhausted for HdrTarget UAV.\n");
        ReleaseTargets(dx12);
        return false;
    }
    const D3D12_UNORDERED_ACCESS_VIEW_DESC hdrUavDesc{
        .Format = kHdrFormat,
        .ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D,
        .Texture2D = { .MipSlice = 0, .PlaneSlice = 0 },
    };
    device->CreateUnorderedAccessView(
        m_hdrAllocation->GetResource(),
        nullptr,
        &hdrUavDesc,
        dx12.GetBindlessCpuHandle(m_hdrUavIndex));

    const D3D12_RESOURCE_DESC1 ldrDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        .Alignment = 0,
        .Width = width,
        .Height = height,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = kLdrFormat,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN,
        .Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    hr = allocator->CreateResource3(
        &allocDesc,
        &ldrDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &m_ldrAllocation,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreateResource3(LdrTarget) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        ReleaseTargets(dx12);
        return false;
    }
    m_ldrAllocation->SetName(L"LdrTonemappedTarget");
    m_ldrAllocation->GetResource()->SetName(L"LdrTonemappedTarget");

    m_ldrUavIndex = dx12.AllocateBindlessSlot();
    if (m_ldrUavIndex == Dx12Context::kInvalidDescriptorIndex) {
        std::fprintf(stderr, "[DX12 ERROR] Bindless descriptor heap exhausted for LdrTarget UAV.\n");
        ReleaseTargets(dx12);
        return false;
    }
    const D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{
        .Format = kLdrFormat,
        .ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D,
        .Texture2D = { .MipSlice = 0, .PlaneSlice = 0 },
    };
    device->CreateUnorderedAccessView(
        m_ldrAllocation->GetResource(),
        nullptr,
        &uavDesc,
        dx12.GetBindlessCpuHandle(m_ldrUavIndex));

    if (!CreateBloomTargets(dx12, width, height)) {
        ReleaseTargets(dx12);
        return false;
    }

    m_hdrLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    m_hdrSync = D3D12_BARRIER_SYNC_NONE;
    m_hdrAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;
    m_ldrLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    m_width = width;
    m_height = height;
    return true;
}

bool HdrPipeline::CreateComputePso(
    Dx12Context& dx12,
    const wchar_t* shaderFilename,
    const wchar_t* debugName,
    Microsoft::WRL::ComPtr<ID3D12PipelineState>& outPso) {
    const std::filesystem::path exeDir = GetExecutableDir();
    if (exeDir.empty()) {
        std::fprintf(stderr, "[DX12 ERROR] Failed to determine executable directory for HDR shader.\n");
        return false;
    }

    std::vector<uint8_t> csBytecode;
    if (!ReadShaderBytecode(exeDir / L"shaders" / shaderFilename, csBytecode)) {
        return false;
    }

    struct alignas(void*) ComputePipelineStateStream {
        CD3DX12_PIPELINE_STATE_STREAM_ROOT_SIGNATURE pRootSignature;
        CD3DX12_PIPELINE_STATE_STREAM_CS CS;
    } psoStream{
        .pRootSignature = dx12.GetUniversalRootSignature(),
        .CS = D3D12_SHADER_BYTECODE{ csBytecode.data(), csBytecode.size() },
    };

    const D3D12_PIPELINE_STATE_STREAM_DESC streamDesc{
        .SizeInBytes = sizeof(psoStream),
        .pPipelineStateSubobjectStream = &psoStream,
    };

    const HRESULT hr = dx12.GetDevice()->CreatePipelineState(&streamDesc, IID_PPV_ARGS(&outPso));
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreatePipelineState(%ls) failed (0x%08lX)\n", debugName, static_cast<unsigned long>(hr));
        return false;
    }
    outPso->SetName(debugName);
    return true;
}

bool HdrPipeline::CreatePipeline(Dx12Context& dx12) {
    return CreateComputePso(dx12, L"hdr_histogram_clear.cs.dxil", L"HdrHistogramClearPSO", m_histogramClearPso) &&
           CreateComputePso(dx12, L"hdr_exposure_histogram.cs.dxil", L"HdrExposureHistogramPSO", m_exposureHistogramPso) &&
           CreateComputePso(dx12, L"hdr_exposure_adapt.cs.dxil", L"HdrExposureAdaptPSO", m_exposureAdaptPso) &&
           CreateComputePso(dx12, L"hdr_bloom_downsample.cs.dxil", L"HdrBloomDownsamplePSO", m_bloomDownsamplePso) &&
           CreateComputePso(dx12, L"hdr_bloom_upsample.cs.dxil", L"HdrBloomUpsamplePSO", m_bloomUpsamplePso) &&
           CreateComputePso(dx12, L"tonemap.cs.dxil", L"TonemapComputePSO", m_tonemapPipelineState);
}

bool HdrPipeline::ReadExposureTelemetry(uint32_t frameSlot) noexcept {
    if (!m_initialized || !m_exposureReadbackMapped || frameSlot >= kExposureReadbackSlots) {
        return false;
    }
    if (!m_exposureReadbackValid[frameSlot]) {
        return false;
    }
    m_exposureReadbackValid[frameSlot] = false;

    GpuExposureState state{};
    std::memcpy(&state, m_exposureReadbackMapped + static_cast<size_t>(frameSlot) * sizeof(GpuExposureState), sizeof(state));
    if (state.initialized == 0u) {
        return false;
    }

    m_lastExposureTelemetry = HdrExposureTelemetry{
        .adaptedLuminance = state.adaptedLuminance,
        .exposureMultiplier = state.exposureMultiplier,
        .targetLuminance = state.targetLuminance,
        .effectiveEv100 = state.effectiveEv100,
        .validPixelWeight = state.validPixelWeight,
        .valid = true,
    };
    return true;
}

uint32_t HdrPipeline::PrepareExposureForComputeRead(ID3D12GraphicsCommandList10* commandList) {
    if (!m_initialized || !commandList || !m_exposureAllocation ||
        m_exposureSrvIndex == Dx12Context::kInvalidDescriptorIndex ||
        m_exposureResetPending || m_exposureSync == D3D12_BARRIER_SYNC_NONE) {
        return UINT32_MAX;
    }

    if (m_exposureSync != D3D12_BARRIER_SYNC_COMPUTE_SHADING ||
        m_exposureAccess != D3D12_BARRIER_ACCESS_SHADER_RESOURCE) {
        const D3D12_BUFFER_BARRIER barrier{
            .SyncBefore = m_exposureSync,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = m_exposureAccess,
            .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            .pResource = m_exposureAllocation->GetResource(),
            .Offset = 0,
            .Size = UINT64_MAX,
        };
        const D3D12_BARRIER_GROUP group{
            .Type = D3D12_BARRIER_TYPE_BUFFER,
            .NumBarriers = 1,
            .pBufferBarriers = &barrier,
        };
        commandList->Barrier(1, &group);
        m_exposureSync = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        m_exposureAccess = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
    }

    return m_exposureSrvIndex;
}

void HdrPipeline::BeginScenePass(
    ID3D12GraphicsCommandList10* commandList,
    D3D12_CPU_DESCRIPTOR_HANDLE dsvHandle) {
    BindHdrRtv(commandList, dsvHandle, true);
}

void HdrPipeline::TransitionHdrToUav(ID3D12GraphicsCommandList10* commandList) {
    if (!m_hdrAllocation) {
        return;
    }
    if (m_hdrLayout != D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS ||
        m_hdrSync != D3D12_BARRIER_SYNC_COMPUTE_SHADING ||
        m_hdrAccess != D3D12_BARRIER_ACCESS_UNORDERED_ACCESS) {
        const D3D12_TEXTURE_BARRIER toHdrUavBarrier{
            .SyncBefore = m_hdrSync,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = m_hdrAccess,
            .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .LayoutBefore = m_hdrLayout,
            .LayoutAfter = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            .pResource = m_hdrAllocation->GetResource(),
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
        const D3D12_BARRIER_GROUP barrierGroup{
            .Type = D3D12_BARRIER_TYPE_TEXTURE,
            .NumBarriers = 1,
            .pTextureBarriers = &toHdrUavBarrier,
        };
        commandList->Barrier(1, &barrierGroup);
        m_hdrLayout = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
        m_hdrSync = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        m_hdrAccess = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
    }
}

void HdrPipeline::BindHdrRtv(
    ID3D12GraphicsCommandList10* commandList,
    D3D12_CPU_DESCRIPTOR_HANDLE dsvHandle,
    bool clear) {
    if (m_hdrLayout != D3D12_BARRIER_LAYOUT_RENDER_TARGET ||
        m_hdrSync != D3D12_BARRIER_SYNC_RENDER_TARGET ||
        m_hdrAccess != D3D12_BARRIER_ACCESS_RENDER_TARGET) {
        const D3D12_TEXTURE_BARRIER toHdrRtvBarrier{
            .SyncBefore = m_hdrSync,
            .SyncAfter = D3D12_BARRIER_SYNC_RENDER_TARGET,
            .AccessBefore = m_hdrAccess,
            .AccessAfter = D3D12_BARRIER_ACCESS_RENDER_TARGET,
            .LayoutBefore = m_hdrLayout,
            .LayoutAfter = D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            .pResource = m_hdrAllocation->GetResource(),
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
        const D3D12_BARRIER_GROUP barrierGroup{
            .Type = D3D12_BARRIER_TYPE_TEXTURE,
            .NumBarriers = 1,
            .pTextureBarriers = &toHdrRtvBarrier,
        };
        commandList->Barrier(1, &barrierGroup);
        m_hdrLayout = D3D12_BARRIER_LAYOUT_RENDER_TARGET;
        m_hdrSync = D3D12_BARRIER_SYNC_RENDER_TARGET;
        m_hdrAccess = D3D12_BARRIER_ACCESS_RENDER_TARGET;
    }

    const D3D12_CPU_DESCRIPTOR_HANDLE hdrRtv = m_hdrRtvHeap->GetCPUDescriptorHandleForHeapStart();
    if (clear) {
        commandList->ClearRenderTargetView(hdrRtv, kClearColor, 0, nullptr);
    }
    commandList->OMSetRenderTargets(1, &hdrRtv, FALSE, (dsvHandle.ptr != 0) ? &dsvHandle : nullptr);
}

void HdrPipeline::TransitionHdrToSrv(ID3D12GraphicsCommandList10* commandList) {
    if (!m_hdrAllocation) {
        return;
    }
    if (m_hdrLayout == D3D12_BARRIER_LAYOUT_SHADER_RESOURCE &&
        m_hdrSync == D3D12_BARRIER_SYNC_COMPUTE_SHADING &&
        m_hdrAccess == D3D12_BARRIER_ACCESS_SHADER_RESOURCE) {
        return;
    }
    const D3D12_TEXTURE_BARRIER toHdrSrvBarrier{
        .SyncBefore = m_hdrSync,
        .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        .AccessBefore = m_hdrAccess,
        .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        .LayoutBefore = m_hdrLayout,
        .LayoutAfter = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        .pResource = m_hdrAllocation->GetResource(),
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
    const D3D12_BARRIER_GROUP barrierGroup{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 1,
        .pTextureBarriers = &toHdrSrvBarrier,
    };
    commandList->Barrier(1, &barrierGroup);
    m_hdrLayout = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
    m_hdrSync = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
    m_hdrAccess = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
}

void HdrPipeline::ExecuteTonemap(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    bool bypassTonemap,
    const HdrPostProcessSettings& settings,
    uint32_t linearClampSamplerIndex,
    float baseEv100,
    uint32_t frameSlot,
    GpuProfiler* profiler) {
    const bool runBloom = !bypassTonemap && settings.bloomEnabled && settings.bloomIntensity > 0.0f &&
        m_bloomMipCount > 0u && m_bloomDownAllocation && m_bloomUpAllocation;
    const bool ldrFromUndefined = (m_ldrLayout == D3D12_BARRIER_LAYOUT_UNDEFINED);
    D3D12_TEXTURE_BARRIER preTexBarriers[2 + kMaxBloomMips]{
        {
            .SyncBefore = m_hdrSync,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = m_hdrAccess,
            .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            .LayoutBefore = m_hdrLayout,
            .LayoutAfter = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            .pResource = m_hdrAllocation->GetResource(),
            .Subresources = {
                .IndexOrFirstMipLevel = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                .NumMipLevels = 0,
                .FirstArraySlice = 0,
                .NumArraySlices = 0,
                .FirstPlane = 0,
                .NumPlanes = 0,
            },
            .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
        },
        {
            .SyncBefore = ldrFromUndefined ? D3D12_BARRIER_SYNC_NONE : D3D12_BARRIER_SYNC_COPY,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = ldrFromUndefined ? D3D12_BARRIER_ACCESS_NO_ACCESS : D3D12_BARRIER_ACCESS_COPY_SOURCE,
            .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .LayoutBefore = m_ldrLayout,
            .LayoutAfter = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            .pResource = m_ldrAllocation->GetResource(),
            .Subresources = {
                .IndexOrFirstMipLevel = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                .NumMipLevels = 0,
                .FirstArraySlice = 0,
                .NumArraySlices = 0,
                .FirstPlane = 0,
                .NumPlanes = 0,
            },
            .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
        },
    };
    uint32_t preTexCount = 2u;
    if (runBloom) {
        for (uint32_t m = 0; m < m_bloomMipCount; ++m) {
            const bool fromUndefined = (m_bloomDownLayouts[m] == D3D12_BARRIER_LAYOUT_UNDEFINED);
            preTexBarriers[preTexCount++] = MakeSubresourceBarrier(
                m_bloomDownAllocation->GetResource(),
                m,
                fromUndefined ? D3D12_BARRIER_SYNC_NONE : D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                fromUndefined ? D3D12_BARRIER_ACCESS_NO_ACCESS : D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                m_bloomDownLayouts[m],
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
            m_bloomDownLayouts[m] = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
        }
    }
    const D3D12_BUFFER_BARRIER preHistBarrier{
        .SyncBefore = m_histogramSync,
        .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        .AccessBefore = m_histogramAccess,
        .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        .pResource = m_histogramAllocation->GetResource(),
        .Offset = 0,
        .Size = UINT64_MAX,
    };
    D3D12_BARRIER_GROUP preGroups[2]{
        {
            .Type = D3D12_BARRIER_TYPE_TEXTURE,
            .NumBarriers = preTexCount,
            .pTextureBarriers = preTexBarriers,
        },
        {
            .Type = D3D12_BARRIER_TYPE_BUFFER,
            .NumBarriers = 1,
            .pBufferBarriers = &preHistBarrier,
        },
    };
    commandList->Barrier(bypassTonemap ? 1u : 2u, preGroups);
    m_hdrLayout = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
    m_hdrSync = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
    m_hdrAccess = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
    m_ldrLayout = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    if (!bypassTonemap) {
        m_histogramSync = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        m_histogramAccess = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
    }

    commandList->SetComputeRootSignature(rootSignature);

    if (bypassTonemap) {
        if (profiler) {
            profiler->Timestamp(commandList, GpuProfiler::SlotAfterAutoExposure);
            profiler->Timestamp(commandList, GpuProfiler::SlotAfterBloom);
        }
        m_pendingExposureCopySlot = UINT32_MAX;
        m_exposureResetPending = true;
        const TonemapRootConstants bypassRc{
            .hdrSrvIndex = m_hdrSrvIndex,
            .ldrUavIndex = m_ldrUavIndex,
            .bloomSrvIndex = Dx12Context::kInvalidDescriptorIndex,
            .exposureSrvIndex = Dx12Context::kInvalidDescriptorIndex,
            .linearClampSamplerIndex = linearClampSamplerIndex,
            .width = m_width,
            .height = m_height,
            .tonemapOperator = static_cast<uint32_t>(settings.tonemapOperator),
            .flags = kTonemapFlagBypass,
            .bloomIntensity = 0.0f,
            .manualExposure = 1.0f,
            .reserved0 = 0u,
            .reserved1 = {},
        };
        commandList->SetPipelineState(m_tonemapPipelineState.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &bypassRc, 0);
        commandList->Dispatch(ComputeThreadGroups(m_width), ComputeThreadGroups(m_height), 1);
        return;
    }

    // -------------------------------------------------------------------------
    // 1. Luminance Histogram Clear -> Build -> Temporal Exposure Adapt
    // -------------------------------------------------------------------------
    uint32_t aeFlags = 0u;
    if (settings.autoExposureEnabled) {
        aeFlags |= kAutoExposureFlagEnabled;
    }
    if (m_exposureResetPending) {
        aeFlags |= kAutoExposureFlagSnapInstant;
    }

    const HdrAutoExposureRootConstants aeRc{
        .hdrSrvIndex = m_hdrSrvIndex,
        .histogramUavIndex = m_histogramUavIndex,
        .exposureUavIndex = m_exposureUavIndex,
        .width = m_width,
        .height = m_height,
        .minLogLum = kMinLogLum,
        .invLogLumRange = 1.0f / (kMaxLogLum - kMinLogLum),
        .minEv100 = std::min(settings.autoExposureMinEv100, settings.autoExposureMaxEv100),
        .maxEv100 = std::max(settings.autoExposureMinEv100, settings.autoExposureMaxEv100),
        .deltaSeconds = std::max(0.0f, settings.deltaSeconds),
        .adaptSpeedUp = std::max(0.01f, settings.adaptSpeedUp),
        .adaptSpeedDown = std::max(0.01f, settings.adaptSpeedDown),
        .exposureCompensationEv = settings.exposureCompensationEv,
        .baseEv100 = baseEv100,
        .flags = aeFlags,
        .keyValue = kKeyValue,
    };

    // Only clear on first use; ExposureAdaptCS clears the histogram in-place every frame after reading.
    if (!m_histogramClearedOnce) {
        commandList->SetPipelineState(m_histogramClearPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &aeRc, 0);
        commandList->Dispatch(1, 1, 1);

        const D3D12_BUFFER_BARRIER histUavBarrier{
            .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .pResource = m_histogramAllocation->GetResource(),
            .Offset = 0,
            .Size = UINT64_MAX,
        };
        const D3D12_BARRIER_GROUP histUavGroup{
            .Type = D3D12_BARRIER_TYPE_BUFFER,
            .NumBarriers = 1,
            .pBufferBarriers = &histUavBarrier,
        };
        commandList->Barrier(1, &histUavGroup);
        m_histogramClearedOnce = true;
    }

    commandList->SetPipelineState(m_exposureHistogramPso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &aeRc, 0);
    commandList->Dispatch((m_width + 31u) / 32u, (m_height + 31u) / 32u, 1);

    const D3D12_BUFFER_BARRIER preAdaptBarriers[2] = {
        {
            .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .pResource = m_histogramAllocation->GetResource(),
            .Offset = 0,
            .Size = UINT64_MAX,
        },
        {
            .SyncBefore = m_exposureSync,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = m_exposureAccess,
            .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .pResource = m_exposureAllocation->GetResource(),
            .Offset = 0,
            .Size = UINT64_MAX,
        },
    };
    const D3D12_BARRIER_GROUP preAdaptGroup{
        .Type = D3D12_BARRIER_TYPE_BUFFER,
        .NumBarriers = 2,
        .pBufferBarriers = preAdaptBarriers,
    };
    commandList->Barrier(1, &preAdaptGroup);

    commandList->SetPipelineState(m_exposureAdaptPso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &aeRc, 0);
    commandList->Dispatch(1, 1, 1);
    m_exposureResetPending = false;

    // Defer exposure telemetry readback copy to CopyLdrToBackBuffer to avoid a mid-pass COMPUTE->COPY->COMPUTE stall.
    m_pendingExposureCopySlot = (m_exposureReadbackAllocation != nullptr && frameSlot < kExposureReadbackSlots)
        ? frameSlot
        : UINT32_MAX;
    const D3D12_BUFFER_BARRIER toExposureSrv{
        .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        .pResource = m_exposureAllocation->GetResource(),
        .Offset = 0,
        .Size = UINT64_MAX,
    };
    const D3D12_BARRIER_GROUP toExposureSrvGroup{
        .Type = D3D12_BARRIER_TYPE_BUFFER,
        .NumBarriers = 1,
        .pBufferBarriers = &toExposureSrv,
    };
    commandList->Barrier(1, &toExposureSrvGroup);
    m_exposureSync = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
    m_exposureAccess = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;

    if (profiler) {
        profiler->Timestamp(commandList, GpuProfiler::SlotAfterAutoExposure);
    }

    // -------------------------------------------------------------------------
    // 2. Energy-Conserving Multi-Mip Compute Bloom (Jimenez 2014 + Karis)
    // -------------------------------------------------------------------------
    uint32_t bloomSrvIndex = Dx12Context::kInvalidDescriptorIndex;
    if (runBloom) {
        // BloomDown mips were already transitioned to UAV in the batched pre-compute barrier above.
        commandList->SetPipelineState(m_bloomDownsamplePso.Get());

        for (uint32_t m = 0; m < m_bloomMipCount; ++m) {
            const uint32_t srcSrv = (m == 0u) ? m_hdrSrvIndex : m_bloomDownSrvIndices[m - 1u];
            const uint32_t srcW = (m == 0u) ? m_width : m_bloomMipWidths[m - 1u];
            const uint32_t srcH = (m == 0u) ? m_height : m_bloomMipHeights[m - 1u];
            const uint32_t dstW = m_bloomMipWidths[m];
            const uint32_t dstH = m_bloomMipHeights[m];

            const HdrBloomRootConstants bloomRc{
                .srcSrvIndex = srcSrv,
                .srcHighSrvIndex = Dx12Context::kInvalidDescriptorIndex,
                .dstUavIndex = m_bloomDownUavIndices[m],
                .exposureSrvIndex = m_exposureSrvIndex,
                .linearClampSamplerIndex = linearClampSamplerIndex,
                .srcWidth = srcW,
                .srcHeight = srcH,
                .dstWidth = dstW,
                .dstHeight = dstH,
                .isFirstMip = (m == 0u) ? 1u : 0u,
                .filterRadius = 1.0f,
                .scatter = settings.bloomScatter,
                .fireflyMax = kFireflyMax,
                .reserved0 = {},
            };
            commandList->SetComputeRoot32BitConstants(0, 16, &bloomRc, 0);
            commandList->Dispatch(ComputeThreadGroups(dstW), ComputeThreadGroups(dstH), 1);

            const D3D12_TEXTURE_BARRIER toSrv = MakeSubresourceBarrier(
                m_bloomDownAllocation->GetResource(),
                m,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
            const D3D12_BARRIER_GROUP toSrvGroup{
                .Type = D3D12_BARRIER_TYPE_TEXTURE,
                .NumBarriers = 1,
                .pTextureBarriers = &toSrv,
            };
            commandList->Barrier(1, &toSrvGroup);
            m_bloomDownLayouts[m] = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
        }

        if (m_bloomMipCount >= 2u) {
            // Batch all bloom upsample mip transitions to UAV in a single Barrier call.
            {
                const uint32_t upMipCount = m_bloomMipCount - 1u;
                D3D12_TEXTURE_BARRIER upUavBarriers[kMaxBloomMips]{};
                for (uint32_t mip = 0; mip < upMipCount; ++mip) {
                    const bool fromUndefined = (m_bloomUpLayouts[mip] == D3D12_BARRIER_LAYOUT_UNDEFINED);
                    upUavBarriers[mip] = MakeSubresourceBarrier(
                        m_bloomUpAllocation->GetResource(),
                        mip,
                        fromUndefined ? D3D12_BARRIER_SYNC_NONE : D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        fromUndefined ? D3D12_BARRIER_ACCESS_NO_ACCESS : D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        m_bloomUpLayouts[mip],
                        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
                    m_bloomUpLayouts[mip] = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
                }
                const D3D12_BARRIER_GROUP upUavGroup{
                    .Type = D3D12_BARRIER_TYPE_TEXTURE,
                    .NumBarriers = upMipCount,
                    .pTextureBarriers = upUavBarriers,
                };
                commandList->Barrier(1, &upUavGroup);
            }

            commandList->SetPipelineState(m_bloomUpsamplePso.Get());

            for (int32_t m = static_cast<int32_t>(m_bloomMipCount) - 2; m >= 0; --m) {
                const uint32_t mip = static_cast<uint32_t>(m);
                const uint32_t srcLowSrv = (mip == m_bloomMipCount - 2u)
                    ? m_bloomDownSrvIndices[mip + 1u]
                    : m_bloomUpSrvIndices[mip + 1u];
                const uint32_t srcHighSrv = m_bloomDownSrvIndices[mip];
                const uint32_t srcW = m_bloomMipWidths[mip + 1u];
                const uint32_t srcH = m_bloomMipHeights[mip + 1u];
                const uint32_t dstW = m_bloomMipWidths[mip];
                const uint32_t dstH = m_bloomMipHeights[mip];

                const HdrBloomRootConstants bloomRc{
                    .srcSrvIndex = srcLowSrv,
                    .srcHighSrvIndex = srcHighSrv,
                    .dstUavIndex = m_bloomUpUavIndices[mip],
                    .exposureSrvIndex = m_exposureSrvIndex,
                    .linearClampSamplerIndex = linearClampSamplerIndex,
                    .srcWidth = srcW,
                    .srcHeight = srcH,
                    .dstWidth = dstW,
                    .dstHeight = dstH,
                    .isFirstMip = 0u,
                    .filterRadius = 1.0f,
                    .scatter = settings.bloomScatter,
                    .fireflyMax = kFireflyMax,
                    .reserved0 = {},
                };
                commandList->SetComputeRoot32BitConstants(0, 16, &bloomRc, 0);
                commandList->Dispatch(ComputeThreadGroups(dstW), ComputeThreadGroups(dstH), 1);

                const D3D12_TEXTURE_BARRIER toSrv = MakeSubresourceBarrier(
                    m_bloomUpAllocation->GetResource(),
                    mip,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                    D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                    D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);
                const D3D12_BARRIER_GROUP toSrvGroup{
                    .Type = D3D12_BARRIER_TYPE_TEXTURE,
                    .NumBarriers = 1,
                    .pTextureBarriers = &toSrv,
                };
                commandList->Barrier(1, &toSrvGroup);
                m_bloomUpLayouts[mip] = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
            }
            bloomSrvIndex = m_bloomUpSrvIndices[0];
        } else {
            bloomSrvIndex = m_bloomDownSrvIndices[0];
        }
    }

    if (profiler) {
        profiler->Timestamp(commandList, GpuProfiler::SlotAfterBloom);
    }

    // -------------------------------------------------------------------------
    // 3. Tone Mapping + TPDF Dithering -> LDR
    // -------------------------------------------------------------------------
    const uint32_t tmFlags = runBloom ? kTonemapFlagEnableBloom : 0u;
    const TonemapRootConstants rootConstants{
        .hdrSrvIndex = m_hdrSrvIndex,
        .ldrUavIndex = m_ldrUavIndex,
        .bloomSrvIndex = bloomSrvIndex,
        .exposureSrvIndex = m_exposureSrvIndex,
        .linearClampSamplerIndex = linearClampSamplerIndex,
        .width = m_width,
        .height = m_height,
        .tonemapOperator = static_cast<uint32_t>(settings.tonemapOperator),
        .flags = tmFlags,
        .bloomIntensity = std::clamp(settings.bloomIntensity, 0.0f, 1.0f),
        .manualExposure = std::exp2(settings.exposureCompensationEv),
        .reserved0 = 0u,
        .reserved1 = {},
    };

    commandList->SetPipelineState(m_tonemapPipelineState.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &rootConstants, 0);
    commandList->Dispatch(ComputeThreadGroups(m_width), ComputeThreadGroups(m_height), 1);
}

void HdrPipeline::CopyLdrToBackBuffer(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12Resource* backBuffer) {
    const D3D12_TEXTURE_BARRIER preCopyBarriers[2] = {
        {
            .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .SyncAfter = D3D12_BARRIER_SYNC_COPY,
            .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .AccessAfter = D3D12_BARRIER_ACCESS_COPY_SOURCE,
            .LayoutBefore = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            .LayoutAfter = D3D12_BARRIER_LAYOUT_COPY_SOURCE,
            .pResource = m_ldrAllocation->GetResource(),
            .Subresources = {
                .IndexOrFirstMipLevel = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                .NumMipLevels = 0,
                .FirstArraySlice = 0,
                .NumArraySlices = 0,
                .FirstPlane = 0,
                .NumPlanes = 0,
            },
            .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
        },
        {
            .SyncBefore = D3D12_BARRIER_SYNC_NONE,
            .SyncAfter = D3D12_BARRIER_SYNC_COPY,
            .AccessBefore = D3D12_BARRIER_ACCESS_NO_ACCESS,
            .AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST,
            .LayoutBefore = D3D12_BARRIER_LAYOUT_PRESENT,
            .LayoutAfter = D3D12_BARRIER_LAYOUT_COPY_DEST,
            .pResource = backBuffer,
            .Subresources = {
                .IndexOrFirstMipLevel = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                .NumMipLevels = 0,
                .FirstArraySlice = 0,
                .NumArraySlices = 0,
                .FirstPlane = 0,
                .NumPlanes = 0,
            },
            .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
        },
    };
    const uint32_t copySlot = m_pendingExposureCopySlot;
    const bool copyExposureTelemetry =
        copySlot < kExposureReadbackSlots && m_exposureAllocation != nullptr && m_exposureReadbackAllocation != nullptr;

    const D3D12_BUFFER_BARRIER expCopyBufBarriers[2] = {
        {
            .SyncBefore = m_exposureSync,
            .SyncAfter = D3D12_BARRIER_SYNC_COPY,
            .AccessBefore = m_exposureAccess,
            .AccessAfter = D3D12_BARRIER_ACCESS_COPY_SOURCE,
            .pResource = m_exposureAllocation ? m_exposureAllocation->GetResource() : nullptr,
            .Offset = 0,
            .Size = UINT64_MAX,
        },
        {
            .SyncBefore = m_exposureReadbackHasCopied ? D3D12_BARRIER_SYNC_COPY : D3D12_BARRIER_SYNC_NONE,
            .SyncAfter = D3D12_BARRIER_SYNC_COPY,
            .AccessBefore = m_exposureReadbackHasCopied ? D3D12_BARRIER_ACCESS_COPY_DEST : D3D12_BARRIER_ACCESS_NO_ACCESS,
            .AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST,
            .pResource = m_exposureReadbackAllocation ? m_exposureReadbackAllocation->GetResource() : nullptr,
            .Offset = 0,
            .Size = UINT64_MAX,
        },
    };
    const D3D12_BARRIER_GROUP preCopyGroups[2] = {
        {
            .Type = D3D12_BARRIER_TYPE_TEXTURE,
            .NumBarriers = 2,
            .pTextureBarriers = preCopyBarriers,
        },
        {
            .Type = D3D12_BARRIER_TYPE_BUFFER,
            .NumBarriers = 2,
            .pBufferBarriers = expCopyBufBarriers,
        },
    };
    commandList->Barrier(copyExposureTelemetry ? 2u : 1u, preCopyGroups);
    m_ldrLayout = D3D12_BARRIER_LAYOUT_COPY_SOURCE;

    commandList->CopyResource(backBuffer, m_ldrAllocation->GetResource());
    if (copyExposureTelemetry) {
        commandList->CopyBufferRegion(
            m_exposureReadbackAllocation->GetResource(),
            static_cast<UINT64>(copySlot) * sizeof(GpuExposureState),
            m_exposureAllocation->GetResource(),
            0,
            sizeof(GpuExposureState));
        m_exposureSync = D3D12_BARRIER_SYNC_COPY;
        m_exposureAccess = D3D12_BARRIER_ACCESS_COPY_SOURCE;
        m_exposureReadbackHasCopied = true;
        m_exposureReadbackValid[copySlot] = true;
        m_pendingExposureCopySlot = UINT32_MAX;
    }

    const D3D12_TEXTURE_BARRIER toPresentBarrier{
        .SyncBefore = D3D12_BARRIER_SYNC_COPY,
        .SyncAfter = D3D12_BARRIER_SYNC_NONE,
        .AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST,
        .AccessAfter = D3D12_BARRIER_ACCESS_NO_ACCESS,
        .LayoutBefore = D3D12_BARRIER_LAYOUT_COPY_DEST,
        .LayoutAfter = D3D12_BARRIER_LAYOUT_PRESENT,
        .pResource = backBuffer,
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
    const D3D12_BARRIER_GROUP toPresentGroup{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 1,
        .pTextureBarriers = &toPresentBarrier,
    };
    commandList->Barrier(1, &toPresentGroup);
}
