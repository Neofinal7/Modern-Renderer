#include "GpuProfiler.hpp"

#include "Dx12Context.hpp"

#include <cstdio>

namespace {

void LogProfilerError(const char* message, HRESULT hr) {
    std::fprintf(stderr, "[GPU PROFILER ERROR] %s (0x%08lX)\n", message, static_cast<unsigned long>(hr));
}

} // namespace

GpuProfiler::~GpuProfiler() {
    m_queryHeap.Reset();
    m_readbackAllocation.Reset();
}

bool GpuProfiler::Initialize(Dx12Context& dx12) {
    static_assert(kFrameSlotCount == Dx12Context::kBackBufferCount,
        "GpuProfiler frame slots must match swapchain back buffer count.");

    if (m_initialized) {
        return true;
    }

    ID3D12Device16* device = dx12.GetDevice();
    ID3D12CommandQueue* queue = dx12.GetCommandQueue();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();
    if (!device || !queue || !allocator) {
        return false;
    }

    if (FAILED(queue->GetTimestampFrequency(&m_frequency)) || m_frequency == 0) {
        std::fprintf(stderr, "[GPU PROFILER] Timestamp queries unavailable; GPU timings disabled.\n");
        m_frequency = 0;
        m_initialized = true;
        return true;
    }

    const D3D12_QUERY_HEAP_DESC queryHeapDesc{
        .Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
        .Count = kFrameSlotCount * SlotCount,
        .NodeMask = 0,
    };
    HRESULT hr = device->CreateQueryHeap(&queryHeapDesc, IID_PPV_ARGS(&m_queryHeap));
    if (FAILED(hr)) {
        LogProfilerError("CreateQueryHeap(TIMESTAMP)", hr);
        return false;
    }
    m_queryHeap->SetName(L"GpuProfilerTimestampHeap");

    const uint64_t readbackSize = static_cast<uint64_t>(kFrameSlotCount) * SlotCount * sizeof(uint64_t);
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
    const D3D12MA::ALLOCATION_DESC allocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_READBACK,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    hr = allocator->CreateResource3(
        &allocDesc,
        &readbackDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &m_readbackAllocation,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        LogProfilerError("CreateResource3(TimestampReadback)", hr);
        Shutdown(dx12);
        return false;
    }
    m_readbackAllocation->SetName(L"GpuProfilerTimestampReadback");
    m_readbackAllocation->GetResource()->SetName(L"GpuProfilerTimestampReadback");

    const D3D12_RANGE readRange{ 0, static_cast<SIZE_T>(readbackSize) };
    hr = m_readbackAllocation->GetResource()->Map(0, &readRange, reinterpret_cast<void**>(&m_mapped));
    if (FAILED(hr)) {
        LogProfilerError("Map(TimestampReadback)", hr);
        Shutdown(dx12);
        return false;
    }

    m_initialized = true;
    return true;
}

void GpuProfiler::Shutdown(Dx12Context& /*dx12*/) {
    if (m_readbackAllocation && m_mapped) {
        const D3D12_RANGE writtenRange{ 0, 0 };
        m_readbackAllocation->GetResource()->Unmap(0, &writtenRange);
        m_mapped = nullptr;
    }
    m_readbackAllocation.Reset();
    m_queryHeap.Reset();
    m_frequency = 0;
    m_frameOpen = false;
    m_lastTimings = {};
    for (bool& valid : m_valid) {
        valid = false;
    }
    m_hasResolvedOnce = false;
    m_initialized = false;
}

void GpuProfiler::BeginFrame(ID3D12GraphicsCommandList10* commandList, uint32_t frameIndex) {
    if (!m_initialized || m_frequency == 0 || !m_queryHeap || frameIndex >= kFrameSlotCount) {
        return;
    }
    m_currentFrame = frameIndex;
    m_frameOpen = true;
    Timestamp(commandList, SlotFrameStart);
}

void GpuProfiler::Timestamp(ID3D12GraphicsCommandList10* commandList, TimestampSlot slot) {
    if (!m_frameOpen || slot >= SlotCount) {
        return;
    }
    commandList->EndQuery(
        m_queryHeap.Get(),
        D3D12_QUERY_TYPE_TIMESTAMP,
        m_currentFrame * SlotCount + static_cast<uint32_t>(slot));
}

void GpuProfiler::EndFrameAndResolve(ID3D12GraphicsCommandList10* commandList, uint32_t frameIndex) {
    if (!m_frameOpen || frameIndex >= kFrameSlotCount) {
        return;
    }
    Timestamp(commandList, SlotFrameEnd);

    const uint64_t regionOffset = static_cast<uint64_t>(frameIndex) * SlotCount * sizeof(uint64_t);
    const uint64_t readbackSize = static_cast<uint64_t>(kFrameSlotCount) * SlotCount * sizeof(uint64_t);
    const bool firstUse = !m_hasResolvedOnce;

    // Enhanced buffer barriers must cover the entire resource (or use UINT64_MAX).
    const D3D12_BUFFER_BARRIER toResolveBarrier{
        .SyncBefore = firstUse ? D3D12_BARRIER_SYNC_NONE : D3D12_BARRIER_SYNC_COPY,
        .SyncAfter = D3D12_BARRIER_SYNC_COPY,
        .AccessBefore = firstUse ? D3D12_BARRIER_ACCESS_NO_ACCESS : D3D12_BARRIER_ACCESS_COPY_DEST,
        .AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST,
        .pResource = m_readbackAllocation->GetResource(),
        .Offset = 0,
        .Size = readbackSize,
    };
    const D3D12_BARRIER_GROUP toResolveGroup{
        .Type = D3D12_BARRIER_TYPE_BUFFER,
        .NumBarriers = 1,
        .pBufferBarriers = &toResolveBarrier,
    };
    commandList->Barrier(1, &toResolveGroup);

    commandList->ResolveQueryData(
        m_queryHeap.Get(),
        D3D12_QUERY_TYPE_TIMESTAMP,
        frameIndex * SlotCount,
        SlotCount,
        m_readbackAllocation->GetResource(),
        regionOffset);

    m_valid[frameIndex] = true;
    m_hasResolvedOnce = true;
    m_frameOpen = false;
}

bool GpuProfiler::ReadTimings(uint32_t frameIndex) {
    if (!m_initialized || m_frequency == 0 || !m_mapped || frameIndex >= kFrameSlotCount) {
        return false;
    }
    if (!m_valid[frameIndex]) {
        return false;
    }
    m_valid[frameIndex] = false;

    const uint64_t* timestamps = reinterpret_cast<const uint64_t*>(
        m_mapped + static_cast<uint64_t>(frameIndex) * SlotCount * sizeof(uint64_t));

    const uint64_t frameStart = timestamps[SlotFrameStart];
    const uint64_t frameEnd = timestamps[SlotFrameEnd];
    if (frameEnd <= frameStart || frameStart == 0) {
        return false;
    }

    const double invFrequencyMs = 1000.0 / static_cast<double>(m_frequency);
    auto elapsedMs = [&timestamps, invFrequencyMs](TimestampSlot begin, TimestampSlot end) {
        const uint64_t beginTicks = timestamps[begin];
        const uint64_t endTicks = timestamps[end];
        return (endTicks > beginTicks) ? static_cast<double>(endTicks - beginTicks) * invFrequencyMs : 0.0;
    };

    GpuFrameTimings timings{};
    timings.frameMs = elapsedMs(SlotFrameStart, SlotFrameEnd);
    timings.lutMs = elapsedMs(SlotFrameStart, SlotAfterLut);
    timings.clearVisMs = elapsedMs(SlotAfterLut, SlotAfterClearVis);
    timings.cullMs = elapsedMs(SlotAfterClearVis, SlotAfterCull1) + elapsedMs(SlotAfterHzb1, SlotAfterCull2);
    timings.radixSortMs = elapsedMs(SlotAfterCull2, SlotAfterRadixSort);
    timings.visRasterMs = elapsedMs(SlotAfterCull1, SlotAfterRaster1) + elapsedMs(SlotAfterRadixSort, SlotAfterRaster2);
    timings.hzbMs = elapsedMs(SlotAfterRaster1, SlotAfterHzb1) + elapsedMs(SlotAfterRaster2, SlotAfterHzbFinal);
    timings.swDsvMs = elapsedMs(SlotAfterHzbFinal, SlotAfterSwDsv);
    timings.localLightCullMs = elapsedMs(SlotAfterSwDsv, SlotAfterLocalLightCull);
    timings.eternaShadowOnlyMs = elapsedMs(SlotAfterLocalLightCull, SlotAfterEternaShadow);
    timings.eternaShadowMs = elapsedMs(SlotAfterSwDsv, SlotAfterEternaShadow);
    timings.visGbufferMs = elapsedMs(SlotAfterEternaShadow, SlotAfterVisGbuffer);
    timings.sunShadowMaskMs = elapsedMs(SlotAfterVisGbuffer, SlotAfterSunShadowMask);
    timings.vbaoMainMs = elapsedMs(SlotAfterSunShadowMask, SlotAfterVbaoMain);
    timings.vbaoDenoiseMs = elapsedMs(SlotAfterVbaoMain, SlotAfterVbaoDenoise);
    timings.contactShadowsMs = elapsedMs(SlotAfterVbaoDenoise, SlotAfterContactShadows);
    timings.restirGiMs = elapsedMs(SlotAfterContactShadows, SlotAfterRestirGi);
    timings.restirReflMs = elapsedMs(SlotAfterRestirGi, SlotAfterRestirRefl);
    timings.deferredLightMs = elapsedMs(SlotAfterRestirRefl, SlotAfterOpaque);
    timings.visShadeMs = elapsedMs(SlotAfterEternaShadow, SlotAfterOpaque);
    timings.meshletsMs =
        timings.clearVisMs + timings.cullMs + timings.radixSortMs + timings.visRasterMs +
        timings.hzbMs + timings.swDsvMs + timings.eternaShadowMs + timings.visShadeMs;
    timings.skyMs = elapsedMs(SlotAfterOpaque, SlotAfterSky);
    timings.alphaBlendMs = elapsedMs(SlotAfterSky, SlotAfterAlphaBlend);
    timings.taaMs = elapsedMs(SlotAfterAlphaBlend, SlotAfterTaa);
    timings.autoExposureMs = elapsedMs(SlotAfterTaa, SlotAfterAutoExposure);
    timings.bloomMs = elapsedMs(SlotAfterAutoExposure, SlotAfterBloom);
    timings.tonemapMs = elapsedMs(SlotAfterBloom, SlotAfterTonemap);
    timings.postProcessMs = timings.taaMs + timings.autoExposureMs + timings.bloomMs + timings.tonemapMs;
    timings.overlayMs = elapsedMs(SlotAfterTonemap, SlotAfterOverlay);
    timings.copyEndFrameMs = elapsedMs(SlotAfterOverlay, SlotFrameEnd);
    timings.valid = true;
    m_lastTimings = timings;
    return true;
}