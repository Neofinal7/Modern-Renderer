#include "GpuUploader.hpp"

#include <d3dx12.h>

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>

namespace {

uint64_t AlignUp(uint64_t value, uint64_t alignment) noexcept {
    assert(alignment > 0 && (alignment & (alignment - 1)) == 0);
    return (value + alignment - 1) & ~(alignment - 1);
}

void LogHrError(const char* op, HRESULT hr) {
    std::fprintf(stderr, "[GPU UPLOADER ERROR] %s failed (HRESULT = 0x%08lX)\n", op, static_cast<unsigned long>(hr));
}

bool ResolvePostCopyTextureBarrierState(
    D3D12_BARRIER_LAYOUT finalLayout,
    D3D12_BARRIER_SYNC& outSyncAfter,
    D3D12_BARRIER_ACCESS& outAccessAfter) noexcept {
    switch (finalLayout) {
    case D3D12_BARRIER_LAYOUT_COMMON:
    case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON:
    case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON:
        outSyncAfter = D3D12_BARRIER_SYNC_NONE;
        outAccessAfter = D3D12_BARRIER_ACCESS_NO_ACCESS;
        return true;

    case D3D12_BARRIER_LAYOUT_SHADER_RESOURCE:
    case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE:
    case D3D12_BARRIER_LAYOUT_GENERIC_READ:
    case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ:
    case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ_COMPUTE_QUEUE_ACCESSIBLE:
        outSyncAfter = D3D12_BARRIER_SYNC_ALL_SHADING;
        outAccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
        return true;

    case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE:
    case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ:
        outSyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        outAccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
        return true;

    case D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS:
    case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS:
        outSyncAfter = D3D12_BARRIER_SYNC_ALL_SHADING;
        outAccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
        return true;

    case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS:
        outSyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        outAccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
        return true;

    case D3D12_BARRIER_LAYOUT_COPY_SOURCE:
    case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE:
    case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE:
        outSyncAfter = D3D12_BARRIER_SYNC_COPY;
        outAccessAfter = D3D12_BARRIER_ACCESS_COPY_SOURCE;
        return true;

    case D3D12_BARRIER_LAYOUT_COPY_DEST:
    case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST:
    case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST:
        outSyncAfter = D3D12_BARRIER_SYNC_COPY;
        outAccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST;
        return true;

    case D3D12_BARRIER_LAYOUT_RENDER_TARGET:
        outSyncAfter = D3D12_BARRIER_SYNC_RENDER_TARGET;
        outAccessAfter = D3D12_BARRIER_ACCESS_RENDER_TARGET;
        return true;

    case D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE:
        outSyncAfter = D3D12_BARRIER_SYNC_DEPTH_STENCIL;
        outAccessAfter = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE;
        return true;

    case D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ:
        outSyncAfter = D3D12_BARRIER_SYNC_DEPTH_STENCIL;
        outAccessAfter = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ;
        return true;

    case D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE:
        outSyncAfter = D3D12_BARRIER_SYNC_RESOLVE;
        outAccessAfter = D3D12_BARRIER_ACCESS_RESOLVE_SOURCE;
        return true;

    case D3D12_BARRIER_LAYOUT_RESOLVE_DEST:
        outSyncAfter = D3D12_BARRIER_SYNC_RESOLVE;
        outAccessAfter = D3D12_BARRIER_ACCESS_RESOLVE_DEST;
        return true;

    case D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE:
        outSyncAfter = D3D12_BARRIER_SYNC_ALL_SHADING;
        outAccessAfter = D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE;
        return true;

    default:
        return false;
    }
}

D3D12_BARRIER_SYNC AdaptSyncForQueueType(D3D12_COMMAND_LIST_TYPE queueType, D3D12_BARRIER_SYNC sync) noexcept {
    if (queueType != D3D12_COMMAND_LIST_TYPE_COMPUTE) {
        return sync;
    }
    if ((sync & D3D12_BARRIER_SYNC_ALL_SHADING) != 0) {
        sync = (sync & ~D3D12_BARRIER_SYNC_ALL_SHADING) | D3D12_BARRIER_SYNC_COMPUTE_SHADING;
    }
    if ((sync & D3D12_BARRIER_SYNC_NON_PIXEL_SHADING) != 0) {
        sync = (sync & ~D3D12_BARRIER_SYNC_NON_PIXEL_SHADING) | D3D12_BARRIER_SYNC_COMPUTE_SHADING;
    }
    return sync;
}

D3D12_BARRIER_LAYOUT AdaptLayoutForQueueType(D3D12_COMMAND_LIST_TYPE queueType, D3D12_BARRIER_LAYOUT layout) noexcept {
    if (queueType != D3D12_COMMAND_LIST_TYPE_COMPUTE) {
        return layout;
    }
    switch (layout) {
    case D3D12_BARRIER_LAYOUT_SHADER_RESOURCE: return D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE;
    case D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS: return D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS;
    case D3D12_BARRIER_LAYOUT_GENERIC_READ: return D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ;
    case D3D12_BARRIER_LAYOUT_COPY_DEST: return D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST;
    case D3D12_BARRIER_LAYOUT_COPY_SOURCE: return D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE;
    default: return layout;
    }
}

} // namespace

void GpuUploader::StagingRing::Reset(uint64_t newCapacity) noexcept {
    capacity = newCapacity;
    head = 0;
    tail = 0;
    usedBytes = 0;
    activeBatchBytes = 0;
    batchStartTail = 0;
}

bool GpuUploader::StagingRing::TryReserve(uint64_t size, uint64_t alignment, uint64_t& outOffset) noexcept {
    if (size == 0) {
        outOffset = tail;
        return true;
    }
    if (size > capacity || usedBytes >= capacity) {
        return false;
    }

    if (usedBytes == 0) {
        head = 0;
        tail = size;
        batchStartTail = 0;
        outOffset = 0;
        usedBytes = size;
        activeBatchBytes += size;
        return true;
    }

    if (tail >= head) {
        const uint64_t alignedTail = AlignUp(tail, alignment);
        if (alignedTail <= capacity && (capacity - alignedTail) >= size) {
            if (activeBatchBytes == 0) {
                batchStartTail = tail;
            }
            const uint64_t padding = alignedTail - tail;
            outOffset = alignedTail;
            tail = alignedTail + size;
            usedBytes += padding + size;
            activeBatchBytes += padding + size;
            return true;
        }

        // Wrap to offset 0 if there is enough room before head.
        if (head >= size) {
            if (activeBatchBytes == 0) {
                batchStartTail = tail;
            }
            const uint64_t tailWaste = capacity - tail;
            outOffset = 0;
            tail = size;
            usedBytes += tailWaste + size;
            activeBatchBytes += tailWaste + size;
            return true;
        }
        return false;
    }

    // tail < head: available space is [tail, head).
    const uint64_t alignedTail = AlignUp(tail, alignment);
    if (alignedTail <= head && (head - alignedTail) >= size) {
        if (activeBatchBytes == 0) {
            batchStartTail = tail;
        }
        const uint64_t padding = alignedTail - tail;
        outOffset = alignedTail;
        tail = alignedTail + size;
        usedBytes += padding + size;
        activeBatchBytes += padding + size;
        return true;
    }

    return false;
}

void GpuUploader::StagingRing::CommitBatch(uint64_t& outRingEnd, uint64_t& outBytesUsed) noexcept {
    outRingEnd = tail;
    outBytesUsed = activeBatchBytes;
    activeBatchBytes = 0;
}

void GpuUploader::StagingRing::ReclaimBatch(uint64_t ringEnd, uint64_t bytesUsed) noexcept {
    if (bytesUsed > 0) {
        head = ringEnd;
        usedBytes -= std::min(usedBytes, bytesUsed);
        if (usedBytes == 0) {
            head = tail;
        }
    }
}

void GpuUploader::StagingRing::ResetIfIdle(bool batchHasCommands) noexcept {
    if (!batchHasCommands && usedBytes == 0) {
        head = 0;
        tail = 0;
    }
}

void GpuUploader::StagingRing::RollbackActiveBatch() noexcept {
    if (activeBatchBytes > 0) {
        usedBytes -= std::min(usedBytes, activeBatchBytes);
        if (usedBytes == 0) {
            head = 0;
            tail = 0;
        } else {
            tail = batchStartTail;
        }
        activeBatchBytes = 0;
    }
    batchStartTail = tail;
}

GpuUploader::~GpuUploader() {
    Shutdown();
}

bool GpuUploader::Initialize(
    ID3D12Device16* device,
    D3D12MA::Allocator* allocator,
    uint64_t ringCapacity) {
    if (m_initialized) {
        return true;
    }
    if (!device || !allocator || ringCapacity == 0) {
        return false;
    }

    m_device = device;
    m_allocator = allocator;
    m_ring.Reset(AlignUp(ringCapacity, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT));

    const D3D12_COMMAND_QUEUE_DESC copyQueueDesc{
        .Type = D3D12_COMMAND_LIST_TYPE_COPY,
        .Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL,
        .Flags = D3D12_COMMAND_QUEUE_FLAG_NONE,
        .NodeMask = 0,
    };
    HRESULT hr = m_device->CreateCommandQueue(&copyQueueDesc, IID_PPV_ARGS(&m_copyQueue));
    if (FAILED(hr)) {
        LogHrError("CreateCommandQueue(COPY)", hr);
        Shutdown();
        return false;
    }
    m_copyQueue->SetName(L"AsyncCopyQueue");

    const D3D12MA::ALLOCATION_DESC allocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_UPLOAD,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };

    const D3D12_RESOURCE_DESC1 bufferDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = m_ring.capacity,
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    hr = m_allocator->CreateResource3(
        &allocDesc,
        &bufferDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &m_ringAllocation,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        LogHrError("CreateResource3(GpuUploaderRing)", hr);
        Shutdown();
        return false;
    }
    m_ringAllocation->SetName(L"GpuUploaderStagingRing");
    m_ringAllocation->GetResource()->SetName(L"GpuUploaderStagingRing");

    const D3D12_RANGE readRange{ 0, 0 };
    hr = m_ringAllocation->GetResource()->Map(0, &readRange, reinterpret_cast<void**>(&m_mapped));
    if (FAILED(hr)) {
        LogHrError("Map(GpuUploaderRing)", hr);
        Shutdown();
        return false;
    }

    hr = m_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m_fence));
    if (FAILED(hr)) {
        LogHrError("CreateFence(GpuUploader)", hr);
        Shutdown();
        return false;
    }
    m_fence->SetName(L"GpuUploaderCopyFence");

    m_fenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!m_fenceEvent) {
        std::fprintf(stderr, "[GPU UPLOADER ERROR] CreateEventW failed.\n");
        Shutdown();
        return false;
    }

    m_nextFenceValue = 0;
    m_initialized = true;
    return true;
}

void GpuUploader::Shutdown() {
    if (m_initialized) {
        static_cast<void>(Flush());
    }

    if (m_commandListOpen && m_commandList) {
        m_commandList->Close();
        m_commandListOpen = false;
    }

    m_pendingAcquireBuffers.clear();
    m_pendingAcquireTextures.clear();
    m_syncedQueueFences.clear();

    m_pendingCopyTextureBarriers.clear();
    m_batchCopyDestBuffers.clear();
    m_inFlightCopyBufferFences.clear();
    m_batchCopyDestTextures.clear();
    m_inFlightCopyTextureFences.clear();
    m_activePinnedResources.clear();
    m_activeTempAllocations.clear();
    m_pendingBatches.clear();
    m_freeAllocators.clear();
    m_commandList.Reset();
    m_activeAllocator.Reset();

    if (m_ringAllocation && m_mapped) {
        m_ringAllocation->GetResource()->Unmap(0, nullptr);
        m_mapped = nullptr;
    }
    m_ringAllocation.Reset();

    if (m_fenceEvent) {
        CloseHandle(m_fenceEvent);
        m_fenceEvent = nullptr;
    }
    m_fence.Reset();
    m_copyQueue.Reset();

    m_device = nullptr;
    m_allocator = nullptr;
    m_ring.Reset(0);
    m_batchHasCommands = false;
    m_nextFenceValue = 0;
    m_initialized = false;
}

bool GpuUploader::EnsureCommandListOpen() {
    if (!m_initialized) {
        return false;
    }
    if (m_commandListOpen) {
        return true;
    }

    ReclaimCompletedBatches();

    if (!m_freeAllocators.empty()) {
        m_activeAllocator = std::move(m_freeAllocators.back());
        m_freeAllocators.pop_back();
        const HRESULT hr = m_activeAllocator->Reset();
        if (FAILED(hr)) {
            LogHrError("CommandAllocator::Reset(GpuUploaderCopy)", hr);
            return false;
        }
    } else {
        const HRESULT hr = m_device->CreateCommandAllocator(
            D3D12_COMMAND_LIST_TYPE_COPY,
            IID_PPV_ARGS(&m_activeAllocator));
        if (FAILED(hr)) {
            LogHrError("CreateCommandAllocator(GpuUploaderCopy)", hr);
            return false;
        }
        m_activeAllocator->SetName(L"GpuUploaderCopyAllocator");
    }

    if (!m_commandList) {
        const HRESULT hr = m_device->CreateCommandList(
            0,
            D3D12_COMMAND_LIST_TYPE_COPY,
            m_activeAllocator.Get(),
            nullptr,
            IID_PPV_ARGS(&m_commandList));
        if (FAILED(hr)) {
            LogHrError("CreateCommandList(GpuUploaderCopy)", hr);
            return false;
        }
        m_commandList->SetName(L"GpuUploaderCopyCommandList");
    } else {
        const HRESULT hr = m_commandList->Reset(m_activeAllocator.Get(), nullptr);
        if (FAILED(hr)) {
            LogHrError("CommandList::Reset(GpuUploaderCopy)", hr);
            return false;
        }
    }

    m_commandListOpen = true;
    m_batchHasCommands = false;
    m_ring.activeBatchBytes = 0;
    m_ring.batchStartTail = m_ring.tail;
    return true;
}

void GpuUploader::ReclaimCompletedBatches() {
    if (!m_fence) {
        return;
    }

    const uint64_t completed = m_fence->GetCompletedValue();
    if (completed == UINT64_MAX) {
        return;
    }

    while (!m_pendingBatches.empty() && m_pendingBatches.front().fenceValue <= completed) {
        PendingBatch& front = m_pendingBatches.front();
        m_ring.ReclaimBatch(front.ringEnd, front.bytesUsed);
        m_freeAllocators.push_back(std::move(front.allocator));
        m_pendingBatches.erase(m_pendingBatches.begin());
    }

    m_ring.ResetIfIdle(m_batchHasCommands);
    for (auto it = m_inFlightCopyBufferFences.begin(); it != m_inFlightCopyBufferFences.end();) {
        if (it->second <= completed) {
            it = m_inFlightCopyBufferFences.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = m_inFlightCopyTextureFences.begin(); it != m_inFlightCopyTextureFences.end();) {
        if (it->second <= completed) {
            it = m_inFlightCopyTextureFences.erase(it);
        } else {
            ++it;
        }
    }
    if (m_pendingBatches.empty()) {
        m_inFlightCopyBufferFences.clear();
        m_inFlightCopyTextureFences.clear();
    }
}

bool GpuUploader::WaitForFenceValue(uint64_t fenceValue) {
    if (fenceValue == 0 || !m_fence || !m_fenceEvent) {
        return true;
    }

    const uint64_t completed = m_fence->GetCompletedValue();
    if (completed == UINT64_MAX) {
        const HRESULT reason = m_device ? m_device->GetDeviceRemovedReason() : DXGI_ERROR_DEVICE_REMOVED;
        LogHrError("GetCompletedValue (device removed)", reason);
        return false;
    }

    if (completed < fenceValue) {
        const HRESULT hr = m_fence->SetEventOnCompletion(fenceValue, m_fenceEvent);
        if (FAILED(hr)) {
            LogHrError("SetEventOnCompletion(GpuUploader)", hr);
            return false;
        }
        if (WaitForSingleObject(m_fenceEvent, INFINITE) != WAIT_OBJECT_0) {
            LogHrError("WaitForSingleObject(GpuUploader)", HRESULT_FROM_WIN32(GetLastError()));
            return false;
        }
    }

    return true;
}

bool GpuUploader::TryReserveFromRing(uint64_t size, uint64_t alignment, uint64_t& outOffset) noexcept {
    return m_ring.TryReserve(size, alignment, outOffset);
}

bool GpuUploader::AllocateRingSpace(uint64_t size, uint64_t alignment, uint64_t& outOffset) {
    if (size > m_ring.capacity) {
        return false;
    }

    ReclaimCompletedBatches();
    if (TryReserveFromRing(size, alignment, outOffset)) {
        return true;
    }

    // Submit the open batch and try once more without blocking the CPU on a fence wait;
    // if the ring is still full, callers fall back to a temporary upload buffer.
    if (m_batchHasCommands) {
        if (!SubmitCurrentBatch()) {
            return false;
        }
        if (!EnsureCommandListOpen()) {
            return false;
        }
        ReclaimCompletedBatches();
        if (TryReserveFromRing(size, alignment, outOffset)) {
            return true;
        }
    }

    return false;
}

bool GpuUploader::CreateTemporaryUploadBuffer(
    uint64_t size,
    Microsoft::WRL::ComPtr<D3D12MA::Allocation>& outAllocation,
    uint8_t*& outMapped) {
    const D3D12MA::ALLOCATION_DESC allocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_UPLOAD,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    const D3D12_RESOURCE_DESC1 bufDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = size,
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    HRESULT hr = m_allocator->CreateResource3(
        &allocDesc,
        &bufDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &outAllocation,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        LogHrError("CreateResource3(TempUploadBuffer)", hr);
        return false;
    }
    outAllocation->SetName(L"GpuUploaderTempStaging");
    outAllocation->GetResource()->SetName(L"GpuUploaderTempStaging");

    const D3D12_RANGE readRange{ 0, 0 };
    hr = outAllocation->GetResource()->Map(0, &readRange, reinterpret_cast<void**>(&outMapped));
    if (FAILED(hr)) {
        LogHrError("Map(TempUploadBuffer)", hr);
        outAllocation.Reset();
        return false;
    }
    return true;
}

void GpuUploader::QueueAcquireBufferBarrier(
    ID3D12Resource* resource,
    D3D12_BARRIER_SYNC syncAfter,
    D3D12_BARRIER_ACCESS accessAfter) {
    if (syncAfter == D3D12_BARRIER_SYNC_NONE && accessAfter == D3D12_BARRIER_ACCESS_NO_ACCESS) {
        return;
    }
    for (PendingAcquireBuffer& pending : m_pendingAcquireBuffers) {
        if (pending.resource.Get() == resource) {
            pending.syncAfter |= syncAfter;
            if (pending.accessAfter == D3D12_BARRIER_ACCESS_NO_ACCESS) {
                pending.accessAfter = accessAfter;
            } else if (accessAfter != D3D12_BARRIER_ACCESS_NO_ACCESS) {
                pending.accessAfter |= accessAfter;
            }
            pending.batchFenceValue = 0;
            return;
        }
    }
    m_pendingAcquireBuffers.push_back(PendingAcquireBuffer{
        .resource = resource,
        .syncAfter = syncAfter,
        .accessAfter = accessAfter,
        .batchFenceValue = 0,
    });
}

void GpuUploader::QueueAcquireTextureBarrier(
    ID3D12Resource* resource,
    D3D12_BARRIER_LAYOUT finalLayout,
    D3D12_BARRIER_SYNC syncAfter,
    D3D12_BARRIER_ACCESS accessAfter) {
    if (finalLayout == D3D12_BARRIER_LAYOUT_COMMON) {
        return;
    }
    for (PendingAcquireTexture& pending : m_pendingAcquireTextures) {
        if (pending.resource.Get() == resource) {
            pending.layoutAfter = finalLayout;
            pending.syncAfter |= syncAfter;
            if (pending.accessAfter == D3D12_BARRIER_ACCESS_NO_ACCESS) {
                pending.accessAfter = accessAfter;
            } else if (accessAfter != D3D12_BARRIER_ACCESS_NO_ACCESS) {
                pending.accessAfter |= accessAfter;
            }
            pending.batchFenceValue = 0;
            return;
        }
    }
    m_pendingAcquireTextures.push_back(PendingAcquireTexture{
        .resource = resource,
        .layoutAfter = finalLayout,
        .syncAfter = syncAfter,
        .accessAfter = accessAfter,
        .batchFenceValue = 0,
    });
}

bool GpuUploader::UploadBuffer(
    ID3D12Resource* dstBuffer,
    const void* srcData,
    uint64_t byteSize,
    uint64_t dstOffset,
    D3D12_BARRIER_SYNC syncAfter,
    D3D12_BARRIER_ACCESS accessAfter) {
    if (!m_initialized || !dstBuffer || !srcData || byteSize == 0) {
        return false;
    }
    if (!EnsureCommandListOpen()) {
        return false;
    }

    ID3D12Resource* srcResource = m_ringAllocation->GetResource();
    uint64_t srcOffset = 0;

    if (byteSize <= m_ring.capacity && AllocateRingSpace(byteSize, 16, srcOffset)) {
        std::memcpy(m_mapped + srcOffset, srcData, static_cast<size_t>(byteSize));
    } else {
        if (!m_commandListOpen) {
            return false;
        }
        Microsoft::WRL::ComPtr<D3D12MA::Allocation> tempAlloc;
        uint8_t* tempMapped = nullptr;
        if (!CreateTemporaryUploadBuffer(byteSize, tempAlloc, tempMapped)) {
            return false;
        }
        std::memcpy(tempMapped, srcData, static_cast<size_t>(byteSize));
        tempAlloc->GetResource()->Unmap(0, nullptr);
        srcResource = tempAlloc->GetResource();
        srcOffset = 0;
        m_activeTempAllocations.push_back(std::move(tempAlloc));
    }

    if (m_batchCopyDestBuffers.insert(dstBuffer).second) {
        const bool wasInFlightCopyDest = m_inFlightCopyBufferFences.erase(dstBuffer) > 0;
        const D3D12_BUFFER_BARRIER preCopyBarrier{
            .SyncBefore = wasInFlightCopyDest ? D3D12_BARRIER_SYNC_COPY : D3D12_BARRIER_SYNC_NONE,
            .SyncAfter = D3D12_BARRIER_SYNC_COPY,
            .AccessBefore = wasInFlightCopyDest ? D3D12_BARRIER_ACCESS_COPY_DEST : D3D12_BARRIER_ACCESS_NO_ACCESS,
            .AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST,
            .pResource = dstBuffer,
            .Offset = 0,
            .Size = UINT64_MAX,
        };
        const D3D12_BARRIER_GROUP preBarrierGroup{
            .Type = D3D12_BARRIER_TYPE_BUFFER,
            .NumBarriers = 1,
            .pBufferBarriers = &preCopyBarrier,
        };
        m_commandList->Barrier(1, &preBarrierGroup);
        m_activePinnedResources.emplace_back(dstBuffer);
    }

    m_commandList->CopyBufferRegion(dstBuffer, dstOffset, srcResource, srcOffset, byteSize);
    QueueAcquireBufferBarrier(dstBuffer, syncAfter, accessAfter);
    m_batchHasCommands = true;
    return true;
}

bool GpuUploader::UploadTexture(
    ID3D12Resource* dstTexture,
    const D3D12_RESOURCE_DESC1& desc,
    std::span<const D3D12_SUBRESOURCE_DATA> subresources,
    D3D12_BARRIER_LAYOUT initialLayout,
    D3D12_BARRIER_LAYOUT finalLayout) {
    if (!m_initialized || !dstTexture || subresources.empty()) {
        return false;
    }

    D3D12_BARRIER_SYNC postSyncAfter = D3D12_BARRIER_SYNC_NONE;
    D3D12_BARRIER_ACCESS postAccessAfter = D3D12_BARRIER_ACCESS_NO_ACCESS;
    if (!ResolvePostCopyTextureBarrierState(finalLayout, postSyncAfter, postAccessAfter)) {
        std::fprintf(
            stderr,
            "[GPU UPLOADER ERROR] Unsupported finalLayout (%d) in UploadTexture.\n",
            static_cast<int>(finalLayout));
        return false;
    }

    if (!EnsureCommandListOpen()) {
        return false;
    }

    const UINT numSubresources = static_cast<UINT>(subresources.size());
    std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> layouts(numSubresources);
    std::vector<UINT> numRows(numSubresources);
    std::vector<UINT64> rowSizesInBytes(numSubresources);
    UINT64 totalBytes = 0;

    m_device->GetCopyableFootprints1(
        &desc,
        0,
        numSubresources,
        0,
        layouts.data(),
        numRows.data(),
        rowSizesInBytes.data(),
        &totalBytes);

    if (totalBytes == 0) {
        return false;
    }

    ID3D12Resource* srcResource = m_ringAllocation->GetResource();
    uint8_t* dstMappedBase = m_mapped;
    uint64_t baseOffset = 0;

    if (totalBytes <= m_ring.capacity && AllocateRingSpace(totalBytes, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, baseOffset)) {
        // Placed in staging ring.
    } else {
        if (!m_commandListOpen) {
            return false;
        }
        Microsoft::WRL::ComPtr<D3D12MA::Allocation> tempAlloc;
        uint8_t* tempMapped = nullptr;
        if (!CreateTemporaryUploadBuffer(totalBytes, tempAlloc, tempMapped)) {
            return false;
        }
        srcResource = tempAlloc->GetResource();
        dstMappedBase = tempMapped;
        baseOffset = 0;
        m_activeTempAllocations.push_back(std::move(tempAlloc));
    }

    for (UINT i = 0; i < numSubresources; ++i) {
        const auto& srcSub = subresources[i];
        const auto& footprint = layouts[i].Footprint;
        const uint64_t subresourceBase = baseOffset + layouts[i].Offset;

        const uint8_t* srcSlicePtr = static_cast<const uint8_t*>(srcSub.pData);
        const UINT sliceCount = std::max<UINT>(1u, footprint.Depth);
        const uint64_t dstSlicePitch = static_cast<uint64_t>(footprint.RowPitch) * static_cast<uint64_t>(numRows[i]);

        for (UINT z = 0; z < sliceCount; ++z) {
            const uint8_t* srcRowPtr = srcSlicePtr + static_cast<size_t>(z) * static_cast<size_t>(srcSub.SlicePitch);
            uint8_t* dstRowPtr = dstMappedBase + subresourceBase + static_cast<uint64_t>(z) * dstSlicePitch;
            for (UINT y = 0; y < numRows[i]; ++y) {
                std::memcpy(
                    dstRowPtr + static_cast<uint64_t>(y) * static_cast<uint64_t>(footprint.RowPitch),
                    srcRowPtr + static_cast<size_t>(y) * static_cast<size_t>(srcSub.RowPitch),
                    static_cast<size_t>(rowSizesInBytes[i]));
            }
        }
    }

    if (srcResource != m_ringAllocation->GetResource()) {
        srcResource->Unmap(0, nullptr);
    }

    const bool isFirstInBatch = m_batchCopyDestTextures.insert(dstTexture).second;
    const bool wasInFlightCopyDest = m_inFlightCopyTextureFences.erase(dstTexture) > 0;
    const bool hasPriorCopy = !isFirstInBatch || wasInFlightCopyDest;

    const D3D12_TEXTURE_BARRIER preCopyBarrier{
        .SyncBefore = hasPriorCopy ? D3D12_BARRIER_SYNC_COPY : D3D12_BARRIER_SYNC_NONE,
        .SyncAfter = D3D12_BARRIER_SYNC_COPY,
        .AccessBefore = hasPriorCopy ? D3D12_BARRIER_ACCESS_COPY_DEST : D3D12_BARRIER_ACCESS_NO_ACCESS,
        .AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST,
        .LayoutBefore = hasPriorCopy ? D3D12_BARRIER_LAYOUT_COMMON : initialLayout,
        .LayoutAfter = D3D12_BARRIER_LAYOUT_COMMON,
        .pResource = dstTexture,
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
    const D3D12_BARRIER_GROUP preBarrierGroup{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 1,
        .pTextureBarriers = &preCopyBarrier,
    };
    m_commandList->Barrier(1, &preBarrierGroup);

    for (UINT i = 0; i < numSubresources; ++i) {
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT placed = layouts[i];
        placed.Offset += baseOffset;

        const D3D12_TEXTURE_COPY_LOCATION dstLoc{
            .pResource = dstTexture,
            .Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            .SubresourceIndex = i,
        };
        const D3D12_TEXTURE_COPY_LOCATION srcLoc{
            .pResource = srcResource,
            .Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            .PlacedFootprint = placed,
        };
        m_commandList->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
    }

    if (isFirstInBatch) {
        // COPY queue only allows UNDEFINED and COMMON layouts; finalize COPY_DEST access in COMMON here,
        // and transition COMMON -> finalLayout on the consuming Direct/Compute queue after fence Wait().
        m_pendingCopyTextureBarriers.push_back(D3D12_TEXTURE_BARRIER{
            .SyncBefore = D3D12_BARRIER_SYNC_COPY,
            .SyncAfter = D3D12_BARRIER_SYNC_NONE,
            .AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST,
            .AccessAfter = D3D12_BARRIER_ACCESS_NO_ACCESS,
            .LayoutBefore = D3D12_BARRIER_LAYOUT_COMMON,
            .LayoutAfter = D3D12_BARRIER_LAYOUT_COMMON,
            .pResource = dstTexture,
            .Subresources = {
                .IndexOrFirstMipLevel = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                .NumMipLevels = 0,
                .FirstArraySlice = 0,
                .NumArraySlices = 0,
                .FirstPlane = 0,
                .NumPlanes = 0,
            },
            .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
        });
        m_activePinnedResources.emplace_back(dstTexture);
    }

    QueueAcquireTextureBarrier(dstTexture, finalLayout, postSyncAfter, postAccessAfter);
    m_batchHasCommands = true;
    return true;
}

bool GpuUploader::SubmitCurrentBatch() {
    if (!m_commandListOpen) {
        return true;
    }

    if (!m_batchHasCommands) {
        m_commandList->Close();
        m_commandListOpen = false;
        m_freeAllocators.push_back(std::move(m_activeAllocator));
        m_ring.activeBatchBytes = 0;
        return true;
    }

    if (!m_pendingCopyTextureBarriers.empty()) {
        const D3D12_BARRIER_GROUP copyPostGroup{
            .Type = D3D12_BARRIER_TYPE_TEXTURE,
            .NumBarriers = static_cast<UINT32>(m_pendingCopyTextureBarriers.size()),
            .pTextureBarriers = m_pendingCopyTextureBarriers.data(),
        };
        m_commandList->Barrier(1, &copyPostGroup);
        m_pendingCopyTextureBarriers.clear();
    }

    auto dropUnstampedAcquires = [&]() {
        std::erase_if(m_pendingAcquireBuffers, [](const PendingAcquireBuffer& b) {
            return b.batchFenceValue == 0;
        });
        std::erase_if(m_pendingAcquireTextures, [](const PendingAcquireTexture& t) {
            return t.batchFenceValue == 0;
        });
    };

    const HRESULT closeHr = m_commandList->Close();
    if (FAILED(closeHr)) {
        LogHrError("CommandList::Close(GpuUploaderCopy)", closeHr);
        m_commandListOpen = false;
        m_batchHasCommands = false;
        m_ring.RollbackActiveBatch();
        dropUnstampedAcquires();
        m_pendingCopyTextureBarriers.clear();
        m_batchCopyDestBuffers.clear();
        m_batchCopyDestTextures.clear();
        m_activePinnedResources.clear();
        m_activeTempAllocations.clear();
        m_freeAllocators.push_back(std::move(m_activeAllocator));
        return false;
    }
    m_commandListOpen = false;

    std::vector<ID3D12Resource*> copyDestBuffers(m_batchCopyDestBuffers.begin(), m_batchCopyDestBuffers.end());
    m_batchCopyDestBuffers.clear();
    std::vector<ID3D12Resource*> copyDestTextures(m_batchCopyDestTextures.begin(), m_batchCopyDestTextures.end());
    m_batchCopyDestTextures.clear();

    ID3D12CommandList* const lists[] = { m_commandList.Get() };
    m_copyQueue->ExecuteCommandLists(1, lists);

    const uint64_t fenceValue = ++m_nextFenceValue;
    const HRESULT sigHr = m_copyQueue->Signal(m_fence.Get(), fenceValue);
    if (FAILED(sigHr)) {
        LogHrError("CommandQueue::Signal(GpuUploaderCopy)", sigHr);
        m_batchHasCommands = false;
        m_ring.RollbackActiveBatch();
        dropUnstampedAcquires();
        m_activePinnedResources.clear();
        m_activeTempAllocations.clear();
        m_activeAllocator.Reset();
        return false;
    }

    for (ID3D12Resource* res : copyDestBuffers) {
        m_inFlightCopyBufferFences[res] = fenceValue;
    }
    for (ID3D12Resource* res : copyDestTextures) {
        m_inFlightCopyTextureFences[res] = fenceValue;
    }
    for (PendingAcquireBuffer& b : m_pendingAcquireBuffers) {
        if (b.batchFenceValue == 0) {
            b.batchFenceValue = fenceValue;
        }
    }
    for (PendingAcquireTexture& t : m_pendingAcquireTextures) {
        if (t.batchFenceValue == 0) {
            t.batchFenceValue = fenceValue;
        }
    }

    PendingBatch batch{};
    batch.allocator = std::move(m_activeAllocator);
    batch.fenceValue = fenceValue;
    m_ring.CommitBatch(batch.ringEnd, batch.bytesUsed);
    batch.pinnedResources = std::move(m_activePinnedResources);
    batch.tempUploadAllocations = std::move(m_activeTempAllocations);

    m_pendingBatches.push_back(std::move(batch));
    m_batchHasCommands = false;
    return true;
}

bool GpuUploader::Submit() {
    if (!m_initialized) {
        return false;
    }
    if (!SubmitCurrentBatch()) {
        return false;
    }
    ReclaimCompletedBatches();
    return true;
}

bool GpuUploader::SyncToQueue(
    ID3D12CommandQueue* consumerQueue,
    ID3D12GraphicsCommandList10* consumerCommandList) {
    if (!m_initialized || !consumerQueue) {
        return false;
    }
    if (!SubmitCurrentBatch()) {
        return false;
    }

    const uint64_t syncedFence = m_syncedQueueFences[consumerQueue];
    if (m_nextFenceValue > syncedFence) {
        const HRESULT waitHr = consumerQueue->Wait(m_fence.Get(), m_nextFenceValue);
        if (FAILED(waitHr)) {
            LogHrError("CommandQueue::Wait(GpuUploaderCopyFence)", waitHr);
            return false;
        }
        m_syncedQueueFences[consumerQueue] = m_nextFenceValue;
    }

    if (consumerCommandList && (!m_pendingAcquireBuffers.empty() || !m_pendingAcquireTextures.empty())) {
        const D3D12_COMMAND_LIST_TYPE cmdType = consumerCommandList->GetType();
        std::vector<D3D12_BUFFER_BARRIER> bufBarriers;
        std::vector<D3D12_TEXTURE_BARRIER> texBarriers;

        for (const PendingAcquireBuffer& b : m_pendingAcquireBuffers) {
            if (b.batchFenceValue > 0 && b.batchFenceValue <= m_nextFenceValue) {
                bufBarriers.push_back(D3D12_BUFFER_BARRIER{
                    .SyncBefore = D3D12_BARRIER_SYNC_NONE,
                    .SyncAfter = AdaptSyncForQueueType(cmdType, b.syncAfter),
                    .AccessBefore = D3D12_BARRIER_ACCESS_NO_ACCESS,
                    .AccessAfter = b.accessAfter,
                    .pResource = b.resource.Get(),
                    .Offset = 0,
                    .Size = UINT64_MAX,
                });
            }
        }

        for (const PendingAcquireTexture& t : m_pendingAcquireTextures) {
            if (t.batchFenceValue > 0 && t.batchFenceValue <= m_nextFenceValue) {
                texBarriers.push_back(D3D12_TEXTURE_BARRIER{
                    .SyncBefore = D3D12_BARRIER_SYNC_NONE,
                    .SyncAfter = AdaptSyncForQueueType(cmdType, t.syncAfter),
                    .AccessBefore = D3D12_BARRIER_ACCESS_NO_ACCESS,
                    .AccessAfter = t.accessAfter,
                    .LayoutBefore = D3D12_BARRIER_LAYOUT_COMMON,
                    .LayoutAfter = AdaptLayoutForQueueType(cmdType, t.layoutAfter),
                    .pResource = t.resource.Get(),
                    .Subresources = {
                        .IndexOrFirstMipLevel = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        .NumMipLevels = 0,
                        .FirstArraySlice = 0,
                        .NumArraySlices = 0,
                        .FirstPlane = 0,
                        .NumPlanes = 0,
                    },
                    .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
                });
            }
        }

        if (!bufBarriers.empty() || !texBarriers.empty()) {
            D3D12_BARRIER_GROUP groups[2]{};
            UINT32 groupCount = 0;
            if (!bufBarriers.empty()) {
                groups[groupCount++] = D3D12_BARRIER_GROUP{
                    .Type = D3D12_BARRIER_TYPE_BUFFER,
                    .NumBarriers = static_cast<UINT32>(bufBarriers.size()),
                    .pBufferBarriers = bufBarriers.data(),
                };
            }
            if (!texBarriers.empty()) {
                groups[groupCount++] = D3D12_BARRIER_GROUP{
                    .Type = D3D12_BARRIER_TYPE_TEXTURE,
                    .NumBarriers = static_cast<UINT32>(texBarriers.size()),
                    .pTextureBarriers = texBarriers.data(),
                };
            }
            consumerCommandList->Barrier(groupCount, groups);
        }

        std::erase_if(m_pendingAcquireBuffers, [maxFence = m_nextFenceValue](const PendingAcquireBuffer& b) {
            return b.batchFenceValue > 0 && b.batchFenceValue <= maxFence;
        });
        std::erase_if(m_pendingAcquireTextures, [maxFence = m_nextFenceValue](const PendingAcquireTexture& t) {
            return t.batchFenceValue > 0 && t.batchFenceValue <= maxFence;
        });
    }

    ReclaimCompletedBatches();
    return true;
}

bool GpuUploader::Flush() {
    if (!m_initialized) {
        return false;
    }
    if (!SubmitCurrentBatch()) {
        return false;
    }
    if (!m_pendingBatches.empty()) {
        const uint64_t lastFence = m_pendingBatches.back().fenceValue;
        if (!WaitForFenceValue(lastFence)) {
            return false;
        }
        ReclaimCompletedBatches();
    }
    return true;
}
