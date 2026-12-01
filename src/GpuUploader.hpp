#pragma once

#include <D3D12MemAlloc.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <cstdint>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

class GpuUploader final {
public:
    static constexpr uint64_t kDefaultRingCapacity = 64ull * 1024ull * 1024ull; // 64 MB

    GpuUploader() = default;
    ~GpuUploader();

    GpuUploader(const GpuUploader&) = delete;
    GpuUploader& operator=(const GpuUploader&) = delete;
    GpuUploader(GpuUploader&&) = delete;
    GpuUploader& operator=(GpuUploader&&) = delete;

    [[nodiscard]] bool Initialize(
        ID3D12Device16* device,
        D3D12MA::Allocator* allocator,
        uint64_t ringCapacity = kDefaultRingCapacity);

    void Shutdown();

    [[nodiscard]] bool UploadBuffer(
        ID3D12Resource* dstBuffer,
        const void* srcData,
        uint64_t byteSize,
        uint64_t dstOffset = 0,
        D3D12_BARRIER_SYNC syncAfter = D3D12_BARRIER_SYNC_ALL_SHADING,
        D3D12_BARRIER_ACCESS accessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE);

    [[nodiscard]] bool UploadTexture(
        ID3D12Resource* dstTexture,
        const D3D12_RESOURCE_DESC1& desc,
        std::span<const D3D12_SUBRESOURCE_DATA> subresources,
        D3D12_BARRIER_LAYOUT initialLayout = D3D12_BARRIER_LAYOUT_UNDEFINED,
        D3D12_BARRIER_LAYOUT finalLayout = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);

    // Submits any open COPY batch asynchronously on the dedicated COPY queue without blocking CPU or Direct/Compute.
    [[nodiscard]] bool Submit();

    // Synchronizes a consuming Direct or Compute queue against pending COPY fence work via GPU-side Wait()
    // and emits cross-queue acquire Enhanced Barriers onto the consuming command list.
    [[nodiscard]] bool SyncToQueue(
        ID3D12CommandQueue* consumerQueue,
        ID3D12GraphicsCommandList10* consumerCommandList);

    // Flushes and waits on the CPU until all queued COPY work completes (used on Shutdown / error cleanup).
    [[nodiscard]] bool Flush();

    [[nodiscard]] ID3D12CommandQueue* GetCopyQueue() const noexcept { return m_copyQueue.Get(); }
    [[nodiscard]] ID3D12Fence* GetCopyFence() const noexcept { return m_fence.Get(); }
    [[nodiscard]] uint64_t GetCapacity() const noexcept { return m_ring.capacity; }

    struct StagingRing {
        uint64_t capacity = 0;
        uint64_t head = 0;
        uint64_t tail = 0;
        uint64_t usedBytes = 0;
        uint64_t activeBatchBytes = 0;
        uint64_t batchStartTail = 0;

        void Reset(uint64_t newCapacity = 0) noexcept;
        [[nodiscard]] bool TryReserve(uint64_t size, uint64_t alignment, uint64_t& outOffset) noexcept;
        void CommitBatch(uint64_t& outRingEnd, uint64_t& outBytesUsed) noexcept;
        void ReclaimBatch(uint64_t ringEnd, uint64_t bytesUsed) noexcept;
        void ResetIfIdle(bool batchHasCommands) noexcept;
        void RollbackActiveBatch() noexcept;
    };

private:
    struct PendingBatch {
        Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
        uint64_t fenceValue = 0;
        uint64_t ringEnd = 0;
        uint64_t bytesUsed = 0;
        std::vector<Microsoft::WRL::ComPtr<ID3D12Resource>> pinnedResources;
        std::vector<Microsoft::WRL::ComPtr<D3D12MA::Allocation>> tempUploadAllocations;
    };

    struct PendingAcquireBuffer {
        Microsoft::WRL::ComPtr<ID3D12Resource> resource;
        D3D12_BARRIER_SYNC syncAfter = D3D12_BARRIER_SYNC_NONE;
        D3D12_BARRIER_ACCESS accessAfter = D3D12_BARRIER_ACCESS_NO_ACCESS;
        uint64_t batchFenceValue = 0;
    };

    struct PendingAcquireTexture {
        Microsoft::WRL::ComPtr<ID3D12Resource> resource;
        D3D12_BARRIER_LAYOUT layoutAfter = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
        D3D12_BARRIER_SYNC syncAfter = D3D12_BARRIER_SYNC_ALL_SHADING;
        D3D12_BARRIER_ACCESS accessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
        uint64_t batchFenceValue = 0;
    };

    [[nodiscard]] bool EnsureCommandListOpen();
    [[nodiscard]] bool SubmitCurrentBatch();
    [[nodiscard]] bool WaitForFenceValue(uint64_t fenceValue);
    void ReclaimCompletedBatches();

    [[nodiscard]] bool AllocateRingSpace(uint64_t size, uint64_t alignment, uint64_t& outOffset);
    [[nodiscard]] bool TryReserveFromRing(uint64_t size, uint64_t alignment, uint64_t& outOffset) noexcept;
    [[nodiscard]] bool CreateTemporaryUploadBuffer(
        uint64_t size,
        Microsoft::WRL::ComPtr<D3D12MA::Allocation>& outAllocation,
        uint8_t*& outMapped);

    void QueueAcquireBufferBarrier(
        ID3D12Resource* resource,
        D3D12_BARRIER_SYNC syncAfter,
        D3D12_BARRIER_ACCESS accessAfter);

    void QueueAcquireTextureBarrier(
        ID3D12Resource* resource,
        D3D12_BARRIER_LAYOUT finalLayout,
        D3D12_BARRIER_SYNC syncAfter,
        D3D12_BARRIER_ACCESS accessAfter);

    ID3D12Device16* m_device = nullptr;
    D3D12MA::Allocator* m_allocator = nullptr;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> m_copyQueue;

    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_ringAllocation;
    uint8_t* m_mapped = nullptr;
    StagingRing m_ring{};

    Microsoft::WRL::ComPtr<ID3D12CommandAllocator> m_activeAllocator;
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList10> m_commandList;
    bool m_commandListOpen = false;
    bool m_batchHasCommands = false;

    std::vector<Microsoft::WRL::ComPtr<ID3D12CommandAllocator>> m_freeAllocators;
    std::vector<PendingBatch> m_pendingBatches;
    std::vector<Microsoft::WRL::ComPtr<ID3D12Resource>> m_activePinnedResources;
    std::vector<Microsoft::WRL::ComPtr<D3D12MA::Allocation>> m_activeTempAllocations;
    std::vector<D3D12_TEXTURE_BARRIER> m_pendingCopyTextureBarriers;
    std::unordered_set<ID3D12Resource*> m_batchCopyDestBuffers;
    std::unordered_map<ID3D12Resource*, uint64_t> m_inFlightCopyBufferFences;
    std::unordered_set<ID3D12Resource*> m_batchCopyDestTextures;
    std::unordered_map<ID3D12Resource*, uint64_t> m_inFlightCopyTextureFences;

    std::vector<PendingAcquireBuffer> m_pendingAcquireBuffers;
    std::vector<PendingAcquireTexture> m_pendingAcquireTextures;
    std::unordered_map<ID3D12CommandQueue*, uint64_t> m_syncedQueueFences;

    Microsoft::WRL::ComPtr<ID3D12Fence> m_fence;
    HANDLE m_fenceEvent = nullptr;
    uint64_t m_nextFenceValue = 0;
    bool m_initialized = false;
};
