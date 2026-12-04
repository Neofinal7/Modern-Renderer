#pragma once

#include <D3D12MemAlloc.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <cstdint>

class Dx12Context;

struct GpuFrameTimings {
    double frameMs = 0.0;
    double lutMs = 0.0;
    double meshletsMs = 0.0;
    double skyMs = 0.0;
    double alphaBlendMs = 0.0;
    double postProcessMs = 0.0;
    double overlayMs = 0.0;
    bool valid = false;
};

// GPU timestamp profiler using a D3D12 timestamp query heap and a D3D12MA
// READBACK buffer resolved per back buffer. Results are read back one frame
// later (after the frame fence wait) so the CPU never stalls on the GPU.
class GpuProfiler final {
public:
    enum TimestampSlot : uint32_t {
        SlotFrameStart = 0,
        SlotAfterLut,
        SlotAfterOpaque,
        SlotAfterSky,
        SlotAfterAlphaBlend,
        SlotAfterTonemap,
        SlotAfterOverlay,
        SlotFrameEnd,
        SlotCount
    };

    static constexpr uint32_t kFrameSlotCount = 3; // must match Dx12Context::kBackBufferCount

    GpuProfiler() = default;
    ~GpuProfiler();

    GpuProfiler(const GpuProfiler&) = delete;
    GpuProfiler& operator=(const GpuProfiler&) = delete;
    GpuProfiler(GpuProfiler&&) = delete;
    GpuProfiler& operator=(GpuProfiler&&) = delete;

    [[nodiscard]] bool Initialize(Dx12Context& dx12);
    void Shutdown(Dx12Context& dx12);

    void BeginFrame(ID3D12GraphicsCommandList10* commandList, uint32_t frameIndex);
    void Timestamp(ID3D12GraphicsCommandList10* commandList, TimestampSlot slot);
    void EndFrameAndResolve(ID3D12GraphicsCommandList10* commandList, uint32_t frameIndex);

    // Call after the frame fence for `frameIndex` has completed.
    [[nodiscard]] bool ReadTimings(uint32_t frameIndex);
    [[nodiscard]] const GpuFrameTimings& GetLastTimings() const noexcept { return m_lastTimings; }

private:
    Microsoft::WRL::ComPtr<ID3D12QueryHeap> m_queryHeap;
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_readbackAllocation;
    uint8_t* m_mapped = nullptr;
    uint64_t m_frequency = 0;
    uint32_t m_currentFrame = 0;
    bool m_frameOpen = false;
    bool m_valid[kFrameSlotCount]{};
    bool m_hasResolvedOnce = false;
    GpuFrameTimings m_lastTimings{};
    bool m_initialized = false;
};