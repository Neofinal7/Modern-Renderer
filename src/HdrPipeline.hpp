#pragma once

#include <D3D12MemAlloc.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <cstdint>

class Dx12Context;

struct TonemapRootConstants {
    uint32_t hdrSrvIndex;
    uint32_t ldrUavIndex;
    uint32_t width;
    uint32_t height;
    float exposure;
    uint32_t bypassTonemap;
    uint32_t reserved[10];
};
static_assert(sizeof(TonemapRootConstants) == 16 * sizeof(uint32_t), "TonemapRootConstants must match 16 DWORDs.");

class HdrPipeline final {
public:
    static constexpr DXGI_FORMAT kHdrFormat = DXGI_FORMAT_R16G16B16A16_FLOAT;
    static constexpr DXGI_FORMAT kLdrFormat = DXGI_FORMAT_R8G8B8A8_UNORM;
    // Optimized clear color. The sky covers the full background in Lit mode;
    // debug views use this same black clear so ClearRenderTargetView never
    // mismatches the resource's optimized clear value (D3D12 warning #820).
    static constexpr float kClearColor[4] = { 0.0f, 0.0f, 0.0f, 1.0f };

    HdrPipeline() = default;
    ~HdrPipeline();

    HdrPipeline(const HdrPipeline&) = delete;
    HdrPipeline& operator=(const HdrPipeline&) = delete;
    HdrPipeline(HdrPipeline&&) = delete;
    HdrPipeline& operator=(HdrPipeline&&) = delete;

    [[nodiscard]] bool Initialize(Dx12Context& dx12, uint32_t width, uint32_t height);
    [[nodiscard]] bool Resize(Dx12Context& dx12, uint32_t width, uint32_t height);
    void Shutdown(Dx12Context& dx12);

    void BeginScenePass(
        ID3D12GraphicsCommandList10* commandList,
        D3D12_CPU_DESCRIPTOR_HANDLE dsvHandle);

    void TransitionHdrToUav(ID3D12GraphicsCommandList10* commandList);
    void BindHdrRtv(
        ID3D12GraphicsCommandList10* commandList,
        D3D12_CPU_DESCRIPTOR_HANDLE dsvHandle,
        bool clear = false);

    // Tonemap HDR -> LDR (compute). Leaves LDR in UNORDERED_ACCESS layout.
    void ExecuteTonemap(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        bool bypassTonemap,
        float exposure = 1.0f);

    // Copy LDR -> swapchain back buffer. Expects LDR in UNORDERED_ACCESS layout.
    void CopyLdrToBackBuffer(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12Resource* backBuffer);

    [[nodiscard]] uint32_t GetHdrSrvIndex() const noexcept { return m_hdrSrvIndex; }
    [[nodiscard]] uint32_t GetHdrUavIndex() const noexcept { return m_hdrUavIndex; }
    [[nodiscard]] uint32_t GetLdrUavIndex() const noexcept { return m_ldrUavIndex; }
    [[nodiscard]] ID3D12Resource* GetHdrResource() const noexcept {
        return m_hdrAllocation ? m_hdrAllocation->GetResource() : nullptr;
    }
    [[nodiscard]] ID3D12Resource* GetLdrResource() const noexcept {
        return m_ldrAllocation ? m_ldrAllocation->GetResource() : nullptr;
    }

    [[nodiscard]] static constexpr uint32_t ComputeThreadGroups(uint32_t dimension) noexcept {
        return (dimension + 7u) / 8u;
    }

private:
    [[nodiscard]] bool CreateTargets(Dx12Context& dx12, uint32_t width, uint32_t height);
    void ReleaseTargets(Dx12Context& dx12);
    [[nodiscard]] bool CreatePipeline(Dx12Context& dx12);

    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> m_hdrRtvHeap;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_tonemapPipelineState;

    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_hdrAllocation;
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_ldrAllocation;
    uint32_t m_hdrSrvIndex = UINT32_MAX;
    uint32_t m_hdrUavIndex = UINT32_MAX;
    uint32_t m_ldrUavIndex = UINT32_MAX;

    D3D12_BARRIER_LAYOUT m_hdrLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    D3D12_BARRIER_SYNC m_hdrSync = D3D12_BARRIER_SYNC_NONE;
    D3D12_BARRIER_ACCESS m_hdrAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;
    D3D12_BARRIER_LAYOUT m_ldrLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    bool m_initialized = false;
};
