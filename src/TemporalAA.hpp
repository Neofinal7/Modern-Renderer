#pragma once

#include <D3D12MemAlloc.h>
#include <DirectXMath.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>

class Dx12Context;
class HdrPipeline;

struct TaaSettings {
    bool enabled = true;
    bool sharpenEnabled = true;
    float sharpenStrength = 0.16f;
    float feedbackMin = 0.04f;
    float feedbackMax = 0.45f;
    float varianceGamma = 1.50f;
    // 0 = Normal, 1 = Velocity, 2 = HistoryClip, 3 = BlendAlpha
    uint32_t debugViewMode = 0u;
};

struct TaaRootConstants {
    uint32_t cbvIndex;
    uint32_t currHdrSrvIndex;
    uint32_t depthSrvIndex;
    uint32_t prevHistorySrvIndex;
    uint32_t currHistoryUavIndex;
    uint32_t outputHdrUavIndex;
    uint32_t linearClampSamplerIndex;
    uint32_t pointClampSamplerIndex;
    uint32_t width;
    uint32_t height;
    uint32_t flags;
    float sharpenStrength;
    float feedbackMin;
    float feedbackMax;
    float varianceGamma;
    float preExposureRatio;
};
static_assert(sizeof(TaaRootConstants) == 16 * sizeof(uint32_t),
    "TaaRootConstants must match 16 DWORDs.");

struct alignas(16) TemporalAAConstantsData {
    DirectX::XMFLOAT4X4 viewProj;
    DirectX::XMFLOAT4X4 invViewProj;
    DirectX::XMFLOAT4X4 prevViewProj;
    DirectX::XMFLOAT4X4 prevInvViewProj;
    DirectX::XMFLOAT2 jitterUv;
    DirectX::XMFLOAT2 prevJitterUv;
    DirectX::XMFLOAT2 invResolution;
    DirectX::XMFLOAT2 resolution;
    float preExposure;
    float manualExposure;
    uint32_t prevDepthSrvIndex;
    uint32_t exposureSrvIndex;
};
static_assert((sizeof(TemporalAAConstantsData) % 16) == 0,
    "TemporalAAConstantsData must be 16-byte aligned.");

class TemporalAA final {
public:
    static constexpr uint32_t kFrameCount = 3u;
    static constexpr uint32_t kJitterSequenceLength = 16u;
    static constexpr DXGI_FORMAT kHistoryFormat = DXGI_FORMAT_R16G16B16A16_FLOAT;

    TemporalAA() = default;
    ~TemporalAA();

    TemporalAA(const TemporalAA&) = delete;
    TemporalAA& operator=(const TemporalAA&) = delete;
    TemporalAA(TemporalAA&&) = delete;
    TemporalAA& operator=(TemporalAA&&) = delete;

    [[nodiscard]] bool Initialize(Dx12Context& dx12, uint32_t width, uint32_t height);
    [[nodiscard]] bool Resize(Dx12Context& dx12, uint32_t width, uint32_t height);
    void Shutdown(Dx12Context& dx12);

    // Invalidates temporal history (e.g. on resize, toggle, view mode switch, teleport).
    void ResetHistory() noexcept { m_historyValid = false; }

    // Computes Halton(2, 3) subpixel jitter offset in pixels in [-0.5, +0.5].
    [[nodiscard]] DirectX::XMFLOAT2 ComputeJitterPixels(uint32_t frameIndex) const noexcept;
    [[nodiscard]] uint32_t GetJitterPhaseIndex() const noexcept { return m_jitterPhase; }
    void AdvanceJitterPhase() noexcept { m_jitterPhase = (m_jitterPhase + 1u) % kJitterSequenceLength; }

    // Executes TAA resolve + optional CAS sharpen into HdrPipeline's HDR target.
    // Expects depthSrvIndex to be a full-res R32_FLOAT Infinite Reverse-Z depth texture in SHADER_RESOURCE layout.
    void Execute(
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
        const TaaSettings& settings);

    [[nodiscard]] bool IsHistoryValid() const noexcept { return m_historyValid; }

private:
    struct HistoryTarget {
        Microsoft::WRL::ComPtr<D3D12MA::Allocation> allocation;
        uint32_t srvIndex = UINT32_MAX;
        uint32_t uavIndex = UINT32_MAX;
        D3D12_BARRIER_LAYOUT layout = D3D12_BARRIER_LAYOUT_UNDEFINED;
        D3D12_BARRIER_SYNC sync = D3D12_BARRIER_SYNC_NONE;
        D3D12_BARRIER_ACCESS access = D3D12_BARRIER_ACCESS_NO_ACCESS;
    };

    [[nodiscard]] bool CreatePipelines(Dx12Context& dx12);
    [[nodiscard]] bool CreateTargets(Dx12Context& dx12, uint32_t width, uint32_t height);
    void ReleaseTargets(Dx12Context& dx12);
    [[nodiscard]] bool CreateConstantBuffers(Dx12Context& dx12);
    void ReleaseConstantBuffers(Dx12Context& dx12);

    void TransitionHistory(
        ID3D12GraphicsCommandList10* commandList,
        HistoryTarget& target,
        D3D12_BARRIER_LAYOUT layoutAfter,
        D3D12_BARRIER_SYNC syncAfter,
        D3D12_BARRIER_ACCESS accessAfter) noexcept;

    [[nodiscard]] static constexpr uint32_t ComputeThreadGroups(uint32_t dimension) noexcept {
        return (dimension + 7u) / 8u;
    }

    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_resolvePso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_sharpenPso;

    std::array<HistoryTarget, 2> m_history{};
    HistoryTarget m_debugTarget{};
    std::array<Microsoft::WRL::ComPtr<D3D12MA::Allocation>, kFrameCount> m_cbAlloc{};
    std::array<uint8_t*, kFrameCount> m_cbMapped{};
    std::array<uint32_t, kFrameCount> m_cbvIndices{};

    DirectX::XMFLOAT4X4 m_prevUnjitteredViewProj{};
    DirectX::XMFLOAT4X4 m_prevUnjitteredInvViewProj{};
    DirectX::XMFLOAT2 m_prevJitterUv{ 0.0f, 0.0f };
    float m_prevPreExposure = 1.0f;
    uint32_t m_currHistoryIndex = 0u;
    uint32_t m_jitterPhase = 0u;
    uint32_t m_width = 0u;
    uint32_t m_height = 0u;
    bool m_historyValid = false;
    bool m_initialized = false;
};
