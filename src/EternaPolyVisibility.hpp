#pragma once

#include "EternaPolyTypes.hpp"

#include <D3D12MemAlloc.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <cstdint>

class Camera;
class DepthBuffer;
class Dx12Context;
class DxrAoShadows;
class GpuProfiler;
class HdrPipeline;
class RestirGiReflections;
class ScreenSpaceAoShadows;
class EternaPolyCulling;
class EternaPolyScene;

struct EternaPolyAoShadowContext {
    ScreenSpaceAoShadows* screenSpace = nullptr;
    DxrAoShadows* dxr = nullptr;
    RestirGiReflections* restir = nullptr;
    const Camera* camera = nullptr;
    uint32_t backBufferIndex = 0u;
    uint32_t frameIndex = 0u;
    uint32_t pointClampSamplerIndex = UINT32_MAX;
    uint32_t linearClampSamplerIndex = UINT32_MAX;
    uint32_t skyViewLutSrvIndex = UINT32_MAX;
    float sunDirX = 0.0f;
    float sunDirY = 1.0f;
    float sunDirZ = 0.0f;
    float preExposure = 1.0f;
    bool enableAo = true;
    uint32_t aoResShift = 0u; // 0 = Full, 1 = Half, 2 = Quarter
    float aoRadius = 1.65f;
    float aoIntensity = 1.45f;
    float aoThickness = 0.70f;
    bool enableContactShadows = true;
    float contactShadowDistance = 1.75f;
    float contactShadowThickness = 0.40f;
    bool enableRestirGi = true;
    bool enableRestirReflections = true;
    uint32_t restirResShift = 1u; // 1 = Half-Res (default), 0 = Full-Res
    float restirGiIntensity = 1.0f;
    float restirReflIntensity = 1.0f;
    float jitterPixelsX = 0.0f;
    float jitterPixelsY = 0.0f;
};

class EternaPolyVisibility final {
public:
    EternaPolyVisibility() = default;
    ~EternaPolyVisibility();

    EternaPolyVisibility(const EternaPolyVisibility&) = delete;
    EternaPolyVisibility& operator=(const EternaPolyVisibility&) = delete;
    EternaPolyVisibility(EternaPolyVisibility&&) = delete;
    EternaPolyVisibility& operator=(EternaPolyVisibility&&) = delete;

    [[nodiscard]] bool Initialize(
        Dx12Context& dx12,
        const DepthBuffer& depthBuffer,
        uint32_t width,
        uint32_t height,
        bool supportsSwRaster);

    [[nodiscard]] bool Resize(
        Dx12Context& dx12,
        const DepthBuffer& depthBuffer,
        uint32_t width,
        uint32_t height);

    void Shutdown(Dx12Context& dx12);

    // Clears depth buffer + HwVisIdTex (+ SwVisTex if enabled) at start of frame.
    void BeginVisibilityFrame(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        DepthBuffer& depthBuffer,
        uint32_t eternaPolyCbvIndex,
        bool enableSwRaster);

    // Rasterizes Phase 0 or Phase 1 visible clusters (HW Opaque, HW AlphaMask, SW Opaque).
    void RenderPhase(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        DepthBuffer& depthBuffer,
        const EternaPolyScene& scene,
        const EternaPolyCulling& culling,
        uint32_t sceneCbvIndex,
        uint32_t phaseIndex,
        bool enableSwRaster,
        uint32_t viewMode);

    // Resolves HW + SW visibility into HZB Mip 0 (+ Mips 1..N fused in LDS when mipCount > 1) and merges final VisID.
    // Returns the highest HZB mip written and transitioned to SHADER_RESOURCE (0 if only Mip 0 was written).
    [[nodiscard]] uint32_t ResolveToHzbMip0(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        DepthBuffer& depthBuffer,
        EternaPolyCulling& culling,
        bool enableSwRaster,
        bool mergeFinalVisId);

    // Transfers final SW-rasterized depths into D32_FLOAT DSV before Sky & AlphaBlend.
    void SyncSwDepthToDsv(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        DepthBuffer& depthBuffer,
        uint32_t eternaPolyCbvIndex,
        bool enableSwRaster);

    // Wave-scalarized compute PBR / debug shading directly to HdrPipeline's HDR UAV.
    void ShadeVisibilityBuffer(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        HdrPipeline& hdrPipeline,
        const EternaPolyScene& scene,
        const EternaPolyCulling& culling,
        uint32_t sceneCbvIndex,
        bool enableSwRaster,
        uint32_t viewMode,
        bool localShadowsEnabled = true,
        GpuProfiler* profiler = nullptr,
        const EternaPolyAoShadowContext* aoShadowCtx = nullptr);

    // CLOD-culled forward AlphaBlend mesh shader pass over HdrTarget + DepthBuffer.
    void RenderAlphaBlend(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        DepthBuffer& depthBuffer,
        HdrPipeline& hdrPipeline,
        const EternaPolyScene& scene,
        const EternaPolyCulling& culling,
        uint32_t sceneCbvIndex,
        uint32_t viewMode);

    [[nodiscard]] bool SupportsSwRaster() const noexcept { return m_supportsSwRaster; }
    [[nodiscard]] uint32_t GetHwVisSrvIndex() const noexcept { return m_hwVisSrvIndex; }
    [[nodiscard]] uint32_t GetSwVisSrvIndex() const noexcept { return m_swVisSrvIndex; }
    [[nodiscard]] uint32_t GetDepthSrvIndex() const noexcept { return m_depthSrvIndex; }

private:
    [[nodiscard]] bool CreateTargets(
        Dx12Context& dx12,
        const DepthBuffer& depthBuffer,
        uint32_t width,
        uint32_t height);
    void ReleaseTargets(Dx12Context& dx12);
    [[nodiscard]] bool CreatePipelines(Dx12Context& dx12);

    void TransitionHwVis(
        ID3D12GraphicsCommandList10* commandList,
        D3D12_BARRIER_LAYOUT layoutAfter,
        D3D12_BARRIER_SYNC syncAfter,
        D3D12_BARRIER_ACCESS accessAfter,
        bool forceUavBarrier = false);

    void TransitionSwVis(
        ID3D12GraphicsCommandList10* commandList,
        D3D12_BARRIER_LAYOUT layoutAfter,
        D3D12_BARRIER_SYNC syncAfter,
        D3D12_BARRIER_ACCESS accessAfter,
        bool forceUavBarrier = false);

    void SetViewportAndScissor(ID3D12GraphicsCommandList10* commandList) const;

    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> m_hwVisRtvHeap;
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_hwVisAllocation;
    uint32_t m_hwVisSrvIndex = UINT32_MAX;
    uint32_t m_hwVisUavIndex = UINT32_MAX;
    D3D12_BARRIER_LAYOUT m_hwVisLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    D3D12_BARRIER_SYNC m_hwVisSync = D3D12_BARRIER_SYNC_NONE;
    D3D12_BARRIER_ACCESS m_hwVisAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;

    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_swVisAllocation;
    uint32_t m_swVisSrvIndex = UINT32_MAX;
    uint32_t m_swVisUavIndex = UINT32_MAX;
    D3D12_BARRIER_LAYOUT m_swVisLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    D3D12_BARRIER_SYNC m_swVisSync = D3D12_BARRIER_SYNC_NONE;
    D3D12_BARRIER_ACCESS m_swVisAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;

    struct GbufferTarget {
        Microsoft::WRL::ComPtr<D3D12MA::Allocation> allocation;
        uint32_t srvIndex = UINT32_MAX;
        uint32_t uavIndex = UINT32_MAX;
        D3D12_BARRIER_LAYOUT layout = D3D12_BARRIER_LAYOUT_UNDEFINED;
        D3D12_BARRIER_SYNC sync = D3D12_BARRIER_SYNC_NONE;
        D3D12_BARRIER_ACCESS access = D3D12_BARRIER_ACCESS_NO_ACCESS;
    };

    void TransitionGbuffer(
        ID3D12GraphicsCommandList10* commandList,
        D3D12_BARRIER_LAYOUT layoutAfter,
        D3D12_BARRIER_SYNC syncAfter,
        D3D12_BARRIER_ACCESS accessAfter);

    GbufferTarget m_gbufA;
    GbufferTarget m_gbufB;
    GbufferTarget m_gbufC;
    GbufferTarget m_sunShadowMask; // R8_UNORM: precomputed sun shadow factor [0..1]

    uint32_t m_depthSrvIndex = UINT32_MAX;

    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_clearVisPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_hwVisOpaquePso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_hwVisAlphaMaskPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_swRasterOpaquePso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_resolveVisPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_resolveAndHzbPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_swDepthToDsvPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_visShadePso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_visShadeLitPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_visShadeLitNoShadowPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_visGbufferPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_sunShadowMaskPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_deferredLightPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_deferredLightNoShadowPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_alphaBlendPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_alphaBlendLitPso;

    uint32_t m_width = 0;
    uint32_t m_height = 0;
    bool m_supportsSwRaster = false;
    bool m_swClearedThisFrame = false;
    bool m_initialized = false;
};
