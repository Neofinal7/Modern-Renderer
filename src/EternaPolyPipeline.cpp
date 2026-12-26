#include "EternaPolyPipeline.hpp"

#include "Camera.hpp"
#include "DepthBuffer.hpp"
#include "Dx12Context.hpp"
#include "GpuProfiler.hpp"
#include "HdrPipeline.hpp"

bool EternaPolyPipeline::Initialize(
    Dx12Context& dx12,
    const DepthBuffer& depthBuffer,
    uint32_t width,
    uint32_t height,
    const std::filesystem::path& scenePath,
    const EternaPolySceneBuildOptions& buildOptions,
    const LoadingProgressFn& onProgress) {
    Shutdown(dx12);

    const bool supportsSwRaster = dx12.SupportsAtomicInt64Typed();
    const bool dxrSupported = DxrAoShadows::IsSupported(dx12.GetDevice());
    MeshletScene::CpuSceneData dxrCpuScene{};

    if (!m_scene.Initialize(dx12, scenePath, buildOptions, onProgress, dxrSupported ? &dxrCpuScene : nullptr)) {
        Shutdown(dx12);
        return false;
    }

    if (onProgress) {
        onProgress(0.90f, "Initializing EternaPoly 2-phase HZB culling pipelines...");
    }
    if (!m_culling.Initialize(dx12, m_scene, width, height, supportsSwRaster)) {
        Shutdown(dx12);
        return false;
    }

    if (onProgress) {
        onProgress(0.96f, "Initializing EternaPoly visibility raster & shading pipelines...");
    }
    if (!m_visibility.Initialize(dx12, depthBuffer, width, height, supportsSwRaster)) {
        Shutdown(dx12);
        return false;
    }

    if (!m_eternaShadow.Initialize(dx12)) {
        Shutdown(dx12);
        return false;
    }

    if (!m_localLights.Initialize(dx12, width, height)) {
        Shutdown(dx12);
        return false;
    }

    if (!m_ssAoShadows.Initialize(dx12, width, height)) {
        Shutdown(dx12);
        return false;
    }

    if (!m_dxrAoShadows.Initialize(dx12, width, height)) {
        Shutdown(dx12);
        return false;
    }

    if (m_dxrAoShadows.IsSupported() && !dxrCpuScene.primitives.empty()) {
        if (onProgress) {
            onProgress(0.98f, "Building DXR 1.1+ BLAS/TLAS acceleration structures...");
        }
        if (!m_dxrAoShadows.BuildAccelerationStructures(dx12, dxrCpuScene, buildOptions.stressGridSize)) {
            std::fprintf(stderr, "[DXR WARN] BLAS/TLAS build failed; falling back to non-DXR GPU path.\n");
        }
    }

    if (!m_restirGiRefl.Initialize(dx12, width, height, 1u)) {
        Shutdown(dx12);
        return false;
    }

    std::fprintf(
        stderr,
        "[ETERNAPOLY] Pipeline ready (%ux%u, SW Raster: %s, AO/GI/Refl Path: %s).\n",
        width,
        height,
        supportsSwRaster ? "Enabled" : "Disabled",
        m_dxrAoShadows.IsAvailable()
            ? "DXR 1.1+ Inline RayQuery (RTAO + RTCS + ReSTIR GI/Refl)"
            : "GPU Compute (VBAO + Epipolar CS + Hi-Z ReSTIR GI/Refl)");
    std::fflush(stderr);
    m_initialized = true;
    return true;
}

bool EternaPolyPipeline::Resize(
    Dx12Context& dx12,
    const DepthBuffer& depthBuffer,
    uint32_t width,
    uint32_t height) {
    if (!m_initialized) {
        return false;
    }
    if (!m_culling.Resize(dx12, width, height)) {
        return false;
    }
    if (!m_visibility.Resize(dx12, depthBuffer, width, height)) {
        return false;
    }
    if (!m_localLights.Resize(dx12, width, height)) {
        return false;
    }
    if (!m_ssAoShadows.Resize(dx12, width, height)) {
        return false;
    }
    if (!m_dxrAoShadows.Resize(dx12, width, height)) {
        return false;
    }
    if (!m_restirGiRefl.Resize(dx12, width, height)) {
        return false;
    }
    return true;
}

void EternaPolyPipeline::Shutdown(Dx12Context& dx12) {
    m_restirGiRefl.Shutdown(dx12);
    m_dxrAoShadows.Shutdown(dx12);
    m_ssAoShadows.Shutdown(dx12);
    m_localLights.Shutdown(dx12);
    m_eternaShadow.Shutdown(dx12);
    m_visibility.Shutdown(dx12);
    m_culling.Shutdown(dx12);
    m_scene.Shutdown(dx12);
    m_initialized = false;
}

EternaPolyPipeline::LightingAndShadowBindings EternaPolyPipeline::BeginLightingAndShadowFrame(
    uint32_t backBufferIndex,
    const Camera& camera,
    const SunLightSettings& sunSettings,
    uint32_t screenWidth,
    uint32_t screenHeight,
    ShadowQuality sunShadowQuality,
    ShadowQuality localShadowQuality,
    bool enableLocalLights,
    bool enableFlashlight,
    float deltaSeconds) {
    LightingAndShadowBindings out{};
    if (!m_initialized) {
        return out;
    }
    uint32_t localShadowViewsSrv = UINT32_MAX;
    uint32_t activeLocalViews = 0u;
    bool localInvalidateAll = false;
    const ShadowQuality effectiveLocalShadowQuality = enableLocalLights ? localShadowQuality : ShadowQuality::Off;
    out.localLights = m_localLights.BeginFrame(
        backBufferIndex,
        camera,
        m_scene.GetSceneLights(),
        enableLocalLights,
        effectiveLocalShadowQuality,
        enableFlashlight,
        deltaSeconds,
        localShadowViewsSrv,
        activeLocalViews,
        localInvalidateAll);
    out.eternaShadow = m_eternaShadow.BeginFrame(
        backBufferIndex,
        camera,
        sunSettings,
        m_scene,
        screenWidth,
        screenHeight,
        sunShadowQuality,
        effectiveLocalShadowQuality,
        localShadowViewsSrv,
        activeLocalViews,
        localInvalidateAll);
    return out;
}

void EternaPolyPipeline::PrepareFrame(
    ID3D12GraphicsCommandList10* commandList,
    uint32_t backBufferIndex,
    const Camera& camera,
    const EternaPolyRenderOptions& options) {
    if (!m_initialized) {
        return;
    }

    static_cast<void>(m_scene.UpdateStreaming(backBufferIndex));
    m_scene.RecordStreamingCopies(commandList);
    m_culling.BeginFrame(backBufferIndex, camera, m_scene, options);
}

void EternaPolyPipeline::RenderVisibilityAndShade(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    DepthBuffer& depthBuffer,
    HdrPipeline& hdrPipeline,
    GpuProfiler& profiler,
    uint32_t sceneCbvIndex,
    const EternaPolyRenderOptions& options,
    const Camera* camera,
    uint32_t backBufferIndex,
    uint32_t frameIndex,
    uint32_t pointClampSamplerIndex,
    uint32_t linearClampSamplerIndex,
    DirectX::XMFLOAT3 sunDirection,
    const EternaPolyAoShadowContext* aoSettings) {
    if (!m_initialized) {
        return;
    }

    // Clear DSV + HW/SW Visibility targets
    m_visibility.BeginVisibilityFrame(
        commandList,
        rootSignature,
        depthBuffer,
        m_culling.GetEternaPolyCbvIndex(),
        options.enableSwRaster);
    profiler.Timestamp(commandList, GpuProfiler::SlotAfterClearVis);

    // Phase 1: Coarse-to-fine CLOD cut + Previous-frame HZB occlusion
    m_culling.ExecutePhase1Cull(commandList, rootSignature, m_scene);
    profiler.Timestamp(commandList, GpuProfiler::SlotAfterCull1);

    m_visibility.RenderPhase(
        commandList,
        rootSignature,
        depthBuffer,
        m_scene,
        m_culling,
        sceneCbvIndex,
        0u,
        options.enableSwRaster,
        options.viewMode);
    profiler.Timestamp(commandList, GpuProfiler::SlotAfterRaster1);

    // Resolve Phase 1 Depth & downsample Phase 1 HZB pyramid for Phase 2 catch-up
    const uint32_t fusedMips1 = m_visibility.ResolveToHzbMip0(
        commandList,
        rootSignature,
        depthBuffer,
        m_culling,
        options.enableSwRaster,
        false);
    m_culling.BuildCurrHzbPyramid(commandList, rootSignature, fusedMips1);
    profiler.Timestamp(commandList, GpuProfiler::SlotAfterHzb1);

    // Phase 2: Re-test Phase 1 HZB-occluded instances/clusters against Phase 1 HZB (0 popping)
    m_culling.ExecutePhase2Cull(commandList, rootSignature, m_scene, &profiler);

    m_visibility.RenderPhase(
        commandList,
        rootSignature,
        depthBuffer,
        m_scene,
        m_culling,
        sceneCbvIndex,
        1u,
        options.enableSwRaster,
        options.viewMode);
    profiler.Timestamp(commandList, GpuProfiler::SlotAfterRaster2);

    // Final Resolve (merge SW + HW VisID & final HZB mip 0), build final HZB pyramid for next frame, sync SW depth to DSV
    const uint32_t fusedMips2 = m_visibility.ResolveToHzbMip0(
        commandList,
        rootSignature,
        depthBuffer,
        m_culling,
        options.enableSwRaster,
        true);
    m_culling.BuildCurrHzbPyramid(commandList, rootSignature, fusedMips2);
    profiler.Timestamp(commandList, GpuProfiler::SlotAfterHzbFinal);

    m_visibility.SyncSwDepthToDsv(
        commandList,
        rootSignature,
        depthBuffer,
        m_culling.GetEternaPolyCbvIndex(),
        options.enableSwRaster);
    profiler.Timestamp(commandList, GpuProfiler::SlotAfterSwDsv);

    // 1. 3D clustered local light culling (256-bit masks, HZB tile max-depth culled, uploads VRAM copies)
    if (options.enableLocalLights) {
        const uint32_t mipCount = m_culling.GetHzbMipCount();
        const uint32_t hzbMip = (mipCount > 0u) ? std::min(4u, mipCount - 1u) : 0u;
        uint32_t hzbW = m_culling.GetHzbWidth();
        uint32_t hzbH = m_culling.GetHzbHeight();
        for (uint32_t m = 0u; m < hzbMip; ++m) {
            hzbW = std::max(1u, hzbW >> 1u);
            hzbH = std::max(1u, hzbH >> 1u);
        }
        m_localLights.ExecuteClusterCull(
            commandList,
            rootSignature,
            (mipCount > 0u) ? m_culling.GetCurrHzbMipSrvIndex(hzbMip) : UINT32_MAX,
            hzbW,
            hzbH,
            hzbMip);
    }
    profiler.Timestamp(commandList, GpuProfiler::SlotAfterLocalLightCull);

    // 2. Unified EternaShadow Maps (partitioned sun clipmaps + local distance-tiered VSMs)
    const bool anyShadows = (options.sunShadowQuality != ShadowQuality::Off) ||
        (options.enableLocalLights && options.localShadowQuality != ShadowQuality::Off);
    if (anyShadows) {
        m_eternaShadow.Execute(
            commandList,
            rootSignature,
            sceneCbvIndex,
            m_culling.GetCurrHzbMip0SrvIndex(),
            m_scene);
    }
    profiler.Timestamp(commandList, GpuProfiler::SlotAfterEternaShadow);

    // Wave-scalarized Visibility Buffer shading with analytical barycentric gradients
    const bool localShadowsEnabled = options.enableLocalLights && (options.localShadowQuality != ShadowQuality::Off);
    const EternaPolyAoShadowContext aoShadowCtx{
        .screenSpace = &m_ssAoShadows,
        .dxr = &m_dxrAoShadows,
        .restir = &m_restirGiRefl,
        .camera = camera,
        .backBufferIndex = backBufferIndex,
        .frameIndex = frameIndex,
        .pointClampSamplerIndex = pointClampSamplerIndex,
        .linearClampSamplerIndex = linearClampSamplerIndex,
        .skyViewLutSrvIndex = aoSettings ? aoSettings->skyViewLutSrvIndex : UINT32_MAX,
        .sunDirX = sunDirection.x,
        .sunDirY = sunDirection.y,
        .sunDirZ = sunDirection.z,
        .preExposure = aoSettings ? aoSettings->preExposure : 1.0f,
        .enableAo = aoSettings ? aoSettings->enableAo : true,
        .aoResShift = aoSettings ? aoSettings->aoResShift : 0u,
        .aoRadius = aoSettings ? aoSettings->aoRadius : 1.65f,
        .aoIntensity = aoSettings ? aoSettings->aoIntensity : 1.45f,
        .aoThickness = aoSettings ? aoSettings->aoThickness : 0.70f,
        .enableContactShadows = aoSettings ? aoSettings->enableContactShadows : true,
        .contactShadowDistance = aoSettings ? aoSettings->contactShadowDistance : 1.75f,
        .contactShadowThickness = aoSettings ? aoSettings->contactShadowThickness : 0.40f,
        .enableRestirGi = aoSettings ? aoSettings->enableRestirGi : true,
        .enableRestirReflections = aoSettings ? aoSettings->enableRestirReflections : true,
        .restirResShift = aoSettings ? aoSettings->restirResShift : 1u,
        .restirGiIntensity = aoSettings ? aoSettings->restirGiIntensity : 1.0f,
        .restirReflIntensity = aoSettings ? aoSettings->restirReflIntensity : 1.0f,
        .jitterPixelsX = aoSettings ? aoSettings->jitterPixelsX : 0.0f,
        .jitterPixelsY = aoSettings ? aoSettings->jitterPixelsY : 0.0f,
    };
    m_visibility.ShadeVisibilityBuffer(
        commandList,
        rootSignature,
        hdrPipeline,
        m_scene,
        m_culling,
        sceneCbvIndex,
        options.enableSwRaster,
        options.viewMode,
        localShadowsEnabled,
        &profiler,
        camera ? &aoShadowCtx : nullptr);
    profiler.Timestamp(commandList, GpuProfiler::SlotAfterOpaque);
}

void EternaPolyPipeline::RenderAlphaBlend(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    DepthBuffer& depthBuffer,
    HdrPipeline& hdrPipeline,
    uint32_t sceneCbvIndex,
    const EternaPolyRenderOptions& options) {
    if (!m_initialized) {
        return;
    }

    m_visibility.RenderAlphaBlend(
        commandList,
        rootSignature,
        depthBuffer,
        hdrPipeline,
        m_scene,
        m_culling,
        sceneCbvIndex,
        options.viewMode);
}

void EternaPolyPipeline::CapturePrevFrameRadiance(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    HdrPipeline& hdrPipeline,
    const DirectX::XMMATRIX& viewProj,
    float currentPreExposure) {
    if (!m_initialized) {
        return;
    }
    m_restirGiRefl.CapturePrevFrameRadiance(commandList, rootSignature, hdrPipeline, viewProj, currentPreExposure);
}

bool EternaPolyPipeline::SetRestirResolutionShift(Dx12Context& dx12, uint32_t resShift) {
    if (!m_initialized) {
        return true;
    }
    return m_restirGiRefl.SetResolutionShift(dx12, resShift);
}

void EternaPolyPipeline::EndFrame(
    ID3D12GraphicsCommandList10* commandList,
    uint32_t backBufferIndex,
    const Camera& camera) {
    if (!m_initialized) {
        return;
    }

    m_culling.EndFrame(commandList, backBufferIndex, camera);
    m_eternaShadow.RecordStatsReadback(commandList, backBufferIndex);
    m_scene.RecordRequestReadback(commandList, backBufferIndex);
}
