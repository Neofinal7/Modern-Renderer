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

    if (!m_scene.Initialize(dx12, scenePath, buildOptions, onProgress)) {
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

    std::fprintf(
        stderr,
        "[ETERNAPOLY] Pipeline ready (%ux%u, SW Raster: %s).\n",
        width,
        height,
        supportsSwRaster ? "Enabled" : "Disabled");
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
    return true;
}

void EternaPolyPipeline::Shutdown(Dx12Context& dx12) {
    m_eternaShadow.Shutdown(dx12);
    m_visibility.Shutdown(dx12);
    m_culling.Shutdown(dx12);
    m_scene.Shutdown(dx12);
    m_initialized = false;
}

EternaShadowSceneBindings EternaPolyPipeline::BeginEternaShadowFrame(
    uint32_t backBufferIndex,
    const Camera& camera,
    const SunLightSettings& sunSettings,
    uint32_t screenWidth,
    uint32_t screenHeight,
    bool enableShadows) {
    if (!m_initialized) {
        return EternaShadowSceneBindings{};
    }
    return m_eternaShadow.BeginFrame(
        backBufferIndex, camera, sunSettings, m_scene, screenWidth, screenHeight, enableShadows);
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
    const EternaPolyRenderOptions& options) {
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

    // EternaShadow Maps (uses resolved HZB Mip 0 directly — zero extra depth transitions)
    if (options.enableShadows) {
        m_eternaShadow.Execute(
            commandList,
            rootSignature,
            sceneCbvIndex,
            m_culling.GetCurrHzbMip0SrvIndex(),
            m_scene,
            true);
    }
    profiler.Timestamp(commandList, GpuProfiler::SlotAfterEternaShadow);

    // Wave-scalarized Visibility Buffer shading with analytical barycentric gradients
    m_visibility.ShadeVisibilityBuffer(
        commandList,
        rootSignature,
        hdrPipeline,
        m_scene,
        m_culling,
        sceneCbvIndex,
        options.enableSwRaster,
        options.viewMode);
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
