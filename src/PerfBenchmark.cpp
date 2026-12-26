#include "PerfBenchmark.hpp"

#include <algorithm>
#include <cstdio>
#include <numeric>

namespace {

struct DistributionStats {
    double avg = 0.0;
    double min = 0.0;
    double p95 = 0.0;
    double max = 0.0;
};

DistributionStats ComputeStats(std::vector<double> values) {
    if (values.empty()) {
        return {};
    }
    std::sort(values.begin(), values.end());
    const double sum = std::accumulate(values.begin(), values.end(), 0.0);
    const size_t p95Idx = std::min(values.size() - 1, static_cast<size_t>(0.95 * static_cast<double>(values.size() - 1)));
    return DistributionStats{
        .avg = sum / static_cast<double>(values.size()),
        .min = values.front(),
        .p95 = values[p95Idx],
        .max = values.back(),
    };
}

} // namespace

void PerfBenchmark::Configure(bool enabled, uint32_t warmupFrames) noexcept {
    m_enabled = enabled;
    m_warmupFrames = warmupFrames;
    m_seenFrames = 0;
    m_frameMs.clear();
    m_cpuMs.clear();
    m_sumLutMs = 0.0;
    m_sumClearVisMs = 0.0;
    m_sumCullMs = 0.0;
    m_sumRadixSortMs = 0.0;
    m_sumVisRasterMs = 0.0;
    m_sumHzbMs = 0.0;
    m_sumSwDsvMs = 0.0;
    m_sumLocalLightCullMs = 0.0;
    m_sumEternaShadowOnlyMs = 0.0;
    m_sumEternaShadowMs = 0.0;
    m_sumVisGbufferMs = 0.0;
    m_sumSunShadowMaskMs = 0.0;
    m_sumVbaoMainMs = 0.0;
    m_sumVbaoDenoiseMs = 0.0;
    m_sumContactShadowsMs = 0.0;
    m_sumRestirGiMs = 0.0;
    m_sumRestirReflMs = 0.0;
    m_sumDeferredLightMs = 0.0;
    m_sumVisShadeMs = 0.0;
    m_sumMeshletsMs = 0.0;
    m_sumSkyMs = 0.0;
    m_sumAlphaBlendMs = 0.0;
    m_sumAutoExposureMs = 0.0;
    m_sumBloomMs = 0.0;
    m_sumTonemapMs = 0.0;
    m_sumPostProcessMs = 0.0;
    m_sumOverlayMs = 0.0;
    m_sumCopyEndFrameMs = 0.0;
}

void PerfBenchmark::RecordFrame(const GpuFrameTimings& gpuTimings, float cpuFrameMs) {
    if (!m_enabled) {
        return;
    }

    ++m_seenFrames;
    if (m_seenFrames <= m_warmupFrames || !gpuTimings.valid) {
        return;
    }

    m_frameMs.push_back(gpuTimings.frameMs);
    m_cpuMs.push_back(static_cast<double>(cpuFrameMs));

    m_sumLutMs += gpuTimings.lutMs;
    m_sumClearVisMs += gpuTimings.clearVisMs;
    m_sumCullMs += gpuTimings.cullMs;
    m_sumRadixSortMs += gpuTimings.radixSortMs;
    m_sumVisRasterMs += gpuTimings.visRasterMs;
    m_sumHzbMs += gpuTimings.hzbMs;
    m_sumSwDsvMs += gpuTimings.swDsvMs;
    m_sumLocalLightCullMs += gpuTimings.localLightCullMs;
    m_sumEternaShadowOnlyMs += gpuTimings.eternaShadowOnlyMs;
    m_sumEternaShadowMs += gpuTimings.eternaShadowMs;
    m_sumVisGbufferMs += gpuTimings.visGbufferMs;
    m_sumSunShadowMaskMs += gpuTimings.sunShadowMaskMs;
    m_sumVbaoMainMs += gpuTimings.vbaoMainMs;
    m_sumVbaoDenoiseMs += gpuTimings.vbaoDenoiseMs;
    m_sumContactShadowsMs += gpuTimings.contactShadowsMs;
    m_sumRestirGiMs += gpuTimings.restirGiMs;
    m_sumRestirReflMs += gpuTimings.restirReflMs;
    m_sumDeferredLightMs += gpuTimings.deferredLightMs;
    m_sumVisShadeMs += gpuTimings.visShadeMs;
    m_sumMeshletsMs += gpuTimings.meshletsMs;
    m_sumSkyMs += gpuTimings.skyMs;
    m_sumAlphaBlendMs += gpuTimings.alphaBlendMs;
    m_sumTaaMs += gpuTimings.taaMs;
    m_sumAutoExposureMs += gpuTimings.autoExposureMs;
    m_sumBloomMs += gpuTimings.bloomMs;
    m_sumTonemapMs += gpuTimings.tonemapMs;
    m_sumPostProcessMs += gpuTimings.postProcessMs;
    m_sumOverlayMs += gpuTimings.overlayMs;
    m_sumCopyEndFrameMs += gpuTimings.copyEndFrameMs;
}

void PerfBenchmark::PrintReport(const PerfSceneSummary& summary) const {
    if (!m_enabled) {
        return;
    }

    const size_t n = m_frameMs.size();
    std::fprintf(stdout, "\n=== PERF REPORT (%.*s) ===\n",
        static_cast<int>(summary.pathName.size()), summary.pathName.data());
    std::fprintf(stdout, "Adapter: %.*s | Resolution: %ux%u | VSync: %s\n",
        static_cast<int>(summary.adapterName.size()), summary.adapterName.data(),
        summary.width,
        summary.height,
        summary.vsyncEnabled ? "On" : "Off");
    std::fprintf(stdout, "Scene: %.*s | Source Tris: %llu | Instances: %u\n",
        static_cast<int>(summary.sceneName.size()), summary.sceneName.data(),
        static_cast<unsigned long long>(summary.sourceTriangles),
        summary.instanceCount);
    std::fprintf(stdout, "Settings: Cull=%s | HZB=%s | SW=%s | Shadows=%s | Bloom=%s | AutoExp=%s | Err<=%.2fpx | Warmup=%u | Samples=%zu\n",
        summary.cullingEnabled ? "On" : "Off",
        summary.hzbEnabled ? "On" : "Off",
        summary.swRasterEnabled ? "On" : "Off",
        summary.shadowsEnabled ? "On" : "Off",
        summary.bloomEnabled ? "On" : "Off",
        summary.autoExposureEnabled ? "On" : "Off",
        summary.errorThresholdPx,
        m_warmupFrames,
        n);

    if (summary.visibleClusters > 0 || summary.culledFrustumCone > 0 || summary.culledHzb > 0) {
        std::fprintf(stdout,
            "Cut/Meshlets: VisTris=%llu | Clusters=%u (HW:%u SW:%u Mask:%u Blend:%u) | Cull(Frust/Cone:%u HZB:%u)\n",
            static_cast<unsigned long long>(summary.visibleTriangles),
            summary.visibleClusters,
            summary.hwClusters,
            summary.swClusters,
            summary.maskClusters,
            summary.blendClusters,
            summary.culledFrustumCone,
            summary.culledHzb);
    }

    if (summary.shadowsEnabled && summary.eternaShadowStatsValid) {
        std::fprintf(stdout,
            "EternaShadow Sun: ReqPages=%u | CachedHits=%u | DirtyPages=%u | ShadowClusters(Opaque:%u Mask:%u)\n",
            summary.eternaShadowRequestedPages,
            summary.eternaShadowCachedHits,
            summary.eternaShadowSunDirtyPages,
            summary.eternaShadowOpaqueClusters,
            summary.eternaShadowMaskClusters);
        std::fprintf(stdout,
            "EternaShadow Local: Lights=%u (Shadowed:%u Views:%u [1k:%u 512:%u 256:%u 128:%u]) | ReqPages=%u | CachedHits=%u | DirtyPages=%u | AllocFails=%u | Clusters(Opaque:%u Mask:%u)\n",
            summary.localLightCount,
            summary.localShadowLights,
            summary.localShadowViews,
            summary.localViews1024,
            summary.localViews512,
            summary.localViews256,
            summary.localViews128,
            summary.localShadowRequestedPages,
            summary.localShadowCachedHits,
            summary.localShadowDirtyPages,
            summary.localShadowAllocFails,
            summary.localShadowOpaqueClusters,
            summary.localShadowMaskClusters);
    }

    if (n == 0) {
        std::fprintf(stdout, "No valid GPU timestamp samples collected (seen=%u, warmup=%u).\n",
            m_seenFrames, m_warmupFrames);
        std::fflush(stdout);
        return;
    }

    const double invN = 1.0 / static_cast<double>(n);
    const DistributionStats gpuStats = ComputeStats(m_frameMs);
    const DistributionStats cpuStats = ComputeStats(m_cpuMs);
    const double gpuFps = (gpuStats.avg > 1e-6) ? (1000.0 / gpuStats.avg) : 0.0;
    const double cpuFps = (cpuStats.avg > 1e-6) ? (1000.0 / cpuStats.avg) : 0.0;

    const double lutMs = m_sumLutMs * invN;
    const double clearVisMs = m_sumClearVisMs * invN;
    const double cullMs = m_sumCullMs * invN;
    const double radixSortMs = m_sumRadixSortMs * invN;
    const double visRasterMs = m_sumVisRasterMs * invN;
    const double hzbMs = m_sumHzbMs * invN;
    const double swDsvMs = m_sumSwDsvMs * invN;
    const double eternaShadowMs = m_sumEternaShadowMs * invN;
    const double visShadeMs = m_sumVisShadeMs * invN;
    const double geomTotalMs = m_sumMeshletsMs * invN;
    const double skyMs = m_sumSkyMs * invN;
    const double alphaBlendMs = m_sumAlphaBlendMs * invN;
    const double taaMs = m_sumTaaMs * invN;
    const double autoExposureMs = m_sumAutoExposureMs * invN;
    const double bloomMs = m_sumBloomMs * invN;
    const double tonemapMs = m_sumTonemapMs * invN;
    const double postTotalMs = m_sumPostProcessMs * invN;
    const double overlayMs = m_sumOverlayMs * invN;
    const double copyEndFrameMs = m_sumCopyEndFrameMs * invN;
    const double passSumMs = lutMs + geomTotalMs + skyMs + alphaBlendMs + postTotalMs + overlayMs + copyEndFrameMs;

    std::fprintf(stdout, "GPU Frame (ms): avg=%.4f  min=%.4f  p95=%.4f  max=%.4f  (%.1f GPU FPS)\n",
        gpuStats.avg, gpuStats.min, gpuStats.p95, gpuStats.max, gpuFps);
    std::fprintf(stdout, "CPU Frame (ms): avg=%.4f  min=%.4f  p95=%.4f  max=%.4f  (%.1f CPU FPS)\n",
        cpuStats.avg, cpuStats.min, cpuStats.p95, cpuStats.max, cpuFps);
    std::fprintf(stdout, "GPU Pass Breakdown (avg ms):\n");
    std::fprintf(stdout, "  LUT:            %.4f ms\n", lutMs);
    std::fprintf(stdout, "  ClearVis:       %.4f ms\n", clearVisMs);
    std::fprintf(stdout, "  Cull (2-Phase): %.4f ms\n", cullMs);
    std::fprintf(stdout, "  RadixSort:      %.4f ms\n", radixSortMs);
    std::fprintf(stdout, "  VisRaster:      %.4f ms\n", visRasterMs);
    std::fprintf(stdout, "  HZB Build:      %.4f ms\n", hzbMs);
    std::fprintf(stdout, "  SwDepth->DSV:   %.4f ms\n", swDsvMs);
    std::fprintf(stdout, "  EternaShadow:   %.4f ms  (Cull: %.4f | ShadowMap: %.4f)\n",
        eternaShadowMs, m_sumLocalLightCullMs * invN, m_sumEternaShadowOnlyMs * invN);
    std::fprintf(stdout, "  Opaque/Shade:   %.4f ms  (Gbuf: %.4f | SunMask: %.4f | VBAO: %.4f+%.4f | CS: %.4f | GI: %.4f | Refl: %.4f | DefLight: %.4f)\n",
        visShadeMs, m_sumVisGbufferMs * invN, m_sumSunShadowMaskMs * invN,
        m_sumVbaoMainMs * invN, m_sumVbaoDenoiseMs * invN, m_sumContactShadowsMs * invN,
        m_sumRestirGiMs * invN, m_sumRestirReflMs * invN, m_sumDeferredLightMs * invN);
    std::fprintf(stdout, "  Geometry Total: %.4f ms\n", geomTotalMs);
    std::fprintf(stdout, "  Sky:            %.4f ms\n", skyMs);
    std::fprintf(stdout, "  AlphaBlend:     %.4f ms\n", alphaBlendMs);
    std::fprintf(stdout, "  TAA:            %.4f ms\n", taaMs);
    std::fprintf(stdout, "  AutoExposure:   %.4f ms\n", autoExposureMs);
    std::fprintf(stdout, "  Bloom:          %.4f ms\n", bloomMs);
    std::fprintf(stdout, "  Tonemap:        %.4f ms\n", tonemapMs);
    std::fprintf(stdout, "  PostProc Total: %.4f ms\n", postTotalMs);
    std::fprintf(stdout, "  Overlay:        %.4f ms\n", overlayMs);
    std::fprintf(stdout, "  Copy/EndFrame:  %.4f ms\n", copyEndFrameMs);
    std::fprintf(stdout, "  Pass Sum:       %.4f ms\n", passSumMs);
    std::fprintf(stdout, "=== END PERF REPORT ===\n");
    std::fflush(stdout);
}
