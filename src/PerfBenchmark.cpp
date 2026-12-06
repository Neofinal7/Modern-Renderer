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
    m_sumCullMs = 0.0;
    m_sumVisRasterMs = 0.0;
    m_sumHzbMs = 0.0;
    m_sumVisShadeMs = 0.0;
    m_sumMeshletsMs = 0.0;
    m_sumSkyMs = 0.0;
    m_sumAlphaBlendMs = 0.0;
    m_sumPostProcessMs = 0.0;
    m_sumOverlayMs = 0.0;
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
    m_sumCullMs += gpuTimings.cullMs;
    m_sumVisRasterMs += gpuTimings.visRasterMs;
    m_sumHzbMs += gpuTimings.hzbMs;
    m_sumVisShadeMs += gpuTimings.visShadeMs;
    m_sumMeshletsMs += gpuTimings.meshletsMs;
    m_sumSkyMs += gpuTimings.skyMs;
    m_sumAlphaBlendMs += gpuTimings.alphaBlendMs;
    m_sumPostProcessMs += gpuTimings.postProcessMs;
    m_sumOverlayMs += gpuTimings.overlayMs;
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
    std::fprintf(stdout, "Settings: Cull=%s | HZB=%s | SW=%s | Err<=%.2fpx | Warmup=%u | Samples=%zu\n",
        summary.cullingEnabled ? "On" : "Off",
        summary.hzbEnabled ? "On" : "Off",
        summary.swRasterEnabled ? "On" : "Off",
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

    std::fprintf(stdout, "GPU Frame (ms): avg=%.4f  min=%.4f  p95=%.4f  max=%.4f  (%.1f GPU FPS)\n",
        gpuStats.avg, gpuStats.min, gpuStats.p95, gpuStats.max, gpuFps);
    std::fprintf(stdout, "CPU Frame (ms): avg=%.4f  min=%.4f  p95=%.4f  max=%.4f  (%.1f CPU FPS)\n",
        cpuStats.avg, cpuStats.min, cpuStats.p95, cpuStats.max, cpuFps);
    std::fprintf(stdout, "GPU Pass Breakdown (avg ms):\n");
    std::fprintf(stdout, "  LUT:            %.4f ms\n", m_sumLutMs * invN);
    std::fprintf(stdout, "  Cull (2-Phase): %.4f ms\n", m_sumCullMs * invN);
    std::fprintf(stdout, "  VisRaster:      %.4f ms\n", m_sumVisRasterMs * invN);
    std::fprintf(stdout, "  HZB Build:      %.4f ms\n", m_sumHzbMs * invN);
    std::fprintf(stdout, "  Opaque/Shade:   %.4f ms\n", m_sumVisShadeMs * invN);
    std::fprintf(stdout, "  Geometry Total: %.4f ms\n", m_sumMeshletsMs * invN);
    std::fprintf(stdout, "  Sky:            %.4f ms\n", m_sumSkyMs * invN);
    std::fprintf(stdout, "  AlphaBlend:     %.4f ms\n", m_sumAlphaBlendMs * invN);
    std::fprintf(stdout, "  Tonemap:        %.4f ms\n", m_sumPostProcessMs * invN);
    std::fprintf(stdout, "  Overlay:        %.4f ms\n", m_sumOverlayMs * invN);
    std::fprintf(stdout, "=== END PERF REPORT ===\n");
    std::fflush(stdout);
}
