#pragma once

#include "GpuProfiler.hpp"

#include <cstdint>
#include <string_view>
#include <vector>

struct PerfSceneSummary {
    std::string_view pathName;
    std::string_view adapterName;
    std::string_view sceneName;
    uint32_t width = 0;
    uint32_t height = 0;
    bool vsyncEnabled = false;
    bool cullingEnabled = true;
    bool hzbEnabled = true;
    bool swRasterEnabled = true;
    bool shadowsEnabled = true;
    bool bloomEnabled = true;
    bool autoExposureEnabled = true;
    float errorThresholdPx = 1.0f;
    uint64_t sourceTriangles = 0;
    uint32_t instanceCount = 0;
    uint64_t visibleTriangles = 0;
    uint32_t visibleClusters = 0;
    uint32_t hwClusters = 0;
    uint32_t swClusters = 0;
    uint32_t maskClusters = 0;
    uint32_t blendClusters = 0;
    uint32_t culledFrustumCone = 0;
    uint32_t culledHzb = 0;
    bool eternaShadowStatsValid = false;
    uint32_t eternaShadowRequestedPages = 0;
    uint32_t eternaShadowCachedHits = 0;
    uint32_t eternaShadowDirtyPages = 0;
    uint32_t eternaShadowSunDirtyPages = 0;
    uint32_t eternaShadowOpaqueClusters = 0;
    uint32_t eternaShadowMaskClusters = 0;
    uint32_t localLightCount = 0;
    uint32_t localShadowLights = 0;
    uint32_t localShadowViews = 0;
    uint32_t localViews1024 = 0;
    uint32_t localViews512 = 0;
    uint32_t localViews256 = 0;
    uint32_t localViews128 = 0;
    uint32_t localShadowRequestedPages = 0;
    uint32_t localShadowCachedHits = 0;
    uint32_t localShadowDirtyPages = 0;
    uint32_t localShadowAllocFails = 0;
    uint32_t localShadowOpaqueClusters = 0;
    uint32_t localShadowMaskClusters = 0;
};

// Accumulates per-frame GPU and CPU timings after a warmup period and prints
// a full millisecond breakdown for performance comparisons.
class PerfBenchmark final {
public:
    void Configure(bool enabled, uint32_t warmupFrames) noexcept;
    void RecordFrame(const GpuFrameTimings& gpuTimings, float cpuFrameMs);
    void PrintReport(const PerfSceneSummary& summary) const;

    [[nodiscard]] bool IsEnabled() const noexcept { return m_enabled; }
    [[nodiscard]] uint32_t GetSampleCount() const noexcept { return static_cast<uint32_t>(m_frameMs.size()); }

private:
    bool m_enabled = false;
    uint32_t m_warmupFrames = 10;
    uint32_t m_seenFrames = 0;

    std::vector<double> m_frameMs;
    std::vector<double> m_cpuMs;

    double m_sumLutMs = 0.0;
    double m_sumClearVisMs = 0.0;
    double m_sumCullMs = 0.0;
    double m_sumRadixSortMs = 0.0;
    double m_sumVisRasterMs = 0.0;
    double m_sumHzbMs = 0.0;
    double m_sumSwDsvMs = 0.0;
    double m_sumLocalLightCullMs = 0.0;
    double m_sumEternaShadowOnlyMs = 0.0;
    double m_sumEternaShadowMs = 0.0;
    double m_sumVisGbufferMs = 0.0;
    double m_sumSunShadowMaskMs = 0.0;
    double m_sumVbaoMainMs = 0.0;
    double m_sumVbaoDenoiseMs = 0.0;
    double m_sumContactShadowsMs = 0.0;
    double m_sumRestirGiMs = 0.0;
    double m_sumRestirReflMs = 0.0;
    double m_sumDeferredLightMs = 0.0;
    double m_sumVisShadeMs = 0.0;
    double m_sumMeshletsMs = 0.0;
    double m_sumSkyMs = 0.0;
    double m_sumAlphaBlendMs = 0.0;
    double m_sumTaaMs = 0.0;
    double m_sumAutoExposureMs = 0.0;
    double m_sumBloomMs = 0.0;
    double m_sumTonemapMs = 0.0;
    double m_sumPostProcessMs = 0.0;
    double m_sumOverlayMs = 0.0;
    double m_sumCopyEndFrameMs = 0.0;
};
