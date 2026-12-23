#include "hdr_common.hlsli"

cbuffer RootConstants : register(b0) {
    uint  hdrSrvIndex;
    uint  histogramUavIndex;
    uint  exposureUavIndex;
    uint  width;
    uint  height;
    float minLogLum;
    float invLogLumRange;
    float minEv100;
    float maxEv100;
    float deltaSeconds;
    float adaptSpeedUp;
    float adaptSpeedDown;
    float exposureCompensationEv;
    float baseEv100;
    uint  flags;
    float keyValue;
};

groupshared uint s_hist[kHdrHistogramBins];
groupshared uint s_bins[kHdrHistogramBins];
groupshared uint s_waveTotals[16];
groupshared float s_waveLogSum[16];
groupshared float s_waveKept[16];

[numthreads(256, 1, 1)]
void HistogramClearCS(uint3 dtid : SV_DispatchThreadID) {
    RWStructuredBuffer<uint> hist = ResourceDescriptorHeap[histogramUavIndex];
    hist[dtid.x] = 0u;
}

[numthreads(16, 16, 1)]
void ExposureHistogramCS(uint3 dtid : SV_DispatchThreadID, uint gidx : SV_GroupIndex) {
    s_hist[gidx] = 0u;
    GroupMemoryBarrierWithGroupSync();

    Texture2D<float4> hdrTex = ResourceDescriptorHeap[hdrSrvIndex];
    const float minLuma = exp2(minLogLum);
    const float2 invRes = 1.0f / float2(width, height);

    [unroll]
    for (uint dy = 0u; dy < 2u; ++dy) {
        [unroll]
        for (uint dx = 0u; dx < 2u; ++dx) {
            const uint2 px = dtid.xy * 2u + uint2(dx, dy);
            const bool inBounds = (px.x < width && px.y < height);
            uint bin = 0u;
            uint weight = 0u;
            if (inBounds) {
                const float3 rgb = hdrTex.Load(int3(px, 0)).rgb;
                const bool valid = all(isfinite(rgb));
                const float luma = valid ? Rec709Luminance(max(rgb, 0.0f)) : 0.0f;

                if (luma >= minLuma) {
                    const float norm = saturate((log2(luma) - minLogLum) * invLogLumRange);
                    bin = clamp(uint(norm * 254.0f + 1.0f), 1u, 255u);
                }

                // Center-weighted metering gives the central view area 2x weight.
                const float2 uv = (float2(px) + 0.5f) * invRes;
                const float2 d = uv - 0.5f;
                weight = (dot(d, d) < 0.16f) ? 2u : 1u;
            }

            if (WaveActiveAllTrue(inBounds) && WaveActiveAllEqual(bin)) {
                const uint wSum = WaveActiveSum(weight);
                if (WaveIsFirstLane()) {
                    InterlockedAdd(s_hist[bin], wSum);
                }
            } else if (inBounds) {
                InterlockedAdd(s_hist[bin], weight);
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();

    if (s_hist[gidx] > 0u) {
        RWStructuredBuffer<uint> globalHist = ResourceDescriptorHeap[histogramUavIndex];
        InterlockedAdd(globalHist[gidx], s_hist[gidx]);
    }
}

[numthreads(256, 1, 1)]
void ExposureAdaptCS(uint gidx : SV_GroupIndex) {
    RWStructuredBuffer<uint> globalHist = ResourceDescriptorHeap[histogramUavIndex];
    const uint binVal = (gidx == 0u) ? 0u : globalHist[gidx];
    s_bins[gidx] = binVal;
    // Clear histogram in-place for the next frame (eliminates separate HistogramClearCS dispatch + barrier).
    globalHist[gidx] = 0u;

    const uint laneCount = WaveGetLaneCount();
    const uint waveIdx = gidx / laneCount;
    const uint numWaves = kHdrHistogramBins / laneCount;

    const uint waveSum = WaveActiveSum(binVal);
    const uint lanePrefix = WavePrefixSum(binVal);
    if (WaveIsFirstLane()) {
        s_waveTotals[waveIdx] = waveSum;
    }
    GroupMemoryBarrierWithGroupSync();

    uint waveBase = 0u;
    uint totalWeight = 0u;
    for (uint w = 0u; w < numWaves; ++w) {
        const uint wt = s_waveTotals[w];
        if (w < waveIdx) {
            waveBase += wt;
        }
        totalWeight += wt;
    }

    const float logLumRange = 1.0f / max(invLogLumRange, 1e-6f);
    const float lowCount = float(totalWeight) * kHdrLowPercentile;
    const float highCount = float(totalWeight) * kHdrHighPercentile;

    const float binWeight = float(binVal);
    const float binStart = float(waveBase + lanePrefix);
    const float binEnd = binStart + binWeight;
    const float overlap = max(0.0f, min(binEnd, highCount) - max(binStart, lowCount));
    const float binLogLum = (gidx > 0u) ? (((float(gidx) - 1.0f) / 254.0f) * logLumRange + minLogLum) : 0.0f;

    const float myWeightedLog = binLogLum * overlap;
    const float waveWeightedLog = WaveActiveSum(myWeightedLog);
    const float waveKept = WaveActiveSum(overlap);
    if (WaveIsFirstLane()) {
        s_waveLogSum[waveIdx] = waveWeightedLog;
        s_waveKept[waveIdx] = waveKept;
    }
    GroupMemoryBarrierWithGroupSync();

    if (gidx != 0u) {
        return;
    }

    float weightedLogSum = 0.0f;
    float keptWeight = 0.0f;
    for (uint w = 0u; w < numWaves; ++w) {
        weightedLogSum += s_waveLogSum[w];
        keptWeight += s_waveKept[w];
    }

    const float targetLum = (keptWeight > 0.0f) ? exp2(weightedLogSum / keptWeight) : keyValue;

    RWStructuredBuffer<GpuExposureState> exposureBuf = ResourceDescriptorHeap[exposureUavIndex];
    const GpuExposureState prevState = exposureBuf[0];

    const bool snapInstant = ((flags & kAutoExposureFlagSnapInstant) != 0u) || (prevState.initialized == 0u);
    float adaptedLum = targetLum;
    if (!snapInstant) {
        const float prevLum = clamp(prevState.adaptedLuminance, 1e-4f, 65000.0f);
        const float speed = (targetLum > prevLum) ? adaptSpeedUp : adaptSpeedDown;
        const float alpha = saturate(1.0f - exp(-max(deltaSeconds, 0.0f) * speed));
        adaptedLum = exp2(lerp(log2(prevLum), log2(max(targetLum, 1e-4f)), alpha));
    }

    const float biasMult = exp2(exposureCompensationEv);
    const bool autoEnabled = (flags & kAutoExposureFlagEnabled) != 0u;
    const float loEv = min(minEv100, maxEv100);
    const float hiEv = max(minEv100, maxEv100);
    const float rawAutoMult = keyValue / max(adaptedLum, 1e-4f);
    const float rawEv100 = baseEv100 - log2(max(rawAutoMult, 1e-6f));
    const float clampedEv100 = clamp(rawEv100, loEv, hiEv);
    const float autoMult = exp2(baseEv100 - clampedEv100);
    const float finalMult = autoEnabled ? (autoMult * biasMult) : biasMult;
    const float effectiveEv100 = baseEv100 - log2(max(finalMult, 1e-6f));

    GpuExposureState nextState;
    nextState.adaptedLuminance = adaptedLum;
    nextState.exposureMultiplier = finalMult;
    nextState.targetLuminance = targetLum;
    nextState.initialized = 1u;
    nextState.effectiveEv100 = effectiveEv100;
    nextState.validPixelWeight = totalWeight;
    nextState.reserved0 = 0u;
    nextState.reserved1 = 0u;
    exposureBuf[0] = nextState;
}
