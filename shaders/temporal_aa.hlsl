cbuffer TaaRootConstants : register(b0) {
    uint  cbvIndex;
    uint  currHdrSrvIndex;
    uint  depthSrvIndex;
    uint  prevHistorySrvIndex;
    uint  currHistoryUavIndex;
    uint  outputHdrUavIndex;
    uint  linearClampSamplerIndex;
    uint  pointClampSamplerIndex;
    uint  width;
    uint  height;
    uint  flags;          // bit 0: historyValid, bit 1: sharpenEnabled
    float sharpenStrength;
    float feedbackMin;
    float feedbackMax;
    float varianceGamma;
    float preExposureRatio; // currPreExposure / prevPreExposure
};

struct TemporalAAConstants {
    row_major float4x4 invViewProj;      // Unjittered current invViewProj
    row_major float4x4 prevViewProj;     // Unjittered previous viewProj
    float2             jitterUv;         // Current jitter in UV space (pixels / resolution)
    float2             invResolution;
    float2             resolution;
    float              preExposure;
    float              pad;
};

static const uint  TAA_FLAG_HISTORY_VALID  = 1u << 0u;
static const uint  TAA_FLAG_SHARPEN_ENABLE = 1u << 1u;
static const uint  TAA_DEBUG_VIEW_SHIFT    = 8u;
static const uint  TAA_DEBUG_VIEW_MASK     = 0xFFu;
static const uint  TAA_DEBUG_NONE          = 0u;
static const uint  TAA_DEBUG_VELOCITY      = 1u;
static const uint  TAA_DEBUG_HISTORY_CLIP  = 2u;
static const uint  TAA_DEBUG_BLEND_ALPHA   = 3u;
static const float kFp16SafeMax            = 65000.0f;
static const float kInvFp16SafeMax         = 1.0f / kFp16SafeMax;
static const float kMaxCompressed          = 1.0f - kInvFp16SafeMax;

uint GetDebugViewMode(uint packedFlags) {
    return (packedFlags >> TAA_DEBUG_VIEW_SHIFT) & TAA_DEBUG_VIEW_MASK;
}

float3 VisualizeVelocity(float2 velPx) {
    const float mag = length(velPx);
    if (mag < 1e-4f) {
        return 0.0f;
    }
    const float2 dir = velPx * rcp(mag);
    const float scaled = mag * rcp(1.0f + mag * 0.25f);
    const float vis = saturate(scaled * 0.5f);
    return float3(
        saturate(dir.x * 0.5f + 0.5f) * vis,
        saturate(dir.y * 0.5f + 0.5f) * vis,
        vis * 0.25f);
}

float3 VisualizeHistoryClip(float clipAmount) {
    const float t = saturate(clipAmount);
    const float3 c0 = float3(0.01f, 0.03f, 0.08f);
    const float3 c1 = float3(0.00f, 0.55f, 0.65f);
    const float3 c2 = float3(0.95f, 0.85f, 0.10f);
    const float3 c3 = float3(1.00f, 0.10f, 0.05f);
    if (t < 0.33f) return lerp(c0, c1, t * 3.0f);
    if (t < 0.66f) return lerp(c1, c2, (t - 0.33f) * 3.0f);
    return lerp(c2, c3, (t - 0.66f) * 3.0f);
}

float3 VisualizeBlendAlpha(float alpha) {
    const float t = saturate(alpha);
    const float g = saturate(t * 2.0f);
    const float3 base = float3(g, g, g);
    const float magentaMask = smoothstep(0.45f, 0.90f, t);
    return lerp(base, float3(1.0f, 0.25f, 0.85f), magentaMask);
}

float Max3(float3 c) {
    return max(c.r, max(c.g, c.b));
}

float Luma(float3 c) {
    return max(0.0f, dot(c, float3(0.2126f, 0.7152f, 0.0722f)));
}

float3 RgbToYCoCg(float3 c) {
    const float y  = dot(c, float3( 0.25f, 0.50f,  0.25f));
    const float co = dot(c, float3( 0.50f, 0.00f, -0.50f));
    const float cg = dot(c, float3(-0.25f, 0.50f, -0.25f));
    return float3(y, co, cg);
}

float3 YCoCgToRgb(float3 c) {
    const float t = c.x - c.z;
    return float3(t + c.y, c.x + c.z, t - c.y);
}

// Karis/Reinhard tone-weighted compression using Max3 so even highly saturated HDR
// emissives stay strictly bounded in [0, 1) and never blow up during inverse mapping.
float3 CompressHdr(float3 c) {
    const float m = Max3(c);
    return c * rcp(1.0f + m);
}

float3 DecompressHdr(float3 c) {
    const float3 clamped = clamp(c, 0.0f, kMaxCompressed);
    const float m = Max3(clamped);
    return min(clamped * rcp(max(1.0f - m, kInvFp16SafeMax)), kFp16SafeMax);
}

// 5-tap optimized Catmull-Rom filter (Filmic SMAA / Jorge Jimenez / Unreal).
// Preserves sharpness across repeated temporal reprojection unlike plain bilinear.
float3 SampleHistoryCatmullRom(
    Texture2D<float4> tex,
    SamplerState linearClamp,
    float2 uv,
    float2 texSize,
    float2 invTexSize)
{
    const float2 samplePos = uv * texSize;
    const float2 texPos1 = floor(samplePos - 0.5f) + 0.5f;
    const float2 f = samplePos - texPos1;

    const float2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f));
    const float2 w1 = 1.0f + f * f * (-2.5f + 1.5f * f);
    const float2 w2 = f * (0.5f + f * (2.0f - 1.5f * f));
    const float2 w3 = f * f * (-0.5f + 0.5f * f);

    const float2 w12 = w1 + w2;
    const float2 offset12 = w2 / max(w12, 1e-5f);

    const float2 uvMin = 0.5f * invTexSize;
    const float2 uvMax = 1.0f - uvMin;
    const float2 texPos0  = clamp((texPos1 - 1.0f) * invTexSize, uvMin, uvMax);
    const float2 texPos3  = clamp((texPos1 + 2.0f) * invTexSize, uvMin, uvMax);
    const float2 texPos12 = clamp((texPos1 + offset12) * invTexSize, uvMin, uvMax);

    float3 result = 0.0f;
    result += tex.SampleLevel(linearClamp, float2(texPos12.x, texPos0.y),  0.0f).rgb * (w12.x * w0.y);
    result += tex.SampleLevel(linearClamp, float2(texPos0.x,  texPos12.y), 0.0f).rgb * (w0.x  * w12.y);
    result += tex.SampleLevel(linearClamp, float2(texPos12.x, texPos12.y), 0.0f).rgb * (w12.x * w12.y);
    result += tex.SampleLevel(linearClamp, float2(texPos3.x,  texPos12.y), 0.0f).rgb * (w3.x  * w12.y);
    result += tex.SampleLevel(linearClamp, float2(texPos12.x, texPos3.y),  0.0f).rgb * (w12.x * w3.y);

    // Suppress negative Catmull-Rom lobes and NaN/Inf edge values.
    return clamp(result, 0.0f, kFp16SafeMax);
}

// Clips `history` toward the AABB center in YCoCg space (anti-ghosting ray-box clip).
float3 ClipToAabb(float3 aabbMin, float3 aabbMax, float3 history, out float clipAmount) {
    const float3 center = 0.5f * (aabbMax + aabbMin);
    const float3 extents = max(0.5f * (aabbMax - aabbMin), 1e-5f);
    const float3 offset = history - center;
    const float3 unit = abs(offset / extents);
    const float maxUnit = max(unit.x, max(unit.y, unit.z));
    if (maxUnit > 1.0f) {
        clipAmount = saturate(1.0f - rcp(maxUnit));
        return center + offset * rcp(maxUnit);
    }
    clipAmount = 0.0f;
    return history;
}

float2 ComputeCameraVelocityUv(
    ConstantBuffer<TemporalAAConstants> tc,
    float2 jitteredUv,
    float depth)
{
    // Depth buffer was rasterized with Camera::GetJitteredProjectionMatrix:
    //   proj.r[2] = (+2*jx/w, -2*jy/h, 0, 1)
    //   => uv_jittered = uv_unjittered + jitterUv
    // Remove jitterUv before unprojecting with the UNJITTERED invViewProj.
    const float2 unjitteredUv = jitteredUv - tc.jitterUv;
    const float2 ndc = float2(unjitteredUv.x * 2.0f - 1.0f, 1.0f - unjitteredUv.y * 2.0f);

    float4 prevClip;
    if (depth <= 1e-6f) {
        // Infinite Reverse-Z far plane (sky): reproject ray direction only (rotation, no translation).
        const float4 farH = mul(float4(ndc, 0.0f, 1.0f), tc.invViewProj);
        const float3 rayDir = normalize(farH.xyz);
        prevClip = mul(float4(rayDir, 0.0f), tc.prevViewProj);
    } else {
        const float4 worldH = mul(float4(ndc, depth, 1.0f), tc.invViewProj);
        const float invW = rcp(max(abs(worldH.w), 1e-6f)) * (worldH.w >= 0.0f ? 1.0f : -1.0f);
        const float3 worldPos = worldH.xyz * invW;
        prevClip = mul(float4(worldPos, 1.0f), tc.prevViewProj);
    }

    if (prevClip.w <= 1e-6f) {
        return float2(10.0f, 10.0f); // Force off-screen / disocclusion reset
    }
    const float2 prevNdc = prevClip.xy * rcp(prevClip.w);
    const float2 prevUv = float2(prevNdc.x * 0.5f + 0.5f, 0.5f - prevNdc.y * 0.5f);
    return unjitteredUv - prevUv;
}

// -----------------------------------------------------------------------------
// Pass 1: Temporal AA Resolve -> unsharpened linear HDR history buffer
// -----------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void TaaResolveCS(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= width || dtid.y >= height) {
        return;
    }

    ConstantBuffer<TemporalAAConstants> tc = ResourceDescriptorHeap[cbvIndex];
    Texture2D<float4> currHdrTex = ResourceDescriptorHeap[currHdrSrvIndex];
    RWTexture2D<float4> historyOut = ResourceDescriptorHeap[currHistoryUavIndex];

    const uint debugViewMode = GetDebugViewMode(flags);
    const int2 px = int2(dtid.xy);
    const int2 maxPx = int2(int(width) - 1, int(height) - 1);
    const float3 currRaw = clamp(currHdrTex.Load(int3(px, 0)).rgb, 0.0f, kFp16SafeMax);

    if ((flags & TAA_FLAG_HISTORY_VALID) == 0u) {
        historyOut[px] = float4(currRaw, 1.0f);
        if (debugViewMode != TAA_DEBUG_NONE) {
            RWTexture2D<float4> debugOut = ResourceDescriptorHeap[outputHdrUavIndex];
            if (debugViewMode == TAA_DEBUG_BLEND_ALPHA) {
                debugOut[px] = float4(VisualizeBlendAlpha(1.0f), 1.0f);
            } else if (debugViewMode == TAA_DEBUG_HISTORY_CLIP) {
                debugOut[px] = float4(VisualizeHistoryClip(0.0f), 1.0f);
            } else {
                debugOut[px] = float4(0.0f, 0.0f, 0.0f, 1.0f);
            }
        }
        return;
    }

    Texture2D<float> depthTex = ResourceDescriptorHeap[depthSrvIndex];
    Texture2D<float4> prevHistoryTex = ResourceDescriptorHeap[prevHistorySrvIndex];
    SamplerState linearClamp = SamplerDescriptorHeap[linearClampSamplerIndex];

    // 1. Seed closest-depth, 3x3 box, and 5-tap cross stats with the center pixel.
    const float centerDepth = depthTex.Load(int3(px, 0));
    float closestDepth = centerDepth;
    int2 closestPx = px;

    const float3 centerComp = CompressHdr(currRaw);
    const float3 centerYCoCg = RgbToYCoCg(centerComp);
    float3 m1 = centerYCoCg;
    float3 m2 = centerYCoCg * centerYCoCg;
    float3 nMin = centerYCoCg;
    float3 nMax = centerYCoCg;
    float3 crossMin = centerYCoCg;
    float3 crossMax = centerYCoCg;
    float3 centerWeighted = centerComp * 2.0f;
    float weightSum = 2.0f;

    [unroll]
    for (int oy = -1; oy <= 1; ++oy) {
        [unroll]
        for (int ox = -1; ox <= 1; ++ox) {
            if (ox == 0 && oy == 0) {
                continue;
            }
            const int2 sPx = clamp(px + int2(ox, oy), int2(0, 0), maxPx);
            const float d = depthTex.Load(int3(sPx, 0));
            if (d > closestDepth) {
                closestDepth = d;
                closestPx = sPx;
            }

            const float3 rgb = clamp(currHdrTex.Load(int3(sPx, 0)).rgb, 0.0f, kFp16SafeMax);
            const float3 comp = CompressHdr(rgb);
            const float3 ycocg = RgbToYCoCg(comp);

            m1 += ycocg;
            m2 += ycocg * ycocg;
            nMin = min(nMin, ycocg);
            nMax = max(nMax, ycocg);

            const bool isCross = (ox == 0 || oy == 0);
            if (isCross) {
                crossMin = min(crossMin, ycocg);
                crossMax = max(crossMax, ycocg);
            }

            const float w = isCross ? 1.0f : 0.5f;
            centerWeighted += comp * w;
            weightSum += w;
        }
    }

    // 2. Reproject using closest-depth pixel's UV (unjittered inside ComputeCameraVelocityUv).
    const float2 uv = (float2(px) + 0.5f) * tc.invResolution;
    const float2 closestUv = (float2(closestPx) + 0.5f) * tc.invResolution;
    const float2 velocityUv = ComputeCameraVelocityUv(tc, closestUv, closestDepth);
    // Use unjittered UV so prevUv is strictly in unjittered history space (no jitter leak while walking).
    const float2 unjitteredUv = uv - tc.jitterUv;
    const float2 prevUv = unjitteredUv - velocityUv;

    if (any(prevUv < 0.0f) || any(prevUv > 1.0f)) {
        historyOut[px] = float4(currRaw, 1.0f);
        if (debugViewMode != TAA_DEBUG_NONE) {
            RWTexture2D<float4> debugOut = ResourceDescriptorHeap[outputHdrUavIndex];
            if (debugViewMode == TAA_DEBUG_VELOCITY) {
                debugOut[px] = float4(VisualizeVelocity(velocityUv * tc.resolution), 1.0f);
            } else if (debugViewMode == TAA_DEBUG_HISTORY_CLIP) {
                debugOut[px] = float4(VisualizeHistoryClip(1.0f), 1.0f);
            } else {
                debugOut[px] = float4(VisualizeBlendAlpha(1.0f), 1.0f);
            }
        }
        return;
    }

    const float2 velPx = velocityUv * tc.resolution;
    const float motionPx = length(velPx);
    // Separate truly stationary pixels (for thin-object supersampling) from moving pixels
    // (tight anti-ghosting box) so walking never leaves trailing duplicates.
    const float motionFactor = saturate((motionPx - 0.12f) * 0.65f);
    const float stationaryMask = 1.0f - saturate((motionPx - 0.05f) * 4.0f);

    // 3. Dual-neighborhood variance box in compressed YCoCg:
    //    - In motion: tighten strictly to variance box + 5-tap cross bounds to kill ghosting.
    //    - Stationary: relax toward the full 3x3 [nMin, nMax] with a tiny hysteresis pad so
    //      1-px thin objects integrate all 16 Halton jitter phases instead of strobing.
    const float3 mean = m1 * (1.0f / 9.0f);
    const float3 variance = max(m2 * (1.0f / 9.0f) - mean * mean, 0.0f);
    const float3 stdDev = sqrt(variance);
    const float adaptiveGamma = lerp(varianceGamma * 1.40f, 0.90f, motionFactor);

    const float3 varMin = max(nMin, mean - adaptiveGamma * stdDev);
    const float3 varMax = min(nMax, mean + adaptiveGamma * stdDev);

    const float stationaryRelax = stationaryMask * stationaryMask;
    const float3 motionBoxMin = max(varMin, lerp(varMin, crossMin, 0.50f));
    const float3 motionBoxMax = min(varMax, lerp(varMax, crossMax, 0.50f));
    const float3 hystPad = float3(0.0015f, 0.0008f, 0.0008f) * stationaryRelax;
    const float3 clipMin = lerp(motionBoxMin, nMin, stationaryRelax * 0.85f) - hystPad;
    const float3 clipMax = lerp(motionBoxMax, nMax, stationaryRelax * 0.85f) + hystPad;

    // 4. Sample history: single exact Load when stationary (zero filter blur),
    //    5-tap Catmull-Rom when moving.
    float3 historyRgb;
    if (motionPx < 0.05f) {
        historyRgb = clamp(prevHistoryTex.Load(int3(px, 0)).rgb, 0.0f, kFp16SafeMax);
    } else {
        historyRgb = SampleHistoryCatmullRom(
            prevHistoryTex, linearClamp, prevUv, tc.resolution, tc.invResolution);
    }
    historyRgb = clamp(historyRgb * preExposureRatio, 0.0f, kFp16SafeMax);

    const float3 historyComp = CompressHdr(historyRgb);
    const float3 historyYCoCg = RgbToYCoCg(historyComp);
    float clipAmount = 0.0f;
    const float3 historyClippedYCoCg = ClipToAabb(clipMin, clipMax, historyYCoCg, clipAmount);
    const float3 historyClippedComp = clamp(YCoCgToRgb(historyClippedYCoCg), 0.0f, kMaxCompressed);

    // 5. Anti-flicker when stationary, aggressive anti-ghosting when moving:
    const float currLumaC = max(centerYCoCg.x, 0.0f);
    const float histLumaC = max(historyClippedYCoCg.x, 0.0f);
    const float lumaDiff = abs(currLumaC - histLumaC);
    const float unbiasedDiff = saturate(lumaDiff * rcp(max(max(currLumaC, histLumaC), 1e-4f)));
    const float antiFlicker = (1.0f - unbiasedDiff) * (1.0f - unbiasedDiff);

    const float stationaryAlpha = lerp(feedbackMin * 0.5f, feedbackMin, antiFlicker);
    // In motion, ramp alpha quickly so disoccluded/moving silhouettes clear in 1-2 frames.
    const float motionBaseAlpha = lerp(feedbackMin, 0.25f, motionFactor);
    const float clipResetAlpha = saturate(clipAmount * 1.15f);
    const float movingAlpha = max(motionBaseAlpha, lerp(motionBaseAlpha, max(feedbackMax, 0.85f), clipResetAlpha));
    const float blendAlpha = saturate(lerp(stationaryAlpha, movingAlpha, motionFactor));

    const float3 filteredCurrComp = centerWeighted * rcp(weightSum);
    const float3 currComp = lerp(centerComp, filteredCurrComp, motionFactor);
    const float3 resolvedComp = lerp(historyClippedComp, currComp, blendAlpha);
    const float3 resolvedHdr = DecompressHdr(resolvedComp);

    historyOut[px] = float4(resolvedHdr, 1.0f);

    if (debugViewMode != TAA_DEBUG_NONE) {
        RWTexture2D<float4> debugOut = ResourceDescriptorHeap[outputHdrUavIndex];
        if (debugViewMode == TAA_DEBUG_VELOCITY) {
            debugOut[px] = float4(VisualizeVelocity(velPx), 1.0f);
        } else if (debugViewMode == TAA_DEBUG_HISTORY_CLIP) {
            debugOut[px] = float4(VisualizeHistoryClip(clipAmount), 1.0f);
        } else if (debugViewMode == TAA_DEBUG_BLEND_ALPHA) {
            debugOut[px] = float4(VisualizeBlendAlpha(blendAlpha), 1.0f);
        }
    }
}

// -----------------------------------------------------------------------------
// Pass 2: Contrast-Adaptive Sharpen (CAS-inspired) from history -> output HDR
// Kept separate from history accumulation to avoid runaway ringing feedback.
// Computes scalar weight in compressed luma space and filters linear HDR directly
// clamped to [minCross, maxCross], so bright highlights never blow up or ring.
// -----------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void TaaSharpenCS(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= width || dtid.y >= height) {
        return;
    }

    Texture2D<float4> srcTex = ResourceDescriptorHeap[prevHistorySrvIndex];
    RWTexture2D<float4> dstTex = ResourceDescriptorHeap[outputHdrUavIndex];

    const int2 px = int2(dtid.xy);
    const float3 c = clamp(srcTex.Load(int3(px, 0)).rgb, 0.0f, kFp16SafeMax);

    // Bypass sharpening for AA debug views (srcTex is already the debug visualization target).
    if (GetDebugViewMode(flags) != TAA_DEBUG_NONE ||
        (flags & TAA_FLAG_SHARPEN_ENABLE) == 0u ||
        sharpenStrength <= 1e-4f) {
        dstTex[px] = float4(c, 1.0f);
        return;
    }

    const int2 maxPx = int2(int(width) - 1, int(height) - 1);
    const float3 n = clamp(srcTex.Load(int3(clamp(px + int2( 0, -1), int2(0, 0), maxPx), 0)).rgb, 0.0f, kFp16SafeMax);
    const float3 s = clamp(srcTex.Load(int3(clamp(px + int2( 0,  1), int2(0, 0), maxPx), 0)).rgb, 0.0f, kFp16SafeMax);
    const float3 w = clamp(srcTex.Load(int3(clamp(px + int2(-1,  0), int2(0, 0), maxPx), 0)).rgb, 0.0f, kFp16SafeMax);
    const float3 e = clamp(srcTex.Load(int3(clamp(px + int2( 1,  0), int2(0, 0), maxPx), 0)).rgb, 0.0f, kFp16SafeMax);

    // Scalar CAS weight computed from Reinhard-compressed luma (strictly in [0, 1)).
    const float lc = Luma(c); const float tc = lc * rcp(1.0f + lc);
    const float ln = Luma(n); const float tn = ln * rcp(1.0f + ln);
    const float ls = Luma(s); const float ts = ls * rcp(1.0f + ls);
    const float lw = Luma(w); const float tw = lw * rcp(1.0f + lw);
    const float le = Luma(e); const float te = le * rcp(1.0f + le);

    const float minT = min(tc, min(min(tn, ts), min(tw, te)));
    const float maxT = max(tc, max(max(tn, ts), max(tw, te)));

    const float peak = -rcp(lerp(8.0f, 5.0f, saturate(sharpenStrength)));
    const float amp = saturate(min(minT, 2.0f - maxT) * rcp(max(maxT, 1e-4f)));
    // Attenuate sharpening on extreme 1-px high-contrast edges (ironwork, cutouts, specular rims)
    // so CAS never re-amplifies subpixel temporal shimmer.
    const float edgeDamp = 1.0f - 0.65f * smoothstep(0.25f, 0.75f, maxT - minT);
    const float weight = sqrt(amp) * peak * edgeDamp;

    const float3 minHdr = min(c, min(min(n, s), min(w, e)));
    const float3 maxHdr = max(c, max(max(n, s), max(w, e)));

    const float3 sharpHdr = clamp(
        (c + (n + s + w + e) * weight) * rcp(max(1.0f + 4.0f * weight, 1e-4f)),
        minHdr,
        maxHdr);

    dstTex[px] = float4(sharpHdr, 1.0f);
}
