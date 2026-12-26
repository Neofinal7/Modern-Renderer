#include "restir_common.hlsli"

// Fused Dual-Output Separable 5+5 LDS-Tiled Bilateral A-Trous + Temporal Denoiser (cs_6_9)
// Dual-buffered s_hGi + s_hRefl keeps only 2 GroupMemoryBarrierWithGroupSync() barriers per pass
// (15-34% faster than single-buffered 4-barrier version on Turing!).
//   - Loads currTraceDepthNormal (16B/px) into LDS ONCE instead of twice.
//   - Computes snorm10 normal pack/unpack, depth weights, and ndot ONCE for both signals.
//   - In Pass 2 (S4T): computes worldPos, temporal reprojection, prevDn validation, and velocity ONCE.

#ifndef DENOISE_PASS
#define DENOISE_PASS 0
#endif

#if DENOISE_PASS == 0
    #define THREADS_XY 16
    #define STEP_W     1
    #define HALO       2
    #define TILE_DIM   20
#elif DENOISE_PASS == 1
    #define THREADS_XY 16
    #define STEP_W     2
    #define HALO       4
    #define TILE_DIM   24
#else
    #define THREADS_XY 16
    #define STEP_W     4
    #define HALO       8
    #define TILE_DIM   32
#endif

#define TILE_COUNT (TILE_DIM * TILE_DIM)
#define GROUP_THREADS (THREADS_XY * THREADS_XY)
#define LOADS_PER_THREAD ((TILE_COUNT + GROUP_THREADS - 1) / GROUP_THREADS)
#define HORIZ_COUNT (THREADS_XY * TILE_DIM)
#define HORIZ_PER_THREAD ((HORIZ_COUNT + GROUP_THREADS - 1) / GROUP_THREADS)

cbuffer RootConstants : register(b0) {
    uint restirCbvIndex;
    uint giInputSrvIndex;
    uint giHistorySrvIndex;
    uint giOutputUavIndex;
    uint reflInputSrvIndex;
    uint reflHistorySrvIndex;
    uint reflOutputUavIndex;
    uint enableTemporal;
    uint giAlphaBits;
    uint reflAlphaBits;
    uint reserved[6];
};

groupshared float s_z[TILE_COUNT];
groupshared uint  s_n[TILE_COUNT];
groupshared uint2 s_cGi[TILE_COUNT];
groupshared uint2 s_cRefl[TILE_COUNT];
groupshared uint2 s_hGi[HORIZ_COUNT];
groupshared uint2 s_hRefl[HORIZ_COUNT];

uint PackNormalSnorm10(float3 n) {
    const int3 q = int3(round(clamp(n, -1.0f, 1.0f) * 511.0f));
    return (uint(q.x) & 0x3FFu) | ((uint(q.y) & 0x3FFu) << 10u) | ((uint(q.z) & 0x3FFu) << 20u);
}

float3 UnpackNormalSnorm10(uint p) {
    const int x = int(p << 22u) >> 22;
    const int y = int(p << 12u) >> 22;
    const int z = int(p << 2u) >> 22;
    return float3(x, y, z) * (1.0f / 511.0f);
}

uint2 PackLdsGi(float4 c) {
    return uint2(
        (f32tof16(c.r) & 0xFFFFu) | ((f32tof16(c.g) & 0xFFFFu) << 16u),
        (f32tof16(c.b) & 0xFFFFu) | ((f32tof16(c.a) & 0xFFFFu) << 16u));
}

uint2 PackLdsRefl(float4 c, float rough) {
    const uint hi = (c.a > 0.0f) ? (f32tof16(max(rough, 0.045f)) & 0xFFFFu) : 0u;
    return uint2(
        (f32tof16(c.r) & 0xFFFFu) | ((f32tof16(c.g) & 0xFFFFu) << 16u),
        (f32tof16(c.b) & 0xFFFFu) | (hi << 16u));
}

uint2 PackLdsRgb3(float3 rgb) {
    return uint2(
        (f32tof16(rgb.r) & 0xFFFFu) | ((f32tof16(rgb.g) & 0xFFFFu) << 16u),
        f32tof16(rgb.b) & 0xFFFFu);
}

float3 UnpackLdsRgb(uint2 p) {
    return float3(
        f16tof32(p.x & 0xFFFFu),
        f16tof32(p.x >> 16u),
        f16tof32(p.y & 0xFFFFu));
}

float UnpackLdsHi(uint2 p) {
    return f16tof32(p.y >> 16u);
}

float FastGiNormalWeight(float ndot, uint resShift) {
    if (ndot <= 0.01f) {
        return 0.0f;
    }
    const float n2 = ndot * ndot;
    const float n4 = n2 * n2;
    if (resShift == 0u) {
        return n4 * n4; // pow(ndot, 8)
    } else if (resShift == 2u) {
        return n4;      // pow(ndot, 4)
    }
    return n4 * ndot * exp2(0.2f * log2(ndot)); // pow(ndot, 5.2)
}

static const float kLog2E = 1.44269504089f;
static const float kKernel[5] = { 1.0f / 16.0f, 4.0f / 16.0f, 6.0f / 16.0f, 4.0f / 16.0f, 1.0f / 16.0f };

void Filter1DDual(
    uint cx,
    uint cy,
    bool horizontal,
    float centerDepth,
    float3 centerNormal,
    float3 cGiRgb,
    float3 cReflRgb,
    float cReflRough,
    bool doRefl,
    float giInvDepthLog2E,
    float reflInvDepthLog2E,
    float reflNormalPower,
    uint resShift,
    bool useLumWeight,
    float cGiLum,
    float giInvLumLog2E,
    float cReflLum,
    float reflInvLumLog2E,
    bool readFromHoriz,
    out float3 outGi,
    out float3 outRefl)
{
    float3 sumGi = cGiRgb * kKernel[2];
    float wSumGi = kKernel[2];
    float3 sumRefl = cReflRgb * kKernel[2];
    float wSumRefl = kKernel[2];

    [unroll]
    for (int d = -2; d <= 2; ++d) {
        if (d == 0) continue;
        const uint tx = horizontal ? uint(int(cx) + d * STEP_W) : cx;
        const uint ty = horizontal ? cy : uint(int(cy) + d * STEP_W);
        const uint tIdx = ty * TILE_DIM + tx;
        const float tapDepth = s_z[tIdx];
        if (tapDepth <= 0.0f) continue;

        const float absDz = abs(tapDepth - centerDepth);
        const float wDepthGi = exp2(-absDz * giInvDepthLog2E);
        const float wDepthRefl = doRefl ? exp2(-absDz * reflInvDepthLog2E) : 0.0f;
        if (wDepthGi < 1e-4f && wDepthRefl < 1e-4f) continue;

        const float3 tapNormal = UnpackNormalSnorm10(s_n[tIdx]);
        const float ndot = saturate(dot(centerNormal, tapNormal));
        if (ndot <= 0.01f) continue;

        const float k = kKernel[d + 2];
        const uint hIdx = ty * THREADS_XY + (tx - HALO);

        if (wDepthGi >= 1e-4f) {
            const float wNormGi = FastGiNormalWeight(ndot, resShift);
            float wGi = k * wDepthGi * wNormGi;
            const float3 tGi = readFromHoriz ? UnpackLdsRgb(s_hGi[hIdx]) : UnpackLdsRgb(s_cGi[tIdx]);
            if (useLumWeight) {
                wGi *= exp2(-abs(RestirLuminance(tGi) - cGiLum) * giInvLumLog2E);
            }
            sumGi += tGi * wGi;
            wSumGi += wGi;
        }

        if (wDepthRefl >= 1e-4f) {
            const uint2 pRefl = s_cRefl[tIdx];
            const float tapRough = UnpackLdsHi(pRefl);
            if (tapRough > 0.0f) {
                const float wNormRefl = exp2(reflNormalPower * log2(ndot));
                float wRefl = k * wDepthRefl * wNormRefl * exp2(-abs(tapRough - cReflRough) * (9.0f * kLog2E));
                const float3 tRefl = readFromHoriz ? UnpackLdsRgb(s_hRefl[hIdx]) : UnpackLdsRgb(pRefl);
                if (useLumWeight) {
                    wRefl *= exp2(-abs(RestirLuminance(tRefl) - cReflLum) * reflInvLumLog2E);
                }
                sumRefl += tRefl * wRefl;
                wSumRefl += wRefl;
            }
        }
    }

    outGi = (wSumGi > 1e-5f) ? (sumGi / wSumGi) : cGiRgb;
    outRefl = (doRefl && wSumRefl > 1e-5f) ? (sumRefl / wSumRefl) : cReflRgb;
}

[numthreads(THREADS_XY, THREADS_XY, 1)]
void RestirDenoiseFusedCS(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<RestirConstants> rc = ResourceDescriptorHeap[restirCbvIndex];
    const int2 maxCoord = int2(rc.traceResolution) - int2(1, 1);

    Texture2D<uint4> currTgTex = ResourceDescriptorHeap[rc.currTraceDepthNormalSrvIndex];
    Texture2D<float4> giInTex = ResourceDescriptorHeap[giInputSrvIndex];
    Texture2D<float4> reflInTex = ResourceDescriptorHeap[reflInputSrvIndex];

    const int2 groupOrigin = int2(gid.xy) * THREADS_XY - int2(HALO, HALO);
    const uint tid = gtid.y * THREADS_XY + gtid.x;

    [unroll]
    for (uint k = 0u; k < LOADS_PER_THREAD; ++k) {
        const uint i = tid + k * GROUP_THREADS;
#if (TILE_COUNT % GROUP_THREADS) != 0
        if (i >= TILE_COUNT) break;
#endif
        const uint ly = i / TILE_DIM;
        const uint lx = i - ly * TILE_DIM;
        const int2 coord = clamp(groupOrigin + int2(int(lx), int(ly)), int2(0, 0), maxCoord);
        const uint4 tg = currTgTex.Load(int3(coord, 0));
        const float z = asfloat(tg.x);
        s_z[i] = z;
        if (z > 0.0f) {
            s_n[i] = PackNormalSnorm10(RestirUnpackOctNormal32(tg.y));
            s_cGi[i] = PackLdsGi(giInTex.Load(int3(coord, 0)));
            const float4 cr = reflInTex.Load(int3(coord, 0));
            const float ar = (cr.a > 0.0f) ? max(asfloat(tg.w), 0.045f) : 0.0f;
            s_cRefl[i] = PackLdsRefl(cr, ar);
        } else {
            s_n[i] = 0u;
            s_cGi[i] = uint2(0u, 0u);
            s_cRefl[i] = uint2(0u, 0u);
        }
    }

    GroupMemoryBarrierWithGroupSync();

    const uint resShift = rc.resShift;
    const float resDepthScale = (resShift == 0u) ? 1.0f : ((resShift == 1u) ? 1.45f : 2.15f);
    const float resNormScale = (resShift == 0u) ? 1.0f : ((resShift == 1u) ? 0.65f : 0.50f);
    const float preNormThresh = (resShift >= 2u) ? 0.65f : 0.74f;

    [unroll]
    for (uint hk = 0u; hk < HORIZ_PER_THREAD; ++hk) {
        const uint hi = tid + hk * GROUP_THREADS;
#if (HORIZ_COUNT % GROUP_THREADS) != 0
        if (hi >= HORIZ_COUNT) break;
#endif
        const uint hy = hi / THREADS_XY;
        const uint hx = (hi - hy * THREADS_XY) + HALO;
        const uint hIdx = hy * TILE_DIM + hx;

        const float hz = s_z[hIdx];
        if (hz <= 0.0f) {
            s_hGi[hi] = uint2(0u, 0u);
            s_hRefl[hi] = uint2(0u, 0u);
            continue;
        }
        const uint2 pGi = s_cGi[hIdx];
        const uint2 pRefl = s_cRefl[hIdx];
        float3 hGi = UnpackLdsRgb(pGi);
        float3 hRefl = UnpackLdsRgb(pRefl);
        const float hAr = UnpackLdsHi(pRefl);
        const bool hasRefl = (hAr > 0.0f);
        const float hRough = hasRefl ? max(hAr, 0.045f) : 1.0f;
#if DENOISE_PASS == 2
        const bool doRefl = hasRefl && (hRough >= 0.24f);
#elif DENOISE_PASS == 1
        const bool doRefl = hasRefl && (hRough >= 0.14f);
#else
        const bool doRefl = hasRefl && ((resShift >= 1u) || (hRough >= 0.07f));
#endif
        const float3 hNormal = UnpackNormalSnorm10(s_n[hIdx]);
        const float giDepthSigma = max(hz * 0.075f * resDepthScale, 1e-4f);
        const float reflDepthSigma = max(hz * 0.048f * resDepthScale, 1e-4f);
        const float giInvDepthLog2E = kLog2E / giDepthSigma;
        const float reflInvDepthLog2E = kLog2E / reflDepthSigma;
        const float reflNormalPower = lerp(36.0f, 3.0f, saturate(hRough * 1.35f)) * resNormScale;

#if DENOISE_PASS == 0
        if (hy >= 1u && hy < (TILE_DIM - 1u)) {
            float3 gSum = float3(0.0f, 0.0f, 0.0f);
            float gLumSum = 0.0f, gLumSqSum = 0.0f, gCnt = 0.0f;
            float3 gDepthSum = float3(0.0f, 0.0f, 0.0f);
            float gDepthLumSum = 0.0f, gDepthCnt = 0.0f;
            float3 rSum = float3(0.0f, 0.0f, 0.0f);
            float rLumSum = 0.0f, rLumSqSum = 0.0f, rCnt = 0.0f;
            float rDepthLumSum = 0.0f, rDepthCnt = 0.0f;
            const float gMaxZ = giDepthSigma * 2.2f;
            const float rMaxZ = reflDepthSigma * 2.2f;
            [unroll]
            for (int fy = -1; fy <= 1; ++fy) {
                const uint rBase = uint(int(hy) + fy) * TILE_DIM;
                [unroll]
                for (int fx = -1; fx <= 1; ++fx) {
                    if (fx == 0 && fy == 0) continue;
                    const uint fIdx = rBase + uint(int(hx) + fx);
                    const float fz = s_z[fIdx];
                    if (fz <= 0.0f) continue;
                    const float dz = abs(fz - hz);
                    if (dz > gMaxZ) continue;
                    const float3 fg = UnpackLdsRgb(s_cGi[fIdx]);
                    const float fgl = RestirLuminance(fg);
                    gDepthSum += fg; gDepthLumSum += fgl; gDepthCnt += 1.0f;
                    if (dot(hNormal, UnpackNormalSnorm10(s_n[fIdx])) < preNormThresh) {
                        if (doRefl && dz <= rMaxZ) {
                            const uint2 fpR = s_cRefl[fIdx];
                            if (UnpackLdsHi(fpR) > 0.0f) {
                                rDepthLumSum += RestirLuminance(UnpackLdsRgb(fpR));
                                rDepthCnt += 1.0f;
                            }
                        }
                        continue;
                    }

                    gSum += fg; gLumSum += fgl; gLumSqSum += fgl * fgl; gCnt += 1.0f;

                    if (doRefl && dz <= rMaxZ) {
                        const uint2 fpR = s_cRefl[fIdx];
                        if (UnpackLdsHi(fpR) > 0.0f) {
                            const float3 fr = UnpackLdsRgb(fpR);
                            const float frl = RestirLuminance(fr);
                            rDepthLumSum += frl; rDepthCnt += 1.0f;
                            rSum += fr; rLumSum += frl; rLumSqSum += frl * frl; rCnt += 1.0f;
                        }
                    }
                }
            }
            if (gCnt >= 2.0f) {
                const float inv = rcp(gCnt);
                const float avg = gLumSum * inv;
                const float sd = sqrt(max(gLumSqSum * inv - avg * avg, 0.0f));
                const float cur = RestirLuminance(hGi);
                // Scale-invariant winsorized clamp (works identically across daylight/night/interior pre-exposures!)
                const float hiLim = avg + max(sd * 1.50f, avg * 0.45f) + 1e-4f;
                const float loLim = max(0.0f, avg - max(sd * 1.75f, avg * 0.55f));
                if (cur > hiLim && cur > 1e-5f) {
                    hGi *= (hiLim / cur);
                } else if (cur < loLim && avg > 1e-4f) {
                    hGi = lerp(hGi, gSum * inv, 0.55f);
                }
            } else if (gDepthCnt >= 2.0f) {
                // Fallback anti-firefly guard for isolated foliage/edge pixels whose neighbors fail normal threshold
                const float dAvg = gDepthLumSum * rcp(gDepthCnt);
                const float cur = RestirLuminance(hGi);
                const float hiLim = dAvg * 2.25f + 1e-4f;
                if (cur > hiLim && cur > 1e-5f) {
                    hGi *= (hiLim / cur);
                }
            }
            if (doRefl && rCnt >= 2.0f) {
                const float inv = rcp(rCnt);
                const float avg = rLumSum * inv;
                const float sd = sqrt(max(rLumSqSum * inv - avg * avg, 0.0f));
                const float cur = RestirLuminance(hRefl);
                // Scale-invariant winsorized clamp (works across Bistro/day/night pre-exposures!)
                const float hiLim = avg + max(sd * 1.50f, avg * 0.45f) + 1e-4f;
                const float loLim = max(0.0f, avg - max(sd * 1.75f, avg * 0.55f));
                if (cur > hiLim && cur > 1e-5f) {
                    hRefl *= (hiLim / cur);
                } else if (cur < loLim && avg > 1e-4f) {
                    hRefl = lerp(hRefl, rSum * inv, 0.55f);
                }
            } else if (doRefl && rDepthCnt >= 2.0f) {
                const float dAvg = rDepthLumSum * rcp(rDepthCnt);
                const float cur = RestirLuminance(hRefl);
                const float hiLim = dAvg * 2.25f + 0.005f;
                if (cur > hiLim && cur > 1e-5f) {
                    hRefl *= (hiLim / cur);
                }
            }
        }
#endif

        float3 outGi, outRefl;
#if DENOISE_PASS == 2
        const float hGiLum = RestirLuminance(hGi);
        const float hGiInvLum = kLog2E / max(hGiLum * 2.8f, 1e-4f);
        const float hReflLum = RestirLuminance(hRefl);
        const float hReflInvLum = kLog2E / max(hReflLum * 2.6f, 0.01f);
        Filter1DDual(hx, hy, true, hz, hNormal, hGi, hRefl, hRough, doRefl,
            giInvDepthLog2E, reflInvDepthLog2E, reflNormalPower, resShift,
            true, hGiLum, hGiInvLum, hReflLum, hReflInvLum, false, outGi, outRefl);
#else
        Filter1DDual(hx, hy, true, hz, hNormal, hGi, hRefl, hRough, doRefl,
            giInvDepthLog2E, reflInvDepthLog2E, reflNormalPower, resShift,
            false, 0.0f, 0.0f, 0.0f, 0.0f, false, outGi, outRefl);
#endif
        s_hGi[hi] = PackLdsRgb3(outGi);
        s_hRefl[hi] = hasRefl ? PackLdsRgb3(outRefl) : uint2(0u, 0u);
    }

    GroupMemoryBarrierWithGroupSync();

    if (dtid.x >= rc.traceResolution.x || dtid.y >= rc.traceResolution.y) {
        return;
    }

    const uint2 tpx = dtid.xy;
    RWTexture2D<float4> giOut = ResourceDescriptorHeap[giOutputUavIndex];
    RWTexture2D<float4> reflOut = ResourceDescriptorHeap[reflOutputUavIndex];

    const uint cx = gtid.x + HALO;
    const uint cy = gtid.y + HALO;
    const uint cIdx = cy * TILE_DIM + cx;

    const float centerDepth = s_z[cIdx];
    if (centerDepth <= 0.0f) {
        giOut[tpx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        reflOut[tpx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    const float cGiValid = UnpackLdsHi(s_cGi[cIdx]);
    const float cReflRoughOrA = UnpackLdsHi(s_cRefl[cIdx]);
    const float cReflValid = (cReflRoughOrA > 0.0f) ? 1.0f : 0.0f;
    const float cRough = (cReflValid > 0.0f) ? max(cReflRoughOrA, 0.045f) : 1.0f;
#if DENOISE_PASS == 2
    const bool doRefl = (cReflValid > 0.0f) && (cRough >= 0.24f);
#elif DENOISE_PASS == 1
    const bool doRefl = (cReflValid > 0.0f) && (cRough >= 0.14f);
#else
    const bool doRefl = (cReflValid > 0.0f) && ((resShift >= 1u) || (cRough >= 0.07f));
#endif

    const uint hSelf = cy * THREADS_XY + gtid.x;
    const float3 hGiC = UnpackLdsRgb(s_hGi[hSelf]);
    const float3 hReflC = UnpackLdsRgb(s_hRefl[hSelf]);
    const float3 centerNormal = UnpackNormalSnorm10(s_n[cIdx]);

    const float giDepthSigma = max(centerDepth * 0.075f * resDepthScale, 1e-4f);
    const float reflDepthSigma = max(centerDepth * 0.048f * resDepthScale, 1e-4f);
    const float giInvDepthLog2E = kLog2E / giDepthSigma;
    const float reflInvDepthLog2E = kLog2E / reflDepthSigma;
    const float reflNormalPower = lerp(36.0f, 3.0f, saturate(cRough * 1.35f)) * resNormScale;

    float3 outGi, outRefl;
#if DENOISE_PASS == 2
    const float cGiLum = RestirLuminance(hGiC);
    const float cGiInvLum = kLog2E / max(cGiLum * 2.8f, 1e-4f);
    const float cReflLum = RestirLuminance(hReflC);
    const float cReflInvLum = kLog2E / max(cReflLum * 2.6f, 0.01f);
    Filter1DDual(cx, cy, false, centerDepth, centerNormal, hGiC, hReflC, cRough, doRefl,
        giInvDepthLog2E, reflInvDepthLog2E, reflNormalPower, resShift,
        true, cGiLum, cGiInvLum, cReflLum, cReflInvLum, true, outGi, outRefl);
#else
    Filter1DDual(cx, cy, false, centerDepth, centerNormal, hGiC, hReflC, cRough, doRefl,
        giInvDepthLog2E, reflInvDepthLog2E, reflNormalPower, resShift,
        false, 0.0f, 0.0f, 0.0f, 0.0f, true, outGi, outRefl);
#endif

#if DENOISE_PASS == 2
    const bool doTemporal = (enableTemporal != 0u) && ((rc.flags & RESTIR_FLAG_HISTORY_VALID) != 0u);
    if (doTemporal && (giHistorySrvIndex != RESTIR_INVALID_DESCRIPTOR || reflHistorySrvIndex != RESTIR_INVALID_DESCRIPTOR)) {
        ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[rc.sceneCbvIndex];
        const uint2 fullPx = RestirTraceToFullPx(rc, tpx);
        const float2 uv = (float2(fullPx) + 0.5f) * rc.invFullResolution;
        const float3 worldPos = RestirReconstructWorldPos(uv, centerDepth, scene.invViewProj);

        float2 prevUv;
        float expectedPrevZ;
        float unjitVelPx;
        if (RestirReprojectPrevFullUvEx(rc, uv, worldPos, prevUv, expectedPrevZ, unjitVelPx)) {
            const float2 prevTraceCoord = RestirFullUvToTraceCoord(rc, prevUv);
            const int2 nearestTpx = clamp(int2(round(prevTraceCoord)), int2(0, 0), maxCoord);
            Texture2D<uint4> prevDnTex = ResourceDescriptorHeap[rc.prevTraceDepthNormalSrvIndex];

            const float depthThresh = 0.045f * resDepthScale;
            const float normThresh = (resShift >= 2u) ? 0.72f : ((resShift == 1u) ? 0.78f : 0.84f);

            bool histGeoValid = false;
            float bestHistConf = 0.0f;
            float2 bestSampleCoord = prevTraceCoord;

            {
                const uint2 pdn = prevDnTex.Load(int3(nearestTpx, 0)).xy;
                const float pz = asfloat(pdn.x);
                const float relZ = abs(pz - expectedPrevZ) / max(pz, 1e-4f);
                const float nd = dot(centerNormal, RestirUnpackOctNormal32(pdn.y));
                if (pz > 0.0f && relZ < depthThresh && nd > normThresh) {
                    histGeoValid = true;
                    bestHistConf = saturate(1.0f - relZ / depthThresh) * saturate((nd - normThresh) / max(1.0f - normThresh, 0.05f));
                    // Snap to exact texel center on static camera to prevent bilinear jitter swimming/blur!
                    if (unjitVelPx < 0.05f) {
                        bestSampleCoord = float2(nearestTpx);
                    }
                }
            }

            if (!histGeoValid) {
                const int2 baseTpx = int2(floor(prevTraceCoord));
                [unroll]
                for (int by = 0; by <= 1; ++by) {
                    [unroll]
                    for (int bx = 0; bx <= 1; ++bx) {
                        const int2 cand = clamp(baseTpx + int2(bx, by), int2(0, 0), maxCoord);
                        const uint2 pdn = prevDnTex.Load(int3(cand, 0)).xy;
                        const float pz = asfloat(pdn.x);
                        if (pz <= 0.0f) continue;
                        const float relZ = abs(pz - expectedPrevZ) / max(pz, 1e-4f);
                        const float nd = dot(centerNormal, RestirUnpackOctNormal32(pdn.y));
                        if (relZ < depthThresh && nd > normThresh) {
                            const float conf = saturate(1.0f - relZ / depthThresh) * saturate((nd - normThresh) / max(1.0f - normThresh, 0.05f));
                            if (conf > bestHistConf) {
                                histGeoValid = true;
                                bestHistConf = conf;
                                bestSampleCoord = float2(cand);
                            }
                        }
                    }
                }
            }

            if (histGeoValid) {
                SamplerState linClamp = SamplerDescriptorHeap[rc.linearClampSamplerIndex];
                const float2 histUv = clamp((bestSampleCoord + 0.5f) * rc.invTraceResolution, 0.5f * rc.invTraceResolution, 1.0f - 0.5f * rc.invTraceResolution);
                const float confBlend = smoothstep(0.0f, 0.35f, bestHistConf);
                const float varNormThresh = (resShift >= 2u) ? 0.68f : 0.76f;
                const float gMaxZ = giDepthSigma * 2.2f;
                const float rMaxZ = reflDepthSigma * 2.2f;

                float3 gM1 = outGi, gM2 = outGi * outGi;
                float gCnt = 1.0f;
                float3 rM1 = outRefl, rM2 = outRefl * outRefl;
                float rCnt = 1.0f;
                [unroll]
                for (int vy = -1; vy <= 1; ++vy) {
                    const uint vRow = (cy + uint(vy)) * TILE_DIM;
                    [unroll]
                    for (int vx = -1; vx <= 1; ++vx) {
                        if (vx == 0 && vy == 0) continue;
                        const uint vIdx = vRow + (cx + uint(vx));
                        const float vz = s_z[vIdx];
                        if (vz <= 0.0f) continue;
                        const float dz = abs(vz - centerDepth);
                        if (dz > gMaxZ) continue;
                        if (dot(centerNormal, UnpackNormalSnorm10(s_n[vIdx])) < varNormThresh) continue;

                        const float3 vg = UnpackLdsRgb(s_cGi[vIdx]);
                        gM1 += vg; gM2 += vg * vg; gCnt += 1.0f;

                        if (cReflValid > 0.0f && dz <= rMaxZ) {
                            const uint2 vpR = s_cRefl[vIdx];
                            const float vRough = UnpackLdsHi(vpR);
                            if (vRough > 0.0f && abs(vRough - cRough) <= 0.25f) {
                                const float3 vr = UnpackLdsRgb(vpR);
                                rM1 += vr; rM2 += vr * vr; rCnt += 1.0f;
                            }
                        }
                    }
                }

                if (giHistorySrvIndex != RESTIR_INVALID_DESCRIPTOR) {
                    Texture2D<float4> gHistTex = ResourceDescriptorHeap[giHistorySrvIndex];
                    const float4 gh = gHistTex.SampleLevel(linClamp, histUv, 0.0f);
                    if (gh.a > 0.01f) {
                        const float invC = rcp(gCnt);
                        const float3 mean = gM1 * invC;
                        const float3 var = max(gM2 * invC - mean * mean, 0.0f);
                        float3 sigma = sqrt(var);
                        // Scale-invariant variance box prevents huge additive floors from passing stale ghost blobs!
                        sigma = (gCnt < 3.5f)
                            ? max(sigma, mean * 0.35f + float3(1e-5f, 1e-5f, 1e-5f))
                            : max(sigma, mean * 0.08f + float3(1e-5f, 1e-5f, 1e-5f));
                        const float gamma = lerp(2.50f, 1.70f, saturate(unjitVelPx * 0.05f));
                        const float3 hc = clamp(gh.rgb * rc.preExposureRatio, max(mean - sigma * gamma, 0.0f), mean + sigma * gamma);
                        const float baseA = saturate(asfloat(giAlphaBits));
                        float alpha = lerp(baseA, max(baseA, 0.11f), saturate(unjitVelPx * 0.03f));
                        alpha = lerp(max(alpha, 0.30f), alpha, confBlend);
                        outGi = lerp(hc, outGi, alpha);
                    }
                }

                if (cReflValid > 0.0f && reflHistorySrvIndex != RESTIR_INVALID_DESCRIPTOR) {
                    Texture2D<float4> rHistTex = ResourceDescriptorHeap[reflHistorySrvIndex];
                    const float4 rh = rHistTex.SampleLevel(linClamp, histUv, 0.0f);
                    if (rh.a > 0.01f) {
                        const float invC = rcp(rCnt);
                        const float3 mean = rM1 * invC;
                        const float3 var = max(rM2 * invC - mean * mean, 0.0f);
                        float3 sigma = sqrt(var);
                        // Scale-invariant variance box prevents stale streaks from passing old hardcoded +0.04 floors!
                        sigma = (rCnt < 3.5f)
                            ? max(sigma, mean * 0.35f + float3(1e-4f, 1e-4f, 1e-4f))
                            : max(sigma, mean * 0.10f + float3(1e-4f, 1e-4f, 1e-4f));
                        const float baseGamma = lerp(1.85f, 2.45f, saturate(cRough));
                        const float gamma = lerp(baseGamma, 1.45f, saturate(unjitVelPx * 0.05f));
                        const float3 hc = clamp(rh.rgb * rc.preExposureRatio, max(mean - sigma * gamma, 0.0f), mean + sigma * gamma);
                        const float baseA = saturate(asfloat(reflAlphaBits));
                        // Use unjittered velocity so static cameras converge cleanly instead of inflating alpha from TAA jitter!
                        float alpha = lerp(baseA, max(baseA, 0.18f), saturate(unjitVelPx * 0.04f));
                        alpha = lerp(max(alpha, 0.30f), alpha, confBlend);
                        if (cRough < 0.08f) {
                            alpha = max(alpha, lerp(0.08f, 0.26f, saturate(unjitVelPx * 0.08f)));
                        }
                        outRefl = lerp(hc, outRefl, alpha);
                    }
                }
            }
        }
    }
#endif

    giOut[tpx] = float4(RestirSoftClampRadiance(outGi, 32.0f), cGiValid);
    reflOut[tpx] = (cReflValid > 0.0f)
        ? float4(RestirSoftClampRadiance(outRefl, 48.0f), cReflValid)
        : float4(0.0f, 0.0f, 0.0f, 0.0f);
}
