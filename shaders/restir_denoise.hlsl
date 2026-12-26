#include "restir_common.hlsli"

// Compile-time Specialized, Separable 5+5 LDS-Tiled Bilateral A-Trous + Temporal Denoiser (cs_6_9)
// Phase 3:
//   - Replaces brute-force 25-tap 2D loop (24 neighbor taps) with exact-support separable 5H + 5V
//     bilateral passes INSIDE LDS (4 + 4 = 8 neighbor taps -> ~3x fewer exp2/log2/rsqrt/LDS loads!).
//   - Preserves 100% of the B3-spline 5x5 support & energy (including all corner/diagonal reach).
//   - Compact 16B/texel SoA LDS (zero 3-way bank conflicts, max SM occupancy on Turing).
//   - Merged single Texture2D<uint4> trace GBuffer load. Zero double loads!

#ifndef DENOISE_REFL
#define DENOISE_REFL 0
#endif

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
    uint inputSrvIndex;
    uint historySrvIndex;
    uint outputUavIndex;
    uint stepWidth;
    uint isReflection;
    uint enableTemporal;
    uint temporalAlphaBits;
    uint reserved[8];
};

// Compact 16B/texel SoA LDS (zero bank conflicts, max Turing SM occupancy!)
groupshared float s_z[TILE_COUNT];
groupshared uint  s_n[TILE_COUNT];
groupshared uint2 s_c[TILE_COUNT];
// Horizontal intermediate buffer: only THREADS_XY wide x TILE_DIM tall!
// Pass 0: 8x12x8B = 768 B | Pass 1: 8x16x8B = 1 KB | Pass 2: 16x32x8B = 4 KB
groupshared uint2 s_h[HORIZ_COUNT];

uint2 PackLdsColor(float4 c, float rough) {
    const uint rg = (f32tof16(c.r) & 0xFFFFu) | ((f32tof16(c.g) & 0xFFFFu) << 16u);
#if DENOISE_REFL
    const uint hi = (c.a > 0.0f) ? (f32tof16(max(rough, 0.045f)) & 0xFFFFu) : 0u;
#else
    const uint hi = f32tof16(c.a) & 0xFFFFu;
#endif
    const uint ba = (f32tof16(c.b) & 0xFFFFu) | (hi << 16u);
    return uint2(rg, ba);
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

float UnpackLdsAlphaOrRough(uint2 p) {
    return f16tof32(p.y >> 16u);
}

// Pre-normalized 3D unit normal packed as snorm10x3 in 1 uint (4B LDS, zero rsqrt on unpack!).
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

// Fast exact-power helper avoids MUFU.LG2 + MUFU.EX2 on common integer/half-res GI exponents
float FastNormalWeight(float ndot, float normalPower, uint resShift) {
    if (ndot <= 0.01f) {
        return 0.0f;
    }
#if !DENOISE_REFL
    if (resShift == 0u) {
        const float n2 = ndot * ndot;
        const float n4 = n2 * n2;
        return n4 * n4; // pow(ndot, 8)
    } else if (resShift == 2u) {
        const float n2 = ndot * ndot;
        return n2 * n2; // pow(ndot, 4)
    } else {
        const float n2 = ndot * ndot;
        const float n4 = n2 * n2;
        return n4 * ndot * exp2(0.2f * log2(ndot)); // pow(ndot, 5.2)
    }
#else
    return exp2(normalPower * log2(ndot));
#endif
}

static const float kLog2E = 1.44269504089f;
static const float kKernel[5] = { 1.0f / 16.0f, 4.0f / 16.0f, 6.0f / 16.0f, 4.0f / 16.0f, 1.0f / 16.0f };

// Evaluates a 5-tap 1D bilateral filter along X or Y directly from LDS (only 4 neighbor reads!).
float3 Filter1D(
    uint cx,
    uint cy,
    bool horizontal,
    float centerDepth,
    float3 centerNormal,
    float3 centerColor,
    float centerRough,
    float invDepthSigmaLog2E,
    float normalPower,
    uint resShift,
    bool useLumWeight,
    float centerLum,
    float invLumSigmaLog2E,
    bool readFromHoriz)
{
    float3 sumColor = centerColor * kKernel[2];
    float sumWeight = kKernel[2];

    [unroll]
    for (int d = -2; d <= 2; ++d) {
        if (d == 0) continue;
        const uint tx = horizontal ? uint(int(cx) + d * STEP_W) : cx;
        const uint ty = horizontal ? cy : uint(int(cy) + d * STEP_W);
        const uint tIdx = ty * TILE_DIM + tx;
        const float tapDepth = s_z[tIdx];
        if (tapDepth <= 0.0f) continue;

        const uint2 tPacked = s_c[tIdx];
#if DENOISE_REFL
        const float tapRough = UnpackLdsAlphaOrRough(tPacked);
        if (tapRough <= 0.0f) continue;
#endif
        const float wDepth = exp2(-abs(tapDepth - centerDepth) * invDepthSigmaLog2E);
        if (wDepth < 1e-4f) continue;

        const float3 tapNormal = UnpackNormalSnorm10(s_n[tIdx]);
        const float ndot = saturate(dot(centerNormal, tapNormal));
        const float wNormal = FastNormalWeight(ndot, normalPower, resShift);
        if (wNormal < 1e-4f) continue;

        float w = kKernel[d + 2] * wDepth * wNormal;
#if DENOISE_REFL
        w *= exp2(-abs(tapRough - centerRough) * (9.0f * kLog2E));
#endif
        const float3 tapRgb = readFromHoriz
            ? UnpackLdsRgb(s_h[ty * THREADS_XY + (tx - HALO)])
            : UnpackLdsRgb(tPacked);
        if (useLumWeight) {
            w *= exp2(-abs(RestirLuminance(tapRgb) - centerLum) * invLumSigmaLog2E);
        }
        sumColor += tapRgb * w;
        sumWeight += w;
    }
    return (sumWeight > 1e-5f) ? (sumColor / sumWeight) : centerColor;
}

[numthreads(THREADS_XY, THREADS_XY, 1)]
void RestirDenoiseCS(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<RestirConstants> rc = ResourceDescriptorHeap[restirCbvIndex];
    const int2 maxCoord = int2(rc.traceResolution) - int2(1, 1);

    Texture2D<uint4> currTgTex = ResourceDescriptorHeap[rc.currTraceDepthNormalSrvIndex];
    Texture2D<float4> inTex = ResourceDescriptorHeap[inputSrvIndex];

    const int2 groupOrigin = int2(gid.xy) * THREADS_XY - int2(HALO, HALO);
    const uint tid = gtid.y * THREADS_XY + gtid.x;

    // 1. Cooperatively load tile + halo into compact 16B/texel LDS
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
        s_n[i] = (z > 0.0f) ? PackNormalSnorm10(RestirUnpackOctNormal32(tg.y)) : 0u;
        if (z > 0.0f) {
            const float4 c = inTex.Load(int3(coord, 0));
#if DENOISE_REFL
            const float ar = (c.a > 0.0f) ? max(asfloat(tg.w), 0.045f) : 0.0f;
            s_c[i] = PackLdsColor(c, ar);
#else
            s_c[i] = PackLdsColor(c, 0.0f);
#endif
        } else {
            s_c[i] = uint2(0u, 0u);
        }
    }

    GroupMemoryBarrierWithGroupSync();

    const uint resShift = rc.resShift;
    const float resDepthScale = (resShift == 0u) ? 1.0f : ((resShift == 1u) ? 1.45f : 2.15f);
    const float resNormScale = (resShift == 0u) ? 1.0f : ((resShift == 1u) ? 0.65f : 0.50f);

    // 2. Pass 0 (step 1): 3x3 winsorized firefly clamp directly from LDS before filtering
    //    Write clamped result back via s_h? Keep clean: apply clamp to horizontal pass for active center rows,
    //    or apply in-place on interior 8x8 before Pass H. Doing it on horizontal pass avoids extra barrier!
    const float preNormThresh = (resShift >= 2u) ? 0.65f : 0.74f;

    // 3. Horizontal 5-tap bilateral pass across THREADS_XY x TILE_DIM -> s_h
    [unroll]
    for (uint hk = 0u; hk < HORIZ_PER_THREAD; ++hk) {
        const uint hi = tid + hk * GROUP_THREADS;
#if (HORIZ_COUNT % GROUP_THREADS) != 0
        if (hi >= HORIZ_COUNT) break;
#endif
        const uint hy = hi / THREADS_XY;
        const uint hxLocal = hi - hy * THREADS_XY;
        const uint hx = hxLocal + HALO;
        const uint hIdx = hy * TILE_DIM + hx;

        const float hz = s_z[hIdx];
        if (hz <= 0.0f) {
            s_h[hi] = uint2(0u, 0u);
            continue;
        }
        const uint2 hPacked = s_c[hIdx];
        float3 hColor = UnpackLdsRgb(hPacked);
#if DENOISE_REFL
        const float hAr = UnpackLdsAlphaOrRough(hPacked);
        if (hAr <= 0.0f) {
            s_h[hi] = uint2(0u, 0u);
            continue;
        }
        const float hRough = max(hAr, 0.045f);
        #if DENOISE_PASS == 2
            const bool hSkip = (hRough < 0.24f);
        #elif DENOISE_PASS == 1
            const bool hSkip = (hRough < 0.14f);
        #else
            const bool hSkip = (resShift == 0u) && (hRough < 0.07f);
        #endif
        if (hSkip) {
            s_h[hi] = PackLdsRgb3(hColor);
            continue;
        }
        const float hDepthSigma = max(hz * 0.048f * resDepthScale, 1e-4f);
        const float hNormalPower = lerp(36.0f, 3.0f, saturate(hRough * 1.35f)) * resNormScale;
#else
        const float hRough = 1.0f;
        const float hDepthSigma = max(hz * 0.075f * resDepthScale, 1e-4f);
        const float hNormalPower = 8.0f * resNormScale;
#endif
        const float3 hNormal = UnpackNormalSnorm10(s_n[hIdx]);
        const float hInvDepthLog2E = kLog2E / hDepthSigma;

#if DENOISE_PASS == 0
        // Apply 3x3 winsorized firefly/pinhole clamp on active interior texels (halo rows are also clamped if in-bounds!)
        if (hy >= 1u && hy < (TILE_DIM - 1u)) {
            float3 nSum = float3(0.0f, 0.0f, 0.0f);
            float nLumSum = 0.0f;
            float nLumSqSum = 0.0f;
            float nCnt = 0.0f;
            float nDepthLumSum = 0.0f;
            float nDepthCnt = 0.0f;
            const float maxZDiff = hDepthSigma * 2.2f;
            [unroll]
            for (int fy = -1; fy <= 1; ++fy) {
                const uint rBase = uint(int(hy) + fy) * TILE_DIM;
                [unroll]
                for (int fx = -1; fx <= 1; ++fx) {
                    if (fx == 0 && fy == 0) continue;
                    const uint fIdx = rBase + uint(int(hx) + fx);
                    const float fz = s_z[fIdx];
                    if (fz <= 0.0f || abs(fz - hz) > maxZDiff) continue;
                    const uint2 fp = s_c[fIdx];
#if DENOISE_REFL
                    if (UnpackLdsAlphaOrRough(fp) <= 0.0f) continue;
#endif
                    const float3 fRgb = UnpackLdsRgb(fp);
                    const float fLum = RestirLuminance(fRgb);
                    nDepthLumSum += fLum;
                    nDepthCnt += 1.0f;
                    if (dot(hNormal, UnpackNormalSnorm10(s_n[fIdx])) < preNormThresh) continue;
                    nSum += fRgb;
                    nLumSum += fLum;
                    nLumSqSum += fLum * fLum;
                    nCnt += 1.0f;
                }
            }
            if (nCnt >= 2.0f) {
                const float invCnt = rcp(nCnt);
                const float3 nAvg = nSum * invCnt;
                const float avgLum = nLumSum * invCnt;
                const float stdLum = sqrt(max(nLumSqSum * invCnt - avgLum * avgLum, 0.0f));
                const float curLum = RestirLuminance(hColor);
#if DENOISE_REFL
                // Scale-invariant winsorized clamp (works across Bistro/day/night pre-exposures!)
                const float hiLim = avgLum + max(stdLum * 1.50f, avgLum * 0.45f) + 1e-4f;
                const float loLim = max(0.0f, avgLum - max(stdLum * 1.75f, avgLum * 0.55f));
                if (curLum > hiLim && curLum > 1e-5f) {
                    hColor *= (hiLim / curLum);
                } else if (curLum < loLim && avgLum > 1e-4f) {
                    hColor = lerp(hColor, nAvg, 0.55f);
                }
#else
                const float maxAllowed = avgLum + max(stdLum * 1.50f, avgLum * 0.45f) + 1e-4f;
                const float minAllowed = max(0.0f, avgLum - max(stdLum * 1.75f, avgLum * 0.55f));
                if (curLum > maxAllowed && curLum > 1e-5f) {
                    hColor *= (maxAllowed / curLum);
                } else if (curLum < minAllowed && avgLum > 1e-4f) {
                    hColor = lerp(hColor, nAvg, 0.55f);
                }
#endif
            }
            else if (nDepthCnt >= 2.0f) {
                const float dAvg = nDepthLumSum * rcp(nDepthCnt);
                const float curLum = RestirLuminance(hColor);
                const float maxAllowed = dAvg * 2.25f + 1e-4f;
                if (curLum > maxAllowed && curLum > 1e-5f) {
                    hColor *= (maxAllowed / curLum);
                }
            }
        }
#endif

#if DENOISE_PASS == 2
        const float hLum = RestirLuminance(hColor);
#if DENOISE_REFL
        const float hInvLumLog2E = kLog2E / max(hLum * 2.6f, 0.01f);
#else
        const float hInvLumLog2E = kLog2E / max(hLum * 2.8f, 1e-4f);
#endif
        const float3 hOut = Filter1D(hx, hy, true, hz, hNormal, hColor, hRough, hInvDepthLog2E, hNormalPower, resShift, true, hLum, hInvLumLog2E, false);
#else
        const float3 hOut = Filter1D(hx, hy, true, hz, hNormal, hColor, hRough, hInvDepthLog2E, hNormalPower, resShift, false, 0.0f, 0.0f, false);
#endif
        s_h[hi] = PackLdsRgb3(hOut);
    }

    GroupMemoryBarrierWithGroupSync();

    if (dtid.x >= rc.traceResolution.x || dtid.y >= rc.traceResolution.y) {
        return;
    }

    const uint2 tpx = dtid.xy;
    RWTexture2D<float4> outTex = ResourceDescriptorHeap[outputUavIndex];

    const uint cx = gtid.x + HALO;
    const uint cy = gtid.y + HALO;
    const uint cIdx = cy * TILE_DIM + cx;

    const float centerDepth = s_z[cIdx];
    if (centerDepth <= 0.0f) {
        outTex[tpx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    const uint2 cPacked = s_c[cIdx];
#if DENOISE_REFL
    const float centerRoughOrA = UnpackLdsAlphaOrRough(cPacked);
    const float centerValid = (centerRoughOrA > 0.0f) ? 1.0f : 0.0f;
    if (centerValid <= 0.0f) {
        outTex[tpx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const float centerRough = max(centerRoughOrA, 0.045f);
    #if DENOISE_PASS == 2
        const bool skipSpatial = (centerRough < 0.24f);
    #elif DENOISE_PASS == 1
        const bool skipSpatial = (centerRough < 0.14f);
    #else
        const bool skipSpatial = (resShift == 0u) && (centerRough < 0.07f);
    #endif
#else
    const float centerValid = UnpackLdsAlphaOrRough(cPacked);
    const float centerRough = 1.0f;
    const bool skipSpatial = false;
#endif

    const float3 hCenter = UnpackLdsRgb(s_h[cy * THREADS_XY + gtid.x]);
#if DENOISE_REFL && (DENOISE_PASS < 2)
    if (skipSpatial) {
        outTex[tpx] = float4(hCenter, centerValid);
        return;
    }
#endif

    const float3 centerNormal = UnpackNormalSnorm10(s_n[cIdx]);
#if DENOISE_REFL
    const float depthSigma = max(centerDepth * 0.048f * resDepthScale, 1e-4f);
    const float normalPower = lerp(36.0f, 3.0f, saturate(centerRough * 1.35f)) * resNormScale;
#else
    const float depthSigma = max(centerDepth * 0.075f * resDepthScale, 1e-4f);
    const float normalPower = 8.0f * resNormScale;
#endif
    const float invDepthSigmaLog2E = kLog2E / depthSigma;
    const float maxClampZDiff = depthSigma * 2.2f;

    // 4. Vertical 5-tap bilateral pass reading from s_h (only 4 neighbor reads!)
    float3 denoised = hCenter;
    if (!skipSpatial) {
#if DENOISE_PASS == 2
        const float centerLum = RestirLuminance(hCenter);
#if DENOISE_REFL
        const float invLumSigmaLog2E = kLog2E / max(centerLum * 2.6f, 0.01f);
#else
        const float invLumSigmaLog2E = kLog2E / max(centerLum * 2.8f, 1e-4f);
#endif
        denoised = Filter1D(cx, cy, false, centerDepth, centerNormal, hCenter, centerRough, invDepthSigmaLog2E, normalPower, resShift, true, centerLum, invLumSigmaLog2E, true);
#else
        denoised = Filter1D(cx, cy, false, centerDepth, centerNormal, hCenter, centerRough, invDepthSigmaLog2E, normalPower, resShift, false, 0.0f, 0.0f, true);
#endif
    }

#if DENOISE_PASS == 2
    const bool doTemporal = (enableTemporal != 0u) &&
        ((rc.flags & RESTIR_FLAG_HISTORY_VALID) != 0u) &&
        (historySrvIndex != RESTIR_INVALID_DESCRIPTOR);
    if (doTemporal) {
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
                Texture2D<float4> histTex = ResourceDescriptorHeap[historySrvIndex];
                SamplerState linClamp = SamplerDescriptorHeap[rc.linearClampSamplerIndex];
                const float2 histUv = clamp((bestSampleCoord + 0.5f) * rc.invTraceResolution, 0.5f * rc.invTraceResolution, 1.0f - 0.5f * rc.invTraceResolution);
                const float4 histSample = histTex.SampleLevel(linClamp, histUv, 0.0f);
                if (histSample.a > 0.01f) {
                    // Immediate 3x3 variance box reads straight from intact s_c in LDS!
                    float3 m1 = denoised;
                    float3 m2 = denoised * denoised;
                    float mCount = 1.0f;
                    const float varNormThresh = (resShift >= 2u) ? 0.68f : 0.76f;
                    [unroll]
                    for (int vy = -1; vy <= 1; ++vy) {
                        const uint vRow = (cy + uint(vy)) * TILE_DIM;
                        [unroll]
                        for (int vx = -1; vx <= 1; ++vx) {
                            if (vx == 0 && vy == 0) continue;
                            const uint vIdx = vRow + (cx + uint(vx));
                            const float vz = s_z[vIdx];
                            if (vz <= 0.0f || abs(vz - centerDepth) > maxClampZDiff) continue;
                            if (dot(centerNormal, UnpackNormalSnorm10(s_n[vIdx])) < varNormThresh) continue;
                            const uint2 vp = s_c[vIdx];
#if DENOISE_REFL
                            const float vr = UnpackLdsAlphaOrRough(vp);
                            if (vr <= 0.0f || abs(vr - centerRough) > 0.25f) continue;
#endif
                            const float3 vRgb = UnpackLdsRgb(vp);
                            m1 += vRgb;
                            m2 += vRgb * vRgb;
                            mCount += 1.0f;
                        }
                    }

                    const float invCount = rcp(mCount);
                    const float3 mean = m1 * invCount;
                    const float3 var = max(m2 * invCount - mean * mean, 0.0f);
                    float3 sigma = sqrt(var);
#if DENOISE_REFL
                    // Scale-invariant variance box prevents stale streaks from passing old hardcoded +0.04 floors!
                    if (mCount < 3.5f) {
                        sigma = max(sigma, mean * 0.35f + float3(1e-4f, 1e-4f, 1e-4f));
                    } else {
                        sigma = max(sigma, mean * 0.10f + float3(1e-4f, 1e-4f, 1e-4f));
                    }
                    const float baseGamma = lerp(1.85f, 2.45f, saturate(centerRough));
                    const float gamma = lerp(baseGamma, 1.45f, saturate(unjitVelPx * 0.05f));
                    const float3 clampMin = max(mean - sigma * gamma, 0.0f);
                    const float3 clampMax = mean + sigma * gamma;
                    const float3 histColor = clamp(histSample.rgb * rc.preExposureRatio, clampMin, clampMax);
                    const float baseAlpha = saturate(asfloat(temporalAlphaBits));
                    // Use unjittered velocity so static cameras converge cleanly instead of inflating alpha from TAA jitter!
                    float alpha = lerp(baseAlpha, max(baseAlpha, 0.18f), saturate(unjitVelPx * 0.04f));
                    alpha = lerp(max(alpha, 0.30f), alpha, smoothstep(0.0f, 0.35f, bestHistConf));
                    if (centerRough < 0.08f) {
                        alpha = max(alpha, lerp(0.08f, 0.26f, saturate(unjitVelPx * 0.08f)));
                    }
#else
                    if (mCount < 3.5f) {
                        sigma = max(sigma, mean * 0.35f + float3(1e-5f, 1e-5f, 1e-5f));
                    } else {
                        sigma = max(sigma, mean * 0.08f + float3(1e-5f, 1e-5f, 1e-5f));
                    }
                    const float gamma = lerp(2.50f, 1.70f, saturate(unjitVelPx * 0.05f));
                    const float3 clampMin = max(mean - sigma * gamma, 0.0f);
                    const float3 clampMax = mean + sigma * gamma;
                    const float3 histColor = clamp(histSample.rgb * rc.preExposureRatio, clampMin, clampMax);
                    const float baseAlpha = saturate(asfloat(temporalAlphaBits));
                    float alpha = lerp(baseAlpha, max(baseAlpha, 0.11f), saturate(unjitVelPx * 0.03f));
                    alpha = lerp(max(alpha, 0.30f), alpha, smoothstep(0.0f, 0.35f, bestHistConf));
#endif
                    denoised = lerp(histColor, denoised, alpha);
                }
            }
        }
    }
#endif

#if DENOISE_REFL
    const float maxClamp = 48.0f;
#else
    const float maxClamp = 32.0f;
#endif
    outTex[tpx] = float4(RestirSoftClampRadiance(denoised, maxClamp), centerValid);
}
