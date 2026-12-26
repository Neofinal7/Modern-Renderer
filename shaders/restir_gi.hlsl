#include "restir_common.hlsli"

// Dual-Path ReSTIR GI (cs_6_9):
//   - RESTIR_DXR=0 : GPU-Accelerated 2-Stage Screen-Space + Hi-Z GI Raymarch + Physical Sky-View LUT (GTX 1660 Super+)
//   - RESTIR_DXR=1 : DXR 1.1+ Inline RayQuery + Hybrid Multi-Bounce/World-Space Hit Shading + Visibility Ray (RTX 3060+)
//
// Entry points:
//   - RestirGiInitialTemporalCS : Trace 1 cosine-weighted hemisphere candidate + jitter-free temporal reservoir reuse
//   - RestirGiSpatialCS         : Rao-Blackwellized multi-tap spatial resolve with Jacobian (+ DXR visibility) -> raw GI irradiance

cbuffer RootConstants : register(b0) {
    uint restirCbvIndex;
    uint prevReservoirsSrvIndex;
    uint currReservoirsUavOrSrvIndex;
    uint outputGiUavIndex;
    uint reserved[12];
};

static const uint kGiMaxTemporalM = 24u;
static const float kGiMaxWeight = 16.0f;

uint2 TraceToFullPx(RestirConstants rc, uint2 tracePx) {
    return RestirTraceToFullPx(rc, tracePx);
}

float EvalGiTargetPdf(float3 radiance, float3 shadingNormal, float3 sampleDir) {
    const float ndotl = max(dot(shadingNormal, sampleDir), 0.0f);
    return max(RestirLuminance(radiance), 1e-5f) * (ndotl * (1.0f / PI));
}

[numthreads(8, 8, 1)]
void RestirGiInitialTemporalCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<RestirConstants> rc = ResourceDescriptorHeap[restirCbvIndex];
    if (dtid.x >= rc.traceResolution.x || dtid.y >= rc.traceResolution.y) {
        return;
    }

    const uint2 tpx = dtid.xy;
    RWTexture2D<uint4> outRes = ResourceDescriptorHeap[currReservoirsUavOrSrvIndex];

    Texture2D<uint4> currTgTex = ResourceDescriptorHeap[rc.currTraceDepthNormalSrvIndex];
    const uint4 tg = currTgTex.Load(int3(int2(tpx), 0));
    const float depth = asfloat(tg.x);

    if (WaveActiveAllTrue(depth <= 0.0f) || depth <= 0.0f) {
        RestirStoreEmptyReservoir(outRes, tpx);
        return;
    }

    const uint2 fullPx = TraceToFullPx(rc, tpx);
    const float3 geoNormal = RestirUnpackOctNormal32(tg.z);
    // Diffuse GI is low-frequency irradiance: orient hemisphere & temporal rejection on geometric normal
    // so high-frequency normal-mapped cobblestone/brick bumps do not alias into boiling worms in motion!
    const float3 giNormal = geoNormal;

    ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[rc.sceneCbvIndex];
    const float2 uv = (float2(fullPx) + 0.5f) * rc.invFullResolution;
    const float3 worldPos = RestirReconstructWorldPos(uv, depth, scene.invViewProj);

    // 1. Initial candidate: full-hemisphere low-discrepancy cosine-weighted ray (no alternating sky/wall stratum!)
    uint rng = RestirInitRng(tpx, rc.frameIndex, 101u);
    const float2 u = RestirBlueNoise2(tpx, rc.frameIndex, 0u);
    float3 tangent, bitangent;
    RestirBuildOnb(giNormal, tangent, bitangent);

    const float camDist = length(worldPos - rc.cameraPos.xyz);
    const float normalBias = max(0.015f, camDist * 0.0012f);
    const float3 rayOrigin = worldPos + geoNormal * normalBias;

    const float3 localDir = RestirCosineHemisphere(u);
    float3 rayDir = normalize(localDir.x * tangent + localDir.y * bitangent + localDir.z * giNormal);
    const float ndotg = dot(rayDir, geoNormal);
    if (ndotg <= 0.02f) {
        rayDir = normalize(rayDir + geoNormal * (0.05f - ndotg));
    }

#if RESTIR_DXR
    const RestirTraceHit hit = TraceDxrWorldRay(rc, rayOrigin, rayDir, rc.maxRayDistance, 1.0f, false);
#else
    const float jitter = RestirNextFloat(rng);
    const RestirTraceHit hit = TraceScreenSpaceGi(
        rc, scene.viewProj, scene.invViewProj, worldPos, geoNormal, rayOrigin, rayDir, rc.maxRayDistance, jitter);
#endif

    const bool isSunlit = (scene.sun.sunIlluminanceLux > 1.0f);
    float physGiRadClamp = 1.5f;
    if (isSunlit) {
        physGiRadClamp = clamp(scene.sun.sunIlluminanceLux * rc.preExposure * (0.95f / PI), 0.45f, 2.0f);
    } else {
        const float roomGMean = RestirSampleSceneGeoMeanLum(rc, uv);
        if (roomGMean > 0.0f) {
            physGiRadClamp = clamp(roomGMean * 4.0f, 1e-4f, 1.5f);
        }
    }
    const float3 candRad = RestirSoftClampRadiance(hit.radiance, physGiRadClamp);
    const float candLum = RestirLuminance(candRad);
    const float candCos = max(dot(giNormal, rayDir), 0.05f);
    const float candSourcePdf = candCos * (1.0f / PI);
    const float candPHat = max(candLum, 1e-5f) * candSourcePdf;
    float wSum = candPHat / candSourcePdf;
    float3 selPos = hit.hit ? hit.hitPos : (worldPos + rayDir * RESTIR_SKY_DIST);
    float3 selNormal = hit.hit ? hit.hitNormal : rayDir;
    float3 selRad = candRad;
    bool selIsSky = !hit.hit;
    float selPHat = candPHat;
    uint totalM = 1u;

    // 2. Jitter-matched temporal reservoir reuse with 2x2 fallback, plane check, solid-angle Jacobian & motion M-decay
    if ((rc.flags & RESTIR_FLAG_HISTORY_VALID) != 0u &&
        prevReservoirsSrvIndex != RESTIR_INVALID_DESCRIPTOR &&
        rc.prevTraceDepthNormalSrvIndex != RESTIR_INVALID_DESCRIPTOR) {
        float2 prevUv;
        float expectedPrevZ;
        float unjitVelPx;
        if (RestirReprojectPrevFullUvEx(rc, uv, worldPos, prevUv, expectedPrevZ, unjitVelPx)) {
            const float2 prevTraceCoord = RestirFullUvToTraceCoord(rc, prevUv);
            const int2 maxCoord = int2(rc.traceResolution) - int2(1, 1);
            const int2 nearestTpx = clamp(int2(round(prevTraceCoord)), int2(0, 0), maxCoord);
            Texture2D<uint4> prevDnTex = ResourceDescriptorHeap[rc.prevTraceDepthNormalSrvIndex];

            const float resDepthScale = (rc.resShift == 0u) ? 1.0f : ((rc.resShift == 1u) ? 1.30f : 1.65f);
            const float depthThresh = 0.045f * resDepthScale;
            const float normThresh = (rc.resShift >= 2u) ? 0.68f : ((rc.resShift == 1u) ? 0.72f : 0.78f);
            const float maxPlaneDist = max(0.08f, camDist * 0.015f);

            int2 bestTpx = nearestTpx;
            float bestPrevDepth = 0.0f;
            bool foundPrev = false;

            {
                const uint3 prevDn = prevDnTex.Load(int3(nearestTpx, 0)).xyz;
                const float pz = asfloat(prevDn.x);
                const float relZ = abs(pz - expectedPrevZ) / max(pz, 1e-4f);
                const float nd = dot(geoNormal, RestirUnpackOctNormal32(prevDn.z));
                if (pz > 0.0f && relZ < depthThresh && nd > normThresh) {
                    bestPrevDepth = pz;
                    foundPrev = true;
                }
            }

            if (!foundPrev) {
                float bestScore = -1.0f;
                const int2 baseTpx = int2(floor(prevTraceCoord));
                [unroll]
                for (int by = 0; by <= 1; ++by) {
                    [unroll]
                    for (int bx = 0; bx <= 1; ++bx) {
                        const int2 cand = clamp(baseTpx + int2(bx, by), int2(0, 0), maxCoord);
                        const uint3 prevDn = prevDnTex.Load(int3(cand, 0)).xyz;
                        const float pz = asfloat(prevDn.x);
                        if (pz <= 0.0f) continue;
                        const float relZ = abs(pz - expectedPrevZ) / max(pz, 1e-4f);
                        const float nd = dot(geoNormal, RestirUnpackOctNormal32(prevDn.z));
                        if (relZ < depthThresh && nd > normThresh) {
                            const float score = (1.0f - relZ / depthThresh) * nd;
                            if (score > bestScore) {
                                bestScore = score;
                                bestTpx = cand;
                                bestPrevDepth = pz;
                                foundPrev = true;
                            }
                        }
                    }
                }
            }

            if (foundPrev) {
                const uint2 prevFullPx = TraceToFullPx(rc, uint2(bestTpx));
                const float2 prevSampleUv = (float2(prevFullPx) + 0.5f) * rc.invFullResolution - rc.prevJitterUv;
                const float3 prevWorldPos = RestirReconstructWorldPos(prevSampleUv, bestPrevDepth, rc.prevInvViewProj);

                // Plane-distance test rejects foreground->background ghosts on silhouettes when moving!
                if (abs(dot(prevWorldPos - worldPos, geoNormal)) <= maxPlaneDist) {
                    Texture2D<uint4> prevResTex = ResourceDescriptorHeap[prevReservoirsSrvIndex];
                    RestirReservoir pr;
                    if (RestirTryLoadValidReservoir(prevResTex, bestTpx, pr)) {
                        // Keep M healthy on valid reprojected surfaces even during fast camera turns (prevents sample starvation!)
                        const float motionMaxM = lerp(float(kGiMaxTemporalM), 16.0f, saturate(unjitVelPx * 0.015f));
                        const uint prevM = min(RestirGetM(pr.radB_Flags_M), max(1u, uint(motionMaxM)));
                        const bool prevSky = RestirIsSky(pr.radB_Flags_M);
                        const float3 prevRad = RestirSoftClampRadiance(
                            RestirUnpackRadiance(pr.radRG, pr.radB_Flags_M) * rc.preExposureRatio, physGiRadClamp);
                        const float3 prevSampleNormal = RestirUnpackOctNormal32(pr.packedNormal);
                        float3 prevDir;
                        const float jac = ComputeRestirJacobianAndDir(worldPos, prevWorldPos, pr.samplePos, prevSampleNormal, prevSky, prevDir);

                        if (jac > 0.0f && dot(geoNormal, prevDir) > 0.02f) {
                            const float prevLum = RestirLuminance(prevRad);
                            const float prevPHat = EvalGiTargetPdf(prevRad, giNormal, prevDir);
                            // Cap shifted single-sample weight so dim->bright transitions cannot blow up W!
                            const float rawPerSampleW = prevPHat * min(pr.W, kGiMaxWeight) * jac;
                            const float boundedPerSampleW = min(rawPerSampleW, max(prevLum, candLum) * 3.5f + 1e-5f);
                            const float prevWeight = boundedPerSampleW * float(prevM);
                            if (prevWeight > 0.0f && !isnan(prevWeight) && !isinf(prevWeight)) {
                                wSum += prevWeight;
                                totalM += prevM;
                                if (RestirNextFloat(rng) * wSum < prevWeight) {
                                    selPos = pr.samplePos;
                                    selNormal = prevSampleNormal;
                                    selRad = prevRad;
                                    selIsSky = prevSky;
                                    selPHat = prevPHat;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    RestirReservoir finalR;
    finalR.samplePos = selPos;
    finalR.packedNormal = RestirPackOctNormal32(selNormal);
    RestirPackRadiance(selRad, selIsSky, (totalM > 0u), min(totalM, kGiMaxTemporalM), finalR.radRG, finalR.radB_Flags_M);
    finalR.W = (selPHat > 1e-6f && totalM > 0u) ? min(wSum / (selPHat * float(totalM)), kGiMaxWeight) : 0.0f;
    finalR.aux = selPHat;
    RestirStoreReservoir(outRes, tpx, finalR);
}

[numthreads(8, 8, 1)]
void RestirGiSpatialCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<RestirConstants> rc = ResourceDescriptorHeap[restirCbvIndex];
    if (dtid.x >= rc.traceResolution.x || dtid.y >= rc.traceResolution.y) {
        return;
    }

    const uint2 tpx = dtid.xy;
    RWTexture2D<float4> outGi = ResourceDescriptorHeap[outputGiUavIndex];

    Texture2D<uint4> currTgTex = ResourceDescriptorHeap[rc.currTraceDepthNormalSrvIndex];
    const uint4 tg = currTgTex.Load(int3(int2(tpx), 0));
    const float centerDepth = asfloat(tg.x);
    if (WaveActiveAllTrue(centerDepth <= 0.0f) || centerDepth <= 0.0f) {
        outGi[tpx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[rc.sceneCbvIndex];
    const uint2 fullPx = TraceToFullPx(rc, tpx);
    const float2 uv = (float2(fullPx) + 0.5f) * rc.invFullResolution;
    const float3 centerPos = RestirReconstructWorldPos(uv, centerDepth, scene.invViewProj);
    const float3 centerGeoNormal = RestirUnpackOctNormal32(tg.z);
    const float3 centerNormal = centerGeoNormal;

    Texture2D<uint4> inResTex = ResourceDescriptorHeap[currReservoirsUavOrSrvIndex];
    RestirReservoir centerR;
    const bool centerValid = RestirTryLoadValidReservoir(inResTex, int2(tpx), centerR);

    float3 sumIrradiance = float3(0.0f, 0.0f, 0.0f);
    float sumWeight = 0.0f;

    if (centerValid) {
        const bool cSky = RestirIsSky(centerR.radB_Flags_M);
        const float3 cSampleNormal = RestirUnpackOctNormal32(centerR.packedNormal);
        const float3 cRad = RestirUnpackRadiance(centerR.radRG, centerR.radB_Flags_M);
        const float3 cDir = cSky ? cSampleNormal : RestirSafeNormalize(centerR.samplePos - centerPos, centerNormal);
        const float cNdotL = max(dot(centerNormal, cDir), 0.0f);
        const float cTransfer = clamp((cNdotL * (1.0f / PI)) * min(centerR.W, kGiMaxWeight), 0.0f, 3.5f);
        const float cConf = min(float(max(RestirGetM(centerR.radB_Flags_M), 1u)), 10.0f) * 1.25f;
        sumIrradiance += (cRad * cTransfer) * cConf;
        sumWeight += cConf;
    }

    // Rao-Blackwellized 6-tap (center + 5 2-ring Poisson) spatial resolve with per-pixel rotation (zero 16x16 block flashing!)
    static const float2 kPoisson5[5] = {
        float2(-0.34f,  0.30f),
        float2( 0.40f,  0.18f),
        float2(-0.16f, -0.42f),
        float2( 0.76f,  0.46f),
        float2(-0.74f, -0.48f)
    };

    const float rotAngle = RestirBlueNoise2(tpx, rc.frameIndex, 2u).x * (2.0f * PI);
    float sRot, cRot;
    sincos(rotAngle, sRot, cRot);
    const float radiusPx = (rc.resShift == 0u) ? 13.0f : ((rc.resShift == 1u) ? 7.5f : 4.5f);
    const int2 maxCoord = int2(rc.traceResolution) - int2(1, 1);
    const float resDepthScale = (rc.resShift == 0u) ? 1.0f : ((rc.resShift == 1u) ? 1.30f : 1.65f);
    const float camDist = length(centerPos - rc.cameraPos.xyz);
    const float maxPlaneDist = max(0.08f, camDist * 0.015f);
    const float invCenterDepth = rcp(max(centerDepth, 1e-4f));
    static const float kGiExp20Log2E = -20.0f * 1.44269504089f;

    [unroll]
    for (uint i = 0u; i < 5u; ++i) {
        const float2 p = kPoisson5[i];
        const float2 offset = float2(p.x * cRot - p.y * sRot, p.x * sRot + p.y * cRot) * radiusPx;
        const int2 npx = clamp(int2(tpx) + int2(round(offset)), int2(0, 0), maxCoord);
        if (all(npx == int2(tpx))) {
            continue;
        }

        const uint4 ntg = currTgTex.Load(int3(npx, 0));
        const float nDepth = asfloat(ntg.x);
        if (nDepth <= 0.0f) {
            continue;
        }
        const float relDepth = abs(nDepth - centerDepth) * invCenterDepth;
        if (relDepth > 0.055f * resDepthScale) {
            continue;
        }
        // Single merged trace GBuffer load gives depth + shadedNormal + geoNormal + roughness in 1 cache line!
        const float3 nGeoNormal = RestirUnpackOctNormal32(ntg.z);
        const float ndot = dot(centerGeoNormal, nGeoNormal);
        if (ndot <= 0.78f) {
            continue;
        }

        RestirReservoir nr;
        if (!RestirTryLoadValidReservoir(inResTex, npx, nr)) {
            continue;
        }

        const uint2 nFullPx = TraceToFullPx(rc, uint2(npx));
        const float2 nUv = (float2(nFullPx) + 0.5f) * rc.invFullResolution;
        const float3 nPos = RestirReconstructWorldPos(nUv, nDepth, scene.invViewProj);

        // Plane-distance test stops bounce/color bleeding across 90-degree corners and box silhouettes.
        if (abs(dot(nPos - centerPos, centerGeoNormal)) > maxPlaneDist) {
            continue;
        }

        const bool nSky = RestirIsSky(nr.radB_Flags_M);
        const float3 nSampleNormal = RestirUnpackOctNormal32(nr.packedNormal);
        float3 nDir;
        const float jac = ComputeRestirJacobianAndDir(centerPos, nPos, nr.samplePos, nSampleNormal, nSky, nDir);
        if (jac <= 0.0f) {
            continue;
        }

        const float nNdotL = dot(centerNormal, nDir);
        if (nNdotL <= 0.01f) {
            continue;
        }

#if RESTIR_DXR
        if (!nSky && !TraceDxrVisibility(rc, centerPos, nr.samplePos, centerGeoNormal)) {
            continue;
        }
#endif

        const float3 nRad = RestirUnpackRadiance(nr.radRG, nr.radB_Flags_M);
        const float nTransfer = clamp((nNdotL * (1.0f / PI)) * min(nr.W, kGiMaxWeight) * jac, 0.0f, 3.5f);
        const float geoW = exp2(relDepth * kGiExp20Log2E) * saturate((ndot - 0.78f) * 4.5f);
        const float nConf = min(float(max(RestirGetM(nr.radB_Flags_M), 1u)), 10.0f) * geoW;
        if (nConf > 1e-4f) {
            sumIrradiance += (nRad * nTransfer) * nConf;
            sumWeight += nConf;
        }
    }

    float3 giIrradiance = (sumWeight > 1e-5f) ? ((sumIrradiance / sumWeight) * rc.giIntensity) : float3(0.0f, 0.0f, 0.0f);
    const float outGiMax = (scene.sun.sunIlluminanceLux > 1.0f)
        ? clamp(scene.sun.sunIlluminanceLux * rc.preExposure * (0.95f / PI), 0.45f, 2.0f)
        : 1.5f;
    giIrradiance = RestirSoftClampRadiance(giIrradiance, outGiMax);

    outGi[tpx] = float4(giIrradiance, 1.0f);
}
