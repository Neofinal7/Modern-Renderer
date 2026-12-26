#include "restir_common.hlsli"

// Dual-Path ReSTIR Reflections (cs_6_9):
//   - RESTIR_DXR=0 : GPU-Accelerated Conservative Max-Hi-Z GGX VNDF Raymarch + Sky-View LUT (GTX 1660 Super+)
//   - RESTIR_DXR=1 : DXR 1.1+ Inline RayQuery GGX VNDF Trace + Hybrid World-Space Hit Shading (RTX 3060+)
//
// Entry points:
//   - RestirReflInitialTemporalCS : GGX VNDF candidate trace + jitter-free bounded-PDF temporal reservoir reuse
//   - RestirReflSpatialCS         : Rao-Blackwellized lobe-weighted multi-tap spatial resolve -> raw specular radiance

cbuffer RootConstants : register(b0) {
    uint restirCbvIndex;
    uint prevReservoirsSrvIndex;
    uint currReservoirsUavOrSrvIndex;
    uint outputReflUavIndex;
    uint reserved[12];
};

static const uint kReflMaxTemporalM = 16u;
static const float kReflMaxWeight = 24.0f;
static const float kMirrorRoughnessThreshold = 0.07f;

uint2 TraceToFullPx(RestirConstants rc, uint2 tracePx) {
    return RestirTraceToFullPx(rc, tracePx);
}

[numthreads(8, 8, 1)]
void RestirReflInitialTemporalCS(uint3 dtid : SV_DispatchThreadID) {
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

    const float roughness = max(asfloat(tg.w), 0.045f);

    if (WaveActiveAllTrue(roughness > rc.reflRoughnessCutoff) || roughness > rc.reflRoughnessCutoff) {
        RestirStoreEmptyReservoir(outRes, tpx);
        return;
    }

    const uint2 fullPx = TraceToFullPx(rc, tpx);
    const float3 shadedNormal = RestirUnpackOctNormal32(tg.y);
    const float3 geoNormal = RestirUnpackOctNormal32(tg.z);

    ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[rc.sceneCbvIndex];
    const float2 uv = (float2(fullPx) + 0.5f) * rc.invFullResolution;
    const float3 worldPos = RestirReconstructWorldPos(uv, depth, scene.invViewProj);
    const float3 V = RestirSafeNormalize(rc.cameraPos.xyz - worldPos, shadedNormal);

    // 1. Sample microfacet half-vector via Heitz GGX VNDF with roughness-adaptive grazing tail trim
    //    (kills extreme grazing firefly/raindrop rays on rough cobblestone & stucco!)
    uint rng = RestirInitRng(tpx, rc.frameIndex, 509u);
    const float2 u = RestirBlueNoise2(tpx, rc.frameIndex, 5u);

    const float sampleRough = clamp(roughness, 0.045f, 0.90f);
    const float alpha = sampleRough * sampleRough;
    const float tailTrim = lerp(0.88f, 0.64f, saturate(sampleRough));

    float3 tangent, bitangent;
    RestirBuildOnb(shadedNormal, tangent, bitangent);
    const float3 Ve = float3(dot(V, tangent), dot(V, bitangent), max(dot(V, shadedNormal), 1e-4f));
    const float3 Hlocal = (sampleRough < kMirrorRoughnessThreshold)
        ? float3(0.0f, 0.0f, 1.0f)
        : RestirSampleGGXVNDF(Ve, alpha, float2(u.x * tailTrim, u.y));
    const float3 H = normalize(Hlocal.x * tangent + Hlocal.y * bitangent + Hlocal.z * shadedNormal);
    float3 rayDir = reflect(-V, H);

    const float ndotg = dot(rayDir, geoNormal);
    if (ndotg <= 0.03f) {
        rayDir = normalize(rayDir + geoNormal * (0.06f - ndotg));
    }

    const float camDist = length(worldPos - rc.cameraPos.xyz);
    const float normalBias = max(0.035f, camDist * 0.002f);
    const float3 rayOrigin = worldPos + geoNormal * normalBias;

#if RESTIR_DXR
    const RestirTraceHit hit = TraceDxrWorldRay(rc, rayOrigin, rayDir, rc.maxRayDistance * 1.5f, sampleRough, true);
#else
    const float jitter = RestirNextFloat(rng);
    const RestirTraceHit hit = TraceScreenSpaceHiZ(
        rc, scene.viewProj, scene.invViewProj, worldPos, geoNormal, rayOrigin, rayDir, rc.maxRayDistance * 1.5f, jitter, sampleRough, true, 40u);
#endif

    const float3 initRad = RestirSoftClampRadiance(hit.radiance, 48.0f);
    const bool isMirror = (sampleRough < kMirrorRoughnessThreshold);
    const float initPdf = isMirror ? 1.0f : max(RestirEvalGgxVndfPdf(shadedNormal, V, rayDir, sampleRough), 1e-4f);
    const float initLum = max(RestirLuminance(initRad), 1e-4f);
    const float initPHat = initLum * initPdf;
    float wSum = initPHat / initPdf;

    float3 selPos = hit.hit ? hit.hitPos : (worldPos + rayDir * RESTIR_SKY_DIST);
    float3 selNormal = hit.hit ? hit.hitNormal : rayDir;
    float3 selRad = initRad;
    bool selIsSky = !hit.hit;
    float selPHat = initPHat;
    float selPdf = initPdf;
    uint totalM = 1u;

    // 2. Jitter-free temporal reservoir reuse with bounded GGX PDF shift (zero static-camera texel hopping or PDF explosions!)
    const uint maxHistM = isMirror ? 10u : kReflMaxTemporalM;
    if ((rc.flags & RESTIR_FLAG_HISTORY_VALID) != 0u &&
        prevReservoirsSrvIndex != RESTIR_INVALID_DESCRIPTOR &&
        rc.prevTraceDepthNormalSrvIndex != RESTIR_INVALID_DESCRIPTOR) {
        float2 prevUv;
        float expectedPrevZ;
        if (RestirReprojectPrevFullUv(rc, uv, worldPos, prevUv, expectedPrevZ)) {
            const float2 prevTraceCoord = RestirFullUvToTraceCoord(rc, prevUv);
            const int2 prevTpx = clamp(
                int2(round(prevTraceCoord)),
                int2(0, 0),
                int2(rc.traceResolution) - int2(1, 1));
            Texture2D<uint4> prevDnTex = ResourceDescriptorHeap[rc.prevTraceDepthNormalSrvIndex];
            const uint2 prevDn = prevDnTex.Load(int3(prevTpx, 0)).xy;
            const float prevDepth = asfloat(prevDn.x);
            const float3 prevNormal = RestirUnpackOctNormal32(prevDn.y);
            const float resDepthScale = (rc.resShift == 0u) ? 1.0f : ((rc.resShift == 1u) ? 1.4f : 1.85f);
            const float relDepth = abs(prevDepth - expectedPrevZ) / max(prevDepth, 1e-4f);
            const float normalThresh = (rc.resShift >= 2u) ? 0.78f : ((rc.resShift == 1u) ? 0.82f : 0.88f);

            if (prevDepth > 0.0f && relDepth < 0.06f * resDepthScale && dot(shadedNormal, prevNormal) > normalThresh) {
                Texture2D<uint4> prevResTex = ResourceDescriptorHeap[prevReservoirsSrvIndex];
                RestirReservoir pr;
                if (RestirTryLoadValidReservoir(prevResTex, prevTpx, pr) && abs(f16tof32(asuint(pr.aux) & 0xFFFFu) - sampleRough) < 0.14f) {
                    const uint prevM = min(RestirGetM(pr.radB_Flags_M), maxHistM);
                    const bool prevSky = RestirIsSky(pr.radB_Flags_M);
                    const float3 prevRad = RestirSoftClampRadiance(
                        RestirUnpackRadiance(pr.radRG, pr.radB_Flags_M) * rc.preExposureRatio, 48.0f);
                    const float3 prevDir = prevSky
                        ? RestirUnpackOctNormal32(pr.packedNormal)
                        : RestirSafeNormalize(pr.samplePos - worldPos, rayDir);

                    const float prevPdf = isMirror
                        ? ((dot(prevDir, rayDir) > 0.96f) ? 1.0f : 0.0f)
                        : RestirEvalGgxVndfPdf(shadedNormal, V, prevDir, sampleRough);
                    const float prevLum = max(RestirLuminance(prevRad), 1e-4f);
                    const float prevPHat = prevLum * prevPdf;
                    // Bound single-sample shifted weight to prevent narrow GGX tail->peak singularity fireflies
                    const float rawPerSampleW = prevPHat * min(pr.W, kReflMaxWeight);
                    const float boundedPerSampleW = min(rawPerSampleW, max(prevLum, initLum) * 2.75f + 0.02f);
                    const float prevWeight = boundedPerSampleW * float(prevM);
                    if (prevWeight > 0.0f && !isnan(prevWeight) && !isinf(prevWeight)) {
                        wSum += prevWeight;
                        totalM += prevM;
                        if (RestirNextFloat(rng) * wSum < prevWeight) {
                            selPos = pr.samplePos;
                            selNormal = RestirUnpackOctNormal32(pr.packedNormal);
                            selRad = prevRad;
                            selIsSky = prevSky;
                            selPHat = prevPHat;
                            selPdf = prevPdf;
                        }
                    }
                }
            }
        }
    }

    RestirReservoir finalR;
    finalR.samplePos = selPos;
    finalR.packedNormal = RestirPackOctNormal32(selNormal);
    RestirPackRadiance(selRad, selIsSky, (totalM > 0u), min(totalM, maxHistM), finalR.radRG, finalR.radB_Flags_M);
    finalR.W = (selPHat > 1e-6f && totalM > 0u) ? min(wSum / (selPHat * float(totalM)), kReflMaxWeight) : 0.0f;
    // Pack f16(sampleRough) | (f16(selPdf) << 16) into aux so Spatial skips recomputing neighbor GGX PDF!
    finalR.aux = asfloat((f32tof16(sampleRough) & 0xFFFFu) | ((f32tof16(clamp(selPdf, 0.0f, 65000.0f)) & 0xFFFFu) << 16u));
    RestirStoreReservoir(outRes, tpx, finalR);
}

[numthreads(8, 8, 1)]
void RestirReflSpatialCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<RestirConstants> rc = ResourceDescriptorHeap[restirCbvIndex];
    if (dtid.x >= rc.traceResolution.x || dtid.y >= rc.traceResolution.y) {
        return;
    }

    const uint2 tpx = dtid.xy;
    RWTexture2D<float4> outRefl = ResourceDescriptorHeap[outputReflUavIndex];

    Texture2D<uint4> currTgTex = ResourceDescriptorHeap[rc.currTraceDepthNormalSrvIndex];
    const uint4 tg = currTgTex.Load(int3(int2(tpx), 0));
    const float centerDepth = asfloat(tg.x);
    if (WaveActiveAllTrue(centerDepth <= 0.0f) || centerDepth <= 0.0f) {
        outRefl[tpx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    const float roughness = max(asfloat(tg.w), 0.045f);
    if (WaveActiveAllTrue(roughness > rc.reflRoughnessCutoff) || roughness > rc.reflRoughnessCutoff) {
        outRefl[tpx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    const uint2 fullPx = TraceToFullPx(rc, tpx);
    Texture2D<uint4> inResTex = ResourceDescriptorHeap[currReservoirsUavOrSrvIndex];
    RestirReservoir centerR;
    if (!RestirTryLoadValidReservoir(inResTex, int2(tpx), centerR)) {
        outRefl[tpx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[rc.sceneCbvIndex];
    const float2 uv = (float2(fullPx) + 0.5f) * rc.invFullResolution;
    const float3 centerPos = RestirReconstructWorldPos(uv, centerDepth, scene.invViewProj);
    const float3 centerNormal = RestirUnpackOctNormal32(tg.y);
    const float3 V = RestirSafeNormalize(rc.cameraPos.xyz - centerPos, centerNormal);

    const float3 cSampleNormal = RestirUnpackOctNormal32(centerR.packedNormal);
    const float3 cRad = RestirUnpackRadiance(centerR.radRG, centerR.radB_Flags_M);
    const bool cSky = RestirIsSky(centerR.radB_Flags_M);

    const bool isMirror = (roughness < kMirrorRoughnessThreshold);
    if (isMirror) {
        // Mirror surfaces skip spatial blur for razor-sharp specular reflections
        const float3 reflOut = RestirSoftClampRadiance(cRad * clamp(centerR.W, 0.25f, 2.25f) * rc.reflIntensity, 48.0f);
        outRefl[tpx] = float4(reflOut, 1.0f);
        return;
    }

    const float sampleRough = clamp(roughness, 0.045f, 0.90f);
    const float cAlpha = max(sampleRough * sampleRough, 0.002f);
    const float cA2 = cAlpha * cAlpha;
    const float cNdotV = max(dot(centerNormal, V), 1e-4f);
    const float cG1Over4NdotV = RestirGgxG1(cNdotV, cAlpha) * rcp(max(4.0f * cNdotV, 1e-5f));
    const float cA2OverPi = cA2 * (1.0f / PI);
    const float cA2m1 = cA2 - 1.0f;
    static const float kLog2E = 1.44269504089f;

    const float3 centerDir = cSky
        ? cSampleNormal
        : RestirSafeNormalize(centerR.samplePos - centerPos, reflect(-V, centerNormal));
    const float cNdotL = dot(centerNormal, centerDir);
    float centerPdf = 0.0f;
    if (cNdotL > 1e-4f) {
        const float3 cHraw = V + centerDir;
        const float cNdotHraw = max(dot(centerNormal, cHraw), 0.0f);
        const float cNdotH2 = (cNdotHraw * cNdotHraw) * rcp(max(dot(cHraw, cHraw), 1e-8f));
        const float cD = cNdotH2 * cA2m1 + 1.0f;
        centerPdf = (cA2OverPi * rcp(max(cD * cD, 1e-6f))) * cG1Over4NdotV;
    }
    const float centerScale = clamp(centerPdf * min(centerR.W, kReflMaxWeight), 0.0f, 2.25f);
    const float3 centerEst = cRad * centerScale;
    const float centerM = min(float(max(RestirGetM(centerR.radB_Flags_M), 1u)), 8.0f);

    float3 sumRefl = centerEst * (centerM * 1.35f);
    float sumWeight = centerM * 1.35f;

    // Rao-Blackwellized 6-tap lobe-weighted spatial resolve:
    // Averages all valid lobe-compatible neighbor reservoirs instead of picking 1 stochastic winner -> kills raining noise & boiling!
    static const float2 kPoisson6[6] = {
        float2(-0.680f,  0.420f),
        float2( 0.720f,  0.350f),
        float2(-0.180f, -0.840f),
        float2( 0.560f, -0.560f),
        float2(-0.520f, -0.440f),
        float2( 0.140f,  0.790f)
    };

    const float rotAngle = RestirBlueNoise2(tpx >> 3u, rc.frameIndex, 9u).x * (2.0f * PI);
    float sRot, cRot;
    sincos(rotAngle, sRot, cRot);
    const float baseRadius = (rc.resShift == 0u) ? 10.0f : ((rc.resShift == 1u) ? 7.0f : 4.5f);
    const float radiusPx = max(2.0f, baseRadius * saturate(sampleRough * 1.35f));
    const int2 maxCoord = int2(rc.traceResolution) - int2(1, 1);
    const float resDepthScale = (rc.resShift == 0u) ? 1.0f : ((rc.resShift == 1u) ? 1.4f : 1.85f);
    const float normalThresh = lerp(0.90f, 0.74f, saturate(sampleRough * 1.25f));
    const float invCenterDepth = rcp(max(centerDepth, 1e-4f));
    const float invOneMinusNorm = rcp(max(1.0f - normalThresh, 0.05f));

#if RESTIR_DXR
    const float3 centerGeoNormal = RestirUnpackOctNormal32(tg.z);
#endif

    [unroll]
    for (uint i = 0u; i < 6u; ++i) {
        const float2 p = kPoisson6[i];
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
        if (relDepth > 0.06f * resDepthScale) {
            continue;
        }
        // Reject incompatible roughness BEFORE issuing 32-byte reservoir fetch!
        const float nRoughPre = clamp(max(asfloat(ntg.w), 0.045f), 0.045f, 0.90f);
        if (abs(nRoughPre - sampleRough) > 0.16f) {
            continue;
        }
        const float3 nNormal = RestirUnpackOctNormal32(ntg.y);
        const float ndot = dot(centerNormal, nNormal);
        if (ndot < normalThresh) {
            continue;
        }

        RestirReservoir nr;
        if (!RestirTryLoadValidReservoir(inResTex, npx, nr)) {
            continue;
        }
        const uint nAuxBits = asuint(nr.aux);
        const float nSampleRough = f16tof32(nAuxBits & 0xFFFFu);
        const float roughDiff = abs(nSampleRough - sampleRough);
        if (roughDiff > 0.16f) {
            continue;
        }

        const bool nSky = RestirIsSky(nr.radB_Flags_M);
        const float3 nSampleNormal = RestirUnpackOctNormal32(nr.packedNormal);
        float3 nDir = nSampleNormal;
        float jac = 1.0f;
        // Sky hits have Jacobian == 1.0 and skip reconstructing nPos (saves 4x4 mul + fdiv on ~35-40% of taps!)
        if (!nSky) {
            const uint2 nFullPx = TraceToFullPx(rc, uint2(npx));
            const float2 nUv = (float2(nFullPx) + 0.5f) * rc.invFullResolution;
            const float3 nPos = RestirReconstructWorldPos(nUv, nDepth, scene.invViewProj);
            jac = ComputeRestirJacobianAndDir(centerPos, nPos, nr.samplePos, nSampleNormal, false, nDir);
            if (jac <= 0.0f) {
                continue;
            }
        }

        if (dot(centerNormal, nDir) <= 1e-4f) {
            continue;
        }
        // Reuses precomputed center GGX constants + zero-rsqrt algebraic ndoth^2!
        const float3 nHraw = V + nDir;
        const float nNdotHraw = max(dot(centerNormal, nHraw), 0.0f);
        const float nNdotH2 = (nNdotHraw * nNdotHraw) * rcp(max(dot(nHraw, nHraw), 1e-8f));
        const float nDenom = nNdotH2 * cA2m1 + 1.0f;
        const float nPdf = (cA2OverPi * rcp(max(nDenom * nDenom, 1e-6f))) * cG1Over4NdotV;
        if (nPdf <= 1e-5f) {
            continue;
        }

        // Unpack neighbor's precomputed GGX PDF directly from aux (eliminates 6x sqrt + 6x fdiv + 12x rsqrt!)
        const float nOrigPdf = max(f16tof32(nAuxBits >> 16u), 1e-4f);
        const float pdfRatio = (nPdf * jac) * rcp(nOrigPdf);
        if (pdfRatio < 0.08f || pdfRatio > 4.5f) {
            continue;
        }

#if RESTIR_DXR
        if (!nSky && !TraceDxrVisibility(rc, centerPos, nr.samplePos, centerGeoNormal)) {
            continue;
        }
#endif

        const float3 nRad = RestirUnpackRadiance(nr.radRG, nr.radB_Flags_M);
        const float clampedRatio = clamp(pdfRatio, 0.30f, 2.0f);
        const float nScale = clamp(nOrigPdf * min(nr.W, kReflMaxWeight) * clampedRatio, 0.0f, 2.25f);
        const float3 nEst = nRad * nScale;

        // Single exp2 + zero-log2 symmetric ratio weight!
        const float rPdf = min(pdfRatio, rcp(pdfRatio));
        const float combExp = -relDepth * (16.0f * kLog2E) - roughDiff * (10.0f * kLog2E);
        const float geoW = exp2(combExp) * rPdf * saturate((ndot - normalThresh) * invOneMinusNorm);
        const float nConf = min(float(max(RestirGetM(nr.radB_Flags_M), 1u)), 8.0f) * geoW;
        if (nConf > 1e-4f) {
            sumRefl += nEst * nConf;
            sumWeight += nConf;
        }
    }

    float3 reflRadiance = (sumWeight > 1e-5f) ? ((sumRefl / sumWeight) * rc.reflIntensity) : float3(0.0f, 0.0f, 0.0f);
    reflRadiance = RestirSoftClampRadiance(reflRadiance, 48.0f);

    outRefl[tpx] = float4(reflRadiance, 1.0f);
}
