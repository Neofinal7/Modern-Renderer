#include "eterna_poly_pbr.hlsli"

cbuffer RootConstants : register(b0) {
    uint sceneCbvIndex;
    uint eternaPolyCbvIndex;
    uint depthSrvIndex;
    uint hdrUavIndex;
    uint gbufASrvIndex;
    uint gbufBSrvIndex;
    uint gbufCSrvIndex;
    uint sunShadowSrvIndex;
    uint aoSrvIndex;
    uint contactShadowSrvIndex;
    uint viewMode;
    uint restirGiSrvIndex;
    uint restirReflSrvIndex;
    uint restirTraceDnSrvIndex;
    uint restirFlags; // bits [1:0]: resShift (0 = Full, 1 = Half, 2 = Quarter)
    uint reserved0;
};

float3 UnpackOctNormal32(uint packed) {
    int2 q;
    q.x = int(packed << 16u) >> 16;
    q.y = int(packed) >> 16;
    float2 f = clamp(float2(q) * (1.0f / 32767.0f), -1.0f, 1.0f);
    float3 n = float3(f.x, f.y, 1.0f - abs(f.x) - abs(f.y));
    const float t = saturate(-n.z);
    n.x += (n.x >= 0.0f) ? -t : t;
    n.y += (n.y >= 0.0f) ? -t : t;
    return normalize(n);
}

// Inline 2x2 depth+normal-aware bilateral upsample for Half-Res (shift=1) and Quarter-Res (shift=2) ReSTIR GI / Reflections
float4 SampleRestirBilateral(
    uint texSrvIndex,
    uint traceDnSrvIndex,
    uint2 fullPx,
    uint2 fullDims,
    float fullDepth,
    float3 fullNormal,
    uint resShift,
    bool skipInvalidAlpha)
{
    Texture2D<float4> srcTex = ResourceDescriptorHeap[texSrvIndex];
    if (resShift == 0u || traceDnSrvIndex == 0xFFFFFFFFu) {
        return srcTex.Load(int3(int2(fullPx), 0));
    }

    const int2 traceDims = max(int2(fullDims >> resShift), int2(1, 1));
    const float invScale = 1.0f / float(1u << resShift);
    const float subOff = (resShift >= 2u) ? 1.0f : 0.0f;
    // Map fullPx back onto the exact canonical trace texel grid
    const float2 traceF = (float2(fullPx) - subOff) * invScale;
    const int2 baseCoord = int2(floor(traceF));
    const float2 fracCoord = saturate(traceF - float2(baseCoord));

    Texture2D<uint4> dnTex = ResourceDescriptorHeap[traceDnSrvIndex];
    const float depthSigma = max(fullDepth * ((resShift >= 2u) ? 0.085f : 0.055f), 1e-4f);
    const float invDepthSigma = 1.0f / depthSigma;

    float4 sumVal = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float sumW = 0.0f;
    float4 bestFallback = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float bestGeoScore = -1.0f;

    [unroll]
    for (int dy = 0; dy <= 1; ++dy) {
        [unroll]
        for (int dx = 0; dx <= 1; ++dx) {
            const int2 tc = clamp(baseCoord + int2(dx, dy), int2(0, 0), traceDims - int2(1, 1));
            const float wx = (dx == 0) ? (1.0f - fracCoord.x) : fracCoord.x;
            const float wy = (dy == 0) ? (1.0f - fracCoord.y) : fracCoord.y;
            const float wBilin = wx * wy;

            const float4 s = srcTex.Load(int3(tc, 0));
            if (skipInvalidAlpha && s.a <= 0.01f) {
                continue;
            }
            const uint2 dn = dnTex.Load(int3(tc, 0)).xy;
            const float tapZ = asfloat(dn.x);
            if (tapZ <= 0.0f) {
                continue;
            }

            const float3 tapN = UnpackOctNormal32(dn.y);
            const float wDepth = exp(-abs(tapZ - fullDepth) * invDepthSigma);
            const float ndot = saturate(dot(fullNormal, tapN));
            const float n2 = ndot * ndot;
            // Softer normal stopping at Half/Quarter res prevents blocky 4x4 snapping on normal-mapped cobblestone & brick
            const float wNorm = (resShift >= 2u) ? (n2 * ndot + 0.02f) : (n2 * n2 + 0.01f);
            const float geoScore = wDepth * wNorm;
            if (geoScore > bestGeoScore) {
                bestGeoScore = geoScore;
                bestFallback = s;
            }

            const float w = wBilin * geoScore;
            sumVal += s * w;
            sumW += w;
        }
    }

    return (sumW > 1e-4f) ? (sumVal / sumW) : bestFallback;
}

[numthreads(8, 8, 1)]
void DeferredLightCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<EternaPolyFrameConstants> fc = ResourceDescriptorHeap[eternaPolyCbvIndex];
    if (dtid.x >= fc.screenWidth || dtid.y >= fc.screenHeight) {
        return;
    }

    const uint2 px = dtid.xy;
    Texture2D<float> depthTex = ResourceDescriptorHeap[depthSrvIndex];
    const float depth = depthTex.Load(int3(int2(px), 0));
    RWTexture2D<float4> hdrOut = ResourceDescriptorHeap[hdrUavIndex];

    // Debug view modes for Ambient Occlusion (denoised/raw) and Contact Shadows.
    // Handle sky (depth <= 0) and unlit pixels explicitly so stale HDR / emissive values do not bleed through.
    if (viewMode == 16u || viewMode == 17u) {
        float aoVis = 1.0f;
        if (depth > 0.0f && aoSrvIndex != 0xFFFFFFFFu) {
            Texture2D<float> aoTex = ResourceDescriptorHeap[aoSrvIndex];
            aoVis = saturate(aoTex.Load(int3(int2(px), 0)).r);
        }
        hdrOut[px] = float4(aoVis, aoVis, aoVis, 1.0f);
        return;
    }
    if (viewMode == 18u) {
        float csVis = 1.0f;
        if (depth > 0.0f && contactShadowSrvIndex != 0xFFFFFFFFu) {
            Texture2D<float> contactTex = ResourceDescriptorHeap[contactShadowSrvIndex];
            csVis = saturate(contactTex.Load(int3(int2(px), 0)).r);
        }
        hdrOut[px] = float4(csVis, csVis, csVis, 1.0f);
        return;
    }

    const uint restirResShift = restirFlags & 3u;
    const bool hasRestirGi = (restirGiSrvIndex != 0xFFFFFFFFu);
    const bool hasRestirRefl = (restirReflSrvIndex != 0xFFFFFFFFu);

    // Debug view modes for ReSTIR GI (19) and ReSTIR Reflections (20)
    if (viewMode == 19u || viewMode == 20u) {
        if (depth <= 0.0f) {
            hdrOut[px] = float4(0.0f, 0.0f, 0.0f, 1.0f);
            return;
        }
        Texture2D<uint2> gbufC = ResourceDescriptorHeap[gbufCSrvIndex];
        const float3 shadedNormal = UnpackOctNormal32(gbufC.Load(int3(int2(px), 0)).x);
        float3 visColor = float3(0.0f, 0.0f, 0.0f);
        if (viewMode == 19u && hasRestirGi) {
            visColor = SampleRestirBilateral(
                restirGiSrvIndex, restirTraceDnSrvIndex, px, uint2(fc.screenWidth, fc.screenHeight),
                depth, shadedNormal, restirResShift, false).rgb;
        } else if (viewMode == 20u && hasRestirRefl) {
            Texture2D<float4> gbufA = ResourceDescriptorHeap[gbufASrvIndex];
            const float rough = max(gbufA.Load(int3(int2(px), 0)).a, 0.045f);
            const float4 reflS = SampleRestirBilateral(
                restirReflSrvIndex, restirTraceDnSrvIndex, px, uint2(fc.screenWidth, fc.screenHeight),
                depth, shadedNormal, restirResShift, true);
            float3 fallbackSpec = float3(0.0f, 0.0f, 0.0f);
            if (hasRestirGi) {
                fallbackSpec = SampleRestirBilateral(
                    restirGiSrvIndex, restirTraceDnSrvIndex, px, uint2(fc.screenWidth, fc.screenHeight),
                    depth, shadedNormal, restirResShift, false).rgb;
            }
            const float roughBlend = smoothstep(0.74f, 0.94f, rough);
            const float reflWeight = saturate(reflS.a) * (1.0f - roughBlend);
            visColor = lerp(fallbackSpec, reflS.rgb, reflWeight);
        }
        hdrOut[px] = float4(min(max(visColor, 0.0f), kFp16SafeMax), 1.0f);
        return;
    }

    if (WaveActiveAllTrue(depth <= 0.0f) || depth <= 0.0f) {
        return;
    }

    Texture2D<float4> gbufA = ResourceDescriptorHeap[gbufASrvIndex];
    const float4 ga = gbufA.Load(int3(int2(px), 0));
    if (WaveActiveAllTrue(ga.a <= 0.0f) || ga.a <= 0.0f) {
        return;
    }

    Texture2D<float4> gbufB = ResourceDescriptorHeap[gbufBSrvIndex];
    Texture2D<uint2>  gbufC = ResourceDescriptorHeap[gbufCSrvIndex];
    Texture2D<float>  sunShadowTex = ResourceDescriptorHeap[sunShadowSrvIndex];
    ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[sceneCbvIndex];

    float ao = 1.0f;
    if (aoSrvIndex != 0xFFFFFFFFu) {
        Texture2D<float> aoTex = ResourceDescriptorHeap[aoSrvIndex];
        ao = saturate(aoTex.Load(int3(int2(px), 0)).r);
    }
    float contactShadow = 1.0f;
    if (contactShadowSrvIndex != 0xFFFFFFFFu) {
        Texture2D<float> contactTex = ResourceDescriptorHeap[contactShadowSrvIndex];
        contactShadow = saturate(contactTex.Load(int3(int2(px), 0)).r);
    }

    const float4 gb = gbufB.Load(int3(int2(px), 0));
    const uint2  gc = gbufC.Load(int3(int2(px), 0));
    // Use min() instead of multiply to avoid double-darkening soft sun shadow penumbrae.
    const float  sunShadow = min(sunShadowTex.Load(int3(int2(px), 0)), contactShadow);
    const float3 emissive = hdrOut[px].rgb;

    const float3 diffuseBase = ga.rgb;
    const float  roughness   = max(ga.a, 0.045f);
    const float3 f0          = gb.rgb;
    const float  f90         = gb.a;
    const float3 shadedNormal = UnpackOctNormal32(gc.x);
    const float3 geoNormal    = UnpackOctNormal32(gc.y);

    float3 restirGiPreExp = float3(0.0f, 0.0f, 0.0f);
    if (hasRestirGi) {
        restirGiPreExp = SampleRestirBilateral(
            restirGiSrvIndex, restirTraceDnSrvIndex, px, uint2(fc.screenWidth, fc.screenHeight),
            depth, shadedNormal, restirResShift, false).rgb;
    }

    float4 restirReflPreExp = float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (hasRestirRefl) {
        restirReflPreExp = SampleRestirBilateral(
            restirReflSrvIndex, restirTraceDnSrvIndex, px, uint2(fc.screenWidth, fc.screenHeight),
            depth, shadedNormal, restirResShift, true);
    }

    const float2 uv = (float2(px) + 0.5f) / float2(fc.screenWidth, fc.screenHeight);
    const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    const float4 worldH = mul(float4(ndc, depth, 1.0f), scene.invViewProj);
    const float3 worldPos = worldH.xyz / max(abs(worldH.w), 1e-6f);

    const float3 lightDir = scene.sun.sunDirection;
    float3 sunIlluminance;
    float sunSin, sunCos;
    ComputeWaveUniformSunData(scene, lightDir, sunIlluminance, sunSin, sunCos);

    const uint localContactDepthSrv = (contactShadowSrvIndex != 0xFFFFFFFFu) ? depthSrvIndex : 0xFFFFFFFFu;
    const float3 litRgb = EvaluateEternaPolyPbrLitWithSunShadow(
        scene,
        diffuseBase,
        f0,
        f90,
        roughness,
        shadedNormal,
        geoNormal,
        emissive,
        worldPos,
        float2(px),
        lightDir,
        sunIlluminance,
        sunSin,
        sunCos,
        sunShadow,
        ao,
        hasRestirGi,
        restirGiPreExp,
        hasRestirRefl,
        restirReflPreExp,
        localContactDepthSrv,
        uint2(fc.screenWidth, fc.screenHeight));
    hdrOut[px] = float4(litRgb, 1.0f);
}
