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
    uint reserved[5];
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

    const float2 uv = (float2(px) + 0.5f) / float2(fc.screenWidth, fc.screenHeight);
    const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    const float4 worldH = mul(float4(ndc, depth, 1.0f), scene.invViewProj);
    const float3 worldPos = worldH.xyz / max(abs(worldH.w), 1e-6f);

    const float3 lightDir = scene.sun.sunDirection;
    float3 sunIlluminance;
    float sunSin, sunCos;
    ComputeWaveUniformSunData(scene, lightDir, sunIlluminance, sunSin, sunCos);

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
        ao);
    hdrOut[px] = float4(litRgb, 1.0f);
}
