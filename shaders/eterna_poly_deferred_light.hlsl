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
    uint reserved[8];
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
    RWTexture2D<float4> hdrOut = ResourceDescriptorHeap[hdrUavIndex];
    ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[sceneCbvIndex];

    const float4 gb = gbufB.Load(int3(int2(px), 0));
    const uint2  gc = gbufC.Load(int3(int2(px), 0));
    const float  sunShadow = sunShadowTex.Load(int3(int2(px), 0));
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
        sunShadow);
    hdrOut[px] = float4(litRgb, 1.0f);
}
