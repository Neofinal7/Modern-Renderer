#include "eterna_poly_common.hlsli"

// DXR 1.1+ Inline RayQuery Contact Shadows (cs_6_9)
// Output: R8_UNORM (1.0 = lit, 0.0 = occluded)

cbuffer RootConstants : register(b0) {
    uint sceneCbvIndex;
    uint eternaPolyCbvIndex;
    uint tlasSrvIndex;
    uint depthSrvIndex;
    uint gbufCSrvIndex;
    uint sunShadowMaskSrvIndex;
    uint outputUavIndex;
    uint rayMaxDistanceBits;
    uint normalBiasBits;
    uint rayOriginBiasBits;
    uint flags; // bit 0: enable sun shadow mask early-out
    uint reserved[5];
};

static const uint kContactShadowFlagSunMaskEarlyOut = 1u << 0u;
static const uint kInvalidDescriptorIndex = 0xFFFFFFFFu;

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
void DxrContactShadowCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<EternaPolyFrameConstants> fc = ResourceDescriptorHeap[eternaPolyCbvIndex];
    if (dtid.x >= fc.screenWidth || dtid.y >= fc.screenHeight) {
        return;
    }

    const uint2 px = dtid.xy;
    RWTexture2D<unorm float> outMask = ResourceDescriptorHeap[outputUavIndex];

    Texture2D<float> depthTex = ResourceDescriptorHeap[depthSrvIndex];
    const float depth = depthTex.Load(int3(int2(px), 0));

    // Early-out: sky pixels (reverse-Z depth <= 0)
    if (WaveActiveAllTrue(depth <= 0.0f) || depth <= 0.0f) {
        outMask[px] = 1.0f;
        return;
    }

    // Early-out: pixels already in full sun shadow
    const bool useSunMask = ((flags & kContactShadowFlagSunMaskEarlyOut) != 0u) &&
                            (sunShadowMaskSrvIndex != kInvalidDescriptorIndex);
    if (useSunMask) {
        Texture2D<float> sunShadowTex = ResourceDescriptorHeap[sunShadowMaskSrvIndex];
        const float sunShadow = sunShadowTex.Load(int3(int2(px), 0));
        if (sunShadow <= 0.001f) {
            outMask[px] = 0.0f;
            return;
        }
    }

    Texture2D<uint2> gbufC = ResourceDescriptorHeap[gbufCSrvIndex];
    const uint2 gc = gbufC.Load(int3(int2(px), 0));
    const float3 shadedNormal = UnpackOctNormal32(gc.x);
    const float3 geoNormal = UnpackOctNormal32(gc.y);

    ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[sceneCbvIndex];
    if (scene.sun.sunIlluminanceLux <= 0.0f) {
        outMask[px] = 1.0f;
        return;
    }
    const float3 sunDir = normalize(scene.sun.sunDirection);

    // Early-out: back-facing relative to sun
    if (dot(shadedNormal, sunDir) <= 0.0f) {
        outMask[px] = 0.0f;
        return;
    }

    const float2 uv = (float2(px) + 0.5f) / float2(fc.screenWidth, fc.screenHeight);
    const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    const float4 worldH = mul(float4(ndc, depth, 1.0f), scene.invViewProj);
    const float3 worldPos = worldH.xyz / max(abs(worldH.w), 1e-6f);

    const float camDist = length(worldPos - scene.cameraPos.xyz);
    const float normalBias = max(asfloat(normalBiasBits), camDist * 0.0005f);
    const float originBias = max(asfloat(rayOriginBiasBits), camDist * 0.0002f);
    const float tMax = max(asfloat(rayMaxDistanceBits), 0.01f);

    RayDesc ray;
    ray.Origin = worldPos + geoNormal * normalBias + sunDir * originBias;
    ray.Direction = sunDir;
    ray.TMin = 0.001f;
    ray.TMax = tMax;

    RaytracingAccelerationStructure tlas = ResourceDescriptorHeap[tlasSrvIndex];
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH |
             RAY_FLAG_CULL_NON_OPAQUE |
             RAY_FLAG_SKIP_CLOSEST_HIT_SHADER> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, ray);
    q.Proceed();

    const float visibility = (q.CommittedStatus() == COMMITTED_NOTHING) ? 1.0f : 0.0f;
    outMask[px] = visibility;
}
