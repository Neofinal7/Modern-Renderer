#include "eterna_poly_common.hlsli"

// DXR 1.1+ Inline RayQuery Ambient Occlusion (cs_6_9)
// Entry points:
//   - DxrRtaoTraceCS   : blue-noise cosine-weighted hemisphere ray trace
//   - DxrRtaoDenoiseCS : depth/normal-aware 5x5 A-Trous spatial + temporal accumulation
// Output: R8_UNORM (1.0 = unoccluded, 0.0 = occluded)

cbuffer RootConstants : register(b0) {
    uint sceneCbvIndex;
    uint eternaPolyCbvIndex;
    uint tlasSrvIndex;
    uint depthSrvIndex;
    uint gbufCSrvIndex;
    uint inputSrvIndex;
    uint historySrvIndex;
    uint outputUavIndex;
    uint frameIndex;
    uint sampleCount;
    uint radiusBits;
    uint normalBiasBits;
    uint stepWidth;
    uint temporalAlphaBits;
    uint flags; // bit 0: historyValid, bit 1: enableTemporal
    uint reserved;
};

static const uint kRtaoFlagHistoryValid   = 1u << 0u;
static const uint kRtaoFlagEnableTemporal = 1u << 1u;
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

float InterleavedGradientNoise(float2 px) {
    return frac(52.9829189f * frac(dot(px, float2(0.06711056f, 0.00583715f))));
}

float2 SpatioTemporalBlueNoise2(uint2 px, uint frame, uint sampleIdx) {
    // R2 quasi-random temporal offset combined with per-pixel IGN decorrelation
    const float2 r2Alpha = float2(0.7548776662466927f, 0.5698402909980532f);
    const float t = float((frame * 2u + sampleIdx) & 1023u);
    const float u0 = frac(InterleavedGradientNoise(float2(px)) + t * r2Alpha.x);
    const float u1 = frac(InterleavedGradientNoise(float2(px) + float2(17.0f, 59.0f)) + t * r2Alpha.y);
    return float2(u0, u1);
}

void BuildOrthonormalBasis(float3 n, out float3 tangent, out float3 bitangent) {
    const float s = (n.z >= 0.0f) ? 1.0f : -1.0f;
    const float a = -1.0f / (s + n.z);
    const float b = n.x * n.y * a;
    tangent = float3(1.0f + s * n.x * n.x * a, s * b, -s * n.x);
    bitangent = float3(b, s + n.y * n.y * a, -n.y);
}

float3 CosineSampleHemisphere(float2 u) {
    const float phi = 2.0f * PI * u.x;
    const float sinTheta = sqrt(saturate(u.y));
    const float cosTheta = sqrt(saturate(1.0f - u.y));
    return float3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
}

float3 ReconstructWorldPos(uint2 px, float depth, uint2 dims, row_major float4x4 invViewProj) {
    const float2 uv = (float2(px) + 0.5f) / float2(dims);
    const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    const float4 worldH = mul(float4(ndc, depth, 1.0f), invViewProj);
    return worldH.xyz / max(abs(worldH.w), 1e-6f);
}

[numthreads(8, 8, 1)]
void DxrRtaoTraceCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<EternaPolyFrameConstants> fc = ResourceDescriptorHeap[eternaPolyCbvIndex];
    if (dtid.x >= fc.screenWidth || dtid.y >= fc.screenHeight) {
        return;
    }

    const uint2 px = dtid.xy;
    RWTexture2D<unorm float> outAo = ResourceDescriptorHeap[outputUavIndex];

    Texture2D<float> depthTex = ResourceDescriptorHeap[depthSrvIndex];
    const float depth = depthTex.Load(int3(int2(px), 0));
    if (WaveActiveAllTrue(depth <= 0.0f) || depth <= 0.0f) {
        outAo[px] = 1.0f;
        return;
    }

    Texture2D<uint2> gbufC = ResourceDescriptorHeap[gbufCSrvIndex];
    const uint2 gc = gbufC.Load(int3(int2(px), 0));
    const float3 shadedNormal = UnpackOctNormal32(gc.x);
    const float3 geoNormal = UnpackOctNormal32(gc.y);

    ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[sceneCbvIndex];
    const float3 worldPos = ReconstructWorldPos(px, depth, uint2(fc.screenWidth, fc.screenHeight), scene.invViewProj);

    const float tMax = max(asfloat(radiusBits), 0.05f);
    const float camDist = length(worldPos - scene.cameraPos.xyz);
    const float normalBias = max(asfloat(normalBiasBits), camDist * 0.0005f);
    const uint numSamples = clamp(sampleCount, 1u, 4u);

    float3 tangent;
    float3 bitangent;
    BuildOrthonormalBasis(shadedNormal, tangent, bitangent);

    RaytracingAccelerationStructure tlas = ResourceDescriptorHeap[tlasSrvIndex];
    const float3 origin = worldPos + geoNormal * normalBias;

    float aoAccum = 0.0f;
    uint validSamples = 0u;

    [loop]
    for (uint s = 0u; s < numSamples; ++s) {
        const float2 u = SpatioTemporalBlueNoise2(px, frameIndex, s);
        const float3 localDir = CosineSampleHemisphere(u);
        float3 rayDir = normalize(localDir.x * tangent + localDir.y * bitangent + localDir.z * shadedNormal);

        // Nudge rays slightly above the geometric tangent plane rather than discarding samples
        // (discarding causes bright unoccluded fireflies at strong normal-map crevices).
        const float ndotg = dot(rayDir, geoNormal);
        if (ndotg <= 0.005f) {
            rayDir = normalize(rayDir + geoNormal * (0.02f - ndotg));
        }

        RayDesc ray;
        ray.Origin = origin;
        ray.Direction = rayDir;
        ray.TMin = 0.002f;
        ray.TMax = tMax;

        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH |
                 RAY_FLAG_CULL_NON_OPAQUE |
                 RAY_FLAG_SKIP_CLOSEST_HIT_SHADER> q;
        q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, ray);
        q.Proceed();

        aoAccum += (q.CommittedStatus() == COMMITTED_NOTHING) ? 1.0f : 0.0f;
        validSamples += 1u;
    }

    outAo[px] = (validSamples > 0u) ? (aoAccum / float(validSamples)) : 1.0f;
}

[numthreads(8, 8, 1)]
void DxrRtaoDenoiseCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<EternaPolyFrameConstants> fc = ResourceDescriptorHeap[eternaPolyCbvIndex];
    if (dtid.x >= fc.screenWidth || dtid.y >= fc.screenHeight) {
        return;
    }

    const uint2 px = dtid.xy;
    RWTexture2D<unorm float> outAo = ResourceDescriptorHeap[outputUavIndex];

    Texture2D<float> depthTex = ResourceDescriptorHeap[depthSrvIndex];
    const float centerDepth = depthTex.Load(int3(int2(px), 0));
    if (WaveActiveAllTrue(centerDepth <= 0.0f) || centerDepth <= 0.0f) {
        outAo[px] = 1.0f;
        return;
    }

    Texture2D<float> rawAoTex = ResourceDescriptorHeap[inputSrvIndex];
    Texture2D<uint2> gbufC = ResourceDescriptorHeap[gbufCSrvIndex];

    const float3 centerNormal = UnpackOctNormal32(gbufC.Load(int3(int2(px), 0)).x);
    const float centerAo = rawAoTex.Load(int3(int2(px), 0));

    // 5x5 A-Trous edge-preserving spatial filter
    static const float kKernel[5] = { 1.0f / 16.0f, 4.0f / 16.0f, 6.0f / 16.0f, 4.0f / 16.0f, 1.0f / 16.0f };
    const int step = max(int(stepWidth), 1);
    const int2 maxCoord = int2(int(fc.screenWidth) - 1, int(fc.screenHeight) - 1);

    float sumAo = centerAo * (kKernel[2] * kKernel[2]);
    float sumWeight = kKernel[2] * kKernel[2];
    float localMinAo = centerAo;
    float localMaxAo = centerAo;

    const float depthSigma = max(centerDepth * 0.05f, 1e-4f);
    const float invDepthSigma = 1.0f / depthSigma;

    [unroll]
    for (int dy = -2; dy <= 2; ++dy) {
        [unroll]
        for (int dx = -2; dx <= 2; ++dx) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            const int2 tap = clamp(int2(px) + int2(dx, dy) * step, int2(0, 0), maxCoord);
            const float tapDepth = depthTex.Load(int3(tap, 0));
            if (tapDepth <= 0.0f) {
                continue;
            }

            const float3 tapNormal = UnpackOctNormal32(gbufC.Load(int3(tap, 0)).x);
            const float tapAo = rawAoTex.Load(int3(tap, 0));

            const float wKernel = kKernel[dx + 2] * kKernel[dy + 2];
            const float wDepth = exp(-abs(tapDepth - centerDepth) * invDepthSigma);
            const float ndot = saturate(dot(centerNormal, tapNormal));
            const float n2 = ndot * ndot;
            const float n4 = n2 * n2;
            const float n8 = n4 * n4;
            const float wNormal = n8 * n8;
            const float w = wKernel * wDepth * wNormal;

            if (abs(dx) <= 1 && abs(dy) <= 1 && wDepth > 0.25f) {
                localMinAo = min(localMinAo, tapAo);
                localMaxAo = max(localMaxAo, tapAo);
            }

            sumAo += tapAo * w;
            sumWeight += w;
        }
    }

    float denoisedAo = (sumWeight > 1e-5f) ? (sumAo / sumWeight) : centerAo;

    // Optional lightweight temporal accumulation using previous viewProj reprojection
    // with neighborhood clamping to reject disocclusion ghosting.
    const bool temporalEnabled = ((flags & kRtaoFlagEnableTemporal) != 0u) &&
                                 ((flags & kRtaoFlagHistoryValid) != 0u) &&
                                 (historySrvIndex != kInvalidDescriptorIndex);
    if (temporalEnabled) {
        ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[sceneCbvIndex];
        const float3 worldPos = ReconstructWorldPos(px, centerDepth, uint2(fc.screenWidth, fc.screenHeight), scene.invViewProj);
        const float4 prevClip = mul(float4(worldPos, 1.0f), fc.prevViewProj);
        if (prevClip.w > 1e-5f) {
            const float2 prevNdc = prevClip.xy / prevClip.w;
            const float2 prevUv = float2(prevNdc.x * 0.5f + 0.5f, 0.5f - prevNdc.y * 0.5f);
            if (all(prevUv >= 0.0f) && all(prevUv <= 1.0f)) {
                const int2 prevPx = clamp(int2(prevUv * float2(fc.screenWidth, fc.screenHeight)), int2(0, 0), maxCoord);
                Texture2D<float> historyTex = ResourceDescriptorHeap[historySrvIndex];
                const float historyAo = clamp(historyTex.Load(int3(prevPx, 0)), localMinAo, localMaxAo);
                const float alpha = saturate(asfloat(temporalAlphaBits));
                denoisedAo = lerp(historyAo, denoisedAo, alpha);
            }
        }
    }

    outAo[px] = saturate(denoisedAo);
}
