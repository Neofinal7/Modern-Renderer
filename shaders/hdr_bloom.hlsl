#include "hdr_common.hlsli"

cbuffer RootConstants : register(b0) {
    uint  srcSrvIndex;
    uint  srcHighSrvIndex;
    uint  dstUavIndex;
    uint  exposureSrvIndex;
    uint  linearClampSamplerIndex;
    uint  srcWidth;
    uint  srcHeight;
    uint  dstWidth;
    uint  dstHeight;
    uint  isFirstMip;
    float filterRadius;
    float scatter;
    float fireflyMax;
    uint3 reserved0;
};

float3 SanitizeAndClampFirefly(float3 c, float exposureMult, float maxLuma) {
    const float3 safe = select(isfinite(c), max(c, 0.0f), float3(0.0f, 0.0f, 0.0f));
    float3 exposed = safe * exposureMult;
    const float luma = Rec709Luminance(exposed);
    if (luma > maxLuma && luma > 1e-6f) {
        exposed *= (maxLuma / luma);
    }
    return exposed;
}

float KarisWeight(float3 c, float baseWeight) {
    return baseWeight / (1.0f + Rec709Luminance(c));
}

[numthreads(8, 8, 1)]
void BloomDownsampleCS(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= dstWidth || dtid.y >= dstHeight) {
        return;
    }

    Texture2D<float4> srcTex = ResourceDescriptorHeap[srcSrvIndex];
    RWTexture2D<float4> dstTex = ResourceDescriptorHeap[dstUavIndex];
    SamplerState linearClamp = SamplerDescriptorHeap[linearClampSamplerIndex];

    const float2 uv = (float2(dtid.xy) + 0.5f) / float2(dstWidth, dstHeight);
    const float2 texel = 1.0f / float2(srcWidth, srcHeight);

    // Jimenez 2014 13-tap filter footprint (direct hardware-bilinear L1 texture cache fetches).
    float3 a = srcTex.SampleLevel(linearClamp, uv + float2(-2.0f,  2.0f) * texel, 0.0f).rgb;
    float3 b = srcTex.SampleLevel(linearClamp, uv + float2( 0.0f,  2.0f) * texel, 0.0f).rgb;
    float3 c = srcTex.SampleLevel(linearClamp, uv + float2( 2.0f,  2.0f) * texel, 0.0f).rgb;

    float3 d = srcTex.SampleLevel(linearClamp, uv + float2(-2.0f,  0.0f) * texel, 0.0f).rgb;
    float3 e = srcTex.SampleLevel(linearClamp, uv,                                 0.0f).rgb;
    float3 f = srcTex.SampleLevel(linearClamp, uv + float2( 2.0f,  0.0f) * texel, 0.0f).rgb;

    float3 g = srcTex.SampleLevel(linearClamp, uv + float2(-2.0f, -2.0f) * texel, 0.0f).rgb;
    float3 h = srcTex.SampleLevel(linearClamp, uv + float2( 0.0f, -2.0f) * texel, 0.0f).rgb;
    float3 i = srcTex.SampleLevel(linearClamp, uv + float2( 2.0f, -2.0f) * texel, 0.0f).rgb;

    float3 j = srcTex.SampleLevel(linearClamp, uv + float2(-1.0f,  1.0f) * texel, 0.0f).rgb;
    float3 k = srcTex.SampleLevel(linearClamp, uv + float2( 1.0f,  1.0f) * texel, 0.0f).rgb;
    float3 l = srcTex.SampleLevel(linearClamp, uv + float2(-1.0f, -1.0f) * texel, 0.0f).rgb;
    float3 m = srcTex.SampleLevel(linearClamp, uv + float2( 1.0f, -1.0f) * texel, 0.0f).rgb;

    float3 result = float3(0.0f, 0.0f, 0.0f);
    if (isFirstMip != 0u) {
        float exposureMult = 1.0f;
        if (exposureSrvIndex != 0xFFFFFFFFu) {
            if (WaveIsFirstLane()) {
                StructuredBuffer<GpuExposureState> exposureBuf = ResourceDescriptorHeap[exposureSrvIndex];
                exposureMult = exposureBuf[0].exposureMultiplier;
            }
            exposureMult = WaveReadLaneFirst(exposureMult);
        }

        a = SanitizeAndClampFirefly(a, exposureMult, fireflyMax);
        b = SanitizeAndClampFirefly(b, exposureMult, fireflyMax);
        c = SanitizeAndClampFirefly(c, exposureMult, fireflyMax);
        d = SanitizeAndClampFirefly(d, exposureMult, fireflyMax);
        e = SanitizeAndClampFirefly(e, exposureMult, fireflyMax);
        f = SanitizeAndClampFirefly(f, exposureMult, fireflyMax);
        g = SanitizeAndClampFirefly(g, exposureMult, fireflyMax);
        h = SanitizeAndClampFirefly(h, exposureMult, fireflyMax);
        i = SanitizeAndClampFirefly(i, exposureMult, fireflyMax);
        j = SanitizeAndClampFirefly(j, exposureMult, fireflyMax);
        k = SanitizeAndClampFirefly(k, exposureMult, fireflyMax);
        l = SanitizeAndClampFirefly(l, exposureMult, fireflyMax);
        m = SanitizeAndClampFirefly(m, exposureMult, fireflyMax);

        const float3 g0 = (j + k + l + m) * 0.25f;
        const float3 g1 = (a + b + d + e) * 0.25f;
        const float3 g2 = (b + c + e + f) * 0.25f;
        const float3 g3 = (d + e + g + h) * 0.25f;
        const float3 g4 = (e + f + h + i) * 0.25f;

        const float w0 = KarisWeight(g0, 0.5f);
        const float w1 = KarisWeight(g1, 0.125f);
        const float w2 = KarisWeight(g2, 0.125f);
        const float w3 = KarisWeight(g3, 0.125f);
        const float w4 = KarisWeight(g4, 0.125f);

        result = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / max(w0 + w1 + w2 + w3 + w4, 1e-6f);
    } else {
        result = e * 0.125f
               + (a + c + g + i) * 0.03125f
               + (b + d + f + h) * 0.0625f
               + (j + k + l + m) * 0.125f;
    }

    dstTex[dtid.xy] = float4(max(result, 0.0f), 1.0f);
}

[numthreads(8, 8, 1)]
void BloomUpsampleCS(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= dstWidth || dtid.y >= dstHeight) {
        return;
    }

    Texture2D<float4> srcLow = ResourceDescriptorHeap[srcSrvIndex];
    Texture2D<float4> srcHigh = ResourceDescriptorHeap[srcHighSrvIndex];
    RWTexture2D<float4> dstTex = ResourceDescriptorHeap[dstUavIndex];
    SamplerState linearClamp = SamplerDescriptorHeap[linearClampSamplerIndex];

    const float2 uv = (float2(dtid.xy) + 0.5f) / float2(dstWidth, dstHeight);
    const float2 r = float2(filterRadius, filterRadius) / float2(srcWidth, srcHeight);

    const float3 a = srcLow.SampleLevel(linearClamp, uv + float2(-r.x,  r.y), 0.0f).rgb;
    const float3 b = srcLow.SampleLevel(linearClamp, uv + float2( 0.0f,  r.y), 0.0f).rgb;
    const float3 c = srcLow.SampleLevel(linearClamp, uv + float2( r.x,  r.y), 0.0f).rgb;

    const float3 d = srcLow.SampleLevel(linearClamp, uv + float2(-r.x,  0.0f), 0.0f).rgb;
    const float3 e = srcLow.SampleLevel(linearClamp, uv,                       0.0f).rgb;
    const float3 f = srcLow.SampleLevel(linearClamp, uv + float2( r.x,  0.0f), 0.0f).rgb;

    const float3 g = srcLow.SampleLevel(linearClamp, uv + float2(-r.x, -r.y), 0.0f).rgb;
    const float3 h = srcLow.SampleLevel(linearClamp, uv + float2( 0.0f, -r.y), 0.0f).rgb;
    const float3 i = srcLow.SampleLevel(linearClamp, uv + float2( r.x, -r.y), 0.0f).rgb;

    const float3 tentLow = (e * 4.0f + (b + d + f + h) * 2.0f + (a + c + g + i)) * (1.0f / 16.0f);
    const float3 high = max(srcHigh.Load(int3(dtid.xy, 0)).rgb, 0.0f);
    const float3 combined = lerp(high, max(tentLow, 0.0f), saturate(scatter));

    dstTex[dtid.xy] = float4(combined, 1.0f);
}
