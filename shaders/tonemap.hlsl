#include "hdr_common.hlsli"

cbuffer RootConstants : register(b0) {
    uint  hdrSrvIndex;
    uint  ldrUavIndex;
    uint  bloomSrvIndex;
    uint  exposureSrvIndex;
    uint  linearClampSamplerIndex;
    uint  width;
    uint  height;
    uint  tonemapOperator;
    uint  flags;
    float bloomIntensity;
    float manualExposure;
    uint  reserved0;
    uint4 reserved1;
};

// Troy Sobotka / Benjamin Wrensch AgX inset/outset matrices (row-major HLSL for mul(M, v)).
static const float3x3 AgxInsetMat = {
    { 0.842479062253094f,  0.0784335999999992f, 0.0792237451477643f },
    { 0.0423282422610123f, 0.878468636469772f,  0.0791661274605434f },
    { 0.0423756549057051f, 0.0784336f,          0.879142973793104f  },
};

static const float3x3 AgxOutsetMat = {
    {  1.19687900512017f,   -0.0980208811401368f, -0.0990297440797205f },
    { -0.0528968517574562f,  1.15190312990417f,   -0.0989611768448433f },
    { -0.0529716355144438f, -0.0980434501171241f,  1.15107367264116f   },
};

float3 AgxDefaultContrastApprox(float3 x) {
    const float3 x2 = x * x;
    const float3 x4 = x2 * x2;
    return + 15.5f     * x4 * x2
           - 40.14f    * x4 * x
           + 31.96f    * x4
           - 6.868f    * x2 * x
           + 0.4298f   * x2
           + 0.1191f   * x
           - 0.00232f;
}

float3 AgxTonemap(float3 color, bool punchy) {
    static const float minEv = -12.47393f;
    static const float maxEv =   4.026069f;

    float3 val = mul(AgxInsetMat, max(color, 0.0f));
    val = clamp(log2(max(val, 1e-10f)), minEv, maxEv);
    val = (val - minEv) / (maxEv - minEv);

    val = saturate(AgxDefaultContrastApprox(val));

    if (punchy) {
        val = pow(max(val, 0.0f), 1.35f);
        const float luma = Rec709Luminance(val);
        val = luma + 1.4f * (val - luma);
    }

    val = mul(AgxOutsetMat, val);
    // Linearize AgX's 2.2-encoded output before the unified LinearToSrgb pass.
    return saturate(pow(max(val, 0.0f), 2.2f));
}

// Khronos PBR Neutral tone mapper (2024 specification).
float3 KhronosPbrNeutral(float3 color) {
    color = max(color, 0.0f);
    static const float startCompression = 0.8f - 0.04f;
    static const float desaturation = 0.15f;

    const float x = min(color.r, min(color.g, color.b));
    const float offset = (x < 0.08f) ? (x - 6.25f * x * x) : 0.04f;
    color -= offset;

    const float peak = max(color.r, max(color.g, color.b));
    if (peak < startCompression) {
        return saturate(color);
    }

    const float d = 1.0f - startCompression;
    const float newPeak = 1.0f - d * d / (peak + d - startCompression);
    color *= (newPeak / peak);

    const float g = 1.0f - 1.0f / (desaturation * (peak - newPeak) + 1.0f);
    return saturate(lerp(color, newPeak.xxx, g));
}

// Stephen Hill ACES RRT+ODT fit (sRGB/Rec.709 -> D65->D60 -> AP1 -> RRT+ODT -> sRGB/Rec.709)
static const float3x3 ACESInputMat = {
    { 0.59719f, 0.35458f, 0.04823f },
    { 0.07600f, 0.90834f, 0.01566f },
    { 0.02840f, 0.13383f, 0.83777f },
};

static const float3x3 ACESOutputMat = {
    {  1.60475f, -0.53108f, -0.07367f },
    { -0.10208f,  1.10813f, -0.00605f },
    { -0.00327f, -0.07276f,  1.07602f },
};

float3 RRTAndODTFit(float3 v) {
    const float3 a = v * (v + 0.0245786f) - 0.000090537f;
    const float3 b = v * (0.983729f * v + 0.4329510f) + 0.238081f;
    return a / b;
}

float3 ACESFitted(float3 color) {
    color = mul(ACESInputMat, max(color, 0.0f));
    color = RRTAndODTFit(color);
    color = mul(ACESOutputMat, color);
    return saturate(color);
}

float3 LinearToSrgb(float3 color) {
    const float3 c = saturate(color);
    const float3 lo = c * 12.92f;
    const float3 hi = 1.055f * pow(max(c, 1e-6f), 1.0f / 2.4f) - 0.055f;
    return select(c <= 0.0031308f, lo, hi);
}

// Interleaved gradient noise (Jorge Jimenez) for 8-bit output dithering.
float Dither01(float2 pixel) {
    return frac(52.9829189f * frac(dot(pixel, float2(0.06711056f, 0.00583715f))));
}

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= width || dtid.y >= height) {
        return;
    }

    Texture2D<float4> hdrInput = ResourceDescriptorHeap[hdrSrvIndex];
    RWTexture2D<float4> ldrOutput = ResourceDescriptorHeap[ldrUavIndex];

    const float3 rawHdr = hdrInput.Load(int3(dtid.xy, 0)).rgb;
    const float3 hdrColor = select(isfinite(rawHdr), max(rawHdr, 0.0f), float3(0.0f, 0.0f, 0.0f));

    float3 tonemapped;
    if ((flags & kTonemapFlagBypass) != 0u) {
        tonemapped = saturate(hdrColor);
    } else {
        float exposureMult = manualExposure;
        if (exposureSrvIndex != 0xFFFFFFFFu) {
            StructuredBuffer<GpuExposureState> exposureBuf = ResourceDescriptorHeap[exposureSrvIndex];
            exposureMult = exposureBuf[0].exposureMultiplier;
        }

        float3 color = hdrColor * exposureMult;

        if ((flags & kTonemapFlagEnableBloom) != 0u && bloomSrvIndex != 0xFFFFFFFFu) {
            Texture2D<float4> bloomTex = ResourceDescriptorHeap[bloomSrvIndex];
            SamplerState linearClamp = SamplerDescriptorHeap[linearClampSamplerIndex];
            const float2 uv = (float2(dtid.xy) + 0.5f) / float2(width, height);
            const float3 bloomSample = max(bloomTex.SampleLevel(linearClamp, uv, 0.0f).rgb, 0.0f);
            color = lerp(color, bloomSample, saturate(bloomIntensity));
        }

        switch (tonemapOperator) {
        case kTonemapOpAgx:
            tonemapped = AgxTonemap(color, false);
            break;
        case kTonemapOpAgxPunchy:
            tonemapped = AgxTonemap(color, true);
            break;
        case kTonemapOpPbrNeutral:
            tonemapped = KhronosPbrNeutral(color);
            break;
        case kTonemapOpAcesFitted:
        default:
            tonemapped = ACESFitted(color);
            break;
        }
    }

    // Triangular-PDF IGN dither in display space to break up 8-bit banding in smooth gradients.
    const float dither = (Dither01(float2(dtid.xy)) + Dither01(float2(dtid.xy) + float2(17.0f, 59.0f)) - 1.0f) * (1.0f / 255.0f);
    const float3 displayColor = saturate(LinearToSrgb(tonemapped) + dither);
    ldrOutput[dtid.xy] = float4(displayColor, 1.0f);
}
