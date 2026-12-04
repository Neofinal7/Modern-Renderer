cbuffer RootConstants : register(b0) {
    uint  hdrSrvIndex;
    uint  ldrUavIndex;
    uint  width;
    uint  height;
    float exposure;
    uint  bypassTonemap;
    uint2 reserved0;
    uint4 reserved1;
    uint4 reserved2;
};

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

    const float3 hdrColor = max(hdrInput.Load(int3(dtid.xy, 0)).rgb, 0.0f);
    const float3 tonemapped = (bypassTonemap != 0u)
        ? saturate(hdrColor)
        : ACESFitted(hdrColor * exposure);

    // The LDR target is 8-bit, so dither in display space to break up banding in
    // smooth sky gradients (and any other low-frequency ramps).
    const float dither = (Dither01(float2(dtid.xy)) - 0.5f) * (1.0f / 255.0f);
    const float3 displayColor = saturate(LinearToSrgb(tonemapped) + dither);
    ldrOutput[dtid.xy] = float4(displayColor, 1.0f);
}
