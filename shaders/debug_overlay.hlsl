cbuffer RootConstants : register(b0) {
    uint  ldrUavIndex;
    uint  overlaySrvIndex;
    uint  screenWidth;
    uint  screenHeight;
    uint  overlayWidth;
    uint  overlayHeight;
    int   originX;
    int   originY;
    uint  panelWidth;
    uint  panelHeight;
    uint  panelAlpha;
    uint  dstWidth;
    uint  dstHeight;
    uint  reserved0;
    uint  reserved1;
    uint  reserved2;
};

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    const int2 dstPixel = int2(dtid.xy);
    const uint outW = (dstWidth > 0u) ? dstWidth : panelWidth;
    const uint outH = (dstHeight > 0u) ? dstHeight : panelHeight;
    if (outW == 0u || outH == 0u || dstPixel.x >= int(outW) || dstPixel.y >= int(outH)) {
        return;
    }

    const int2 screenPixel = dstPixel + int2(originX, originY);
    if (screenPixel.x < 0 || screenPixel.y < 0 ||
        screenPixel.x >= int(screenWidth) || screenPixel.y >= int(screenHeight)) {
        return;
    }

    Texture2D<float4> overlayTexture = ResourceDescriptorHeap[overlaySrvIndex];
    float4 overlay;
    if (outW == panelWidth && outH == panelHeight) {
        overlay = overlayTexture.Load(int3(dstPixel, 0));
    } else {
        // Clamped premultiplied bilinear filtering so GPU-side scaling is
        // instant, crisp, and never bleeds past the active panel sub-region.
        const float2 srcSize = float2(float(panelWidth), float(panelHeight));
        const float2 dstSize = float2(float(outW), float(outH));
        const float2 maxCoord = max(srcSize - float2(1.0f, 1.0f), float2(0.0f, 0.0f));
        const float2 srcCoord = clamp((float2(dstPixel) + 0.5f) * (srcSize / dstSize) - 0.5f, float2(0.0f, 0.0f), maxCoord);
        const int2 p0 = int2(floor(srcCoord));
        const int2 p1 = min(p0 + int2(1, 1), int2(maxCoord));
        const float2 f = frac(srcCoord);
        const float4 s00 = overlayTexture.Load(int3(p0.x, p0.y, 0));
        const float4 s10 = overlayTexture.Load(int3(p1.x, p0.y, 0));
        const float4 s01 = overlayTexture.Load(int3(p0.x, p1.y, 0));
        const float4 s11 = overlayTexture.Load(int3(p1.x, p1.y, 0));
        overlay = lerp(lerp(s00, s10, f.x), lerp(s01, s11, f.x), f.y);
    }

    // Scale premultiplied RGBA by global panel opacity knob (255 = full crisp alpha).
    const float opacityScale = saturate(float(panelAlpha) / 255.0f);
    const float alpha = saturate(overlay.a * opacityScale);
    if (alpha <= 0.0015f) {
        return;
    }

    // Subtle crisp premultiplied composite over the LDR back buffer.
    // B8G8R8A8_UNORM is automatically swizzled to (R, G, B, A) by HLSL.
    RWTexture2D<float4> ldrOutput = ResourceDescriptorHeap[ldrUavIndex];
    const float3 dst = ldrOutput[uint2(screenPixel)].rgb;
    const float3 outRgb = dst * (1.0f - alpha) + overlay.rgb * opacityScale;
    ldrOutput[uint2(screenPixel)] = float4(saturate(outRgb), 1.0f);
}
