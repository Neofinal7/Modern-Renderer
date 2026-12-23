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
    uint  reserved0;
    uint4 reserved1;
};

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    const int2 overlayPixel = int2(dtid.xy);
    if (overlayPixel.x >= int(overlayWidth) || overlayPixel.y >= int(panelHeight) ||
        overlayPixel.y >= int(overlayHeight)) {
        return;
    }

    const int2 screenPixel = overlayPixel + int2(originX, originY);
    if (screenPixel.x < 0 || screenPixel.y < 0 ||
        screenPixel.x >= int(screenWidth) || screenPixel.y >= int(screenHeight)) {
        return;
    }

    Texture2D<float4> overlayTexture = ResourceDescriptorHeap[overlaySrvIndex];
    const float4 overlay = overlayTexture.Load(int3(overlayPixel, 0));

    // The CPU DIB stores white text coverage in RGB. Panel alpha comes from
    // the panel rect so the CPU never has to touch the surface per pixel:
    // A_out = P + T - P*T.
    const bool insidePanel =
        overlayPixel.x < int(panelWidth) && overlayPixel.y < int(panelHeight);
    const float panelAlphaF = insidePanel ? (float(panelAlpha) / 255.0f) : 0.0f;
    const float textCoverage = max(overlay.r, max(overlay.g, overlay.b));
    const float outAlpha = panelAlphaF + textCoverage - panelAlphaF * textCoverage;
    if (outAlpha <= 0.0f) {
        return;
    }

    RWTexture2D<float4> ldrOutput = ResourceDescriptorHeap[ldrUavIndex];
    const float3 destination = ldrOutput[uint2(screenPixel)].rgb;
    ldrOutput[uint2(screenPixel)] = float4(lerp(destination, overlay.rgb, outAlpha), 1.0f);
}