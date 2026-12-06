#include "nanite_common.hlsli"

cbuffer RootConstants : register(b0) {
    uint  srcSrvIndex;
    uint  dstUavIndex;
    uint  srcMip;
    uint  srcWidth;
    uint  srcHeight;
    uint  dstWidth;
    uint  dstHeight;
    uint  reserved0;
    uint4 reserved1;
    uint4 reserved2;
};

// Conservative Reverse-Z HZB downsample (near=1.0, far=0.0 -> minimum of covered texels).
// Handles odd/NPOT dimensions conservatively so mip pyramids remain watertight at any resolution.
[numthreads(8, 8, 1)]
void HzbDownsampleCS(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= dstWidth || dtid.y >= dstHeight) {
        return;
    }

    Texture2D<float> srcTex = ResourceDescriptorHeap[srcSrvIndex];
    RWTexture2D<float> dstTex = ResourceDescriptorHeap[dstUavIndex];

    const uint sx = dtid.x * 2u;
    const uint sy = dtid.y * 2u;
    const uint sx1 = min(sx + 1u, srcWidth - 1u);
    const uint sy1 = min(sy + 1u, srcHeight - 1u);

    float d = min(
        min(srcTex.Load(int3(sx, sy, 0)), srcTex.Load(int3(sx1, sy, 0))),
        min(srcTex.Load(int3(sx, sy1, 0)), srcTex.Load(int3(sx1, sy1, 0))));

    const bool extraX = ((srcWidth & 1u) != 0u) && (dtid.x + 1u == dstWidth) && (sx + 2u < srcWidth);
    const bool extraY = ((srcHeight & 1u) != 0u) && (dtid.y + 1u == dstHeight) && (sy + 2u < srcHeight);

    if (extraX) {
        d = min(d, min(srcTex.Load(int3(sx + 2u, sy, 0)), srcTex.Load(int3(sx + 2u, sy1, 0))));
    }
    if (extraY) {
        d = min(d, min(srcTex.Load(int3(sx, sy + 2u, 0)), srcTex.Load(int3(sx1, sy + 2u, 0))));
    }
    if (extraX && extraY) {
        d = min(d, srcTex.Load(int3(sx + 2u, sy + 2u, 0)));
    }

    dstTex[dtid.xy] = d;
}
