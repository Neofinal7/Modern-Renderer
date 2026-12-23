#include "eterna_poly_common.hlsli"

cbuffer RootConstants : register(b0) {
    uint r0;
    uint r1;
    uint r2;
    uint r3;
    uint r4;
    uint r5;
    uint r6;
    uint r7;
    uint r8;
    uint r9;
    uint r10;
    uint r11;
    uint r12;
    uint r13;
    uint r14;
    uint r15;
};

groupshared float s_mipA[16][16];
groupshared float s_mipB[8][8];

float LoadAndOptionallyMerge(
    Texture2D<float> hwDepthTex,
    uint swVisSrvIndex,
    uint hwVisUavIndex,
    uint mergeFinalVisId,
    RWTexture2D<float> hzbMip0,
    int2 px)
{
    const float hwZ = hwDepthTex.Load(int3(px, 0));
    float finalZ = hwZ;
    if (swVisSrvIndex != 0xFFFFFFFFu) {
        Texture2D<uint2> swVisTex = ResourceDescriptorHeap[swVisSrvIndex];
        const uint2 swVal = swVisTex.Load(int3(px, 0));
        const float swZ = asfloat(swVal.y);
        if (swZ > hwZ) {
            finalZ = swZ;
            if (mergeFinalVisId != 0u && hwVisUavIndex != 0xFFFFFFFFu) {
                RWTexture2D<uint> hwVisUav = ResourceDescriptorHeap[hwVisUavIndex];
                hwVisUav[uint2(px)] = swVal.x;
            }
        }
    }
    hzbMip0[uint2(px)] = finalZ;
    return finalZ;
}

void DownsampleLdsTail(
    uint3 gid,
    uint lx,
    uint ly,
    uint dstW0, uint dstH0,
    uint dstW1, uint dstH1,
    uint dstW2, uint dstH2,
    uint dstW3, uint dstH3,
    uint dstUav1,
    uint dstUav2,
    uint dstUav3,
    uint mipCountInBatch)
{
    if (mipCountInBatch < 2u) {
        return;
    }
    GroupMemoryBarrierWithGroupSync();

    // Mip +2 from s_mipA -> dstUav1 & s_mipB
    if (lx < 8u && ly < 8u) {
        const uint px = gid.x * 8u + lx;
        const uint py = gid.y * 8u + ly;
        float d1 = 1.0f;
        if (px < dstW1 && py < dstH1) {
            const uint slx = lx * 2u;
            const uint sly = ly * 2u;
            const uint slx1 = min(slx + ((px * 2u + 1u < dstW0) ? 1u : 0u), 15u);
            const uint sly1 = min(sly + ((py * 2u + 1u < dstH0) ? 1u : 0u), 15u);

            d1 = min(
                min(s_mipA[sly][slx], s_mipA[sly][slx1]),
                min(s_mipA[sly1][slx], s_mipA[sly1][slx1]));

            const bool extraX = ((dstW0 & 1u) != 0u) && (px + 1u == dstW1) && (px * 2u + 2u < dstW0) && (slx + 2u < 16u);
            const bool extraY = ((dstH0 & 1u) != 0u) && (py + 1u == dstH1) && (py * 2u + 2u < dstH0) && (sly + 2u < 16u);
            if (extraX) {
                d1 = min(d1, min(s_mipA[sly][slx + 2u], s_mipA[sly1][slx + 2u]));
            }
            if (extraY) {
                d1 = min(d1, min(s_mipA[sly + 2u][slx], s_mipA[sly + 2u][slx1]));
            }
            if (extraX && extraY) {
                d1 = min(d1, s_mipA[sly + 2u][slx + 2u]);
            }

            RWTexture2D<float> out1 = ResourceDescriptorHeap[dstUav1];
            out1[uint2(px, py)] = d1;
        }
        s_mipB[ly][lx] = d1;
    }
    if (mipCountInBatch < 3u) {
        return;
    }
    GroupMemoryBarrierWithGroupSync();

    // Mip +3 from s_mipB -> dstUav2 & s_mipA
    if (lx < 4u && ly < 4u) {
        const uint px = gid.x * 4u + lx;
        const uint py = gid.y * 4u + ly;
        float d2 = 1.0f;
        if (px < dstW2 && py < dstH2) {
            const uint slx = lx * 2u;
            const uint sly = ly * 2u;
            const uint slx1 = min(slx + ((px * 2u + 1u < dstW1) ? 1u : 0u), 7u);
            const uint sly1 = min(sly + ((py * 2u + 1u < dstH1) ? 1u : 0u), 7u);

            d2 = min(
                min(s_mipB[sly][slx], s_mipB[sly][slx1]),
                min(s_mipB[sly1][slx], s_mipB[sly1][slx1]));

            const bool extraX = ((dstW1 & 1u) != 0u) && (px + 1u == dstW2) && (px * 2u + 2u < dstW1) && (slx + 2u < 8u);
            const bool extraY = ((dstH1 & 1u) != 0u) && (py + 1u == dstH2) && (py * 2u + 2u < dstH1) && (sly + 2u < 8u);
            if (extraX) {
                d2 = min(d2, min(s_mipB[sly][slx + 2u], s_mipB[sly1][slx + 2u]));
            }
            if (extraY) {
                d2 = min(d2, min(s_mipB[sly + 2u][slx], s_mipB[sly + 2u][slx1]));
            }
            if (extraX && extraY) {
                d2 = min(d2, s_mipB[sly + 2u][slx + 2u]);
            }

            RWTexture2D<float> out2 = ResourceDescriptorHeap[dstUav2];
            out2[uint2(px, py)] = d2;
        }
        s_mipA[ly][lx] = d2;
    }
    if (mipCountInBatch < 4u) {
        return;
    }
    GroupMemoryBarrierWithGroupSync();

    // Mip +4 from s_mipA -> dstUav3
    if (lx < 2u && ly < 2u) {
        const uint px = gid.x * 2u + lx;
        const uint py = gid.y * 2u + ly;
        if (px < dstW3 && py < dstH3) {
            const uint slx = lx * 2u;
            const uint sly = ly * 2u;
            const uint slx1 = min(slx + ((px * 2u + 1u < dstW2) ? 1u : 0u), 3u);
            const uint sly1 = min(sly + ((py * 2u + 1u < dstH2) ? 1u : 0u), 3u);

            float d3 = min(
                min(s_mipA[sly][slx], s_mipA[sly][slx1]),
                min(s_mipA[sly1][slx], s_mipA[sly1][slx1]));

            const bool extraX = ((dstW2 & 1u) != 0u) && (px + 1u == dstW3) && (px * 2u + 2u < dstW2) && (slx + 2u < 4u);
            const bool extraY = ((dstH2 & 1u) != 0u) && (py + 1u == dstH3) && (py * 2u + 2u < dstH2) && (sly + 2u < 4u);
            if (extraX) {
                d3 = min(d3, min(s_mipA[sly][slx + 2u], s_mipA[sly1][slx + 2u]));
            }
            if (extraY) {
                d3 = min(d3, min(s_mipA[sly + 2u][slx], s_mipA[sly + 2u][slx1]));
            }
            if (extraX && extraY) {
                d3 = min(d3, s_mipA[sly + 2u][slx + 2u]);
            }

            RWTexture2D<float> out3 = ResourceDescriptorHeap[dstUav3];
            out3[uint2(px, py)] = d3;
        }
    }
}

// -----------------------------------------------------------------------------
// Entry 1: Fused Resolve HW Depth + SW Vis -> HZB Mip 0 (+ Final VisID merge)
//          AND immediately downsample HZB Mips 1..4 in LDS in a single dispatch!
// Root constants:
//   r0=hwDepthSrv, r1=swVisSrv, r2=hwVisUav, r3=hzbMip0Uav,
//   r4=hzbMip1Uav, r5=hzbMip2Uav, r6=hzbMip3Uav, r7=hzbMip4Uav,
//   r8=screenW, r9=screenH, r10=dstMipCount(1..4), r11=mergeFinalVisId,
//   r12=dstW1, r13=dstH1, r14=reserved, r15=reserved
// -----------------------------------------------------------------------------
[numthreads(16, 16, 1)]
void ResolveAndHzbCS(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    const uint hwDepthSrvIndex = r0;
    const uint swVisSrvIndex = r1;
    const uint hwVisUavIndex = r2;
    const uint hzbMip0UavIndex = r3;
    const uint hzbMip1UavIndex = r4;
    const uint hzbMip2UavIndex = r5;
    const uint hzbMip3UavIndex = r6;
    const uint hzbMip4UavIndex = r7;
    const uint screenWidth = r8;
    const uint screenHeight = r9;
    const uint dstMipCount = r10;
    const uint mergeFinalVisId = r11;
    const uint dstW1 = r12;
    const uint dstH1 = r13;

    const uint lx = gtid.x;
    const uint ly = gtid.y;

    float d = 1.0f;
    if (dtid.x < dstW1 && dtid.y < dstH1) {
        Texture2D<float> hwDepthTex = ResourceDescriptorHeap[hwDepthSrvIndex];
        RWTexture2D<float> hzbMip0 = ResourceDescriptorHeap[hzbMip0UavIndex];

        const uint sx = dtid.x * 2u;
        const uint sy = dtid.y * 2u;
        const bool hasX1 = (sx + 1u < screenWidth);
        const bool hasY1 = (sy + 1u < screenHeight);

        const float z00 = LoadAndOptionallyMerge(hwDepthTex, swVisSrvIndex, hwVisUavIndex, mergeFinalVisId, hzbMip0, int2(sx, sy));
        d = z00;
        if (hasX1) {
            d = min(d, LoadAndOptionallyMerge(hwDepthTex, swVisSrvIndex, hwVisUavIndex, mergeFinalVisId, hzbMip0, int2(sx + 1u, sy)));
        }
        if (hasY1) {
            d = min(d, LoadAndOptionallyMerge(hwDepthTex, swVisSrvIndex, hwVisUavIndex, mergeFinalVisId, hzbMip0, int2(sx, sy + 1u)));
        }
        if (hasX1 && hasY1) {
            d = min(d, LoadAndOptionallyMerge(hwDepthTex, swVisSrvIndex, hwVisUavIndex, mergeFinalVisId, hzbMip0, int2(sx + 1u, sy + 1u)));
        }

        const bool extraX = ((screenWidth & 1u) != 0u) && (dtid.x + 1u == dstW1) && (sx + 2u < screenWidth);
        const bool extraY = ((screenHeight & 1u) != 0u) && (dtid.y + 1u == dstH1) && (sy + 2u < screenHeight);
        if (extraX) {
            d = min(d, LoadAndOptionallyMerge(hwDepthTex, swVisSrvIndex, hwVisUavIndex, mergeFinalVisId, hzbMip0, int2(sx + 2u, sy)));
            if (hasY1) {
                d = min(d, LoadAndOptionallyMerge(hwDepthTex, swVisSrvIndex, hwVisUavIndex, mergeFinalVisId, hzbMip0, int2(sx + 2u, sy + 1u)));
            }
        }
        if (extraY) {
            d = min(d, LoadAndOptionallyMerge(hwDepthTex, swVisSrvIndex, hwVisUavIndex, mergeFinalVisId, hzbMip0, int2(sx, sy + 2u)));
            if (hasX1) {
                d = min(d, LoadAndOptionallyMerge(hwDepthTex, swVisSrvIndex, hwVisUavIndex, mergeFinalVisId, hzbMip0, int2(sx + 1u, sy + 2u)));
            }
        }
        if (extraX && extraY) {
            d = min(d, LoadAndOptionallyMerge(hwDepthTex, swVisSrvIndex, hwVisUavIndex, mergeFinalVisId, hzbMip0, int2(sx + 2u, sy + 2u)));
        }

        RWTexture2D<float> out1 = ResourceDescriptorHeap[hzbMip1UavIndex];
        out1[dtid.xy] = d;
    }

    s_mipA[ly][lx] = d;
    const uint dstW2 = max(1u, dstW1 >> 1u);
    const uint dstH2 = max(1u, dstH1 >> 1u);
    const uint dstW3 = max(1u, dstW2 >> 1u);
    const uint dstH3 = max(1u, dstH2 >> 1u);
    const uint dstW4 = max(1u, dstW3 >> 1u);
    const uint dstH4 = max(1u, dstH3 >> 1u);

    DownsampleLdsTail(
        gid, lx, ly,
        dstW1, dstH1, dstW2, dstH2, dstW3, dstH3, dstW4, dstH4,
        hzbMip2UavIndex, hzbMip3UavIndex, hzbMip4UavIndex,
        dstMipCount);
}

// -----------------------------------------------------------------------------
// Entry 2: Multi-mip conservative Reverse-Z HZB downsample (up to 4 mips via LDS)
// Uses GatherRed with pointClampSampler for the 2x2 interior footprint.
// Root constants:
//   r0=srcSrv, r1=dstUav0, r2=dstUav1, r3=dstUav2, r4=dstUav3,
//   r5=srcW, r6=srcH, r7=mipCountInBatch,
//   r8=dstW0, r9=dstH0, r10=dstW1, r11=dstH1, r12=dstW2, r13=dstH2, r14=dstW3, r15=dstH3
//   (or dstW3/dstH3 derived -> pass pointClampSamplerIndex in r15 if needed; derive dstH3 from srcH!)
// -----------------------------------------------------------------------------
[numthreads(16, 16, 1)]
void HzbDownsampleCS(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    const uint srcSrvIndex = r0;
    const uint dstUav0 = r1;
    const uint dstUav1 = r2;
    const uint dstUav2 = r3;
    const uint dstUav3 = r4;
    const uint srcWidth = r5;
    const uint srcHeight = r6;
    const uint mipCountInBatch = r7;
    const uint dstW0 = r8;
    const uint dstH0 = r9;
    const uint dstW1 = r10;
    const uint dstH1 = r11;
    const uint dstW2 = r12;
    const uint dstH2 = r13;
    const uint dstW3 = r14;
    const uint dstH3 = max(1u, dstH2 >> 1u);
    const uint pointClampSamplerIndex = r15;

    const uint lx = gtid.x;
    const uint ly = gtid.y;

    float d = 1.0f;
    if (dtid.x < dstW0 && dtid.y < dstH0) {
        Texture2D<float> srcTex = ResourceDescriptorHeap[srcSrvIndex];
        RWTexture2D<float> out0 = ResourceDescriptorHeap[dstUav0];

        const uint sx = dtid.x * 2u;
        const uint sy = dtid.y * 2u;
        const bool extraX = ((srcWidth & 1u) != 0u) && (dtid.x + 1u == dstW0) && (sx + 2u < srcWidth);
        const bool extraY = ((srcHeight & 1u) != 0u) && (dtid.y + 1u == dstH0) && (sy + 2u < srcHeight);

        if (pointClampSamplerIndex != 0xFFFFFFFFu && !extraX && !extraY) {
            SamplerState ptClamp = SamplerDescriptorHeap[pointClampSamplerIndex];
            const float2 gatherUv = float2(float(sx) + 1.0f, float(sy) + 1.0f) / float2(float(srcWidth), float(srcHeight));
            const float4 g = srcTex.GatherRed(ptClamp, gatherUv);
            d = min(min(g.x, g.y), min(g.z, g.w));
        } else {
            const uint sx1 = min(sx + 1u, srcWidth - 1u);
            const uint sy1 = min(sy + 1u, srcHeight - 1u);
            d = min(
                min(srcTex.Load(int3(sx, sy, 0)), srcTex.Load(int3(sx1, sy, 0))),
                min(srcTex.Load(int3(sx, sy1, 0)), srcTex.Load(int3(sx1, sy1, 0))));
            if (extraX) {
                d = min(d, min(srcTex.Load(int3(sx + 2u, sy, 0)), srcTex.Load(int3(sx + 2u, sy1, 0))));
            }
            if (extraY) {
                d = min(d, min(srcTex.Load(int3(sx, sy + 2u, 0)), srcTex.Load(int3(sx1, sy + 2u, 0))));
            }
            if (extraX && extraY) {
                d = min(d, srcTex.Load(int3(sx + 2u, sy + 2u, 0)));
            }
        }
        out0[dtid.xy] = d;
    }

    s_mipA[ly][lx] = d;
    DownsampleLdsTail(
        gid, lx, ly,
        dstW0, dstH0, dstW1, dstH1, dstW2, dstH2, dstW3, dstH3,
        dstUav1, dstUav2, dstUav3,
        mipCountInBatch);
}
