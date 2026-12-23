#include "nanite_common.hlsli"

cbuffer RootConstants : register(b0) {
    uint srcSrvIndex;
    uint dstUav0;
    uint dstUav1;
    uint dstUav2;
    uint dstUav3;
    uint srcWidth;
    uint srcHeight;
    uint mipCountInBatch;
    uint dstW0;
    uint dstH0;
    uint dstW1;
    uint dstH1;
    uint dstW2;
    uint dstH2;
    uint dstW3;
    uint dstH3;
};

groupshared float s_mipA[16][16];
groupshared float s_mipB[8][8];

// Multi-mip conservative Reverse-Z HZB downsample (up to 4 mips per dispatch via LDS ping-pong).
// CPU guarantees no odd-dimension boundary texel crosses a threadgroup tile inside a batch.
[numthreads(16, 16, 1)]
void HzbDownsampleCS(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    const uint lx = gtid.x;
    const uint ly = gtid.y;

    // Mip +1 from srcTex -> dstUav0 & s_mipA
    float d = 1.0f;
    if (dtid.x < dstW0 && dtid.y < dstH0) {
        Texture2D<float> srcTex = ResourceDescriptorHeap[srcSrvIndex];
        RWTexture2D<float> out0 = ResourceDescriptorHeap[dstUav0];

        const uint sx = dtid.x * 2u;
        const uint sy = dtid.y * 2u;
        const uint sx1 = min(sx + 1u, srcWidth - 1u);
        const uint sy1 = min(sy + 1u, srcHeight - 1u);

        d = min(
            min(srcTex.Load(int3(sx, sy, 0)), srcTex.Load(int3(sx1, sy, 0))),
            min(srcTex.Load(int3(sx, sy1, 0)), srcTex.Load(int3(sx1, sy1, 0))));

        const bool extraX = ((srcWidth & 1u) != 0u) && (dtid.x + 1u == dstW0) && (sx + 2u < srcWidth);
        const bool extraY = ((srcHeight & 1u) != 0u) && (dtid.y + 1u == dstH0) && (sy + 2u < srcHeight);

        if (extraX) {
            d = min(d, min(srcTex.Load(int3(sx + 2u, sy, 0)), srcTex.Load(int3(sx + 2u, sy1, 0))));
        }
        if (extraY) {
            d = min(d, min(srcTex.Load(int3(sx, sy + 2u, 0)), srcTex.Load(int3(sx1, sy + 2u, 0))));
        }
        if (extraX && extraY) {
            d = min(d, srcTex.Load(int3(sx + 2u, sy + 2u, 0)));
        }
        out0[dtid.xy] = d;
    }
    s_mipA[ly][lx] = d;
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
