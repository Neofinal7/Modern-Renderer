#include "restir_common.hlsli"

// Builds:
// 1. RestirBuildMaxHzbCS: 5-mip conservative MAX-depth Reverse-Z Hi-Z pyramid (1 fused LDS pass)
//    + packed trace-resolution depth/normal texture (R32G32_UINT) for fast ReSTIR & bilateral upsampling.
// 2. RestirBuildRadianceMipCS: 5-mip Previous-Frame HDR Radiance pyramid (1 fused LDS pass)
//    with firefly clamping for multi-bounce GI and cone-filtered rough reflections.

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

groupshared float s_maxA[16][16];
groupshared float s_maxB[8][8];

groupshared float3 s_radA[16][16];
groupshared float3 s_radB[8][8];
groupshared float  s_logA[16][16];
groupshared float  s_logB[8][8];

static const float kRestirLogEmpty = -30.0f;

float RestirLogLum(float3 c) {
    const float l = RestirLuminance(c);
    return (l > 1e-6f) ? clamp(log2(l), -20.0f, 6.0f) : kRestirLogEmpty;
}

float RestirAvgLog4(float a, float b, float c, float d) {
    float s = 0.0f;
    float cnt = 0.0f;
    if (a > -29.0f) { s += a; cnt += 1.0f; }
    if (b > -29.0f) { s += b; cnt += 1.0f; }
    if (c > -29.0f) { s += c; cnt += 1.0f; }
    if (d > -29.0f) { s += d; cnt += 1.0f; }
    return (cnt > 0.0f) ? (s * rcp(cnt)) : kRestirLogEmpty;
}

// Root constants:
// r0=srcDepthSrv, r1=gbufCSrv, r2=traceGbufUav (R32G32B32A32_UINT: depth, shadedN, geoN, rough),
// r3=maxHzbMip0Uav (half-res), r4=maxHzbMip1Uav, r5=maxHzbMip2Uav, r6=maxHzbMip3Uav,
// r7=ptClampSampler, r8=fullW, r9=fullH, r10=hzbMipCount(1..4), r11=resShift(0, 1, or 2), r12=gbufASrv
[numthreads(16, 16, 1)]
void RestirBuildMaxHzbCS(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    const uint srcDepthSrv = r0;
    const uint gbufCSrv = r1;
    const uint traceGbufUav = r2;
    const uint mip0Uav = r3;
    const uint mip1Uav = r4;
    const uint mip2Uav = r5;
    const uint mip3Uav = r6;
    const uint ptClampIdx = r7;
    const uint fullW = r8;
    const uint fullH = r9;
    const uint mipCount = r10;
    const uint resShift = r11;
    const uint gbufASrv = r12;
    const uint mip1W = max(1u, fullW >> 1u);
    const uint mip1H = max(1u, fullH >> 1u);
    const uint traceW = max(1u, fullW >> resShift);
    const uint traceH = max(1u, fullH >> resShift);

    const uint lx = gtid.x;
    const uint ly = gtid.y;

    float d1 = 0.0f;
    if (dtid.x < mip1W && dtid.y < mip1H) {
        Texture2D<float> srcDepth = ResourceDescriptorHeap[srcDepthSrv];
        Texture2D<float4> gbufA = ResourceDescriptorHeap[gbufASrv];
        Texture2D<uint2> gbufC = ResourceDescriptorHeap[gbufCSrv];
        RWTexture2D<uint4> outTg = ResourceDescriptorHeap[traceGbufUav];
        SamplerState ptClamp = SamplerDescriptorHeap[ptClampIdx];

        const uint sx = dtid.x * 2u;
        const uint sy = dtid.y * 2u;
        const bool hasX1 = (sx + 1u < fullW);
        const bool hasY1 = (sy + 1u < fullH);

        // Zero mip-0 copy! GatherRed pulls all 4 depths in 1 single texture instruction!
        const float2 gUv = (float2(float(sx), float(sy)) + 1.0f) / float2(float(fullW), float(fullH));
        const float4 gz = srcDepth.GatherRed(ptClamp, gUv);
        const float z00 = gz.w;
        const float z10 = hasX1 ? gz.z : 0.0f;
        const float z01 = hasY1 ? gz.x : 0.0f;
        const float z11 = (hasX1 && hasY1) ? gz.y : 0.0f;
        d1 = max(max(z00, z10), max(z01, z11));
        // Conservative upper-bound bias before storing into R16_FLOAT so Hi-Z never under-estimates closest depth!
        if (d1 > 0.0f) {
            d1 = min(d1 * 1.0012f, 1.0f);
        }

        // Odd-dimension conservative border texels
        const bool extraX = ((fullW & 1u) != 0u) && (dtid.x + 1u == mip1W) && (sx + 2u < fullW);
        const bool extraY = ((fullH & 1u) != 0u) && (dtid.y + 1u == mip1H) && (sy + 2u < fullH);
        if (extraX) {
            const float zx0 = srcDepth.Load(int3(int2(sx + 2u, sy), 0));
            if (zx0 > 0.0f) { d1 = max(d1, min(zx0 * 1.0012f, 1.0f)); }
            if (hasY1) {
                const float zx1 = srcDepth.Load(int3(int2(sx + 2u, sy + 1u), 0));
                if (zx1 > 0.0f) { d1 = max(d1, min(zx1 * 1.0012f, 1.0f)); }
                if (resShift == 0u && (sx + 2u) < traceW && (sy + 1u) < traceH) {
                    const uint2 gc = gbufC.Load(int3(int2(sx + 2u, sy + 1u), 0));
                    outTg[uint2(sx + 2u, sy + 1u)] = uint4(asuint(zx1), gc.x, gc.y, asuint(gbufA.Load(int3(int2(sx + 2u, sy + 1u), 0)).a));
                }
            }
            if (resShift == 0u && (sx + 2u) < traceW && sy < traceH) {
                const uint2 gc = gbufC.Load(int3(int2(sx + 2u, sy), 0));
                outTg[uint2(sx + 2u, sy)] = uint4(asuint(zx0), gc.x, gc.y, asuint(gbufA.Load(int3(int2(sx + 2u, sy), 0)).a));
            }
        }
        if (extraY) {
            const float zy0 = srcDepth.Load(int3(int2(sx, sy + 2u), 0));
            if (zy0 > 0.0f) { d1 = max(d1, min(zy0 * 1.0012f, 1.0f)); }
            if (hasX1) {
                const float zy1 = srcDepth.Load(int3(int2(sx + 1u, sy + 2u), 0));
                if (zy1 > 0.0f) { d1 = max(d1, min(zy1 * 1.0012f, 1.0f)); }
                if (resShift == 0u && (sx + 1u) < traceW && (sy + 2u) < traceH) {
                    const uint2 gc = gbufC.Load(int3(int2(sx + 1u, sy + 2u), 0));
                    outTg[uint2(sx + 1u, sy + 2u)] = uint4(asuint(zy1), gc.x, gc.y, asuint(gbufA.Load(int3(int2(sx + 1u, sy + 2u), 0)).a));
                }
            }
            if (resShift == 0u && sx < traceW && (sy + 2u) < traceH) {
                const uint2 gc = gbufC.Load(int3(int2(sx, sy + 2u), 0));
                outTg[uint2(sx, sy + 2u)] = uint4(asuint(zy0), gc.x, gc.y, asuint(gbufA.Load(int3(int2(sx, sy + 2u), 0)).a));
            }
        }
        if (extraX && extraY) {
            const float zxy = srcDepth.Load(int3(int2(sx + 2u, sy + 2u), 0));
            if (zxy > 0.0f) {
                d1 = max(d1, min(zxy * 1.0012f, 1.0f));
            }
            if (resShift == 0u && (sx + 2u) < traceW && (sy + 2u) < traceH) {
                const uint2 gc = gbufC.Load(int3(int2(sx + 2u, sy + 2u), 0));
                outTg[uint2(sx + 2u, sy + 2u)] = uint4(asuint(zxy), gc.x, gc.y, asuint(gbufA.Load(int3(int2(sx + 2u, sy + 2u), 0)).a));
            }
        }

        if (resShift == 0u) {
            if (sx < traceW && sy < traceH) {
                const uint2 gc = gbufC.Load(int3(int2(sx, sy), 0));
                outTg[uint2(sx, sy)] = uint4(asuint(z00), gc.x, gc.y, asuint(gbufA.Load(int3(int2(sx, sy), 0)).a));
            }
            if (hasX1 && (sx + 1u) < traceW && sy < traceH) {
                const uint2 gc = gbufC.Load(int3(int2(sx + 1u, sy), 0));
                outTg[uint2(sx + 1u, sy)] = uint4(asuint(z10), gc.x, gc.y, asuint(gbufA.Load(int3(int2(sx + 1u, sy), 0)).a));
            }
            if (hasY1 && sx < traceW && (sy + 1u) < traceH) {
                const uint2 gc = gbufC.Load(int3(int2(sx, sy + 1u), 0));
                outTg[uint2(sx, sy + 1u)] = uint4(asuint(z01), gc.x, gc.y, asuint(gbufA.Load(int3(int2(sx, sy + 1u), 0)).a));
            }
            if (hasX1 && hasY1 && (sx + 1u) < traceW && (sy + 1u) < traceH) {
                const uint2 gc = gbufC.Load(int3(int2(sx + 1u, sy + 1u), 0));
                outTg[uint2(sx + 1u, sy + 1u)] = uint4(asuint(z11), gc.x, gc.y, asuint(gbufA.Load(int3(int2(sx + 1u, sy + 1u), 0)).a));
            }
        } else if (resShift == 1u && dtid.x < traceW && dtid.y < traceH) {
            const uint2 gc00 = gbufC.Load(int3(int2(sx, sy), 0));
            const float3 baseN = RestirUnpackOctNormal32(gc00.x);
            float3 avgN = baseN;
            if (z00 > 0.0f) {
                const float zThresh = max(z00 * 0.03f, 1e-5f);
                if (hasX1 && z10 > 0.0f && abs(z10 - z00) <= zThresh) {
                    avgN += RestirUnpackOctNormal32(gbufC.Load(int3(int2(sx + 1u, sy), 0)).x);
                }
                if (hasY1 && z01 > 0.0f && abs(z01 - z00) <= zThresh) {
                    avgN += RestirUnpackOctNormal32(gbufC.Load(int3(int2(sx, sy + 1u), 0)).x);
                }
                if (hasX1 && hasY1 && z11 > 0.0f && abs(z11 - z00) <= zThresh) {
                    avgN += RestirUnpackOctNormal32(gbufC.Load(int3(int2(sx + 1u, sy + 1u), 0)).x);
                }
                avgN = RestirSafeNormalize(avgN, baseN);
            }
            outTg[dtid.xy] = uint4(asuint(z00), RestirPackOctNormal32(avgN), gc00.y, asuint(gbufA.Load(int3(int2(sx, sy), 0)).a));
        } else if (resShift == 2u && ((dtid.x & 1u) == 0u) && ((dtid.y & 1u) == 0u)) {
            const uint qx = dtid.x >> 1u;
            const uint qy = dtid.y >> 1u;
            if (qx < traceW && qy < traceH) {
                const uint cx = min(sx + 1u, fullW - 1u);
                const uint cy = min(sy + 1u, fullH - 1u);
                const float zq = (cx == sx + 1u && cy == sy + 1u) ? z11 : srcDepth.Load(int3(int2(cx, cy), 0));
                const uint2 gcq = gbufC.Load(int3(int2(cx, cy), 0));
                const float3 baseN = RestirUnpackOctNormal32(gcq.x);
                float3 avgN = baseN;
                if (zq > 0.0f) {
                    const float zThresh = max(zq * 0.04f, 1e-5f);
                    // Reuse z00, z10, z01 already fetched via GatherRed (zero extra depth loads!)
                    if (z00 > 0.0f && abs(z00 - zq) <= zThresh) {
                        avgN += RestirUnpackOctNormal32(gbufC.Load(int3(int2(sx, sy), 0)).x);
                    }
                    if (hasX1 && z10 > 0.0f && abs(z10 - zq) <= zThresh) {
                        avgN += RestirUnpackOctNormal32(gbufC.Load(int3(int2(sx + 1u, sy), 0)).x);
                    }
                    if (hasY1 && z01 > 0.0f && abs(z01 - zq) <= zThresh) {
                        avgN += RestirUnpackOctNormal32(gbufC.Load(int3(int2(sx, sy + 1u), 0)).x);
                    }
                    // Plus 1 GatherRed covering (cx+1,cy), (cx,cy+1), (cx+1,cy+1)
                    const uint x2 = min(sx + 2u, fullW - 1u);
                    const uint y2 = min(sy + 2u, fullH - 1u);
                    const float2 gUv2 = (float2(float(cx), float(cy)) + 1.0f) / float2(float(fullW), float(fullH));
                    const float4 gz2 = srcDepth.GatherRed(ptClamp, gUv2);
                    if (x2 != cx && gz2.z > 0.0f && abs(gz2.z - zq) <= zThresh) {
                        avgN += RestirUnpackOctNormal32(gbufC.Load(int3(int2(x2, cy), 0)).x);
                    }
                    if (y2 != cy && gz2.x > 0.0f && abs(gz2.x - zq) <= zThresh) {
                        avgN += RestirUnpackOctNormal32(gbufC.Load(int3(int2(cx, y2), 0)).x);
                    }
                    if (x2 != cx && y2 != cy && gz2.y > 0.0f && abs(gz2.y - zq) <= zThresh) {
                        avgN += RestirUnpackOctNormal32(gbufC.Load(int3(int2(x2, y2), 0)).x);
                    }
                    avgN = RestirSafeNormalize(avgN, baseN);
                }
                outTg[uint2(qx, qy)] = uint4(asuint(zq), RestirPackOctNormal32(avgN), gcq.y, asuint(gbufA.Load(int3(int2(cx, cy), 0)).a));
            }
        }

        if (mipCount >= 1u && mip0Uav != RESTIR_INVALID_DESCRIPTOR) {
            RWTexture2D<float> out0 = ResourceDescriptorHeap[mip0Uav];
            out0[dtid.xy] = d1;
        }
    }

    s_maxA[ly][lx] = d1;
    if (mipCount < 2u) {
        return;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint mip2W = max(1u, mip1W >> 1u);
    const uint mip2H = max(1u, mip1H >> 1u);
    const uint mip3W = max(1u, mip2W >> 1u);
    const uint mip3H = max(1u, mip2H >> 1u);
    const uint mip4W = max(1u, mip3W >> 1u);
    const uint mip4H = max(1u, mip3H >> 1u);

    if (lx < 8u && ly < 8u) {
        const uint px = gid.x * 8u + lx;
        const uint py = gid.y * 8u + ly;
        float d2 = 0.0f;
        if (px < mip2W && py < mip2H) {
            const uint slx = lx * 2u;
            const uint sly = ly * 2u;
            const uint slx1 = min(slx + ((px * 2u + 1u < mip1W) ? 1u : 0u), 15u);
            const uint sly1 = min(sly + ((py * 2u + 1u < mip1H) ? 1u : 0u), 15u);
            d2 = max(
                max(s_maxA[sly][slx], s_maxA[sly][slx1]),
                max(s_maxA[sly1][slx], s_maxA[sly1][slx1]));
            if (mip1Uav != RESTIR_INVALID_DESCRIPTOR) {
                RWTexture2D<float> out1 = ResourceDescriptorHeap[mip1Uav];
                out1[uint2(px, py)] = d2;
            }
        }
        s_maxB[ly][lx] = d2;
    }
    if (mipCount < 3u) {
        return;
    }
    GroupMemoryBarrierWithGroupSync();

    if (lx < 4u && ly < 4u) {
        const uint px = gid.x * 4u + lx;
        const uint py = gid.y * 4u + ly;
        float d3 = 0.0f;
        if (px < mip3W && py < mip3H) {
            const uint slx = lx * 2u;
            const uint sly = ly * 2u;
            const uint slx1 = min(slx + ((px * 2u + 1u < mip2W) ? 1u : 0u), 7u);
            const uint sly1 = min(sly + ((py * 2u + 1u < mip2H) ? 1u : 0u), 7u);
            d3 = max(
                max(s_maxB[sly][slx], s_maxB[sly][slx1]),
                max(s_maxB[sly1][slx], s_maxB[sly1][slx1]));
            if (mip2Uav != RESTIR_INVALID_DESCRIPTOR) {
                RWTexture2D<float> out2 = ResourceDescriptorHeap[mip2Uav];
                out2[uint2(px, py)] = d3;
            }
        }
        s_maxA[ly][lx] = d3;
    }
    if (mipCount < 4u) {
        return;
    }
    GroupMemoryBarrierWithGroupSync();

    if (lx < 2u && ly < 2u) {
        const uint px = gid.x * 2u + lx;
        const uint py = gid.y * 2u + ly;
        if (px < mip4W && py < mip4H) {
            const uint slx = lx * 2u;
            const uint sly = ly * 2u;
            const uint slx1 = min(slx + ((px * 2u + 1u < mip3W) ? 1u : 0u), 3u);
            const uint sly1 = min(sly + ((py * 2u + 1u < mip3H) ? 1u : 0u), 3u);
            const float d4 = max(
                max(s_maxA[sly][slx], s_maxA[sly][slx1]),
                max(s_maxA[sly1][slx], s_maxA[sly1][slx1]));
            if (mip3Uav != RESTIR_INVALID_DESCRIPTOR) {
                RWTexture2D<float> out3 = ResourceDescriptorHeap[mip3Uav];
                out3[uint2(px, py)] = d4;
            }
        }
    }
}

// Tail reduction: reduces mip3 (1/16 res) -> mip4 (1/32), mip5 (1/64), mip6 (1/128) in 1 tiny LDS pass!
// r0=mip3Srv, r1=mip4Uav, r2=mip5Uav, r3=mip6Uav, r4=mip3W, r5=mip3H, r6=tailMipCount(1..3)
[numthreads(16, 16, 1)]
void RestirBuildMaxHzbTailCS(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    const uint mip3Srv = r0;
    const uint mip4Uav = r1;
    const uint mip5Uav = r2;
    const uint mip6Uav = r3;
    const uint srcW = r4;
    const uint srcH = r5;
    const uint tailMips = r6;

    const uint m4W = max(1u, srcW >> 1u);
    const uint m4H = max(1u, srcH >> 1u);
    const uint m5W = max(1u, m4W >> 1u);
    const uint m5H = max(1u, m4H >> 1u);
    const uint m6W = max(1u, m5W >> 1u);
    const uint m6H = max(1u, m5H >> 1u);

    const uint lx = gtid.x;
    const uint ly = gtid.y;

    float d4 = 0.0f;
    if (dtid.x < m4W && dtid.y < m4H) {
        Texture2D<float> srcTex = ResourceDescriptorHeap[mip3Srv];
        const uint sx = dtid.x * 2u;
        const uint sy = dtid.y * 2u;
        const uint sx1 = min(sx + 1u, srcW - 1u);
        const uint sy1 = min(sy + 1u, srcH - 1u);
        d4 = max(
            max(srcTex.Load(int3(int2(sx, sy), 0)), srcTex.Load(int3(int2(sx1, sy), 0))),
            max(srcTex.Load(int3(int2(sx, sy1), 0)), srcTex.Load(int3(int2(sx1, sy1), 0))));
        // Conservative odd-dimension border fold
        const bool extraX = ((srcW & 1u) != 0u) && (dtid.x + 1u == m4W) && (sx + 2u < srcW);
        const bool extraY = ((srcH & 1u) != 0u) && (dtid.y + 1u == m4H) && (sy + 2u < srcH);
        if (extraX) {
            d4 = max(d4, srcTex.Load(int3(int2(sx + 2u, sy), 0)));
            d4 = max(d4, srcTex.Load(int3(int2(sx + 2u, sy1), 0)));
        }
        if (extraY) {
            d4 = max(d4, srcTex.Load(int3(int2(sx, sy + 2u), 0)));
            d4 = max(d4, srcTex.Load(int3(int2(sx1, sy + 2u), 0)));
        }
        if (extraX && extraY) {
            d4 = max(d4, srcTex.Load(int3(int2(sx + 2u, sy + 2u), 0)));
        }
        if (tailMips >= 1u && mip4Uav != RESTIR_INVALID_DESCRIPTOR) {
            RWTexture2D<float> out4 = ResourceDescriptorHeap[mip4Uav];
            out4[dtid.xy] = d4;
        }
    }

    s_maxA[ly][lx] = d4;
    if (tailMips < 2u) {
        return;
    }
    GroupMemoryBarrierWithGroupSync();

    if (lx < 8u && ly < 8u) {
        const uint px = gid.x * 8u + lx;
        const uint py = gid.y * 8u + ly;
        float d5 = 0.0f;
        if (px < m5W && py < m5H) {
            const uint slx = lx * 2u;
            const uint sly = ly * 2u;
            const uint slx1 = min(slx + ((px * 2u + 1u < m4W) ? 1u : 0u), 15u);
            const uint sly1 = min(sly + ((py * 2u + 1u < m4H) ? 1u : 0u), 15u);
            d5 = max(
                max(s_maxA[sly][slx], s_maxA[sly][slx1]),
                max(s_maxA[sly1][slx], s_maxA[sly1][slx1]));
            if (((m4W & 1u) != 0u) && (px + 1u == m5W) && (slx + 2u < 16u) && (px * 2u + 2u < m4W)) {
                d5 = max(d5, max(s_maxA[sly][slx + 2u], s_maxA[sly1][slx + 2u]));
            }
            if (((m4H & 1u) != 0u) && (py + 1u == m5H) && (sly + 2u < 16u) && (py * 2u + 2u < m4H)) {
                d5 = max(d5, max(s_maxA[sly + 2u][slx], s_maxA[sly + 2u][slx1]));
            }
            if (mip5Uav != RESTIR_INVALID_DESCRIPTOR) {
                RWTexture2D<float> out5 = ResourceDescriptorHeap[mip5Uav];
                out5[uint2(px, py)] = d5;
            }
        }
        s_maxB[ly][lx] = d5;
    }
    if (tailMips < 3u) {
        return;
    }
    GroupMemoryBarrierWithGroupSync();

    if (lx < 4u && ly < 4u) {
        const uint px = gid.x * 4u + lx;
        const uint py = gid.y * 4u + ly;
        if (px < m6W && py < m6H) {
            const uint slx = lx * 2u;
            const uint sly = ly * 2u;
            const uint slx1 = min(slx + ((px * 2u + 1u < m5W) ? 1u : 0u), 7u);
            const uint sly1 = min(sly + ((py * 2u + 1u < m5H) ? 1u : 0u), 7u);
            float d6 = max(
                max(s_maxB[sly][slx], s_maxB[sly][slx1]),
                max(s_maxB[sly1][slx], s_maxB[sly1][slx1]));
            if (((m5W & 1u) != 0u) && (px + 1u == m6W) && (slx + 2u < 8u) && (px * 2u + 2u < m5W)) {
                d6 = max(d6, max(s_maxB[sly][slx + 2u], s_maxB[sly1][slx + 2u]));
            }
            if (((m5H & 1u) != 0u) && (py + 1u == m6H) && (sly + 2u < 8u) && (py * 2u + 2u < m5H)) {
                d6 = max(d6, max(s_maxB[sly + 2u][slx], s_maxB[sly + 2u][slx1]));
            }
            if (mip6Uav != RESTIR_INVALID_DESCRIPTOR) {
                RWTexture2D<float> out6 = ResourceDescriptorHeap[mip6Uav];
                out6[uint2(px, py)] = d6;
            }
        }
    }
}

// Root constants:
// r0=srcHdrSrv, r1=radMip0Uav, r2=radMip1Uav, r3=radMip2Uav, r4=radMip3Uav, r5=radMip4Uav,
// r6=fullW, r7=fullH, r8=mipCount(1..5), r9=mip1W, r10=mip1H
[numthreads(16, 16, 1)]
void RestirBuildRadianceMipCS(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    const uint srcHdrSrv = r0;
    const uint mip0Uav = r1;
    const uint mip1Uav = r2;
    const uint mip2Uav = r3;
    const uint mip3Uav = r4;
    const uint mip4Uav = r5;
    const uint fullW = r6;
    const uint fullH = r7;
    const uint mipCount = r8;
    const uint mip1W = r9;
    const uint mip1H = r10;

    const uint lx = gtid.x;
    const uint ly = gtid.y;

    float3 avg1 = float3(0.0f, 0.0f, 0.0f);
    float log1 = kRestirLogEmpty;
    if (dtid.x < mip1W && dtid.y < mip1H) {
        Texture2D<float4> srcHdr = ResourceDescriptorHeap[srcHdrSrv];
        RWTexture2D<float4> out0 = ResourceDescriptorHeap[mip0Uav];

        const uint sx = dtid.x * 2u;
        const uint sy = dtid.y * 2u;
        const bool hasX1 = (sx + 1u < fullW);
        const bool hasY1 = (sy + 1u < fullH);

        const float3 c00 = RestirSoftClampRadiance(srcHdr.Load(int3(int2(sx, sy), 0)).rgb, 64.0f);
        out0[uint2(sx, sy)] = float4(c00, 1.0f);
        float3 sum = c00;
        float cnt = 1.0f;
        float lSum = 0.0f;
        float lCnt = 0.0f;
        const float l00 = RestirLogLum(c00);
        if (l00 > -29.0f) { lSum += l00; lCnt += 1.0f; }

        if (hasX1) {
            const float3 c10 = RestirSoftClampRadiance(srcHdr.Load(int3(int2(sx + 1u, sy), 0)).rgb, 64.0f);
            out0[uint2(sx + 1u, sy)] = float4(c10, 1.0f);
            sum += c10;
            cnt += 1.0f;
            const float l10 = RestirLogLum(c10);
            if (l10 > -29.0f) { lSum += l10; lCnt += 1.0f; }
        }
        if (hasY1) {
            const float3 c01 = RestirSoftClampRadiance(srcHdr.Load(int3(int2(sx, sy + 1u), 0)).rgb, 64.0f);
            out0[uint2(sx, sy + 1u)] = float4(c01, 1.0f);
            sum += c01;
            cnt += 1.0f;
            const float l01 = RestirLogLum(c01);
            if (l01 > -29.0f) { lSum += l01; lCnt += 1.0f; }
        }
        if (hasX1 && hasY1) {
            const float3 c11 = RestirSoftClampRadiance(srcHdr.Load(int3(int2(sx + 1u, sy + 1u), 0)).rgb, 64.0f);
            out0[uint2(sx + 1u, sy + 1u)] = float4(c11, 1.0f);
            sum += c11;
            cnt += 1.0f;
            const float l11 = RestirLogLum(c11);
            if (l11 > -29.0f) { lSum += l11; lCnt += 1.0f; }
        }

        const bool extraX = ((fullW & 1u) != 0u) && (dtid.x + 1u == mip1W) && (sx + 2u < fullW);
        const bool extraY = ((fullH & 1u) != 0u) && (dtid.y + 1u == mip1H) && (sy + 2u < fullH);
        if (extraX) {
            const float3 cx0 = RestirSoftClampRadiance(srcHdr.Load(int3(int2(sx + 2u, sy), 0)).rgb, 64.0f);
            out0[uint2(sx + 2u, sy)] = float4(cx0, 1.0f);
            if (hasY1) {
                const float3 cx1 = RestirSoftClampRadiance(srcHdr.Load(int3(int2(sx + 2u, sy + 1u), 0)).rgb, 64.0f);
                out0[uint2(sx + 2u, sy + 1u)] = float4(cx1, 1.0f);
            }
        }
        if (extraY) {
            const float3 cy0 = RestirSoftClampRadiance(srcHdr.Load(int3(int2(sx, sy + 2u), 0)).rgb, 64.0f);
            out0[uint2(sx, sy + 2u)] = float4(cy0, 1.0f);
            if (hasX1) {
                const float3 cy1 = RestirSoftClampRadiance(srcHdr.Load(int3(int2(sx + 1u, sy + 2u), 0)).rgb, 64.0f);
                out0[uint2(sx + 1u, sy + 2u)] = float4(cy1, 1.0f);
            }
        }
        if (extraX && extraY) {
            const float3 cxy = RestirSoftClampRadiance(srcHdr.Load(int3(int2(sx + 2u, sy + 2u), 0)).rgb, 64.0f);
            out0[uint2(sx + 2u, sy + 2u)] = float4(cxy, 1.0f);
        }

        avg1 = sum / cnt;
        log1 = (lCnt > 0.0f) ? (lSum / lCnt) : kRestirLogEmpty;
        if (mipCount >= 2u && mip1Uav != RESTIR_INVALID_DESCRIPTOR) {
            RWTexture2D<float4> out1 = ResourceDescriptorHeap[mip1Uav];
            out1[dtid.xy] = float4(avg1, log1);
        }
    }

    s_radA[ly][lx] = avg1;
    s_logA[ly][lx] = log1;
    if (mipCount < 3u) {
        return;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint mip2W = max(1u, mip1W >> 1u);
    const uint mip2H = max(1u, mip1H >> 1u);
    const uint mip3W = max(1u, mip2W >> 1u);
    const uint mip3H = max(1u, mip2H >> 1u);
    const uint mip4W = max(1u, mip3W >> 1u);
    const uint mip4H = max(1u, mip3H >> 1u);

    if (lx < 8u && ly < 8u) {
        const uint px = gid.x * 8u + lx;
        const uint py = gid.y * 8u + ly;
        float3 avg2 = float3(0.0f, 0.0f, 0.0f);
        float log2v = kRestirLogEmpty;
        if (px < mip2W && py < mip2H) {
            const uint slx = lx * 2u;
            const uint sly = ly * 2u;
            const uint slx1 = min(slx + ((px * 2u + 1u < mip1W) ? 1u : 0u), 15u);
            const uint sly1 = min(sly + ((py * 2u + 1u < mip1H) ? 1u : 0u), 15u);
            avg2 = 0.25f * (s_radA[sly][slx] + s_radA[sly][slx1] + s_radA[sly1][slx] + s_radA[sly1][slx1]);
            log2v = RestirAvgLog4(s_logA[sly][slx], s_logA[sly][slx1], s_logA[sly1][slx], s_logA[sly1][slx1]);
            if (mip2Uav != RESTIR_INVALID_DESCRIPTOR) {
                RWTexture2D<float4> out2 = ResourceDescriptorHeap[mip2Uav];
                out2[uint2(px, py)] = float4(avg2, log2v);
            }
        }
        s_radB[ly][lx] = avg2;
        s_logB[ly][lx] = log2v;
    }
    if (mipCount < 4u) {
        return;
    }
    GroupMemoryBarrierWithGroupSync();

    if (lx < 4u && ly < 4u) {
        const uint px = gid.x * 4u + lx;
        const uint py = gid.y * 4u + ly;
        float3 avg3 = float3(0.0f, 0.0f, 0.0f);
        float log3v = kRestirLogEmpty;
        if (px < mip3W && py < mip3H) {
            const uint slx = lx * 2u;
            const uint sly = ly * 2u;
            const uint slx1 = min(slx + ((px * 2u + 1u < mip2W) ? 1u : 0u), 7u);
            const uint sly1 = min(sly + ((py * 2u + 1u < mip2H) ? 1u : 0u), 7u);
            avg3 = 0.25f * (s_radB[sly][slx] + s_radB[sly][slx1] + s_radB[sly1][slx] + s_radB[sly1][slx1]);
            log3v = RestirAvgLog4(s_logB[sly][slx], s_logB[sly][slx1], s_logB[sly1][slx], s_logB[sly1][slx1]);
            if (mip3Uav != RESTIR_INVALID_DESCRIPTOR) {
                RWTexture2D<float4> out3 = ResourceDescriptorHeap[mip3Uav];
                out3[uint2(px, py)] = float4(avg3, log3v);
            }
        }
        s_radA[ly][lx] = avg3;
        s_logA[ly][lx] = log3v;
    }
    if (mipCount < 5u) {
        return;
    }
    GroupMemoryBarrierWithGroupSync();

    if (lx < 2u && ly < 2u) {
        const uint px = gid.x * 2u + lx;
        const uint py = gid.y * 2u + ly;
        if (px < mip4W && py < mip4H) {
            const uint slx = lx * 2u;
            const uint sly = ly * 2u;
            const uint slx1 = min(slx + ((px * 2u + 1u < mip3W) ? 1u : 0u), 3u);
            const uint sly1 = min(sly + ((py * 2u + 1u < mip3H) ? 1u : 0u), 3u);
            const float3 avg4 = 0.25f * (s_radA[sly][slx] + s_radA[sly][slx1] + s_radA[sly1][slx] + s_radA[sly1][slx1]);
            const float log4v = RestirAvgLog4(s_logA[sly][slx], s_logA[sly][slx1], s_logA[sly1][slx], s_logA[sly1][slx1]);
            if (mip4Uav != RESTIR_INVALID_DESCRIPTOR) {
                RWTexture2D<float4> out4 = ResourceDescriptorHeap[mip4Uav];
                out4[uint2(px, py)] = float4(avg4, log4v);
            }
        }
    }
}
