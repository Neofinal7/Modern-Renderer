#include "scene_constants.hlsli"

// Root constants (universal bindless root signature: 16 DWORDs at b0).
// VbaoMainCS uses:
//   aoCbvIndex, depthSrvIndex, hzbSrvIndex, gbufCSrvIndex,
//   aoRawUavIndex, pointClampSamplerIndex, linearClampSamplerIndex,
//   screenWidth, screenHeight, ...
// VbaoDenoiseCS uses:
//   aoCbvIndex, depthSrvIndex, hzbSrvIndex (unused), gbufCSrvIndex,
//   aoRawSrvIndex (slot 4), aoHistorySrvIndex (slot 5), aoOutUavIndex (slot 6),
//   pointClampSamplerIndex (slot 7), linearClampSamplerIndex (slot 8),
//   screenWidth (slot 9), screenHeight (slot 10), ...
cbuffer RootConstants : register(b0) {
    uint aoCbvIndex;
    uint depthSrvIndex;
    uint hzbSrvIndex;
    uint gbufCSrvIndex;
    uint aoTargetIndex;           // Main: aoRawUavIndex | Denoise: aoRawSrvIndex
    uint aoHistorySrvIndex;       // UINT32_MAX when invalid/unused
    uint aoOutUavIndex;           // Denoise: final denoised R8_UNORM UAV
    uint pointClampSamplerIndex;
    uint linearClampSamplerIndex;
    uint screenWidth;
    uint screenHeight;
    uint reserved[5];
};

struct ScreenSpaceAoConstants {
    row_major float4x4 viewProj;
    row_major float4x4 invViewProj;
    row_major float4x4 prevViewProj;
    float4 cameraPos;    // xyz = world camera pos, w = invAspect
    float4 camRight;     // xyz = normalized right, w = tanHalfFovX
    float4 camUp;        // xyz = normalized up, w = tanHalfFovY
    float4 camForward;   // xyz = normalized forward, w = nearPlane
    float2 resolution;
    float2 invResolution;
    float  radius;       // World-space AO radius (meters)
    float  intensity;    // Power curve exponent (1.0 = linear, >1.0 = stronger)
    float  thickness;    // World-space occluder thickness for VBAO bitmask (meters)
    float  falloffStart; // Fraction of radius where attenuation begins
    uint   hzbMipCount;
    uint   frameIndex;
    uint   sliceCount;
    uint   stepsPerSide;
    float  temporalBlend;
    uint   historyValid;
    float  normalBias;
    float  pad0;
};

static const uint kInvalidDescriptor = 0xFFFFFFFFu;
static const float kTwoPi = 6.28318530718f;
static const float kHalfPi = 1.57079632679f;
static const float kLog2E = 1.44269504089f;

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

// 2D Morton (Z-order) decode for 8x8 tile indices (0..63).
// Improves L1/L2 texture cache locality during radial depth/HZB marching.
uint2 DecodeMorton2D(uint code) {
    uint x = code & 0x55555555u;
    x = (x | (x >> 1u)) & 0x33333333u;
    x = (x | (x >> 2u)) & 0x0F0F0F0Fu;

    uint y = (code >> 1u) & 0x55555555u;
    y = (y | (y >> 1u)) & 0x33333333u;
    y = (y | (y >> 2u)) & 0x0F0F0F0Fu;
    return uint2(x, y);
}

// Spatiotemporal interleaved gradient noise in [0, 1).
float InterleavedGradientNoise(float2 px, uint frameIndex) {
    const float2 p = px + float(frameIndex & 63u) * float2(5.588238f, 5.588238f);
    return frac(52.9829189f * frac(dot(p, float2(0.06711056f, 0.00583715f))));
}

float3 ReconstructWorldPos(float2 uv, float reverseZDepth, row_major float4x4 invViewProj) {
    const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    const float4 worldH = mul(float4(ndc, reverseZDepth, 1.0f), invViewProj);
    return worldH.xyz / max(abs(worldH.w), 1e-6f);
}

float LinearizeReverseZ(float reverseZDepth, float nearPlane) {
    return nearPlane / max(reverseZDepth, 1e-6f);
}

// Computes a 32-bit visibility bitmask span for [frontAngle, backAngle] mapped
// over the hemisphere [-PI/2, +PI/2] around the projected slice normal.
uint ComputeArcBitmask(float frontAngle, float backAngle) {
    float loAngle = min(frontAngle, backAngle);
    float hiAngle = max(frontAngle, backAngle);

    if (hiAngle <= -kHalfPi || loAngle >= kHalfPi || (hiAngle - loAngle) <= 1e-4f) {
        return 0u;
    }

    const float normLo = saturate((loAngle + kHalfPi) * (1.0f / PI));
    const float normHi = saturate((hiAngle + kHalfPi) * (1.0f / PI));

    const uint bitLo = min(uint(floor(normLo * 32.0f)), 31u);
    const uint bitHi = min(uint(floor(normHi * 32.0f)), 31u);
    const uint bitCount = (bitHi - bitLo) + 1u;

    const uint spanMask = (bitCount >= 32u) ? 0xFFFFFFFFu : ((1u << bitCount) - 1u);
    return spanMask << bitLo;
}

// Branchless atan2(t, n) mapped directly to [0, 32] bitmask units.
// Clamps n <= 0 naturally to the grazing horizon (0.002 / 31.998).
// Max error vs exact atan2: 0.000192 rad (0.00196 bits out of 32).
float AngleToBit32(float t, float n) {
    const float at = abs(t);
    const float an = max(n, 0.0f);
    const float denom = an + at;
    const float w = (denom > 0.0f) ? (at * rcp(denom) - 0.5f) : -0.5f;
    const float w2 = w * w;
    const float halfBit = 8.0f + w * ((((-53.177720f * w2 + 48.541979f) * w2 - 26.258894f) * w2) + 20.357833f);
    return (t >= 0.0f) ? (16.0f + halfBit) : (16.0f - halfBit);
}

// Inputs are in [0, 32] bitmask units (16.0 = normal, 0.0 = -PI/2, 32.0 = +PI/2).
uint ComputeArcBitmaskFromBits(float frontBit, float backBit) {
    const float loBit = min(frontBit, backBit);
    const float hiBit = max(frontBit, backBit);
    if (hiBit <= 0.0f || loBit >= 32.0f || (hiBit - loBit) <= 0.0010186f) {
        return 0u;
    }
    const uint bitLo = uint(clamp(loBit, 0.0f, 31.0f));
    const uint bitHi = uint(clamp(hiBit, 0.0f, 31.0f));
    const uint bitCount = (bitHi - bitLo) + 1u; // strictly in [1, 32]
    return (0xFFFFFFFFu >> (32u - bitCount)) << bitLo;
}

float SampleDepthHzb(
    Texture2D<float> depthTex,
    int2 clampedPx) {
    // EternaPolyCulling's HZB pyramid uses min-depth (farthest Reverse-Z, sky = 0.0)
    // for occlusion culling, which pushes depths backward and erodes AO near edges.
    // Always sample full-resolution depth mip 0 for exact, leak-free AO.
    return depthTex.Load(int3(clampedPx, 0));
}

// -----------------------------------------------------------------------------
// Entry 1: HZB-Guided Morton-Ordered 32-bit Visibility Bitmask AO (VBAO)
// -----------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void VbaoMainCS(
    uint3 gid : SV_GroupID,
    uint gidx : SV_GroupIndex) {
    const uint2 tileLocal = DecodeMorton2D(gidx);
    const uint2 px = gid.xy * 8u + tileLocal;
    if (px.x >= screenWidth || px.y >= screenHeight) {
        return;
    }

    ConstantBuffer<ScreenSpaceAoConstants> cb = ResourceDescriptorHeap[aoCbvIndex];
    Texture2D<float> depthTex = ResourceDescriptorHeap[depthSrvIndex];
    RWTexture2D<float> aoRawOut = ResourceDescriptorHeap[aoTargetIndex];

    const float centerDepth = depthTex.Load(int3(int2(px), 0));
    if (WaveActiveAllTrue(centerDepth <= 0.0f) || centerDepth <= 0.0f) {
        aoRawOut[px] = 1.0f;
        return;
    }

    Texture2D<uint2> gbufC = ResourceDescriptorHeap[gbufCSrvIndex];

    const uint2 gc = gbufC.Load(int3(int2(px), 0));
    const float3 normalW = UnpackOctNormal32(gc.x);

    const float2 res = cb.resolution;
    const float2 invRes = cb.invResolution;
    const float2 pxCenter = float2(px) + 0.5f;
    const float2 uv = pxCenter * invRes;
    const float2 centerNdc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);

    const float nearPlane = max(cb.camForward.w, 1e-3f);
    const float3 camRightScaled = cb.camRight.xyz * cb.camRight.w;
    const float3 camUpScaled = cb.camUp.xyz * cb.camUp.w;
    const float3 centerRay = cb.camForward.xyz + camRightScaled * centerNdc.x + camUpScaled * centerNdc.y;
    const float centerZ = LinearizeReverseZ(centerDepth, nearPlane);

    // Camera-relative world position avoids adding/subtracting cameraPos in the inner loop.
    const float3 worldPosRel = centerRay * centerZ + normalW * cb.normalBias;
    const float3 toCam = -worldPosRel;
    const float3 viewDir = toCam * rsqrt(max(dot(toCam, toCam), 1e-8f));

    const float linearZ = max(dot(worldPosRel, cb.camForward.xyz), nearPlane);

    // Project world-space radius to screen pixels using vertical FOV.
    const float tanHalfFovY = max(cb.camUp.w, 1e-4f);
    const float pixelsPerMeter = (0.5f * res.y) / (linearZ * tanHalfFovY);
    const float radius = cb.radius;
    const float screenRadiusPx = clamp(radius * pixelsPerMeter, 4.0f, 160.0f);

    const uint sliceCount = max(cb.sliceCount, 1u);
    const uint stepsPerSide = max(cb.stepsPerSide, 1u);
    const float phiScale = PI / float(sliceCount);
    const float invStepsPerSide = 1.0f / float(stepsPerSide);
    const float noiseAngle = InterleavedGradientNoise(float2(px), cb.frameIndex);
    const float noiseStep = InterleavedGradientNoise(float2(px) + float2(17.0f, 31.0f), cb.frameIndex + 7u);

    const float radiusSq = radius * radius;
    const float falloffStartDist = radius * saturate(cb.falloffStart);
    const float falloffStartDistSq = falloffStartDist * falloffStartDist;
    const float invFalloffRange = 1.0f / max(radius - falloffStartDist, 1e-4f);
    const float thickness = max(cb.thickness, 0.02f);
    const float3 backOffset = viewDir * thickness;
    const int2 maxPx = int2(int(screenWidth) - 1, int(screenHeight) - 1);

    const float3 rayStepX = camRightScaled * (2.0f * invRes.x);
    const float3 rayStepY = camUpScaled * (-2.0f * invRes.y);

    float totalVisibility = 0.0f;
    float totalWeight = 0.0f;

    [loop]
    for (uint sIdx = 0u; sIdx < sliceCount; ++sIdx) {
        const float phi = (float(sIdx) + noiseAngle) * phiScale;
        float sinPhi, cosPhi;
        sincos(phi, sinPhi, cosPhi);

        // Screen-space march direction (pixel space: +x right, +y down).
        const float2 sliceDirPx = float2(cosPhi, sinPhi);
        // camRight and camUp are orthonormal, so sliceDirW is already unit length.
        const float3 sliceDirW = cb.camRight.xyz * cosPhi - cb.camUp.xyz * sinPhi;

        // Slice plane normal & projected surface normal in the (sliceDirW, viewDir) plane.
        const float3 orthoDirW = cross(viewDir, sliceDirW);
        const float3 projNormal = normalW - orthoDirW * dot(normalW, orthoDirW);
        const float projNormalLenSq = dot(projNormal, projNormal);
        if (projNormalLenSq < 1e-8f) {
            continue;
        }
        const float invProjNormalLen = rsqrt(projNormalLenSq);
        const float projNormalLen = projNormalLenSq * invProjNormalLen;
        const float3 nSlice = projNormal * invProjNormalLen;
        // Orthonormal tangent inside the slice plane perpendicular to nSlice.
        const float3 tSlice = normalize(cross(orthoDirW, nSlice));

        // Pre-project assumed slab thickness offset onto the slice basis.
        const float backOffsetN = dot(backOffset, nSlice);
        const float backOffsetT = dot(backOffset, tSlice);
        const float3 sliceRayStepBase = rayStepX * sliceDirPx.x + rayStepY * sliceDirPx.y;

        uint occMask = 0u;

        // Fused positive & negative march with 2x MLP (back-to-back depth loads)
        // and bit-exact duplicate-tap elimination.
        int2 prevPxPos = int2(px);
        int2 prevPxNeg = int2(px);
        bool alivePos = true;
        bool aliveNeg = true;

        [loop]
        for (uint stepIdx = 0u; stepIdx < stepsPerSide; ++stepIdx) {
            const float u = (float(stepIdx) + noiseStep) * invStepsPerSide;
            // Quadratic concentration near center captures thin geometry (chair legs, railings).
            const float stepPx = max(1.0f, screenRadiusPx * (u * u));
            const float2 offsetPx = sliceDirPx * stepPx;

            const float2 posPxF = pxCenter + offsetPx;
            const float2 negPxF = pxCenter - offsetPx;

            bool doPos = alivePos;
            bool doNeg = aliveNeg;
            if (doPos && (posPxF.x <= 0.0f || posPxF.x >= res.x || posPxF.y <= 0.0f || posPxF.y >= res.y)) {
                alivePos = false;
                doPos = false;
            }
            if (doNeg && (negPxF.x <= 0.0f || negPxF.x >= res.x || negPxF.y <= 0.0f || negPxF.y >= res.y)) {
                aliveNeg = false;
                doNeg = false;
            }
            if (!alivePos && !aliveNeg) {
                break;
            }

            const int2 posPxI = clamp(int2(posPxF), int2(0, 0), maxPx);
            const int2 negPxI = clamp(int2(negPxF), int2(0, 0), maxPx);

            if (doPos && all(posPxI == prevPxPos)) {
                doPos = false;
            } else if (doPos) {
                prevPxPos = posPxI;
            }
            if (doNeg && all(negPxI == prevPxNeg)) {
                doNeg = false;
            } else if (doNeg) {
                prevPxNeg = negPxI;
            }

            // Issue both depth loads back-to-back for 2x memory-level parallelism.
            const float posDepth = doPos ? SampleDepthHzb(depthTex, posPxI) : 0.0f;
            const float negDepth = doNeg ? SampleDepthHzb(depthTex, negPxI) : 0.0f;
            const float3 rayOffset = sliceRayStepBase * stepPx;

            if (posDepth > 0.0f) {
                const float sampleZ = nearPlane * rcp(max(posDepth, 1e-6f));
                const float3 deltaFront = (centerRay + rayOffset) * sampleZ - worldPosRel;
                const float distSq = dot(deltaFront, deltaFront);
                if (distSq >= 1e-6f && distSq <= radiusSq) {
                    float fade = 1.0f;
                    if (distSq > falloffStartDistSq) {
                        const float dist = distSq * rsqrt(distSq);
                        fade = saturate((radius - dist) * invFalloffRange);
                    }
                    if (fade > 1e-3f) {
                        const float frontN = dot(deltaFront, nSlice);
                        const float frontT = dot(deltaFront, tSlice);
                        const float backN = frontN - backOffsetN;
                        const float backT = frontT - backOffsetT;
                        if (frontN > 0.0f || backN > 0.0f) {
                            float frontBit = AngleToBit32(frontT, frontN);
                            float backBit = AngleToBit32(backT, backN);
                            if (fade < 1.0f) {
                                const float horizonBit = (frontT >= 0.0f) ? 32.0f : 0.0f;
                                frontBit = lerp(horizonBit, frontBit, fade);
                                backBit = lerp(horizonBit, backBit, fade);
                            }
                            occMask |= ComputeArcBitmaskFromBits(frontBit, backBit);
                        }
                    }
                }
            }

            if (negDepth > 0.0f) {
                const float sampleZ = nearPlane * rcp(max(negDepth, 1e-6f));
                const float3 deltaFront = (centerRay - rayOffset) * sampleZ - worldPosRel;
                const float distSq = dot(deltaFront, deltaFront);
                if (distSq >= 1e-6f && distSq <= radiusSq) {
                    float fade = 1.0f;
                    if (distSq > falloffStartDistSq) {
                        const float dist = distSq * rsqrt(distSq);
                        fade = saturate((radius - dist) * invFalloffRange);
                    }
                    if (fade > 1e-3f) {
                        const float frontN = dot(deltaFront, nSlice);
                        const float frontT = dot(deltaFront, tSlice);
                        const float backN = frontN - backOffsetN;
                        const float backT = frontT - backOffsetT;
                        if (frontN > 0.0f || backN > 0.0f) {
                            float frontBit = AngleToBit32(frontT, frontN);
                            float backBit = AngleToBit32(backT, backN);
                            if (fade < 1.0f) {
                                const float horizonBit = (frontT >= 0.0f) ? 32.0f : 0.0f;
                                frontBit = lerp(horizonBit, frontBit, fade);
                                backBit = lerp(horizonBit, backBit, fade);
                            }
                            occMask |= ComputeArcBitmaskFromBits(frontBit, backBit);
                        }
                    }
                }
            }
        }

        const float sliceOcclusion = float(countbits(occMask)) * (1.0f / 32.0f);
        totalVisibility += projNormalLen * (1.0f - sliceOcclusion);
        totalWeight += projNormalLen;
    }

    const float rawVisibility = (totalWeight > 1e-4f) ? saturate(totalVisibility / totalWeight) : 1.0f;
    aoRawOut[px] = saturate(pow(rawVisibility, max(cb.intensity, 0.1f)));
}

groupshared float sTileZ[10][10];
groupshared float sTileAo[10][10];
groupshared float sTileNx[10][10];
groupshared float sTileNy[10][10];
groupshared float sTileNz[10][10];

// -----------------------------------------------------------------------------
// Entry 2: Depth- & Normal-Aware Bilateral Spatial + Temporal AO Filter
// Uses a 10x10 groupshared SoA tile (bit-exact, ~5.76x fewer texture loads).
// -----------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void VbaoDenoiseCS(
    uint3 gid  : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    uint  gidx : SV_GroupIndex) {
    ConstantBuffer<ScreenSpaceAoConstants> cb = ResourceDescriptorHeap[aoCbvIndex];
    Texture2D<float> depthTex = ResourceDescriptorHeap[depthSrvIndex];
    Texture2D<float> aoRawTex = ResourceDescriptorHeap[aoTargetIndex];
    Texture2D<uint2> gbufC = ResourceDescriptorHeap[gbufCSrvIndex];
    RWTexture2D<float> aoOut = ResourceDescriptorHeap[aoOutUavIndex];

    const int2 maxPx = int2(int(screenWidth) - 1, int(screenHeight) - 1);
    const int2 tileOrigin = int2(gid.xy * 8u) - int2(1, 1);
    const float nearPlane = max(cb.camForward.w, 1e-3f);

    // Cooperatively load 10x10 tile (100 entries across 64 threads, max 2 iterations/thread).
    [unroll(2)]
    for (uint iter = 0u; iter < 2u; ++iter) {
        const uint i = gidx + iter * 64u;
        if (i >= 100u) {
            break;
        }
        const uint ty = i / 10u;
        const uint tx = i - ty * 10u;
        const int2 spx = clamp(tileOrigin + int2(int(tx), int(ty)), int2(0, 0), maxPx);

        const float sDepth = depthTex.Load(int3(spx, 0));
        if (sDepth > 0.0f) {
            sTileZ[ty][tx] = LinearizeReverseZ(sDepth, nearPlane);
            sTileAo[ty][tx] = aoRawTex.Load(int3(spx, 0));
            const float3 n = UnpackOctNormal32(gbufC.Load(int3(spx, 0)).x);
            sTileNx[ty][tx] = n.x;
            sTileNy[ty][tx] = n.y;
            sTileNz[ty][tx] = n.z;
        } else {
            sTileZ[ty][tx] = 0.0f;
            sTileAo[ty][tx] = 1.0f;
            sTileNx[ty][tx] = 0.0f;
            sTileNy[ty][tx] = 0.0f;
            sTileNz[ty][tx] = 0.0f;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    const uint2 px = gid.xy * 8u + gtid.xy;
    if (px.x >= screenWidth || px.y >= screenHeight) {
        return;
    }

    const int cx = int(gtid.x) + 1;
    const int cy = int(gtid.y) + 1;
    const float centerZ = sTileZ[cy][cx];
    if (WaveActiveAllTrue(centerZ <= 0.0f) || centerZ <= 0.0f) {
        aoOut[px] = 1.0f;
        return;
    }

    const float3 centerN = float3(sTileNx[cy][cx], sTileNy[cy][cx], sTileNz[cy][cx]);
    const float centerAo = sTileAo[cy][cx];

    float sumAo = centerAo * 2.0f;
    float sumWeight = 2.0f;
    float minAo = centerAo;
    float maxAo = centerAo;

    const float zSigma = max(0.03f * centerZ, 0.05f);
    const float negInvTwoZSigmaSqLog2e = (-0.5f * kLog2E) / (zSigma * zSigma);

    // 3x3 edge-preserving bilateral filter reading purely from LDS.
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            const int tx = cx + dx;
            const int ty = cy + dy;
            const float sZ = sTileZ[ty][tx];
            if (sZ <= 0.0f) {
                continue;
            }

            const float dz = sZ - centerZ;
            const float wDepth = exp2(dz * dz * negInvTwoZSigmaSqLog2e);

            const float3 sN = float3(sTileNx[ty][tx], sTileNy[ty][tx], sTileNz[ty][tx]);
            const float ndot = saturate(dot(centerN, sN));
            const float ndot2 = ndot * ndot;
            const float wNormal = ndot2 * ndot2;

            const float wSpatial = (dx == 0 || dy == 0) ? 1.0f : 0.7071f;
            const float w = wSpatial * wDepth * wNormal;

            const float sAo = sTileAo[ty][tx];
            sumAo += sAo * w;
            sumWeight += w;
            minAo = min(minAo, sAo);
            maxAo = max(maxAo, sAo);
        }
    }

    float filteredAo = saturate(sumAo / max(sumWeight, 1e-4f));

    // Temporal accumulation with local neighborhood clamping to prevent ghosting.
    if (cb.historyValid != 0u && aoHistorySrvIndex != kInvalidDescriptor) {
        const float2 uv = (float2(px) + 0.5f) * cb.invResolution;
        const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
        const float3 centerRay = cb.camForward.xyz
            + cb.camRight.xyz * (ndc.x * cb.camRight.w)
            + cb.camUp.xyz * (ndc.y * cb.camUp.w);
        const float3 worldPos = cb.cameraPos.xyz + centerRay * centerZ;
        const float4 prevClip = mul(float4(worldPos, 1.0f), cb.prevViewProj);
        if (prevClip.w > 1e-4f) {
            const float2 prevNdc = prevClip.xy / prevClip.w;
            const float2 prevUv = float2(prevNdc.x * 0.5f + 0.5f, 0.5f - prevNdc.y * 0.5f);
            if (prevUv.x >= 0.0f && prevUv.x <= 1.0f && prevUv.y >= 0.0f && prevUv.y <= 1.0f) {
                Texture2D<float> historyTex = ResourceDescriptorHeap[aoHistorySrvIndex];
                SamplerState linClamp = SamplerDescriptorHeap[linearClampSamplerIndex];
                const float historyAo = historyTex.SampleLevel(linClamp, prevUv, 0.0f);
                const float clampMargin = 0.08f;
                const float clampedHistory = clamp(historyAo, max(0.0f, minAo - clampMargin), min(1.0f, maxAo + clampMargin));
                filteredAo = lerp(clampedHistory, filteredAo, saturate(cb.temporalBlend));
            }
        }
    }

    aoOut[px] = saturate(filteredAo);
}
