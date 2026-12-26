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
    uint aoResShift;              // DWORD 11: 0 = Full, 1 = Half, 2 = Quarter
    uint reserved0;
    uint reserved1;
    uint reserved2;
    uint reserved3;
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

// Spatiotemporal R2-animated interleaved gradient noise in [0, 1).
float InterleavedGradientNoise(float2 px, uint frameIndex) {
    const float ign = frac(52.9829189f * frac(dot(px, float2(0.06711056f, 0.00583715f))));
    return frac(ign + float(frameIndex & 1023u) * 0.754877666f);
}

float InterleavedGradientNoiseStep(float2 px, uint frameIndex) {
    const float ign = frac(52.9829189f * frac(dot(px + float2(17.0f, 31.0f), float2(0.06711056f, 0.00583715f))));
    return frac(ign + float(frameIndex & 1023u) * 0.569840291f);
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

// Cosine-weighted visibility bitmask projection: maps sin(theta) = t / length(t, n)
// directly to [0, 32] bit units (16.0 = normal, 0.0 = -PI/2, 32.0 = +PI/2).
// Because d(sin(theta)) = cos(theta) d(theta), countbits(occMask)/32 evaluates exact
// cosine-weighted Lambertian occlusion in the slice plane with fewer ALU ops than atan2.
float SinToBit32(float t, float n) {
    if (n <= 0.0f) {
        return (t >= 0.0f) ? 32.0f : 0.0f;
    }
    const float s = clamp(t * rsqrt(max(t * t + n * n, 1e-10f)), -1.0f, 1.0f);
    return 16.0f + 16.0f * s;
}

// Inputs are in [0, 32] bitmask units (16.0 = normal, 0.0 = -PI/2, 32.0 = +PI/2).
uint ComputeArcBitmaskFromBits(float frontBit, float backBit) {
    const float loBit = min(frontBit, backBit);
    const float hiBit = max(frontBit, backBit);
    if (hiBit <= 0.0f || loBit >= 32.0f || (hiBit - loBit) <= 0.05f) {
        return 0u;
    }
    const uint bitLo = uint(clamp(floor(loBit + 0.5f), 0.0f, 32.0f));
    const uint bitHi = uint(clamp(floor(hiBit + 0.5f), 0.0f, 32.0f));
    if (bitHi <= bitLo) {
        return 0u;
    }
    const uint bitCount = bitHi - bitLo; // strictly in [1, 32]
    return (0xFFFFFFFFu >> (32u - bitCount)) << bitLo;
}

uint ComputeSampleBitmask(
    float3 deltaFront,
    float3 nSlice,
    float3 tSlice,
    float backOffsetN,
    float backOffsetT,
    float fade) {
    const float frontN = dot(deltaFront, nSlice);
    const float frontT = dot(deltaFront, tSlice);
    const float backN = frontN - backOffsetN;
    const float backT = frontT - backOffsetT;
    if (frontN <= 1e-4f && backN <= 1e-4f) {
        return 0u;
    }
    float frontBit = SinToBit32(frontT, frontN);
    float backBit = SinToBit32(backT, backN);
    if (fade < 1.0f) {
        const float horizonBit = ((frontN > 0.0f ? frontT : backT) >= 0.0f) ? 32.0f : 0.0f;
        frontBit = lerp(horizonBit, frontBit, fade);
        backBit = lerp(horizonBit, backBit, fade);
    }
    return ComputeArcBitmaskFromBits(frontBit, backBit);
}

float SampleDepthHzb(
    Texture2D<float> depthTex,
    int2 clampedPx) {
    // EternaPolyCulling's HZB pyramid uses min-depth (farthest Reverse-Z, sky = 0.0)
    // for occlusion culling, which pushes depths backward and erodes AO near edges.
    // Always sample full-resolution depth mip 0 for exact, leak-free AO.
    return depthTex.Load(int3(clampedPx, 0));
}

int2 GetLowResRepFullPx(int2 lowPx, uint resShift, int2 maxPx) {
    if (resShift == 0u) {
        return clamp(lowPx, int2(0, 0), maxPx);
    }
    const int sampleOff = int((1u << resShift) >> 1u);
    return clamp((lowPx << resShift) + int2(sampleOff, sampleOff), int2(0, 0), maxPx);
}

// -----------------------------------------------------------------------------
// Entry 1: HZB-Guided Morton-Ordered 32-bit Visibility Bitmask AO (VBAO)
// -----------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void VbaoMainCS(
    uint3 gid : SV_GroupID,
    uint gidx : SV_GroupIndex) {
    const uint2 tileLocal = DecodeMorton2D(gidx);
    const uint2 outPx = gid.xy * 8u + tileLocal;
    const uint resShift = min(aoResShift, 2u); // 0 = Full, 1 = Half, 2 = Quarter
    const uint resScale = 1u << resShift;
    const uint mask = resScale - 1u;
    const uint dispatchW = (screenWidth + mask) >> resShift;
    const uint dispatchH = (screenHeight + mask) >> resShift;
    if (outPx.x >= dispatchW || outPx.y >= dispatchH) {
        return;
    }

    ConstantBuffer<ScreenSpaceAoConstants> cb = ResourceDescriptorHeap[aoCbvIndex];
    Texture2D<float> depthTex = ResourceDescriptorHeap[depthSrvIndex];
    RWTexture2D<float> aoRawOut = ResourceDescriptorHeap[aoTargetIndex];

    const uint2 px = uint2(GetLowResRepFullPx(int2(outPx), resShift, int2(int(screenWidth) - 1, int(screenHeight) - 1)));

    const float centerDepth = depthTex.Load(int3(int2(px), 0));
    if (WaveActiveAllTrue(centerDepth <= 0.0f) || centerDepth <= 0.0f) {
        aoRawOut[outPx] = 1.0f;
        return;
    }

    Texture2D<uint2> gbufC = ResourceDescriptorHeap[gbufCSrvIndex];

    const uint2 gc = gbufC.Load(int3(int2(px), 0));
    // Use the geometric normal for both origin bias and the occlusion hemisphere:
    // depth only encodes geometric triangles, so a normal-mapped shading normal would
    // tilt the hemisphere into flat surfaces and cause false self-occlusion.
    const float3 normalW = UnpackOctNormal32(gc.y);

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
    // Bias along the geometric normal so normal-mapped micro-relief does not shift the AO origin sideways.
    const float3 worldPosRel = centerRay * centerZ + normalW * cb.normalBias;
    const float3 toCam = -worldPosRel;
    const float3 viewDir = toCam * rsqrt(max(dot(toCam, toCam), 1e-8f));

    const float linearZ = max(dot(worldPosRel, cb.camForward.xyz), nearPlane);

    // Project world-space radius to screen pixels using vertical FOV.
    const float tanHalfFovY = max(cb.camUp.w, 1e-4f);
    const float pixelsPerMeter = (0.5f * res.y) / (linearZ * tanHalfFovY);
    const float radius = cb.radius;
    const float screenRadiusPx = clamp(radius * pixelsPerMeter, 4.0f, 140.0f);

    const uint sliceCount = max(cb.sliceCount, 1u);
    const uint stepsPerSide = max(cb.stepsPerSide, 1u);
    const float phiScale = PI / float(sliceCount);
    const float invStepsPerSide = 1.0f / float(stepsPerSide);
    const float noiseAngle = InterleavedGradientNoise(float2(outPx), cb.frameIndex);
    const float noiseStep = InterleavedGradientNoiseStep(float2(outPx), cb.frameIndex);

    const float radiusSq = radius * radius;
    const float falloffStartDist = radius * saturate(cb.falloffStart);
    const float falloffStartDistSq = falloffStartDist * falloffStartDist;
    const float invFalloffRange = 1.0f / max(radius - falloffStartDist, 1e-4f);
    const float baseThickness = max(cb.thickness, 0.02f);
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

        // Pre-project unit view-space slab direction onto the slice basis for distance-adaptive thickness.
        const float viewN = dot(viewDir, nSlice);
        const float viewT = dot(viewDir, tSlice);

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
            // Balanced linear-quadratic distribution captures thin contact geometry near center
            // without leaving wide outer gaps that cause vertical banding on flat walls.
            const float stepPx = max(1.0f, screenRadiusPx * lerp(u, u * u, 0.55f));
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

            if (posDepth > 0.0f) {
                const float2 posDeltaPx = (float2(posPxI) + 0.5f) - pxCenter;
                const float3 posRayOffset = rayStepX * posDeltaPx.x + rayStepY * posDeltaPx.y;
                const float sampleZ = nearPlane * rcp(max(posDepth, 1e-6f));
                const float3 deltaFront = (centerRay + posRayOffset) * sampleZ - worldPosRel;
                const float distSq = dot(deltaFront, deltaFront);
                if (distSq >= 1e-6f && distSq <= radiusSq) {
                    const float dist = distSq * rsqrt(distSq);
                    float fade = 1.0f;
                    if (distSq > falloffStartDistSq) {
                        const float t = saturate((radius - dist) * invFalloffRange);
                        fade = t * t * (3.0f - 2.0f * t);
                    }
                    if (fade > 1e-3f) {
                        const float thick = baseThickness * lerp(0.55f, 1.35f, saturate(dist / max(radius, 1e-4f)));
                        occMask |= ComputeSampleBitmask(deltaFront, nSlice, tSlice, viewN * thick, viewT * thick, fade);
                    }
                }
            }

            if (negDepth > 0.0f) {
                const float2 negDeltaPx = (float2(negPxI) + 0.5f) - pxCenter;
                const float3 negRayOffset = rayStepX * negDeltaPx.x + rayStepY * negDeltaPx.y;
                const float sampleZ = nearPlane * rcp(max(negDepth, 1e-6f));
                const float3 deltaFront = (centerRay + negRayOffset) * sampleZ - worldPosRel;
                const float distSq = dot(deltaFront, deltaFront);
                if (distSq >= 1e-6f && distSq <= radiusSq) {
                    const float dist = distSq * rsqrt(distSq);
                    float fade = 1.0f;
                    if (distSq > falloffStartDistSq) {
                        const float t = saturate((radius - dist) * invFalloffRange);
                        fade = t * t * (3.0f - 2.0f * t);
                    }
                    if (fade > 1e-3f) {
                        const float thick = baseThickness * lerp(0.55f, 1.35f, saturate(dist / max(radius, 1e-4f)));
                        occMask |= ComputeSampleBitmask(deltaFront, nSlice, tSlice, viewN * thick, viewT * thick, fade);
                    }
                }
            }
        }

        const float sliceOcclusion = float(countbits(occMask)) * (1.0f / 32.0f);
        totalVisibility += projNormalLen * (1.0f - sliceOcclusion);
        totalWeight += projNormalLen;
    }

    const float rawVisibility = (totalWeight > 1e-4f) ? saturate(totalVisibility / totalWeight) : 1.0f;
    aoRawOut[outPx] = saturate(pow(rawVisibility, max(cb.intensity, 0.1f)));
}

groupshared float sTileZ[12][12];
groupshared float sTileAo[12][12];
groupshared float sTileNx[12][12];
groupshared float sTileNy[12][12];
groupshared float sTileNz[12][12];

// -----------------------------------------------------------------------------
// Entry 2: Depth- & Normal-Aware Bilateral Spatial + Temporal AO Filter
// Uses a 12x12 groupshared SoA tile for a wide 5x5 full-res filter that eliminates
// banding/striping with zero extra per-neighbor texture loads.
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
    const float nearPlane = max(cb.camForward.w, 1e-3f);
    const uint resShift = min(aoResShift, 2u); // 0 = Full, 1 = Half, 2 = Quarter
    const uint resScale = 1u << resShift;
    const uint resMask = resScale - 1u;
    const int2 maxAoPx = int2(int((screenWidth + resMask) >> resShift) - 1, int((screenHeight + resMask) >> resShift) - 1);

    float filteredAo = 1.0f;
    float minAo = 1.0f;
    float maxAo = 0.0f;
    float centerZ = 0.0f;
    const uint2 px = gid.xy * 8u + gtid.xy;

    if (resShift == 0u) {
        // Full-res path: cooperatively load 12x12 tile (144 entries across 64 threads, max 3 iterations/thread).
        const int2 tileOrigin = int2(gid.xy * 8u) - int2(2, 2);
        [unroll(3)]
        for (uint iter = 0u; iter < 3u; ++iter) {
            const uint i = gidx + iter * 64u;
            if (i >= 144u) {
                break;
            }
            const uint ty = i / 12u;
            const uint tx = i - ty * 12u;
            const int2 spx = clamp(tileOrigin + int2(int(tx), int(ty)), int2(0, 0), maxPx);

            const float sDepth = depthTex.Load(int3(spx, 0));
            if (sDepth > 0.0f) {
                sTileZ[ty][tx] = LinearizeReverseZ(sDepth, nearPlane);
                sTileAo[ty][tx] = aoRawTex.Load(int3(spx, 0));
                const float3 n = UnpackOctNormal32(gbufC.Load(int3(spx, 0)).y);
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

        if (px.x >= screenWidth || px.y >= screenHeight) {
            return;
        }

        const int cx = int(gtid.x) + 2;
        const int cy = int(gtid.y) + 2;
        centerZ = sTileZ[cy][cx];
        if (WaveActiveAllTrue(centerZ <= 0.0f) || centerZ <= 0.0f) {
            aoOut[px] = 1.0f;
            return;
        }

        const float3 centerN = float3(sTileNx[cy][cx], sTileNy[cy][cx], sTileNz[cy][cx]);
        const float centerAo = sTileAo[cy][cx];

        float sumAo = centerAo;
        float sumWeight = 1.0f;
        minAo = centerAo;
        maxAo = centerAo;

        const float zSigma = max(0.028f * centerZ, 0.04f);
        const float negInvTwoZSigmaSqLog2e = (-0.5f * kLog2E) / (zSigma * zSigma);
        const float spatialSigma = 1.85f;
        const float negInvTwoSpatialSigmaSqLog2e = (-0.5f * kLog2E) / (spatialSigma * spatialSigma);

        // Fast 13-tap sparse-5x5 edge-preserving bilateral filter (3x3 core + 4 axial +/-2 taps)
        // reading purely from LDS: eliminates banding like 5x5 at ~2x lower ALU cost.
        static const int2 kKernel12[12] = {
            int2(-1, -1), int2( 0, -1), int2( 1, -1),
            int2(-1,  0),               int2( 1,  0),
            int2(-1,  1), int2( 0,  1), int2( 1,  1),
            int2(-2,  0), int2( 2,  0), int2( 0, -2), int2( 0,  2)
        };
        [unroll]
        for (uint k = 0u; k < 12u; ++k) {
            const int dx = kKernel12[k].x;
            const int dy = kKernel12[k].y;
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

            const float dist2 = float(dx * dx + dy * dy);
            const float wSpatial = exp2(dist2 * negInvTwoSpatialSigmaSqLog2e);
            const float w = wSpatial * wDepth * wNormal;

            const float sAo = sTileAo[ty][tx];
            sumAo += sAo * w;
            sumWeight += w;
            if (k < 8u && wDepth > 0.05f && ndot > 0.85f) {
                minAo = min(minAo, sAo);
                maxAo = max(maxAo, sAo);
            }
        }

        filteredAo = saturate(sumAo / max(sumWeight, 1e-4f));
    } else {
        // Half/Quarter-res path: compact single-pass LDS load of the low-res tile with 1-texel halo.
        // An 8x8 full-res group spans 4x4 (HALF -> 6x6=36 LDS) or 2x2 (QTR -> 4x4=16 LDS), both <= 64 threads.
        const uint tileSide = (8u >> resShift) + 2u;
        const int2 tileOriginLow = int2((gid.xy * 8u) >> resShift) - int2(1, 1);

        if (gidx < tileSide * tileSide) {
            const uint ty = gidx / tileSide;
            const uint tx = gidx - ty * tileSide;
            const int2 lowPx = clamp(tileOriginLow + int2(int(tx), int(ty)), int2(0, 0), maxAoPx);
            const int2 repFullPx = GetLowResRepFullPx(lowPx, resShift, maxPx);
            const float repDepth = depthTex.Load(int3(repFullPx, 0));
            if (repDepth > 0.0f) {
                sTileZ[ty][tx] = LinearizeReverseZ(repDepth, nearPlane);
                sTileAo[ty][tx] = aoRawTex.Load(int3(lowPx, 0));
                const float3 n = UnpackOctNormal32(gbufC.Load(int3(repFullPx, 0)).y);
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

        if (px.x >= screenWidth || px.y >= screenHeight) {
            return;
        }

        const float centerDepth = depthTex.Load(int3(int2(px), 0));
        if (WaveActiveAllTrue(centerDepth <= 0.0f) || centerDepth <= 0.0f) {
            aoOut[px] = 1.0f;
            return;
        }

        centerZ = LinearizeReverseZ(centerDepth, nearPlane);
        const float3 centerN = UnpackOctNormal32(gbufC.Load(int3(int2(px), 0)).y);

        const float resScaleF = float(resScale);
        const float invResScaleF = 1.0f / resScaleF;
        const float sampleOffF = float(resScale >> 1u);
        const int2 nearestLow = clamp(
            int2(floor((float2(px) - sampleOffF) * invResScaleF + 0.5f)),
            int2(0, 0),
            maxAoPx);

        const float zSigma = max(0.035f * centerZ, 0.05f);
        const float negInvTwoZSigmaSqLog2e = (-0.5f * kLog2E) / (zSigma * zSigma);
        // Smooth Gaussian spatial kernel in low-res texel units centered at exact representative pixels.
        const float sigmaLow = 1.15f;
        const float negInvTwoSpatialSigmaSqLog2e = (-0.5f * kLog2E) / (sigmaLow * sigmaLow);

        float sumAo = 0.0f;
        float sumW = 0.0f;
        float depthFallbackAo = 0.0f;
        float depthFallbackW = 0.0f;
        float spatialFallbackAo = 0.0f;
        float spatialFallbackW = 0.0f;
        float depthMinAo = 1.0f;
        float depthMaxAo = 0.0f;
        float anyMinAo = 1.0f;
        float anyMaxAo = 0.0f;
        bool hasDepthTap = false;

        const int maxTile = int(tileSide) - 1;
        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx) {
                const int2 lowPx = clamp(nearestLow + int2(dx, dy), int2(0, 0), maxAoPx);
                const int2 localIdx = clamp(lowPx - tileOriginLow, int2(0, 0), int2(maxTile, maxTile));
                const float repZ = sTileZ[localIdx.y][localIdx.x];
                if (repZ <= 0.0f) {
                    continue;
                }

                // Exact subpixel distance from full-res pixel to the low-res sample's actual representative pixel.
                const int2 repFullPx = GetLowResRepFullPx(lowPx, resShift, maxPx);
                const float2 distLow = (float2(px) - float2(repFullPx)) * invResScaleF;
                const float wSpatial = exp2(dot(distLow, distLow) * negInvTwoSpatialSigmaSqLog2e);

                const float lowAo = sTileAo[localIdx.y][localIdx.x];
                spatialFallbackAo += lowAo * wSpatial;
                spatialFallbackW += wSpatial;
                anyMinAo = min(anyMinAo, lowAo);
                anyMaxAo = max(anyMaxAo, lowAo);

                const float dz = repZ - centerZ;
                const float wDepth = exp2(dz * dz * negInvTwoZSigmaSqLog2e);
                const float wDepthSpatial = wSpatial * wDepth;
                depthFallbackAo += lowAo * wDepthSpatial;
                depthFallbackW += wDepthSpatial;
                if (wDepth > 0.05f) {
                    depthMinAo = min(depthMinAo, lowAo);
                    depthMaxAo = max(depthMaxAo, lowAo);
                    hasDepthTap = true;
                }

                const float3 repN = float3(
                    sTileNx[localIdx.y][localIdx.x],
                    sTileNy[localIdx.y][localIdx.x],
                    sTileNz[localIdx.y][localIdx.x]);
                const float ndot = saturate(dot(centerN, repN));
                // Quadratic normal weighting prevents leaks across 90-deg corners while staying smooth on micro-relief.
                const float wNormal = ndot * ndot;
                const float w = wDepthSpatial * wNormal;
                sumAo += lowAo * w;
                sumW += w;
            }
        }

        if (sumW > 1e-4f) {
            filteredAo = saturate(sumAo / sumW);
        } else if (depthFallbackW > 1e-4f) {
            filteredAo = saturate(depthFallbackAo / depthFallbackW);
        } else if (spatialFallbackW > 1e-4f) {
            filteredAo = saturate(spatialFallbackAo / spatialFallbackW);
        }

        if (hasDepthTap) {
            minAo = depthMinAo;
            maxAo = depthMaxAo;
        } else if (spatialFallbackW > 1e-4f) {
            minAo = anyMinAo;
            maxAo = anyMaxAo;
        } else {
            minAo = filteredAo;
            maxAo = filteredAo;
        }
    }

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
