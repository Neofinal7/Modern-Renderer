#include "scene_constants.hlsli"

// Universal bindless root signature: 16 DWORDs at b0.
cbuffer RootConstants : register(b0) {
    uint shadowCbvIndex;
    uint depthSrvIndex;
    uint shadowOutUavIndex;
    uint screenWidth;
    uint screenHeight;
    uint reserved[11];
};

struct ContactShadowConstants {
    row_major float4x4 viewProj;
    row_major float4x4 invViewProj;
    float4 cameraPos;       // xyz = world camera pos, w = nearPlane
    float4 sunDirection;    // xyz = normalized vector toward sun, w = degenerateFlag (1 = skip/early-out)
    float2 resolution;
    float2 invResolution;
    float2 stepDirPx;       // Major-axis normalized screen-space step toward sun (max(|x|,|y|) == 1)
    float  slope;           // Minor-axis step per major-axis pixel in [-1, 1]
    uint   majorIsX;        // 1 if |dir.x| >= |dir.y|, 0 otherwise
    int    majorSign;       // +1 or -1 along the major axis
    int    minorSign;       // +1 or -1 along the minor axis
    int    lineBaseOffset;  // Starting offset for perpendicular line index so lines cover the full screen
    uint   maxSteps;        // Clamped to [1, kMaxMarchSteps]
    float  maxRayDistance;  // World-space contact shadow ray distance (meters)
    float  maxThickness;    // World-space occluder thickness heuristic (meters)
    float  depthBias;       // Linear Z bias to suppress self-shadowing (meters)
    float  fadeStartRatio;  // Fraction of maxSteps where distance fade starts
};

static const uint kWaveSize = 64u;
static const uint kMaxMarchSteps = 64u;
static const uint kLdsSize = kWaveSize + kMaxMarchSteps;

// Shared depth cache along one epipolar sun-aligned ray segment.
// Stores raw Reverse-Z depth (0.0 = sky / out-of-bounds) to avoid upfront divisions.
groupshared float s_depth[kLdsSize];

int2 ComputeEpipolarPixel(
    uint majorPos,
    int lineIdx,
    ContactShadowConstants cb) {
    // Parameterize every epipolar line so lines tile the screen with zero gaps.
    // The offset varies monotonically with majorPos using the fractional slope.
    const int minorOffset = int(floor(float(majorPos) * cb.slope + 0.5f));
    const int minorCoord = cb.lineBaseOffset + lineIdx + minorOffset * cb.minorSign;

    int x, y;
    if (cb.majorIsX != 0u) {
        x = (cb.majorSign > 0) ? int(majorPos) : (int(screenWidth) - 1 - int(majorPos));
        y = minorCoord;
    } else {
        y = (cb.majorSign > 0) ? int(majorPos) : (int(screenHeight) - 1 - int(majorPos));
        x = minorCoord;
    }
    return int2(x, y);
}

bool IsInsideScreen(int2 px) {
    return (px.x >= 0) && (px.y >= 0) && (px.x < int(screenWidth)) && (px.y < int(screenHeight));
}

// -----------------------------------------------------------------------------
// Bend-Style Wave-Aligned Epipolar Screen-Space Contact Shadows
// Dispatch: (ceil(majorDim / 64), lineCount, 1)
// -----------------------------------------------------------------------------
[numthreads(kWaveSize, 1, 1)]
void ContactShadowCS(
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID) {
    ConstantBuffer<ContactShadowConstants> cb = ResourceDescriptorHeap[shadowCbvIndex];
    Texture2D<float> depthTex = ResourceDescriptorHeap[depthSrvIndex];
    RWTexture2D<float> shadowOut = ResourceDescriptorHeap[shadowOutUavIndex];

    const uint lx = gtid.x;
    const uint majorPos = gid.x * kWaveSize + lx;
    const int lineIdx = int(gid.y);

    const int2 px = ComputeEpipolarPixel(majorPos, lineIdx, cb);
    const bool inBounds = IsInsideScreen(px);

    // Handle degenerate sun angle (nearly collinear with view axis or below horizon) cleanly.
    if (cb.sunDirection.w > 0.5f) {
        if (inBounds) {
            shadowOut[uint2(px)] = 1.0f;
        }
        return;
    }

    const float nearPlane = max(cb.cameraPos.w, 1e-3f);

    // Load current segment raw Reverse-Z depth into LDS[0..63] (zero divisions).
    float selfDepth = 0.0f;
    if (inBounds) {
        selfDepth = depthTex.Load(int3(px, 0));
    }
    s_depth[lx] = (selfDepth > 0.0f) ? selfDepth : 0.0f;

    // Load lookahead segment raw Reverse-Z depth into LDS[64..127] so threads near
    // the end of the 64-pixel segment march purely from groupshared memory.
    const uint lookaheadMajorPos = majorPos + kWaveSize;
    const int2 lookaheadPx = ComputeEpipolarPixel(lookaheadMajorPos, lineIdx, cb);
    float lookaheadDepth = 0.0f;
    if (IsInsideScreen(lookaheadPx)) {
        lookaheadDepth = depthTex.Load(int3(lookaheadPx, 0));
    }
    s_depth[lx + kWaveSize] = (lookaheadDepth > 0.0f) ? lookaheadDepth : 0.0f;

    GroupMemoryBarrierWithGroupSync();

    // Wave-level early-out: safe here (after the group barrier) even on wave32 GPUs.
    // Skips matrix math, division, and loop setup for all-sky / all-OOB waves.
    const bool isActive = inBounds && (selfDepth > 0.0f);
    if (WaveActiveAllTrue(!isActive)) {
        if (inBounds) {
            shadowOut[uint2(px)] = 1.0f;
        }
        return;
    }

    if (!inBounds) {
        return;
    }

    if (selfDepth <= 0.0f) {
        shadowOut[uint2(px)] = 1.0f;
        return;
    }

    // Wave-uniform sun vector projected into clip space (uses only viewProj rows 0..2).
    // For LH Infinite Reverse-Z (clip.w = viewZ, reverseZ = nearPlane / viewZ):
    //   worldH.w = selfDepth / nearPlane
    //   scaledEndClip = float4(startNdc, selfDepth, 1.0f) + worldH.w * sunDirClip
    // This eliminates both mul(float4, invViewProj) and per-pixel mul(float4, viewProj).
    const float3 sunVecW = cb.sunDirection.xyz * cb.maxRayDistance;
    const float4 sunDirClip = mul(float4(sunVecW, 0.0f), cb.viewProj);

    const float invNear = 1.0f / nearPlane;
    const float worldHW = selfDepth * invNear;
    const float scaledEndW = 1.0f + worldHW * sunDirClip.w;

    // Exact equivalent of: endClip.w <= nearPlane * 0.25f (since worldHW = selfDepth / nearPlane > 0).
    if (scaledEndW <= selfDepth * 0.25f) {
        shadowOut[uint2(px)] = 1.0f;
        return;
    }

    const float majorScale = (cb.majorIsX != 0u)
        ? (0.5f * cb.resolution.x * float(cb.majorSign))
        : (-0.5f * cb.resolution.y * float(cb.majorSign));
    const float startMajorNdc = (cb.majorIsX != 0u)
        ? ((float(px.x) + 0.5f) * cb.invResolution.x * 2.0f - 1.0f)
        : (1.0f - (float(px.y) + 0.5f) * cb.invResolution.y * 2.0f);
    const float sunMajorClip = (cb.majorIsX != 0u) ? sunDirClip.x : sunDirClip.y;

    const float numMajor = (sunMajorClip - startMajorNdc * sunDirClip.w) * majorScale;
    const float totalMajorPx = (numMajor * worldHW) / scaledEndW;

    // Reject pixels whose projected sun ray runs opposite the wave's epipolar majorSign
    // (or covers less than half a major pixel).
    if (totalMajorPx < 0.5f) {
        shadowOut[uint2(px)] = 1.0f;
        return;
    }

    const uint maxSteps = min(max(cb.maxSteps, 1u), kMaxMarchSteps);
    // worldHW / scaledEndW cancels identically in (endReverseZ - selfDepth) / totalMajorPx.
    const float dReverseZPerStep = (sunDirClip.z - selfDepth * sunDirClip.w) / numMajor;
    const uint stepLimit = min(maxSteps, uint(ceil(totalMajorPx)));
    if (stepLimit == 0u) {
        shadowOut[uint2(px)] = 1.0f;
        return;
    }

    // Pre-divide bias and thickness by nearPlane so the march loop runs with zero divisions:
    //   deltaZ = nearPlane * (1/rayRevZ - 1/sampleRevZ) = nearPlane * (sampleRevZ - rayRevZ) / (rayRevZ * sampleRevZ)
    //   bias < deltaZ < thickness  <=>  (bias/near) * prod < diff < (thickness/near) * prod
    // where bias = max(depthBias, 0.004) + 0.0012 * (nearPlane / max(selfDepth, 1e-6)).
    const float biasOverNear = max(cb.depthBias, 0.004f) * invNear + 0.0012f / max(selfDepth, 1e-6f);
    const float thickOverNear = max(cb.maxThickness, 0.02f) * invNear;
    const float fStepLimit = float(stepLimit);
    const float fadeStart = fStepLimit * saturate(cb.fadeStartRatio);
    const float invFadeRange = 1.0f / max(fStepLimit - fadeStart, 1.0f);

    float shadow = 1.0f;
    float rayRevZ = selfDepth;

    [loop]
    for (uint s = 1u; s <= stepLimit; ++s) {
        rayRevZ += dReverseZPerStep;
        if (rayRevZ <= 0.0f) {
            break;
        }

        const float sampleRevZ = s_depth[lx + s];
        // One compare rejects both sky/OOB (sampleRevZ == 0.0) and geometry behind/at the ray (deltaZ <= 0 < bias).
        if (sampleRevZ <= rayRevZ) {
            continue;
        }

        const float safeSampleRevZ = max(sampleRevZ, 1e-6f);
        const float safeRayRevZ = max(rayRevZ, 1e-6f);
        const float diff = safeSampleRevZ - safeRayRevZ;
        const float prod = safeRayRevZ * safeSampleRevZ;

        // Occluder lies in front of the ray (deltaZ > bias) and within thickness behind its front face.
        if (diff > biasOverNear * prod && diff < thickOverNear * prod) {
            const float fs = float(s);
            const float rawFade = (fs > fadeStart)
                ? saturate((fStepLimit - fs) * invFadeRange)
                : 1.0f;
            const float distFade = rawFade * rawFade * (3.0f - 2.0f * rawFade);
            // Slight thickness edge fade prevents hard clipping streaks along thin silhouettes.
            const float relThick = diff / max(thickOverNear * prod, 1e-8f);
            const float thickFade = 1.0f - smoothstep(0.72f, 1.0f, relThick);
            shadow = min(shadow, 1.0f - distFade * thickFade);
            if (shadow <= 0.001f) {
                shadow = 0.0f;
                break;
            }
        }
    }

    shadowOut[uint2(px)] = saturate(shadow);
}
