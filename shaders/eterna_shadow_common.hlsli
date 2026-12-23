#pragma once

#include "scene_constants.hlsli"

static const uint ETERNA_SHADOW_PAGE_SIZE           = 128u;
static const uint ETERNA_SHADOW_PAGE_SIZE_SHIFT     = 7u;
static const uint ETERNA_SHADOW_PAGES_PER_AXIS      = 32u;
static const uint ETERNA_SHADOW_PAGES_PER_LEVEL     = 1024u;
static const uint ETERNA_SHADOW_VIRTUAL_SIZE        = 4096u; // 32 * 128
static const uint ETERNA_SHADOW_CLIPMAP_LEVELS      = 8u;
static const uint ETERNA_SHADOW_TOTAL_VIRTUAL_PAGES = 8192u; // 8 * 1024
static const uint ETERNA_SHADOW_PHYS_PAGES_PER_AXIS = 32u;
static const uint ETERNA_SHADOW_MAX_PHYSICAL_PAGES  = 1024u; // 4096x4096 physical pool

static const uint ETERNA_SHADOW_PAGE_PHYS_MASK = 0x0000FFFFu;
static const uint ETERNA_SHADOW_PAGE_ALLOCATED = 1u << 16u;
static const uint ETERNA_SHADOW_PAGE_REQUESTED = 1u << 17u;
static const uint ETERNA_SHADOW_PAGE_DIRTY     = 1u << 18u;

static const uint ETERNA_SHADOW_FLAG_ENABLED = 1u << 0u;

static const uint ETERNA_SHADOW_CTR_FREE_COUNT       = 0u;
static const uint ETERNA_SHADOW_CTR_EVICT_COUNT      = 1u;
static const uint ETERNA_SHADOW_CTR_ALLOC_CURSOR     = 2u;
static const uint ETERNA_SHADOW_CTR_DIRTY_PAGES      = 3u;
static const uint ETERNA_SHADOW_CTR_REQUESTED_PAGES  = 4u;
static const uint ETERNA_SHADOW_CTR_CACHED_HITS      = 5u;
static const uint ETERNA_SHADOW_CTR_BVH_A            = 6u;
static const uint ETERNA_SHADOW_CTR_BVH_B            = 7u;
static const uint ETERNA_SHADOW_CTR_CANDIDATE_GROUPS = 8u;
static const uint ETERNA_SHADOW_CTR_OPAQUE_CLUSTERS  = 9u;
static const uint ETERNA_SHADOW_CTR_MASK_CLUSTERS    = 10u;
static const uint ETERNA_SHADOW_CTR_TOTAL            = 16u;

struct EternaShadowClipmapLevel {
    row_major float4x4 viewProj;
    float              worldExtent;
    float              texelWorldSize;
    int                deltaPageX;
    int                deltaPageY;
};

struct EternaShadowFrameConstants {
    EternaShadowClipmapLevel clipmaps[ETERNA_SHADOW_CLIPMAP_LEVELS];
    float4          lightRight;
    float4          lightUp;
    float4          lightForward;
    float4          cameraPos;
    float           depthOriginZ;
    float           depthHalfRange;
    float           pixelFootprintScale;
    float           shadowErrorThresholdPx;
    uint            screenWidth;
    uint            screenHeight;
    uint            frameId;
    uint            invalidateAll;
    uint            instanceCount;
    uint            pageSizeBytes;
    uint            maxBvhQueue;
    uint            maxCandidateGroups;
    uint            maxDrawClusters;
    uint            shadowCmpSamplerIndex;
    float           twoTanSunRadius;
    uint            pad0;
};

static const float kEternaShadowInvPhysicalPoolSize = 1.0f / 4096.0f;

static const float2 kEternaShadowVogelBlocker[6] = {
    float2(+0.28867513f, +0.00000000f),
    float2(-0.36868444f, +0.33774515f),
    float2(+0.05643306f, -0.64302564f),
    float2(+0.46470286f, +0.60612259f),
    float2(-0.85278689f, -0.15084599f),
    float2(+0.80783419f, -0.51387799f),
};

static const float2 kEternaShadowVogelPcf[6] = {
    float2(+0.12316608f, +0.26108131f),
    float2(-0.46276366f, -0.18934042f),
    float2(+0.60563795f, -0.22331445f),
    float2(-0.34991462f, +0.67889107f),
    float2(-0.22742294f, -0.83563078f),
    float2(+0.80942790f, +0.51136401f),
};

float2 EternaShadowRotate(float2 v, float sinPhi, float cosPhi) {
    return float2(v.x * cosPhi - v.y * sinPhi, v.x * sinPhi + v.y * cosPhi);
}

struct EternaShadowPhysicalPageMeta {
    uint ownerVirtualIdx;
    uint stillBoundFrame;
    uint lastUsedFrame;
    uint pad;
};

struct EternaShadowCandidateItem {
    uint itemIndex;
    uint instAndLevel; // low 24: instanceIndex, high 8: clipmapLevel
};

struct EternaShadowVisibleCluster {
    uint clusterIndex;
    uint instAndLevel; // low 24: instanceIndex, high 8: clipmapLevel
};

EternaShadowCandidateItem MakeEternaShadowCandidate(uint itemIndex, uint instanceIndex, uint level) {
    EternaShadowCandidateItem r;
    r.itemIndex = itemIndex;
    r.instAndLevel = (instanceIndex & 0x00FFFFFFu) | (level << 24u);
    return r;
}

EternaShadowVisibleCluster MakeEternaShadowVisibleCluster(uint clusterIndex, uint instanceIndex, uint level) {
    EternaShadowVisibleCluster r;
    r.clusterIndex = clusterIndex;
    r.instAndLevel = (instanceIndex & 0x00FFFFFFu) | (level << 24u);
    return r;
}

float2 EternaShadowNdcToUv(float2 ndc) {
    return float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
}

uint EternaShadowSelectClipmapLevelAndBlend(
    EternaShadowFrameConstants eternaShadow,
    float3 worldPos,
    out float3 outClipNdc,
    out float outBlendToNext,
    out float outContinuousTexel)
{
    const float3 toWorld = worldPos - eternaShadow.cameraPos.xyz;
    const float dist = max(length(toWorld), 0.01f);
    const float pixelWorld = dist * eternaShadow.pixelFootprintScale;
    const float baseTexel = max(eternaShadow.clipmaps[0].texelWorldSize, 1e-6f);
    const float distLevel = log2(max(pixelWorld / baseTexel, 1.0f));

    // Unsnapped camera-relative light-plane spatial level:
    // At spatialLevel = L + 1.0, lightPlaneMax = 0.44 * worldExtent(L) = 0.88 * halfExtent(L),
    // guaranteeing >1.5 pages margin inside level L even after page-snapping, with zero snap jumps.
    const float lightPlaneMax = max(
        abs(dot(toWorld, eternaShadow.lightRight.xyz)),
        abs(dot(toWorld, eternaShadow.lightUp.xyz)));
    const float baseSafeHalf = 0.22f * max(eternaShadow.clipmaps[0].worldExtent, 1e-4f);
    const float spatialLevel = log2(max(lightPlaneMax / baseSafeHalf, 1.0f));

    const float continuousLevel = clamp(max(distLevel, spatialLevel), 0.0f, float(ETERNA_SHADOW_CLIPMAP_LEVELS - 1u));
    const uint level = min(uint(floor(continuousLevel)), ETERNA_SHADOW_CLIPMAP_LEVELS - 1u);

    const float4 clipPos = mul(float4(worldPos, 1.0f), eternaShadow.clipmaps[level].viewProj);
    const float3 ndc = clipPos.xyz;
    if (max(abs(ndc.x), abs(ndc.y)) > 0.98f) {
        outClipNdc = float3(0.0f, 0.0f, 0.0f);
        outBlendToNext = 0.0f;
        outContinuousTexel = baseTexel * exp2(continuousLevel);
        return ETERNA_SHADOW_CLIPMAP_LEVELS;
    }

    outClipNdc = ndc;
    const float levelFrac = saturate(continuousLevel - float(level));
    outBlendToNext = (level + 1u < ETERNA_SHADOW_CLIPMAP_LEVELS) ? smoothstep(0.55f, 1.0f, levelFrac) : 0.0f;
    outContinuousTexel = baseTexel * exp2(continuousLevel);
    return level;
}

float SampleEternaShadowPhysicalDepth(
    StructuredBuffer<uint> pageTable,
    Texture2D<float> physPool,
    uint level,
    int2 vTexel,
    out bool outValid)
{
    if (level >= ETERNA_SHADOW_CLIPMAP_LEVELS ||
        vTexel.x < 0 || vTexel.y < 0 ||
        vTexel.x >= int(ETERNA_SHADOW_VIRTUAL_SIZE) || vTexel.y >= int(ETERNA_SHADOW_VIRTUAL_SIZE)) {
        outValid = false;
        return 0.0f;
    }

    const uint2 vPage = uint2(vTexel) >> ETERNA_SHADOW_PAGE_SIZE_SHIFT;
    const uint entry = pageTable[level * ETERNA_SHADOW_PAGES_PER_LEVEL + vPage.y * ETERNA_SHADOW_PAGES_PER_AXIS + vPage.x];
    if ((entry & ETERNA_SHADOW_PAGE_ALLOCATED) == 0u) {
        outValid = false;
        return 0.0f;
    }

    const uint physIdx = entry & ETERNA_SHADOW_PAGE_PHYS_MASK;
    const uint2 physOrigin = uint2(physIdx & (ETERNA_SHADOW_PHYS_PAGES_PER_AXIS - 1u), physIdx >> 5u) * ETERNA_SHADOW_PAGE_SIZE;
    const uint2 physPx = physOrigin + (uint2(vTexel) & (ETERNA_SHADOW_PAGE_SIZE - 1u));
    outValid = true;
    return physPool.Load(int3(int2(physPx), 0));
}

float SampleEternaShadowPhysicalDepthCached(
    StructuredBuffer<uint> pageTable,
    Texture2D<float> physPool,
    uint level,
    int2 vTexel,
    int2 centerVPage,
    uint2 centerPhysOrigin,
    out bool outValid)
{
    if (vTexel.x < 0 || vTexel.y < 0 ||
        vTexel.x >= int(ETERNA_SHADOW_VIRTUAL_SIZE) || vTexel.y >= int(ETERNA_SHADOW_VIRTUAL_SIZE)) {
        outValid = false;
        return 0.0f;
    }

    const int2 vPage = vTexel >> ETERNA_SHADOW_PAGE_SIZE_SHIFT;
    if (vPage.x == centerVPage.x && vPage.y == centerVPage.y) {
        const uint2 physPx = centerPhysOrigin + (uint2(vTexel) & (ETERNA_SHADOW_PAGE_SIZE - 1u));
        outValid = true;
        return physPool.Load(int3(int2(physPx), 0));
    }

    const uint entry = pageTable[level * ETERNA_SHADOW_PAGES_PER_LEVEL + uint(vPage.y) * ETERNA_SHADOW_PAGES_PER_AXIS + uint(vPage.x)];
    if ((entry & ETERNA_SHADOW_PAGE_ALLOCATED) == 0u) {
        outValid = false;
        return 0.0f;
    }

    const uint physIdx = entry & ETERNA_SHADOW_PAGE_PHYS_MASK;
    const uint2 physOrigin = uint2(physIdx & (ETERNA_SHADOW_PHYS_PAGES_PER_AXIS - 1u), physIdx >> 5u) * ETERNA_SHADOW_PAGE_SIZE;
    const uint2 physPx = physOrigin + (uint2(vTexel) & (ETERNA_SHADOW_PAGE_SIZE - 1u));
    outValid = true;
    return physPool.Load(int3(int2(physPx), 0));
}

float SampleEternaShadowBilinearShadowCached(
    StructuredBuffer<uint> pageTable,
    Texture2D<float> physPool,
    SamplerComparisonState cmpSamp,
    uint level,
    float2 vTexelF,
    float receiverDepth,
    int2 centerVPage,
    uint2 centerPhysOrigin,
    out bool outValid)
{
    const float2 samplePos = vTexelF - 0.5f;
    const int2 p0 = int2(floor(samplePos));

    // Fast path: all 4 bilinear taps lie inside a single 128x128 physical page (~98.4% of taps)
    if (p0.x >= 0 && p0.y >= 0 &&
        p0.x < int(ETERNA_SHADOW_VIRTUAL_SIZE - 1u) && p0.y < int(ETERNA_SHADOW_VIRTUAL_SIZE - 1u)) {
        const uint2 local = uint2(p0) & (ETERNA_SHADOW_PAGE_SIZE - 1u);
        if (local.x < (ETERNA_SHADOW_PAGE_SIZE - 1u) && local.y < (ETERNA_SHADOW_PAGE_SIZE - 1u)) {
            const int2 vPage = p0 >> ETERNA_SHADOW_PAGE_SIZE_SHIFT;
            uint2 physOrigin = centerPhysOrigin;
            if (vPage.x != centerVPage.x || vPage.y != centerVPage.y) {
                const uint entry = pageTable[level * ETERNA_SHADOW_PAGES_PER_LEVEL + uint(vPage.y) * ETERNA_SHADOW_PAGES_PER_AXIS + uint(vPage.x)];
                if ((entry & ETERNA_SHADOW_PAGE_ALLOCATED) == 0u) {
                    outValid = false;
                    return 1.0f;
                }
                const uint physIdx = entry & ETERNA_SHADOW_PAGE_PHYS_MASK;
                physOrigin = uint2(physIdx & (ETERNA_SHADOW_PHYS_PAGES_PER_AXIS - 1u), physIdx >> 5u) * ETERNA_SHADOW_PAGE_SIZE;
            }
            const float2 localF = vTexelF - float2(vPage * int(ETERNA_SHADOW_PAGE_SIZE));
            const float2 uv = (float2(physOrigin) + localF) * kEternaShadowInvPhysicalPoolSize;
            outValid = true;
            return physPool.SampleCmpLevelZero(cmpSamp, uv, receiverDepth);
        }
    }

    const float2 f = frac(samplePos);
    const float w00 = (1.0f - f.x) * (1.0f - f.y);
    const float w10 = f.x * (1.0f - f.y);
    const float w01 = (1.0f - f.x) * f.y;
    const float w11 = f.x * f.y;

    bool v00 = false, v10 = false, v01 = false, v11 = false;
    const float d00 = SampleEternaShadowPhysicalDepthCached(pageTable, physPool, level, p0 + int2(0, 0), centerVPage, centerPhysOrigin, v00);
    const float d10 = SampleEternaShadowPhysicalDepthCached(pageTable, physPool, level, p0 + int2(1, 0), centerVPage, centerPhysOrigin, v10);
    const float d01 = SampleEternaShadowPhysicalDepthCached(pageTable, physPool, level, p0 + int2(0, 1), centerVPage, centerPhysOrigin, v01);
    const float d11 = SampleEternaShadowPhysicalDepthCached(pageTable, physPool, level, p0 + int2(1, 1), centerVPage, centerPhysOrigin, v11);

    float sum = 0.0f;
    float wSum = 0.0f;
    if (v00) { sum += ((d00 > receiverDepth) ? 0.0f : 1.0f) * w00; wSum += w00; }
    if (v10) { sum += ((d10 > receiverDepth) ? 0.0f : 1.0f) * w10; wSum += w10; }
    if (v01) { sum += ((d01 > receiverDepth) ? 0.0f : 1.0f) * w01; wSum += w01; }
    if (v11) { sum += ((d11 > receiverDepth) ? 0.0f : 1.0f) * w11; wSum += w11; }

    if (wSum > 0.0f) {
        outValid = true;
        return sum / wSum;
    }
    outValid = false;
    return 1.0f;
}

float EternaShadowIgn(float2 px) {
    return frac(52.9829189f * frac(dot(px, float2(0.06711056f, 0.00583715f))));
}

float EvaluateEternaShadowLevelPcf(
    EternaShadowFrameConstants eternaShadow,
    StructuredBuffer<uint> pageTable,
    Texture2D<float> physPool,
    SamplerComparisonState cmpSamp,
    uint level,
    float3 worldPos,
    float3 worldNormal,
    float sinTheta,
    float sinPhi,
    float cosPhi,
    float continuousTexel,
    float filterWorld,
    out bool outValid)
{
    const float texelWorld = eternaShadow.clipmaps[level].texelWorldSize;
    const float biasTexel = max(texelWorld, continuousTexel);
    const float3 biasedPos = worldPos + worldNormal * (biasTexel * (1.25f + 1.25f * sinTheta));
    const float4 clipPos = mul(float4(biasedPos, 1.0f), eternaShadow.clipmaps[level].viewProj);
    const float3 ndc = clipPos.xyz;
    const float2 uv = EternaShadowNdcToUv(ndc.xy);
    const float2 centerTexelF = uv * float(ETERNA_SHADOW_VIRTUAL_SIZE);

    const int2 centerTexelI = int2(floor(centerTexelF));
    if (centerTexelI.x < 0 || centerTexelI.y < 0 ||
        centerTexelI.x >= int(ETERNA_SHADOW_VIRTUAL_SIZE) || centerTexelI.y >= int(ETERNA_SHADOW_VIRTUAL_SIZE)) {
        outValid = false;
        return 1.0f;
    }
    const int2 centerVPage = centerTexelI >> ETERNA_SHADOW_PAGE_SIZE_SHIFT;
    const uint centerEntry = pageTable[level * ETERNA_SHADOW_PAGES_PER_LEVEL + uint(centerVPage.y) * ETERNA_SHADOW_PAGES_PER_AXIS + uint(centerVPage.x)];
    if ((centerEntry & ETERNA_SHADOW_PAGE_ALLOCATED) == 0u) {
        outValid = false;
        return 1.0f;
    }
    const uint centerPhysIdx = centerEntry & ETERNA_SHADOW_PAGE_PHYS_MASK;
    const uint2 centerPhysOrigin = uint2(centerPhysIdx & (ETERNA_SHADOW_PHYS_PAGES_PER_AXIS - 1u), centerPhysIdx >> 5u) * ETERNA_SHADOW_PAGE_SIZE;
    const float2 centerLocalF = centerTexelF - float2(centerVPage * int(ETERNA_SHADOW_PAGE_SIZE));

    outValid = true;
    const float depthRange = max(2.0f * eternaShadow.depthHalfRange, 1e-4f);
    const float receiverBias = (biasTexel * 0.75f) / depthRange;
    const float receiverDepth = saturate(ndc.z) + receiverBias;
    const float filterRadiusTexels = min(filterWorld / max(texelWorld, 1e-6f), 14.0f);

    // Interior-page fast path: all 6 hardware PCF taps lie strictly inside [0.5, 127.5] of centerVPage.
    if (min(centerLocalF.x, centerLocalF.y) >= filterRadiusTexels + 0.5f &&
        max(centerLocalF.x, centerLocalF.y) <= float(ETERNA_SHADOW_PAGE_SIZE) - 0.5f - filterRadiusTexels) {
        const float2 basePx = float2(centerPhysOrigin) + centerLocalF;
        float shadowSum = 0.0f;
        [unroll]
        for (uint i = 0u; i < 6u; ++i) {
            const float2 offset = EternaShadowRotate(kEternaShadowVogelPcf[i], sinPhi, cosPhi) * filterRadiusTexels;
            shadowSum += physPool.SampleCmpLevelZero(cmpSamp, (basePx + offset) * kEternaShadowInvPhysicalPoolSize, receiverDepth);
        }
        return shadowSum * (1.0f / 6.0f);
    }

    // 6-tap rotated Vogel-disk 2x2 bilinear PCF with cross-page fallback
    float shadowSum = 0.0f;
    float weightSum = 0.0f;
    [unroll]
    for (uint i = 0u; i < 6u; ++i) {
        const float2 offset = EternaShadowRotate(kEternaShadowVogelPcf[i], sinPhi, cosPhi) * filterRadiusTexels;
        bool valid = false;
        const float s = SampleEternaShadowBilinearShadowCached(
            pageTable, physPool, cmpSamp, level, centerTexelF + offset, receiverDepth,
            centerVPage, centerPhysOrigin, valid);
        if (valid) {
            shadowSum += s;
            weightSum += 1.0f;
        }
    }
    return (weightSum > 0.0f) ? (shadowSum / weightSum) : 1.0f;
}

float EvaluateEternaShadowLevelShadow(
    EternaShadowFrameConstants eternaShadow,
    StructuredBuffer<uint> pageTable,
    Texture2D<float> physPool,
    SamplerComparisonState cmpSamp,
    uint level,
    float3 worldPos,
    float3 worldNormal,
    float sinTheta,
    float sinPhi,
    float cosPhi,
    float continuousTexel,
    out bool outValid,
    out float outFilterWorld,
    out bool outEarlyLit)
{
    const float texelWorld = eternaShadow.clipmaps[level].texelWorldSize;
    const float biasTexel = max(texelWorld, continuousTexel);
    const float3 biasedPos = worldPos + worldNormal * (biasTexel * (1.25f + 1.25f * sinTheta));
    const float4 clipPos = mul(float4(biasedPos, 1.0f), eternaShadow.clipmaps[level].viewProj);
    const float3 ndc = clipPos.xyz;
    const float2 uv = EternaShadowNdcToUv(ndc.xy);
    const float2 centerTexelF = uv * float(ETERNA_SHADOW_VIRTUAL_SIZE);

    const int2 centerTexelI = int2(floor(centerTexelF));
    if (centerTexelI.x < 0 || centerTexelI.y < 0 ||
        centerTexelI.x >= int(ETERNA_SHADOW_VIRTUAL_SIZE) || centerTexelI.y >= int(ETERNA_SHADOW_VIRTUAL_SIZE)) {
        outValid = false;
        outFilterWorld = continuousTexel * 1.15f;
        outEarlyLit = false;
        return 1.0f;
    }
    const int2 centerVPage = centerTexelI >> ETERNA_SHADOW_PAGE_SIZE_SHIFT;
    const uint centerEntry = pageTable[level * ETERNA_SHADOW_PAGES_PER_LEVEL + uint(centerVPage.y) * ETERNA_SHADOW_PAGES_PER_AXIS + uint(centerVPage.x)];
    if ((centerEntry & ETERNA_SHADOW_PAGE_ALLOCATED) == 0u) {
        outValid = false;
        outFilterWorld = continuousTexel * 1.15f;
        outEarlyLit = false;
        return 1.0f;
    }
    const uint centerPhysIdx = centerEntry & ETERNA_SHADOW_PAGE_PHYS_MASK;
    const uint2 centerPhysOrigin = uint2(centerPhysIdx & (ETERNA_SHADOW_PHYS_PAGES_PER_AXIS - 1u), centerPhysIdx >> 5u) * ETERNA_SHADOW_PAGE_SIZE;
    const float2 centerLocalF = centerTexelF - float2(centerVPage * int(ETERNA_SHADOW_PAGE_SIZE));
    const float centerDepth = physPool.Load(int3(int2(centerPhysOrigin) + (centerTexelI & int(ETERNA_SHADOW_PAGE_SIZE - 1u)), 0));

    outValid = true;
    const float depthRange = max(2.0f * eternaShadow.depthHalfRange, 1e-4f);
    const float receiverBias = (biasTexel * 0.75f) / depthRange;
    const float receiverDepth = saturate(ndc.z) + receiverBias;

    // Continuous world-space blocker search radius keeps penumbra consistent across levels
    const float searchWorld = clamp(0.16f, 2.5f * continuousTexel, 7.0f * continuousTexel);
    const float searchRadiusTexels = min(searchWorld / max(texelWorld, 1e-6f), 14.0f);
    float blockerDepthSum = (centerDepth > receiverDepth) ? centerDepth : 0.0f;
    float blockerCount = (centerDepth > receiverDepth) ? 1.0f : 0.0f;

    if (min(centerLocalF.x, centerLocalF.y) >= searchRadiusTexels + 0.5f &&
        max(centerLocalF.x, centerLocalF.y) <= float(ETERNA_SHADOW_PAGE_SIZE) - 0.5f - searchRadiusTexels) {
        const float2 basePx = float2(centerPhysOrigin) + centerLocalF;
        [unroll]
        for (uint i = 0u; i < 6u; ++i) {
            const float2 offset = EternaShadowRotate(kEternaShadowVogelBlocker[i], sinPhi, cosPhi) * searchRadiusTexels;
            const float d = physPool.Load(int3(int2(round(basePx + offset)), 0));
            if (d > receiverDepth) {
                blockerDepthSum += d;
                blockerCount += 1.0f;
            }
        }
    } else {
        [unroll]
        for (uint i = 0u; i < 6u; ++i) {
            const float2 offset = EternaShadowRotate(kEternaShadowVogelBlocker[i], sinPhi, cosPhi) * searchRadiusTexels;
            bool valid = false;
            const float d = SampleEternaShadowPhysicalDepthCached(
                pageTable, physPool, level, int2(round(centerTexelF + offset)),
                centerVPage, centerPhysOrigin, valid);
            if (valid && d > receiverDepth) {
                blockerDepthSum += d;
                blockerCount += 1.0f;
            }
        }
    }

    if (blockerCount <= 0.0f) {
        outFilterWorld = continuousTexel * 1.15f;
        outEarlyLit = true;
        return 1.0f;
    }

    outEarlyLit = false;
    // Contact-hardening penumbra scaled by precomputed physical sun angular radius
    const float avgBlockerDepth = blockerDepthSum / blockerCount;
    const float blockerDistWorld = max(0.0f, (avgBlockerDepth - saturate(ndc.z)) * depthRange);
    const float penumbraWorld = blockerDistWorld * eternaShadow.twoTanSunRadius;
    const float minFilterWorld = max(texelWorld * 0.75f, continuousTexel * 1.15f);
    const float maxFilterWorld = 7.0f * continuousTexel;
    outFilterWorld = clamp(penumbraWorld, minFilterWorld, maxFilterWorld);
    const float filterRadiusTexels = min(outFilterWorld / max(texelWorld, 1e-6f), 14.0f);

    // Interior-page fast path: all 6 hardware PCF taps lie strictly inside [0.5, 127.5] of centerVPage.
    if (min(centerLocalF.x, centerLocalF.y) >= filterRadiusTexels + 0.5f &&
        max(centerLocalF.x, centerLocalF.y) <= float(ETERNA_SHADOW_PAGE_SIZE) - 0.5f - filterRadiusTexels) {
        const float2 basePx = float2(centerPhysOrigin) + centerLocalF;
        float shadowSum = 0.0f;
        [unroll]
        for (uint i = 0u; i < 6u; ++i) {
            const float2 offset = EternaShadowRotate(kEternaShadowVogelPcf[i], sinPhi, cosPhi) * filterRadiusTexels;
            shadowSum += physPool.SampleCmpLevelZero(cmpSamp, (basePx + offset) * kEternaShadowInvPhysicalPoolSize, receiverDepth);
        }
        return shadowSum * (1.0f / 6.0f);
    }

    // 6-tap rotated Vogel-disk 2x2 bilinear PCF with cross-page fallback
    float shadowSum = 0.0f;
    float weightSum = 0.0f;
    [unroll]
    for (uint i = 0u; i < 6u; ++i) {
        const float2 offset = EternaShadowRotate(kEternaShadowVogelPcf[i], sinPhi, cosPhi) * filterRadiusTexels;
        bool valid = false;
        const float s = SampleEternaShadowBilinearShadowCached(
            pageTable, physPool, cmpSamp, level, centerTexelF + offset, receiverDepth,
            centerVPage, centerPhysOrigin, valid);
        if (valid) {
            shadowSum += s;
            weightSum += 1.0f;
        }
    }
    return (weightSum > 0.0f) ? (shadowSum / weightSum) : 1.0f;
}

float EvaluateEternaShadowSunShadow(SceneConstants scene, float3 worldPos, float3 worldNormal, float2 screenPx) {
    if ((scene.eternaShadowFlags & ETERNA_SHADOW_FLAG_ENABLED) == 0u ||
        scene.eternaShadowCbvIndex == 0xFFFFFFFFu ||
        scene.eternaShadowPageTableSrvIndex == 0xFFFFFFFFu ||
        scene.eternaShadowPhysicalPoolSrvIndex == 0xFFFFFFFFu) {
        return 1.0f;
    }

    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[scene.eternaShadowCbvIndex];
    StructuredBuffer<uint> pageTable = ResourceDescriptorHeap[scene.eternaShadowPageTableSrvIndex];
    Texture2D<float> physPool = ResourceDescriptorHeap[scene.eternaShadowPhysicalPoolSrvIndex];
    SamplerComparisonState cmpSamp = SamplerDescriptorHeap[eternaShadow.shadowCmpSamplerIndex];

    float3 clipNdc;
    float blendToNext;
    float continuousTexel;
    const uint level = EternaShadowSelectClipmapLevelAndBlend(eternaShadow, worldPos, clipNdc, blendToNext, continuousTexel);
    if (level >= ETERNA_SHADOW_CLIPMAP_LEVELS) {
        return 1.0f;
    }

    const float3 lightDir = scene.sun.sunDirection;
    const float cosTheta = saturate(dot(worldNormal, lightDir));
    const float sinTheta = sqrt(saturate(1.0f - cosTheta * cosTheta));
    const float phi = EternaShadowIgn(screenPx) * 6.2831853f;
    float sinPhi, cosPhi;
    sincos(phi, sinPhi, cosPhi);

    bool valid0 = false;
    float filterWorld0 = continuousTexel * 1.15f;
    bool earlyLit0 = false;
    const float s0 = EvaluateEternaShadowLevelShadow(
        eternaShadow, pageTable, physPool, cmpSamp, level, worldPos, worldNormal, sinTheta, sinPhi, cosPhi, continuousTexel,
        valid0, filterWorld0, earlyLit0);

    float shadow = 1.0f;
    if (valid0 && earlyLit0) {
        shadow = 1.0f;
    } else if (blendToNext > 0.001f && level + 1u < ETERNA_SHADOW_CLIPMAP_LEVELS) {
        if (valid0) {
            bool valid1 = false;
            const float s1 = EvaluateEternaShadowLevelPcf(
                eternaShadow, pageTable, physPool, cmpSamp, level + 1u, worldPos, worldNormal, sinTheta, sinPhi, cosPhi, continuousTexel,
                filterWorld0, valid1);
            shadow = valid1 ? lerp(s0, s1, blendToNext) : s0;
        } else {
            bool valid1 = false;
            float filterWorld1 = 0.0f;
            bool earlyLit1 = false;
            const float s1 = EvaluateEternaShadowLevelShadow(
                eternaShadow, pageTable, physPool, cmpSamp, level + 1u, worldPos, worldNormal, sinTheta, sinPhi, cosPhi, continuousTexel,
                valid1, filterWorld1, earlyLit1);
            shadow = valid1 ? s1 : 1.0f;
        }
    } else if (!valid0 && level + 1u < ETERNA_SHADOW_CLIPMAP_LEVELS) {
        bool valid1 = false;
        float filterWorld1 = 0.0f;
        bool earlyLit1 = false;
        const float s1 = EvaluateEternaShadowLevelShadow(
            eternaShadow, pageTable, physPool, cmpSamp, level + 1u, worldPos, worldNormal, sinTheta, sinPhi, cosPhi, continuousTexel,
            valid1, filterWorld1, earlyLit1);
        shadow = valid1 ? s1 : 1.0f;
    } else {
        shadow = valid0 ? s0 : 1.0f;
    }

    if (level == ETERNA_SHADOW_CLIPMAP_LEVELS - 1u) {
        const float farFade = smoothstep(0.88f, 0.98f, max(abs(clipNdc.x), abs(clipNdc.y)));
        shadow = lerp(shadow, 1.0f, farFade);
    }
    return shadow;
}

float3 EvaluateEternaShadowDebugColor(SceneConstants scene, float3 worldPos) {
    if ((scene.eternaShadowFlags & ETERNA_SHADOW_FLAG_ENABLED) == 0u ||
        scene.eternaShadowCbvIndex == 0xFFFFFFFFu ||
        scene.eternaShadowPageTableSrvIndex == 0xFFFFFFFFu) {
        return float3(0.15f, 0.15f, 0.15f);
    }

    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[scene.eternaShadowCbvIndex];
    StructuredBuffer<uint> pageTable = ResourceDescriptorHeap[scene.eternaShadowPageTableSrvIndex];

    float3 clipNdc;
    float blendToNext;
    float continuousTexel;
    const uint level = EternaShadowSelectClipmapLevelAndBlend(eternaShadow, worldPos, clipNdc, blendToNext, continuousTexel);
    if (level >= ETERNA_SHADOW_CLIPMAP_LEVELS) {
        return float3(0.25f, 0.02f, 0.02f);
    }

    static const float3 kLevelColors[8] = {
        float3(1.00f, 0.25f, 0.25f), // L0 red (highest detail)
        float3(1.00f, 0.62f, 0.15f), // L1 orange
        float3(0.95f, 0.95f, 0.20f), // L2 yellow
        float3(0.25f, 0.95f, 0.35f), // L3 green
        float3(0.20f, 0.90f, 0.90f), // L4 cyan
        float3(0.25f, 0.55f, 1.00f), // L5 blue
        float3(0.65f, 0.30f, 1.00f), // L6 violet
        float3(1.00f, 0.30f, 0.80f), // L7 magenta
    };

    const float2 uv = EternaShadowNdcToUv(clipNdc.xy);
    const uint2 vTexel = uint2(clamp(uv, 0.0f, 0.9999f) * float(ETERNA_SHADOW_VIRTUAL_SIZE));
    const uint2 vPage = vTexel >> ETERNA_SHADOW_PAGE_SIZE_SHIFT;
    const uint2 localPx = vTexel & (ETERNA_SHADOW_PAGE_SIZE - 1u);
    const uint entry = pageTable[level * ETERNA_SHADOW_PAGES_PER_LEVEL + vPage.y * ETERNA_SHADOW_PAGES_PER_AXIS + vPage.x];

    float3 col = kLevelColors[level];
    if (blendToNext > 0.001f && level + 1u < ETERNA_SHADOW_CLIPMAP_LEVELS) {
        col = lerp(col, kLevelColors[level + 1u], blendToNext);
    }
    if ((entry & ETERNA_SHADOW_PAGE_ALLOCATED) == 0u) {
        col = float3(0.95f, 0.05f, 0.05f); // miss
    } else if ((entry & ETERNA_SHADOW_PAGE_DIRTY) != 0u) {
        col = lerp(col, float3(1.0f, 1.0f, 1.0f), 0.45f); // rendered this frame
    } else {
        col *= 0.52f; // cached hit
    }

    // Crisp page grid borders
    if (localPx.x < 2u || localPx.y < 2u) {
        col *= 0.20f;
    }
    return col;
}
