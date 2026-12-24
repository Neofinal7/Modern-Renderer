#pragma once

#include "scene_constants.hlsli"

static const uint ETERNA_SHADOW_PAGE_SIZE             = 128u;
static const uint ETERNA_SHADOW_PAGE_SIZE_SHIFT       = 7u;
static const uint ETERNA_SHADOW_PAGES_PER_AXIS        = 32u;
static const uint ETERNA_SHADOW_PAGES_PER_LEVEL       = 1024u;
static const uint ETERNA_SHADOW_VIRTUAL_SIZE          = 4096u; // 32 * 128
static const uint ETERNA_SHADOW_CLIPMAP_LEVELS        = 12u;
static const uint ETERNA_SHADOW_SUN_VIRTUAL_PAGES     = 12288u; // 12 * 1024
static const uint ETERNA_SHADOW_MAX_LOCAL_VIEWS       = 576u;
static const uint ETERNA_SHADOW_LOCAL_PAGES_PER_AXIS  = 8u;
static const uint ETERNA_SHADOW_LOCAL_PAGES_PER_VIEW  = 64u;   // max (1024px)
static const uint ETERNA_SHADOW_LOCAL_VIRTUAL_SIZE    = 1024u; // 8 * 128
static const uint ETERNA_SHADOW_LOCAL_PAGE_OFFSET     = ETERNA_SHADOW_SUN_VIRTUAL_PAGES;
static const uint ETERNA_SHADOW_LOCAL_VIRTUAL_PAGES   = 16384u; // compact variable-size table (1/4/16/64 per view)
static const uint ETERNA_SHADOW_TOTAL_VIRTUAL_PAGES   = ETERNA_SHADOW_SUN_VIRTUAL_PAGES + ETERNA_SHADOW_LOCAL_VIRTUAL_PAGES; // 28672

// Partitioned physical page pool: 8192x7168 R32_UINT (64x56 = 3584 pages = 224 MB).
// Sun owns [0 .. 2047] (128 MB); Local owns [2048 .. 3583] (96 MB). Zero cross-starvation!
static const uint ETERNA_SHADOW_PHYS_PAGES_PER_AXIS   = 64u;   // X axis (8192 px)
static const uint ETERNA_SHADOW_PHYS_PAGES_Y          = 56u;   // Y axis (7168 px)
static const uint ETERNA_SHADOW_SUN_MAX_PHYS_PAGES    = 2048u; // 64 * 32
static const uint ETERNA_SHADOW_LOCAL_PHYS_PAGE_OFFSET = ETERNA_SHADOW_SUN_MAX_PHYS_PAGES;
static const uint ETERNA_SHADOW_LOCAL_MAX_PHYS_PAGES  = 1536u; // 64 * 24
static const uint ETERNA_SHADOW_MAX_PHYSICAL_PAGES    = ETERNA_SHADOW_SUN_MAX_PHYS_PAGES + ETERNA_SHADOW_LOCAL_MAX_PHYS_PAGES; // 3584

static const uint ETERNA_SHADOW_LOCAL_VIEW_ACTIVE        = 1u << 0u;
static const uint ETERNA_SHADOW_LOCAL_VIEW_INVALIDATE    = 1u << 1u;
static const uint ETERNA_SHADOW_LOCAL_VIEW_IS_POINT      = 1u << 2u;
static const uint ETERNA_SHADOW_LOCAL_VIEW_IS_AREA       = 1u << 3u;
static const uint ETERNA_SHADOW_LOCAL_VIEW_HIGH_PRIORITY = 1u << 4u;

static const uint ETERNA_SHADOW_PAGE_PHYS_MASK = 0x0000FFFFu;
static const uint ETERNA_SHADOW_PAGE_ALLOCATED = 1u << 16u;
static const uint ETERNA_SHADOW_PAGE_REQUESTED = 1u << 17u;
static const uint ETERNA_SHADOW_PAGE_DIRTY     = 1u << 18u;

static const uint ETERNA_SHADOW_FLAG_ENABLED = 1u << 0u;

// Must match ShadowFilterMode in src/ShadowQuality.hpp
static const uint ETERNA_SHADOW_FILTER_OFF         = 0u;
static const uint ETERNA_SHADOW_FILTER_BILINEAR1   = 1u;
static const uint ETERNA_SHADOW_FILTER_PCF4        = 2u;
static const uint ETERNA_SHADOW_FILTER_PCF8        = 3u;
static const uint ETERNA_SHADOW_FILTER_PCSS_HIGH   = 4u;
static const uint ETERNA_SHADOW_FILTER_PCSS_ETERNA = 5u;

static const uint ETERNA_SHADOW_CTR_FREE_COUNT        = 0u;
static const uint ETERNA_SHADOW_CTR_EVICT_COUNT       = 1u;
static const uint ETERNA_SHADOW_CTR_ALLOC_CURSOR      = 2u;
static const uint ETERNA_SHADOW_CTR_DIRTY_PAGES       = 3u;
static const uint ETERNA_SHADOW_CTR_REQUESTED_PAGES   = 4u;
static const uint ETERNA_SHADOW_CTR_CACHED_HITS       = 5u;
static const uint ETERNA_SHADOW_CTR_BVH_A             = 6u;
static const uint ETERNA_SHADOW_CTR_BVH_B             = 7u;
static const uint ETERNA_SHADOW_CTR_CANDIDATE_GROUPS  = 8u;
static const uint ETERNA_SHADOW_CTR_OPAQUE_CLUSTERS   = 9u;
static const uint ETERNA_SHADOW_CTR_MASK_CLUSTERS     = 10u;
static const uint ETERNA_SHADOW_CTR_LOCAL_REQ_PAGES   = 11u;
static const uint ETERNA_SHADOW_CTR_LOCAL_DIRTY_PAGES = 12u;
static const uint ETERNA_SHADOW_CTR_LOCAL_BVH_A       = 13u;
static const uint ETERNA_SHADOW_CTR_LOCAL_BVH_B       = 14u;
static const uint ETERNA_SHADOW_CTR_LOCAL_CAND_GROUPS = 15u;
static const uint ETERNA_SHADOW_CTR_LOCAL_OPAQUE_CL   = 16u;
static const uint ETERNA_SHADOW_CTR_LOCAL_MASK_CL     = 17u;
static const uint ETERNA_SHADOW_CTR_LOCAL_FREE_COUNT  = 18u;
static const uint ETERNA_SHADOW_CTR_LOCAL_EVICT_COUNT = 19u;
static const uint ETERNA_SHADOW_CTR_LOCAL_ALLOC_CURSOR = 20u;
static const uint ETERNA_SHADOW_CTR_SUN_DIRTY_PAGES   = 21u;
static const uint ETERNA_SHADOW_CTR_LOCAL_CACHED_HITS = 22u;
static const uint ETERNA_SHADOW_CTR_LOCAL_ALLOC_FAILS = 23u;
static const uint ETERNA_SHADOW_CTR_LOCAL_DIRTY_VIEWS = 24u;
static const uint ETERNA_SHADOW_CTR_TOTAL             = 25u;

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
    uint            localShadowViewsSrvIndex;
    uint            activeLocalViewCount;
    uint            localInvalidateAll;
    float           localShadowErrorThresholdPx;
    uint            activeClipmapLevels;
    uint            sunFilterMode;
    uint            sunPageMargin;
    uint            sunPhysPageBudget;
    float           sunFadeStartRatio;
    float           sunSearchMaxWorld;
    uint            localFilterMode;
    uint            localPageMargin;
    uint            localPhysPageBudget;
    uint            localMarkStridePx;
    uint            localDirtyViewIndicesSrvIndex;
    uint            tierPad1;
};

static const float2 kEternaShadowInvPhysicalPoolSize = float2(1.0f / 8192.0f, 1.0f / 7168.0f);

uint2 EternaShadowPhysOrigin(uint physIdx) {
    return uint2(physIdx & (ETERNA_SHADOW_PHYS_PAGES_PER_AXIS - 1u), physIdx >> 6u) * ETERNA_SHADOW_PAGE_SIZE;
}

static const float2 kEternaShadowVogel4[4] = {
    float2(+0.35355339f, +0.00000000f),
    float2(-0.45160590f, +0.41373332f),
    float2(+0.06911610f, -0.78754236f),
    float2(+0.56914242f, +0.74234555f),
};

static const float2 kEternaShadowVogelBlocker[6] = {
    float2(+0.28867513f, +0.00000000f),
    float2(-0.36868444f, +0.33774515f),
    float2(+0.05643306f, -0.64302564f),
    float2(+0.46470286f, +0.60612259f),
    float2(-0.85278689f, -0.15084599f),
    float2(+0.80783419f, -0.51387799f),
};

static const float2 kEternaShadowVogel8[8] = {
    float2(+0.25000000f, +0.00000000f),
    float2(-0.31932325f, +0.29250741f),
    float2(+0.04887245f, -0.55687643f),
    float2(+0.40244457f, +0.52491746f),
    float2(-0.73853482f, -0.13063638f),
    float2(+0.69960495f, -0.44503121f),
    float2(-0.27380259f, +0.85769000f),
    float2(-0.32048617f, -0.91366768f),
};

static const float2 kEternaShadowVogel12[12] = {
    float2(+0.20412415f, +0.00000000f),
    float2(-0.26072631f, +0.23883135f),
    float2(+0.03990418f, -0.45468767f),
    float2(+0.32859460f, +0.42859328f),
    float2(-0.60301119f, -0.10666416f),
    float2(+0.57122502f, -0.36336647f),
    float2(-0.22355887f, +0.70030098f),
    float2(-0.26167584f, -0.74600656f),
    float2(+0.70528557f, +0.44180373f),
    float2(-0.84049989f, +0.29132270f),
    float2(+0.60208045f, -0.70579779f),
    float2(-0.08904556f, +0.97562567f),
};

static const float2 kEternaShadowVogel16[16] = {
    float2(+0.17677670f, +0.00000000f),
    float2(-0.22579585f, +0.20683400f),
    float2(+0.03455805f, -0.39377118f),
    float2(+0.28457121f, +0.37117278f),
    float2(-0.52222300f, -0.09237391f),
    float2(+0.49469546f, -0.31468459f),
    float2(-0.19360770f, +0.60647840f),
    float2(-0.22661795f, -0.64606071f),
    float2(+0.61079523f, +0.38261335f),
    float2(-0.72789426f, +0.25229285f),
    float2(+0.52141698f, -0.61123886f),
    float2(-0.07711572f, +0.84491664f),
    float2(-0.44720250f, -0.77039579f),
    float2(+0.86985374f, +0.29431222f),
    float2(-0.91632225f, +0.25695866f),
    float2(+0.65319718f, -0.72434978f),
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

// 22-bit instanceIndex (up to 4.19M instances) | 10-bit clipmap level or localViewIdx (up to 1024 views)
static const uint ETERNA_SHADOW_INST_MASK = 0x003FFFFFu;
static const uint ETERNA_SHADOW_LEVEL_SHIFT = 22u;

struct EternaShadowCandidateItem {
    uint itemIndex;
    uint instAndLevel;
};

struct EternaShadowVisibleCluster {
    uint clusterIndex;
    uint instAndLevel;
};

EternaShadowCandidateItem MakeEternaShadowCandidate(uint itemIndex, uint instanceIndex, uint level) {
    EternaShadowCandidateItem r;
    r.itemIndex = itemIndex;
    r.instAndLevel = (instanceIndex & ETERNA_SHADOW_INST_MASK) | (level << ETERNA_SHADOW_LEVEL_SHIFT);
    return r;
}

EternaShadowVisibleCluster MakeEternaShadowVisibleCluster(uint clusterIndex, uint instanceIndex, uint level) {
    EternaShadowVisibleCluster r;
    r.clusterIndex = clusterIndex;
    r.instAndLevel = (instanceIndex & ETERNA_SHADOW_INST_MASK) | (level << ETERNA_SHADOW_LEVEL_SHIFT);
    return r;
}

uint UnpackEternaShadowInstance(uint instAndLevel) {
    return instAndLevel & ETERNA_SHADOW_INST_MASK;
}

uint UnpackEternaShadowLevel(uint instAndLevel) {
    return instAndLevel >> ETERNA_SHADOW_LEVEL_SHIFT;
}

float2 EternaShadowNdcToUv(float2 ndc) {
    return float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
}

float EternaShadowIgn(float2 px) {
    return frac(52.9829189f * frac(dot(px, float2(0.06711056f, 0.00583715f))));
}

uint EternaShadowSelectClipmapLevelAndBlend(
    EternaShadowFrameConstants eternaShadow,
    float3 worldPos,
    out float3 outClipNdc,
    out float outBlendToNext,
    out float outContinuousTexel)
{
    const uint activeLevels = min(eternaShadow.activeClipmapLevels, ETERNA_SHADOW_CLIPMAP_LEVELS);
    if (activeLevels == 0u) {
        outClipNdc = float3(0.0f, 0.0f, 0.0f);
        outBlendToNext = 0.0f;
        outContinuousTexel = 1.0f;
        return ETERNA_SHADOW_CLIPMAP_LEVELS;
    }

    const float3 toWorld = worldPos - eternaShadow.cameraPos.xyz;
    const float dist = max(length(toWorld), 0.01f);
    const float pixelWorld = dist * eternaShadow.pixelFootprintScale;
    const float baseTexel = max(eternaShadow.clipmaps[0].texelWorldSize, 1e-6f);
    const float distLevel = log2(max(pixelWorld / baseTexel, 1.0f));

    const float lightPlaneMax = max(
        abs(dot(toWorld, eternaShadow.lightRight.xyz)),
        abs(dot(toWorld, eternaShadow.lightUp.xyz)));
    const float baseSafeHalf = 0.22f * max(eternaShadow.clipmaps[0].worldExtent, 1e-4f);
    const float spatialLevel = log2(max(lightPlaneMax / baseSafeHalf, 1.0f));

    const float continuousLevel = clamp(max(distLevel, spatialLevel), 0.0f, float(activeLevels - 1u));
    const uint level = min(uint(floor(continuousLevel)), activeLevels - 1u);

    const float4 clipPos = mul(float4(worldPos, 1.0f), eternaShadow.clipmaps[level].viewProj);
    const float3 ndc = clipPos.xyz;
    if (max(abs(ndc.x), abs(ndc.y)) > 0.985f) {
        outClipNdc = float3(0.0f, 0.0f, 0.0f);
        outBlendToNext = 0.0f;
        outContinuousTexel = baseTexel * exp2(continuousLevel);
        return ETERNA_SHADOW_CLIPMAP_LEVELS;
    }

    outClipNdc = ndc;
    const float levelFrac = saturate(continuousLevel - float(level));
    outBlendToNext = (level + 1u < activeLevels) ? smoothstep(0.55f, 1.0f, levelFrac) : 0.0f;
    outContinuousTexel = baseTexel * exp2(continuousLevel);
    return level;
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
    const uint2 physOrigin = EternaShadowPhysOrigin(physIdx);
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

    // Fast path: all 4 bilinear taps lie inside a single 128x128 physical page.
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
                physOrigin = EternaShadowPhysOrigin(physIdx);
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

float EvaluateEternaShadowSunDisk(
    StructuredBuffer<uint> pageTable,
    Texture2D<float> physPool,
    SamplerComparisonState cmpSamp,
    uint level,
    float2 centerTexelF,
    int2 centerVPage,
    uint2 centerPhysOrigin,
    float2 centerLocalF,
    float receiverDepth,
    float filterRadiusTexels,
    float sinPhi,
    float cosPhi,
    uint tapCount)
{
    // Algebraic Vogel spiral (golden angle = 2.39996323 rad): zero static LUTs, zero allocas,
    // tiny DXIL footprint, exact sunflower disk distribution for any tap count.
    static const float kGoldenCos = -0.73736888f;
    static const float kGoldenSin =  0.67549029f;
    const float invTaps = rcp(float(tapCount));
    float2 dir = float2(cosPhi, sinPhi);

    const bool allInterior =
        (min(centerLocalF.x, centerLocalF.y) >= filterRadiusTexels + 1.0f) &&
        (max(centerLocalF.x, centerLocalF.y) <= float(ETERNA_SHADOW_PAGE_SIZE) - 1.0f - filterRadiusTexels);

    if (allInterior) {
        const float2 basePx = float2(centerPhysOrigin) + centerLocalF;
        float shadowSum = 0.0f;
        [loop]
        for (uint i = 0u; i < tapCount; ++i) {
            const float r = sqrt((float(i) + 0.5f) * invTaps) * filterRadiusTexels;
            shadowSum += physPool.SampleCmpLevelZero(cmpSamp, (basePx + dir * r) * kEternaShadowInvPhysicalPoolSize, receiverDepth);
            dir = float2(dir.x * kGoldenCos - dir.y * kGoldenSin, dir.x * kGoldenSin + dir.y * kGoldenCos);
        }
        return shadowSum * invTaps;
    }

    float shadowSum = 0.0f;
    float weightSum = 0.0f;
    [loop]
    for (uint i = 0u; i < tapCount; ++i) {
        const float r = sqrt((float(i) + 0.5f) * invTaps) * filterRadiusTexels;
        bool valid = false;
        const float s = SampleEternaShadowBilinearShadowCached(pageTable, physPool, cmpSamp, level, centerTexelF + dir * r, receiverDepth, centerVPage, centerPhysOrigin, valid);
        if (valid) { shadowSum += s; weightSum += 1.0f; }
        dir = float2(dir.x * kGoldenCos - dir.y * kGoldenSin, dir.x * kGoldenSin + dir.y * kGoldenCos);
    }
    return (weightSum > 0.0f) ? (shadowSum / weightSum) : 1.0f;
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
    uint filterMode,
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
    const uint2 centerPhysOrigin = EternaShadowPhysOrigin(centerPhysIdx);
    const float2 centerLocalF = centerTexelF - float2(centerVPage * int(ETERNA_SHADOW_PAGE_SIZE));

    const float depthRange = max(2.0f * eternaShadow.depthHalfRange, 1e-4f);
    const float receiverBias = (biasTexel * 0.75f) / depthRange;
    const float receiverDepth = saturate(ndc.z) + receiverBias;

    if (filterMode == ETERNA_SHADOW_FILTER_BILINEAR1) {
        return SampleEternaShadowBilinearShadowCached(
            pageTable, physPool, cmpSamp, level, centerTexelF, receiverDepth, centerVPage, centerPhysOrigin, outValid);
    }

    outValid = true;
    const float filterRadiusTexels = min(filterWorld / max(texelWorld, 1e-6f), 11.0f);
    uint tapCount = 8u;
    if (filterMode == ETERNA_SHADOW_FILTER_PCF4) tapCount = 4u;
    else if (filterMode == ETERNA_SHADOW_FILTER_PCSS_HIGH) tapCount = 12u;
    else if (filterMode == ETERNA_SHADOW_FILTER_PCSS_ETERNA) tapCount = 16u;

    return EvaluateEternaShadowSunDisk(
        pageTable, physPool, cmpSamp, level, centerTexelF, centerVPage, centerPhysOrigin, centerLocalF,
        receiverDepth, filterRadiusTexels, sinPhi, cosPhi, tapCount);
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
    uint filterMode,
    out bool outValid,
    out float outFilterWorld)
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
        outFilterWorld = continuousTexel * 1.5f;
        return 1.0f;
    }
    const int2 centerVPage = centerTexelI >> ETERNA_SHADOW_PAGE_SIZE_SHIFT;
    const uint centerEntry = pageTable[level * ETERNA_SHADOW_PAGES_PER_LEVEL + uint(centerVPage.y) * ETERNA_SHADOW_PAGES_PER_AXIS + uint(centerVPage.x)];
    if ((centerEntry & ETERNA_SHADOW_PAGE_ALLOCATED) == 0u) {
        outValid = false;
        outFilterWorld = continuousTexel * 1.5f;
        return 1.0f;
    }
    const uint centerPhysIdx = centerEntry & ETERNA_SHADOW_PAGE_PHYS_MASK;
    const uint2 centerPhysOrigin = EternaShadowPhysOrigin(centerPhysIdx);
    const float2 centerLocalF = centerTexelF - float2(centerVPage * int(ETERNA_SHADOW_PAGE_SIZE));

    const float depthRange = max(2.0f * eternaShadow.depthHalfRange, 1e-4f);
    const float receiverBias = (biasTexel * 0.75f) / depthRange;
    const float receiverDepth = saturate(ndc.z) + receiverBias;

    // Fast non-PCSS tiers: Low (1-tap hw bilinear), Medium (4-tap Vogel), High (8-tap Vogel)
    if (filterMode == ETERNA_SHADOW_FILTER_BILINEAR1) {
        outFilterWorld = continuousTexel;
        return SampleEternaShadowBilinearShadowCached(
            pageTable, physPool, cmpSamp, level, centerTexelF, receiverDepth, centerVPage, centerPhysOrigin, outValid);
    }
    if (filterMode == ETERNA_SHADOW_FILTER_PCF4) {
        outValid = true;
        outFilterWorld = continuousTexel * 1.6f;
        return EvaluateEternaShadowSunDisk(
            pageTable, physPool, cmpSamp, level, centerTexelF, centerVPage, centerPhysOrigin, centerLocalF,
            receiverDepth, min(outFilterWorld / max(texelWorld, 1e-6f), 4.0f), sinPhi, cosPhi, 4u);
    }
    if (filterMode == ETERNA_SHADOW_FILTER_PCF8) {
        outValid = true;
        outFilterWorld = continuousTexel * 2.2f;
        return EvaluateEternaShadowSunDisk(
            pageTable, physPool, cmpSamp, level, centerTexelF, centerVPage, centerPhysOrigin, centerLocalF,
            receiverDepth, min(outFilterWorld / max(texelWorld, 1e-6f), 6.0f), sinPhi, cosPhi, 8u);
    }

    // Contact-hardening PCSS tiers: Ultra (8 blocker / 12 PCF) & Eterna (12 blocker / 16 PCF)
    outValid = true;
    const float centerDepth = physPool.Load(int3(int2(centerPhysOrigin) + (centerTexelI & int(ETERNA_SHADOW_PAGE_SIZE - 1u)), 0));
    const float maxSearchWorld = max(eternaShadow.sunSearchMaxWorld, 0.16f);
    const float searchWorld = clamp(maxSearchWorld, 2.5f * continuousTexel, 8.0f * continuousTexel);
    const float searchRadiusTexels = min(searchWorld / max(texelWorld, 1e-6f), 11.0f);
    float blockerDepthSum = (centerDepth > receiverDepth) ? centerDepth : 0.0f;
    float blockerCount = (centerDepth > receiverDepth) ? 1.0f : 0.0f;

    const bool isEterna = (filterMode == ETERNA_SHADOW_FILTER_PCSS_ETERNA);
    const uint blockerTaps = isEterna ? 12u : 8u;
    const float invBlockerTaps = rcp(float(blockerTaps));
    static const float kGoldenCos = -0.73736888f;
    static const float kGoldenSin =  0.67549029f;
    float2 bDir = float2(cosPhi, sinPhi);
    const bool searchInterior =
        (min(centerLocalF.x, centerLocalF.y) >= searchRadiusTexels + 1.0f) &&
        (max(centerLocalF.x, centerLocalF.y) <= float(ETERNA_SHADOW_PAGE_SIZE) - 1.0f - searchRadiusTexels);

    if (searchInterior) {
        const float2 basePx = float2(centerPhysOrigin) + centerLocalF;
        [loop]
        for (uint i = 0u; i < blockerTaps; ++i) {
            const float r = sqrt((float(i) + 0.5f) * invBlockerTaps) * searchRadiusTexels;
            const float d = physPool.Load(int3(int2(round(basePx + bDir * r)), 0));
            if (d > receiverDepth) { blockerDepthSum += d; blockerCount += 1.0f; }
            bDir = float2(bDir.x * kGoldenCos - bDir.y * kGoldenSin, bDir.x * kGoldenSin + bDir.y * kGoldenCos);
        }
    } else {
        [loop]
        for (uint i = 0u; i < blockerTaps; ++i) {
            const float r = sqrt((float(i) + 0.5f) * invBlockerTaps) * searchRadiusTexels;
            bool valid = false;
            const float d = SampleEternaShadowPhysicalDepthCached(pageTable, physPool, level, int2(round(centerTexelF + bDir * r)), centerVPage, centerPhysOrigin, valid);
            if (valid && d > receiverDepth) { blockerDepthSum += d; blockerCount += 1.0f; }
            bDir = float2(bDir.x * kGoldenCos - bDir.y * kGoldenSin, bDir.x * kGoldenSin + bDir.y * kGoldenCos);
        }
    }

    if (blockerCount <= 0.0f) {
        outFilterWorld = continuousTexel * 1.25f;
        return 1.0f;
    }

    const float avgBlockerDepth = blockerDepthSum / blockerCount;
    const float blockerDistWorld = max(0.0f, (avgBlockerDepth - saturate(ndc.z)) * depthRange);
    const float penumbraWorld = blockerDistWorld * eternaShadow.twoTanSunRadius;
    const float minFilterWorld = max(texelWorld * 0.85f, continuousTexel * 1.15f);
    const float maxFilterWorld = (isEterna ? 9.0f : 7.5f) * continuousTexel;
    outFilterWorld = clamp(penumbraWorld, minFilterWorld, maxFilterWorld);
    const float filterRadiusTexels = min(outFilterWorld / max(texelWorld, 1e-6f), 11.0f);

    return EvaluateEternaShadowSunDisk(
        pageTable, physPool, cmpSamp, level, centerTexelF, centerVPage, centerPhysOrigin, centerLocalF,
        receiverDepth, filterRadiusTexels, sinPhi, cosPhi, isEterna ? 16u : 12u);
}

float EvaluateEternaShadowSunShadow(SceneConstants scene, float3 worldPos, float3 worldNormal, float2 screenPx) {
    if ((scene.eternaShadowFlags & ETERNA_SHADOW_FLAG_ENABLED) == 0u ||
        scene.eternaShadowCbvIndex == 0xFFFFFFFFu ||
        scene.eternaShadowPageTableSrvIndex == 0xFFFFFFFFu ||
        scene.eternaShadowPhysicalPoolSrvIndex == 0xFFFFFFFFu) {
        return 1.0f;
    }

    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[scene.eternaShadowCbvIndex];
    const uint filterMode = eternaShadow.sunFilterMode;
    const uint activeLevels = min(eternaShadow.activeClipmapLevels, ETERNA_SHADOW_CLIPMAP_LEVELS);
    if (filterMode == ETERNA_SHADOW_FILTER_OFF || activeLevels == 0u) {
        return 1.0f;
    }

    StructuredBuffer<uint> pageTable = ResourceDescriptorHeap[scene.eternaShadowPageTableSrvIndex];
    Texture2D<float> physPool = ResourceDescriptorHeap[scene.eternaShadowPhysicalPoolSrvIndex];
    SamplerComparisonState cmpSamp = SamplerDescriptorHeap[eternaShadow.shadowCmpSamplerIndex];

    float3 clipNdc;
    float blendToNext;
    float continuousTexel;
    const uint level = EternaShadowSelectClipmapLevelAndBlend(eternaShadow, worldPos, clipNdc, blendToNext, continuousTexel);
    if (level >= activeLevels) {
        return 1.0f;
    }

    const float3 lightDir = scene.sun.sunDirection;
    const float cosTheta = saturate(dot(worldNormal, lightDir));
    const float sinTheta = sqrt(saturate(1.0f - cosTheta * cosTheta));
    float sinPhi = 0.0f;
    float cosPhi = 1.0f;
    if (filterMode >= ETERNA_SHADOW_FILTER_PCF4) {
        const float phi = EternaShadowIgn(screenPx) * 6.2831853f;
        sincos(phi, sinPhi, cosPhi);
    }

    bool valid0 = false;
    float filterWorld0 = continuousTexel * 1.5f;
    const float s0 = EvaluateEternaShadowLevelShadow(
        eternaShadow, pageTable, physPool, cmpSamp, level, worldPos, worldNormal, sinTheta, sinPhi, cosPhi, continuousTexel,
        filterMode, valid0, filterWorld0);

    float shadow = 1.0f;
    if (blendToNext > 0.001f && level + 1u < activeLevels) {
        if (valid0) {
            bool valid1 = false;
            const float s1 = EvaluateEternaShadowLevelPcf(
                eternaShadow, pageTable, physPool, cmpSamp, level + 1u, worldPos, worldNormal, sinTheta, sinPhi, cosPhi, continuousTexel,
                filterWorld0, filterMode, valid1);
            shadow = valid1 ? lerp(s0, s1, blendToNext) : s0;
        } else {
            bool valid1 = false;
            float filterWorld1 = 0.0f;
            const float s1 = EvaluateEternaShadowLevelShadow(
                eternaShadow, pageTable, physPool, cmpSamp, level + 1u, worldPos, worldNormal, sinTheta, sinPhi, cosPhi, continuousTexel,
                filterMode, valid1, filterWorld1);
            shadow = valid1 ? s1 : 1.0f;
        }
    } else if (!valid0 && level + 1u < activeLevels) {
        bool valid1 = false;
        float filterWorld1 = 0.0f;
        const float s1 = EvaluateEternaShadowLevelShadow(
            eternaShadow, pageTable, physPool, cmpSamp, level + 1u, worldPos, worldNormal, sinTheta, sinPhi, cosPhi, continuousTexel,
            filterMode, valid1, filterWorld1);
        shadow = valid1 ? s1 : 1.0f;
    } else {
        shadow = valid0 ? s0 : 1.0f;
    }

    if (level == activeLevels - 1u) {
        const float fadeStart = clamp(eternaShadow.sunFadeStartRatio, 0.50f, 0.96f);
        const float farFade = smoothstep(fadeStart, 0.985f, max(abs(clipNdc.x), abs(clipNdc.y)));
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
    const uint activeLevels = min(eternaShadow.activeClipmapLevels, ETERNA_SHADOW_CLIPMAP_LEVELS);
    if (activeLevels == 0u) {
        return float3(0.15f, 0.15f, 0.15f);
    }

    StructuredBuffer<uint> pageTable = ResourceDescriptorHeap[scene.eternaShadowPageTableSrvIndex];

    float3 clipNdc;
    float blendToNext;
    float continuousTexel;
    const uint level = EternaShadowSelectClipmapLevelAndBlend(eternaShadow, worldPos, clipNdc, blendToNext, continuousTexel);
    if (level >= activeLevels) {
        return float3(0.18f, 0.04f, 0.04f);
    }

    static const float3 kLevelColors[12] = {
        float3(1.00f, 0.25f, 0.25f), // L0 red (highest detail)
        float3(1.00f, 0.62f, 0.15f), // L1 orange
        float3(0.95f, 0.95f, 0.20f), // L2 yellow
        float3(0.25f, 0.95f, 0.35f), // L3 green
        float3(0.20f, 0.90f, 0.90f), // L4 cyan
        float3(0.25f, 0.55f, 1.00f), // L5 blue
        float3(0.65f, 0.30f, 1.00f), // L6 violet
        float3(1.00f, 0.30f, 0.80f), // L7 magenta
        float3(1.00f, 0.55f, 0.55f), // L8 salmon
        float3(0.75f, 1.00f, 0.45f), // L9 lime
        float3(0.55f, 0.80f, 1.00f), // L10 sky
        float3(0.95f, 0.75f, 1.00f), // L11 lavender (farthest)
    };

    const float2 uv = EternaShadowNdcToUv(clipNdc.xy);
    const uint2 vTexel = uint2(clamp(uv, 0.0f, 0.9999f) * float(ETERNA_SHADOW_VIRTUAL_SIZE));
    const uint2 vPage = vTexel >> ETERNA_SHADOW_PAGE_SIZE_SHIFT;
    const uint2 localPx = vTexel & (ETERNA_SHADOW_PAGE_SIZE - 1u);
    const uint entry = pageTable[level * ETERNA_SHADOW_PAGES_PER_LEVEL + vPage.y * ETERNA_SHADOW_PAGES_PER_AXIS + vPage.x];

    float3 col = kLevelColors[level];
    if (blendToNext > 0.001f && level + 1u < activeLevels) {
        col = lerp(col, kLevelColors[level + 1u], blendToNext);
    }
    if ((entry & ETERNA_SHADOW_PAGE_ALLOCATED) == 0u) {
        col = float3(0.95f, 0.05f, 0.05f); // pool miss
    } else if ((entry & ETERNA_SHADOW_PAGE_DIRTY) != 0u) {
        col = lerp(col, float3(1.0f, 1.0f, 1.0f), 0.45f); // rendered this frame
    } else {
        col *= 0.55f; // cached hit
    }

    if (level == activeLevels - 1u) {
        const float fadeStart = clamp(eternaShadow.sunFadeStartRatio, 0.50f, 0.96f);
        const float farFade = smoothstep(fadeStart, 0.985f, max(abs(clipNdc.x), abs(clipNdc.y)));
        col = lerp(col, float3(0.18f, 0.18f, 0.18f), farFade);
    }

    if (localPx.x < 2u || localPx.y < 2u) {
        col *= 0.22f;
    }
    return col;
}
