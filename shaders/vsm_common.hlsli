#pragma once

#include "scene_constants.hlsli"

static const uint VSM_PAGE_SIZE           = 128u;
static const uint VSM_PAGE_SIZE_SHIFT     = 7u;
static const uint VSM_PAGES_PER_AXIS      = 32u;
static const uint VSM_PAGES_PER_LEVEL     = 1024u;
static const uint VSM_VIRTUAL_SIZE        = 4096u; // 32 * 128
static const uint VSM_CLIPMAP_LEVELS      = 8u;
static const uint VSM_TOTAL_VIRTUAL_PAGES = 8192u; // 8 * 1024
static const uint VSM_PHYS_PAGES_PER_AXIS = 32u;
static const uint VSM_MAX_PHYSICAL_PAGES  = 1024u; // 4096x4096 physical pool

static const uint VSM_PAGE_PHYS_MASK = 0x0000FFFFu;
static const uint VSM_PAGE_ALLOCATED = 1u << 16u;
static const uint VSM_PAGE_REQUESTED = 1u << 17u;
static const uint VSM_PAGE_DIRTY     = 1u << 18u;

static const uint VSM_FLAG_ENABLED = 1u << 0u;

static const uint VSM_CTR_FREE_COUNT       = 0u;
static const uint VSM_CTR_EVICT_COUNT      = 1u;
static const uint VSM_CTR_ALLOC_CURSOR     = 2u;
static const uint VSM_CTR_DIRTY_PAGES      = 3u;
static const uint VSM_CTR_REQUESTED_PAGES  = 4u;
static const uint VSM_CTR_CACHED_HITS      = 5u;
static const uint VSM_CTR_BVH_A            = 6u;
static const uint VSM_CTR_BVH_B            = 7u;
static const uint VSM_CTR_CANDIDATE_GROUPS = 8u;
static const uint VSM_CTR_OPAQUE_CLUSTERS  = 9u;
static const uint VSM_CTR_MASK_CLUSTERS    = 10u;
static const uint VSM_CTR_TOTAL            = 16u;

struct VsmClipmapLevel {
    row_major float4x4 viewProj;
    float              worldExtent;
    float              texelWorldSize;
    int                deltaPageX;
    int                deltaPageY;
};

struct VsmFrameConstants {
    VsmClipmapLevel clipmaps[VSM_CLIPMAP_LEVELS];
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
    uint3           pad;
};

struct VsmPhysicalPageMeta {
    uint ownerVirtualIdx;
    uint stillBoundFrame;
    uint lastUsedFrame;
    uint pad;
};

struct VsmCandidateItem {
    uint itemIndex;
    uint instAndLevel; // low 24: instanceIndex, high 8: clipmapLevel
};

struct VsmVisibleCluster {
    uint clusterIndex;
    uint instAndLevel; // low 24: instanceIndex, high 8: clipmapLevel
};

VsmCandidateItem MakeVsmCandidate(uint itemIndex, uint instanceIndex, uint level) {
    VsmCandidateItem r;
    r.itemIndex = itemIndex;
    r.instAndLevel = (instanceIndex & 0x00FFFFFFu) | (level << 24u);
    return r;
}

VsmVisibleCluster MakeVsmVisibleCluster(uint clusterIndex, uint instanceIndex, uint level) {
    VsmVisibleCluster r;
    r.clusterIndex = clusterIndex;
    r.instAndLevel = (instanceIndex & 0x00FFFFFFu) | (level << 24u);
    return r;
}

float2 VsmNdcToUv(float2 ndc) {
    return float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
}

uint VsmSelectClipmapLevelAndBlend(
    VsmFrameConstants vsm,
    float3 worldPos,
    out float3 outClipNdc,
    out float outBlendToNext,
    out float outContinuousTexel)
{
    const float3 toWorld = worldPos - vsm.cameraPos.xyz;
    const float dist = max(length(toWorld), 0.01f);
    const float pixelWorld = dist * vsm.pixelFootprintScale;
    const float baseTexel = max(vsm.clipmaps[0].texelWorldSize, 1e-6f);
    const float distLevel = log2(max(pixelWorld / baseTexel, 1.0f));

    // Unsnapped camera-relative light-plane spatial level:
    // At spatialLevel = L + 1.0, lightPlaneMax = 0.44 * worldExtent(L) = 0.88 * halfExtent(L),
    // guaranteeing >1.5 pages margin inside level L even after page-snapping, with zero snap jumps.
    const float lightPlaneMax = max(
        abs(dot(toWorld, vsm.lightRight.xyz)),
        abs(dot(toWorld, vsm.lightUp.xyz)));
    const float baseSafeHalf = 0.22f * max(vsm.clipmaps[0].worldExtent, 1e-4f);
    const float spatialLevel = log2(max(lightPlaneMax / baseSafeHalf, 1.0f));

    const float continuousLevel = clamp(max(distLevel, spatialLevel), 0.0f, float(VSM_CLIPMAP_LEVELS - 1u));
    const uint level = min(uint(floor(continuousLevel)), VSM_CLIPMAP_LEVELS - 1u);

    const float4 clipPos = mul(float4(worldPos, 1.0f), vsm.clipmaps[level].viewProj);
    const float3 ndc = clipPos.xyz / max(abs(clipPos.w), 1e-6f);
    if (max(abs(ndc.x), abs(ndc.y)) > 0.98f) {
        outClipNdc = float3(0.0f, 0.0f, 0.0f);
        outBlendToNext = 0.0f;
        outContinuousTexel = baseTexel * exp2(continuousLevel);
        return VSM_CLIPMAP_LEVELS;
    }

    outClipNdc = ndc;
    const float levelFrac = saturate(continuousLevel - float(level));
    outBlendToNext = (level + 1u < VSM_CLIPMAP_LEVELS) ? smoothstep(0.55f, 1.0f, levelFrac) : 0.0f;
    outContinuousTexel = baseTexel * exp2(continuousLevel);
    return level;
}

float SampleVsmPhysicalDepth(
    StructuredBuffer<uint> pageTable,
    Texture2D<uint> physPool,
    uint level,
    int2 vTexel,
    out bool outValid)
{
    if (level >= VSM_CLIPMAP_LEVELS ||
        vTexel.x < 0 || vTexel.y < 0 ||
        vTexel.x >= int(VSM_VIRTUAL_SIZE) || vTexel.y >= int(VSM_VIRTUAL_SIZE)) {
        outValid = false;
        return 0.0f;
    }

    const uint2 vPage = uint2(vTexel) >> VSM_PAGE_SIZE_SHIFT;
    const uint entry = pageTable[level * VSM_PAGES_PER_LEVEL + vPage.y * VSM_PAGES_PER_AXIS + vPage.x];
    if ((entry & VSM_PAGE_ALLOCATED) == 0u) {
        outValid = false;
        return 0.0f;
    }

    const uint physIdx = entry & VSM_PAGE_PHYS_MASK;
    const uint2 physOrigin = uint2(physIdx & (VSM_PHYS_PAGES_PER_AXIS - 1u), physIdx >> 5u) * VSM_PAGE_SIZE;
    const uint2 physPx = physOrigin + (uint2(vTexel) & (VSM_PAGE_SIZE - 1u));
    outValid = true;
    return asfloat(physPool.Load(int3(int2(physPx), 0)));
}

float SampleVsmBilinearShadow(
    StructuredBuffer<uint> pageTable,
    Texture2D<uint> physPool,
    uint level,
    float2 vTexelF,
    float receiverDepth,
    out bool outValid)
{
    const float2 samplePos = vTexelF - 0.5f;
    const int2 p0 = int2(floor(samplePos));
    const float2 f = frac(samplePos);

    const float w00 = (1.0f - f.x) * (1.0f - f.y);
    const float w10 = f.x * (1.0f - f.y);
    const float w01 = (1.0f - f.x) * f.y;
    const float w11 = f.x * f.y;

    // Fast path: all 4 bilinear taps lie inside the same virtual page (~98.4% of taps)
    if (p0.x >= 0 && p0.y >= 0 &&
        p0.x < int(VSM_VIRTUAL_SIZE - 1u) && p0.y < int(VSM_VIRTUAL_SIZE - 1u)) {
        const uint2 local = uint2(p0) & (VSM_PAGE_SIZE - 1u);
        if (local.x < (VSM_PAGE_SIZE - 1u) && local.y < (VSM_PAGE_SIZE - 1u)) {
            const uint2 vPage = uint2(p0) >> VSM_PAGE_SIZE_SHIFT;
            const uint entry = pageTable[level * VSM_PAGES_PER_LEVEL + vPage.y * VSM_PAGES_PER_AXIS + vPage.x];
            if ((entry & VSM_PAGE_ALLOCATED) == 0u) {
                outValid = false;
                return 1.0f;
            }
            const uint physIdx = entry & VSM_PAGE_PHYS_MASK;
            const uint2 physOrigin = uint2(physIdx & (VSM_PHYS_PAGES_PER_AXIS - 1u), physIdx >> 5u) * VSM_PAGE_SIZE;
            const int2 px = int2(physOrigin + local);

            const float d00 = asfloat(physPool.Load(int3(px + int2(0, 0), 0)));
            const float d10 = asfloat(physPool.Load(int3(px + int2(1, 0), 0)));
            const float d01 = asfloat(physPool.Load(int3(px + int2(0, 1), 0)));
            const float d11 = asfloat(physPool.Load(int3(px + int2(1, 1), 0)));

            outValid = true;
            return ((d00 > receiverDepth) ? 0.0f : w00) +
                   ((d10 > receiverDepth) ? 0.0f : w10) +
                   ((d01 > receiverDepth) ? 0.0f : w01) +
                   ((d11 > receiverDepth) ? 0.0f : w11);
        }
    }

    bool v00 = false, v10 = false, v01 = false, v11 = false;
    const float d00 = SampleVsmPhysicalDepth(pageTable, physPool, level, p0 + int2(0, 0), v00);
    const float d10 = SampleVsmPhysicalDepth(pageTable, physPool, level, p0 + int2(1, 0), v10);
    const float d01 = SampleVsmPhysicalDepth(pageTable, physPool, level, p0 + int2(0, 1), v01);
    const float d11 = SampleVsmPhysicalDepth(pageTable, physPool, level, p0 + int2(1, 1), v11);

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

float VsmIgn(float2 px) {
    return frac(52.9829189f * frac(dot(px, float2(0.06711056f, 0.00583715f))));
}

float2 VsmVogelDisk(uint sampleIdx, uint sampleCount, float phi) {
    const float goldenAngle = 2.39996323f;
    const float r = sqrt((float(sampleIdx) + 0.5f) / float(sampleCount));
    const float theta = float(sampleIdx) * goldenAngle + phi;
    return float2(cos(theta), sin(theta)) * r;
}

float EvaluateVsmLevelPcf(
    VsmFrameConstants vsm,
    StructuredBuffer<uint> pageTable,
    Texture2D<uint> physPool,
    uint level,
    float3 worldPos,
    float3 worldNormal,
    float sinTheta,
    float phi,
    float continuousTexel,
    float filterWorld,
    out bool outValid)
{
    const float texelWorld = vsm.clipmaps[level].texelWorldSize;
    const float biasTexel = max(texelWorld, continuousTexel);
    const float3 biasedPos = worldPos + worldNormal * (biasTexel * (1.25f + 1.25f * sinTheta));
    const float4 clipPos = mul(float4(biasedPos, 1.0f), vsm.clipmaps[level].viewProj);
    const float3 ndc = clipPos.xyz / max(abs(clipPos.w), 1e-6f);
    const float2 uv = VsmNdcToUv(ndc.xy);
    const float2 centerTexelF = uv * float(VSM_VIRTUAL_SIZE);

    bool centerValid = false;
    SampleVsmPhysicalDepth(pageTable, physPool, level, int2(floor(centerTexelF)), centerValid);
    if (!centerValid) {
        outValid = false;
        return 1.0f;
    }

    outValid = true;
    const float depthRange = max(2.0f * vsm.depthHalfRange, 1e-4f);
    const float receiverBias = (biasTexel * 0.75f) / depthRange;
    const float receiverDepth = saturate(ndc.z) + receiverBias;
    const float filterRadiusTexels = min(filterWorld / max(texelWorld, 1e-6f), 14.0f);

    // 6-tap rotated Vogel-disk 2x2 bilinear PCF
    float shadowSum = 0.0f;
    float weightSum = 0.0f;
    [unroll]
    for (uint i = 0u; i < 6u; ++i) {
        const float2 offset = VsmVogelDisk(i, 6u, phi + 1.13f) * filterRadiusTexels;
        bool valid = false;
        const float s = SampleVsmBilinearShadow(pageTable, physPool, level, centerTexelF + offset, receiverDepth, valid);
        if (valid) {
            shadowSum += s;
            weightSum += 1.0f;
        }
    }
    return (weightSum > 0.0f) ? (shadowSum / weightSum) : 1.0f;
}

float EvaluateVsmLevelShadow(
    SceneConstants scene,
    VsmFrameConstants vsm,
    StructuredBuffer<uint> pageTable,
    Texture2D<uint> physPool,
    uint level,
    float3 worldPos,
    float3 worldNormal,
    float sinTheta,
    float phi,
    float continuousTexel,
    out bool outValid,
    out float outFilterWorld,
    out bool outEarlyLit)
{
    const float texelWorld = vsm.clipmaps[level].texelWorldSize;
    const float biasTexel = max(texelWorld, continuousTexel);
    const float3 biasedPos = worldPos + worldNormal * (biasTexel * (1.25f + 1.25f * sinTheta));
    const float4 clipPos = mul(float4(biasedPos, 1.0f), vsm.clipmaps[level].viewProj);
    const float3 ndc = clipPos.xyz / max(abs(clipPos.w), 1e-6f);
    const float2 uv = VsmNdcToUv(ndc.xy);
    const float2 centerTexelF = uv * float(VSM_VIRTUAL_SIZE);

    bool centerValid = false;
    const float centerDepth = SampleVsmPhysicalDepth(pageTable, physPool, level, int2(floor(centerTexelF)), centerValid);
    if (!centerValid) {
        outValid = false;
        outFilterWorld = continuousTexel * 1.15f;
        outEarlyLit = false;
        return 1.0f;
    }

    outValid = true;
    const float depthRange = max(2.0f * vsm.depthHalfRange, 1e-4f);
    const float receiverBias = (biasTexel * 0.75f) / depthRange;
    const float receiverDepth = saturate(ndc.z) + receiverBias;

    // Continuous world-space blocker search radius keeps penumbra consistent across levels
    const float searchWorld = clamp(0.16f, 2.5f * continuousTexel, 7.0f * continuousTexel);
    const float searchRadiusTexels = min(searchWorld / max(texelWorld, 1e-6f), 14.0f);
    float blockerDepthSum = (centerDepth > receiverDepth) ? centerDepth : 0.0f;
    float blockerCount = (centerDepth > receiverDepth) ? 1.0f : 0.0f;
    [unroll]
    for (uint i = 0u; i < 6u; ++i) {
        const float2 offset = VsmVogelDisk(i, 6u, phi) * searchRadiusTexels;
        bool valid = false;
        const float d = SampleVsmPhysicalDepth(pageTable, physPool, level, int2(round(centerTexelF + offset)), valid);
        if (valid && d > receiverDepth) {
            blockerDepthSum += d;
            blockerCount += 1.0f;
        }
    }
    if (blockerCount <= 0.0f) {
        outFilterWorld = continuousTexel * 1.15f;
        outEarlyLit = true;
        return 1.0f;
    }

    outEarlyLit = false;
    // Contact-hardening penumbra scaled by physical sun angular radius
    const float avgBlockerDepth = blockerDepthSum / blockerCount;
    const float blockerDistWorld = max(0.0f, (avgBlockerDepth - saturate(ndc.z)) * depthRange);
    const float penumbraWorld = blockerDistWorld * (2.0f * tan(max(scene.sun.sunAngularRadius, 0.001f)));
    const float minFilterWorld = max(texelWorld * 0.75f, continuousTexel * 1.15f);
    const float maxFilterWorld = 7.0f * continuousTexel;
    outFilterWorld = clamp(penumbraWorld, minFilterWorld, maxFilterWorld);
    const float filterRadiusTexels = min(outFilterWorld / max(texelWorld, 1e-6f), 14.0f);

    // 6-tap rotated Vogel-disk 2x2 bilinear PCF
    float shadowSum = 0.0f;
    float weightSum = 0.0f;
    [unroll]
    for (uint i = 0u; i < 6u; ++i) {
        const float2 offset = VsmVogelDisk(i, 6u, phi + 1.13f) * filterRadiusTexels;
        bool valid = false;
        const float s = SampleVsmBilinearShadow(pageTable, physPool, level, centerTexelF + offset, receiverDepth, valid);
        if (valid) {
            shadowSum += s;
            weightSum += 1.0f;
        }
    }
    return (weightSum > 0.0f) ? (shadowSum / weightSum) : 1.0f;
}

float EvaluateVsmSunShadow(SceneConstants scene, float3 worldPos, float3 worldNormal, float2 screenPx) {
    if ((scene.vsmFlags & VSM_FLAG_ENABLED) == 0u ||
        scene.vsmCbvIndex == 0xFFFFFFFFu ||
        scene.vsmPageTableSrvIndex == 0xFFFFFFFFu ||
        scene.vsmPhysicalPoolSrvIndex == 0xFFFFFFFFu) {
        return 1.0f;
    }

    ConstantBuffer<VsmFrameConstants> vsm = ResourceDescriptorHeap[scene.vsmCbvIndex];
    StructuredBuffer<uint> pageTable = ResourceDescriptorHeap[scene.vsmPageTableSrvIndex];
    Texture2D<uint> physPool = ResourceDescriptorHeap[scene.vsmPhysicalPoolSrvIndex];

    float3 clipNdc;
    float blendToNext;
    float continuousTexel;
    const uint level = VsmSelectClipmapLevelAndBlend(vsm, worldPos, clipNdc, blendToNext, continuousTexel);
    if (level >= VSM_CLIPMAP_LEVELS) {
        return 1.0f;
    }

    const float3 lightDir = normalize(scene.sun.sunDirection);
    const float cosTheta = saturate(dot(worldNormal, lightDir));
    const float sinTheta = sqrt(saturate(1.0f - cosTheta * cosTheta));
    const float phi = VsmIgn(screenPx) * 6.2831853f;

    bool valid0 = false;
    float filterWorld0 = continuousTexel * 1.15f;
    bool earlyLit0 = false;
    const float s0 = EvaluateVsmLevelShadow(
        scene, vsm, pageTable, physPool, level, worldPos, worldNormal, sinTheta, phi, continuousTexel,
        valid0, filterWorld0, earlyLit0);

    float shadow = 1.0f;
    if (valid0 && earlyLit0) {
        shadow = 1.0f;
    } else if (blendToNext > 0.001f && level + 1u < VSM_CLIPMAP_LEVELS) {
        if (valid0) {
            bool valid1 = false;
            const float s1 = EvaluateVsmLevelPcf(
                vsm, pageTable, physPool, level + 1u, worldPos, worldNormal, sinTheta, phi, continuousTexel,
                filterWorld0, valid1);
            shadow = valid1 ? lerp(s0, s1, blendToNext) : s0;
        } else {
            bool valid1 = false;
            float filterWorld1 = 0.0f;
            bool earlyLit1 = false;
            const float s1 = EvaluateVsmLevelShadow(
                scene, vsm, pageTable, physPool, level + 1u, worldPos, worldNormal, sinTheta, phi, continuousTexel,
                valid1, filterWorld1, earlyLit1);
            shadow = valid1 ? s1 : 1.0f;
        }
    } else if (!valid0 && level + 1u < VSM_CLIPMAP_LEVELS) {
        bool valid1 = false;
        float filterWorld1 = 0.0f;
        bool earlyLit1 = false;
        const float s1 = EvaluateVsmLevelShadow(
            scene, vsm, pageTable, physPool, level + 1u, worldPos, worldNormal, sinTheta, phi, continuousTexel,
            valid1, filterWorld1, earlyLit1);
        shadow = valid1 ? s1 : 1.0f;
    } else {
        shadow = valid0 ? s0 : 1.0f;
    }

    if (level == VSM_CLIPMAP_LEVELS - 1u) {
        const float farFade = smoothstep(0.88f, 0.98f, max(abs(clipNdc.x), abs(clipNdc.y)));
        shadow = lerp(shadow, 1.0f, farFade);
    }
    return shadow;
}

float3 EvaluateVsmDebugColor(SceneConstants scene, float3 worldPos) {
    if ((scene.vsmFlags & VSM_FLAG_ENABLED) == 0u ||
        scene.vsmCbvIndex == 0xFFFFFFFFu ||
        scene.vsmPageTableSrvIndex == 0xFFFFFFFFu) {
        return float3(0.15f, 0.15f, 0.15f);
    }

    ConstantBuffer<VsmFrameConstants> vsm = ResourceDescriptorHeap[scene.vsmCbvIndex];
    StructuredBuffer<uint> pageTable = ResourceDescriptorHeap[scene.vsmPageTableSrvIndex];

    float3 clipNdc;
    float blendToNext;
    float continuousTexel;
    const uint level = VsmSelectClipmapLevelAndBlend(vsm, worldPos, clipNdc, blendToNext, continuousTexel);
    if (level >= VSM_CLIPMAP_LEVELS) {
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

    const float2 uv = VsmNdcToUv(clipNdc.xy);
    const uint2 vTexel = uint2(clamp(uv, 0.0f, 0.9999f) * float(VSM_VIRTUAL_SIZE));
    const uint2 vPage = vTexel >> VSM_PAGE_SIZE_SHIFT;
    const uint2 localPx = vTexel & (VSM_PAGE_SIZE - 1u);
    const uint entry = pageTable[level * VSM_PAGES_PER_LEVEL + vPage.y * VSM_PAGES_PER_AXIS + vPage.x];

    float3 col = kLevelColors[level];
    if (blendToNext > 0.001f && level + 1u < VSM_CLIPMAP_LEVELS) {
        col = lerp(col, kLevelColors[level + 1u], blendToNext);
    }
    if ((entry & VSM_PAGE_ALLOCATED) == 0u) {
        col = float3(0.95f, 0.05f, 0.05f); // miss
    } else if ((entry & VSM_PAGE_DIRTY) != 0u) {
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
