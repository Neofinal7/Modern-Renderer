#pragma once

#include "atmosphere_common.hlsli"
#include "eterna_shadow_common.hlsli"

static const uint LOCAL_LIGHT_TYPE_POINT = 0u;
static const uint LOCAL_LIGHT_TYPE_SPOT  = 1u;
static const uint LOCAL_LIGHT_TYPE_AREA  = 2u;
static const uint LOCAL_LIGHT_TYPE_MASK  = 0x3u;

static const uint LOCAL_LIGHT_FLAG_CAST_SHADOWS = 1u << 2u;
static const uint LOCAL_LIGHT_FLAG_TWO_SIDED    = 1u << 3u;
static const uint LOCAL_LIGHT_FLAG_DYNAMIC      = 1u << 4u;

static const uint LOCAL_LIGHTS_SCENE_ENABLED         = 1u << 0u;
static const uint LOCAL_LIGHTS_SCENE_SHADOWS_ENABLED = 1u << 1u;

static const uint LOCAL_LIGHT_MAX_LIGHTS     = 256u;
static const uint LOCAL_LIGHT_MASK_WORDS     = 8u;   // 256 bits
static const uint LOCAL_LIGHT_MASK_UINT4S    = 2u;   // 2 x uint4 = 256 bits
static const uint LOCAL_LIGHT_TILE_SIZE      = 16u;
static const uint LOCAL_LIGHT_CLUSTER_SLICES = 24u;

struct LocalLight {
    float3 position;
    float  range;
    float3 color;
    float  intensity;
    float3 direction;
    float  sourceRadius;
    float3 right;
    float  spotCosOuter;
    float3 up;
    float  spotInvDeltaCos;
    uint   typeAndFlags;
    uint   shadowViewOffset;
    float  shadowStrength;
    uint   halfDimsPacked;          // low 16: halfWidth (f16), high 16: halfHeight (f16)
};

struct EternaLocalShadowView {
    row_major float4x4 viewProj;
    float4             frustumPlanes[6];
    float4             lightPosAndRange;        // eye.xyz, zFar
    float4             lightForwardAndNear;     // forward.xyz, zNear
    float4             lightRightAndCotHalfFov; // right.xyz, cot(0.5 * fov)
    float4             lightUpAndPenumbraScale; // up.xyz, penumbraWorldSize
    float              depthA;
    float              depthB;
    float              backOffset;              // area light virtual eye offset behind emitter plane
    uint               flags;
    uint               virtualSize;             // 128, 256, 512, or 1024
    uint               pagesPerAxisAndOffset;   // low 8: pagesPerAxis, high 24: local pageTableOffset
    float              uvScale;                 // virtualSize / 1024.0
    float              invVirtualSize;          // 1.0 / virtualSize
};

float2 UnpackLocalLightHalfDims(uint packed) {
    return float2(f16tof32(packed & 0xFFFFu), f16tof32(packed >> 16u));
}

uint EternaShadowLocalPagesPerAxis(EternaLocalShadowView view) {
    return max(1u, view.pagesPerAxisAndOffset & 0xFFu);
}

uint EternaShadowLocalPageTableOffset(EternaLocalShadowView view) {
    return view.pagesPerAxisAndOffset >> 8u;
}

uint SelectPointCubeFace(float3 dir) {
    const float ax = abs(dir.x);
    const float ay = abs(dir.y);
    const float az = abs(dir.z);
    if (ax >= ay && ax >= az) {
        return (dir.x >= 0.0f) ? 0u : 1u;
    }
    if (ay >= ax && ay >= az) {
        return (dir.y >= 0.0f) ? 2u : 3u;
    }
    return (dir.z >= 0.0f) ? 4u : 5u;
}

uint ComputeLocalLightClusterIndex(SceneConstants scene, float2 screenPx, float3 worldPos, out uint2 outTileCoord, out uint outSlice) {
    outTileCoord = uint2(screenPx) / LOCAL_LIGHT_TILE_SIZE;
    const float zView = mul(float4(worldPos, 1.0f), scene.viewProj).w;
    const float zClamped = max(zView, max(scene.clusterZMin, 1e-3f));
    const float sliceF = log(zClamped / max(scene.clusterZMin, 1e-3f)) * scene.clusterInvLogZRange;
    const uint sliceCount = max(1u, scene.lightClusterSliceCount);
    outSlice = uint(clamp(sliceF, 0.0f, float(sliceCount - 1u)));
    if (outTileCoord.x >= scene.lightTileCountX || outTileCoord.y >= scene.lightTileCountY) {
        return 0xFFFFFFFFu;
    }
    return ((outTileCoord.y * scene.lightTileCountX + outTileCoord.x) * sliceCount) + outSlice;
}

float ComputeSmoothRangeAttenuation(float distSq, float range, float sourceRadius) {
    const float invRange2 = 1.0f / max(range * range, 1e-4f);
    const float factor = distSq * invRange2;
    const float smoothFactor = saturate(1.0f - factor * factor);
    // Physical bulb radius denominator with only a 1 cm guard against singularity at d -> 0.
    const float r2 = max(sourceRadius * sourceRadius, 1e-4f);
    return (smoothFactor * smoothFactor) / (distSq + r2);
}

bool LookupLocalShadowPageOrigin(
    StructuredBuffer<uint> pageTable,
    uint ptBase,
    int pagesPerAxis,
    int2 vPage,
    int2 centerVPage,
    uint2 centerPhysOrigin,
    inout int2 cachedVPage,
    inout uint2 cachedPhysOrigin,
    out uint2 outPhysOrigin)
{
    if (vPage.x == centerVPage.x && vPage.y == centerVPage.y) {
        outPhysOrigin = centerPhysOrigin;
        return true;
    }
    if (vPage.x == cachedVPage.x && vPage.y == cachedVPage.y) {
        outPhysOrigin = cachedPhysOrigin;
        return true;
    }
    const uint vIdx = ptBase + uint(vPage.y) * uint(pagesPerAxis) + uint(vPage.x);
    if (vIdx >= ETERNA_SHADOW_TOTAL_VIRTUAL_PAGES) {
        outPhysOrigin = uint2(0u, 0u);
        return false;
    }
    const uint entry = pageTable[vIdx];
    if ((entry & ETERNA_SHADOW_PAGE_ALLOCATED) == 0u) {
        outPhysOrigin = uint2(0u, 0u);
        return false;
    }
    const uint2 physOrigin = EternaShadowPhysOrigin(entry & ETERNA_SHADOW_PAGE_PHYS_MASK);
    cachedVPage = vPage;
    cachedPhysOrigin = physOrigin;
    outPhysOrigin = physOrigin;
    return true;
}

float SampleLocalShadowPhysicalDepthCached(
    StructuredBuffer<uint> pageTable,
    Texture2D<float> physPool,
    uint ptBase,
    int pagesPerAxis,
    int viewVirtualSize,
    int2 vTexel,
    int2 centerVPage,
    uint2 centerPhysOrigin,
    inout int2 cachedVPage,
    inout uint2 cachedPhysOrigin,
    out bool outValid)
{
    if (vTexel.x < 0 || vTexel.y < 0 || vTexel.x >= viewVirtualSize || vTexel.y >= viewVirtualSize) {
        outValid = false;
        return 0.0f;
    }
    const int2 vPage = vTexel >> ETERNA_SHADOW_PAGE_SIZE_SHIFT;
    uint2 physOrigin;
    if (!LookupLocalShadowPageOrigin(pageTable, ptBase, pagesPerAxis, vPage, centerVPage, centerPhysOrigin, cachedVPage, cachedPhysOrigin, physOrigin)) {
        outValid = false;
        return 0.0f;
    }
    const uint2 physPx = physOrigin + (uint2(vTexel) & (ETERNA_SHADOW_PAGE_SIZE - 1u));
    outValid = true;
    return physPool.Load(int3(int2(physPx), 0));
}

float SampleLocalShadowBilinearCached(
    StructuredBuffer<uint> pageTable,
    Texture2D<float> physPool,
    SamplerComparisonState cmpSamp,
    uint ptBase,
    int pagesPerAxis,
    int viewVirtualSize,
    float2 vTexelF,
    float receiverDepth,
    int2 centerVPage,
    uint2 centerPhysOrigin,
    inout int2 cachedVPage,
    inout uint2 cachedPhysOrigin,
    out bool outValid)
{
    const float2 samplePos = vTexelF - 0.5f;
    const int2 p0 = int2(floor(samplePos));

    // Fast path when all 4 bilinear taps live inside a single 128x128 physical page.
    if (p0.x >= 0 && p0.y >= 0 && p0.x < (viewVirtualSize - 1) && p0.y < (viewVirtualSize - 1)) {
        const uint2 local = uint2(p0) & (ETERNA_SHADOW_PAGE_SIZE - 1u);
        if (local.x < (ETERNA_SHADOW_PAGE_SIZE - 1u) && local.y < (ETERNA_SHADOW_PAGE_SIZE - 1u)) {
            const int2 vPage = p0 >> ETERNA_SHADOW_PAGE_SIZE_SHIFT;
            uint2 physOrigin;
            if (!LookupLocalShadowPageOrigin(pageTable, ptBase, pagesPerAxis, vPage, centerVPage, centerPhysOrigin, cachedVPage, cachedPhysOrigin, physOrigin)) {
                outValid = false;
                return 1.0f;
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
    const float d00 = SampleLocalShadowPhysicalDepthCached(pageTable, physPool, ptBase, pagesPerAxis, viewVirtualSize, p0 + int2(0, 0), centerVPage, centerPhysOrigin, cachedVPage, cachedPhysOrigin, v00);
    const float d10 = SampleLocalShadowPhysicalDepthCached(pageTable, physPool, ptBase, pagesPerAxis, viewVirtualSize, p0 + int2(1, 0), centerVPage, centerPhysOrigin, cachedVPage, cachedPhysOrigin, v10);
    const float d01 = SampleLocalShadowPhysicalDepthCached(pageTable, physPool, ptBase, pagesPerAxis, viewVirtualSize, p0 + int2(0, 1), centerVPage, centerPhysOrigin, cachedVPage, cachedPhysOrigin, v01);
    const float d11 = SampleLocalShadowPhysicalDepthCached(pageTable, physPool, ptBase, pagesPerAxis, viewVirtualSize, p0 + int2(1, 1), centerVPage, centerPhysOrigin, cachedVPage, cachedPhysOrigin, v11);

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

float EvaluateLocalShadowTapDisk(
    StructuredBuffer<uint> pageTable,
    Texture2D<float> physPool,
    SamplerComparisonState cmpSamp,
    uint ptBase,
    int pagesPerAxis,
    int viewVirtualSize,
    float2 centerTexelF,
    int2 centerVPage,
    uint2 centerPhysOrigin,
    float2 centerLocalF,
    float receiverDepth,
    float2 dzPerTexel,
    float maxTapDeltaNdc,
    float filterRadiusTexels,
    float sinPhi,
    float cosPhi,
    uint tapCount)
{
    // Algebraic Vogel spiral (golden angle = 2.39996323 rad): zero static LUTs, zero allocas,
    // compact DXIL, exact sunflower disk distribution.
    static const float kGoldenCos = -0.73736888f;
    static const float kGoldenSin =  0.67549029f;
    const float invTaps = rcp(float(tapCount));
    float2 dir = float2(cosPhi, sinPhi);

    const bool allInterior =
        (min(centerLocalF.x, centerLocalF.y) >= filterRadiusTexels + 1.0f) &&
        (max(centerLocalF.x, centerLocalF.y) <= float(ETERNA_SHADOW_PAGE_SIZE) - 1.0f - filterRadiusTexels);

    if (allInterior) {
        const float2 basePx = float2(centerPhysOrigin) + centerLocalF;
        float sum = 0.0f;
        [loop]
        for (uint i = 0u; i < tapCount; ++i) {
            const float r = sqrt((float(i) + 0.5f) * invTaps) * filterRadiusTexels;
            const float2 offsetPx = dir * r;
            const float tapDepth = saturate(receiverDepth + clamp(dot(dzPerTexel, offsetPx), -maxTapDeltaNdc, maxTapDeltaNdc));
            sum += physPool.SampleCmpLevelZero(cmpSamp, (basePx + offsetPx) * kEternaShadowInvPhysicalPoolSize, tapDepth);
            dir = float2(dir.x * kGoldenCos - dir.y * kGoldenSin, dir.x * kGoldenSin + dir.y * kGoldenCos);
        }
        return sum * invTaps;
    }

    int2 cachedVPage = int2(-1, -1);
    uint2 cachedPhysOrigin = uint2(0u, 0u);
    float sum = 0.0f;
    float wSum = 0.0f;
    [loop]
    for (uint i = 0u; i < tapCount; ++i) {
        const float r = sqrt((float(i) + 0.5f) * invTaps) * filterRadiusTexels;
        const float2 offsetPx = dir * r;
        const float tapDepth = saturate(receiverDepth + clamp(dot(dzPerTexel, offsetPx), -maxTapDeltaNdc, maxTapDeltaNdc));
        bool v = false;
        const float s = SampleLocalShadowBilinearCached(pageTable, physPool, cmpSamp, ptBase, pagesPerAxis, viewVirtualSize, centerTexelF + offsetPx, tapDepth, centerVPage, centerPhysOrigin, cachedVPage, cachedPhysOrigin, v);
        if (v) { sum += s; wSum += 1.0f; }
        dir = float2(dir.x * kGoldenCos - dir.y * kGoldenSin, dir.x * kGoldenSin + dir.y * kGoldenCos);
    }
    return (wSum > 0.0f) ? (sum / wSum) : 1.0f;
}

float EvaluateLocalShadow(
    SceneConstants scene,
    LocalLight light,
    float3 worldPos,
    float3 geoNormal,
    float sinTheta,
    float2 screenPx,
    float lightBrightness = 1.0f)
{
#if defined(LOCAL_SHADOWS_ENABLED) && (LOCAL_SHADOWS_ENABLED == 0)
    return 1.0f;
#else
    const float strength = saturate(light.shadowStrength);
    if (strength <= 0.001f ||
        (light.typeAndFlags & LOCAL_LIGHT_FLAG_CAST_SHADOWS) == 0u ||
        light.shadowViewOffset == 0xFFFFFFFFu ||
        (scene.localLightFlags & LOCAL_LIGHTS_SCENE_SHADOWS_ENABLED) == 0u ||
        (scene.eternaShadowFlags & ETERNA_SHADOW_FLAG_ENABLED) == 0u ||
        scene.localShadowViewsSrvIndex == 0xFFFFFFFFu ||
        scene.eternaShadowPageTableSrvIndex == 0xFFFFFFFFu ||
        scene.eternaShadowPhysicalPoolSrvIndex == 0xFFFFFFFFu ||
        scene.eternaShadowCbvIndex == 0xFFFFFFFFu) {
        return 1.0f;
    }

    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[scene.eternaShadowCbvIndex];
    const uint filterMode = eternaShadow.localFilterMode;
    if (filterMode == ETERNA_SHADOW_FILTER_OFF) {
        return 1.0f;
    }

    StructuredBuffer<EternaLocalShadowView> localViews = ResourceDescriptorHeap[scene.localShadowViewsSrvIndex];
    const uint lType = light.typeAndFlags & LOCAL_LIGHT_TYPE_MASK;
    uint viewIdx = light.shadowViewOffset;
    if (viewIdx >= eternaShadow.activeLocalViewCount || viewIdx >= ETERNA_SHADOW_MAX_LOCAL_VIEWS) {
        return 1.0f;
    }

    EternaLocalShadowView view = localViews[viewIdx];
    const bool isArea = (lType == LOCAL_LIGHT_TYPE_AREA);
    const int viewVirtualSize = int(max(128u, view.virtualSize));

    // Restrained geometric normal offset + proper slope-scale bias (eliminates grazing-angle flashlight stripes
    // while keeping tight head-on contact shadows with zero peter-panning).
    float3 biasedPos = worldPos;
    float approxTexelWorld = 0.01f;
    float slopeFactor = 0.0f;
    if (lType == LOCAL_LIGHT_TYPE_POINT) {
        const float3 toRecvUnbiased = worldPos - light.position;
        const float distSqApprox = max(dot(toRecvUnbiased, toRecvUnbiased), 1e-6f);
        const float invDistApprox = rsqrt(distSqApprox);
        const float distApprox = max(distSqApprox * invDistApprox, view.lightForwardAndNear.w);
        slopeFactor = 1.0f - saturate(dot(geoNormal, -toRecvUnbiased * invDistApprox));
        approxTexelWorld = (2.0f * distApprox) / max(view.lightRightAndCotHalfFov.w * float(viewVirtualSize), 1e-4f);
        const float normalBiasWorld = min(approxTexelWorld * (0.25f + 1.05f * sinTheta + 0.85f * slopeFactor), 0.06f);
        biasedPos = worldPos + geoNormal * normalBiasWorld;
        // Select cube face from BIASED position so sample is guaranteed inside the 94-deg guard band (0 seam leaks!).
        const uint face = SelectPointCubeFace(biasedPos - light.position);
        if (face != 0u) {
            viewIdx = light.shadowViewOffset + face;
            if (viewIdx >= eternaShadow.activeLocalViewCount || viewIdx >= ETERNA_SHADOW_MAX_LOCAL_VIEWS) {
                return 1.0f;
            }
            view = localViews[viewIdx];
        }
    } else {
        const float3 toRecv = worldPos - view.lightPosAndRange.xyz;
        const float zViewApprox = dot(toRecv, view.lightForwardAndNear.xyz);
        if (zViewApprox <= view.lightForwardAndNear.w || zViewApprox >= view.lightPosAndRange.w) {
            return 1.0f;
        }
        const float invDistApprox = rsqrt(max(dot(toRecv, toRecv), 1e-6f));
        slopeFactor = 1.0f - saturate(dot(geoNormal, -toRecv * invDistApprox));
        approxTexelWorld = (2.0f * zViewApprox) / max(view.lightRightAndCotHalfFov.w * float(viewVirtualSize), 1e-4f);
        const float maxNormalBias = isArea ? 0.045f : 0.06f;
        const float normalBiasWorld = min(approxTexelWorld * (0.20f + 0.85f * sinTheta + 0.95f * slopeFactor), maxNormalBias);
        biasedPos = worldPos + geoNormal * normalBiasWorld;
    }

    float4 clipPos = mul(float4(biasedPos, 1.0f), view.viewProj);
    float zBiased = clipPos.w;
    if (zBiased <= view.lightForwardAndNear.w || zBiased >= view.lightPosAndRange.w) {
        return 1.0f;
    }
    float3 ndc = clipPos.xyz / zBiased;
    float maxAbsNdc = max(abs(ndc.x), abs(ndc.y));
    if (maxAbsNdc > 0.999f || ndc.z <= 0.0f || ndc.z >= 1.0f) {
        return 1.0f;
    }

    // Smooth edge fade for area lights so the outer boundary of the 146-deg projection never shows a hard square box.
    const float edgeFade = isArea ? (1.0f - smoothstep(0.90f, 0.999f, maxAbsNdc)) : 1.0f;
    if (edgeFade <= 0.001f) {
        return 1.0f;
    }

    const int pagesPerAxis = int(EternaShadowLocalPagesPerAxis(view));
    const uint ptBase = ETERNA_SHADOW_LOCAL_PAGE_OFFSET + EternaShadowLocalPageTableOffset(view);
    float2 uv = EternaShadowNdcToUv(ndc.xy);
    float2 centerTexelF = uv * float(viewVirtualSize);
    int2 centerTexelI = int2(floor(centerTexelF));
    if (centerTexelI.x < 0 || centerTexelI.y < 0 ||
        centerTexelI.x >= viewVirtualSize || centerTexelI.y >= viewVirtualSize) {
        return 1.0f;
    }

    StructuredBuffer<uint> pageTable = ResourceDescriptorHeap[scene.eternaShadowPageTableSrvIndex];
    int2 centerVPage = centerTexelI >> ETERNA_SHADOW_PAGE_SIZE_SHIFT;
    uint centerVIdx = ptBase + uint(centerVPage.y) * uint(pagesPerAxis) + uint(centerVPage.x);
    if (centerVIdx >= ETERNA_SHADOW_TOTAL_VIRTUAL_PAGES) {
        return 1.0f;
    }
    uint centerEntry = pageTable[centerVIdx];
    // If normal bias stepped across a page boundary into an unallocated page, fall back to
    // the unbiased worldPos page (which page marking actually requested) instead of snapping to 1.0.
    if ((centerEntry & ETERNA_SHADOW_PAGE_ALLOCATED) == 0u) {
        const float4 unbClip = mul(float4(worldPos, 1.0f), view.viewProj);
        if (unbClip.w > view.lightForwardAndNear.w && unbClip.w < view.lightPosAndRange.w) {
            const float3 unbNdc = unbClip.xyz / unbClip.w;
            if (max(abs(unbNdc.x), abs(unbNdc.y)) <= 0.999f && unbNdc.z > 0.0f && unbNdc.z < 1.0f) {
                const float2 unbUv = EternaShadowNdcToUv(unbNdc.xy);
                const float2 unbTexelF = unbUv * float(viewVirtualSize);
                const int2 unbTexelI = int2(floor(unbTexelF));
                if (unbTexelI.x >= 0 && unbTexelI.y >= 0 && unbTexelI.x < viewVirtualSize && unbTexelI.y < viewVirtualSize) {
                    const int2 unbVPage = unbTexelI >> ETERNA_SHADOW_PAGE_SIZE_SHIFT;
                    const uint unbVIdx = ptBase + uint(unbVPage.y) * uint(pagesPerAxis) + uint(unbVPage.x);
                    if (unbVIdx < ETERNA_SHADOW_TOTAL_VIRTUAL_PAGES) {
                        const uint unbEntry = pageTable[unbVIdx];
                        if ((unbEntry & ETERNA_SHADOW_PAGE_ALLOCATED) != 0u) {
                            clipPos = unbClip;
                            zBiased = unbClip.w;
                            ndc = unbNdc;
                            uv = unbUv;
                            centerTexelF = unbTexelF;
                            centerTexelI = unbTexelI;
                            centerVPage = unbVPage;
                            centerVIdx = unbVIdx;
                            centerEntry = unbEntry;
                        }
                    }
                }
            }
        }
    }
    if ((centerEntry & ETERNA_SHADOW_PAGE_ALLOCATED) == 0u) {
        return 1.0f;
    }

    Texture2D<float> physPool = ResourceDescriptorHeap[scene.eternaShadowPhysicalPoolSrvIndex];
    SamplerComparisonState cmpSamp = SamplerDescriptorHeap[eternaShadow.shadowCmpSamplerIndex];
    const uint2 centerPhysOrigin = EternaShadowPhysOrigin(centerEntry & ETERNA_SHADOW_PAGE_PHYS_MASK);
    const float2 centerLocalF = centerTexelF - float2(centerVPage * int(ETERNA_SHADOW_PAGE_SIZE));

    // Exact analytical Reverse-Z perspective depth bias using zBiased (dz_ndc/dz_view = depthB / zBiased^2).
    const float texelWorld = (2.0f * zBiased) / max(view.lightRightAndCotHalfFov.w * float(viewVirtualSize), 1e-4f);
    const float biasScale = isArea ? 0.85f : 1.0f;
    const float biasWorld = clamp(texelWorld * biasScale * (0.25f + 0.30f * sinTheta + 0.95f * slopeFactor), 0.002f, 0.05f);
    const float biasNdc = biasWorld * (view.depthB / max(zBiased * zBiased, 1e-4f));
    const float receiverDepth = saturate(ndc.z + biasNdc);

    // Quality-, resolution-, & contribution-adaptive PCF filtering (never skips shadows -> zero light leaks!).
    uint effFilter = filterMode;
#if defined(ALPHA_BLEND_LIT_ONLY) || defined(ALPHA_BLEND)
    effFilter = ETERNA_SHADOW_FILTER_BILINEAR1;
#else
    if (viewVirtualSize <= 128 || lightBrightness < (isArea ? 0.0005f : 0.003f)) {
        effFilter = ETERNA_SHADOW_FILTER_BILINEAR1;
    } else if (effFilter > ETERNA_SHADOW_FILTER_PCF4 && (viewVirtualSize < (isArea ? 256 : 512) || (!isArea && lightBrightness < 0.015f))) {
        effFilter = ETERNA_SHADOW_FILTER_PCF4;
    }
#endif

    float rawShadow = 1.0f;
    if (effFilter == ETERNA_SHADOW_FILTER_BILINEAR1) {
        if (pagesPerAxis == 1) {
            // Single-page 128x128 fast path: 1 hardware 2x2 SampleCmpLevelZero, zero border branches or page-table reloads.
            const float2 clampedLocal = clamp(centerLocalF, 0.5f, float(ETERNA_SHADOW_PAGE_SIZE) - 0.5f);
            const float2 poolUv = (float2(centerPhysOrigin) + clampedLocal) * kEternaShadowInvPhysicalPoolSize;
            rawShadow = physPool.SampleCmpLevelZero(cmpSamp, poolUv, receiverDepth);
        } else {
            int2 cachedVPage = int2(-1, -1);
            uint2 cachedPhysOrigin = uint2(0u, 0u);
            bool valid = false;
            rawShadow = SampleLocalShadowBilinearCached(
                pageTable, physPool, cmpSamp, ptBase, pagesPerAxis, viewVirtualSize, centerTexelF, receiverDepth,
                centerVPage, centerPhysOrigin, cachedVPage, cachedPhysOrigin, valid);
            if (!valid) rawShadow = 1.0f;
        }
    } else {
        const float frameJitter = float(eternaShadow.frameId & 63u);
        const float phi = EternaShadowIgn(screenPx + float2(frameJitter * 5.588238f, frameJitter * 1.414213f)) * 6.2831853f;
        float sinPhi, cosPhi;
        sincos(phi, sinPhi, cosPhi);

        // Analytical receiver-plane depth bias (RPDB) in virtual shadow texels:
        // eliminates constant-depth self-shadowing ovals & arcs on flat walls/boxes even with wide soft area PCF!
        float2 dzPerTexel = float2(0.0f, 0.0f);
        const float planeDistLight = dot(geoNormal, biasedPos - view.lightPosAndRange.xyz);
        if (abs(planeDistLight) > max(zBiased * 0.05f, 0.05f)) {
            const float nRight = dot(geoNormal, view.lightRightAndCotHalfFov.xyz);
            const float nUp = dot(geoNormal, view.lightUpAndPenumbraScale.xyz);
            const float denom = float(viewVirtualSize) * view.lightRightAndCotHalfFov.w * planeDistLight;
            const float scale = (2.0f * view.depthB) / denom;
            dzPerTexel = float2(nRight * scale, -nUp * scale);
        }

        // Physical PCSS penumbra radius for Rect Area lights (early-outs on unshadowed pixels for perf!).
        float filterRadius = (effFilter == ETERNA_SHADOW_FILTER_PCF4) ? 1.35f : 2.0f;
        bool areaUnblocked = false;
        if (isArea) {
            const float emitterSize = view.lightUpAndPenumbraScale.w;
            const float searchWorld = clamp(emitterSize * 0.80f, 0.18f, 1.45f);
            const float searchTexels = clamp(searchWorld / max(texelWorld, 1e-4f), 3.0f, 26.0f);
            const float searchMaxTapDeltaWorld = min(texelWorld * (searchTexels + 1.5f), 0.85f);
            const float searchMaxTapDeltaNdc = searchMaxTapDeltaWorld * (view.depthB / max(zBiased * zBiased, 1e-4f));

            static const float kGoldenCos = -0.73736888f;
            static const float kGoldenSin =  0.67549029f;
            float2 bDir = float2(cosPhi, sinPhi);
            int2 bCachedVPage = int2(-1, -1);
            uint2 bCachedPhysOrigin = uint2(0u, 0u);
            float blockerZSum = 0.0f;
            uint blockerCount = 0u;

            [unroll]
            for (uint bi = 0u; bi < 6u; ++bi) {
                const float br = sqrt((float(bi) + 0.5f) * (1.0f / 6.0f)) * searchTexels;
                const float2 bOff = bDir * br;
                const float bRecv = saturate(receiverDepth + clamp(dot(dzPerTexel, bOff), -searchMaxTapDeltaNdc, searchMaxTapDeltaNdc));
                bool bValid = false;
                const float bDepth = SampleLocalShadowPhysicalDepthCached(
                    pageTable, physPool, ptBase, pagesPerAxis, viewVirtualSize,
                    int2(floor(centerTexelF + bOff)), centerVPage, centerPhysOrigin,
                    bCachedVPage, bCachedPhysOrigin, bValid);
                if (bValid && bDepth > bRecv) {
                    const float zBlock = view.depthB / max(bDepth - view.depthA, 1e-5f);
                    blockerZSum += zBlock;
                    ++blockerCount;
                }
                bDir = float2(bDir.x * kGoldenCos - bDir.y * kGoldenSin, bDir.x * kGoldenSin + bDir.y * kGoldenCos);
            }

            if (blockerCount == 0u) {
                areaUnblocked = true;
            } else {
                const float avgBlockerZ = blockerZSum / float(blockerCount);
                const float blockerDist = max(zBiased - avgBlockerZ, 0.0f);
                const float penumbraWorld = emitterSize * (blockerDist / max(avgBlockerZ, 0.15f));
                filterRadius = clamp((penumbraWorld * 0.65f) / max(texelWorld, 1e-4f), 2.0f, 24.0f);
            }
        }

        if (areaUnblocked) {
            rawShadow = 1.0f;
        } else {
            const float maxTapDeltaWorld = min(texelWorld * (filterRadius + 1.5f), isArea ? 0.65f : 0.35f);
            const float maxTapDeltaNdc = maxTapDeltaWorld * (view.depthB / max(zBiased * zBiased, 1e-4f));

            if (effFilter == ETERNA_SHADOW_FILTER_PCF4) {
                rawShadow = EvaluateLocalShadowTapDisk(
                    pageTable, physPool, cmpSamp, ptBase, pagesPerAxis, viewVirtualSize, centerTexelF, centerVPage, centerPhysOrigin,
                    centerLocalF, receiverDepth, dzPerTexel, maxTapDeltaNdc, filterRadius, sinPhi, cosPhi, isArea ? 6u : 4u);
            } else {
                rawShadow = EvaluateLocalShadowTapDisk(
                    pageTable, physPool, cmpSamp, ptBase, pagesPerAxis, viewVirtualSize, centerTexelF, centerVPage, centerPhysOrigin,
                    centerLocalF, receiverDepth, dzPerTexel, maxTapDeltaNdc, filterRadius, sinPhi, cosPhi, isArea ? 12u : 8u);
            }
        }
    }

    return lerp(1.0f, rawShadow, strength * edgeFade);
#endif
}

float LocalDistributionGGX(float ndoth, float alpha) {
    const float a2 = alpha * alpha;
    const float denom = (ndoth * ndoth) * (a2 - 1.0f) + 1.0f;
    return a2 / max(PI * denom * denom, 1e-6f);
}

float LocalVSmithGGX(float ndotv, float ndotl, float a) {
    const float a2 = a * a;
    const float ggxv = ndotl * sqrt(ndotv * ndotv * (1.0f - a2) + a2);
    const float ggxl = ndotv * sqrt(ndotl * ndotl * (1.0f - a2) + a2);
    return 0.5f / max(ggxv + ggxl, 1e-5f);
}

float3 LocalFresnelSchlick(float cosTheta, float3 f0, float f90) {
    const float m = saturate(1.0f - cosTheta);
    const float m2 = m * m;
    return f0 + (f90 - f0) * (m2 * m2 * m);
}

// Evaluates unshadowed Point/Spot BRDF (returns false if culled before shadow lookup).
bool EvaluatePointOrSpotUnshadowed(
    SceneConstants scene,
    LocalLight light,
    float3 deltaToLight,
    float distSq,
    float3 diffuseBaseInvPi,
    float3 f0,
    float f90,
    float roughness,
    float alpha,
    float3 energyCompensation,
    float3 shadedNormal,
    float3 geoNormal,
    float3 viewDir,
    float ndotv,
    out float3 outUnshadowed,
    out float outSinTheta)
{
    outUnshadowed = float3(0.0f, 0.0f, 0.0f);
    outSinTheta = 0.0f;

    const float invDist = rsqrt(max(distSq, 1e-6f));
    const float3 L = deltaToLight * invDist;
    const float ndotl = max(dot(shadedNormal, L), 0.0f);
    if (ndotl <= 0.0f) {
        return false;
    }

    float atten = ComputeSmoothRangeAttenuation(distSq, light.range, light.sourceRadius);
    const uint lType = light.typeAndFlags & LOCAL_LIGHT_TYPE_MASK;
    if (lType == LOCAL_LIGHT_TYPE_SPOT) {
        const float cd = dot(-L, light.direction);
        const float spotAtten = saturate((cd - light.spotCosOuter) * light.spotInvDeltaCos);
        atten *= spotAtten * spotAtten;
        if (atten <= 1e-5f) {
            return false;
        }
    }

    const float radiance = light.intensity * atten * ndotl;
    const float lightPeak = max(light.color.r, max(light.color.g, light.color.b));
    if (radiance * lightPeak * scene.preExposure < 0.00015f) {
        return false;
    }

    // Physical bulb specular via Karis 2013 closest-point-on-sphere representative light vector,
    // alpha broadening, and hoisted multi-scattering GGX energy compensation.
    const float dist = distSq * invDist;
    const float3 R = reflect(-viewDir, shadedNormal);
    const float3 centerToRay = dot(deltaToLight, R) * R - deltaToLight;
    const float c2rLenSq = dot(centerToRay, centerToRay);
    const float3 closestPt = deltaToLight + centerToRay * saturate(light.sourceRadius * rsqrt(max(c2rLenSq, 1e-8f)));
    const float3 Ls = normalize(closestPt);
    const float3 H = normalize(viewDir + Ls);

    const float alphaPrime = saturate(alpha + light.sourceRadius / max(2.0f * dist, 1e-3f));
    const float specNorm = alpha / max(alphaPrime, 1e-4f);
    const float ndoth = saturate(dot(shadedNormal, H));
    const float hdotv = saturate(dot(H, viewDir));

    const float3 F = LocalFresnelSchlick(hdotv, f0, f90);
    const float NDF = LocalDistributionGGX(ndoth, alphaPrime) * (specNorm * specNorm);
    const float V = LocalVSmithGGX(ndotv, max(dot(shadedNormal, Ls), 1e-4f), alpha);
    const float3 specular = (NDF * V * F) * energyCompensation;
    const float3 diffuse = saturate(1.0f - F) * diffuseBaseInvPi;
    outUnshadowed = (diffuse + specular) * (light.color * radiance);

    const float unshadowedPeak = max(outUnshadowed.r, max(outUnshadowed.g, outUnshadowed.b));
    if (unshadowedPeak * scene.preExposure < 0.00015f) {
        return false;
    }

#if !defined(LOCAL_SHADOWS_ENABLED) || (LOCAL_SHADOWS_ENABLED != 0)
    const float geoCosTheta = saturate(dot(geoNormal, L));
    outSinTheta = sqrt(saturate(1.0f - geoCosTheta * geoCosTheta));
#endif
    return true;
}

float3 IntegrateAreaEdge(float3 v1, float3 v2) {
    const float x = dot(v1, v2);
    const float y = abs(x);
    const float a = 0.8543985f + (0.4965155f + 0.0145206f * y) * y;
    const float b = 3.4175940f + (4.1616724f + y) * y;
    const float v = a / b;
    const float thetaSinTheta = (x > 0.0f) ? v : (0.5f * rsqrt(max(1.0f - x * x, 1e-7f)) - v);
    return cross(v1, v2) * thetaSinTheta;
}

// Streaming Sutherland-Hodgman horizon clip + edge integral: ZERO arrays, ZERO allocas,
// mathematically identical to clipping the quad into up to 5 vertices and integrating edges!
void PushHorizonClippedVertex(
    float3 p,
    inout float3 phi,
    inout float3 firstV,
    inout float3 prevV,
    inout uint outCount)
{
    const float3 v = p * rsqrt(max(dot(p, p), 1e-8f));
    if (outCount == 0u) {
        firstV = v;
    } else {
        phi += IntegrateAreaEdge(prevV, v);
    }
    prevV = v;
    ++outCount;
}

void ClipAndAccumulateEdge(
    float3 a, float da,
    float3 b, float db,
    inout float3 phi,
    inout float3 firstV,
    inout float3 prevV,
    inout uint outCount)
{
    const bool aIn = (da >= 0.0f);
    const bool bIn = (db >= 0.0f);
    if (aIn) {
        PushHorizonClippedVertex(a, phi, firstV, prevV, outCount);
    }
    if (aIn != bIn) {
        const float t = saturate(da / (da - db));
        PushHorizonClippedVertex(lerp(a, b, t), phi, firstV, prevV, outCount);
    }
}

bool EvaluateRectAreaUnshadowed(
    SceneConstants scene,
    LocalLight light,
    float3 kDAreaDiffuse,
    float3 f0,
    float f90,
    float alpha,
    float3 energyCompensation,
    float3 shadedNormal,
    float3 geoNormal,
    float3 worldPos,
    float3 viewDir,
    float ndotv,
    out float3 outUnshadowed,
    out float outSinTheta)
{
    outUnshadowed = float3(0.0f, 0.0f, 0.0f);
    outSinTheta = 0.0f;

    const float2 halfDims = UnpackLocalLightHalfDims(light.halfDimsPacked);
    const float hw = halfDims.x;
    const float hh = halfDims.y;

    const float3 toLight = light.position - worldPos;
    const float distSq = dot(toLight, toLight);
    const float maxDist = light.range + length(halfDims);
    const float maxDistSq = maxDist * maxDist;
    if (distSq >= maxDistSq) {
        return false;
    }

    const bool twoSided = (light.typeAndFlags & LOCAL_LIGHT_FLAG_TWO_SIDED) != 0u;
    const float facing = dot(toLight, light.direction);
    if (!twoSided && facing >= 0.0f) {
        return false;
    }

    const float3 rAxis = light.right;
    const float3 uAxis = light.up;

    const float3 c0 = toLight - rAxis * hw - uAxis * hh;
    const float3 c1 = toLight + rAxis * hw - uAxis * hh;
    const float3 c2 = toLight + rAxis * hw + uAxis * hh;
    const float3 c3 = toLight - rAxis * hw + uAxis * hh;
    const float d0 = dot(c0, shadedNormal);
    const float d1 = dot(c1, shadedNormal);
    const float d2 = dot(c2, shadedNormal);
    const float d3 = dot(c3, shadedNormal);
    if (max(max(d0, d1), max(d2, d3)) <= 0.0f) {
        return false;
    }

    float3 phi = float3(0.0f, 0.0f, 0.0f);
    float3 firstV = float3(0.0f, 0.0f, 0.0f);
    float3 prevV = float3(0.0f, 0.0f, 0.0f);
    uint clipCount = 0u;
    ClipAndAccumulateEdge(c0, d0, c1, d1, phi, firstV, prevV, clipCount);
    ClipAndAccumulateEdge(c1, d1, c2, d2, phi, firstV, prevV, clipCount);
    ClipAndAccumulateEdge(c2, d2, c3, d3, phi, firstV, prevV, clipCount);
    ClipAndAccumulateEdge(c3, d3, c0, d0, phi, firstV, prevV, clipCount);
    if (clipCount < 3u) {
        return false;
    }
    phi += IntegrateAreaEdge(prevV, firstV);
    // IntegrateAreaEdge already incorporates 1/(2*PI) (Heitz 2016), so dot(phi, N) is the exact form factor.
    const float diffFactor = saturate(abs(dot(phi, shadedNormal)));

    const float invR2 = rcp(max(maxDistSq, 1e-4f));
    const float rf = distSq * invR2;
    const float rangeFade = saturate(1.0f - rf * rf);
    const float atten = rangeFade * rangeFade;

    // Karis 2013 Most-Representative-Point specular on rect emitter with proper grazing/back-facing projection.
    const float3 R = reflect(-viewDir, shadedNormal);
    const float rDotDir = dot(R, light.direction);
    float3 mrp = toLight;
    if (rDotDir * facing > 1e-5f) {
        const float tPlane = facing / rDotDir;
        const float3 hit = R * tPlane - toLight;
        mrp = toLight + rAxis * clamp(dot(hit, rAxis), -hw, hw) + uAxis * clamp(dot(hit, uAxis), -hh, hh);
    } else {
        const float3 rTan = R - light.direction * rDotDir;
        const float rTanLenSq = dot(rTan, rTan);
        const float3 hitDir = (rTanLenSq > 1e-6f) ? (rTan * rsqrt(rTanLenSq) * (hw + hh)) : float3(0.0f, 0.0f, 0.0f);
        mrp = toLight + rAxis * clamp(dot(hitDir, rAxis), -hw, hw) + uAxis * clamp(dot(hitDir, uAxis), -hh, hh);
    }

    const float mrpDist = max(length(mrp), 1e-3f);
    const float3 Ls = mrp / mrpDist;
    const float emitterCos = twoSided ? abs(dot(-Ls, light.direction)) : max(dot(-Ls, light.direction), 0.0f);
    const float ndotlSpec = max(dot(shadedNormal, Ls), 0.0f);

    const float3 H = normalize(viewDir + Ls);
    const float rectArea = 4.0f * hw * hh;
    const float areaRadius = sqrt(rectArea * (1.0f / PI));
    const float alphaPrime = saturate(alpha + areaRadius / max(2.0f * mrpDist, 1e-2f));
    const float3 F = LocalFresnelSchlick(saturate(dot(H, viewDir)), f0, f90);
    const float NDF = LocalDistributionGGX(saturate(dot(shadedNormal, H)), alphaPrime);
    const float V = LocalVSmithGGX(ndotv, max(ndotlSpec, 1e-4f), alpha);
    const float specSolidAngle = (rectArea * emitterCos) / max(mrpDist * mrpDist + rectArea * (1.0f / PI), 1e-4f);
    const float3 specular = (NDF * V * F) * energyCompensation * (specSolidAngle * ndotlSpec);

    const float3 diffuse = kDAreaDiffuse * diffFactor;
    outUnshadowed = (diffuse + specular) * (light.color * light.intensity * atten);

    const float unshadowedPeak = max(outUnshadowed.r, max(outUnshadowed.g, outUnshadowed.b));
    if (unshadowedPeak * scene.preExposure < 0.00015f) {
        return false;
    }

#if !defined(LOCAL_SHADOWS_ENABLED) || (LOCAL_SHADOWS_ENABLED != 0)
    const float3 lDir = toLight * rsqrt(max(distSq, 1e-6f));
    const float geoCosTheta = saturate(dot(geoNormal, lDir));
    outSinTheta = sqrt(saturate(1.0f - geoCosTheta * geoCosTheta));
#endif
    return true;
}

// Fast screen-space contact shadow march toward a shadow-casting local light
// (Point, Spot, or Rect Area) using full-resolution Reverse-Z depth.
// Eliminates light leaking/peter-panning at box/wall/prop/floor contacts where
// virtual shadow map bias would otherwise erode tight occlusion seams.
float EvaluateLocalContactShadow(
    SceneConstants scene,
    uint depthSrvIndex,
    float2 screenPx,
    uint2 screenDims,
    float3 worldPos,
    float3 geoNormal,
    float3 lightPos,
    bool isAreaLight)
{
#if defined(LOCAL_SHADOWS_ENABLED) && (LOCAL_SHADOWS_ENABLED == 0)
    return 1.0f;
#else
    if (depthSrvIndex == 0xFFFFFFFFu || screenDims.x == 0u || screenDims.y == 0u) {
        return 1.0f;
    }

    const float3 toLight = lightPos - worldPos;
    const float distSq = dot(toLight, toLight);
    if (distSq < 0.01f || distSq > 10.0f * 10.0f) {
        return 1.0f;
    }
    const float dist = sqrt(distSq);
    const float3 lightDir = toLight / dist;
    const float ndotlGeo = dot(geoNormal, lightDir);
    if (ndotlGeo <= 0.02f) {
        return 1.0f;
    }

    const float camDist = length(scene.cameraPos.xyz - worldPos);
    if (camDist > 16.0f) {
        return 1.0f;
    }
    const float maxRayDist = isAreaLight ? min(dist * 0.80f, 0.50f) : min(dist * 0.85f, 0.65f);
    const float normalBias = isAreaLight ? (0.004f + 0.0008f * camDist) : (0.008f + 0.0012f * camDist);
    const float3 startPos = worldPos + geoNormal * normalBias;
    const float3 endPos = startPos + lightDir * maxRayDist;

    const float4 clip0 = mul(float4(startPos, 1.0f), scene.viewProj);
    if (clip0.w <= 1e-4f) {
        return 1.0f;
    }
    float4 clip1 = mul(float4(endPos, 1.0f), scene.viewProj);
    if (clip1.w < 0.05f) {
        const float tClip = (clip0.w - 0.05f) / max(clip0.w - clip1.w, 1e-5f);
        if (tClip <= 0.02f) {
            return 1.0f;
        }
        clip1 = lerp(clip0, clip1, saturate(tClip));
    }

    const float3 ndc0 = clip0.xyz / clip0.w;
    const float3 ndc1 = clip1.xyz / clip1.w;
    const float3 ss0 = float3(ndc0.x * 0.5f + 0.5f, 0.5f - ndc0.y * 0.5f, ndc0.z);
    const float3 ss1 = float3(ndc1.x * 0.5f + 0.5f, 0.5f - ndc1.y * 0.5f, ndc1.z);
    const float3 delta = ss1 - ss0;
    const float pxLen = length(delta.xy * float2(screenDims));
    if (pxLen < 1.5f) {
        return 1.0f;
    }

    Texture2D<float> depthTex = ResourceDescriptorHeap[depthSrvIndex];
    const int2 maxPx = int2(screenDims) - int2(1, 1);
    // LH Infinite Reverse-Z: clip0.z == nearPlane exactly.
    const float nearPlane = max(clip0.z, 1e-4f);
    const float jitter = EternaShadowIgn(screenPx);

    const uint stepCount = 6u;
    const float invSteps = rcp(float(stepCount));
    const float thickness = isAreaLight ? 0.24f : 0.28f;
    const float baseBias = isAreaLight ? 0.008f : 0.008f;

    float contactVis = 1.0f;
    [loop]
    for (uint s = 0u; s < stepCount; ++s) {
        const float u = (float(s) + 0.35f + 0.65f * jitter) * invSteps;
        const float t = lerp(u, u * u, 0.45f);
        const float3 p = ss0 + delta * t;
        if (any(p.xy < 0.0f) || any(p.xy > 1.0f) || p.z <= 1e-6f || p.z >= 1.0f) {
            break;
        }
        const int2 tapPx = clamp(int2(p.xy * float2(screenDims)), int2(0, 0), maxPx);
        const float sampleRevZ = depthTex.Load(int3(tapPx, 0));
        if (sampleRevZ <= p.z) {
            continue;
        }
        const float rayZ = nearPlane / max(p.z, 1e-6f);
        const float sampleZ = nearPlane / max(sampleRevZ, 1e-6f);
        const float dz = rayZ - sampleZ;
        const float stepBias = baseBias + 0.0020f * rayZ;
        if (dz > stepBias && dz < thickness) {
            const float distFade = 1.0f - smoothstep(isAreaLight ? 0.35f : 0.55f, 1.0f, t);
            const float thickFade = 1.0f - smoothstep(thickness * 0.65f, thickness, dz);
            const float occ = distFade * thickFade * (isAreaLight ? 0.88f : 0.90f);
            contactVis = min(contactVis, 1.0f - occ);
            if (contactVis <= 0.05f) {
                break;
            }
        }
    }
    return saturate(contactVis);
#endif
}

float3 EvaluateLocalLightWord(
    SceneConstants scene,
    StructuredBuffer<LocalLight> lights,
    StructuredBuffer<float4> lightBounds,
    uint myWord,
    uint baseLightIdx,
    float3 diffuseBaseInvPi,
    float3 kDAreaDiffuse,
    float3 f0,
    float f90,
    float roughness,
    float alpha,
    float3 energyCompensation,
    float3 shadedNormal,
    float3 geoNormal,
    float3 worldPos,
    float3 viewDir,
    float ndotv,
    float2 screenPx,
    uint contactDepthSrvIndex,
    uint2 screenDims)
{
    uint activeWord = myWord;
    uint areaWord = 0u;
    float3 sum = float3(0.0f, 0.0f, 0.0f);

    // Pass 1: Point & Spot lights ONLY (keeps area-light registers out of the hot loop).
    while (activeWord != 0u) {
        const uint bitIdx = firstbitlow(activeWord);
        const uint bitMask = 1u << bitIdx;
        activeWord &= (activeWord - 1u);
        const uint li = baseLightIdx + bitIdx;

        const float4 posRangeSq = lightBounds[li];
        const float3 delta = posRangeSq.xyz - worldPos;
        const float distSq = dot(delta, delta);
        if (distSq >= posRangeSq.w) {
            continue;
        }

        const LocalLight light = lights[li];
        const uint lType = light.typeAndFlags & LOCAL_LIGHT_TYPE_MASK;
        if (lType == LOCAL_LIGHT_TYPE_AREA) {
            areaWord |= bitMask;
            continue;
        }
        float3 unshadowed;
        float sinTheta;
        if (EvaluatePointOrSpotUnshadowed(
                scene, light, delta, distSq, diffuseBaseInvPi, f0, f90, roughness, alpha,
                energyCompensation, shadedNormal, geoNormal, viewDir, ndotv, unshadowed, sinTheta)) {
            const float lightBrightness = max(unshadowed.r, max(unshadowed.g, unshadowed.b)) * scene.preExposure;
            float shadow = EvaluateLocalShadow(scene, light, worldPos, geoNormal, sinTheta, screenPx, lightBrightness);
            if (shadow > 0.02f && contactDepthSrvIndex != 0xFFFFFFFFu && lightBrightness > 0.025f &&
                (light.typeAndFlags & LOCAL_LIGHT_FLAG_CAST_SHADOWS) != 0u) {
                const float cs = EvaluateLocalContactShadow(
                    scene, contactDepthSrvIndex, screenPx, screenDims, worldPos, geoNormal, light.position, false);
                shadow = min(shadow, cs);
            }
            sum += unshadowed * shadow;
        }
    }

    // Pass 2: Rect Area lights (skipped completely when no area lights overlap this pixel).
    while (areaWord != 0u) {
        const uint bitIdx = firstbitlow(areaWord);
        areaWord &= (areaWord - 1u);
        const uint li = baseLightIdx + bitIdx;
        const LocalLight light = lights[li];
        float3 unshadowed;
        float sinTheta;
        if (EvaluateRectAreaUnshadowed(
                scene, light, kDAreaDiffuse, f0, f90, alpha,
                energyCompensation, shadedNormal, geoNormal, worldPos, viewDir, ndotv, unshadowed, sinTheta)) {
            const float lightBrightness = max(unshadowed.r, max(unshadowed.g, unshadowed.b)) * scene.preExposure;
            float shadow = EvaluateLocalShadow(scene, light, worldPos, geoNormal, sinTheta, screenPx, lightBrightness);
            if (shadow > 0.02f && contactDepthSrvIndex != 0xFFFFFFFFu && lightBrightness > 0.025f &&
                (light.typeAndFlags & LOCAL_LIGHT_FLAG_CAST_SHADOWS) != 0u) {
                const float cs = EvaluateLocalContactShadow(
                    scene, contactDepthSrvIndex, screenPx, screenDims, worldPos, geoNormal, light.position, true);
                shadow = min(shadow, cs);
            }
            sum += unshadowed * shadow;
        }
    }

    return sum;
}

float3 EvaluateAllLocalLights(
    SceneConstants scene,
    float3 diffuseBase,
    float3 f0,
    float f90,
    float roughness,
    float3 shadedNormal,
    float3 geoNormal,
    float3 worldPos,
    float3 viewDir,
    float ndotv,
    float2 dfg,
    float2 screenPx,
    uint contactDepthSrvIndex = 0xFFFFFFFFu,
    uint2 screenDims = uint2(0u, 0u))
{
    if ((scene.localLightFlags & LOCAL_LIGHTS_SCENE_ENABLED) == 0u ||
        scene.localLightCount == 0u ||
        scene.localLightsSrvIndex == 0xFFFFFFFFu ||
        scene.localLightBoundsSrvIndex == 0xFFFFFFFFu ||
        scene.clusterLightMasksSrvIndex == 0xFFFFFFFFu) {
        return float3(0.0f, 0.0f, 0.0f);
    }

    uint2 tileCoord;
    uint sliceIdx;
    const uint clusterIdx = ComputeLocalLightClusterIndex(scene, screenPx, worldPos, tileCoord, sliceIdx);
    const bool validCluster = (clusterIdx != 0xFFFFFFFFu);

    StructuredBuffer<uint4> clusterMasks = ResourceDescriptorHeap[scene.clusterLightMasksSrvIndex];
    StructuredBuffer<LocalLight> lights = ResourceDescriptorHeap[scene.localLightsSrvIndex];
    StructuredBuffer<float4> lightBounds = ResourceDescriptorHeap[scene.localLightBoundsSrvIndex];

    const bool uniformCluster = WaveActiveAllEqual(clusterIdx);
    uint4 m0 = uint4(0u, 0u, 0u, 0u);
    uint4 m1 = uint4(0u, 0u, 0u, 0u);
    if (uniformCluster) {
        if (validCluster) {
            const uint uc = WaveReadLaneFirst(clusterIdx);
            m0 = clusterMasks[uc * LOCAL_LIGHT_MASK_UINT4S + 0u];
            m1 = clusterMasks[uc * LOCAL_LIGHT_MASK_UINT4S + 1u];
        }
    } else if (validCluster) {
        m0 = clusterMasks[clusterIdx * LOCAL_LIGHT_MASK_UINT4S + 0u];
        m1 = clusterMasks[clusterIdx * LOCAL_LIGHT_MASK_UINT4S + 1u];
    }

    const uint anyLaneMask = (m0.x | m0.y | m0.z | m0.w) | (m1.x | m1.y | m1.z | m1.w);
    if (WaveActiveAllTrue(anyLaneMask == 0u)) {
        return float3(0.0f, 0.0f, 0.0f);
    }

    // Hoist per-pixel PBR constants ONCE out of the light loop.
    const float alpha = roughness * roughness;
    const float singleScatterEnergy = max(dfg.x + dfg.y, 1e-4f);
    const float3 energyCompensation = 1.0f + f0 * (rcp(singleScatterEnergy) - 1.0f);
    const float3 diffuseBaseInvPi = diffuseBase * (1.0f / PI);
    const float3 kSArea = saturate(f0 * dfg.x + f90 * dfg.y);
    const float3 kDAreaDiffuse = saturate(1.0f - kSArea) * diffuseBase;

    const uint maxWords = (min(scene.localLightCount, LOCAL_LIGHT_MAX_LIGHTS) + 31u) >> 5u;
    float3 sum = float3(0.0f, 0.0f, 0.0f);
    [loop]
    for (uint w = 0u; w < maxWords; ++w) {
        uint myWord = 0u;
        if (w < 4u) {
            myWord = (w == 0u) ? m0.x : ((w == 1u) ? m0.y : ((w == 2u) ? m0.z : m0.w));
        } else {
            myWord = (w == 4u) ? m1.x : ((w == 5u) ? m1.y : ((w == 6u) ? m1.z : m1.w));
        }
        if (WaveActiveAllTrue(myWord == 0u)) {
            continue;
        }
        sum += EvaluateLocalLightWord(
            scene, lights, lightBounds, myWord, w << 5u,
            diffuseBaseInvPi, kDAreaDiffuse, f0, f90, roughness, alpha, energyCompensation,
            shadedNormal, geoNormal, worldPos, viewDir, ndotv, screenPx, contactDepthSrvIndex, screenDims);
    }
    return sum;
}

// Rich diagnostic visualization for ViewMode::LocalLightTiles ("Local Lights & Shadows").
// Shows per-3D-cluster light count, shadow-caster coverage, virtual resolution tiers, and pool health.
float3 EvaluateLocalLightsAndShadowsDebug(
    SceneConstants scene,
    float3 worldPos,
    float3 worldNormal,
    float2 screenPx)
{
    const float ndotlVis = 0.35f + 0.65f * saturate(dot(worldNormal, normalize(scene.sun.sunDirection)));
    if ((scene.localLightFlags & LOCAL_LIGHTS_SCENE_ENABLED) == 0u ||
        scene.clusterLightMasksSrvIndex == 0xFFFFFFFFu ||
        scene.localLightsSrvIndex == 0xFFFFFFFFu) {
        return ndotlVis.xxx * 0.25f;
    }

    uint2 tileCoord;
    uint sliceIdx;
    const uint clusterIdx = ComputeLocalLightClusterIndex(scene, screenPx, worldPos, tileCoord, sliceIdx);
    if (clusterIdx == 0xFFFFFFFFu) {
        return ndotlVis.xxx * 0.25f;
    }

    StructuredBuffer<uint4> clusterMasks = ResourceDescriptorHeap[scene.clusterLightMasksSrvIndex];
    StructuredBuffer<LocalLight> lights = ResourceDescriptorHeap[scene.localLightsSrvIndex];
    const uint4 m0 = clusterMasks[clusterIdx * LOCAL_LIGHT_MASK_UINT4S + 0u];
    const uint4 m1 = clusterMasks[clusterIdx * LOCAL_LIGHT_MASK_UINT4S + 1u];
    const uint maxWords = (min(scene.localLightCount, LOCAL_LIGHT_MAX_LIGHTS) + 31u) >> 5u;

    uint affectingCount = 0u;
    uint shadowedCount = 0u;
    uint maxResTier = 0u; // 0=none, 1=128, 2=256, 3=512, 4=1024
    uint missingPageCount = 0u;
    float maxShadowStrength = 0.0f;
    float localShadowProduct = 1.0f;

    const bool hasShadowMeta =
        (scene.localLightFlags & LOCAL_LIGHTS_SCENE_SHADOWS_ENABLED) != 0u &&
        (scene.eternaShadowFlags & ETERNA_SHADOW_FLAG_ENABLED) != 0u &&
        scene.localShadowViewsSrvIndex != 0xFFFFFFFFu &&
        scene.eternaShadowPageTableSrvIndex != 0xFFFFFFFFu;

    [loop]
    for (uint w = 0u; w < maxWords; ++w) {
        uint mask = (w < 4u)
            ? ((w == 0u) ? m0.x : ((w == 1u) ? m0.y : ((w == 2u) ? m0.z : m0.w)))
            : ((w == 4u) ? m1.x : ((w == 5u) ? m1.y : ((w == 6u) ? m1.z : m1.w)));
        while (mask != 0u) {
            const uint bit = firstbitlow(mask);
            mask &= (mask - 1u);
            const uint li = (w << 5u) + bit;
            const LocalLight light = lights[li];
            const float3 toLight = light.position - worldPos;
            const float distSq = dot(toLight, toLight);
            if (distSq > light.range * light.range || dot(toLight, worldNormal) <= 0.0f) {
                continue;
            }
            ++affectingCount;
            if ((light.typeAndFlags & LOCAL_LIGHT_FLAG_CAST_SHADOWS) != 0u &&
                light.shadowViewOffset != 0xFFFFFFFFu &&
                light.shadowStrength > 0.001f) {
                ++shadowedCount;
                maxShadowStrength = max(maxShadowStrength, light.shadowStrength);
                if (hasShadowMeta) {
                    StructuredBuffer<EternaLocalShadowView> localViews = ResourceDescriptorHeap[scene.localShadowViewsSrvIndex];
                    StructuredBuffer<uint> pageTable = ResourceDescriptorHeap[scene.eternaShadowPageTableSrvIndex];
                    const uint lType = light.typeAndFlags & LOCAL_LIGHT_TYPE_MASK;
                    const uint viewIdx = light.shadowViewOffset + ((lType == LOCAL_LIGHT_TYPE_POINT) ? SelectPointCubeFace(worldPos - light.position) : 0u);
                    if (viewIdx < ETERNA_SHADOW_MAX_LOCAL_VIEWS) {
                        const EternaLocalShadowView view = localViews[viewIdx];
                        if (view.virtualSize >= 1024u) maxResTier = max(maxResTier, 4u);
                        else if (view.virtualSize >= 512u) maxResTier = max(maxResTier, 3u);
                        else if (view.virtualSize >= 256u) maxResTier = max(maxResTier, 2u);
                        else maxResTier = max(maxResTier, 1u);

                        const float4 cp = mul(float4(worldPos, 1.0f), view.viewProj);
                        if (cp.w > 1e-4f) {
                            const float3 ndc = cp.xyz / cp.w;
                            if (max(abs(ndc.x), abs(ndc.y)) <= 0.999f && ndc.z > 0.0f && ndc.z < 1.0f) {
                                const uint pagesPerAxis = EternaShadowLocalPagesPerAxis(view);
                                const uint ptBase = ETERNA_SHADOW_LOCAL_PAGE_OFFSET + EternaShadowLocalPageTableOffset(view);
                                const int2 vTexel = int2(clamp(EternaShadowNdcToUv(ndc.xy), 0.0f, 0.9999f) * float(view.virtualSize));
                                const int2 vPage = vTexel >> ETERNA_SHADOW_PAGE_SIZE_SHIFT;
                                const uint vIdx = ptBase + uint(vPage.y) * pagesPerAxis + uint(vPage.x);
                                if (vIdx < ETERNA_SHADOW_TOTAL_VIRTUAL_PAGES && (pageTable[vIdx] & ETERNA_SHADOW_PAGE_ALLOCATED) == 0u) {
                                    ++missingPageCount;
                                }
                            }
                        }
                    }
                    const float3 L = toLight * rsqrt(max(distSq, 1e-6f));
                    const float geoCos = saturate(dot(worldNormal, L));
                    const float sinTheta = sqrt(saturate(1.0f - geoCos * geoCos));
                    localShadowProduct = min(localShadowProduct, EvaluateLocalShadow(scene, light, worldPos, worldNormal, sinTheta, screenPx));
                }
            }
        }
    }

    float3 col = float3(0.08f, 0.09f, 0.11f) * ndotlVis;
    if (affectingCount > 0u) {
        if (missingPageCount > 0u) {
            // Bright magenta/red flags missing/starved local shadow pages
            col = float3(1.0f, 0.10f, 0.35f) * ndotlVis;
        } else if (shadowedCount > 0u) {
            // Virtual shadow resolution tier tint: 1024=emerald, 512=lime-yellow, 256=amber, 128=violet-blue
            float3 resCol = float3(0.42f, 0.45f, 1.00f);
            if (maxResTier == 4u) resCol = float3(0.10f, 0.92f, 0.45f);
            else if (maxResTier == 3u) resCol = float3(0.75f, 0.92f, 0.18f);
            else if (maxResTier == 2u) resCol = float3(1.00f, 0.58f, 0.14f);
            const float densityScale = saturate(0.55f + 0.45f * (float(affectingCount) / 16.0f));
            col = lerp(float3(0.28f, 0.34f, 0.48f), resCol, maxShadowStrength) * densityScale * (0.28f + 0.72f * localShadowProduct) * ndotlVis;
        } else {
            // Unshadowed local lights only (cyan-to-red heatmap scaled gently to 24 lights)
            const float t = saturate(float(affectingCount) / 24.0f);
            float3 heat = float3(0.95f, 0.20f, 0.10f);
            if (t < 0.333f) heat = lerp(float3(0.10f, 0.45f, 0.95f), float3(0.05f, 0.85f, 0.65f), t * 3.0f);
            else if (t < 0.666f) heat = lerp(float3(0.05f, 0.85f, 0.65f), float3(0.95f, 0.85f, 0.15f), (t - 0.333f) * 3.0f);
            else heat = lerp(float3(0.95f, 0.85f, 0.15f), float3(0.95f, 0.20f, 0.10f), (t - 0.666f) * 3.0f);
            col = heat * ndotlVis * 0.65f;
        }
    }

    const uint2 localPx = uint2(screenPx) & (LOCAL_LIGHT_TILE_SIZE - 1u);
    if (localPx.x == 0u || localPx.y == 0u) {
        col *= 0.65f;
    }
    return col;
}
