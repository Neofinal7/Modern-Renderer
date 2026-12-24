#include "local_lights_common.hlsli"

cbuffer RootConstants : register(b0) {
    uint cullCbvIndex;
    uint clusterMasksUavIndex;
    uint reserved[14];
};

struct LocalLightCullConstants {
    row_major float4x4 view;
    row_major float4x4 proj;
    uint  screenWidth;
    uint  screenHeight;
    uint  tileCountX;
    uint  tileCountY;
    float zNear;
    float proj00;
    float proj11;
    uint  localLightCount;
    uint  localLightsSrvIndex;
    uint  sliceCount;
    float clusterZMin;
    float clusterInvLogZRange;
    uint  hzbMipSrvIndex;
    uint  hzbMipWidth;
    uint  hzbMipHeight;
    uint  hzbMipShift;
};

// 24 logarithmic Z slices x 8 uint32 words (256-bit mask) = 768 bytes LDS per tile.
// Zero overflow, 100% deterministic, identical coverage for opaque and alpha-blended geometry!
groupshared uint s_sliceMask[LOCAL_LIGHT_CLUSTER_SLICES][LOCAL_LIGHT_MASK_WORDS];
groupshared float s_tileMaxZ;

float3 ViewRayDirFromPixel(float2 px, uint w, uint h, float proj00, float proj11) {
    const float ndcX = (px.x / float(w)) * 2.0f - 1.0f;
    const float ndcY = 1.0f - (px.y / float(h)) * 2.0f;
    return float3(ndcX / max(proj00, 1e-5f), ndcY / max(proj11, 1e-5f), 1.0f);
}

bool SphereIntersectsAabb(float3 center, float radius, float3 bMin, float3 bMax) {
    const float3 closest = clamp(center, bMin, bMax);
    const float3 delta = center - closest;
    return dot(delta, delta) <= (radius * radius);
}

[numthreads(64, 1, 1)]
void LocalLightCullCS(
    uint3 gid : SV_GroupID,
    uint gidx : SV_GroupIndex)
{
    ConstantBuffer<LocalLightCullConstants> cb = ResourceDescriptorHeap[cullCbvIndex];
    if (gid.x >= cb.tileCountX || gid.y >= cb.tileCountY) {
        return;
    }

    const uint sliceCount = min(cb.sliceCount, LOCAL_LIGHT_CLUSTER_SLICES);
    const uint totalWords = LOCAL_LIGHT_CLUSTER_SLICES * LOCAL_LIGHT_MASK_WORDS;
    for (uint k = gidx; k < totalWords; k += 64u) {
        s_sliceMask[k / LOCAL_LIGHT_MASK_WORDS][k % LOCAL_LIGHT_MASK_WORDS] = 0u;
    }

    const float x0 = float(gid.x * LOCAL_LIGHT_TILE_SIZE);
    const float x1 = float(min((gid.x + 1u) * LOCAL_LIGHT_TILE_SIZE, cb.screenWidth));
    const float y0 = float(gid.y * LOCAL_LIGHT_TILE_SIZE);
    const float y1 = float(min((gid.y + 1u) * LOCAL_LIGHT_TILE_SIZE, cb.screenHeight));

    const float zMinBase = max(cb.clusterZMin, 1e-3f);
    const float invLogRange = max(cb.clusterInvLogZRange, 1e-5f);
    const float invLogStep = 1.0f / invLogRange;
    const float maxClusterZ = zMinBase * exp(float(sliceCount) * invLogStep);

    // Conservative furthest opaque depth for this 32x32 tile from HZB mip (100% safe for both opaque & alpha-blend:
    // anything strictly behind opaque maxZ fails the hardware depth test).
    if (gidx == 0u) {
        float tileMaxZ = maxClusterZ;
        if (cb.hzbMipSrvIndex != 0xFFFFFFFFu && cb.hzbMipWidth > 0u && cb.hzbMipHeight > 0u) {
            Texture2D<float> hzbMip = ResourceDescriptorHeap[cb.hzbMipSrvIndex];
            const uint px0 = gid.x * LOCAL_LIGHT_TILE_SIZE;
            const uint py0 = gid.y * LOCAL_LIGHT_TILE_SIZE;
            const uint px1 = min(px0 + LOCAL_LIGHT_TILE_SIZE, cb.screenWidth) - 1u;
            const uint py1 = min(py0 + LOCAL_LIGHT_TILE_SIZE, cb.screenHeight) - 1u;
            const uint tx0 = min(cb.hzbMipWidth - 1u, px0 >> cb.hzbMipShift);
            const uint ty0 = min(cb.hzbMipHeight - 1u, py0 >> cb.hzbMipShift);
            const uint tx1 = min(cb.hzbMipWidth - 1u, px1 >> cb.hzbMipShift);
            const uint ty1 = min(cb.hzbMipHeight - 1u, py1 >> cb.hzbMipShift);
            float minRevZ = 1.0f;
            for (uint ty = ty0; ty <= ty1; ++ty) {
                for (uint tx = tx0; tx <= tx1; ++tx) {
                    minRevZ = min(minRevZ, hzbMip.Load(int3(int(tx), int(ty), 0)));
                }
            }
            if (minRevZ > 0.0f) {
                // Infinite Reverse-Z: zView = zNear / zNdc
                tileMaxZ = min(maxClusterZ, cb.zNear / minRevZ);
            }
        }
        s_tileMaxZ = tileMaxZ;
    }
    GroupMemoryBarrierWithGroupSync();

    const float tileMaxZ = s_tileMaxZ;
    const uint tileMaxSlice = (tileMaxZ <= zMinBase)
        ? 0u
        : min(sliceCount - 1u, uint(max(0.0f, log(tileMaxZ / zMinBase) * invLogRange)));

    // 4 inward-facing LH view-space tile frustum planes passing through origin (0,0,0).
    const float3 tl = ViewRayDirFromPixel(float2(x0, y0), cb.screenWidth, cb.screenHeight, cb.proj00, cb.proj11);
    const float3 tr = ViewRayDirFromPixel(float2(x1, y0), cb.screenWidth, cb.screenHeight, cb.proj00, cb.proj11);
    const float3 bl = ViewRayDirFromPixel(float2(x0, y1), cb.screenWidth, cb.screenHeight, cb.proj00, cb.proj11);
    const float3 br = ViewRayDirFromPixel(float2(x1, y1), cb.screenWidth, cb.screenHeight, cb.proj00, cb.proj11);

    const float3 planeLeft   = normalize(cross(tl, bl));
    const float3 planeRight  = normalize(cross(br, tr));
    const float3 planeTop    = normalize(cross(tr, tl));
    const float3 planeBottom = normalize(cross(bl, br));

    const float minRx = min(tl.x, bl.x);
    const float maxRx = max(tr.x, br.x);
    const float minRy = min(bl.y, br.y);
    const float maxRy = max(tl.y, tr.y);

    StructuredBuffer<LocalLight> lights = ResourceDescriptorHeap[cb.localLightsSrvIndex];
    const uint lightCount = min(cb.localLightCount, LOCAL_LIGHT_MAX_LIGHTS);

    for (uint li = gidx; li < lightCount; li += 64u) {
        const LocalLight light = lights[li];
        const uint lType = light.typeAndFlags & LOCAL_LIGHT_TYPE_MASK;

        float3 centerWS = light.position;
        float radius = light.range;

        if (lType == LOCAL_LIGHT_TYPE_SPOT) {
            const float cosOuter = clamp(light.spotCosOuter, -1.0f, 1.0f);
            if (cosOuter > 0.70710678f) {
                const float rSphere = light.range / (2.0f * max(cosOuter, 1e-4f));
                centerWS = light.position + light.direction * rSphere;
                radius = rSphere;
            } else if (cosOuter > 0.0f) {
                const float sinOuter = sqrt(max(0.0f, 1.0f - cosOuter * cosOuter));
                centerWS = light.position + light.direction * (light.range * cosOuter);
                radius = light.range * sinOuter;
            }
        } else if (lType == LOCAL_LIGHT_TYPE_AREA) {
            radius += length(UnpackLocalLightHalfDims(light.halfDimsPacked));
        }

        const float3 centerVS = mul(float4(centerWS, 1.0f), cb.view).xyz;
        const float lightMinZ = centerVS.z - radius;
        const float lightMaxZ = centerVS.z + radius;
        if (lightMaxZ < cb.zNear || lightMinZ > tileMaxZ) {
            continue;
        }
        if (dot(centerVS, planeLeft) < -radius ||
            dot(centerVS, planeRight) < -radius ||
            dot(centerVS, planeTop) < -radius ||
            dot(centerVS, planeBottom) < -radius) {
            continue;
        }

        const bool isSpot = (lType == LOCAL_LIGHT_TYPE_SPOT);
        const bool singleSidedArea = (lType == LOCAL_LIGHT_TYPE_AREA) && ((light.typeAndFlags & LOCAL_LIGHT_FLAG_TWO_SIDED) == 0u);
        const float3 spotPosVS = isSpot ? mul(float4(light.position, 1.0f), cb.view).xyz : float3(0.0f, 0.0f, 0.0f);
        const float3 spotDirVS = isSpot ? mul(float4(light.direction, 0.0f), cb.view).xyz : float3(0.0f, 0.0f, -1.0f);
        const float spotCosOuter = isSpot ? clamp(light.spotCosOuter, -1.0f, 1.0f) : -1.0f;
        const float spotSinOuter = isSpot ? sqrt(max(0.0f, 1.0f - spotCosOuter * spotCosOuter)) : 0.0f;
        const float3 areaPosVS = singleSidedArea ? mul(float4(light.position, 1.0f), cb.view).xyz : float3(0.0f, 0.0f, 0.0f);
        const float3 areaDirVS = singleSidedArea ? mul(float4(light.direction, 0.0f), cb.view).xyz : float3(0.0f, 0.0f, -1.0f);

        const uint sMin = (lightMinZ <= zMinBase)
            ? 0u
            : min(sliceCount - 1u, uint(max(0.0f, log(lightMinZ / zMinBase) * invLogRange)));
        const uint sMax = min(
            tileMaxSlice,
            (lightMaxZ <= zMinBase)
                ? 0u
                : min(sliceCount - 1u, uint(max(0.0f, log(lightMaxZ / zMinBase) * invLogRange))));

        const uint word = li >> 5u;
        const uint bit = 1u << (li & 31u);
        const float sliceRatio = exp(invLogStep);
        float zSliceBase = zMinBase * exp(float(sMin) * invLogStep);

        for (uint s = sMin; s <= sMax; ++s) {
            const float sliceZ0 = (s == 0u) ? cb.zNear : zSliceBase;
            const float nextZ = zSliceBase * sliceRatio;
            const float sliceZ1 = min(tileMaxZ, nextZ);
            zSliceBase = nextZ;
            const float3 bMin = float3(
                min(minRx * sliceZ0, minRx * sliceZ1),
                min(minRy * sliceZ0, minRy * sliceZ1),
                sliceZ0);
            const float3 bMax = float3(
                max(maxRx * sliceZ0, maxRx * sliceZ1),
                max(maxRy * sliceZ0, maxRy * sliceZ1),
                sliceZ1);
            if (!SphereIntersectsAabb(centerVS, radius, bMin, bMax)) {
                continue;
            }
            if (isSpot && spotCosOuter > 0.0f) {
                const float3 boxCenter = (bMin + bMax) * 0.5f;
                const float boxRadius = length(bMax - boxCenter);
                const float3 v = boxCenter - spotPosVS;
                const float vLenSq = dot(v, v);
                if (vLenSq > boxRadius * boxRadius) {
                    const float proj = dot(v, spotDirVS);
                    if (proj < -boxRadius || (proj - boxRadius) > light.range) {
                        continue;
                    }
                    const float vLen = sqrt(vLenSq);
                    const float sinBox = boxRadius / vLen;
                    const float cosBox = sqrt(max(0.0f, 1.0f - sinBox * sinBox));
                    const float cosV = proj / vLen;
                    if (cosV < spotCosOuter * cosBox - spotSinOuter * sinBox) {
                        continue;
                    }
                }
            }
            if (singleSidedArea) {
                const float3 pMax = float3(
                    (areaDirVS.x >= 0.0f) ? bMax.x : bMin.x,
                    (areaDirVS.y >= 0.0f) ? bMax.y : bMin.y,
                    (areaDirVS.z >= 0.0f) ? bMax.z : bMin.z);
                if (dot(pMax - areaPosVS, areaDirVS) <= 0.0f) {
                    continue;
                }
            }
            InterlockedOr(s_sliceMask[s][word], bit);
        }
    }

    GroupMemoryBarrierWithGroupSync();

    RWStructuredBuffer<uint> outMasks = ResourceDescriptorHeap[clusterMasksUavIndex];
    const uint tileBaseCluster = (gid.y * cb.tileCountX + gid.x) * sliceCount;
    for (uint k = gidx; k < sliceCount * LOCAL_LIGHT_MASK_WORDS; k += 64u) {
        const uint s = k / LOCAL_LIGHT_MASK_WORDS;
        const uint w = k % LOCAL_LIGHT_MASK_WORDS;
        outMasks[(tileBaseCluster + s) * LOCAL_LIGHT_MASK_WORDS + w] = s_sliceMask[s][w];
    }
}
