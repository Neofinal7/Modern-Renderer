#include "eterna_shadow_common.hlsli"
#include "local_lights_common.hlsli"

cbuffer RootConstants : register(b0) {
    uint sceneCbvIndex;
    uint eternaShadowCbvIndex;
    uint depthSrvIndex;
    uint prevPageTableSrvIndex;
    uint currPageTableUavIndex;
    uint physMetaUavIndex;
    uint freeListUavIndex;
    uint evictListUavIndex;
    uint dirtyPagesUavIndex;
    uint countersUavIndex;
    uint physicalPoolUavIndex;
    uint indirectArgsUavIndex;
    uint dirtyRowMasksUavIndex;
    uint levelDirtyFlagsUavIndex;
    uint               reserved0; // flags (bit0=sunEnabled, bit1=localEnabled) OR localDirtyViewIndicesUavIndex
    uint               reserved1; // pass selector (localCacheShift: 0=clear,1=shift; assignPages: 0=prio,1=rest)
};

// -----------------------------------------------------------------------------
// 1. Clear EternaShadow counters
// -----------------------------------------------------------------------------
[numthreads(32, 1, 1)]
void EternaShadowClearCountersCS(uint3 dtid : SV_DispatchThreadID) {
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
    if (dtid.x < ETERNA_SHADOW_CTR_TOTAL) {
        counters[dtid.x] = 0u;
    }
    if (dtid.x < ETERNA_SHADOW_CLIPMAP_LEVELS) {
        RWStructuredBuffer<uint> levelDirtyFlags = ResourceDescriptorHeap[levelDirtyFlagsUavIndex];
        levelDirtyFlags[dtid.x] = 0u;
    }
}

// -----------------------------------------------------------------------------
// 1b. Clear compact local page table (reserved1 == 0) & shift retained views (reserved1 == 1)
// -----------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void EternaShadowLocalCacheShiftCS(uint3 dtid : SV_DispatchThreadID, uint gidx : SV_GroupIndex, uint3 gid : SV_GroupID) {
    RWStructuredBuffer<uint> currPageTable = ResourceDescriptorHeap[currPageTableUavIndex];
    if (reserved1 == 0u) {
        const uint localIdx = gid.x * 64u + gidx;
        if (localIdx < ETERNA_SHADOW_LOCAL_VIRTUAL_PAGES) {
            currPageTable[ETERNA_SHADOW_LOCAL_PAGE_OFFSET + localIdx] = 0u;
        }
        return;
    }

    const uint vx = dtid.x;
    const uint vy = dtid.y;
    const uint viewIdx = dtid.z;
    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
    if (eternaShadow.localInvalidateAll != 0u ||
        eternaShadow.localFilterMode == ETERNA_SHADOW_FILTER_OFF ||
        viewIdx >= eternaShadow.activeLocalViewCount ||
        viewIdx >= ETERNA_SHADOW_MAX_LOCAL_VIEWS ||
        eternaShadow.localShadowViewsSrvIndex == 0xFFFFFFFFu) {
        return;
    }

    StructuredBuffer<EternaLocalShadowView> localViews = ResourceDescriptorHeap[eternaShadow.localShadowViewsSrvIndex];
    const EternaLocalShadowView view = localViews[viewIdx];
    const uint vFlags = view.flags;
    const uint pagesPerAxis = EternaShadowLocalPagesPerAxis(view);
    if ((vFlags & ETERNA_SHADOW_LOCAL_VIEW_ACTIVE) == 0u ||
        (vFlags & ETERNA_SHADOW_LOCAL_VIEW_INVALIDATE) != 0u ||
        vx >= pagesPerAxis || vy >= pagesPerAxis) {
        return;
    }

    const uint vIdx = ETERNA_SHADOW_LOCAL_PAGE_OFFSET +
        EternaShadowLocalPageTableOffset(view) +
        vy * pagesPerAxis + vx;
    if (vIdx >= ETERNA_SHADOW_TOTAL_VIRTUAL_PAGES) {
        return;
    }

    StructuredBuffer<uint> prevPageTable = ResourceDescriptorHeap[prevPageTableSrvIndex];
    const uint prevEntry = prevPageTable[vIdx];
    if ((prevEntry & ETERNA_SHADOW_PAGE_ALLOCATED) == 0u) {
        return;
    }

    const uint physIdx = prevEntry & ETERNA_SHADOW_PAGE_PHYS_MASK;
    if (physIdx < ETERNA_SHADOW_LOCAL_PHYS_PAGE_OFFSET ||
        physIdx >= ETERNA_SHADOW_LOCAL_PHYS_PAGE_OFFSET + min(eternaShadow.localPhysPageBudget, ETERNA_SHADOW_LOCAL_MAX_PHYS_PAGES)) {
        return;
    }

    RWStructuredBuffer<EternaShadowPhysicalPageMeta> physMeta = ResourceDescriptorHeap[physMetaUavIndex];
    currPageTable[vIdx] = physIdx | ETERNA_SHADOW_PAGE_ALLOCATED;
    EternaShadowPhysicalPageMeta meta = physMeta[physIdx];
    meta.ownerVirtualIdx = vIdx;
    meta.stillBoundFrame = eternaShadow.frameId;
    physMeta[physIdx] = meta;
}

// -----------------------------------------------------------------------------
// 2. Shift previous frame's sun page table cache into current clipmap origins
// -----------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void EternaShadowCacheShiftCS(uint3 dtid : SV_DispatchThreadID) {
    const uint vx = dtid.x;
    const uint vy = dtid.y;
    const uint level = dtid.z;
    if (vx >= ETERNA_SHADOW_PAGES_PER_AXIS || vy >= ETERNA_SHADOW_PAGES_PER_AXIS || level >= ETERNA_SHADOW_CLIPMAP_LEVELS) {
        return;
    }

    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
    StructuredBuffer<uint> prevPageTable = ResourceDescriptorHeap[prevPageTableSrvIndex];
    RWStructuredBuffer<uint> currPageTable = ResourceDescriptorHeap[currPageTableUavIndex];
    RWStructuredBuffer<EternaShadowPhysicalPageMeta> physMeta = ResourceDescriptorHeap[physMetaUavIndex];

    const uint vIdx = level * ETERNA_SHADOW_PAGES_PER_LEVEL + vy * ETERNA_SHADOW_PAGES_PER_AXIS + vx;
    if (eternaShadow.invalidateAll != 0u ||
        eternaShadow.sunFilterMode == ETERNA_SHADOW_FILTER_OFF ||
        level >= eternaShadow.activeClipmapLevels) {
        currPageTable[vIdx] = 0u;
        return;
    }

    const int oldVx = int(vx) + eternaShadow.clipmaps[level].deltaPageX;
    const int oldVy = int(vy) - eternaShadow.clipmaps[level].deltaPageY; // DX12 UV.y flips NDC.y
    if (oldVx < 0 || oldVy < 0 || oldVx >= int(ETERNA_SHADOW_PAGES_PER_AXIS) || oldVy >= int(ETERNA_SHADOW_PAGES_PER_AXIS)) {
        currPageTable[vIdx] = 0u;
        return;
    }

    const uint oldIdx = level * ETERNA_SHADOW_PAGES_PER_LEVEL + uint(oldVy) * ETERNA_SHADOW_PAGES_PER_AXIS + uint(oldVx);
    const uint prevEntry = prevPageTable[oldIdx];
    if ((prevEntry & ETERNA_SHADOW_PAGE_ALLOCATED) == 0u) {
        currPageTable[vIdx] = 0u;
        return;
    }

    const uint physIdx = prevEntry & ETERNA_SHADOW_PAGE_PHYS_MASK;
    if (physIdx >= min(eternaShadow.sunPhysPageBudget, ETERNA_SHADOW_SUN_MAX_PHYS_PAGES)) {
        currPageTable[vIdx] = 0u;
        return;
    }

    currPageTable[vIdx] = physIdx | ETERNA_SHADOW_PAGE_ALLOCATED;

    EternaShadowPhysicalPageMeta meta = physMeta[physIdx];
    meta.ownerVirtualIdx = vIdx;
    meta.stillBoundFrame = eternaShadow.frameId;
    physMeta[physIdx] = meta;
}

// -----------------------------------------------------------------------------
// 3. Mark visible sun shadow pages from resolved Reverse-Z depth (+ tier margin)
// -----------------------------------------------------------------------------
void MarkPageIfValid(RWStructuredBuffer<uint> pageTable, uint level, int px, int py) {
    if (px < 0 || py < 0 || px >= int(ETERNA_SHADOW_PAGES_PER_AXIS) || py >= int(ETERNA_SHADOW_PAGES_PER_AXIS)) {
        return;
    }
    const uint vIdx = level * ETERNA_SHADOW_PAGES_PER_LEVEL + uint(py) * ETERNA_SHADOW_PAGES_PER_AXIS + uint(px);
    if ((pageTable[vIdx] & ETERNA_SHADOW_PAGE_REQUESTED) != 0u) {
        return;
    }
    uint dummy;
    InterlockedOr(pageTable[vIdx], ETERNA_SHADOW_PAGE_REQUESTED, dummy);
}

void MarkClipmapPagesAtPos(RWStructuredBuffer<uint> currPageTable, uint level, float2 clipNdcXy, int margin) {
    const float2 uv = EternaShadowNdcToUv(clipNdcXy);
    const int2 vTexel = int2(clamp(uv, 0.0f, 0.9999f) * float(ETERNA_SHADOW_VIRTUAL_SIZE));
    const int2 vPage = vTexel >> ETERNA_SHADOW_PAGE_SIZE_SHIFT;
    const int2 localPx = vTexel & int(ETERNA_SHADOW_PAGE_SIZE - 1u);

    MarkPageIfValid(currPageTable, level, vPage.x, vPage.y);

    const int dx = (localPx.x < margin) ? -1 : ((localPx.x >= int(ETERNA_SHADOW_PAGE_SIZE) - margin) ? 1 : 0);
    const int dy = (localPx.y < margin) ? -1 : ((localPx.y >= int(ETERNA_SHADOW_PAGE_SIZE) - margin) ? 1 : 0);
    if (dx != 0) MarkPageIfValid(currPageTable, level, vPage.x + dx, vPage.y);
    if (dy != 0) MarkPageIfValid(currPageTable, level, vPage.x, vPage.y + dy);
    if (dx != 0 && dy != 0) MarkPageIfValid(currPageTable, level, vPage.x + dx, vPage.y + dy);
}

void MarkPixelPages(
    EternaShadowFrameConstants eternaShadow,
    SceneConstants scene,
    Texture2D<float> depthTex,
    uint2 px,
    out uint outPrimaryVIdx,
    out int2 outVPage,
    out int2 outLocalPx,
    out uint outLevel,
    out float3 outWorldPos,
    out float outBlendToNext,
    out bool outValid)
{
    outPrimaryVIdx = 0xFFFFFFFFu;
    outVPage = int2(0, 0);
    outLocalPx = int2(0, 0);
    outLevel = ETERNA_SHADOW_CLIPMAP_LEVELS;
    outWorldPos = float3(0.0f, 0.0f, 0.0f);
    outBlendToNext = 0.0f;
    outValid = false;

    if (px.x >= eternaShadow.screenWidth || px.y >= eternaShadow.screenHeight) {
        return;
    }

    const float depth = depthTex.Load(int3(int2(px), 0));
    if (depth <= 0.0f) {
        return;
    }

    const float2 uvScreen = (float2(px) + 0.5f) / float2(eternaShadow.screenWidth, eternaShadow.screenHeight);
    const float2 ndcScreen = float2(uvScreen.x * 2.0f - 1.0f, 1.0f - uvScreen.y * 2.0f);
    const float4 worldH = mul(float4(ndcScreen, depth, 1.0f), scene.invViewProj);
    outWorldPos = worldH.xyz / max(abs(worldH.w), 1e-6f);

    float3 clipNdc;
    float continuousTexel;
    outLevel = EternaShadowSelectClipmapLevelAndBlend(eternaShadow, outWorldPos, clipNdc, outBlendToNext, continuousTexel);
    if (outLevel < min(eternaShadow.activeClipmapLevels, ETERNA_SHADOW_CLIPMAP_LEVELS)) {
        const float2 uv = EternaShadowNdcToUv(clipNdc.xy);
        const int2 vTexel = int2(clamp(uv, 0.0f, 0.9999f) * float(ETERNA_SHADOW_VIRTUAL_SIZE));
        outVPage = vTexel >> ETERNA_SHADOW_PAGE_SIZE_SHIFT;
        outLocalPx = vTexel & int(ETERNA_SHADOW_PAGE_SIZE - 1u);
        outPrimaryVIdx = outLevel * ETERNA_SHADOW_PAGES_PER_LEVEL + uint(outVPage.y) * ETERNA_SHADOW_PAGES_PER_AXIS + uint(outVPage.x);
        outValid = true;
    }
}

void MarkSeamNeighbors(RWStructuredBuffer<uint> currPageTable, uint level, int2 vPage, int2 localPx, int margin) {
    const int dx = (localPx.x < margin) ? -1 : ((localPx.x >= int(ETERNA_SHADOW_PAGE_SIZE) - margin) ? 1 : 0);
    const int dy = (localPx.y < margin) ? -1 : ((localPx.y >= int(ETERNA_SHADOW_PAGE_SIZE) - margin) ? 1 : 0);
    if (dx != 0) MarkPageIfValid(currPageTable, level, vPage.x + dx, vPage.y);
    if (dy != 0) MarkPageIfValid(currPageTable, level, vPage.x, vPage.y + dy);
    if (dx != 0 && dy != 0) MarkPageIfValid(currPageTable, level, vPage.x + dx, vPage.y + dy);
}

[numthreads(8, 8, 1)]
void EternaShadowMarkPagesCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
    const uint activeLevels = min(eternaShadow.activeClipmapLevels, ETERNA_SHADOW_CLIPMAP_LEVELS);
    if (activeLevels == 0u || eternaShadow.sunFilterMode == ETERNA_SHADOW_FILTER_OFF) {
        return;
    }

    ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[sceneCbvIndex];
    Texture2D<float> depthTex = ResourceDescriptorHeap[depthSrvIndex];

    const uint2 basePx = dtid.xy * 2u;
    uint primary[4];
    int2 vPage[4];
    int2 localPx[4];
    uint level[4];
    float3 worldPos[4];
    float blendToNext[4];
    bool valid[4];

    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        const uint2 px = basePx + uint2(i & 1u, i >> 1u);
        MarkPixelPages(eternaShadow, scene, depthTex, px, primary[i], vPage[i], localPx[i], level[i], worldPos[i], blendToNext[i], valid[i]);
    }

    const bool anyValid = valid[0] || valid[1] || valid[2] || valid[3];
    if (WaveActiveAllTrue(!anyValid)) {
        return;
    }

    RWStructuredBuffer<uint> currPageTable = ResourceDescriptorHeap[currPageTableUavIndex];
    const int margin = int(max(1u, eternaShadow.sunPageMargin));

    const uint blockPrimary = valid[0] ? primary[0] : (valid[1] ? primary[1] : (valid[2] ? primary[2] : primary[3]));
    const bool allSameInBlock =
        (!valid[0] || primary[0] == blockPrimary) &&
        (!valid[1] || primary[1] == blockPrimary) &&
        (!valid[2] || primary[2] == blockPrimary) &&
        (!valid[3] || primary[3] == blockPrimary);

    if (WaveActiveAllTrue(anyValid && allSameInBlock) && WaveActiveAllEqual(blockPrimary)) {
        if (WaveIsFirstLane()) {
            if ((currPageTable[blockPrimary] & ETERNA_SHADOW_PAGE_REQUESTED) == 0u) {
                uint dummy;
                InterlockedOr(currPageTable[blockPrimary], ETERNA_SHADOW_PAGE_REQUESTED, dummy);
            }
        }
    } else {
        [unroll]
        for (uint i = 0u; i < 4u; ++i) {
            if (!valid[i]) {
                continue;
            }
            bool dup = false;
            [unroll]
            for (uint j = 0u; j < i; ++j) {
                if (valid[j] && primary[j] == primary[i]) {
                    dup = true;
                }
            }
            if (!dup && (currPageTable[primary[i]] & ETERNA_SHADOW_PAGE_REQUESTED) == 0u) {
                uint dummy;
                InterlockedOr(currPageTable[primary[i]], ETERNA_SHADOW_PAGE_REQUESTED, dummy);
            }
        }
    }

    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        if (!valid[i]) {
            continue;
        }
        MarkSeamNeighbors(currPageTable, level[i], vPage[i], localPx[i], margin);
        if (blendToNext[i] > 0.001f && level[i] + 1u < activeLevels) {
            const float4 nextClip = mul(float4(worldPos[i], 1.0f), eternaShadow.clipmaps[level[i] + 1u].viewProj);
            MarkClipmapPagesAtPos(currPageTable, level[i] + 1u, nextClip.xy, margin);
        }
    }
}

// -----------------------------------------------------------------------------
// 3b. Mark visible local light shadow pages from resolved depth + 3D cluster masks
//     Uses 2x2 quad coalescing when localMarkStridePx == 1 so thin lamps/rails never miss pages.
// -----------------------------------------------------------------------------
void MarkLocalPageIfValid(RWStructuredBuffer<uint> pageTable, uint ptBase, int pagesPerAxis, int px, int py, uint reqBits) {
    if (px < 0 || py < 0 || px >= pagesPerAxis || py >= pagesPerAxis) {
        return;
    }
    const uint vIdx = ptBase + uint(py) * uint(pagesPerAxis) + uint(px);
    if (vIdx >= ETERNA_SHADOW_TOTAL_VIRTUAL_PAGES || (pageTable[vIdx] & reqBits) == reqBits) {
        return;
    }
    uint dummy;
    InterlockedOr(pageTable[vIdx], reqBits, dummy);
}

void MarkLocalPageCoalesced(RWStructuredBuffer<uint> currPageTable, uint vIdx, uint reqBits) {
    if (vIdx >= ETERNA_SHADOW_TOTAL_VIRTUAL_PAGES) {
        return;
    }
    if (WaveActiveAllEqual(vIdx) && WaveActiveAllEqual(reqBits)) {
        if (WaveIsFirstLane() && (currPageTable[vIdx] & reqBits) != reqBits) {
            uint dummy;
            InterlockedOr(currPageTable[vIdx], reqBits, dummy);
        }
        return;
    }
    if ((currPageTable[vIdx] & reqBits) != reqBits) {
        uint dummy;
        InterlockedOr(currPageTable[vIdx], reqBits, dummy);
    }
}

void MarkLocalViewAtWorldPos(
    RWStructuredBuffer<uint> currPageTable,
    EternaLocalShadowView view,
    float3 worldPos,
    int margin,
    uint priorityPass)
{
    if ((view.flags & ETERNA_SHADOW_LOCAL_VIEW_ACTIVE) == 0u) {
        return;
    }
    const uint reqBits = ((view.flags & ETERNA_SHADOW_LOCAL_VIEW_HIGH_PRIORITY) != 0u)
        ? (ETERNA_SHADOW_PAGE_REQUESTED | ETERNA_SHADOW_PAGE_HIGH_PRIO)
        : ETERNA_SHADOW_PAGE_REQUESTED;
    const float4 clipPos = mul(float4(worldPos, 1.0f), view.viewProj);
    if (clipPos.w <= 1e-5f) {
        return;
    }
    const float3 ndc = clipPos.xyz / clipPos.w;
    if (max(abs(ndc.x), abs(ndc.y)) > 0.999f || ndc.z <= 0.0f || ndc.z >= 1.0f) {
        return;
    }
    const int viewVirtualSize = int(max(128u, view.virtualSize));
    const int pagesPerAxis = int(EternaShadowLocalPagesPerAxis(view));
    const uint ptBase = ETERNA_SHADOW_LOCAL_PAGE_OFFSET + EternaShadowLocalPageTableOffset(view);
    const float2 uv = EternaShadowNdcToUv(ndc.xy);
    const int2 vTexel = int2(clamp(uv, 0.0f, 0.9999f) * float(viewVirtualSize));
    const int2 vPage = vTexel >> ETERNA_SHADOW_PAGE_SIZE_SHIFT;
    const int2 localPx = vTexel & int(ETERNA_SHADOW_PAGE_SIZE - 1u);

    const uint primaryVIdx = ptBase + uint(vPage.y) * uint(pagesPerAxis) + uint(vPage.x);
    if (priorityPass != 0u) {
        MarkLocalPageCoalesced(currPageTable, primaryVIdx, reqBits);
    } else if (primaryVIdx < ETERNA_SHADOW_TOTAL_VIRTUAL_PAGES && (currPageTable[primaryVIdx] & reqBits) != reqBits) {
        uint dummy;
        InterlockedOr(currPageTable[primaryVIdx], reqBits, dummy);
    }

    if (pagesPerAxis > 1) {
        const int dx = (localPx.x < margin) ? -1 : ((localPx.x >= int(ETERNA_SHADOW_PAGE_SIZE) - margin) ? 1 : 0);
        const int dy = (localPx.y < margin) ? -1 : ((localPx.y >= int(ETERNA_SHADOW_PAGE_SIZE) - margin) ? 1 : 0);
        if (dx != 0) MarkLocalPageIfValid(currPageTable, ptBase, pagesPerAxis, vPage.x + dx, vPage.y, reqBits);
        if (dy != 0) MarkLocalPageIfValid(currPageTable, ptBase, pagesPerAxis, vPage.x, vPage.y + dy, reqBits);
        if (dx != 0 && dy != 0) MarkLocalPageIfValid(currPageTable, ptBase, pagesPerAxis, vPage.x + dx, vPage.y + dy, reqBits);
    }
}

void MarkLocalPagesForWorldPos(
    EternaShadowFrameConstants eternaShadow,
    SceneConstants scene,
    StructuredBuffer<LocalLight> lights,
    StructuredBuffer<EternaLocalShadowView> localViews,
    StructuredBuffer<uint4> clusterMasks,
    RWStructuredBuffer<uint> currPageTable,
    uint2 px,
    float3 worldPos,
    int margin)
{
    uint2 tileCoord;
    uint sliceIdx;
    const uint clusterIdx = ComputeLocalLightClusterIndex(scene, float2(px), worldPos, tileCoord, sliceIdx);
    if (clusterIdx == 0xFFFFFFFFu) {
        return;
    }

    const uint activeCluster = WaveActiveAllEqual(clusterIdx) ? WaveReadLaneFirst(clusterIdx) : clusterIdx;
    const uint4 m0 = clusterMasks[activeCluster * LOCAL_LIGHT_MASK_UINT4S + 0u];
    const uint4 m1 = clusterMasks[activeCluster * LOCAL_LIGHT_MASK_UINT4S + 1u];
    if (((m0.x | m0.y | m0.z | m0.w) | (m1.x | m1.y | m1.z | m1.w)) == 0u) {
        return;
    }

    const uint maxWords = (min(scene.localLightCount, LOCAL_LIGHT_MAX_LIGHTS) + 31u) >> 5u;

    [loop]
    for (uint w = 0u; w < maxWords; ++w) {
        uint mask = (w < 4u)
            ? ((w == 0u) ? m0.x : ((w == 1u) ? m0.y : ((w == 2u) ? m0.z : m0.w)))
            : ((w == 4u) ? m1.x : ((w == 5u) ? m1.y : ((w == 6u) ? m1.z : m1.w)));
        while (mask != 0u) {
            const uint bit = firstbitlow(mask);
            mask &= (mask - 1u);
            const uint lightIdx = (w << 5u) + bit;
            const LocalLight light = lights[lightIdx];
            if ((light.typeAndFlags & LOCAL_LIGHT_FLAG_CAST_SHADOWS) == 0u ||
                light.shadowViewOffset == 0xFFFFFFFFu ||
                light.shadowStrength <= 0.001f) {
                continue;
            }
            const float3 toWorld = worldPos - light.position;
            if (dot(toWorld, toWorld) > light.range * light.range) {
                continue;
            }
            const uint lType = light.typeAndFlags & LOCAL_LIGHT_TYPE_MASK;
            uint viewIdx = light.shadowViewOffset;
            if (lType == LOCAL_LIGHT_TYPE_POINT) {
                const uint face = SelectPointCubeFace(toWorld);
                viewIdx += face;
                if (viewIdx < eternaShadow.activeLocalViewCount && viewIdx < ETERNA_SHADOW_MAX_LOCAL_VIEWS) {
                    const EternaLocalShadowView view = localViews[viewIdx];
                    MarkLocalViewAtWorldPos(currPageTable, view, worldPos, margin, 1u);
                    // Also mark adjacent cube face(s) when near a 45-degree edge so biased samples never hit a missing page!
                    const float ax = abs(toWorld.x);
                    const float ay = abs(toWorld.y);
                    const float az = abs(toWorld.z);
                    const float major = max(ax, max(ay, az));
                    if (major > 1e-4f) {
                        const float edgeThresh = major * 0.95f;
                        if (face > 1u && ax >= edgeThresh) {
                            const uint nf = light.shadowViewOffset + ((toWorld.x >= 0.0f) ? 0u : 1u);
                            if (nf < eternaShadow.activeLocalViewCount && nf < ETERNA_SHADOW_MAX_LOCAL_VIEWS) {
                                MarkLocalViewAtWorldPos(currPageTable, localViews[nf], worldPos, margin, 0u);
                            }
                        }
                        if ((face < 2u || face > 3u) && ay >= edgeThresh) {
                            const uint nf = light.shadowViewOffset + ((toWorld.y >= 0.0f) ? 2u : 3u);
                            if (nf < eternaShadow.activeLocalViewCount && nf < ETERNA_SHADOW_MAX_LOCAL_VIEWS) {
                                MarkLocalViewAtWorldPos(currPageTable, localViews[nf], worldPos, margin, 0u);
                            }
                        }
                        if (face < 4u && az >= edgeThresh) {
                            const uint nf = light.shadowViewOffset + ((toWorld.z >= 0.0f) ? 4u : 5u);
                            if (nf < eternaShadow.activeLocalViewCount && nf < ETERNA_SHADOW_MAX_LOCAL_VIEWS) {
                                MarkLocalViewAtWorldPos(currPageTable, localViews[nf], worldPos, margin, 0u);
                            }
                        }
                    }
                }
            } else {
                if (viewIdx < eternaShadow.activeLocalViewCount && viewIdx < ETERNA_SHADOW_MAX_LOCAL_VIEWS) {
                    MarkLocalViewAtWorldPos(currPageTable, localViews[viewIdx], worldPos, margin, 1u);
                }
            }
        }
    }
}

[numthreads(8, 8, 1)]
void EternaShadowMarkLocalPagesCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
    if (eternaShadow.activeLocalViewCount == 0u ||
        eternaShadow.localFilterMode == ETERNA_SHADOW_FILTER_OFF ||
        eternaShadow.localShadowViewsSrvIndex == 0xFFFFFFFFu) {
        return;
    }
    ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[sceneCbvIndex];
    if ((scene.localLightFlags & LOCAL_LIGHTS_SCENE_SHADOWS_ENABLED) == 0u ||
        scene.localLightCount == 0u ||
        scene.localLightsSrvIndex == 0xFFFFFFFFu ||
        scene.clusterLightMasksSrvIndex == 0xFFFFFFFFu) {
        return;
    }

    Texture2D<float> depthTex = ResourceDescriptorHeap[depthSrvIndex];
    StructuredBuffer<uint4> clusterMasks = ResourceDescriptorHeap[scene.clusterLightMasksSrvIndex];
    StructuredBuffer<LocalLight> lights = ResourceDescriptorHeap[scene.localLightsSrvIndex];
    StructuredBuffer<EternaLocalShadowView> localViews = ResourceDescriptorHeap[eternaShadow.localShadowViewsSrvIndex];
    RWStructuredBuffer<uint> currPageTable = ResourceDescriptorHeap[currPageTableUavIndex];
    const int margin = int(max(1u, eternaShadow.localPageMargin));
    const float2 invScreen = 1.0f / float2(eternaShadow.screenWidth, eternaShadow.screenHeight);

    const uint stride = max(1u, eternaShadow.localMarkStridePx);
    if (stride == 1u) {
        // 2x2 quad coalescing: tests all 4 pixels for thin geometry, skipping identical depths inside flat surfaces!
        const uint2 basePx = dtid.xy * 2u;
        float depths[4];
        bool valid[4];
        [unroll]
        for (uint i = 0u; i < 4u; ++i) {
            const uint2 px = basePx + uint2(i & 1u, i >> 1u);
            valid[i] = (px.x < eternaShadow.screenWidth && px.y < eternaShadow.screenHeight);
            depths[i] = valid[i] ? depthTex.Load(int3(int2(px), 0)) : 0.0f;
            valid[i] = valid[i] && (depths[i] > 0.0f);
        }
        if (WaveActiveAllTrue(!(valid[0] || valid[1] || valid[2] || valid[3]))) {
            return;
        }
        // Always mark pixel 0 (if valid), and only mark pixels 1..3 if depth differs meaningfully from pixel 0.
        [unroll]
        for (uint i = 0u; i < 4u; ++i) {
            if (!valid[i]) {
                continue;
            }
            if (i > 0u && valid[0] && abs(depths[i] - depths[0]) <= max(depths[0] * 0.02f, 1e-4f)) {
                continue;
            }
            const uint2 px = basePx + uint2(i & 1u, i >> 1u);
            const float2 uvScreen = (float2(px) + 0.5f) * invScreen;
            const float2 ndcScreen = float2(uvScreen.x * 2.0f - 1.0f, 1.0f - uvScreen.y * 2.0f);
            const float4 worldH = mul(float4(ndcScreen, depths[i], 1.0f), scene.invViewProj);
            const float3 worldPos = worldH.xyz / max(abs(worldH.w), 1e-6f);
            MarkLocalPagesForWorldPos(eternaShadow, scene, lights, localViews, clusterMasks, currPageTable, px, worldPos, margin);
        }
        return;
    }

    const uint2 px = dtid.xy * stride + uint2(stride >> 1u, stride >> 1u);
    bool active = (px.x < eternaShadow.screenWidth && px.y < eternaShadow.screenHeight);
    float depth = active ? depthTex.Load(int3(int2(px), 0)) : 0.0f;
    active = active && (depth > 0.0f);
    if (WaveActiveAllTrue(!active) || !active) {
        return;
    }

    const float2 uvScreen = (float2(px) + 0.5f) * invScreen;
    const float2 ndcScreen = float2(uvScreen.x * 2.0f - 1.0f, 1.0f - uvScreen.y * 2.0f);
    const float4 worldH = mul(float4(ndcScreen, depth, 1.0f), scene.invViewProj);
    const float3 worldPos = worldH.xyz / max(abs(worldH.w), 1e-6f);
    MarkLocalPagesForWorldPos(eternaShadow, scene, lights, localViews, clusterMasks, currPageTable, px, worldPos, margin);
}

// -----------------------------------------------------------------------------
// 4. Partition physical pages into INDEPENDENT sun & local free/evict lists
// -----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void EternaShadowBuildFreeListCS(uint3 dtid : SV_DispatchThreadID) {
    const uint physIdx = dtid.x;
    if (physIdx >= ETERNA_SHADOW_MAX_PHYSICAL_PAGES) {
        return;
    }

    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
    RWStructuredBuffer<uint> currPageTable = ResourceDescriptorHeap[currPageTableUavIndex];
    RWStructuredBuffer<EternaShadowPhysicalPageMeta> physMeta = ResourceDescriptorHeap[physMetaUavIndex];
    RWStructuredBuffer<uint> freeList = ResourceDescriptorHeap[freeListUavIndex];
    RWStructuredBuffer<uint> evictList = ResourceDescriptorHeap[evictListUavIndex];
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];

    const bool isLocalPool = (physIdx >= ETERNA_SHADOW_LOCAL_PHYS_PAGE_OFFSET);
    if (!isLocalPool) {
        const uint sunBudget = min(eternaShadow.sunPhysPageBudget, ETERNA_SHADOW_SUN_MAX_PHYS_PAGES);
        if (physIdx >= sunBudget || eternaShadow.sunFilterMode == ETERNA_SHADOW_FILTER_OFF) {
            return;
        }
        EternaShadowPhysicalPageMeta meta = physMeta[physIdx];
        if (eternaShadow.invalidateAll != 0u ||
            meta.stillBoundFrame != eternaShadow.frameId ||
            meta.ownerVirtualIdx >= ETERNA_SHADOW_SUN_VIRTUAL_PAGES) {
            uint idx;
            InterlockedAdd(counters[ETERNA_SHADOW_CTR_FREE_COUNT], 1u, idx);
            freeList[idx] = physIdx;
            return;
        }
        const uint ownerEntry = currPageTable[meta.ownerVirtualIdx];
        if ((ownerEntry & ETERNA_SHADOW_PAGE_REQUESTED) != 0u) {
            meta.lastUsedFrame = eternaShadow.frameId;
            physMeta[physIdx] = meta;
        } else {
            const uint age = eternaShadow.frameId - meta.lastUsedFrame;
            if (age >= 60u) {
                uint idx;
                InterlockedAdd(counters[ETERNA_SHADOW_CTR_EVICT_COUNT], 1u, idx);
                evictList[idx] = physIdx;
            } else {
                uint rIdx;
                InterlockedAdd(counters[ETERNA_SHADOW_CTR_RECENT_EVICT_COUNT], 1u, rIdx);
                evictList[sunBudget - 1u - rIdx] = physIdx;
            }
        }
    } else {
        const uint localSlot = physIdx - ETERNA_SHADOW_LOCAL_PHYS_PAGE_OFFSET;
        const uint localBudget = min(eternaShadow.localPhysPageBudget, ETERNA_SHADOW_LOCAL_MAX_PHYS_PAGES);
        if (localSlot >= localBudget || eternaShadow.localFilterMode == ETERNA_SHADOW_FILTER_OFF) {
            return;
        }
        EternaShadowPhysicalPageMeta meta = physMeta[physIdx];
        if (eternaShadow.localInvalidateAll != 0u ||
            meta.stillBoundFrame != eternaShadow.frameId ||
            meta.ownerVirtualIdx < ETERNA_SHADOW_LOCAL_PAGE_OFFSET ||
            meta.ownerVirtualIdx >= ETERNA_SHADOW_TOTAL_VIRTUAL_PAGES) {
            uint idx;
            InterlockedAdd(counters[ETERNA_SHADOW_CTR_LOCAL_FREE_COUNT], 1u, idx);
            freeList[ETERNA_SHADOW_LOCAL_PHYS_PAGE_OFFSET + idx] = physIdx;
            return;
        }
        const uint ownerEntry = currPageTable[meta.ownerVirtualIdx];
        if ((ownerEntry & ETERNA_SHADOW_PAGE_REQUESTED) != 0u) {
            meta.lastUsedFrame = eternaShadow.frameId;
            physMeta[physIdx] = meta;
        } else {
            const uint age = eternaShadow.frameId - meta.lastUsedFrame;
            if (age >= 60u) {
                uint idx;
                InterlockedAdd(counters[ETERNA_SHADOW_CTR_LOCAL_EVICT_COUNT], 1u, idx);
                evictList[ETERNA_SHADOW_LOCAL_PHYS_PAGE_OFFSET + idx] = physIdx;
            } else {
                uint rIdx;
                InterlockedAdd(counters[ETERNA_SHADOW_CTR_LOCAL_RECENT_EVICT_COUNT], 1u, rIdx);
                evictList[ETERNA_SHADOW_LOCAL_PHYS_PAGE_OFFSET + localBudget - 1u - rIdx] = physIdx;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Assign physical pages strictly from each domain's dedicated pool partition
//    reserved1 == 0: Sun + high-priority local (128px base / 1024px hero / dynamic)
//    reserved1 == 1: Remaining local (256px / 512px) — dispatched over [0 .. LOCAL_VIRTUAL_PAGES)
// -----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void EternaShadowAssignPagesCS(uint3 dtid : SV_DispatchThreadID) {
    const uint isPass1 = (reserved1 != 0u) ? 1u : 0u;
    const uint vIdx = isPass1 ? (ETERNA_SHADOW_LOCAL_PAGE_OFFSET + dtid.x) : dtid.x;
    if (vIdx >= ETERNA_SHADOW_TOTAL_VIRTUAL_PAGES) {
        return;
    }

    const bool isLocal = (vIdx >= ETERNA_SHADOW_LOCAL_PAGE_OFFSET);
    if (!isLocal && (reserved0 & 1u) == 0u) {
        return;
    }
    if (isLocal && (reserved0 & 2u) == 0u) {
        return;
    }

    RWStructuredBuffer<uint> currPageTable = ResourceDescriptorHeap[currPageTableUavIndex];
    const uint entry = currPageTable[vIdx];
    if ((entry & ETERNA_SHADOW_PAGE_REQUESTED) == 0u) {
        return;
    }

    // Priority filter for local pages (sun always runs in pass 0):
    // Pass 0 claims single-page (128px) base shadows, 1024px hero views, and dynamic lights
    // (tagged with ETERNA_SHADOW_PAGE_HIGH_PRIO during MarkLocalPagesCS); pass 1 claims remaining 256/512 pages.
    if (isLocal) {
        // Deferring already-allocated pages to pass 0 ensures cached hits are always counted once.
        if (isPass1 != 0u && (entry & ETERNA_SHADOW_PAGE_ALLOCATED) != 0u) {
            return;
        }
        const bool isHighPrio = (entry & ETERNA_SHADOW_PAGE_HIGH_PRIO) != 0u;
        if (isPass1 == 0u && (entry & ETERNA_SHADOW_PAGE_ALLOCATED) == 0u && !isHighPrio) {
            return;
        }
        if (isPass1 != 0u && isHighPrio) {
            return;
        }
    }

    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
    uint dummy;
    if (isLocal) {
        InterlockedAdd(counters[ETERNA_SHADOW_CTR_LOCAL_REQ_PAGES], 1u, dummy);
    } else {
        InterlockedAdd(counters[ETERNA_SHADOW_CTR_REQUESTED_PAGES], 1u, dummy);
    }

    if ((entry & ETERNA_SHADOW_PAGE_ALLOCATED) != 0u) {
        InterlockedAdd(counters[isLocal ? ETERNA_SHADOW_CTR_LOCAL_CACHED_HITS : ETERNA_SHADOW_CTR_CACHED_HITS], 1u, dummy);
        return;
    }

    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
    const uint freeCtr = isLocal ? ETERNA_SHADOW_CTR_LOCAL_FREE_COUNT : ETERNA_SHADOW_CTR_FREE_COUNT;
    const uint evictCtr = isLocal ? ETERNA_SHADOW_CTR_LOCAL_EVICT_COUNT : ETERNA_SHADOW_CTR_EVICT_COUNT;
    const uint recentEvictCtr = isLocal ? ETERNA_SHADOW_CTR_LOCAL_RECENT_EVICT_COUNT : ETERNA_SHADOW_CTR_RECENT_EVICT_COUNT;
    const uint cursorCtr = isLocal ? ETERNA_SHADOW_CTR_LOCAL_ALLOC_CURSOR : ETERNA_SHADOW_CTR_ALLOC_CURSOR;
    const uint listOffset = isLocal ? ETERNA_SHADOW_LOCAL_PHYS_PAGE_OFFSET : 0u;
    const uint budget = isLocal
        ? min(eternaShadow.localPhysPageBudget, ETERNA_SHADOW_LOCAL_MAX_PHYS_PAGES)
        : min(eternaShadow.sunPhysPageBudget, ETERNA_SHADOW_SUN_MAX_PHYS_PAGES);

    const uint freeCount = counters[freeCtr];
    const uint staleEvictCount = counters[evictCtr];
    const uint recentEvictCount = counters[recentEvictCtr];
    uint cursor;
    InterlockedAdd(counters[cursorCtr], 1u, cursor);

    uint physIdx = 0xFFFFFFFFu;
    if (cursor < freeCount) {
        RWStructuredBuffer<uint> freeList = ResourceDescriptorHeap[freeListUavIndex];
        physIdx = freeList[listOffset + cursor];
    } else {
        const uint evictCursor = cursor - freeCount;
        if (evictCursor < staleEvictCount) {
            RWStructuredBuffer<uint> evictList = ResourceDescriptorHeap[evictListUavIndex];
            RWStructuredBuffer<EternaShadowPhysicalPageMeta> physMeta = ResourceDescriptorHeap[physMetaUavIndex];
            physIdx = evictList[listOffset + evictCursor];
            const uint oldOwner = physMeta[physIdx].ownerVirtualIdx;
            if (oldOwner < ETERNA_SHADOW_TOTAL_VIRTUAL_PAGES) {
                currPageTable[oldOwner] = 0u;
            }
        } else {
            const uint recentCursor = evictCursor - staleEvictCount;
            if (recentCursor < recentEvictCount) {
                RWStructuredBuffer<uint> evictList = ResourceDescriptorHeap[evictListUavIndex];
                RWStructuredBuffer<EternaShadowPhysicalPageMeta> physMeta = ResourceDescriptorHeap[physMetaUavIndex];
                physIdx = evictList[listOffset + budget - 1u - recentCursor];
                const uint oldOwner = physMeta[physIdx].ownerVirtualIdx;
                if (oldOwner < ETERNA_SHADOW_TOTAL_VIRTUAL_PAGES) {
                    currPageTable[oldOwner] = 0u;
                }
            }
        }
    }

    if (physIdx == 0xFFFFFFFFu) {
        if (isLocal) {
            InterlockedAdd(counters[ETERNA_SHADOW_CTR_LOCAL_ALLOC_FAILS], 1u, dummy);
        }
        return;
    }

    RWStructuredBuffer<EternaShadowPhysicalPageMeta> physMeta = ResourceDescriptorHeap[physMetaUavIndex];
    RWStructuredBuffer<uint> dirtyPages = ResourceDescriptorHeap[dirtyPagesUavIndex];

    currPageTable[vIdx] = physIdx | ETERNA_SHADOW_PAGE_ALLOCATED | ETERNA_SHADOW_PAGE_REQUESTED | ETERNA_SHADOW_PAGE_DIRTY;

    EternaShadowPhysicalPageMeta meta;
    meta.ownerVirtualIdx = vIdx;
    meta.stillBoundFrame = eternaShadow.frameId;
    meta.lastUsedFrame = eternaShadow.frameId;
    meta.pad = 0u;
    physMeta[physIdx] = meta;

    uint dirtyIdx;
    InterlockedAdd(counters[ETERNA_SHADOW_CTR_DIRTY_PAGES], 1u, dirtyIdx);
    if (isLocal) {
        InterlockedAdd(counters[ETERNA_SHADOW_CTR_LOCAL_DIRTY_PAGES], 1u, dummy);
    } else {
        InterlockedAdd(counters[ETERNA_SHADOW_CTR_SUN_DIRTY_PAGES], 1u, dummy);
    }
    if (dirtyIdx < ETERNA_SHADOW_MAX_PHYSICAL_PAGES) {
        dirtyPages[dirtyIdx] = physIdx;
    }
}

// -----------------------------------------------------------------------------
// 6. Build indirect Dispatch args for clearing dirty physical pages
// -----------------------------------------------------------------------------
[numthreads(1, 1, 1)]
void EternaShadowBuildClearIndirectCS() {
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
    RWStructuredBuffer<uint> args = ResourceDescriptorHeap[indirectArgsUavIndex];
    const uint dirtyCount = min(counters[ETERNA_SHADOW_CTR_DIRTY_PAGES], ETERNA_SHADOW_MAX_PHYSICAL_PAGES);
    args[0] = (dirtyCount > 0u) ? 16u : 0u;
    args[1] = (dirtyCount > 0u) ? 16u : 0u;
    args[2] = dirtyCount;
}

// -----------------------------------------------------------------------------
// 7. Clear newly dirty 128x128 physical pages to Reverse-Z 0.0f
// -----------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void EternaShadowClearDirtyPagesCS(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID) {
    RWStructuredBuffer<uint> dirtyPages = ResourceDescriptorHeap[dirtyPagesUavIndex];
    RWTexture2D<uint> physPool = ResourceDescriptorHeap[physicalPoolUavIndex];
    const uint physIdx = dirtyPages[gid.z];
    const uint2 physOrigin = EternaShadowPhysOrigin(physIdx);
    physPool[physOrigin + dtid.xy] = 0u;
}

// -----------------------------------------------------------------------------
// 8b. Build 64-bit dirty page mask per local shadow view + compact dirty view list
//     + local instance-cull indirect args (reserved0 = localDirtyViewIndicesUavIndex)
// -----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void EternaShadowBuildLocalDirtyMaskCS(uint3 dtid : SV_DispatchThreadID) {
    const uint viewIdx = dtid.x;
    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
    RWStructuredBuffer<uint> currPageTable = ResourceDescriptorHeap[currPageTableUavIndex];
    RWStructuredBuffer<uint2> localDirtyMasks = ResourceDescriptorHeap[dirtyRowMasksUavIndex];
    RWStructuredBuffer<uint> localViewDirtyFlags = ResourceDescriptorHeap[levelDirtyFlagsUavIndex];
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];

    if (viewIdx < eternaShadow.activeLocalViewCount && viewIdx < ETERNA_SHADOW_MAX_LOCAL_VIEWS) {
        uint lo = 0u;
        uint hi = 0u;
        StructuredBuffer<EternaLocalShadowView> localViews = ResourceDescriptorHeap[eternaShadow.localShadowViewsSrvIndex];
        const EternaLocalShadowView view = localViews[viewIdx];
        const uint pagesPerAxis = EternaShadowLocalPagesPerAxis(view);
        const uint base = ETERNA_SHADOW_LOCAL_PAGE_OFFSET + EternaShadowLocalPageTableOffset(view);
        for (uint py = 0u; py < pagesPerAxis; ++py) {
            for (uint px = 0u; px < pagesPerAxis; ++px) {
                const uint vIdx = base + py * pagesPerAxis + px;
                if (vIdx < ETERNA_SHADOW_TOTAL_VIRTUAL_PAGES && (currPageTable[vIdx] & ETERNA_SHADOW_PAGE_DIRTY) != 0u) {
                    const uint bitIdx = py * 8u + px;
                    if (bitIdx < 32u) {
                        lo |= (1u << bitIdx);
                    } else {
                        hi |= (1u << (bitIdx - 32u));
                    }
                }
            }
        }
        const bool isDirty = ((lo | hi) != 0u);
        localDirtyMasks[viewIdx] = uint2(lo, hi);
        localViewDirtyFlags[viewIdx] = isDirty ? 1u : 0u;
        if (isDirty) {
            const uint cnt = WaveActiveCountBits(true);
            uint waveBase = 0u;
            if (WaveIsFirstLane()) {
                InterlockedAdd(counters[ETERNA_SHADOW_CTR_LOCAL_DIRTY_VIEWS], cnt, waveBase);
            }
            const uint slot = WaveReadLaneFirst(waveBase) + WavePrefixCountBits(true);
            if (slot < ETERNA_SHADOW_MAX_LOCAL_VIEWS) {
                RWStructuredBuffer<uint> dirtyViewIndices = ResourceDescriptorHeap[reserved0];
                dirtyViewIndices[slot] = viewIdx;
            }
        }
    }

    if (viewIdx == 0u) {
        RWStructuredBuffer<uint> args = ResourceDescriptorHeap[indirectArgsUavIndex];
        const uint localDirty = counters[ETERNA_SHADOW_CTR_LOCAL_DIRTY_PAGES];
        const bool active = (localDirty > 0u && eternaShadow.activeLocalViewCount > 0u && eternaShadow.localFilterMode != ETERNA_SHADOW_FILTER_OFF);
        args[36] = active ? ((eternaShadow.instanceCount + 63u) / 64u) : 0u;
        args[37] = active ? 1u : 0u;
        args[38] = active ? 1u : 0u;
    }
}

// -----------------------------------------------------------------------------
// 8. Build compact dirty-page bitmask per sun row/level for GPU culling
// -----------------------------------------------------------------------------
[numthreads(32, 12, 1)]
void EternaShadowBuildDirtyMaskCS(uint3 gtid : SV_GroupThreadID) {
    const uint vy = gtid.x;
    const uint level = gtid.y;

    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
    RWStructuredBuffer<uint> currPageTable = ResourceDescriptorHeap[currPageTableUavIndex];
    RWStructuredBuffer<uint> dirtyRowMasks = ResourceDescriptorHeap[dirtyRowMasksUavIndex];
    RWStructuredBuffer<uint> levelDirtyFlags = ResourceDescriptorHeap[levelDirtyFlagsUavIndex];

    uint mask = 0u;
    if (level < eternaShadow.activeClipmapLevels) {
        const uint base = level * ETERNA_SHADOW_PAGES_PER_LEVEL + vy * ETERNA_SHADOW_PAGES_PER_AXIS;
        for (uint vx = 0u; vx < ETERNA_SHADOW_PAGES_PER_AXIS; ++vx) {
            if ((currPageTable[base + vx] & ETERNA_SHADOW_PAGE_DIRTY) != 0u) {
                mask |= (1u << vx);
            }
        }
    }
    dirtyRowMasks[level * ETERNA_SHADOW_PAGES_PER_AXIS + vy] = mask;
    if (mask != 0u) {
        uint dummy;
        InterlockedOr(levelDirtyFlags[level], 1u, dummy);
    }

    if (vy == 0u && level == 0u) {
        RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
        RWStructuredBuffer<uint> args = ResourceDescriptorHeap[indirectArgsUavIndex];
        const uint sunDirty = counters[ETERNA_SHADOW_CTR_SUN_DIRTY_PAGES];
        const bool sunActive = (sunDirty > 0u && eternaShadow.activeClipmapLevels > 0u && eternaShadow.sunFilterMode != ETERNA_SHADOW_FILTER_OFF);
        args[18] = sunActive ? ((eternaShadow.instanceCount + 63u) / 64u) : 0u;
        args[19] = sunActive ? 1u : 0u;
        args[20] = sunActive ? 1u : 0u;
    }
}
