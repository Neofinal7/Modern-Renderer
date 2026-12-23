#include "eterna_shadow_common.hlsli"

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
    uint reserved0;
    uint reserved1;
};

// -----------------------------------------------------------------------------
// 1. Clear EternaShadow counters
// -----------------------------------------------------------------------------
[numthreads(16, 1, 1)]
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
// 2. Shift previous frame's page table cache into current clipmap origins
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
    if (eternaShadow.invalidateAll != 0u) {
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
    currPageTable[vIdx] = physIdx | ETERNA_SHADOW_PAGE_ALLOCATED;

    EternaShadowPhysicalPageMeta meta = physMeta[physIdx];
    meta.ownerVirtualIdx = vIdx;
    meta.stillBoundFrame = eternaShadow.frameId;
    physMeta[physIdx] = meta;
}

// -----------------------------------------------------------------------------
// 3. Mark visible EternaShadow pages from resolved Reverse-Z depth buffer (+ seam margin)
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

void MarkClipmapPagesAtPos(RWStructuredBuffer<uint> currPageTable, uint level, float2 clipNdcXy) {
    const float2 uv = EternaShadowNdcToUv(clipNdcXy);
    const int2 vTexel = int2(clamp(uv, 0.0f, 0.9999f) * float(ETERNA_SHADOW_VIRTUAL_SIZE));
    const int2 vPage = vTexel >> ETERNA_SHADOW_PAGE_SIZE_SHIFT;
    const int2 localPx = vTexel & int(ETERNA_SHADOW_PAGE_SIZE - 1u);

    MarkPageIfValid(currPageTable, level, vPage.x, vPage.y);

    // Ensure PCF / blocker-search footprint neighbors across page seams are resident
    const int margin = 16;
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
    if (outLevel < ETERNA_SHADOW_CLIPMAP_LEVELS) {
        const float2 uv = EternaShadowNdcToUv(clipNdc.xy);
        const int2 vTexel = int2(clamp(uv, 0.0f, 0.9999f) * float(ETERNA_SHADOW_VIRTUAL_SIZE));
        outVPage = vTexel >> ETERNA_SHADOW_PAGE_SIZE_SHIFT;
        outLocalPx = vTexel & int(ETERNA_SHADOW_PAGE_SIZE - 1u);
        outPrimaryVIdx = outLevel * ETERNA_SHADOW_PAGES_PER_LEVEL + uint(outVPage.y) * ETERNA_SHADOW_PAGES_PER_AXIS + uint(outVPage.x);
        outValid = true;
    }
}

void MarkSeamNeighbors(RWStructuredBuffer<uint> currPageTable, uint level, int2 vPage, int2 localPx) {
    const int margin = 16;
    const int dx = (localPx.x < margin) ? -1 : ((localPx.x >= int(ETERNA_SHADOW_PAGE_SIZE) - margin) ? 1 : 0);
    const int dy = (localPx.y < margin) ? -1 : ((localPx.y >= int(ETERNA_SHADOW_PAGE_SIZE) - margin) ? 1 : 0);
    if (dx != 0) MarkPageIfValid(currPageTable, level, vPage.x + dx, vPage.y);
    if (dy != 0) MarkPageIfValid(currPageTable, level, vPage.x, vPage.y + dy);
    if (dx != 0 && dy != 0) MarkPageIfValid(currPageTable, level, vPage.x + dx, vPage.y + dy);
}

[numthreads(8, 8, 1)]
void EternaShadowMarkPagesCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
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

    // Deduplicate primary page across the 2x2 block first, then coalesce uniform waves.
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
        MarkSeamNeighbors(currPageTable, level[i], vPage[i], localPx[i]);
        if (blendToNext[i] > 0.001f && level[i] + 1u < ETERNA_SHADOW_CLIPMAP_LEVELS) {
            const float4 nextClip = mul(float4(worldPos[i], 1.0f), eternaShadow.clipmaps[level[i] + 1u].viewProj);
            MarkClipmapPagesAtPos(currPageTable, level[i] + 1u, nextClip.xy);
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Partition physical pages into freeList (unowned) vs evictList (unused cache)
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

    EternaShadowPhysicalPageMeta meta = physMeta[physIdx];
    if (eternaShadow.invalidateAll != 0u || meta.stillBoundFrame != eternaShadow.frameId || meta.ownerVirtualIdx >= ETERNA_SHADOW_TOTAL_VIRTUAL_PAGES) {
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
        uint idx;
        InterlockedAdd(counters[ETERNA_SHADOW_CTR_EVICT_COUNT], 1u, idx);
        evictList[idx] = physIdx;
    }
}

// -----------------------------------------------------------------------------
// 5. Assign physical pages to requested unallocated virtual pages
// -----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void EternaShadowAssignPagesCS(uint3 dtid : SV_DispatchThreadID) {
    const uint vIdx = dtid.x;
    if (vIdx >= ETERNA_SHADOW_TOTAL_VIRTUAL_PAGES) {
        return;
    }

    RWStructuredBuffer<uint> currPageTable = ResourceDescriptorHeap[currPageTableUavIndex];
    const uint entry = currPageTable[vIdx];
    if ((entry & ETERNA_SHADOW_PAGE_REQUESTED) == 0u) {
        return;
    }

    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
    uint reqDummy;
    InterlockedAdd(counters[ETERNA_SHADOW_CTR_REQUESTED_PAGES], 1u, reqDummy);

    if ((entry & ETERNA_SHADOW_PAGE_ALLOCATED) != 0u) {
        uint hitDummy;
        InterlockedAdd(counters[ETERNA_SHADOW_CTR_CACHED_HITS], 1u, hitDummy);
        return;
    }

    const uint freeCount = counters[ETERNA_SHADOW_CTR_FREE_COUNT];
    const uint evictCount = counters[ETERNA_SHADOW_CTR_EVICT_COUNT];
    uint cursor;
    InterlockedAdd(counters[ETERNA_SHADOW_CTR_ALLOC_CURSOR], 1u, cursor);

    uint physIdx = 0xFFFFFFFFu;
    if (cursor < freeCount) {
        RWStructuredBuffer<uint> freeList = ResourceDescriptorHeap[freeListUavIndex];
        physIdx = freeList[cursor];
    } else {
        const uint evictCursor = cursor - freeCount;
        if (evictCursor < evictCount) {
            RWStructuredBuffer<uint> evictList = ResourceDescriptorHeap[evictListUavIndex];
            RWStructuredBuffer<EternaShadowPhysicalPageMeta> physMeta = ResourceDescriptorHeap[physMetaUavIndex];
            physIdx = evictList[evictCursor];
            const uint oldOwner = physMeta[physIdx].ownerVirtualIdx;
            if (oldOwner < ETERNA_SHADOW_TOTAL_VIRTUAL_PAGES) {
                currPageTable[oldOwner] = 0u;
            }
        }
    }

    if (physIdx == 0xFFFFFFFFu) {
        return; // Physical pool exhausted
    }

    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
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
    args[0] = (dirtyCount > 0u) ? 16u : 0u; // 16 * 8 = 128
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
    const uint2 physOrigin = uint2(physIdx & (ETERNA_SHADOW_PHYS_PAGES_PER_AXIS - 1u), physIdx >> 5u) * ETERNA_SHADOW_PAGE_SIZE;
    physPool[physOrigin + dtid.xy] = 0u;
}

// -----------------------------------------------------------------------------
// 8. Build compact dirty-page bitmask per row/level for GPU culling
// -----------------------------------------------------------------------------
[numthreads(32, 8, 1)]
void EternaShadowBuildDirtyMaskCS(uint3 gtid : SV_GroupThreadID) {
    const uint vy = gtid.x;
    const uint level = gtid.y;

    RWStructuredBuffer<uint> currPageTable = ResourceDescriptorHeap[currPageTableUavIndex];
    RWStructuredBuffer<uint> dirtyRowMasks = ResourceDescriptorHeap[dirtyRowMasksUavIndex];
    RWStructuredBuffer<uint> levelDirtyFlags = ResourceDescriptorHeap[levelDirtyFlagsUavIndex];

    const uint base = level * ETERNA_SHADOW_PAGES_PER_LEVEL + vy * ETERNA_SHADOW_PAGES_PER_AXIS;
    uint mask = 0u;
    for (uint vx = 0u; vx < ETERNA_SHADOW_PAGES_PER_AXIS; ++vx) {
        if ((currPageTable[base + vx] & ETERNA_SHADOW_PAGE_DIRTY) != 0u) {
            mask |= (1u << vx);
        }
    }
    dirtyRowMasks[level * ETERNA_SHADOW_PAGES_PER_AXIS + vy] = mask;
    if (mask != 0u) {
        uint dummy;
        InterlockedOr(levelDirtyFlags[level], 1u, dummy);
    }

    // Fused indirect args: slot 0 = clear dirty pages, slot 6 = instance cull.
    if (vy == 0u && level == 0u) {
        ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
        RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
        RWStructuredBuffer<uint> args = ResourceDescriptorHeap[indirectArgsUavIndex];
        const uint dirtyCount = min(counters[ETERNA_SHADOW_CTR_DIRTY_PAGES], ETERNA_SHADOW_MAX_PHYSICAL_PAGES);
        args[0] = (dirtyCount > 0u) ? 16u : 0u;
        args[1] = (dirtyCount > 0u) ? 16u : 0u;
        args[2] = dirtyCount;
        args[18] = (dirtyCount > 0u) ? ((eternaShadow.instanceCount + 63u) / 64u) : 0u;
        args[19] = (dirtyCount > 0u) ? 1u : 0u;
        args[20] = (dirtyCount > 0u) ? 1u : 0u;
    }
}
