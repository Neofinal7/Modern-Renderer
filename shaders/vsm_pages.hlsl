#include "vsm_common.hlsli"

cbuffer RootConstants : register(b0) {
    uint sceneCbvIndex;
    uint vsmCbvIndex;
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
// 1. Clear VSM counters
// -----------------------------------------------------------------------------
[numthreads(16, 1, 1)]
void VsmClearCountersCS(uint3 dtid : SV_DispatchThreadID) {
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
    if (dtid.x < VSM_CTR_TOTAL) {
        counters[dtid.x] = 0u;
    }
    if (dtid.x < VSM_CLIPMAP_LEVELS) {
        RWStructuredBuffer<uint> levelDirtyFlags = ResourceDescriptorHeap[levelDirtyFlagsUavIndex];
        levelDirtyFlags[dtid.x] = 0u;
    }
}

// -----------------------------------------------------------------------------
// 2. Shift previous frame's page table cache into current clipmap origins
// -----------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void VsmCacheShiftCS(uint3 dtid : SV_DispatchThreadID) {
    const uint vx = dtid.x;
    const uint vy = dtid.y;
    const uint level = dtid.z;
    if (vx >= VSM_PAGES_PER_AXIS || vy >= VSM_PAGES_PER_AXIS || level >= VSM_CLIPMAP_LEVELS) {
        return;
    }

    ConstantBuffer<VsmFrameConstants> vsm = ResourceDescriptorHeap[vsmCbvIndex];
    StructuredBuffer<uint> prevPageTable = ResourceDescriptorHeap[prevPageTableSrvIndex];
    RWStructuredBuffer<uint> currPageTable = ResourceDescriptorHeap[currPageTableUavIndex];
    RWStructuredBuffer<VsmPhysicalPageMeta> physMeta = ResourceDescriptorHeap[physMetaUavIndex];

    const uint vIdx = level * VSM_PAGES_PER_LEVEL + vy * VSM_PAGES_PER_AXIS + vx;
    if (vsm.invalidateAll != 0u) {
        currPageTable[vIdx] = 0u;
        return;
    }

    const int oldVx = int(vx) + vsm.clipmaps[level].deltaPageX;
    const int oldVy = int(vy) - vsm.clipmaps[level].deltaPageY; // DX12 UV.y flips NDC.y
    if (oldVx < 0 || oldVy < 0 || oldVx >= int(VSM_PAGES_PER_AXIS) || oldVy >= int(VSM_PAGES_PER_AXIS)) {
        currPageTable[vIdx] = 0u;
        return;
    }

    const uint oldIdx = level * VSM_PAGES_PER_LEVEL + uint(oldVy) * VSM_PAGES_PER_AXIS + uint(oldVx);
    const uint prevEntry = prevPageTable[oldIdx];
    if ((prevEntry & VSM_PAGE_ALLOCATED) == 0u) {
        currPageTable[vIdx] = 0u;
        return;
    }

    const uint physIdx = prevEntry & VSM_PAGE_PHYS_MASK;
    currPageTable[vIdx] = physIdx | VSM_PAGE_ALLOCATED;

    VsmPhysicalPageMeta meta = physMeta[physIdx];
    meta.ownerVirtualIdx = vIdx;
    meta.stillBoundFrame = vsm.frameId;
    physMeta[physIdx] = meta;
}

// -----------------------------------------------------------------------------
// 3. Mark visible VSM pages from resolved Reverse-Z depth buffer (+ seam margin)
// -----------------------------------------------------------------------------
void MarkPageIfValid(RWStructuredBuffer<uint> pageTable, uint level, int px, int py) {
    if (px < 0 || py < 0 || px >= int(VSM_PAGES_PER_AXIS) || py >= int(VSM_PAGES_PER_AXIS)) {
        return;
    }
    const uint vIdx = level * VSM_PAGES_PER_LEVEL + uint(py) * VSM_PAGES_PER_AXIS + uint(px);
    if ((pageTable[vIdx] & VSM_PAGE_REQUESTED) != 0u) {
        return;
    }
    uint dummy;
    InterlockedOr(pageTable[vIdx], VSM_PAGE_REQUESTED, dummy);
}

void MarkClipmapPagesAtPos(RWStructuredBuffer<uint> currPageTable, uint level, float2 clipNdcXy) {
    const float2 uv = VsmNdcToUv(clipNdcXy);
    const int2 vTexel = int2(clamp(uv, 0.0f, 0.9999f) * float(VSM_VIRTUAL_SIZE));
    const int2 vPage = vTexel >> VSM_PAGE_SIZE_SHIFT;
    const int2 localPx = vTexel & int(VSM_PAGE_SIZE - 1u);

    MarkPageIfValid(currPageTable, level, vPage.x, vPage.y);

    // Ensure PCF / blocker-search footprint neighbors across page seams are resident
    const int margin = 16;
    const int dx = (localPx.x < margin) ? -1 : ((localPx.x >= int(VSM_PAGE_SIZE) - margin) ? 1 : 0);
    const int dy = (localPx.y < margin) ? -1 : ((localPx.y >= int(VSM_PAGE_SIZE) - margin) ? 1 : 0);
    if (dx != 0) MarkPageIfValid(currPageTable, level, vPage.x + dx, vPage.y);
    if (dy != 0) MarkPageIfValid(currPageTable, level, vPage.x, vPage.y + dy);
    if (dx != 0 && dy != 0) MarkPageIfValid(currPageTable, level, vPage.x + dx, vPage.y + dy);
}

[numthreads(8, 8, 1)]
void VsmMarkPagesCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<VsmFrameConstants> vsm = ResourceDescriptorHeap[vsmCbvIndex];
    const bool inBounds = (dtid.x < vsm.screenWidth && dtid.y < vsm.screenHeight);

    bool validPixel = false;
    uint level = VSM_CLIPMAP_LEVELS;
    float2 clipNdcXy = float2(0.0f, 0.0f);
    float3 worldPos = float3(0.0f, 0.0f, 0.0f);
    float blendToNext = 0.0f;
    uint primaryVIdx = 0xFFFFFFFFu;

    if (inBounds) {
        Texture2D<float> depthTex = ResourceDescriptorHeap[depthSrvIndex];
        const float depth = depthTex.Load(int3(int2(dtid.xy), 0));
        if (depth > 0.0f) { // Skip sky (Infinite Reverse-Z far plane)
            ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[sceneCbvIndex];
            const float2 uvScreen = (float2(dtid.xy) + 0.5f) / float2(vsm.screenWidth, vsm.screenHeight);
            const float2 ndcScreen = float2(uvScreen.x * 2.0f - 1.0f, 1.0f - uvScreen.y * 2.0f);
            const float4 worldH = mul(float4(ndcScreen, depth, 1.0f), scene.invViewProj);
            worldPos = worldH.xyz / max(abs(worldH.w), 1e-6f);

            float3 clipNdc;
            float continuousTexel;
            level = VsmSelectClipmapLevelAndBlend(vsm, worldPos, clipNdc, blendToNext, continuousTexel);
            if (level < VSM_CLIPMAP_LEVELS) {
                validPixel = true;
                clipNdcXy = clipNdc.xy;
                const float2 uv = VsmNdcToUv(clipNdcXy);
                const int2 vTexel = int2(clamp(uv, 0.0f, 0.9999f) * float(VSM_VIRTUAL_SIZE));
                const int2 vPage = vTexel >> VSM_PAGE_SIZE_SHIFT;
                primaryVIdx = level * VSM_PAGES_PER_LEVEL + uint(vPage.y) * VSM_PAGES_PER_AXIS + uint(vPage.x);
            }
        }
    }

    if (WaveActiveAllTrue(!validPixel)) {
        return;
    }

    RWStructuredBuffer<uint> currPageTable = ResourceDescriptorHeap[currPageTableUavIndex];

    // Coalesce primary page marking when all lanes in the wave map to the same virtual page.
    if (WaveActiveAllTrue(validPixel) && WaveActiveAllEqual(primaryVIdx)) {
        if (WaveIsFirstLane()) {
            if ((currPageTable[primaryVIdx] & VSM_PAGE_REQUESTED) == 0u) {
                uint dummy;
                InterlockedOr(currPageTable[primaryVIdx], VSM_PAGE_REQUESTED, dummy);
            }
        }
    } else if (validPixel) {
        if ((currPageTable[primaryVIdx] & VSM_PAGE_REQUESTED) == 0u) {
            uint dummy;
            InterlockedOr(currPageTable[primaryVIdx], VSM_PAGE_REQUESTED, dummy);
        }
    }

    if (validPixel) {
        const float2 uv = VsmNdcToUv(clipNdcXy);
        const int2 vTexel = int2(clamp(uv, 0.0f, 0.9999f) * float(VSM_VIRTUAL_SIZE));
        const int2 vPage = vTexel >> VSM_PAGE_SIZE_SHIFT;
        const int2 localPx = vTexel & int(VSM_PAGE_SIZE - 1u);

        const int margin = 16;
        const int dx = (localPx.x < margin) ? -1 : ((localPx.x >= int(VSM_PAGE_SIZE) - margin) ? 1 : 0);
        const int dy = (localPx.y < margin) ? -1 : ((localPx.y >= int(VSM_PAGE_SIZE) - margin) ? 1 : 0);
        if (dx != 0) MarkPageIfValid(currPageTable, level, vPage.x + dx, vPage.y);
        if (dy != 0) MarkPageIfValid(currPageTable, level, vPage.x, vPage.y + dy);
        if (dx != 0 && dy != 0) MarkPageIfValid(currPageTable, level, vPage.x + dx, vPage.y + dy);

        if (blendToNext > 0.001f && level + 1u < VSM_CLIPMAP_LEVELS) {
            const float4 nextClip = mul(float4(worldPos, 1.0f), vsm.clipmaps[level + 1u].viewProj);
            const float2 nextNdc = nextClip.xy / max(abs(nextClip.w), 1e-6f);
            MarkClipmapPagesAtPos(currPageTable, level + 1u, nextNdc);
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Partition physical pages into freeList (unowned) vs evictList (unused cache)
// -----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void VsmBuildFreeListCS(uint3 dtid : SV_DispatchThreadID) {
    const uint physIdx = dtid.x;
    if (physIdx >= VSM_MAX_PHYSICAL_PAGES) {
        return;
    }

    ConstantBuffer<VsmFrameConstants> vsm = ResourceDescriptorHeap[vsmCbvIndex];
    RWStructuredBuffer<uint> currPageTable = ResourceDescriptorHeap[currPageTableUavIndex];
    RWStructuredBuffer<VsmPhysicalPageMeta> physMeta = ResourceDescriptorHeap[physMetaUavIndex];
    RWStructuredBuffer<uint> freeList = ResourceDescriptorHeap[freeListUavIndex];
    RWStructuredBuffer<uint> evictList = ResourceDescriptorHeap[evictListUavIndex];
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];

    VsmPhysicalPageMeta meta = physMeta[physIdx];
    if (vsm.invalidateAll != 0u || meta.stillBoundFrame != vsm.frameId || meta.ownerVirtualIdx >= VSM_TOTAL_VIRTUAL_PAGES) {
        uint idx;
        InterlockedAdd(counters[VSM_CTR_FREE_COUNT], 1u, idx);
        freeList[idx] = physIdx;
        return;
    }

    const uint ownerEntry = currPageTable[meta.ownerVirtualIdx];
    if ((ownerEntry & VSM_PAGE_REQUESTED) != 0u) {
        meta.lastUsedFrame = vsm.frameId;
        physMeta[physIdx] = meta;
    } else {
        uint idx;
        InterlockedAdd(counters[VSM_CTR_EVICT_COUNT], 1u, idx);
        evictList[idx] = physIdx;
    }
}

// -----------------------------------------------------------------------------
// 5. Assign physical pages to requested unallocated virtual pages
// -----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void VsmAssignPagesCS(uint3 dtid : SV_DispatchThreadID) {
    const uint vIdx = dtid.x;
    if (vIdx >= VSM_TOTAL_VIRTUAL_PAGES) {
        return;
    }

    RWStructuredBuffer<uint> currPageTable = ResourceDescriptorHeap[currPageTableUavIndex];
    const uint entry = currPageTable[vIdx];
    if ((entry & VSM_PAGE_REQUESTED) == 0u) {
        return;
    }

    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
    uint reqDummy;
    InterlockedAdd(counters[VSM_CTR_REQUESTED_PAGES], 1u, reqDummy);

    if ((entry & VSM_PAGE_ALLOCATED) != 0u) {
        uint hitDummy;
        InterlockedAdd(counters[VSM_CTR_CACHED_HITS], 1u, hitDummy);
        return;
    }

    const uint freeCount = counters[VSM_CTR_FREE_COUNT];
    const uint evictCount = counters[VSM_CTR_EVICT_COUNT];
    uint cursor;
    InterlockedAdd(counters[VSM_CTR_ALLOC_CURSOR], 1u, cursor);

    uint physIdx = 0xFFFFFFFFu;
    if (cursor < freeCount) {
        RWStructuredBuffer<uint> freeList = ResourceDescriptorHeap[freeListUavIndex];
        physIdx = freeList[cursor];
    } else {
        const uint evictCursor = cursor - freeCount;
        if (evictCursor < evictCount) {
            RWStructuredBuffer<uint> evictList = ResourceDescriptorHeap[evictListUavIndex];
            RWStructuredBuffer<VsmPhysicalPageMeta> physMeta = ResourceDescriptorHeap[physMetaUavIndex];
            physIdx = evictList[evictCursor];
            const uint oldOwner = physMeta[physIdx].ownerVirtualIdx;
            if (oldOwner < VSM_TOTAL_VIRTUAL_PAGES) {
                currPageTable[oldOwner] = 0u;
            }
        }
    }

    if (physIdx == 0xFFFFFFFFu) {
        return; // Physical pool exhausted
    }

    ConstantBuffer<VsmFrameConstants> vsm = ResourceDescriptorHeap[vsmCbvIndex];
    RWStructuredBuffer<VsmPhysicalPageMeta> physMeta = ResourceDescriptorHeap[physMetaUavIndex];
    RWStructuredBuffer<uint> dirtyPages = ResourceDescriptorHeap[dirtyPagesUavIndex];

    currPageTable[vIdx] = physIdx | VSM_PAGE_ALLOCATED | VSM_PAGE_REQUESTED | VSM_PAGE_DIRTY;

    VsmPhysicalPageMeta meta;
    meta.ownerVirtualIdx = vIdx;
    meta.stillBoundFrame = vsm.frameId;
    meta.lastUsedFrame = vsm.frameId;
    meta.pad = 0u;
    physMeta[physIdx] = meta;

    uint dirtyIdx;
    InterlockedAdd(counters[VSM_CTR_DIRTY_PAGES], 1u, dirtyIdx);
    if (dirtyIdx < VSM_MAX_PHYSICAL_PAGES) {
        dirtyPages[dirtyIdx] = physIdx;
    }
}

// -----------------------------------------------------------------------------
// 6. Build indirect Dispatch args for clearing dirty physical pages
// -----------------------------------------------------------------------------
[numthreads(1, 1, 1)]
void VsmBuildClearIndirectCS() {
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
    RWStructuredBuffer<uint> args = ResourceDescriptorHeap[indirectArgsUavIndex];
    const uint dirtyCount = min(counters[VSM_CTR_DIRTY_PAGES], VSM_MAX_PHYSICAL_PAGES);
    args[0] = (dirtyCount > 0u) ? 16u : 0u; // 16 * 8 = 128
    args[1] = (dirtyCount > 0u) ? 16u : 0u;
    args[2] = dirtyCount;
}

// -----------------------------------------------------------------------------
// 7. Clear newly dirty 128x128 physical pages to Reverse-Z 0.0f
// -----------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void VsmClearDirtyPagesCS(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID) {
    RWStructuredBuffer<uint> dirtyPages = ResourceDescriptorHeap[dirtyPagesUavIndex];
    RWTexture2D<uint> physPool = ResourceDescriptorHeap[physicalPoolUavIndex];
    const uint physIdx = dirtyPages[gid.z];
    const uint2 physOrigin = uint2(physIdx & (VSM_PHYS_PAGES_PER_AXIS - 1u), physIdx >> 5u) * VSM_PAGE_SIZE;
    physPool[physOrigin + dtid.xy] = 0u;
}

// -----------------------------------------------------------------------------
// 8. Build compact dirty-page bitmask per row/level for GPU culling
// -----------------------------------------------------------------------------
[numthreads(32, 8, 1)]
void VsmBuildDirtyMaskCS(uint3 gtid : SV_GroupThreadID) {
    const uint vy = gtid.x;
    const uint level = gtid.y;

    RWStructuredBuffer<uint> currPageTable = ResourceDescriptorHeap[currPageTableUavIndex];
    RWStructuredBuffer<uint> dirtyRowMasks = ResourceDescriptorHeap[dirtyRowMasksUavIndex];
    RWStructuredBuffer<uint> levelDirtyFlags = ResourceDescriptorHeap[levelDirtyFlagsUavIndex];

    const uint base = level * VSM_PAGES_PER_LEVEL + vy * VSM_PAGES_PER_AXIS;
    uint mask = 0u;
    for (uint vx = 0u; vx < VSM_PAGES_PER_AXIS; ++vx) {
        if ((currPageTable[base + vx] & VSM_PAGE_DIRTY) != 0u) {
            mask |= (1u << vx);
        }
    }
    dirtyRowMasks[level * VSM_PAGES_PER_AXIS + vy] = mask;
    if (mask != 0u) {
        uint dummy;
        InterlockedOr(levelDirtyFlags[level], 1u, dummy);
    }
}
