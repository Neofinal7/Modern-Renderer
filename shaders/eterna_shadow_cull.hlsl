#include "eterna_poly_common.hlsli"
#include "eterna_shadow_common.hlsli"
#include "local_lights_common.hlsli"

cbuffer RootConstants : register(b0) {
    uint eternaShadowCbvIndex;
    uint instancesSrvIndex;
    uint primInfoSrvIndex;
    uint bvhNodesSrvIndex;
    uint groupsSrvIndex;
    uint clustersSrvIndex;
    uint groupResidencySrvIndex;
    uint dirtyRowMasksSrvIndex;
    uint levelDirtyFlagsSrvIndex;
    uint srcQueueUavIndex;
    uint dstQueueUavIndex;
    uint candidateGroupsUavIndex;
    uint opaqueDrawQueueUavIndex;
    uint maskDrawQueueUavIndex;
    uint countersUavIndex;
    uint auxIndex; // indirectArgsUavIndex OR srcCounter/dstCounter selector
};

bool EternaShadowSphereOverlapsDirtyPages(
    EternaShadowFrameConstants eternaShadow,
    StructuredBuffer<uint> dirtyRowMasks,
    StructuredBuffer<uint> levelDirtyFlags,
    uint level,
    float3 worldCenter,
    float worldRadius)
{
    if (level >= ETERNA_SHADOW_CLIPMAP_LEVELS || levelDirtyFlags[level] == 0u) {
        return false;
    }

    const EternaShadowClipmapLevel cl = eternaShadow.clipmaps[level];
    const float4 clipPos = mul(float4(worldCenter, 1.0f), cl.viewProj);
    const float2 ndc = clipPos.xy;
    const float rNdc = (worldRadius * 2.0f) / max(cl.worldExtent, 1e-6f);

    if (ndc.x + rNdc < -1.0f || ndc.x - rNdc > 1.0f ||
        ndc.y + rNdc < -1.0f || ndc.y - rNdc > 1.0f) {
        return false;
    }

    const float minUvX = clamp((ndc.x - rNdc) * 0.5f + 0.5f, 0.0f, 0.9999f);
    const float maxUvX = clamp((ndc.x + rNdc) * 0.5f + 0.5f, 0.0f, 0.9999f);
    const float minUvY = clamp(0.5f - (ndc.y + rNdc) * 0.5f, 0.0f, 0.9999f);
    const float maxUvY = clamp(0.5f - (ndc.y - rNdc) * 0.5f, 0.0f, 0.9999f);

    const uint minPx = uint(minUvX * float(ETERNA_SHADOW_PAGES_PER_AXIS));
    const uint maxPx = uint(maxUvX * float(ETERNA_SHADOW_PAGES_PER_AXIS));
    const uint minPy = uint(minUvY * float(ETERNA_SHADOW_PAGES_PER_AXIS));
    const uint maxPy = uint(maxUvY * float(ETERNA_SHADOW_PAGES_PER_AXIS));

    const uint hiMask = (maxPx >= 31u) ? 0xFFFFFFFFu : ((1u << (maxPx + 1u)) - 1u);
    const uint loMask = (1u << minPx) - 1u;
    const uint xMask = hiMask & ~loMask;

    const uint rowBase = level * ETERNA_SHADOW_PAGES_PER_AXIS;
    for (uint y = minPy; y <= maxPy; ++y) {
        if ((dirtyRowMasks[rowBase + y] & xMask) != 0u) {
            return true;
        }
    }
    return false;
}

float EternaShadowOrthoErrorPx(float localError, float boundScale, float texelWorldSize) {
    if (localError >= 1e29f) {
        return 1e30f;
    }
    return (localError * boundScale) / max(texelWorldSize, 1e-6f);
}

// -----------------------------------------------------------------------------
// 1. Instance Cull -> Seed BVH Queue A or direct root candidate groups
// -----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void EternaShadowInstanceCullCS(uint3 dtid : SV_DispatchThreadID) {
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
    if (counters[ETERNA_SHADOW_CTR_SUN_DIRTY_PAGES] == 0u) {
        return;
    }

    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
    const uint instIdx = dtid.x;
    if (instIdx >= eternaShadow.instanceCount || eternaShadow.activeClipmapLevels == 0u) {
        return;
    }

    StructuredBuffer<EternaPolyInstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];
    const EternaPolyInstanceData inst = instances[instIdx];
    if ((inst.flags & ETERNA_POLY_INSTANCE_FLAG_ALPHA_BLEND) != 0u) {
        return; // Alpha-blended surfaces don't cast opaque sun shadows
    }

    StructuredBuffer<EternaPolyPrimitiveInfo> primInfos = ResourceDescriptorHeap[primInfoSrvIndex];
    StructuredBuffer<uint> dirtyRowMasks = ResourceDescriptorHeap[dirtyRowMasksSrvIndex];
    StructuredBuffer<uint> levelDirtyFlags = ResourceDescriptorHeap[levelDirtyFlagsSrvIndex];
    RWStructuredBuffer<EternaShadowCandidateItem> bvhQueueA = ResourceDescriptorHeap[dstQueueUavIndex];

    const EternaPolyPrimitiveInfo prim = primInfos[inst.primitiveIndex];
    if (prim.bvhLevelCount == 0u) {
        return;
    }
    const uint maxLevels = min(prim.bvhLevelCount, 32u);
    const uint activeLevels = min(eternaShadow.activeClipmapLevels, ETERNA_SHADOW_CLIPMAP_LEVELS);

    for (uint level = 0u; level < activeLevels; ++level) {
        if (!EternaShadowSphereOverlapsDirtyPages(eternaShadow, dirtyRowMasks, levelDirtyFlags, level, inst.worldCenter, inst.worldRadius)) {
            continue;
        }
        uint waveBase = 0u;
        const uint waveTotal = WaveActiveSum(maxLevels);
        if (WaveIsFirstLane() && waveTotal > 0u) {
            InterlockedAdd(counters[ETERNA_SHADOW_CTR_BVH_A], waveTotal, waveBase);
        }
        uint slot = WaveReadLaneFirst(waveBase) + WavePrefixSum(maxLevels);
        for (uint lvl = 0u; lvl < maxLevels; ++lvl) {
            if (slot < eternaShadow.maxBvhQueue) {
                bvhQueueA[slot] = MakeEternaShadowCandidate(prim.bvhNodeOffset + lvl, instIdx, level);
            }
            ++slot;
        }
    }
}

// -----------------------------------------------------------------------------
// 2. BVH Traverse ping-pong (auxIndex: bit0 = srcIsB)
// -----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void EternaShadowBvhTraverseCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
    const bool srcIsB = (auxIndex & 1u) != 0u;
    const uint srcCtr = srcIsB ? ETERNA_SHADOW_CTR_BVH_B : ETERNA_SHADOW_CTR_BVH_A;
    const uint dstCtr = srcIsB ? ETERNA_SHADOW_CTR_BVH_A : ETERNA_SHADOW_CTR_BVH_B;

    const uint count = min(counters[srcCtr], eternaShadow.maxBvhQueue);
    bool active = (dtid.x < count);
    bool emitGroup = false;
    uint childPushMask = 0u;
    uint instIdx = 0u;
    uint level = 0u;
    EternaPolyBvhNode node = (EternaPolyBvhNode)0;

    if (active) {
        RWStructuredBuffer<EternaShadowCandidateItem> srcQueue = ResourceDescriptorHeap[srcQueueUavIndex];
        StructuredBuffer<EternaPolyBvhNode> bvhNodes = ResourceDescriptorHeap[bvhNodesSrvIndex];
        StructuredBuffer<EternaPolyInstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];
        StructuredBuffer<uint> dirtyRowMasks = ResourceDescriptorHeap[dirtyRowMasksSrvIndex];
        StructuredBuffer<uint> levelDirtyFlags = ResourceDescriptorHeap[levelDirtyFlagsSrvIndex];

        const EternaShadowCandidateItem item = srcQueue[dtid.x];
        instIdx = UnpackEternaShadowInstance(item.instAndLevel);
        level = UnpackEternaShadowLevel(item.instAndLevel);
        const EternaPolyInstanceData inst = instances[instIdx];
        node = bvhNodes[item.itemIndex];

        const float3 worldCenter = mul(float4(node.center, 1.0f), inst.worldMatrix).xyz;
        const float worldRadius = node.radius * inst.boundScale;
        if (!EternaShadowSphereOverlapsDirtyPages(eternaShadow, dirtyRowMasks, levelDirtyFlags, level, worldCenter, worldRadius)) {
            active = false;
        } else if (node.group >= 0) {
            emitGroup = true;
        } else {
            const float errPx = EternaShadowOrthoErrorPx(node.error, inst.boundScale, eternaShadow.clipmaps[level].texelWorldSize);
            if (errPx > eternaShadow.shadowErrorThresholdPx) {
                const uint cc = min(node.childCount, 32u);
                childPushMask = (cc == 32u) ? 0xFFFFFFFFu : ((1u << cc) - 1u);
            }
        }
    }

    const uint grpCount = WaveActiveCountBits(emitGroup);
    uint grpBase = 0u;
    if (WaveIsFirstLane() && grpCount > 0u) {
        InterlockedAdd(counters[ETERNA_SHADOW_CTR_CANDIDATE_GROUPS], grpCount, grpBase);
    }
    const uint grpSlot = WaveReadLaneFirst(grpBase) + WavePrefixCountBits(emitGroup);
    if (emitGroup && grpSlot < eternaShadow.maxCandidateGroups) {
        RWStructuredBuffer<EternaShadowCandidateItem> candidateGroups = ResourceDescriptorHeap[candidateGroupsUavIndex];
        candidateGroups[grpSlot] = MakeEternaShadowCandidate(uint(node.group), instIdx, level);
    }

    const uint myChildren = countbits(childPushMask);
    const uint childTotal = WaveActiveSum(myChildren);
    uint childBase = 0u;
    if (WaveIsFirstLane() && childTotal > 0u) {
        InterlockedAdd(counters[dstCtr], childTotal, childBase);
    }
    uint writeSlot = WaveReadLaneFirst(childBase) + WavePrefixSum(myChildren);
    RWStructuredBuffer<EternaShadowCandidateItem> dstQueue = ResourceDescriptorHeap[dstQueueUavIndex];
    while (childPushMask != 0u) {
        const uint c = firstbitlow(childPushMask);
        childPushMask &= (childPushMask - 1u);
        if (writeSlot < eternaShadow.maxBvhQueue) {
            dstQueue[writeSlot] = MakeEternaShadowCandidate(node.childOffset + c, instIdx, level);
        }
        ++writeSlot;
    }
}

// -----------------------------------------------------------------------------
// 3. DAG Group Cut -> Emit opaque / alpha-mask shadow clusters
// -----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void EternaShadowGroupCutCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
    const uint count = min(counters[ETERNA_SHADOW_CTR_CANDIDATE_GROUPS], eternaShadow.maxCandidateGroups);
    if (dtid.x >= count) {
        return;
    }

    RWStructuredBuffer<EternaShadowCandidateItem> candidateGroups = ResourceDescriptorHeap[candidateGroupsUavIndex];
    StructuredBuffer<EternaPolyGroup> groups = ResourceDescriptorHeap[groupsSrvIndex];
    StructuredBuffer<EternaPolyCluster> clusters = ResourceDescriptorHeap[clustersSrvIndex];
    StructuredBuffer<EternaPolyInstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];
    StructuredBuffer<uint> groupResidency = ResourceDescriptorHeap[groupResidencySrvIndex];
    StructuredBuffer<uint> dirtyRowMasks = ResourceDescriptorHeap[dirtyRowMasksSrvIndex];
    StructuredBuffer<uint> levelDirtyFlags = ResourceDescriptorHeap[levelDirtyFlagsSrvIndex];
    RWStructuredBuffer<EternaShadowVisibleCluster> opaqueQueue = ResourceDescriptorHeap[opaqueDrawQueueUavIndex];
    RWStructuredBuffer<EternaShadowVisibleCluster> maskQueue = ResourceDescriptorHeap[maskDrawQueueUavIndex];

    const EternaShadowCandidateItem item = candidateGroups[dtid.x];
    const uint instIdx = UnpackEternaShadowInstance(item.instAndLevel);
    const uint level = UnpackEternaShadowLevel(item.instAndLevel);
    const EternaPolyInstanceData inst = instances[instIdx];
    const EternaPolyGroup grp = groups[item.itemIndex];

    if (groupResidency[item.itemIndex] == 0u) {
        return;
    }

    const float texelWorld = eternaShadow.clipmaps[level].texelWorldSize;
    const float parentErrPx = EternaShadowOrthoErrorPx(grp.error, inst.boundScale, texelWorld);
    if (parentErrPx <= eternaShadow.shadowErrorThresholdPx) {
        return; // Parent group is already accurate enough
    }

    const bool isMask = (inst.flags & ETERNA_POLY_INSTANCE_FLAG_ALPHA_MASK) != 0u;
    const uint clusterCount = grp.clusterCountAndDepth & 0xFFFFu;
    for (uint ci = 0u; ci < clusterCount; ++ci) {
        const uint clusterIdx = grp.clusterOffset + ci;
        const EternaPolyCluster cl = clusters[clusterIdx];

        bool emit = true;
        if (cl.refinedGroup >= 0 && groupResidency[uint(cl.refinedGroup)] != 0u) {
            const EternaPolyGroup childGrp = groups[uint(cl.refinedGroup)];
            const float childErrPx = EternaShadowOrthoErrorPx(childGrp.error, inst.boundScale, texelWorld);
            if (childErrPx > eternaShadow.shadowErrorThresholdPx) {
                emit = false; // Child group will render instead
            }
        }

        if (emit) {
            const float3 worldCenter = mul(float4(cl.center, 1.0f), inst.worldMatrix).xyz;
            const float worldRadius = cl.radius * inst.boundScale;
            if (!EternaShadowSphereOverlapsDirtyPages(eternaShadow, dirtyRowMasks, levelDirtyFlags, level, worldCenter, worldRadius)) {
                emit = false;
            }
        }

        const bool emitMask = emit && isMask;
        const bool emitOpaque = emit && !isMask;

        const uint maskWaveCnt = WaveActiveCountBits(emitMask);
        uint maskBase = 0u;
        if (WaveIsFirstLane() && maskWaveCnt > 0u) {
            InterlockedAdd(counters[ETERNA_SHADOW_CTR_MASK_CLUSTERS], maskWaveCnt, maskBase);
        }
        const uint maskSlot = WaveReadLaneFirst(maskBase) + WavePrefixCountBits(emitMask);
        if (emitMask && maskSlot < eternaShadow.maxDrawClusters) {
            maskQueue[maskSlot] = MakeEternaShadowVisibleCluster(clusterIdx, instIdx, level);
        }

        const uint opqWaveCnt = WaveActiveCountBits(emitOpaque);
        uint opqBase = 0u;
        if (WaveIsFirstLane() && opqWaveCnt > 0u) {
            InterlockedAdd(counters[ETERNA_SHADOW_CTR_OPAQUE_CLUSTERS], opqWaveCnt, opqBase);
        }
        const uint opqSlot = WaveReadLaneFirst(opqBase) + WavePrefixCountBits(emitOpaque);
        if (emitOpaque && opqSlot < eternaShadow.maxDrawClusters) {
            opaqueQueue[opqSlot] = MakeEternaShadowVisibleCluster(clusterIdx, instIdx, level);
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Build Indirect Args (auxIndex = mode)
//    0 = BVH queue A/B (reads dstQueueUavIndex as mode? No: writes slots 1..4)
//    1 = GroupCut (slot 3)
//    2 = DrawMesh opaque + alpha-mask (slots 4, 5)
// -----------------------------------------------------------------------------
[numthreads(1, 1, 1)]
void EternaShadowBuildIndirectCS() {
    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
    RWStructuredBuffer<uint> args = ResourceDescriptorHeap[auxIndex];

    // Slot 1: BVH A -> Dispatch(groups, 1, 1)
    const uint bvhACnt = min(counters[ETERNA_SHADOW_CTR_BVH_A], eternaShadow.maxBvhQueue);
    args[3] = (bvhACnt + 63u) / 64u;
    args[4] = 1u;
    args[5] = 1u;

    // Slot 2: BVH B -> Dispatch(groups, 1, 1)
    const uint bvhBCnt = min(counters[ETERNA_SHADOW_CTR_BVH_B], eternaShadow.maxBvhQueue);
    args[6] = (bvhBCnt + 63u) / 64u;
    args[7] = 1u;
    args[8] = 1u;

    // Slot 3: GroupCut -> Dispatch(groups, 1, 1)
    const uint grpCnt = min(counters[ETERNA_SHADOW_CTR_CANDIDATE_GROUPS], eternaShadow.maxCandidateGroups);
    args[9] = (grpCnt + 63u) / 64u;
    args[10] = 1u;
    args[11] = 1u;

    // Slot 4: Opaque shadow clusters -> 2D DispatchMesh
    const uint opqCnt = min(counters[ETERNA_SHADOW_CTR_OPAQUE_CLUSTERS], eternaShadow.maxDrawClusters);
    args[12] = min(opqCnt, 65535u);
    args[13] = (opqCnt > 0u) ? ((opqCnt + 65534u) / 65535u) : 0u;
    args[14] = (opqCnt > 0u) ? 1u : 0u;

    // Slot 5: Alpha-mask shadow clusters -> 2D DispatchMesh
    const uint mskCnt = min(counters[ETERNA_SHADOW_CTR_MASK_CLUSTERS], eternaShadow.maxDrawClusters);
    args[15] = min(mskCnt, 65535u);
    args[16] = (mskCnt > 0u) ? ((mskCnt + 65534u) / 65535u) : 0u;
    args[17] = (mskCnt > 0u) ? 1u : 0u;

    // When srcQueueUavIndex == 1, reset BVH B counter before traversing A->B;
    // when srcQueueUavIndex == 2, reset BVH A counter before traversing B->A.
    if (srcQueueUavIndex == 1u) {
        counters[ETERNA_SHADOW_CTR_BVH_B] = 0u;
    } else if (srcQueueUavIndex == 2u) {
        counters[ETERNA_SHADOW_CTR_BVH_A] = 0u;
    }
}

// -----------------------------------------------------------------------------
// 5. Local Perspective Shadow Culling (Point 6-face, Spot, Area)
//    Reuses dirtyRowMasksSrvIndex -> localDirtyMasks (uint2[48])
//           levelDirtyFlagsSrvIndex -> localViewDirtyFlags (uint[48])
// -----------------------------------------------------------------------------
bool EternaShadowLocalSphereOverlapsDirtyPages(
    EternaLocalShadowView view,
    uint2 dirtyMask64,
    float3 worldCenter,
    float worldRadius)
{
    if ((dirtyMask64.x | dirtyMask64.y) == 0u) {
        return false;
    }
    if ((view.flags & ETERNA_SHADOW_LOCAL_VIEW_ACTIVE) == 0u) {
        return false;
    }

    // Distance vs zFar
    const float3 rel = worldCenter - view.lightPosAndRange.xyz;
    const float zFar = view.lightPosAndRange.w;
    if (dot(rel, rel) > (zFar + worldRadius) * (zFar + worldRadius)) {
        return false;
    }

    // Frustum planes test
    [unroll]
    for (uint p = 0u; p < 6u; ++p) {
        const float4 pl = view.frustumPlanes[p];
        if (dot(pl.xyz, worldCenter) + pl.w < -worldRadius) {
            return false;
        }
    }

    const float zView = dot(rel, view.lightForwardAndNear.xyz);
    const float zNear = view.lightForwardAndNear.w;
    // If sphere intersects near plane, conservatively treat all dirty pages as overlapped.
    if (zView - worldRadius <= zNear + 0.05f) {
        return true;
    }

    // Exact conservative perspective NDC bounds over [x-r, x+r] x [y-r, y+r] x [zMin, zMax].
    const float cotHalf = view.lightRightAndCotHalfFov.w;
    const float xView = dot(rel, view.lightRightAndCotHalfFov.xyz);
    const float yView = dot(rel, view.lightUpAndPenumbraScale.xyz);
    const float zMin = max(zView - worldRadius, zNear);
    const float zMax = max(zView + worldRadius, zMin);
    const float xLo = xView - worldRadius;
    const float xHi = xView + worldRadius;
    const float yLo = yView - worldRadius;
    const float yHi = yView + worldRadius;
    const float minNdcX = ((xLo >= 0.0f) ? (xLo / zMax) : (xLo / zMin)) * cotHalf;
    const float maxNdcX = ((xHi >= 0.0f) ? (xHi / zMin) : (xHi / zMax)) * cotHalf;
    const float minNdcY = ((yLo >= 0.0f) ? (yLo / zMax) : (yLo / zMin)) * cotHalf;
    const float maxNdcY = ((yHi >= 0.0f) ? (yHi / zMin) : (yHi / zMax)) * cotHalf;

    if (maxNdcX < -1.0f || minNdcX > 1.0f ||
        maxNdcY < -1.0f || minNdcY > 1.0f) {
        return false;
    }

    const uint pagesAxis = EternaShadowLocalPagesPerAxis(view);
    const float minUvX = clamp(minNdcX * 0.5f + 0.5f, 0.0f, 0.9999f);
    const float maxUvX = clamp(maxNdcX * 0.5f + 0.5f, 0.0f, 0.9999f);
    const float minUvY = clamp(0.5f - maxNdcY * 0.5f, 0.0f, 0.9999f);
    const float maxUvY = clamp(0.5f - minNdcY * 0.5f, 0.0f, 0.9999f);

    const uint minPx = min(pagesAxis - 1u, uint(minUvX * float(pagesAxis)));
    const uint maxPx = min(pagesAxis - 1u, uint(maxUvX * float(pagesAxis)));
    const uint minPy = min(pagesAxis - 1u, uint(minUvY * float(pagesAxis)));
    const uint maxPy = min(pagesAxis - 1u, uint(maxUvY * float(pagesAxis)));

    const uint xRowMask = (((1u << (maxPx + 1u)) - 1u) & ~((1u << minPx) - 1u));
    for (uint y = minPy; y <= maxPy; ++y) {
        if (y < 4u) {
            if (((dirtyMask64.x >> (y * 8u)) & xRowMask) != 0u) return true;
        } else {
            if (((dirtyMask64.y >> ((y - 4u) * 8u)) & xRowMask) != 0u) return true;
        }
    }
    return false;
}

float EternaShadowPerspErrorPx(float localError, float boundScale, EternaLocalShadowView view, float3 worldCenter, float worldRadius) {
    if (localError >= 1e29f) {
        return 1e30f;
    }
    const float zView = dot(worldCenter - view.lightPosAndRange.xyz, view.lightForwardAndNear.xyz);
    // Clamp minimum distance floor to avoid absurd sub-millimeter LOD0 explosion on meshes touching a bulb.
    const float minZ = max(zView - worldRadius, max(view.lightForwardAndNear.w, 0.35f));
    const float texelWorld = (2.0f * minZ) / max(view.lightRightAndCotHalfFov.w * float(max(128u, view.virtualSize)), 1e-4f);
    return (localError * boundScale) / max(texelWorld, 1e-6f);
}

[numthreads(64, 1, 1)]
void EternaShadowLocalInstanceCullCS(uint3 dtid : SV_DispatchThreadID) {
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
    const uint dirtyViewCount = min(counters[ETERNA_SHADOW_CTR_LOCAL_DIRTY_VIEWS], ETERNA_SHADOW_MAX_LOCAL_VIEWS);
    if (dirtyViewCount == 0u || counters[ETERNA_SHADOW_CTR_LOCAL_DIRTY_PAGES] == 0u) {
        return;
    }

    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
    const uint instIdx = dtid.x;
    if (instIdx >= eternaShadow.instanceCount || eternaShadow.activeLocalViewCount == 0u ||
        eternaShadow.localShadowViewsSrvIndex == 0xFFFFFFFFu ||
        eternaShadow.localDirtyViewIndicesSrvIndex == 0xFFFFFFFFu) {
        return;
    }

    StructuredBuffer<EternaPolyInstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];
    const EternaPolyInstanceData inst = instances[instIdx];
    if ((inst.flags & ETERNA_POLY_INSTANCE_FLAG_ALPHA_BLEND) != 0u) {
        return;
    }

    StructuredBuffer<EternaPolyPrimitiveInfo> primInfos = ResourceDescriptorHeap[primInfoSrvIndex];
    const EternaPolyPrimitiveInfo prim = primInfos[inst.primitiveIndex];
    if (prim.bvhLevelCount == 0u) {
        return;
    }

    StructuredBuffer<EternaLocalShadowView> localViews = ResourceDescriptorHeap[eternaShadow.localShadowViewsSrvIndex];
    StructuredBuffer<uint2> localDirtyMasks = ResourceDescriptorHeap[dirtyRowMasksSrvIndex];
    StructuredBuffer<uint> dirtyViewIndices = ResourceDescriptorHeap[eternaShadow.localDirtyViewIndicesSrvIndex];
    RWStructuredBuffer<EternaShadowCandidateItem> bvhQueueA = ResourceDescriptorHeap[dstQueueUavIndex];

    const uint maxLevels = min(prim.bvhLevelCount, 32u);
    for (uint di = 0u; di < dirtyViewCount; ++di) {
        const uint v = dirtyViewIndices[di];
        const bool overlaps = EternaShadowLocalSphereOverlapsDirtyPages(localViews[v], localDirtyMasks[v], inst.worldCenter, inst.worldRadius);
        const uint myEmit = overlaps ? maxLevels : 0u;
        const uint waveTotal = WaveActiveSum(myEmit);
        if (waveTotal == 0u) {
            continue;
        }
        uint waveBase = 0u;
        if (WaveIsFirstLane()) {
            InterlockedAdd(counters[ETERNA_SHADOW_CTR_LOCAL_BVH_A], waveTotal, waveBase);
        }
        uint slot = WaveReadLaneFirst(waveBase) + WavePrefixSum(myEmit);
        if (overlaps) {
            for (uint lvl = 0u; lvl < maxLevels; ++lvl) {
                if (slot < eternaShadow.maxBvhQueue) {
                    bvhQueueA[slot] = MakeEternaShadowCandidate(prim.bvhNodeOffset + lvl, instIdx, v);
                }
                ++slot;
            }
        }
    }
}

[numthreads(64, 1, 1)]
void EternaShadowLocalBvhTraverseCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
    const bool srcIsB = (auxIndex & 1u) != 0u;
    const uint srcCtr = srcIsB ? ETERNA_SHADOW_CTR_LOCAL_BVH_B : ETERNA_SHADOW_CTR_LOCAL_BVH_A;
    const uint dstCtr = srcIsB ? ETERNA_SHADOW_CTR_LOCAL_BVH_A : ETERNA_SHADOW_CTR_LOCAL_BVH_B;

    const uint count = min(counters[srcCtr], eternaShadow.maxBvhQueue);
    bool active = (dtid.x < count);
    bool emitGroup = false;
    uint childPushMask = 0u;
    uint instIdx = 0u;
    uint viewIdx = 0u;
    EternaPolyBvhNode node = (EternaPolyBvhNode)0;

    if (active) {
        RWStructuredBuffer<EternaShadowCandidateItem> srcQueue = ResourceDescriptorHeap[srcQueueUavIndex];
        StructuredBuffer<EternaPolyBvhNode> bvhNodes = ResourceDescriptorHeap[bvhNodesSrvIndex];
        StructuredBuffer<EternaPolyInstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];
        StructuredBuffer<EternaLocalShadowView> localViews = ResourceDescriptorHeap[eternaShadow.localShadowViewsSrvIndex];
        StructuredBuffer<uint2> localDirtyMasks = ResourceDescriptorHeap[dirtyRowMasksSrvIndex];

        const EternaShadowCandidateItem item = srcQueue[dtid.x];
        instIdx = UnpackEternaShadowInstance(item.instAndLevel);
        viewIdx = UnpackEternaShadowLevel(item.instAndLevel);
        const EternaPolyInstanceData inst = instances[instIdx];
        const EternaLocalShadowView view = localViews[viewIdx];
        node = bvhNodes[item.itemIndex];

        const float3 worldCenter = mul(float4(node.center, 1.0f), inst.worldMatrix).xyz;
        const float worldRadius = node.radius * inst.boundScale;
        if (!EternaShadowLocalSphereOverlapsDirtyPages(view, localDirtyMasks[viewIdx], worldCenter, worldRadius)) {
            active = false;
        } else if (node.group >= 0) {
            emitGroup = true;
        } else {
            const float errPx = EternaShadowPerspErrorPx(node.error, inst.boundScale, view, worldCenter, worldRadius);
            if (errPx > eternaShadow.localShadowErrorThresholdPx) {
                const uint cc = min(node.childCount, 32u);
                childPushMask = (cc == 32u) ? 0xFFFFFFFFu : ((1u << cc) - 1u);
            }
        }
    }

    const uint grpCount = WaveActiveCountBits(emitGroup);
    uint grpBase = 0u;
    if (WaveIsFirstLane() && grpCount > 0u) {
        InterlockedAdd(counters[ETERNA_SHADOW_CTR_LOCAL_CAND_GROUPS], grpCount, grpBase);
    }
    const uint grpSlot = WaveReadLaneFirst(grpBase) + WavePrefixCountBits(emitGroup);
    if (emitGroup && grpSlot < eternaShadow.maxCandidateGroups) {
        RWStructuredBuffer<EternaShadowCandidateItem> candidateGroups = ResourceDescriptorHeap[candidateGroupsUavIndex];
        candidateGroups[grpSlot] = MakeEternaShadowCandidate(uint(node.group), instIdx, viewIdx);
    }

    const uint myChildren = countbits(childPushMask);
    const uint childTotal = WaveActiveSum(myChildren);
    uint childBase = 0u;
    if (WaveIsFirstLane() && childTotal > 0u) {
        InterlockedAdd(counters[dstCtr], childTotal, childBase);
    }
    uint writeSlot = WaveReadLaneFirst(childBase) + WavePrefixSum(myChildren);
    RWStructuredBuffer<EternaShadowCandidateItem> dstQueue = ResourceDescriptorHeap[dstQueueUavIndex];
    while (childPushMask != 0u) {
        const uint c = firstbitlow(childPushMask);
        childPushMask &= (childPushMask - 1u);
        if (writeSlot < eternaShadow.maxBvhQueue) {
            dstQueue[writeSlot] = MakeEternaShadowCandidate(node.childOffset + c, instIdx, viewIdx);
        }
        ++writeSlot;
    }
}

[numthreads(64, 1, 1)]
void EternaShadowLocalGroupCutCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
    const uint count = min(counters[ETERNA_SHADOW_CTR_LOCAL_CAND_GROUPS], eternaShadow.maxCandidateGroups);
    if (dtid.x >= count) {
        return;
    }

    RWStructuredBuffer<EternaShadowCandidateItem> candidateGroups = ResourceDescriptorHeap[candidateGroupsUavIndex];
    StructuredBuffer<EternaPolyGroup> groups = ResourceDescriptorHeap[groupsSrvIndex];
    StructuredBuffer<EternaPolyCluster> clusters = ResourceDescriptorHeap[clustersSrvIndex];
    StructuredBuffer<EternaPolyInstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];
    StructuredBuffer<uint> groupResidency = ResourceDescriptorHeap[groupResidencySrvIndex];
    StructuredBuffer<EternaLocalShadowView> localViews = ResourceDescriptorHeap[eternaShadow.localShadowViewsSrvIndex];
    StructuredBuffer<uint2> localDirtyMasks = ResourceDescriptorHeap[dirtyRowMasksSrvIndex];
    RWStructuredBuffer<EternaShadowVisibleCluster> opaqueQueue = ResourceDescriptorHeap[opaqueDrawQueueUavIndex];
    RWStructuredBuffer<EternaShadowVisibleCluster> maskQueue = ResourceDescriptorHeap[maskDrawQueueUavIndex];

    const EternaShadowCandidateItem item = candidateGroups[dtid.x];
    const uint instIdx = UnpackEternaShadowInstance(item.instAndLevel);
    const uint viewIdx = UnpackEternaShadowLevel(item.instAndLevel);
    const EternaPolyInstanceData inst = instances[instIdx];
    const EternaPolyGroup grp = groups[item.itemIndex];
    if (groupResidency[item.itemIndex] == 0u) {
        return;
    }

    const EternaLocalShadowView view = localViews[viewIdx];
    const uint2 dirtyMask64 = localDirtyMasks[viewIdx];
    const float3 grpCenter = mul(float4(grp.center, 1.0f), inst.worldMatrix).xyz;
    const float grpRadius = grp.radius * inst.boundScale;
    const float parentErrPx = EternaShadowPerspErrorPx(grp.error, inst.boundScale, view, grpCenter, grpRadius);
    if (parentErrPx <= eternaShadow.localShadowErrorThresholdPx) {
        return;
    }

    const bool isMask = (inst.flags & ETERNA_POLY_INSTANCE_FLAG_ALPHA_MASK) != 0u;
    const uint clusterCount = grp.clusterCountAndDepth & 0xFFFFu;
    for (uint ci = 0u; ci < clusterCount; ++ci) {
        const uint clusterIdx = grp.clusterOffset + ci;
        const EternaPolyCluster cl = clusters[clusterIdx];

        bool emit = true;
        if (cl.refinedGroup >= 0 && groupResidency[uint(cl.refinedGroup)] != 0u) {
            const EternaPolyGroup childGrp = groups[uint(cl.refinedGroup)];
            const float3 childCenter = mul(float4(childGrp.center, 1.0f), inst.worldMatrix).xyz;
            const float childRadius = childGrp.radius * inst.boundScale;
            const float childErrPx = EternaShadowPerspErrorPx(childGrp.error, inst.boundScale, view, childCenter, childRadius);
            if (childErrPx > eternaShadow.localShadowErrorThresholdPx) {
                emit = false;
            }
        }
        if (emit) {
            const float3 worldCenter = mul(float4(cl.center, 1.0f), inst.worldMatrix).xyz;
            const float worldRadius = cl.radius * inst.boundScale;
            if (!EternaShadowLocalSphereOverlapsDirtyPages(view, dirtyMask64, worldCenter, worldRadius)) {
                emit = false;
            }
        }

        const bool emitMask = emit && isMask;
        const bool emitOpaque = emit && !isMask;

        const uint maskWaveCnt = WaveActiveCountBits(emitMask);
        uint maskBase = 0u;
        if (WaveIsFirstLane() && maskWaveCnt > 0u) {
            InterlockedAdd(counters[ETERNA_SHADOW_CTR_LOCAL_MASK_CL], maskWaveCnt, maskBase);
        }
        const uint maskSlot = WaveReadLaneFirst(maskBase) + WavePrefixCountBits(emitMask);
        if (emitMask && maskSlot < eternaShadow.maxDrawClusters) {
            maskQueue[maskSlot] = MakeEternaShadowVisibleCluster(clusterIdx, instIdx, viewIdx);
        }

        const uint opqWaveCnt = WaveActiveCountBits(emitOpaque);
        uint opqBase = 0u;
        if (WaveIsFirstLane() && opqWaveCnt > 0u) {
            InterlockedAdd(counters[ETERNA_SHADOW_CTR_LOCAL_OPAQUE_CL], opqWaveCnt, opqBase);
        }
        const uint opqSlot = WaveReadLaneFirst(opqBase) + WavePrefixCountBits(emitOpaque);
        if (emitOpaque && opqSlot < eternaShadow.maxDrawClusters) {
            opaqueQueue[opqSlot] = MakeEternaShadowVisibleCluster(clusterIdx, instIdx, viewIdx);
        }
    }
}

[numthreads(1, 1, 1)]
void EternaShadowLocalBuildIndirectCS() {
    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
    RWStructuredBuffer<uint> args = ResourceDescriptorHeap[auxIndex];

    // Slots 7..11: Local BVH A, BVH B, GroupCut, Opaque DrawMesh, Mask DrawMesh
    const uint bvhACnt = min(counters[ETERNA_SHADOW_CTR_LOCAL_BVH_A], eternaShadow.maxBvhQueue);
    args[21] = (bvhACnt + 63u) / 64u;
    args[22] = 1u;
    args[23] = 1u;

    const uint bvhBCnt = min(counters[ETERNA_SHADOW_CTR_LOCAL_BVH_B], eternaShadow.maxBvhQueue);
    args[24] = (bvhBCnt + 63u) / 64u;
    args[25] = 1u;
    args[26] = 1u;

    const uint grpCnt = min(counters[ETERNA_SHADOW_CTR_LOCAL_CAND_GROUPS], eternaShadow.maxCandidateGroups);
    args[27] = (grpCnt + 63u) / 64u;
    args[28] = 1u;
    args[29] = 1u;

    const uint opqCnt = min(counters[ETERNA_SHADOW_CTR_LOCAL_OPAQUE_CL], eternaShadow.maxDrawClusters);
    args[30] = min(opqCnt, 65535u);
    args[31] = (opqCnt > 0u) ? ((opqCnt + 65534u) / 65535u) : 0u;
    args[32] = (opqCnt > 0u) ? 1u : 0u;

    const uint mskCnt = min(counters[ETERNA_SHADOW_CTR_LOCAL_MASK_CL], eternaShadow.maxDrawClusters);
    args[33] = min(mskCnt, 65535u);
    args[34] = (mskCnt > 0u) ? ((mskCnt + 65534u) / 65535u) : 0u;
    args[35] = (mskCnt > 0u) ? 1u : 0u;

    if (srcQueueUavIndex == 1u) {
        counters[ETERNA_SHADOW_CTR_LOCAL_BVH_B] = 0u;
    } else if (srcQueueUavIndex == 2u) {
        counters[ETERNA_SHADOW_CTR_LOCAL_BVH_A] = 0u;
    }
}
