#include "eterna_poly_common.hlsli"
#include "eterna_shadow_common.hlsli"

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
    if (counters[ETERNA_SHADOW_CTR_DIRTY_PAGES] == 0u) {
        return;
    }

    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
    const uint instIdx = dtid.x;
    if (instIdx >= eternaShadow.instanceCount) {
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
    RWStructuredBuffer<EternaShadowCandidateItem> candidateGroups = ResourceDescriptorHeap[candidateGroupsUavIndex];

    const EternaPolyPrimitiveInfo prim = primInfos[inst.primitiveIndex];
    if (prim.bvhLevelCount == 0u) {
        return;
    }
    const uint maxLevels = min(prim.bvhLevelCount, 32u);

    [unroll]
    for (uint level = 0u; level < ETERNA_SHADOW_CLIPMAP_LEVELS; ++level) {
        if (!EternaShadowSphereOverlapsDirtyPages(eternaShadow, dirtyRowMasks, levelDirtyFlags, level, inst.worldCenter, inst.worldRadius)) {
            continue;
        }
        for (uint lvl = 0u; lvl < maxLevels; ++lvl) {
            uint slot;
            InterlockedAdd(counters[ETERNA_SHADOW_CTR_BVH_A], 1u, slot);
            if (slot < eternaShadow.maxBvhQueue) {
                bvhQueueA[slot] = MakeEternaShadowCandidate(prim.bvhNodeOffset + lvl, instIdx, level);
            }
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
        instIdx = item.instAndLevel & 0x00FFFFFFu;
        level = item.instAndLevel >> 24u;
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
    const uint instIdx = item.instAndLevel & 0x00FFFFFFu;
    const uint level = item.instAndLevel >> 24u;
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
