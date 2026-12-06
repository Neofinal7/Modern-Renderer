#include "nanite_common.hlsli"

cbuffer RootConstants : register(b0) {
    uint naniteCbvIndex;
    uint instancesSrvIndex;
    uint primInfoSrvIndex;
    uint bvhNodesSrvIndex;
    uint groupsSrvIndex;
    uint clustersSrvIndex;
    uint pageTableSrvIndex;
    uint groupResidencySrvIndex;
    uint pageRequestsUavIndex;
    uint countersUavIndex;
    uint queueAUavIndex;
    uint queueBUavIndex;
    uint candidateGroupsUavIndex;
    uint phase2ItemsUavIndex;
    uint auxUavIndex; // CBV index of NaniteQueueTable
    uint hzbSrvIndex;
};

float ComputeBoundsErrorPx(
    float3 worldCenter,
    float worldRadius,
    float localError,
    float boundScale,
    ConstantBuffer<NaniteFrameConstants> fc)
{
    if (localError >= 1e29f) {
        return 1e30f;
    }
    const float dist = length(worldCenter - fc.cameraPos.xyz) - worldRadius;
    const float denom = max(dist, fc.zNear);
    const float worldErr = localError * boundScale;
    return (worldErr / denom) * (fc.proj11 * 0.5f) * float(fc.screenHeight);
}

bool IsSphereInFrustum(float3 worldCenter, float worldRadius, ConstantBuffer<NaniteFrameConstants> fc) {
    [unroll]
    for (uint i = 0u; i < 6u; ++i) {
        const float4 plane = fc.frustumPlanes[i];
        if (dot(plane.xyz, worldCenter) + plane.w < -worldRadius) {
            return false;
        }
    }
    return true;
}

bool ProjectSphereScreenRect(
    float3 worldCenter,
    float worldRadius,
    row_major float4x4 viewMat,
    float proj00,
    float proj11,
    float zNear,
    uint screenW,
    uint screenH,
    out uint4 outPxRect,
    out float outMaxRevZ,
    out float outMaxExtentPx,
    out bool outCrossesNear,
    out bool outFullyInsideScreen)
{
    const float3 vc = mul(float4(worldCenter, 1.0f), viewMat).xyz;
    if (vc.z - worldRadius <= zNear) {
        outCrossesNear = true;
        outFullyInsideScreen = false;
        outMaxRevZ = 1.0f;
        outPxRect = uint4(0u, 0u, screenW - 1u, screenH - 1u);
        outMaxExtentPx = float(max(screenW, screenH));
        return true;
    }

    outCrossesNear = false;
    outMaxRevZ = saturate(zNear / (vc.z - worldRadius));

    // Mara & McGuire perspective sphere tangent bounds in LH view space (+Z forward).
    const float r2 = worldRadius * worldRadius;
    const float tx = sqrt(max(vc.x * vc.x + vc.z * vc.z - r2, 1e-12f));
    const float minNdcX = proj00 * (vc.x * tx - vc.z * worldRadius) / (vc.z * tx + vc.x * worldRadius);
    const float maxNdcX = proj00 * (vc.x * tx + vc.z * worldRadius) / (vc.z * tx - vc.x * worldRadius);

    const float ty = sqrt(max(vc.y * vc.y + vc.z * vc.z - r2, 1e-12f));
    const float minNdcY = proj11 * (vc.y * ty - vc.z * worldRadius) / (vc.z * ty + vc.y * worldRadius);
    const float maxNdcY = proj11 * (vc.y * ty + vc.z * worldRadius) / (vc.z * ty - vc.y * worldRadius);

    if (maxNdcX < -1.0f || minNdcX > 1.0f || maxNdcY < -1.0f || minNdcY > 1.0f) {
        outFullyInsideScreen = false;
        outPxRect = uint4(0u, 0u, 0u, 0u);
        outMaxExtentPx = 0.0f;
        return false;
    }

    outFullyInsideScreen = (minNdcX >= -1.0f && maxNdcX <= 1.0f && minNdcY >= -1.0f && maxNdcY <= 1.0f);
    outMaxExtentPx = max(
        (maxNdcX - minNdcX) * 0.5f * float(screenW),
        (maxNdcY - minNdcY) * 0.5f * float(screenH));

    const float u0 = saturate(minNdcX * 0.5f + 0.5f);
    const float u1 = saturate(maxNdcX * 0.5f + 0.5f);
    const float v0 = saturate(-maxNdcY * 0.5f + 0.5f);
    const float v1 = saturate(-minNdcY * 0.5f + 0.5f);

    const uint x0 = min(uint(floor(u0 * float(screenW))), screenW - 1u);
    const uint x1 = min(uint(floor(u1 * float(screenW))), screenW - 1u);
    const uint y0 = min(uint(floor(v0 * float(screenH))), screenH - 1u);
    const uint y1 = min(uint(floor(v1 * float(screenH))), screenH - 1u);
    outPxRect = uint4(x0, y0, max(x0, x1), max(y0, y1));
    return true;
}

bool IsOccludedByHzb(
    Texture2D<float> hzb,
    uint mipCount,
    uint screenW,
    uint screenH,
    uint4 pxRect,
    float sphereMaxRevZ)
{
    const uint span = max(pxRect.z - pxRect.x, pxRect.w - pxRect.y);
    const uint maxMip = max(1u, mipCount) - 1u;
    const uint mip = (span == 0u) ? 0u : min(uint(firstbithigh(span)) + 1u, maxMip);
    const uint mipW = max(1u, screenW >> mip);
    const uint mipH = max(1u, screenH >> mip);
    const uint x0 = min(pxRect.x >> mip, mipW - 1u);
    const uint x1 = min(pxRect.z >> mip, mipW - 1u);
    const uint y0 = min(pxRect.y >> mip, mipH - 1u);
    const uint y1 = min(pxRect.w >> mip, mipH - 1u);

    const float occZ = min(
        min(hzb.Load(int3(x0, y0, mip)), hzb.Load(int3(x1, y0, mip))),
        min(hzb.Load(int3(x0, y1, mip)), hzb.Load(int3(x1, y1, mip))));
    return sphereMaxRevZ < occZ;
}

bool IsClusterBackfaceCulled(
    NaniteCluster cl,
    NaniteInstanceData inst,
    ConstantBuffer<NaniteFrameConstants> fc)
{
    if (fc.enableConeCull == 0u || (inst.flags & NANITE_INSTANCE_FLAG_DOUBLE_SIDED) != 0u || cl.coneCutoff >= 1.0f) {
        return false;
    }

    const float3 r0 = inst.worldMatrix[0].xyz;
    const float3 r1 = inst.worldMatrix[1].xyz;
    const float3 r2 = inst.worldMatrix[2].xyz;
    const float sxSq = dot(r0, r0);
    const float sySq = dot(r1, r1);
    const float szSq = dot(r2, r2);
    const float minScale = sqrt(max(min(sxSq, min(sySq, szSq)), 0.0f));
    const float maxScaleSq = max(sxSq, max(sySq, szSq));
    const float maxScale = sqrt(maxScaleSq);
    const float shearEps = maxScaleSq * 1e-3f + 1e-6f;
    const bool isOrthogonal =
        abs(dot(r0, r1)) <= shearEps &&
        abs(dot(r0, r2)) <= shearEps &&
        abs(dot(r1, r2)) <= shearEps;
    const bool isUniformScale = isOrthogonal && (maxScale <= minScale * 1.01f);
    if (!isUniformScale) {
        return false;
    }

    const float3 worldApex = mul(float4(cl.coneApex, 1.0f), inst.worldMatrix).xyz;
    const float3 worldAxisRaw = mul(float4(cl.coneAxis, 0.0f), inst.normalMatrix).xyz;
    const float axisLenSq = dot(worldAxisRaw, worldAxisRaw);
    const float3 apexToCam = worldApex - fc.cameraPos.xyz;
    const float distSq = dot(apexToCam, apexToCam);
    if (axisLenSq > 1e-10f && distSq > 1e-10f) {
        const float3 worldAxis = worldAxisRaw * rsqrt(axisLenSq);
        const float3 viewDir = apexToCam * rsqrt(distSq);
        return dot(viewDir, worldAxis) >= cl.coneCutoff;
    }
    return false;
}

void WavePushCandidateItem(
    RWStructuredBuffer<uint> counters,
    uint counterIdx,
    RWStructuredBuffer<NaniteCandidateItem> dstQueue,
    uint capacity,
    bool active,
    NaniteCandidateItem item)
{
    const uint count = WaveActiveCountBits(active);
    if (count == 0u) {
        return;
    }
    uint baseOffset = 0u;
    if (WaveIsFirstLane()) {
        InterlockedAdd(counters[counterIdx], count, baseOffset);
    }
    baseOffset = WaveReadLaneFirst(baseOffset) + WavePrefixCountBits(active);
    if (active && baseOffset < capacity) {
        dstQueue[baseOffset] = item;
    }
}

void WavePushUintItem(
    RWStructuredBuffer<uint> counters,
    uint counterIdx,
    RWStructuredBuffer<uint> dstQueue,
    uint capacity,
    bool active,
    uint value)
{
    const uint count = WaveActiveCountBits(active);
    if (count == 0u) {
        return;
    }
    uint baseOffset = 0u;
    if (WaveIsFirstLane()) {
        InterlockedAdd(counters[counterIdx], count, baseOffset);
    }
    baseOffset = WaveReadLaneFirst(baseOffset) + WavePrefixCountBits(active);
    if (active && baseOffset < capacity) {
        dstQueue[baseOffset] = value;
    }
}

void ClassifyAndEmitCluster(
    uint clusterIndex,
    uint instanceIndex,
    bool performCutAndFrustumCone,
    ConstantBuffer<NaniteFrameConstants> fc,
    ConstantBuffer<NaniteQueueTable> qt,
    StructuredBuffer<NaniteCluster> clusters,
    StructuredBuffer<NaniteGroup> groups,
    StructuredBuffer<NaniteInstanceData> instances,
    StructuredBuffer<uint> groupResidency,
    RWStructuredBuffer<uint> pageRequests,
    RWStructuredBuffer<uint> counters,
    Texture2D<float> hzbTex)
{
    bool survived = false;
    bool occludedToPhase2 = false;
    bool crossesNear = true;
    float maxExtentPx = 1e6f;
    uint instFlags = 0u;
    uint triCount = 0u;

    if (clusterIndex != 0xFFFFFFFFu) {
        const NaniteCluster cl = clusters[clusterIndex];
        const NaniteInstanceData inst = instances[instanceIndex];
        instFlags = inst.flags;
        triCount = (cl.countsAndDepth >> 8u) & 0xFFu;

        bool passCut = true;
        if (performCutAndFrustumCone && cl.refinedGroup >= 0) {
            const NaniteGroup refGrp = groups[uint(cl.refinedGroup)];
            const float3 refWc = mul(float4(refGrp.center, 1.0f), inst.worldMatrix).xyz;
            const float refWr = refGrp.radius * inst.boundScale;
            const float refErr = ComputeBoundsErrorPx(refWc, refWr, refGrp.error, inst.boundScale, fc);
            if (refErr > fc.errorThresholdPx) {
                if (groupResidency[uint(cl.refinedGroup)] != 0u) {
                    passCut = false; // finer child group is resident and will render instead
                } else {
                    const uint prio = clamp(uint(refErr * 1024.0f), 1u, 0x7FFFFFFFu);
                    InterlockedMax(pageRequests[refGrp.pageId], prio);
                }
            }
        }

        if (passCut) {
            const float3 wc = mul(float4(cl.center, 1.0f), inst.worldMatrix).xyz;
            const float wr = cl.radius * inst.boundScale;

            bool passCull = true;
            if (performCutAndFrustumCone) {
                if (fc.enableFrustumCull != 0u && !IsSphereInFrustum(wc, wr, fc)) {
                    passCull = false;
                }
                if (passCull && IsClusterBackfaceCulled(cl, inst, fc)) {
                    passCull = false;
                }
                if (!passCull) {
                    InterlockedAdd(counters[COUNTER_CULLED_FRUSTUM_CONE], 1u);
                }
            }

            if (passCull) {
                uint4 pxRect = uint4(0u, 0u, 0u, 0u);
                float maxRevZ = 1.0f;
                bool fullyInside = false;

                if (qt.phaseIndex == 0u) {
                    if (fc.enableHzbCull != 0u && fc.hasValidPrevHzb != 0u) {
                        uint4 prevRect = uint4(0u, 0u, 0u, 0u);
                        float prevMaxRevZ = 1.0f;
                        float prevExt = 0.0f;
                        bool prevNear = true;
                        bool prevInside = false;
                        const bool prevOnScreen = ProjectSphereScreenRect(
                            wc, wr, fc.prevView, fc.prevProj00, fc.prevProj11, fc.prevZNear,
                            fc.screenWidth, fc.screenHeight,
                            prevRect, prevMaxRevZ, prevExt, prevNear, prevInside);
                        if (prevOnScreen && !prevNear && prevInside &&
                            IsOccludedByHzb(hzbTex, fc.hzbMipCount, fc.screenWidth, fc.screenHeight, prevRect, prevMaxRevZ)) {
                            occludedToPhase2 = true;
                        }
                    }

                    if (!occludedToPhase2) {
                        ProjectSphereScreenRect(
                            wc, wr, fc.view, fc.proj00, fc.proj11, fc.zNear,
                            fc.screenWidth, fc.screenHeight,
                            pxRect, maxRevZ, maxExtentPx, crossesNear, fullyInside);
                        survived = true;
                    }
                } else {
                    const bool onScreen = ProjectSphereScreenRect(
                        wc, wr, fc.view, fc.proj00, fc.proj11, fc.zNear,
                        fc.screenWidth, fc.screenHeight,
                        pxRect, maxRevZ, maxExtentPx, crossesNear, fullyInside);
                    if (fc.enableHzbCull != 0u && onScreen && !crossesNear &&
                        IsOccludedByHzb(hzbTex, fc.hzbMipCount, fc.screenWidth, fc.screenHeight, pxRect, maxRevZ)) {
                        InterlockedAdd(counters[COUNTER_CULLED_HZB], 1u);
                    } else if (onScreen || crossesNear) {
                        survived = true;
                    }
                }
            }
        }
    }

    // Defer Phase 1 HZB-occluded clusters to Phase 2
    RWStructuredBuffer<NaniteCandidateItem> phase2Clusters = ResourceDescriptorHeap[qt.phase2ClustersUavIndex];
    WavePushCandidateItem(
        counters,
        COUNTER_PHASE2_CLUSTERS,
        phase2Clusters,
        fc.maxPhase2ClusterCapacity,
        occludedToPhase2,
        MakeCandidateItem(clusterIndex, instanceIndex));

    // Allocate unified VisibleCluster slot for all surviving clusters
    const uint visWaveCount = WaveActiveCountBits(survived);
    uint visBase = 0u;
    uint visTriSum = WaveActiveSum(survived ? triCount : 0u);
    if (WaveIsFirstLane()) {
        if (visWaveCount > 0u) {
            InterlockedAdd(counters[COUNTER_VISIBLE_CLUSTERS], visWaveCount, visBase);
        }
        if (visTriSum > 0u) {
            InterlockedAdd(counters[COUNTER_VISIBLE_TRIANGLES], visTriSum);
        }
    }
    const uint visSlot = WaveReadLaneFirst(visBase) + WavePrefixCountBits(survived);
    const bool validVisSlot = survived && (visSlot < fc.maxVisibleClusterCapacity);
    if (validVisSlot) {
        RWStructuredBuffer<NaniteVisibleCluster> visibleClusters = ResourceDescriptorHeap[qt.visibleClustersUavIndex];
        visibleClusters[visSlot] = MakeVisibleCluster(clusterIndex, instanceIndex);
    }

    const bool isBlend = validVisSlot && ((instFlags & NANITE_INSTANCE_FLAG_ALPHA_BLEND) != 0u);
    const bool isMask = validVisSlot && !isBlend && ((instFlags & NANITE_INSTANCE_FLAG_ALPHA_MASK) != 0u);
    const bool isOpaque = validVisSlot && !isBlend && !isMask;
    const bool useSw = isOpaque && (fc.enableSwRaster != 0u) && !crossesNear && (maxExtentPx <= fc.swMaxExtentPx);
    const bool useHw = isOpaque && !useSw;

    RWStructuredBuffer<uint> hwQueue = ResourceDescriptorHeap[qt.hwQueueUavIndex];
    RWStructuredBuffer<uint> swQueue = ResourceDescriptorHeap[qt.swQueueUavIndex];
    RWStructuredBuffer<uint> maskQueue = ResourceDescriptorHeap[qt.alphaMaskQueueUavIndex];
    RWStructuredBuffer<uint> blendQueue = ResourceDescriptorHeap[qt.alphaBlendQueueUavIndex];

    const uint hwCounter = (qt.phaseIndex == 0u) ? COUNTER_PHASE1_HW : COUNTER_PHASE2_HW;
    const uint swCounter = (qt.phaseIndex == 0u) ? COUNTER_PHASE1_SW : COUNTER_PHASE2_SW;
    const uint maskCounter = (qt.phaseIndex == 0u) ? COUNTER_PHASE1_ALPHA_MASK : COUNTER_PHASE2_ALPHA_MASK;

    WavePushUintItem(counters, hwCounter, hwQueue, fc.maxDrawQueueCapacity, useHw, visSlot);
    WavePushUintItem(counters, swCounter, swQueue, fc.maxDrawQueueCapacity, useSw, visSlot);
    WavePushUintItem(counters, maskCounter, maskQueue, fc.maxDrawQueueCapacity, isMask, visSlot);
    WavePushUintItem(counters, COUNTER_ALPHA_BLEND, blendQueue, fc.maxDrawQueueCapacity, isBlend, visSlot);
}

// -----------------------------------------------------------------------------
// Entry 1: Clear per-frame counters and page requests
// -----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void ClearFrameCS(uint3 dtid : SV_DispatchThreadID) {
    // auxUavIndex carries totalPages here
    if (dtid.x < 20u) {
        RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
        counters[dtid.x] = 0u;
    }
    if (dtid.x < auxUavIndex) {
        RWStructuredBuffer<uint> pageRequests = ResourceDescriptorHeap[pageRequestsUavIndex];
        pageRequests[dtid.x] = 0u;
    }
}

// -----------------------------------------------------------------------------
// Entry 2: Reset traversal frontier counters before Phase 2
// -----------------------------------------------------------------------------
[numthreads(1, 1, 1)]
void ResetPhase2QueuesCS() {
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
    counters[COUNTER_BVH_QUEUE_A] = 0u;
    counters[COUNTER_BVH_QUEUE_B] = 0u;
    counters[COUNTER_CANDIDATE_GROUPS] = 0u;
}

// -----------------------------------------------------------------------------
// Entry 3: Phase 1 Instance Culling -> BvhQueueA or Phase2Instances
// -----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void InstanceCullCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<NaniteFrameConstants> fc = ResourceDescriptorHeap[naniteCbvIndex];
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];

    const uint instIdx = dtid.x;
    bool visible = (instIdx < fc.instanceCount);
    bool occludedToPhase2 = false;
    uint levelMask = 0u;

    NaniteInstanceData inst = (NaniteInstanceData)0;
    NanitePrimitiveInfo primInfo = (NanitePrimitiveInfo)0;

    if (visible) {
        StructuredBuffer<NaniteInstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];
        StructuredBuffer<NanitePrimitiveInfo> primInfos = ResourceDescriptorHeap[primInfoSrvIndex];
        inst = instances[instIdx];
        primInfo = primInfos[inst.primitiveIndex];
        if (primInfo.bvhLevelCount == 0u) {
            visible = false;
        }
    }

    if (visible && fc.enableFrustumCull != 0u && !IsSphereInFrustum(inst.worldCenter, inst.worldRadius, fc)) {
        visible = false;
        InterlockedAdd(counters[COUNTER_CULLED_FRUSTUM_CONE], 1u);
    }

    if (visible && fc.enableHzbCull != 0u && fc.hasValidPrevHzb != 0u) {
        Texture2D<float> prevHzb = ResourceDescriptorHeap[hzbSrvIndex];
        uint4 prevRect = uint4(0u, 0u, 0u, 0u);
        float prevMaxRevZ = 1.0f;
        float prevExt = 0.0f;
        bool prevNear = true;
        bool prevInside = false;
        const bool onPrev = ProjectSphereScreenRect(
            inst.worldCenter, inst.worldRadius, fc.prevView, fc.prevProj00, fc.prevProj11, fc.prevZNear,
            fc.screenWidth, fc.screenHeight,
            prevRect, prevMaxRevZ, prevExt, prevNear, prevInside);
        if (onPrev && !prevNear && prevInside &&
            IsOccludedByHzb(prevHzb, fc.hzbMipCount, fc.screenWidth, fc.screenHeight, prevRect, prevMaxRevZ)) {
            occludedToPhase2 = true;
            visible = false;
        }
    }

    RWStructuredBuffer<uint> phase2Instances = ResourceDescriptorHeap[phase2ItemsUavIndex];
    WavePushUintItem(counters, COUNTER_PHASE2_INSTANCES, phase2Instances, fc.instanceCount, occludedToPhase2, instIdx);

    if (visible) {
        StructuredBuffer<NaniteBvhNode> bvhNodes = ResourceDescriptorHeap[bvhNodesSrvIndex];
        const uint maxLevels = min(primInfo.bvhLevelCount, 32u);
        for (uint lvl = 0u; lvl < maxLevels; ++lvl) {
            const NaniteBvhNode rootNode = bvhNodes[primInfo.bvhNodeOffset + lvl];
            const float3 wc = mul(float4(rootNode.center, 1.0f), inst.worldMatrix).xyz;
            const float wr = rootNode.radius * inst.boundScale;
            if (ComputeBoundsErrorPx(wc, wr, rootNode.error, inst.boundScale, fc) > fc.errorThresholdPx) {
                levelMask |= (1u << lvl);
            }
        }
    }

    const uint myPush = countbits(levelMask);
    const uint waveTotal = WaveActiveSum(myPush);
    uint waveBase = 0u;
    if (WaveIsFirstLane() && waveTotal > 0u) {
        InterlockedAdd(counters[COUNTER_BVH_QUEUE_A], waveTotal, waveBase);
    }
    uint writeIdx = WaveReadLaneFirst(waveBase) + WavePrefixSum(myPush);
    RWStructuredBuffer<NaniteCandidateItem> queueA = ResourceDescriptorHeap[queueAUavIndex];
    while (levelMask != 0u) {
        const uint lvl = firstbitlow(levelMask);
        levelMask &= (levelMask - 1u);
        if (writeIdx < fc.maxBvhQueueCapacity) {
            queueA[writeIdx] = MakeCandidateItem(primInfo.bvhNodeOffset + lvl, instIdx);
        }
        ++writeIdx;
    }
}

// -----------------------------------------------------------------------------
// Entry 4: Phase 2 Instance Culling -> appends to Phase2BvhQueue (QueueA)
// -----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void Phase2InstanceCullCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<NaniteFrameConstants> fc = ResourceDescriptorHeap[naniteCbvIndex];
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
    const uint phase2InstCount = min(counters[COUNTER_PHASE2_INSTANCES], fc.instanceCount);

    bool visible = (dtid.x < phase2InstCount);
    uint instIdx = 0u;
    uint levelMask = 0u;
    NaniteInstanceData inst = (NaniteInstanceData)0;
    NanitePrimitiveInfo primInfo = (NanitePrimitiveInfo)0;

    if (visible) {
        StructuredBuffer<uint> phase2Instances = ResourceDescriptorHeap[phase2ItemsUavIndex];
        StructuredBuffer<NaniteInstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];
        StructuredBuffer<NanitePrimitiveInfo> primInfos = ResourceDescriptorHeap[primInfoSrvIndex];
        instIdx = phase2Instances[dtid.x];
        inst = instances[instIdx];
        primInfo = primInfos[inst.primitiveIndex];

        if (fc.enableHzbCull != 0u) {
            Texture2D<float> currHzb = ResourceDescriptorHeap[hzbSrvIndex];
            uint4 rect = uint4(0u, 0u, 0u, 0u);
            float maxRevZ = 1.0f;
            float ext = 0.0f;
            bool nearClip = true;
            bool inside = false;
            const bool onScreen = ProjectSphereScreenRect(
                inst.worldCenter, inst.worldRadius, fc.view, fc.proj00, fc.proj11, fc.zNear,
                fc.screenWidth, fc.screenHeight,
                rect, maxRevZ, ext, nearClip, inside);
            if (!onScreen || (!nearClip && IsOccludedByHzb(currHzb, fc.hzbMipCount, fc.screenWidth, fc.screenHeight, rect, maxRevZ))) {
                visible = false;
                InterlockedAdd(counters[COUNTER_CULLED_HZB], 1u);
            }
        }
    }

    if (visible) {
        StructuredBuffer<NaniteBvhNode> bvhNodes = ResourceDescriptorHeap[bvhNodesSrvIndex];
        const uint maxLevels = min(primInfo.bvhLevelCount, 32u);
        for (uint lvl = 0u; lvl < maxLevels; ++lvl) {
            const NaniteBvhNode rootNode = bvhNodes[primInfo.bvhNodeOffset + lvl];
            const float3 wc = mul(float4(rootNode.center, 1.0f), inst.worldMatrix).xyz;
            const float wr = rootNode.radius * inst.boundScale;
            if (ComputeBoundsErrorPx(wc, wr, rootNode.error, inst.boundScale, fc) > fc.errorThresholdPx) {
                levelMask |= (1u << lvl);
            }
        }
    }

    const uint myPush = countbits(levelMask);
    const uint waveTotal = WaveActiveSum(myPush);
    uint waveBase = 0u;
    if (WaveIsFirstLane() && waveTotal > 0u) {
        InterlockedAdd(counters[COUNTER_PHASE2_BVH_NODES], waveTotal, waveBase);
    }
    uint writeIdx = WaveReadLaneFirst(waveBase) + WavePrefixSum(myPush);
    // queueAUavIndex holds Phase2BvhQueue during this pass
    RWStructuredBuffer<NaniteCandidateItem> p2BvhQueue = ResourceDescriptorHeap[queueAUavIndex];
    while (levelMask != 0u) {
        const uint lvl = firstbitlow(levelMask);
        levelMask &= (levelMask - 1u);
        if (writeIdx < fc.maxBvhQueueCapacity) {
            p2BvhQueue[writeIdx] = MakeCandidateItem(primInfo.bvhNodeOffset + lvl, instIdx);
        }
        ++writeIdx;
    }
}

// -----------------------------------------------------------------------------
// Entry 5: Ping-Pong Breadth-First BVH Traversal
// -----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void BvhTraverseCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<NaniteFrameConstants> fc = ResourceDescriptorHeap[naniteCbvIndex];
    ConstantBuffer<NaniteQueueTable> qt = ResourceDescriptorHeap[auxUavIndex];
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];

    // qt.indirectSlot: 0 = read QueueA -> write QueueB; 1 = read QueueB -> write QueueA; 2 = read Phase2Bvh -> write QueueA
    uint inCounterIdx = COUNTER_BVH_QUEUE_A;
    uint outCounterIdx = COUNTER_BVH_QUEUE_B;
    uint inQueueUav = queueAUavIndex;
    uint outQueueUav = queueBUavIndex;
    if (qt.activeQueueIsB == 1u) {
        inCounterIdx = COUNTER_BVH_QUEUE_B;
        outCounterIdx = COUNTER_BVH_QUEUE_A;
        inQueueUav = queueBUavIndex;
        outQueueUav = queueAUavIndex;
    } else if (qt.activeQueueIsB == 2u) {
        inCounterIdx = COUNTER_PHASE2_BVH_NODES;
        outCounterIdx = COUNTER_BVH_QUEUE_A;
        inQueueUav = qt.phase2BvhQueueUavIndex;
        outQueueUav = queueAUavIndex;
    }

    const uint inCount = min(counters[inCounterIdx], fc.maxBvhQueueCapacity);
    bool active = (dtid.x < inCount);

    NaniteCandidateItem item = { 0u, 0u };
    NaniteBvhNode node = (NaniteBvhNode)0;
    NaniteInstanceData inst = (NaniteInstanceData)0;
    bool occludedToPhase2 = false;
    bool emitLeafGroup = false;
    uint childPushMask = 0u;

    if (active) {
        RWStructuredBuffer<NaniteCandidateItem> inQueue = ResourceDescriptorHeap[inQueueUav];
        StructuredBuffer<NaniteBvhNode> bvhNodes = ResourceDescriptorHeap[bvhNodesSrvIndex];
        StructuredBuffer<NaniteInstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];

        item = inQueue[dtid.x];
        node = bvhNodes[item.itemIndex];
        inst = instances[item.instanceIndex];

        const float3 wc = mul(float4(node.center, 1.0f), inst.worldMatrix).xyz;
        const float wr = node.radius * inst.boundScale;

        if (ComputeBoundsErrorPx(wc, wr, node.error, inst.boundScale, fc) <= fc.errorThresholdPx) {
            active = false;
        }
        if (active && fc.enableFrustumCull != 0u && !IsSphereInFrustum(wc, wr, fc)) {
            active = false;
        }
        if (active && fc.enableHzbCull != 0u) {
            Texture2D<float> hzbTex = ResourceDescriptorHeap[hzbSrvIndex];
            if (qt.phaseIndex == 0u) {
                if (fc.hasValidPrevHzb != 0u) {
                    uint4 pr = uint4(0u, 0u, 0u, 0u);
                    float pz = 1.0f;
                    float pe = 0.0f;
                    bool pn = true;
                    bool pi = false;
                    const bool onPrev = ProjectSphereScreenRect(
                        wc, wr, fc.prevView, fc.prevProj00, fc.prevProj11, fc.prevZNear,
                        fc.screenWidth, fc.screenHeight, pr, pz, pe, pn, pi);
                    if (onPrev && !pn && pi &&
                        IsOccludedByHzb(hzbTex, fc.hzbMipCount, fc.screenWidth, fc.screenHeight, pr, pz)) {
                        occludedToPhase2 = true;
                        active = false;
                    }
                }
            } else {
                uint4 cr = uint4(0u, 0u, 0u, 0u);
                float cz = 1.0f;
                float ce = 0.0f;
                bool cn = true;
                bool ci = false;
                const bool onCurr = ProjectSphereScreenRect(
                    wc, wr, fc.view, fc.proj00, fc.proj11, fc.zNear,
                    fc.screenWidth, fc.screenHeight, cr, cz, ce, cn, ci);
                if (!onCurr || (!cn && IsOccludedByHzb(hzbTex, fc.hzbMipCount, fc.screenWidth, fc.screenHeight, cr, cz))) {
                    active = false;
                }
            }
        }
    }

    RWStructuredBuffer<NaniteCandidateItem> p2BvhQueue = ResourceDescriptorHeap[qt.phase2BvhQueueUavIndex];
    WavePushCandidateItem(
        counters,
        COUNTER_PHASE2_BVH_NODES,
        p2BvhQueue,
        fc.maxBvhQueueCapacity,
        occludedToPhase2,
        item);

    if (active) {
        if (node.group >= 0) {
            StructuredBuffer<uint> groupResidency = ResourceDescriptorHeap[groupResidencySrvIndex];
            if (groupResidency[uint(node.group)] != 0u) {
                emitLeafGroup = true;
            }
        } else {
            const uint cc = min(node.childCount, 32u);
            childPushMask = (cc == 32u) ? 0xFFFFFFFFu : ((1u << cc) - 1u);
        }
    }

    RWStructuredBuffer<NaniteCandidateItem> candGroups = ResourceDescriptorHeap[candidateGroupsUavIndex];
    WavePushCandidateItem(
        counters,
        COUNTER_CANDIDATE_GROUPS,
        candGroups,
        fc.maxCandidateGroupCapacity,
        emitLeafGroup,
        MakeCandidateItem(uint(max(node.group, 0)), item.instanceIndex));

    const uint myChildren = countbits(childPushMask);
    const uint waveTotal = WaveActiveSum(myChildren);
    uint waveBase = 0u;
    if (WaveIsFirstLane() && waveTotal > 0u) {
        InterlockedAdd(counters[outCounterIdx], waveTotal, waveBase);
    }
    uint writeIdx = WaveReadLaneFirst(waveBase) + WavePrefixSum(myChildren);
    RWStructuredBuffer<NaniteCandidateItem> outQueue = ResourceDescriptorHeap[outQueueUav];
    while (childPushMask != 0u) {
        const uint c = firstbitlow(childPushMask);
        childPushMask &= (childPushMask - 1u);
        if (writeIdx < fc.maxBvhQueueCapacity) {
            outQueue[writeIdx] = MakeCandidateItem(node.childOffset + c, item.instanceIndex);
        }
        ++writeIdx;
    }
}

// -----------------------------------------------------------------------------
// Entry 6: Group Cut & Cluster Classification (1 threadgroup per CandidateGroup)
// -----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void GroupCutAndClassifyCS(uint3 gid : SV_GroupID, uint gtid : SV_GroupThreadID) {
    ConstantBuffer<NaniteFrameConstants> fc = ResourceDescriptorHeap[naniteCbvIndex];
    ConstantBuffer<NaniteQueueTable> qt = ResourceDescriptorHeap[auxUavIndex];
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];

    const uint candCount = min(counters[COUNTER_CANDIDATE_GROUPS], fc.maxCandidateGroupCapacity);
    const uint groupSlot = gid.y * 65535u + gid.x;
    if (groupSlot >= candCount) {
        return;
    }

    RWStructuredBuffer<NaniteCandidateItem> candGroups = ResourceDescriptorHeap[candidateGroupsUavIndex];
    const NaniteCandidateItem cand = candGroups[groupSlot];

    StructuredBuffer<NaniteGroup> groups = ResourceDescriptorHeap[groupsSrvIndex];
    const NaniteGroup grp = groups[cand.itemIndex];
    const uint clusterCount = grp.clusterCountAndDepth & 0xFFFFu;

    RWStructuredBuffer<uint> pageRequests = ResourceDescriptorHeap[pageRequestsUavIndex];
    if (gtid == 0u) {
        InterlockedOr(pageRequests[grp.pageId], 0x80000000u);
    }

    const uint clusterIdx = (gtid < clusterCount) ? (grp.clusterOffset + gtid) : 0xFFFFFFFFu;

    StructuredBuffer<NaniteCluster> clusters = ResourceDescriptorHeap[clustersSrvIndex];
    StructuredBuffer<NaniteInstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];
    StructuredBuffer<uint> groupResidency = ResourceDescriptorHeap[groupResidencySrvIndex];
    Texture2D<float> hzbTex = ResourceDescriptorHeap[hzbSrvIndex];

    ClassifyAndEmitCluster(
        clusterIdx,
        cand.instanceIndex,
        true,
        fc,
        qt,
        clusters,
        groups,
        instances,
        groupResidency,
        pageRequests,
        counters,
        hzbTex);
}

// -----------------------------------------------------------------------------
// Entry 7: Phase 2 Cluster Catch-up Culling (for Phase 1 HZB-occluded clusters)
// -----------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void Phase2ClusterCullCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<NaniteFrameConstants> fc = ResourceDescriptorHeap[naniteCbvIndex];
    ConstantBuffer<NaniteQueueTable> qt = ResourceDescriptorHeap[auxUavIndex];
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];

    const uint p2Count = min(counters[COUNTER_PHASE2_CLUSTERS], fc.maxPhase2ClusterCapacity);
    uint clusterIdx = 0xFFFFFFFFu;
    uint instIdx = 0u;
    if (dtid.x < p2Count) {
        RWStructuredBuffer<NaniteCandidateItem> p2Clusters = ResourceDescriptorHeap[qt.phase2ClustersUavIndex];
        const NaniteCandidateItem item = p2Clusters[dtid.x];
        clusterIdx = item.itemIndex;
        instIdx = item.instanceIndex;
    }

    StructuredBuffer<NaniteCluster> clusters = ResourceDescriptorHeap[clustersSrvIndex];
    StructuredBuffer<NaniteGroup> groups = ResourceDescriptorHeap[groupsSrvIndex];
    StructuredBuffer<NaniteInstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];
    StructuredBuffer<uint> groupResidency = ResourceDescriptorHeap[groupResidencySrvIndex];
    RWStructuredBuffer<uint> pageRequests = ResourceDescriptorHeap[pageRequestsUavIndex];
    Texture2D<float> hzbTex = ResourceDescriptorHeap[hzbSrvIndex];

    ClassifyAndEmitCluster(
        clusterIdx,
        instIdx,
        false, // already passed cut, frustum, and cone in Phase 1
        fc,
        qt,
        clusters,
        groups,
        instances,
        groupResidency,
        pageRequests,
        counters,
        hzbTex);
}

// -----------------------------------------------------------------------------
// Entry 8: Build ExecuteIndirect arguments from Counters
// -----------------------------------------------------------------------------
[numthreads(16, 1, 1)]
void BuildIndirectArgsCS(uint3 dtid : SV_DispatchThreadID, uint gtid : SV_GroupThreadID) {
    ConstantBuffer<NaniteFrameConstants> fc = ResourceDescriptorHeap[naniteCbvIndex];
    ConstantBuffer<NaniteQueueTable> qt = ResourceDescriptorHeap[auxUavIndex];
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];

    const uint slot = dtid.x;
    if (slot < 12u) {
        RWByteAddressBuffer indirectArgs = ResourceDescriptorHeap[qt.indirectArgsUavIndex];

        uint3 args = uint3(0u, 1u, 1u);
        if (slot == INDIRECT_BVH_A) {
            const uint c = min(counters[COUNTER_BVH_QUEUE_A], fc.maxBvhQueueCapacity);
            args = uint3((c + 63u) / 64u, 1u, 1u);
        } else if (slot == INDIRECT_BVH_B) {
            const uint c = min(counters[COUNTER_BVH_QUEUE_B], fc.maxBvhQueueCapacity);
            args = uint3((c + 63u) / 64u, 1u, 1u);
        } else if (slot == INDIRECT_GROUP_CUT) {
            const uint c = min(counters[COUNTER_CANDIDATE_GROUPS], fc.maxCandidateGroupCapacity);
            args = (c == 0u) ? uint3(0u, 1u, 1u) : uint3(min(c, 65535u), (c + 65534u) / 65535u, 1u);
        } else if (slot == INDIRECT_PHASE2_INSTANCES) {
            const uint c = min(counters[COUNTER_PHASE2_INSTANCES], fc.instanceCount);
            args = uint3((c + 63u) / 64u, 1u, 1u);
        } else if (slot == INDIRECT_PHASE2_CLUSTERS) {
            const uint c = min(counters[COUNTER_PHASE2_CLUSTERS], fc.maxPhase2ClusterCapacity);
            args = uint3((c + 63u) / 64u, 1u, 1u);
        } else {
            uint counterIdx = COUNTER_PHASE1_HW;
            if (slot == INDIRECT_PHASE1_HW)             counterIdx = COUNTER_PHASE1_HW;
            else if (slot == INDIRECT_PHASE1_SW)        counterIdx = COUNTER_PHASE1_SW;
            else if (slot == INDIRECT_PHASE1_ALPHA_MASK)counterIdx = COUNTER_PHASE1_ALPHA_MASK;
            else if (slot == INDIRECT_PHASE2_HW)        counterIdx = COUNTER_PHASE2_HW;
            else if (slot == INDIRECT_PHASE2_SW)        counterIdx = COUNTER_PHASE2_SW;
            else if (slot == INDIRECT_PHASE2_ALPHA_MASK)counterIdx = COUNTER_PHASE2_ALPHA_MASK;
            else if (slot == INDIRECT_ALPHA_BLEND)      counterIdx = COUNTER_ALPHA_BLEND;

            const uint c = min(counters[counterIdx], fc.maxDrawQueueCapacity);
            args = (c == 0u) ? uint3(0u, 1u, 1u) : uint3(min(c, 65535u), (c + 65534u) / 65535u, 1u);
        }

        indirectArgs.Store4(slot * 16u, uint4(args, 0u));
    }

    GroupMemoryBarrierWithGroupSync();
    if (gtid == 0u && qt.indirectSlot < 20u) {
        counters[qt.indirectSlot] = 0u;
    }
}

// Entry 9: Build Indirect arg specifically for Phase2BvhQueue -> INDIRECT_BVH_A slot
[numthreads(1, 1, 1)]
void BuildPhase2BvhArgCS() {
    ConstantBuffer<NaniteFrameConstants> fc = ResourceDescriptorHeap[naniteCbvIndex];
    ConstantBuffer<NaniteQueueTable> qt = ResourceDescriptorHeap[auxUavIndex];
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
    RWByteAddressBuffer indirectArgs = ResourceDescriptorHeap[qt.indirectArgsUavIndex];

    const uint c = min(counters[COUNTER_PHASE2_BVH_NODES], fc.maxBvhQueueCapacity);
    indirectArgs.Store4(INDIRECT_BVH_A * 16u, uint4((c + 63u) / 64u, 1u, 1u, 0u));
    counters[COUNTER_BVH_QUEUE_A] = 0u;
    counters[COUNTER_BVH_QUEUE_B] = 0u;
}

// -----------------------------------------------------------------------------
// Entry 10: Sort AlphaBlend draw queue back-to-front (deterministic key)
// -----------------------------------------------------------------------------
struct AlphaBlendSortItem {
    uint invDistBits;
    uint instanceIndex;
    uint clusterIndex;
    uint visSlot;
};

static const uint ALPHA_BLEND_SORT_MAX = 2048u;
groupshared AlphaBlendSortItem s_blendSort[ALPHA_BLEND_SORT_MAX];

bool AlphaBlendLess(AlphaBlendSortItem a, AlphaBlendSortItem b) {
    if (a.invDistBits != b.invDistBits) {
        return a.invDistBits < b.invDistBits;
    }
    if (a.instanceIndex != b.instanceIndex) {
        return a.instanceIndex < b.instanceIndex;
    }
    return a.clusterIndex < b.clusterIndex;
}

[numthreads(1024, 1, 1)]
void SortAlphaBlendCS(uint gtid : SV_GroupThreadID) {
    ConstantBuffer<NaniteFrameConstants> fc = ResourceDescriptorHeap[naniteCbvIndex];
    ConstantBuffer<NaniteQueueTable> qt = ResourceDescriptorHeap[auxUavIndex];
    RWStructuredBuffer<uint> counters = ResourceDescriptorHeap[countersUavIndex];
    RWStructuredBuffer<uint> blendQueue = ResourceDescriptorHeap[qt.alphaBlendQueueUavIndex];
    RWStructuredBuffer<NaniteVisibleCluster> visibleClusters = ResourceDescriptorHeap[qt.visibleClustersUavIndex];
    StructuredBuffer<NaniteCluster> clusters = ResourceDescriptorHeap[clustersSrvIndex];
    StructuredBuffer<NaniteInstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];

    const uint rawCount = min(counters[COUNTER_ALPHA_BLEND], fc.maxDrawQueueCapacity);
    const uint count = min(rawCount, ALPHA_BLEND_SORT_MAX);
    if (count <= 1u) {
        return;
    }

    uint sortN = 2u;
    while (sortN < count && sortN < ALPHA_BLEND_SORT_MAX) {
        sortN <<= 1u;
    }

    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint idx = gtid + pass * 1024u;
        if (idx < sortN) {
            AlphaBlendSortItem item;
            if (idx < count) {
                const uint visSlot = blendQueue[idx];
                const NaniteVisibleCluster vc = visibleClusters[visSlot];
                const NaniteCluster cl = clusters[vc.clusterIndex];
                const NaniteInstanceData inst = instances[vc.instanceIndex];
                const float3 wc = mul(float4(cl.center, 1.0f), inst.worldMatrix).xyz;
                const float3 diff = wc - fc.cameraPos.xyz;
                const float distSq = dot(diff, diff);

                item.invDistBits = ~asuint(distSq);
                item.instanceIndex = vc.instanceIndex;
                item.clusterIndex = vc.clusterIndex;
                item.visSlot = visSlot;
            } else {
                item.invDistBits = 0xFFFFFFFFu;
                item.instanceIndex = 0xFFFFFFFFu;
                item.clusterIndex = 0xFFFFFFFFu;
                item.visSlot = 0u;
            }
            s_blendSort[idx] = item;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint k = 2u; k <= sortN; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint i = gtid + pass * 1024u;
                if (i < sortN) {
                    const uint ixj = i ^ j;
                    if (ixj > i && ixj < sortN) {
                        const AlphaBlendSortItem a = s_blendSort[i];
                        const AlphaBlendSortItem b = s_blendSort[ixj];
                        const bool ascending = ((i & k) == 0u);
                        const bool shouldSwap = ascending ? AlphaBlendLess(b, a) : AlphaBlendLess(a, b);
                        if (shouldSwap) {
                            s_blendSort[i] = b;
                            s_blendSort[ixj] = a;
                        }
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint idx = gtid + pass * 1024u;
        if (idx < count) {
            blendQueue[idx] = s_blendSort[idx].visSlot;
        }
    }
}
