#include "nanite_common.hlsli"

cbuffer RootConstants : register(b0) {
    uint naniteCbvIndex;
    uint countersSrvIndex;
    uint blendQueueUavIndex;
    uint visibleClustersSrvIndex;
    uint clustersSrvIndex;
    uint instancesSrvIndex;
    uint srcKeysUavIndex;
    uint srcValsUavIndex;
    uint dstKeysUavIndex;
    uint dstValsUavIndex;
    uint histogramsUavIndex;
    uint sortIndirectArgsUavIndex;
    uint bitShift;
    uint reserved0;
    uint reserved1;
    uint reserved2;
};

static const uint RADIX_BLOCK_SIZE = 256u;
static const uint RADIX_BUCKETS    = 256u;
static const uint MAX_WAVES        = 16u;

groupshared uint  s_hist[RADIX_BUCKETS];
groupshared uint  s_waveSums[MAX_WAVES];
groupshared uint  s_waveOffsets[MAX_WAVES];
groupshared uint2 s_keys[RADIX_BLOCK_SIZE];
groupshared uint  s_vals[RADIX_BLOCK_SIZE];
groupshared uint  s_bucketStart[RADIX_BUCKETS];

uint ExtractDigit(uint2 key, uint shift) {
    const uint word = (shift < 32u) ? key.x : key.y;
    return (word >> (shift & 31u)) & 0xFFu;
}

uint BlockPrefixSum(uint val, uint gtid, out uint outTotal) {
    const uint laneCount = WaveGetLaneCount();
    const uint waveIdx = gtid / laneCount;
    const uint numWaves = RADIX_BLOCK_SIZE / laneCount;
    const uint lanePrefix = WavePrefixSum(val);
    const uint waveSum = WaveActiveSum(val);

    if (WaveIsFirstLane()) {
        s_waveSums[waveIdx] = waveSum;
    }
    GroupMemoryBarrierWithGroupSync();

    if (gtid < numWaves) {
        uint running = 0u;
        for (uint w = 0u; w < gtid; ++w) {
            running += s_waveSums[w];
        }
        s_waveOffsets[gtid] = running;
    }
    GroupMemoryBarrierWithGroupSync();

    outTotal = s_waveOffsets[numWaves - 1u] + s_waveSums[numWaves - 1u];
    return s_waveOffsets[waveIdx] + lanePrefix;
}

// -----------------------------------------------------------------------------
// Entry 1: Build indirect dispatch args (0 groups if count <= 1)
// -----------------------------------------------------------------------------
[numthreads(1, 1, 1)]
void RadixBuildArgsCS() {
    ConstantBuffer<NaniteFrameConstants> fc = ResourceDescriptorHeap[naniteCbvIndex];
    StructuredBuffer<uint> counters = ResourceDescriptorHeap[countersSrvIndex];
    RWByteAddressBuffer indirectArgs = ResourceDescriptorHeap[sortIndirectArgsUavIndex];

    const uint count = min(counters[COUNTER_ALPHA_BLEND], fc.maxDrawQueueCapacity);
    const uint numGroups = (count <= 1u) ? 0u : ((count + RADIX_BLOCK_SIZE - 1u) / RADIX_BLOCK_SIZE);
    indirectArgs.Store4(0u, uint4(numGroups, 1u, 1u, count));
}

// -----------------------------------------------------------------------------
// Entry 2: Build 64-bit deterministic sort keys (invDistBits, tieKey)
// -----------------------------------------------------------------------------
[numthreads(RADIX_BLOCK_SIZE, 1, 1)]
void RadixBuildKeysCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<NaniteFrameConstants> fc = ResourceDescriptorHeap[naniteCbvIndex];
    StructuredBuffer<uint> counters = ResourceDescriptorHeap[countersSrvIndex];
    RWStructuredBuffer<uint> blendQueue = ResourceDescriptorHeap[blendQueueUavIndex];
    StructuredBuffer<NaniteVisibleCluster> visibleClusters = ResourceDescriptorHeap[visibleClustersSrvIndex];
    StructuredBuffer<NaniteCluster> clusters = ResourceDescriptorHeap[clustersSrvIndex];
    StructuredBuffer<NaniteInstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];
    RWStructuredBuffer<uint2> dstKeys = ResourceDescriptorHeap[srcKeysUavIndex];
    RWStructuredBuffer<uint> dstVals = ResourceDescriptorHeap[srcValsUavIndex];

    const uint count = min(counters[COUNTER_ALPHA_BLEND], fc.maxDrawQueueCapacity);
    const uint idx = dtid.x;
    if (idx >= count) {
        return;
    }

    const uint visSlot = blendQueue[idx];
    const NaniteVisibleCluster vc = visibleClusters[visSlot];
    const NaniteCluster cl = clusters[vc.clusterIndex];
    const NaniteInstanceData inst = instances[vc.instanceIndex];

    const float3 wc = mul(float4(cl.center, 1.0f), inst.worldMatrix).xyz;
    const float3 diff = wc - fc.cameraPos.xyz;
    const float distSq = dot(diff, diff);

    const uint invDistBits = ~asuint(distSq);
    const uint tieKey =
        (((vc.instanceIndex & 0x7FFFu) << 17u) | (vc.clusterIndex & 0x1FFFFu)) ^
        ((vc.instanceIndex >> 15u) * 0x9E3779B1u);

    dstKeys[idx] = uint2(tieKey, invDistBits);
    dstVals[idx] = visSlot;
}

// -----------------------------------------------------------------------------
// Entry 3: Per-block 256-bucket histogram (layout: digit * numGroups + gid.x)
// -----------------------------------------------------------------------------
[numthreads(RADIX_BLOCK_SIZE, 1, 1)]
void RadixHistogramCS(uint3 gid : SV_GroupID, uint gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<NaniteFrameConstants> fc = ResourceDescriptorHeap[naniteCbvIndex];
    StructuredBuffer<uint> counters = ResourceDescriptorHeap[countersSrvIndex];
    RWStructuredBuffer<uint2> srcKeys = ResourceDescriptorHeap[srcKeysUavIndex];
    RWStructuredBuffer<uint> histograms = ResourceDescriptorHeap[histogramsUavIndex];

    s_hist[gtid] = 0u;
    GroupMemoryBarrierWithGroupSync();

    const uint count = min(counters[COUNTER_ALPHA_BLEND], fc.maxDrawQueueCapacity);
    const uint numGroups = (count + RADIX_BLOCK_SIZE - 1u) / RADIX_BLOCK_SIZE;
    if (dtid.x < count) {
        const uint digit = ExtractDigit(srcKeys[dtid.x], bitShift);
        InterlockedAdd(s_hist[digit], 1u);
    }
    GroupMemoryBarrierWithGroupSync();

    histograms[gtid * numGroups + gid.x] = s_hist[gtid];
}

// -----------------------------------------------------------------------------
// Entry 4: Exclusive prefix scan across all buckets and blocks
// -----------------------------------------------------------------------------
[numthreads(RADIX_BUCKETS, 1, 1)]
void RadixScanBucketsCS(uint gtid : SV_GroupThreadID) {
    ConstantBuffer<NaniteFrameConstants> fc = ResourceDescriptorHeap[naniteCbvIndex];
    StructuredBuffer<uint> counters = ResourceDescriptorHeap[countersSrvIndex];
    RWStructuredBuffer<uint> histograms = ResourceDescriptorHeap[histogramsUavIndex];

    const uint count = min(counters[COUNTER_ALPHA_BLEND], fc.maxDrawQueueCapacity);
    if (count <= 1u) {
        return;
    }
    const uint numGroups = (count + RADIX_BLOCK_SIZE - 1u) / RADIX_BLOCK_SIZE;

    uint running = 0u;
    for (uint g = 0u; g < numGroups; ++g) {
        const uint offset = gtid * numGroups + g;
        const uint c = histograms[offset];
        histograms[offset] = running;
        running += c;
    }

    uint totalAll = 0u;
    const uint bucketOffset = BlockPrefixSum(running, gtid, totalAll);

    for (uint g = 0u; g < numGroups; ++g) {
        histograms[gtid * numGroups + g] += bucketOffset;
    }
}

// -----------------------------------------------------------------------------
// Entry 5: Intra-block 8-step stable radix sort + coalesced global scatter
// -----------------------------------------------------------------------------
[numthreads(RADIX_BLOCK_SIZE, 1, 1)]
void RadixScatterCS(uint3 gid : SV_GroupID, uint gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<NaniteFrameConstants> fc = ResourceDescriptorHeap[naniteCbvIndex];
    StructuredBuffer<uint> counters = ResourceDescriptorHeap[countersSrvIndex];
    RWStructuredBuffer<uint2> srcKeys = ResourceDescriptorHeap[srcKeysUavIndex];
    RWStructuredBuffer<uint> srcVals = ResourceDescriptorHeap[srcValsUavIndex];
    RWStructuredBuffer<uint2> dstKeys = ResourceDescriptorHeap[dstKeysUavIndex];
    RWStructuredBuffer<uint> dstVals = ResourceDescriptorHeap[dstValsUavIndex];
    RWStructuredBuffer<uint> histograms = ResourceDescriptorHeap[histogramsUavIndex];

    const uint count = min(counters[COUNTER_ALPHA_BLEND], fc.maxDrawQueueCapacity);
    const uint numGroups = (count + RADIX_BLOCK_SIZE - 1u) / RADIX_BLOCK_SIZE;
    const uint blockBase = gid.x * RADIX_BLOCK_SIZE;
    const uint validCount = (count > blockBase) ? min(count - blockBase, RADIX_BLOCK_SIZE) : 0u;

    uint2 key = uint2(0u, 0u);
    uint val = 0u;
    uint digit = 0u;
    if (gtid < validCount) {
        key = srcKeys[dtid.x];
        val = srcVals[dtid.x];
        digit = ExtractDigit(key, bitShift);
    }

    // Stable 8-bit intra-block sort so elements are grouped by digit in s_keys/s_vals.
    [unroll]
    for (uint bit = 0u; bit < 8u; ++bit) {
        const uint isZero = (gtid < validCount && (((digit >> bit) & 1u) == 0u)) ? 1u : 0u;
        const uint isOne  = (gtid < validCount && (((digit >> bit) & 1u) == 1u)) ? 1u : 0u;

        uint totalZeros = 0u;
        uint totalOnes = 0u;
        const uint zeroRank = BlockPrefixSum(isZero, gtid, totalZeros);
        const uint oneRank  = BlockPrefixSum(isOne, gtid, totalOnes);

        if (gtid < validCount) {
            const uint dst = (isZero != 0u) ? zeroRank : (totalZeros + oneRank);
            s_keys[dst] = key;
            s_vals[dst] = val;
        }
        GroupMemoryBarrierWithGroupSync();

        if (gtid < validCount) {
            key = s_keys[gtid];
            val = s_vals[gtid];
            digit = ExtractDigit(key, bitShift);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (gtid < validCount) {
        const uint prevDigit = (gtid > 0u) ? ExtractDigit(s_keys[gtid - 1u], bitShift) : 0xFFFFFFFFu;
        if (digit != prevDigit) {
            s_bucketStart[digit] = gtid;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (gtid < validCount) {
        const uint localRank = gtid - s_bucketStart[digit];
        const uint globalDst = histograms[digit * numGroups + gid.x] + localRank;
        dstKeys[globalDst] = key;
        dstVals[globalDst] = val;
    }
}

// -----------------------------------------------------------------------------
// Entry 6: Write sorted visSlots back into m_alphaBlendQueue
// -----------------------------------------------------------------------------
[numthreads(RADIX_BLOCK_SIZE, 1, 1)]
void RadixWriteBackCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<NaniteFrameConstants> fc = ResourceDescriptorHeap[naniteCbvIndex];
    StructuredBuffer<uint> counters = ResourceDescriptorHeap[countersSrvIndex];
    RWStructuredBuffer<uint> srcVals = ResourceDescriptorHeap[srcValsUavIndex];
    RWStructuredBuffer<uint> blendQueue = ResourceDescriptorHeap[blendQueueUavIndex];

    const uint count = min(counters[COUNTER_ALPHA_BLEND], fc.maxDrawQueueCapacity);
    if (dtid.x < count) {
        blendQueue[dtid.x] = srcVals[dtid.x];
    }
}
