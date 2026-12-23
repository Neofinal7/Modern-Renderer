#pragma once

#include <DirectXMath.h>

#include <cstdint>

inline constexpr uint32_t kEternaPolyMaxVerticesPerCluster  = 64u;
inline constexpr uint32_t kEternaPolyMinTrianglesPerCluster = 32u;
inline constexpr uint32_t kEternaPolyMaxTrianglesPerCluster = 124u;
inline constexpr uint32_t kEternaPolyPartitionSize          = 16u;
inline constexpr uint32_t kEternaPolyBvhNodeWidth           = 8u;
inline constexpr uint32_t kEternaPolyPageSizeBytes          = 128u * 1024u; // 128 KB fixed virtual geometry pages
inline constexpr uint32_t kEternaPolyInvalidPageSlot        = UINT32_MAX;

enum EternaPolyInstanceFlags : uint32_t {
    kEternaPolyInstanceFlagNone         = 0u,
    kEternaPolyInstanceFlagFlipWinding  = 1u << 0,
    kEternaPolyInstanceFlagDoubleSided  = 1u << 1,
    kEternaPolyInstanceFlagAlphaMask    = 1u << 2,
    kEternaPolyInstanceFlagAlphaBlend   = 1u << 3,
    kEternaPolyInstanceFlagUniformScale = 1u << 4,
};

struct EternaPolyBvhNode {
    DirectX::XMFLOAT3 center;
    float radius;
    float error;
    int32_t group;       // >= 0 global group index if leaf, -1 if internal
    uint32_t childOffset; // global node index
    uint32_t childCount;
};
static_assert(sizeof(EternaPolyBvhNode) == 32, "EternaPolyBvhNode must be 32 bytes.");

struct EternaPolyGroup {
    DirectX::XMFLOAT3 center;
    float radius;
    float error;               // monotonic simplified error (FLT_MAX for terminal roots)
    uint32_t clusterOffset;    // global index into EternaPolyClusters[]
    uint32_t clusterCountAndDepth; // low 16: clusterCount, high 16: depth
    uint32_t pageId;           // virtual page owning this group's clusters & vertices
};
static_assert(sizeof(EternaPolyGroup) == 32, "EternaPolyGroup must be 32 bytes.");

struct EternaPolyCluster {
    DirectX::XMFLOAT3 center;
    float radius;
    DirectX::XMFLOAT3 coneApex;
    float coneCutoff;
    DirectX::XMFLOAT3 coneAxis;
    int32_t refinedGroup;          // global group index, or -1 for LOD0
    uint32_t pageId;
    uint32_t countsAndDepth;       // [0..7]=vertCount, [8..15]=triCount, [16..23]=depth, [24..31]=reserved
    uint32_t pageVertIdxByteOffset; // byte offset inside page to uint16_t[vertCount]
    uint32_t pageTriByteOffset;     // byte offset inside page to uint32_t[triCount] (i0 | i1<<8 | i2<<16)
};
static_assert(sizeof(EternaPolyCluster) == 64, "EternaPolyCluster must be 64 bytes.");

struct EternaPolyPrimitiveInfo {
    uint32_t bvhNodeOffset;
    uint32_t bvhLevelCount;
    uint32_t groupOffset;
    uint32_t groupCount;
    uint32_t clusterOffset;
    uint32_t clusterCount;
    uint32_t rootGroupIndex; // single terminal root group when unique, else UINT32_MAX
    uint32_t pad;
};
static_assert(sizeof(EternaPolyPrimitiveInfo) == 32, "EternaPolyPrimitiveInfo must be 32 bytes.");

struct EternaPolyInstanceData {
    DirectX::XMFLOAT4X4 worldMatrix;
    DirectX::XMFLOAT4X4 normalMatrix;
    DirectX::XMFLOAT3 posOffset;
    uint32_t materialIndex;
    DirectX::XMFLOAT3 posScale;
    uint32_t flags;
    DirectX::XMFLOAT3 worldCenter;
    float worldRadius;
    uint32_t primitiveIndex;
    float boundScale;
    uint32_t pad[2];
};
static_assert(sizeof(EternaPolyInstanceData) == 192, "EternaPolyInstanceData must be 192 bytes.");

struct EternaPolyCandidateItem {
    uint32_t itemIndex;
    uint32_t instanceIndex;
};
static_assert(sizeof(EternaPolyCandidateItem) == 8, "EternaPolyCandidateItem must be 8 bytes.");

struct EternaPolyVisibleCluster {
    uint32_t clusterIndex;
    uint32_t instanceIndex;
};
static_assert(sizeof(EternaPolyVisibleCluster) == 8, "EternaPolyVisibleCluster must be 8 bytes.");

struct alignas(16) EternaPolyFrameConstantsData {
    DirectX::XMFLOAT4X4 viewProj;
    DirectX::XMFLOAT4X4 view;
    DirectX::XMFLOAT4X4 prevViewProj;
    DirectX::XMFLOAT4X4 prevView;
    DirectX::XMFLOAT4 frustumPlanes[6];
    DirectX::XMFLOAT4 cameraPos;
    uint32_t screenWidth;
    uint32_t screenHeight;
    float proj00;
    float proj11;
    float zNear;
    float prevProj00;
    float prevProj11;
    float prevZNear;
    float errorThresholdPx;
    uint32_t hzbMipCount;
    uint32_t enableFrustumCull;
    uint32_t enableConeCull;
    uint32_t enableHzbCull;
    uint32_t enableSwRaster;
    float swMaxExtentPx;
    uint32_t maxBvhQueueCapacity;
    uint32_t maxCandidateGroupCapacity;
    uint32_t maxPhase2ClusterCapacity;
    uint32_t maxVisibleClusterCapacity;
    uint32_t maxDrawQueueCapacity;
    uint32_t instanceCount;
    uint32_t pageSizeBytes;
    uint32_t hasValidPrevHzb;
    uint32_t viewMode;
};
static_assert((sizeof(EternaPolyFrameConstantsData) % 16) == 0, "EternaPolyFrameConstantsData must be 16-byte aligned.");

enum EternaPolyCounterIndex : uint32_t {
    kCounterBvhQueueA = 0,
    kCounterBvhQueueB,
    kCounterCandidateGroups,
    kCounterPhase2Instances,
    kCounterPhase2BvhNodes,
    kCounterPhase2Clusters,
    kCounterVisibleClusters,
    kCounterPhase1Hw,
    kCounterPhase1Sw,
    kCounterPhase1AlphaMask,
    kCounterPhase2Hw,
    kCounterPhase2Sw,
    kCounterPhase2AlphaMask,
    kCounterAlphaBlend,
    kCounterCulledFrustumCone,
    kCounterCulledHzb,
    kCounterVisibleTriangles,
    kCounterSlotCount = 20,
};

enum EternaPolyIndirectArgSlot : uint32_t {
    kIndirectBvhA = 0,
    kIndirectBvhB,
    kIndirectGroupCut,
    kIndirectPhase2Instances,
    kIndirectPhase2Clusters,
    kIndirectPhase1Hw,
    kIndirectPhase1Sw,
    kIndirectPhase1AlphaMask,
    kIndirectPhase2Hw,
    kIndirectPhase2Sw,
    kIndirectPhase2AlphaMask,
    kIndirectAlphaBlend,
    kIndirectSlotCount = 12,
};

struct EternaPolyCullRootConstants {
    uint32_t eternaPolyCbvIndex;
    uint32_t instancesSrvIndex;
    uint32_t primInfoSrvIndex;
    uint32_t bvhNodesSrvIndex;
    uint32_t groupsSrvIndex;
    uint32_t clustersSrvIndex;
    uint32_t pageTableSrvIndex;
    uint32_t groupResidencySrvIndex;
    uint32_t pageRequestsUavIndex;
    uint32_t countersUavIndex;
    uint32_t queueAUavIndex;
    uint32_t queueBUavIndex;
    uint32_t candidateGroupsUavIndex;
    uint32_t phase2ItemsUavIndex; // phase2 instances OR phase2 clusters depending on pass
    uint32_t auxUavIndex;         // phase2 BVH OR visibleClusters / drawQueues bundle
    uint32_t hzbSrvIndex;
};
static_assert(sizeof(EternaPolyCullRootConstants) == 16 * sizeof(uint32_t), "Must be 16 DWORDs.");

struct EternaPolyQueueTable {
    uint32_t visibleClustersUavIndex;
    uint32_t hwQueueUavIndex;
    uint32_t swQueueUavIndex;
    uint32_t alphaMaskQueueUavIndex;
    uint32_t alphaBlendQueueUavIndex;
    uint32_t phase2ClustersUavIndex;
    uint32_t phase2BvhQueueUavIndex;
    uint32_t phase2InstancesUavIndex;
    uint32_t indirectArgsUavIndex;
    uint32_t phaseIndex;          // 0 = Phase 1, 1 = Phase 2
    uint32_t activeQueueIsB;      // 0 = read A write B, 1 = read B write A
    uint32_t indirectSlot;        // target slot or mode selector
};
static_assert(sizeof(EternaPolyQueueTable) == 48);

struct EternaPolyVisRasterRootConstants {
    uint32_t sceneCbvIndex;
    uint32_t eternaPolyCbvIndex;
    uint32_t pagePoolSrvIndex;
    uint32_t pageTableSrvIndex;
    uint32_t clustersSrvIndex;
    uint32_t instancesSrvIndex;
    uint32_t visibleClustersSrvIndex;
    uint32_t drawQueueSrvIndex;
    uint32_t materialsSrvIndex;
    uint32_t hwDepthSrvIndex;
    uint32_t swVisUavIndex;
    uint32_t hwVisUavIndex;
    uint32_t hzbMip0UavIndex;
    uint32_t countersSrvIndex;
    uint32_t counterIndex;
    uint32_t viewMode;
};
static_assert(sizeof(EternaPolyVisRasterRootConstants) == 16 * sizeof(uint32_t), "Must be 16 DWORDs.");

struct EternaPolyVisShadeRootConstants {
    uint32_t sceneCbvIndex;
    uint32_t eternaPolyCbvIndex;
    uint32_t pagePoolSrvIndex;
    uint32_t pageTableSrvIndex;
    uint32_t clustersSrvIndex;
    uint32_t groupsSrvIndex;
    uint32_t instancesSrvIndex;
    uint32_t visibleClustersSrvIndex;
    uint32_t materialsSrvIndex;
    uint32_t visIdSrvIndex;
    uint32_t depthSrvIndex;
    uint32_t hdrUavIndex;
    uint32_t swVisSrvIndex;
    uint32_t hwVisSrvIndex;
    uint32_t viewMode;
    uint32_t pageResidencySrvIndex;
};
static_assert(sizeof(EternaPolyVisShadeRootConstants) == 16 * sizeof(uint32_t), "Must be 16 DWORDs.");

struct EternaPolyHzbRootConstants {
    uint32_t srcSrvIndex;
    uint32_t dstUav0;
    uint32_t dstUav1;
    uint32_t dstUav2;
    uint32_t dstUav3;
    uint32_t srcWidth;
    uint32_t srcHeight;
    uint32_t mipCountInBatch;
    uint32_t dstW0;
    uint32_t dstH0;
    uint32_t dstW1;
    uint32_t dstH1;
    uint32_t dstW2;
    uint32_t dstH2;
    uint32_t dstW3;
    uint32_t dstH3;
};
static_assert(sizeof(EternaPolyHzbRootConstants) == 16 * sizeof(uint32_t), "Must be 16 DWORDs.");
