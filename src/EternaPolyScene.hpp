#pragma once

#include "LoadingScreen.hpp"
#include "MeshletScene.hpp"
#include "EternaPolyTypes.hpp"

#include <D3D12MemAlloc.h>
#include <DirectXMath.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <cstdint>
#include <deque>
#include <filesystem>
#include <vector>

class Dx12Context;

struct EternaPolySceneBuildOptions {
    uint32_t vramBudgetMb = 256u;
    uint32_t proceduralSubdivisions = 6u; // ~81,920 tris default procedural sphere
    uint32_t stressGridSize = 1u;         // NxN scene grid cloning for multi-million tri benchmarks
    bool streamOnDemand = false;          // false = pre-warm pool up to budget; true = pin root pages only & stream
};

struct EternaPolyStreamingStats {
    uint32_t residentPages = 0;
    uint32_t pinnedPages = 0;
    uint32_t totalPages = 0;
    uint32_t physicalSlotCount = 0;
    uint32_t pagesUploadedLastFrame = 0;
    uint32_t pagesEvictedLastFrame = 0;
    uint64_t poolCapacityBytes = 0;
    uint64_t residentBytes = 0;
};

class EternaPolyScene final {
public:
    static constexpr uint32_t kReadbackFrames = 3u; // must match Dx12Context::kBackBufferCount
    static constexpr uint32_t kMaxPageUploadsPerFrame = 24u;

    EternaPolyScene() = default;
    ~EternaPolyScene();

    EternaPolyScene(const EternaPolyScene&) = delete;
    EternaPolyScene& operator=(const EternaPolyScene&) = delete;
    EternaPolyScene(EternaPolyScene&&) = delete;
    EternaPolyScene& operator=(EternaPolyScene&&) = delete;

    [[nodiscard]] bool Initialize(
        Dx12Context& dx12,
        const std::filesystem::path& scenePath = {},
        const EternaPolySceneBuildOptions& options = {},
        const LoadingProgressFn& onProgress = {},
        MeshletScene::CpuSceneData* outCpuScene = nullptr);
    void Shutdown(Dx12Context& dx12);

    // Must be called BEFORE RecordStreamingCopies each frame (after backBufferIndex fence completed).
    // Processes async readback from completed frames and stages page uploads/evictions.
    [[nodiscard]] bool UpdateStreaming(uint32_t backBufferIndex);

    // Executes any pending page/table copies on the DIRECT command list with Enhanced Barriers.
    void RecordStreamingCopies(ID3D12GraphicsCommandList10* commandList);

    // Records async copy of GPU page requests into per-frame READBACK buffer after culling completes.
    void RecordRequestReadback(ID3D12GraphicsCommandList10* commandList, uint32_t backBufferIndex);

    // CPU-testable DAG / Page invariants
    struct BuiltSceneData {
        std::vector<EternaPolyPrimitiveInfo> primInfos;
        std::vector<EternaPolyBvhNode> bvhNodes;
        std::vector<EternaPolyGroup> groups;
        std::vector<EternaPolyCluster> clusters;
        std::vector<MaterialData> materials;
        std::vector<EternaPolyInstanceData> instances;
        std::vector<CpuLocalLight> lights;
        std::vector<std::vector<uint8_t>> pagePayloads;
        std::vector<std::vector<uint32_t>> pageGroups;       // per page: global group indices
        std::vector<std::vector<uint32_t>> pageParentPages;  // per page: unique parent page dependencies
        std::vector<std::vector<uint32_t>> pageChildPages;   // per page: unique child pages depending on it
        std::vector<std::vector<uint32_t>> groupParents;     // per group: parent group IDs
        std::vector<bool> pageIsRoot;
        DirectX::XMFLOAT3 boundsCenter{ 0.0f, 0.0f, 0.0f };
        float boundsRadius = 1.0f;
        uint32_t maxDagLevels = 1;
        uint32_t maxBvhTreeDepth = 1;
        uint32_t lod0ClusterCount = 0;
        uint32_t maxAlphaBlendClusters = 0;
        uint64_t sourceUniqueTriangles = 0;
        uint64_t totalInstancedTriangles = 0;
    };

    [[nodiscard]] static bool BuildEternaPolySceneData(
        const MeshletScene::CpuSceneData& cpuScene,
        uint32_t stressGridSize,
        BuiltSceneData& outData);

    // Accessors
    [[nodiscard]] DirectX::XMFLOAT3 GetBoundsCenter() const noexcept { return m_boundsCenter; }
    [[nodiscard]] float GetBoundsRadius() const noexcept { return m_boundsRadius; }
    [[nodiscard]] uint32_t GetInstanceCount() const noexcept { return m_instanceCount; }
    [[nodiscard]] uint32_t GetUniqueClusterCount() const noexcept { return m_uniqueClusterCount; }
    [[nodiscard]] uint32_t GetLod0ClusterCount() const noexcept { return m_lod0ClusterCount; }
    [[nodiscard]] uint32_t GetGroupCount() const noexcept { return m_groupCount; }
    [[nodiscard]] uint32_t GetBvhNodeCount() const noexcept { return m_bvhNodeCount; }
    [[nodiscard]] uint32_t GetMaxDagLevels() const noexcept { return m_maxDagLevels; }
    [[nodiscard]] uint32_t GetMaxBvhTreeDepth() const noexcept { return m_maxBvhTreeDepth; }
    [[nodiscard]] uint32_t GetMaxAlphaBlendClusters() const noexcept { return m_maxAlphaBlendClusters; }
    [[nodiscard]] uint32_t GetTotalPages() const noexcept { return m_totalPages; }
    [[nodiscard]] uint64_t GetSourceUniqueTriangles() const noexcept { return m_sourceUniqueTriangles; }
    [[nodiscard]] uint64_t GetTotalInstancedTriangles() const noexcept { return m_totalInstancedTriangles; }
    [[nodiscard]] const EternaPolyStreamingStats& GetStreamingStats() const noexcept { return m_streamingStats; }
    [[nodiscard]] const std::vector<CpuLocalLight>& GetSceneLights() const noexcept { return m_sceneLights; }

    [[nodiscard]] uint32_t GetPrimInfoSrvIndex() const noexcept { return m_primInfoBuffer.srvIndex; }
    [[nodiscard]] uint32_t GetBvhNodesSrvIndex() const noexcept { return m_bvhNodesBuffer.srvIndex; }
    [[nodiscard]] uint32_t GetGroupsSrvIndex() const noexcept { return m_groupsBuffer.srvIndex; }
    [[nodiscard]] uint32_t GetClustersSrvIndex() const noexcept { return m_clustersBuffer.srvIndex; }
    [[nodiscard]] uint32_t GetMaterialsSrvIndex() const noexcept { return m_materialsBuffer.srvIndex; }
    [[nodiscard]] uint32_t GetInstancesSrvIndex() const noexcept { return m_instancesBuffer.srvIndex; }
    [[nodiscard]] uint32_t GetPagePoolSrvIndex() const noexcept { return m_pagePoolBuffer.srvIndex; }
    [[nodiscard]] uint32_t GetPageTableSrvIndex() const noexcept { return m_pageTableBuffer.srvIndex; }
    [[nodiscard]] uint32_t GetGroupResidencySrvIndex() const noexcept { return m_groupResidencyBuffer.srvIndex; }
    [[nodiscard]] uint32_t GetPageRequestsUavIndex() const noexcept { return m_pageRequestsBuffer.uavIndex; }
    [[nodiscard]] ID3D12Resource* GetPageRequestsResource() const noexcept {
        return m_pageRequestsBuffer.allocation ? m_pageRequestsBuffer.allocation->GetResource() : nullptr;
    }

private:
    struct GpuBuffer {
        Microsoft::WRL::ComPtr<D3D12MA::Allocation> allocation;
        uint32_t srvIndex = UINT32_MAX;
        uint32_t uavIndex = UINT32_MAX;
    };

    struct PendingFreeSlot {
        uint32_t slot = 0;
        uint64_t freeAfterFrame = 0;
    };

    struct PendingCopyOp {
        ID3D12Resource* dstResource = nullptr;
        uint64_t dstOffset = 0;
        uint64_t srcOffset = 0;
        uint64_t byteSize = 0;
    };

    [[nodiscard]] bool CreateAndUploadBuffers(
        Dx12Context& dx12,
        BuiltSceneData&& builtData,
        const EternaPolySceneBuildOptions& options);

    void RecomputeGroupResidencyForPages(
        const std::vector<uint32_t>& affectedPages,
        std::vector<uint32_t>& outDirtyGroups);
    void EvictUnusedPagesIfNeeded(
        uint32_t neededSlots,
        std::vector<uint32_t>& outDirtyPages,
        std::vector<uint32_t>& outDirtyGroups);
    void ActivatePage(
        uint32_t pageId,
        uint32_t physicalSlot,
        std::vector<uint32_t>& outDirtyPages,
        std::vector<uint32_t>& outDirtyGroups);

    GpuBuffer m_primInfoBuffer;
    GpuBuffer m_bvhNodesBuffer;
    GpuBuffer m_groupsBuffer;
    GpuBuffer m_clustersBuffer;
    GpuBuffer m_materialsBuffer;
    GpuBuffer m_instancesBuffer;
    GpuBuffer m_pagePoolBuffer;
    GpuBuffer m_pageTableBuffer;
    GpuBuffer m_groupResidencyBuffer;
    GpuBuffer m_pageRequestsBuffer;

    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_requestReadbackAllocations[kReadbackFrames];
    uint8_t* m_requestReadbackMapped[kReadbackFrames]{};
    bool m_requestReadbackValid[kReadbackFrames]{};
    bool m_requestReadbackUsedOnce[kReadbackFrames]{};
    bool m_requestsInitializedForClear = false;

    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_streamStagingAllocations[kReadbackFrames];
    uint8_t* m_streamStagingMapped[kReadbackFrames]{};
    uint64_t m_streamStagingCapacity = 0;
    uint32_t m_pendingStreamFrameIndex = 0;
    std::vector<PendingCopyOp> m_pendingCopyOps;

    // CPU streaming state
    std::vector<std::vector<uint8_t>> m_cpuPagePayloads;
    std::vector<std::vector<uint32_t>> m_pageGroups;
    std::vector<std::vector<uint32_t>> m_pageParentPages;
    std::vector<std::vector<uint32_t>> m_pageChildPages;
    std::vector<std::vector<uint32_t>> m_groupParents;
    std::vector<bool> m_pageIsRoot;

    std::vector<uint32_t> m_pageTableCpu;       // pageId -> physicalSlot or kEternaPolyInvalidPageSlot
    std::vector<uint32_t> m_groupResidencyCpu;  // groupId -> 0 or 1
    std::vector<uint64_t> m_pageLastUsedFrame;
    std::vector<uint32_t> m_pageResidentChildRefCount;
    std::vector<uint32_t> m_freePhysicalSlots;
    std::deque<PendingFreeSlot> m_pendingFreeSlots;

    uint32_t m_physicalSlotCount = 0;
    uint32_t m_totalPages = 0;
    uint64_t m_frameNumber = 0;

    DirectX::XMFLOAT3 m_boundsCenter{ 0.0f, 0.0f, 0.0f };
    float m_boundsRadius = 1.0f;
    uint32_t m_instanceCount = 0;
    uint32_t m_uniqueClusterCount = 0;
    uint32_t m_lod0ClusterCount = 0;
    uint32_t m_groupCount = 0;
    uint32_t m_bvhNodeCount = 0;
    uint32_t m_maxDagLevels = 1;
    uint32_t m_maxBvhTreeDepth = 1;
    uint32_t m_maxAlphaBlendClusters = 0;
    uint64_t m_sourceUniqueTriangles = 0;
    uint64_t m_totalInstancedTriangles = 0;
    EternaPolyStreamingStats m_streamingStats{};
    std::vector<CpuLocalLight> m_sceneLights;
};
