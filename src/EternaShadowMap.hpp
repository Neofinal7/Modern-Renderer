#pragma once

#include "SceneConstants.hpp"
#include "ShadowQuality.hpp"

#include <D3D12MemAlloc.h>
#include <DirectXMath.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>

class Camera;
class DepthBuffer;
class Dx12Context;
class EternaPolyScene;

struct alignas(16) EternaShadowClipmapLevel {
    DirectX::XMFLOAT4X4 viewProj;
    float worldExtent = 8.0f;
    float texelWorldSize = 8.0f / 4096.0f;
    int32_t deltaPageX = 0;
    int32_t deltaPageY = 0;
};
static_assert(sizeof(EternaShadowClipmapLevel) == 80, "EternaShadowClipmapLevel must be 80 bytes.");

struct alignas(16) EternaShadowFrameConstantsData {
    std::array<EternaShadowClipmapLevel, 12> clipmaps{};
    DirectX::XMFLOAT4 lightRight{ 1.0f, 0.0f, 0.0f, 0.0f };
    DirectX::XMFLOAT4 lightUp{ 0.0f, 1.0f, 0.0f, 0.0f };
    DirectX::XMFLOAT4 lightForward{ 0.0f, 0.0f, 1.0f, 0.0f };
    DirectX::XMFLOAT4 cameraPos{ 0.0f, 0.0f, 0.0f, 1.0f };
    float depthOriginZ = 0.0f;
    float depthHalfRange = 512.0f;
    float pixelFootprintScale = 0.002f;
    float shadowErrorThresholdPx = 1.5f;
    uint32_t screenWidth = 0;
    uint32_t screenHeight = 0;
    uint32_t frameId = 1;
    uint32_t invalidateAll = 1;
    uint32_t instanceCount = 0;
    uint32_t pageSizeBytes = 0;
    uint32_t maxBvhQueue = 0;
    uint32_t maxCandidateGroups = 0;
    uint32_t maxDrawClusters = 0;
    uint32_t shadowCmpSamplerIndex = 0;
    float twoTanSunRadius = 0.0093f;
    uint32_t localShadowViewsSrvIndex = UINT32_MAX;
    uint32_t activeLocalViewCount = 0;
    uint32_t localInvalidateAll = 0;
    float localShadowErrorThresholdPx = 1.75f;
    uint32_t activeClipmapLevels = 8u;
    uint32_t sunFilterMode = kShadowFilterPcf8;
    uint32_t sunPageMargin = 6u;
    uint32_t sunPhysPageBudget = 1024u;
    float sunFadeStartRatio = 0.82f;
    float sunSearchMaxWorld = 0.18f;
    uint32_t localFilterMode = kShadowFilterPcf8;
    uint32_t localPageMargin = 4u;
    uint32_t localPhysPageBudget = 768u;
    uint32_t localMarkStridePx = 2u;
    uint32_t localDirtyViewIndicesSrvIndex = UINT32_MAX;
    uint32_t localPcssMinVirtualSize = 0u;
};
static_assert((sizeof(EternaShadowFrameConstantsData) % 16) == 0, "EternaShadowFrameConstantsData must be 16-byte aligned.");

struct EternaShadowPhysicalPageMeta {
    uint32_t ownerVirtualIdx = 0;
    uint32_t stillBoundFrame = 0;
    uint32_t lastUsedFrame = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(EternaShadowPhysicalPageMeta) == 16, "EternaShadowPhysicalPageMeta must be 16 bytes.");

struct EternaShadowPageOrigin {
    int32_t x = 0;
    int32_t y = 0;
};

struct EternaShadowStats {
    uint32_t requestedPages = 0;
    uint32_t cachedHits = 0;
    uint32_t dirtyPages = 0;
    uint32_t sunDirtyPages = 0;
    uint32_t opaqueClusters = 0;
    uint32_t maskClusters = 0;
    uint32_t localRequestedPages = 0;
    uint32_t localCachedHits = 0;
    uint32_t localDirtyPages = 0;
    uint32_t localAllocFails = 0;
    uint32_t localOpaqueClusters = 0;
    uint32_t localMaskClusters = 0;
    uint32_t activeLocalViews = 0;
    bool valid = false;
};

class EternaShadowMap final {
public:
    static constexpr uint32_t kPageSize = 128u;
    static constexpr uint32_t kPagesPerAxis = 32u;
    static constexpr uint32_t kPagesPerLevel = 1024u;
    static constexpr uint32_t kVirtualSize = kPagesPerAxis * kPageSize; // 4096
    static constexpr uint32_t kClipmapLevels = 12u;
    static constexpr uint32_t kSunVirtualPages = kClipmapLevels * kPagesPerLevel; // 12288
    static constexpr uint32_t kMaxLocalShadowViews = 576u;
    static constexpr uint32_t kLocalPagesPerAxis = 8u;
    static constexpr uint32_t kLocalPagesPerView = 64u;
    static constexpr uint32_t kLocalVirtualSize = kLocalPagesPerAxis * kPageSize; // 1024
    static constexpr uint32_t kLocalVirtualPages = 16384u; // compact variable-size table (1/4/16/64 pages per view)
    static constexpr uint32_t kTotalVirtualPages = kSunVirtualPages + kLocalVirtualPages; // 28672
    static constexpr uint32_t kPhysPagesX = 64u;
    static constexpr uint32_t kPhysPagesY = 56u;
    static constexpr uint32_t kSunMaxPhysicalPages = 2048u; // [0..2047]
    static constexpr uint32_t kLocalPhysPageOffset = kSunMaxPhysicalPages;
    static constexpr uint32_t kLocalMaxPhysicalPages = 1536u; // [2048..3583] (96 MB local pool)
    static constexpr uint32_t kMaxPhysicalPages = kSunMaxPhysicalPages + kLocalMaxPhysicalPages; // 3584
    static constexpr uint32_t kPhysicalPoolWidth = kPhysPagesX * kPageSize; // 8192
    static constexpr uint32_t kPhysicalPoolHeight = kPhysPagesY * kPageSize; // 7168
    static constexpr uint32_t kFrameCount = 3u; // matches Dx12Context::kBackBufferCount
    static constexpr uint32_t kMaxBvhQueueCapacity = 1024u * 1024u;
    static constexpr uint32_t kMaxCandidateGroupCapacity = 512u * 1024u;
    static constexpr uint32_t kMaxDrawClusterCapacity = 1024u * 1024u;
    static constexpr uint32_t kCounterCount = 25u;
    static constexpr float kBaseClipmapExtent = 8.0f; // level 0 = 8m on Ultra/Eterna
    static constexpr uint32_t kFlagEnabled = 1u << 0u;

    EternaShadowMap() = default;
    ~EternaShadowMap();

    EternaShadowMap(const EternaShadowMap&) = delete;
    EternaShadowMap& operator=(const EternaShadowMap&) = delete;
    EternaShadowMap(EternaShadowMap&&) = delete;
    EternaShadowMap& operator=(EternaShadowMap&&) = delete;

    [[nodiscard]] bool Initialize(Dx12Context& dx12);
    void Shutdown(Dx12Context& dx12);

    // Call after frame fence for `backBufferIndex` completes and BEFORE SceneConstants::Update.
    [[nodiscard]] EternaShadowSceneBindings BeginFrame(
        uint32_t backBufferIndex,
        const Camera& camera,
        const SunLightSettings& sunSettings,
        const EternaPolyScene& scene,
        uint32_t screenWidth,
        uint32_t screenHeight,
        ShadowQuality sunShadowQuality,
        ShadowQuality localShadowQuality,
        uint32_t localShadowViewsSrvIndex = UINT32_MAX,
        uint32_t activeLocalViewCount = 0u,
        bool localInvalidateAll = false,
        bool enablePcss = true);

    // Records EternaShadow page marking, allocation, cache clearing, culling, and UAV-only rasterization.
    void Execute(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        uint32_t sceneCbvIndex,
        uint32_t depthSrvIndex,
        const EternaPolyScene& scene);

    void RecordStatsReadback(ID3D12GraphicsCommandList10* commandList, uint32_t backBufferIndex);
    [[nodiscard]] const EternaShadowStats& GetLastStats() const noexcept { return m_lastStats; }

    // CPU-testable clipmap ortho Reverse-Z projection builder.
    static void BuildClipmapLevels(
        const DirectX::XMFLOAT3& sunDir,
        const DirectX::XMFLOAT3& cameraPos,
        const DirectX::XMFLOAT3& sceneCenter,
        float sceneRadius,
        const std::array<EternaShadowPageOrigin, kClipmapLevels>& prevOrigins,
        bool hasPrevOrigins,
        std::array<EternaShadowClipmapLevel, kClipmapLevels>& outLevels,
        std::array<EternaShadowPageOrigin, kClipmapLevels>& outNewOrigins,
        DirectX::XMFLOAT3& outLightRight,
        DirectX::XMFLOAT3& outLightUp,
        DirectX::XMFLOAT3& outLightForward,
        float& outDepthOriginZ,
        float& outDepthHalfRange,
        float baseClipmapExtent = kBaseClipmapExtent) noexcept;

private:
    struct GpuBuffer {
        Microsoft::WRL::ComPtr<D3D12MA::Allocation> allocation;
        uint32_t srvIndex = UINT32_MAX;
        uint32_t uavIndex = UINT32_MAX;
        D3D12_BARRIER_SYNC sync = D3D12_BARRIER_SYNC_NONE;
        D3D12_BARRIER_ACCESS access = D3D12_BARRIER_ACCESS_NO_ACCESS;
    };

    [[nodiscard]] bool CreateResources(Dx12Context& dx12);
    [[nodiscard]] bool CreatePipelines(Dx12Context& dx12);
    [[nodiscard]] bool CreateBuffer(
        Dx12Context& dx12,
        GpuBuffer& outBuf,
        uint64_t numElements,
        uint32_t strideBytes,
        bool createSrv,
        bool createUav,
        const wchar_t* debugName);
    void ReleaseBuffer(Dx12Context& dx12, GpuBuffer& buf);

    struct BufferTransition {
        GpuBuffer* buffer = nullptr;
        D3D12_BARRIER_SYNC syncAfter = D3D12_BARRIER_SYNC_NONE;
        D3D12_BARRIER_ACCESS accessAfter = D3D12_BARRIER_ACCESS_NO_ACCESS;
        bool forceBarrier = false;
    };

    void TransitionBuffer(
        ID3D12GraphicsCommandList10* commandList,
        GpuBuffer& buf,
        D3D12_BARRIER_SYNC syncAfter,
        D3D12_BARRIER_ACCESS accessAfter,
        bool forceBarrier = false);

    void TransitionBuffers(
        ID3D12GraphicsCommandList10* commandList,
        std::initializer_list<BufferTransition> transitions);

    void TransitionPhysicalPool(
        ID3D12GraphicsCommandList10* commandList,
        D3D12_BARRIER_LAYOUT layoutAfter,
        D3D12_BARRIER_SYNC syncAfter,
        D3D12_BARRIER_ACCESS accessAfter,
        bool forceBarrier = false);

    // Pipelines
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_clearCountersPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_cacheShiftPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_localCacheShiftPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_markPagesPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_markLocalPagesPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_buildFreeListPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_assignPagesPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_buildClearIndPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_clearDirtyPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_buildDirtyMaskPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_buildLocalDirtyMaskPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_instanceCullPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_localInstanceCullPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_bvhTraversePso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_localBvhTraversePso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_groupCutPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_localGroupCutPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_buildIndirectPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_localBuildIndirectPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_rasterOpaquePso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_rasterMaskPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_localRasterOpaquePso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_localRasterMaskPso;

    Microsoft::WRL::ComPtr<ID3D12CommandSignature> m_dispatchCmdSig;
    Microsoft::WRL::ComPtr<ID3D12CommandSignature> m_dispatchMeshCmdSig;

    // Physical page pool (8192x4096 R32_UINT, Reverse-Z depth bits = 2048 pages)
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_physicalPoolAlloc;
    uint32_t m_physicalPoolSrvIndex = UINT32_MAX;
    uint32_t m_physicalPoolUavIndex = UINT32_MAX;
    uint32_t m_shadowCmpSamplerIndex = 0;
    D3D12_BARRIER_LAYOUT m_physicalPoolLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    D3D12_BARRIER_SYNC m_physicalPoolSync = D3D12_BARRIER_SYNC_NONE;
    D3D12_BARRIER_ACCESS m_physicalPoolAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;

    // Page table double-buffer & metadata
    GpuBuffer m_pageTableBuffers[2];
    GpuBuffer m_physMetaBuffer;
    GpuBuffer m_freeListBuffer;
    GpuBuffer m_evictListBuffer;
    GpuBuffer m_dirtyPagesBuffer;
    GpuBuffer m_dirtyRowMasksBuffer;
    GpuBuffer m_levelDirtyFlagsBuffer;
    GpuBuffer m_localDirtyMasksBuffer;
    GpuBuffer m_localViewDirtyFlagsBuffer;
    GpuBuffer m_localDirtyViewIndicesBuffer;

    // Culling queues & indirect buffers
    GpuBuffer m_bvhQueueA;
    GpuBuffer m_bvhQueueB;
    GpuBuffer m_candidateGroups;
    GpuBuffer m_opaqueDrawQueue;
    GpuBuffer m_alphaMaskDrawQueue;
    GpuBuffer m_countersBuffer;
    GpuBuffer m_indirectArgsBuffer;

    // Per-frame constants & readback telemetry
    std::array<Microsoft::WRL::ComPtr<D3D12MA::Allocation>, kFrameCount> m_frameConstantsAlloc{};
    std::array<uint8_t*, kFrameCount> m_frameConstantsMapped{};
    std::array<uint32_t, kFrameCount> m_frameConstantsCbvIndices{ UINT32_MAX, UINT32_MAX, UINT32_MAX };
    uint32_t m_currentCbvIndex = UINT32_MAX;

    std::array<Microsoft::WRL::ComPtr<D3D12MA::Allocation>, kFrameCount> m_statsReadbackAlloc{};
    std::array<uint8_t*, kFrameCount> m_statsReadbackMapped{};
    std::array<bool, kFrameCount> m_statsReadbackValid{};
    std::array<bool, kFrameCount> m_statsReadbackUsedOnce{};
    EternaShadowStats m_lastStats{};

    uint32_t m_currPageTableIdx = 0;
    uint32_t m_frameId = 0;
    uint32_t m_screenWidth = 0;
    uint32_t m_screenHeight = 0;
    uint32_t m_activeLocalViewCount = 0;
    ShadowQuality m_sunQuality = ShadowQuality::Off;
    ShadowQuality m_localQuality = ShadowQuality::Off;
    std::array<EternaShadowPageOrigin, kClipmapLevels> m_prevOrigins{};
    DirectX::XMFLOAT3 m_prevSunDir{ 0.0f, 1.0f, 0.0f };
    bool m_hasPrevState = false;
    bool m_lastFrameEnabled = false;
    bool m_executedThisFrame = false;
    bool m_initialized = false;
};
