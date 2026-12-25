#pragma once

#include "EternaPolyRadixSort.hpp"
#include "EternaPolyTypes.hpp"
#include "ShadowQuality.hpp"

#include <D3D12MemAlloc.h>
#include <DirectXMath.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>
#include <vector>

class Camera;
class Dx12Context;
class GpuProfiler;
class EternaPolyScene;

struct EternaPolyRenderOptions {
    float errorThresholdPx = 1.0f;
    float swMaxExtentPx = 12.0f;
    bool enableFrustumCull = true;
    bool enableConeCull = true;
    bool enableHzbCull = true;
    bool enableSwRaster = true;
    ShadowQuality sunShadowQuality = ShadowQuality::High;
    ShadowQuality localShadowQuality = ShadowQuality::High;
    bool enableLocalLights = true;
    bool enableFlashlight = false;
    uint32_t viewMode = 0u;
    DirectX::XMFLOAT2 jitterPixels{ 0.0f, 0.0f };
    bool hasJitter = false;
};

struct EternaPolyCullingStats {
    uint32_t visibleClusters = 0;
    uint32_t phase1HwClusters = 0;
    uint32_t phase1SwClusters = 0;
    uint32_t phase1AlphaMaskClusters = 0;
    uint32_t phase2HwClusters = 0;
    uint32_t phase2SwClusters = 0;
    uint32_t phase2AlphaMaskClusters = 0;
    uint32_t alphaBlendClusters = 0;
    uint32_t culledFrustumCone = 0;
    uint32_t culledHzb = 0;
    uint32_t visibleTriangles = 0;
    bool valid = false;
};

class EternaPolyCulling final {
public:
    static constexpr uint32_t kFrameCount = 3u;
    static constexpr uint32_t kMaxBvhQueueCapacity = 2u * 1024u * 1024u;
    static constexpr uint32_t kMaxCandidateGroupCapacity = 1024u * 1024u;
    static constexpr uint32_t kMaxPhase2ClusterCapacity = 1024u * 1024u;
    static constexpr uint32_t kMaxVisibleClusterCapacity = 1024u * 1024u;
    static constexpr uint32_t kMaxDrawQueueCapacity = 512u * 1024u;

    EternaPolyCulling();
    ~EternaPolyCulling();

    EternaPolyCulling(const EternaPolyCulling&) = delete;
    EternaPolyCulling& operator=(const EternaPolyCulling&) = delete;
    EternaPolyCulling(EternaPolyCulling&&) = delete;
    EternaPolyCulling& operator=(EternaPolyCulling&&) = delete;

    [[nodiscard]] bool Initialize(
        Dx12Context& dx12,
        const EternaPolyScene& scene,
        uint32_t width,
        uint32_t height,
        bool supportsSwRaster);

    [[nodiscard]] bool Resize(Dx12Context& dx12, uint32_t width, uint32_t height);
    void Shutdown(Dx12Context& dx12);

    void BeginFrame(
        uint32_t backBufferIndex,
        const Camera& camera,
        const EternaPolyScene& scene,
        const EternaPolyRenderOptions& options);

    void ExecutePhase1Cull(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        const EternaPolyScene& scene);

    // Call before ResolveVisAndDepthCS writes HZB Mip 0, and after it finishes to build Mips 1..N-1.
    void PrepareCurrHzbMip0ForWrite(ID3D12GraphicsCommandList10* commandList);
    // Prepares mips 0..maxMip (inclusive) for UAV write (fused Resolve+HZB) and returns count of downsampled mips (1..4) that fit safely inside a 16x16 LDS tile.
    [[nodiscard]] uint32_t PrepareCurrHzbMipsForFusedResolve(ID3D12GraphicsCommandList10* commandList);
    void FinalizeCurrHzbMipsAfterFusedResolve(ID3D12GraphicsCommandList10* commandList, uint32_t dstMipCount);
    void BuildCurrHzbPyramid(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        uint32_t startBaseMip = 0u);

    void ExecutePhase2Cull(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        const EternaPolyScene& scene,
        GpuProfiler* profiler = nullptr);

    void EndFrame(
        ID3D12GraphicsCommandList10* commandList,
        uint32_t backBufferIndex,
        const Camera& camera);

    // Accessors for rasterization & shading passes
    [[nodiscard]] ID3D12CommandSignature* GetDispatchCommandSignature() const noexcept { return m_dispatchCmdSig.Get(); }
    [[nodiscard]] ID3D12CommandSignature* GetDispatchMeshCommandSignature() const noexcept { return m_dispatchMeshCmdSig.Get(); }
    [[nodiscard]] ID3D12Resource* GetIndirectArgsResource() const noexcept {
        return m_indirectArgsBuffer.allocation ? m_indirectArgsBuffer.allocation->GetResource() : nullptr;
    }

    [[nodiscard]] uint32_t GetEternaPolyCbvIndex() const noexcept { return m_currentCbvIndex; }
    [[nodiscard]] uint32_t GetVisibleClustersSrvIndex() const noexcept { return m_visibleClustersBuffer.srvIndex; }
    [[nodiscard]] uint32_t GetCountersSrvIndex() const noexcept { return m_countersBuffer.srvIndex; }
    [[nodiscard]] uint32_t GetPhase1HwQueueSrvIndex() const noexcept { return m_phase1HwQueue.srvIndex; }
    [[nodiscard]] uint32_t GetPhase1SwQueueSrvIndex() const noexcept { return m_phase1SwQueue.srvIndex; }
    [[nodiscard]] uint32_t GetPhase1AlphaMaskQueueSrvIndex() const noexcept { return m_phase1AlphaMaskQueue.srvIndex; }
    [[nodiscard]] uint32_t GetPhase2HwQueueSrvIndex() const noexcept { return m_phase2HwQueue.srvIndex; }
    [[nodiscard]] uint32_t GetPhase2SwQueueSrvIndex() const noexcept { return m_phase2SwQueue.srvIndex; }
    [[nodiscard]] uint32_t GetPhase2AlphaMaskQueueSrvIndex() const noexcept { return m_phase2AlphaMaskQueue.srvIndex; }
    [[nodiscard]] uint32_t GetAlphaBlendQueueSrvIndex() const noexcept { return m_alphaBlendQueue.srvIndex; }

    [[nodiscard]] uint32_t GetCurrHzbMip0UavIndex() const noexcept {
        return m_hzbPyramids[m_currHzbIdx].mipUavIndices.empty() ? UINT32_MAX : m_hzbPyramids[m_currHzbIdx].mipUavIndices[0];
    }
    [[nodiscard]] uint32_t GetCurrHzbMipUavIndex(uint32_t mip) const noexcept {
        const auto& uavs = m_hzbPyramids[m_currHzbIdx].mipUavIndices;
        return (mip < uavs.size()) ? uavs[mip] : UINT32_MAX;
    }
    [[nodiscard]] uint32_t GetCurrHzbMip0SrvIndex() const noexcept {
        return m_hzbPyramids[m_currHzbIdx].mipSrvIndices.empty() ? UINT32_MAX : m_hzbPyramids[m_currHzbIdx].mipSrvIndices[0];
    }
    [[nodiscard]] bool HasValidPrevHzb() const noexcept { return m_hasValidPrevHzb; }
    [[nodiscard]] uint32_t GetPrevHzbMip0SrvIndex() const noexcept {
        if (!m_hasValidPrevHzb) {
            return UINT32_MAX;
        }
        const auto& srvs = m_hzbPyramids[1u - m_currHzbIdx].mipSrvIndices;
        return srvs.empty() ? UINT32_MAX : srvs[0];
    }
    [[nodiscard]] uint32_t GetCurrHzbMipSrvIndex(uint32_t mip) const noexcept {
        const auto& srvs = m_hzbPyramids[m_currHzbIdx].mipSrvIndices;
        return (mip < srvs.size()) ? srvs[mip] : UINT32_MAX;
    }
    [[nodiscard]] uint32_t GetCurrHzbFullSrvIndex() const noexcept { return m_hzbPyramids[m_currHzbIdx].fullSrvIndex; }
    [[nodiscard]] uint32_t GetHzbMipCount() const noexcept { return m_hzbPyramids[m_currHzbIdx].mipCount; }
    [[nodiscard]] uint32_t GetHzbWidth() const noexcept { return m_hzbPyramids[m_currHzbIdx].width; }
    [[nodiscard]] uint32_t GetHzbHeight() const noexcept { return m_hzbPyramids[m_currHzbIdx].height; }

    [[nodiscard]] const EternaPolyCullingStats& GetLastStats() const noexcept { return m_lastStats; }

private:
    struct GpuBuffer {
        Microsoft::WRL::ComPtr<D3D12MA::Allocation> allocation;
        uint32_t srvIndex = UINT32_MAX;
        uint32_t uavIndex = UINT32_MAX;
    };

    struct HzbPyramid {
        Microsoft::WRL::ComPtr<D3D12MA::Allocation> allocation;
        uint32_t fullSrvIndex = UINT32_MAX;
        std::vector<uint32_t> mipSrvIndices;
        std::vector<uint32_t> mipUavIndices;
        std::vector<D3D12_BARRIER_LAYOUT> mipLayouts;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t mipCount = 0;
    };

    enum QueueTableVariant : uint32_t {
        kTablePhase1BvhA2B = 0,
        kTablePhase1BvhB2A,
        kTablePhase1GroupCut,
        kTablePhase2BvhInit,
        kTablePhase2BvhA2B,
        kTablePhase2BvhB2A,
        kTablePhase2GroupCut,
        kTableResetBvhACounter,
        kTableResetBvhBCounter,
        kTableNoReset,
        kTableVariantCount
    };

    [[nodiscard]] bool CreateBuffers(Dx12Context& dx12, uint32_t instanceCount);
    [[nodiscard]] bool CreateHzbPyramids(Dx12Context& dx12, uint32_t width, uint32_t height);
    void ReleaseHzbPyramids(Dx12Context& dx12);
    [[nodiscard]] bool CreatePipelinesAndSignatures(Dx12Context& dx12);

    void SetCullRootConstants(
        ID3D12GraphicsCommandList10* commandList,
        const EternaPolyScene& scene,
        uint32_t auxCbvOrValue,
        uint32_t phase2ItemsUav,
        uint32_t hzbSrv) const;

    void TransitionIndirectArgs(
        ID3D12GraphicsCommandList10* commandList,
        bool toIndirectArg);

    void TransitionAllDrawQueuesToUav(ID3D12GraphicsCommandList10* commandList);
    void TransitionDrawQueuesForPhase(
        ID3D12GraphicsCommandList10* commandList,
        uint32_t phaseIndex,
        bool toShaderResource);

    void TransitionHzbMipsToSrv(ID3D12GraphicsCommandList10* commandList, HzbPyramid& hzb);

    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_clearFramePso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_resetPhase2QueuesPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_instanceCullPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_phase2InstanceCullPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_bvhTraversePso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_groupCutPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_phase2ClusterCullPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_buildIndirectArgsPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_buildPhase2BvhArgPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_hzbDownsamplePso;
    EternaPolyRadixSort m_radixSort;

    Microsoft::WRL::ComPtr<ID3D12CommandSignature> m_dispatchCmdSig;
    Microsoft::WRL::ComPtr<ID3D12CommandSignature> m_dispatchMeshCmdSig;

    GpuBuffer m_bvhQueueA;
    GpuBuffer m_bvhQueueB;
    GpuBuffer m_phase2BvhQueue;
    GpuBuffer m_candidateGroups;
    GpuBuffer m_phase2Instances;
    GpuBuffer m_phase2Clusters;
    GpuBuffer m_visibleClustersBuffer;
    GpuBuffer m_phase1HwQueue;
    GpuBuffer m_phase1SwQueue;
    GpuBuffer m_phase1AlphaMaskQueue;
    GpuBuffer m_phase2HwQueue;
    GpuBuffer m_phase2SwQueue;
    GpuBuffer m_phase2AlphaMaskQueue;
    GpuBuffer m_alphaBlendQueue;
    GpuBuffer m_countersBuffer;
    GpuBuffer m_indirectArgsBuffer;

    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_frameConstantsAlloc[kFrameCount];
    uint8_t* m_frameConstantsMapped[kFrameCount]{};
    std::array<uint32_t, kFrameCount> m_frameConstantsCbvIndices{};
    uint32_t m_currentCbvIndex = UINT32_MAX;

    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_queueTablesAlloc;
    std::array<uint32_t, kTableVariantCount> m_queueTableCbvIndices{};

    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_statsReadbackAlloc[kFrameCount];
    uint8_t* m_statsReadbackMapped[kFrameCount]{};
    bool m_statsReadbackValid[kFrameCount]{};
    bool m_statsReadbackUsedOnce[kFrameCount]{};
    EternaPolyCullingStats m_lastStats{};

    HzbPyramid m_hzbPyramids[2]{};
    uint32_t m_currHzbIdx = 0;
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    uint32_t m_pointClampSamplerIndex = UINT32_MAX;

    DirectX::XMFLOAT4X4 m_prevViewProj{};
    DirectX::XMFLOAT4X4 m_prevView{};
    float m_prevProj00 = 1.0f;
    float m_prevProj11 = 1.0f;
    float m_prevZNear = 0.1f;
    bool m_hasValidPrevHzb = false;
    bool m_supportsSwRaster = true;
    bool m_indirectInArgState = false;
    bool m_visibleClustersInSrv = false;
    bool m_countersInSrv = false;
    bool m_initialized = false;
};
