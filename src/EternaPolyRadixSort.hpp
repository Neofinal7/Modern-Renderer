#pragma once

#include <D3D12MemAlloc.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <cstdint>

class Dx12Context;

struct EternaPolyRadixSortRootConstants {
    uint32_t eternaPolyCbvIndex;
    uint32_t countersSrvIndex;
    uint32_t blendQueueUavIndex;
    uint32_t visibleClustersSrvIndex;
    uint32_t clustersSrvIndex;
    uint32_t instancesSrvIndex;
    uint32_t srcKeysUavIndex;
    uint32_t srcValsUavIndex;
    uint32_t dstKeysUavIndex;
    uint32_t dstValsUavIndex;
    uint32_t histogramsUavIndex;
    uint32_t sortIndirectArgsUavIndex;
    uint32_t bitShift;
    uint32_t reserved[3];
};
static_assert(sizeof(EternaPolyRadixSortRootConstants) == 16 * sizeof(uint32_t),
    "EternaPolyRadixSortRootConstants must match 16 DWORDs.");

// Multi-pass (8-pass, 8-bit/pass) GPU LSD Radix Sort for EternaPoly's AlphaBlend draw queue.
// Sorts up to maxCapacity elements (512K+) back-to-front by camera distance with
// deterministic tie-breaking, dispatched via ExecuteIndirect (0 groups if count <= 1).
class EternaPolyRadixSort final {
public:
    static constexpr uint32_t kBlockSize = 256u;
    static constexpr uint32_t kRadixBuckets = 256u;
    static constexpr uint32_t kFastSortMaxCount = 2048u;

    EternaPolyRadixSort() = default;
    ~EternaPolyRadixSort();

    EternaPolyRadixSort(const EternaPolyRadixSort&) = delete;
    EternaPolyRadixSort& operator=(const EternaPolyRadixSort&) = delete;
    EternaPolyRadixSort(EternaPolyRadixSort&&) = delete;
    EternaPolyRadixSort& operator=(EternaPolyRadixSort&&) = delete;

    [[nodiscard]] bool Initialize(Dx12Context& dx12, uint32_t maxCapacity);
    void Shutdown(Dx12Context& dx12);

    // Expects blendQueue in UNORDERED_ACCESS, and counters/visibleClusters/clusters/instances
    // in SHADER_RESOURCE (or counters/visibleClusters readable as SRV).
    // Leaves blendQueue in UNORDERED_ACCESS.
    void Sort(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12CommandSignature* dispatchCmdSig,
        uint32_t eternaPolyCbvIndex,
        uint32_t countersSrvIndex,
        uint32_t blendQueueUavIndex,
        ID3D12Resource* blendQueueResource,
        uint32_t visibleClustersSrvIndex,
        uint32_t clustersSrvIndex,
        uint32_t instancesSrvIndex,
        uint32_t maxAlphaBlendClusters = UINT32_MAX);

private:
    struct GpuBuffer {
        Microsoft::WRL::ComPtr<D3D12MA::Allocation> allocation;
        uint32_t uavIndex = UINT32_MAX;
    };

    [[nodiscard]] bool CreateBuffers(Dx12Context& dx12, uint32_t maxCapacity);
    [[nodiscard]] bool CreatePipelines(Dx12Context& dx12);

    GpuBuffer m_keysA;
    GpuBuffer m_keysB;
    GpuBuffer m_valsA;
    GpuBuffer m_valsB;
    GpuBuffer m_histograms;
    GpuBuffer m_indirectArgs;

    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_buildArgsPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_singleBlockSortPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_buildKeysPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_histogramPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_scanBucketsPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_scatterPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_writeBackPso;

    bool m_indirectArgsInUav = false;
    bool m_indirectArgsFirstUse = true;
    bool m_initialized = false;
};
