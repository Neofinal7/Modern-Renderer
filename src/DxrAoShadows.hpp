#pragma once

#include "MeshletScene.hpp"

#include <D3D12MemAlloc.h>
#include <DirectXMath.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>
#include <span>

class Dx12Context;

struct DxrBlasGeometry {
    std::span<const DirectX::XMFLOAT3> positions;
    std::span<const uint32_t> indices;
    bool opaque = true;
};

struct DxrTlasInstance {
    uint32_t blasIndex = 0;
    uint32_t materialIndex = 0;
    DirectX::XMFLOAT4X4 worldMatrix{};
    uint32_t instanceMask = 0xFFu;
    bool flipWinding = false;
};

struct DxrBlasMeta {
    uint32_t vertexOffset = 0;
    uint32_t indexOffset = 0;
};

struct DxrInstanceMeta {
    uint32_t blasIndex = 0;
    uint32_t materialIndex = 0;
    uint32_t flags = 0; // bit 0: flipWinding
    uint32_t pad = 0;
};

struct DxrContactShadowParams {
    uint32_t sceneCbvIndex = UINT32_MAX;
    uint32_t eternaPolyCbvIndex = UINT32_MAX;
    uint32_t depthSrvIndex = UINT32_MAX;
    uint32_t gbufCSrvIndex = UINT32_MAX;
    uint32_t sunShadowMaskSrvIndex = UINT32_MAX;
    float rayMaxDistance = 1.5f;
    float normalBias = 0.015f;
    float rayOriginBias = 0.005f;
    bool useSunShadowEarlyOut = true;
};

struct DxrRtaoParams {
    uint32_t sceneCbvIndex = UINT32_MAX;
    uint32_t eternaPolyCbvIndex = UINT32_MAX;
    uint32_t depthSrvIndex = UINT32_MAX;
    uint32_t gbufCSrvIndex = UINT32_MAX;
    uint32_t frameIndex = 0;
    uint32_t sampleCount = 1;
    float radius = 1.5f;
    float normalBias = 0.02f;
    uint32_t denoiseStepWidth = 1;
    float temporalAlpha = 0.1f;
    bool enableTemporal = true;
};

class DxrAoShadows final {
public:
    DxrAoShadows() = default;
    ~DxrAoShadows();

    DxrAoShadows(const DxrAoShadows&) = delete;
    DxrAoShadows& operator=(const DxrAoShadows&) = delete;
    DxrAoShadows(DxrAoShadows&&) = delete;
    DxrAoShadows& operator=(DxrAoShadows&&) = delete;

    // Checks D3D12_FEATURE_D3D12_OPTIONS5 for RaytracingTier >= D3D12_RAYTRACING_TIER_1_1.
    [[nodiscard]] static bool IsSupported(ID3D12Device16* device) noexcept;

    // Initializes DXR 1.1+ compute PSOs and screen-space R8_UNORM resources.
    // Returns true with IsSupported() == false on GPUs lacking DXR 1.1+ (graceful fallback).
    [[nodiscard]] bool Initialize(Dx12Context& dx12, uint32_t width, uint32_t height);
    void Shutdown(Dx12Context& dx12);

    [[nodiscard]] bool Resize(Dx12Context& dx12, uint32_t width, uint32_t height);

    // Builds static BLAS + TLAS from explicit CPU geometry/instance spans.
    [[nodiscard]] bool BuildAccelerationStructures(
        Dx12Context& dx12,
        std::span<const DxrBlasGeometry> geometries,
        std::span<const DxrTlasInstance> instances);

    // Convenience helper to build BLAS + TLAS directly from MeshletScene::CpuSceneData.
    [[nodiscard]] bool BuildAccelerationStructures(
        Dx12Context& dx12,
        const MeshletScene::CpuSceneData& cpuScene,
        uint32_t stressGridSize = 1u);

    // Records DXR 1.1+ inline RayQuery contact shadows (R8_UNORM: 1 = lit, 0 = occluded).
    void RecordContactShadows(
        ID3D12GraphicsCommandList10* commandList,
        const DxrContactShadowParams& params);

    // Records DXR 1.1+ inline RayQuery RTAO trace + denoise (R8_UNORM: 1 = unoccluded, 0 = occluded).
    void RecordRtao(
        ID3D12GraphicsCommandList10* commandList,
        const DxrRtaoParams& params);

    [[nodiscard]] bool IsSupported() const noexcept { return m_supported; }
    [[nodiscard]] bool IsAvailable() const noexcept { return m_supported && m_initialized && m_hasAccelerationStructures; }
    [[nodiscard]] uint32_t GetTlasSrvIndex() const noexcept { return m_tlasSrvIndex; }
    [[nodiscard]] uint32_t GetMergedPositionsSrvIndex() const noexcept { return m_mergedPositionsSrvIndex; }
    [[nodiscard]] uint32_t GetMergedIndicesSrvIndex() const noexcept { return m_mergedIndicesSrvIndex; }
    [[nodiscard]] uint32_t GetBlasMetaSrvIndex() const noexcept { return m_blasMetaSrvIndex; }
    [[nodiscard]] uint32_t GetInstanceMetaSrvIndex() const noexcept { return m_instanceMetaSrvIndex; }
    [[nodiscard]] uint32_t GetContactShadowSrvIndex() const noexcept { return m_contactShadowTex.srvIndex; }
    [[nodiscard]] uint32_t GetAoSrvIndex() const noexcept { return m_rtaoHistoryTex[m_historyWriteIndex].srvIndex; }
    [[nodiscard]] uint32_t GetRawAoSrvIndex() const noexcept { return m_rtaoRawTex.srvIndex; }
    [[nodiscard]] uint32_t GetRtaoSrvIndex() const noexcept { return GetAoSrvIndex(); }
    [[nodiscard]] ID3D12Resource* GetContactShadowResource() const noexcept {
        return m_contactShadowTex.allocation ? m_contactShadowTex.allocation->GetResource() : nullptr;
    }
    [[nodiscard]] ID3D12Resource* GetRtaoResource() const noexcept {
        const auto& tex = m_rtaoHistoryTex[m_historyWriteIndex];
        return tex.allocation ? tex.allocation->GetResource() : nullptr;
    }

private:
    struct GpuBuffer {
        Microsoft::WRL::ComPtr<D3D12MA::Allocation> allocation;
        uint64_t sizeBytes = 0;
    };

    struct GpuTexture {
        Microsoft::WRL::ComPtr<D3D12MA::Allocation> allocation;
        uint32_t srvIndex = UINT32_MAX;
        uint32_t uavIndex = UINT32_MAX;
        D3D12_BARRIER_LAYOUT layout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    };

    [[nodiscard]] bool CreatePipelines(Dx12Context& dx12);
    [[nodiscard]] bool CreateScreenResources(Dx12Context& dx12, uint32_t width, uint32_t height);
    void ReleaseScreenResources(Dx12Context& dx12);
    void ReleaseAccelerationStructures(Dx12Context& dx12);

    [[nodiscard]] bool CreateDefaultBuffer(
        Dx12Context& dx12,
        uint64_t sizeBytes,
        D3D12_RESOURCE_FLAGS flags,
        D3D12_BARRIER_LAYOUT initialLayout,
        const wchar_t* debugName,
        GpuBuffer& outBuffer);

    [[nodiscard]] bool CreateUploadBuffer(
        Dx12Context& dx12,
        uint64_t sizeBytes,
        const void* initialData,
        const wchar_t* debugName,
        GpuBuffer& outBuffer);

    [[nodiscard]] bool CreateR8UnormTexture(
        Dx12Context& dx12,
        uint32_t width,
        uint32_t height,
        const wchar_t* debugName,
        GpuTexture& outTex);

    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_contactShadowPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_rtaoTracePso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_rtaoDenoisePso;

    GpuBuffer m_mergedPositionsBuffer;
    GpuBuffer m_mergedIndicesBuffer;
    GpuBuffer m_blasMetaBuffer;
    GpuBuffer m_instanceMetaBuffer;
    std::vector<GpuBuffer> m_blasBuffers;
    GpuBuffer m_tlasBuffer;
    GpuBuffer m_instanceDescBuffer;
    uint32_t m_tlasSrvIndex = UINT32_MAX;
    uint32_t m_mergedPositionsSrvIndex = UINT32_MAX;
    uint32_t m_mergedIndicesSrvIndex = UINT32_MAX;
    uint32_t m_blasMetaSrvIndex = UINT32_MAX;
    uint32_t m_instanceMetaSrvIndex = UINT32_MAX;

    GpuTexture m_contactShadowTex;
    GpuTexture m_rtaoRawTex;
    std::array<GpuTexture, 2> m_rtaoHistoryTex{};
    uint32_t m_historyWriteIndex = 0;
    bool m_historyValid = false;

    uint32_t m_width = 0;
    uint32_t m_height = 0;
    bool m_supported = false;
    bool m_initialized = false;
    bool m_hasAccelerationStructures = false;
};
