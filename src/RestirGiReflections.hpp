#pragma once

#include <D3D12MemAlloc.h>
#include <DirectXMath.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>

class Camera;
class Dx12Context;
class DxrAoShadows;
class GpuProfiler;
class HdrPipeline;

struct RestirGiReflectionsParams {
    bool enableGi = true;
    bool enableReflections = true;
    bool preservePrevRadiance = false;
    uint32_t resShift = 1u; // 0 = Full-Res, 1 = Half-Res (default), 2 = Quarter-Res
    float giIntensity = 1.0f;
    float reflIntensity = 1.0f;
    float maxRayDistance = 24.0f;
    float giBounceDamping = 0.86f;
    float reflRoughnessCutoff = 0.94f; // Matches smoothstep(0.74, 0.94, roughness) in eterna_poly_pbr.hlsli
    float preExposure = 1.0f;
    uint32_t frameIndex = 0u;
    DirectX::XMFLOAT3 sunDirection{ 0.0f, 1.0f, 0.0f };
    DirectX::XMFLOAT2 jitterPixels{ 0.0f, 0.0f };
};

struct alignas(16) RestirConstantsData {
    DirectX::XMFLOAT4X4 viewProj;
    DirectX::XMFLOAT4X4 invViewProj;
    DirectX::XMFLOAT4X4 prevViewProj;
    DirectX::XMFLOAT4X4 prevInvViewProj;
    DirectX::XMFLOAT4X4 prevRadViewProj;
    DirectX::XMFLOAT4   cameraPos;
    DirectX::XMFLOAT4   sunDirectionAndPreExp;
    uint32_t            fullResolution[2];
    uint32_t            traceResolution[2];
    float               invFullResolution[2];
    float               invTraceResolution[2];
    uint32_t            resShift;
    uint32_t            frameIndex;
    uint32_t            hzbMipCount;
    uint32_t            radMipCount;
    float               preExposure;
    float               prevPreExposure;
    float               preExposureRatio;
    float               giIntensity;
    float               reflIntensity;
    float               maxRayDistance;
    float               giBounceDamping;
    float               reflRoughnessCutoff;
    uint32_t            flags;
    uint32_t            sceneCbvIndex;
    uint32_t            skyViewLutSrvIndex;
    uint32_t            linearClampSamplerIndex;
    uint32_t            pointClampSamplerIndex;
    uint32_t            depthSrvIndex;
    uint32_t            prevDepthSrvIndex;
    uint32_t            gbufASrvIndex;
    uint32_t            gbufBSrvIndex;
    uint32_t            gbufCSrvIndex;
    uint32_t            maxHzbFullSrvIndex;
    uint32_t            prevRadianceFullSrvIndex;
    uint32_t            currTraceDepthNormalSrvIndex;
    uint32_t            prevTraceDepthNormalSrvIndex;
    uint32_t            tlasSrvIndex;
    uint32_t            dxrPositionsSrvIndex;
    uint32_t            dxrIndicesSrvIndex;
    uint32_t            dxrBlasMetaSrvIndex;
    uint32_t            dxrInstanceMetaSrvIndex;
    uint32_t            materialsSrvIndex;
    float               currJitterUv[2];
    float               prevJitterUv[2];
    uint32_t            sunShadowSrvIndex;
    uint32_t            reservedPad[3];
    DirectX::XMFLOAT4   hzbMipDimsInv[7]; // xy = mip dims (float), zw = 1.0 / mip dims
};
static_assert(sizeof(RestirConstantsData) == 656, "RestirConstantsData must match HLSL RestirConstants layout (656 bytes).");
static_assert((sizeof(RestirConstantsData) % 16) == 0, "RestirConstantsData must be 16-byte aligned.");

struct RestirReservoirGpu {
    DirectX::XMFLOAT3 samplePos;
    uint32_t          packedNormal;
    uint32_t          radRG;
    uint32_t          radB_Flags_M;
    float             W;
    float             aux;
};
static_assert(sizeof(RestirReservoirGpu) == 32, "RestirReservoirGpu must be 32 bytes (2 x uint4).");

// Dual-Path ReSTIR GI & ReSTIR Reflections Subsystem (SM 6.9 Compute):
//   - Path A (DXR 1.1+): Inline RayQuery against scene BLAS/TLAS + hybrid multi-bounce / world-space hit shading
//   - Path B (Non-DXR GPU-Accelerated, e.g. GTX 1660 Super): Conservative Max-Depth Hi-Z raymarching + Physical Sky LUT
// Both paths share the exact same 32-byte spatiotemporal reservoir resampling and edge-preserving denoiser.
class RestirGiReflections final {
public:
    static constexpr uint32_t kFrameCount = 3u;
    static constexpr uint32_t kPyramidMips = 7u;
    static constexpr uint32_t kRadianceMips = 5u;

    RestirGiReflections() = default;
    ~RestirGiReflections();

    RestirGiReflections(const RestirGiReflections&) = delete;
    RestirGiReflections& operator=(const RestirGiReflections&) = delete;
    RestirGiReflections(RestirGiReflections&&) = delete;
    RestirGiReflections& operator=(RestirGiReflections&&) = delete;

    [[nodiscard]] bool Initialize(Dx12Context& dx12, uint32_t width, uint32_t height, uint32_t initialResShift = 1u);
    [[nodiscard]] bool Resize(Dx12Context& dx12, uint32_t width, uint32_t height);
    [[nodiscard]] bool SetResolutionShift(Dx12Context& dx12, uint32_t resShift);
    void Shutdown(Dx12Context& dx12);

    void ResetHistory() noexcept {
        m_historyValid = false;
        m_prevRadianceValid = false;
    }

    // Executes ReSTIR GI + ReSTIR Reflections (Initial+Temporal, Spatial, A-Trous+Temporal Denoise).
    // On return, GetGiSrvIndex(), GetReflSrvIndex(), and GetTraceDepthNormalSrvIndex() are in SHADER_RESOURCE layout.
    void Render(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        const Camera& camera,
        uint32_t backBufferIndex,
        uint32_t sceneCbvIndex,
        uint32_t skyViewLutSrvIndex,
        uint32_t depthSrvIndex,
        uint32_t prevDepthSrvIndex,
        uint32_t gbufASrvIndex,
        uint32_t gbufBSrvIndex,
        uint32_t gbufCSrvIndex,
        uint32_t sunShadowSrvIndex,
        uint32_t materialsSrvIndex,
        uint32_t pointClampSamplerIndex,
        uint32_t linearClampSamplerIndex,
        const DxrAoShadows* dxr,
        const RestirGiReflectionsParams& params,
        GpuProfiler* profiler = nullptr);

    // Captures current frame's lit HDR image (after Sky + AlphaBlend) into the 5-mip previous-frame radiance pyramid
    // for next frame's multi-bounce GI and glossy reflections.
    void CapturePrevFrameRadiance(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        HdrPipeline& hdrPipeline,
        const DirectX::XMMATRIX& viewProj,
        float currentPreExposure);

    [[nodiscard]] bool IsInitialized() const noexcept { return m_initialized; }
    [[nodiscard]] bool IsDxrPathSupported() const noexcept { return m_dxrSupported; }
    [[nodiscard]] uint32_t GetResShift() const noexcept { return m_resShift; }
    [[nodiscard]] uint32_t GetGiSrvIndex() const noexcept { return m_giHistory[m_lastHistoryIdx].srvIndex; }
    [[nodiscard]] uint32_t GetReflSrvIndex() const noexcept { return m_reflHistory[m_lastHistoryIdx].srvIndex; }
    [[nodiscard]] uint32_t GetTraceDepthNormalSrvIndex() const noexcept { return m_traceDepthNormal[m_lastHistoryIdx].srvIndex; }

private:
    struct TextureTarget {
        Microsoft::WRL::ComPtr<D3D12MA::Allocation> allocation;
        uint32_t srvIndex = UINT32_MAX;
        uint32_t uavIndex = UINT32_MAX;
        D3D12_BARRIER_LAYOUT layout = D3D12_BARRIER_LAYOUT_UNDEFINED;
        D3D12_BARRIER_SYNC sync = D3D12_BARRIER_SYNC_NONE;
        D3D12_BARRIER_ACCESS access = D3D12_BARRIER_ACCESS_NO_ACCESS;
    };

    struct PyramidTarget {
        Microsoft::WRL::ComPtr<D3D12MA::Allocation> allocation;
        uint32_t fullSrvIndex = UINT32_MAX;
        uint32_t mip3SrvIndex = UINT32_MAX; // Single-mip SRV used by RestirBuildMaxHzbTailCS
        std::array<uint32_t, kPyramidMips> mipUavIndices{
            UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX
        };
        uint32_t mipCount = 0u;
        D3D12_BARRIER_LAYOUT layout = D3D12_BARRIER_LAYOUT_UNDEFINED;
        D3D12_BARRIER_SYNC sync = D3D12_BARRIER_SYNC_NONE;
        D3D12_BARRIER_ACCESS access = D3D12_BARRIER_ACCESS_NO_ACCESS;
    };

    struct ReservoirTexture {
        Microsoft::WRL::ComPtr<D3D12MA::Allocation> allocation;
        uint32_t srvIndex = UINT32_MAX;
        uint32_t uavIndex = UINT32_MAX;
        D3D12_BARRIER_LAYOUT layout = D3D12_BARRIER_LAYOUT_UNDEFINED;
        D3D12_BARRIER_SYNC sync = D3D12_BARRIER_SYNC_NONE;
        D3D12_BARRIER_ACCESS access = D3D12_BARRIER_ACCESS_NO_ACCESS;
    };

    [[nodiscard]] bool CreatePipelines(Dx12Context& dx12);
    [[nodiscard]] bool CreateConstantBuffers(Dx12Context& dx12);
    void ReleaseConstantBuffers(Dx12Context& dx12);
    [[nodiscard]] bool CreateFullResPyramids(Dx12Context& dx12, uint32_t width, uint32_t height);
    void ReleaseFullResPyramids(Dx12Context& dx12);
    [[nodiscard]] bool CreateTraceResources(Dx12Context& dx12, uint32_t traceW, uint32_t traceH);
    void ReleaseTraceResources(Dx12Context& dx12);

    [[nodiscard]] bool CreateSingleTexture(
        Dx12Context& dx12,
        TextureTarget& outTex,
        uint32_t width,
        uint32_t height,
        DXGI_FORMAT format,
        const wchar_t* debugName);
    void ReleaseSingleTexture(Dx12Context& dx12, TextureTarget& tex);

    [[nodiscard]] bool CreatePyramidTexture(
        Dx12Context& dx12,
        PyramidTarget& outPyr,
        uint32_t width,
        uint32_t height,
        DXGI_FORMAT format,
        uint32_t maxMips,
        const wchar_t* debugName);
    void ReleasePyramidTexture(Dx12Context& dx12, PyramidTarget& pyr);

    [[nodiscard]] bool CreateReservoirTexture(
        Dx12Context& dx12,
        ReservoirTexture& outTex,
        uint32_t width,
        uint32_t height,
        const wchar_t* debugName);
    void ReleaseReservoirTexture(Dx12Context& dx12, ReservoirTexture& tex);

    void TransitionTex(
        ID3D12GraphicsCommandList10* commandList,
        TextureTarget& tex,
        D3D12_BARRIER_LAYOUT layoutAfter,
        D3D12_BARRIER_SYNC syncAfter,
        D3D12_BARRIER_ACCESS accessAfter) noexcept;

    void TransitionPyramid(
        ID3D12GraphicsCommandList10* commandList,
        PyramidTarget& pyr,
        D3D12_BARRIER_LAYOUT layoutAfter,
        D3D12_BARRIER_SYNC syncAfter,
        D3D12_BARRIER_ACCESS accessAfter) noexcept;

    void TransitionResTex(
        ID3D12GraphicsCommandList10* commandList,
        ReservoirTexture& tex,
        D3D12_BARRIER_LAYOUT layoutAfter,
        D3D12_BARRIER_SYNC syncAfter,
        D3D12_BARRIER_ACCESS accessAfter) noexcept;

    // Shared & Non-DXR GPU-Accelerated PSOs
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_buildMaxHzbPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_buildMaxHzbTailPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_buildRadianceMipPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_giInitialSsPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_giSpatialSsPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_reflInitialSsPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_reflSpatialSsPso;
    std::array<Microsoft::WRL::ComPtr<ID3D12PipelineState>, 3> m_giDenoisePso;
    std::array<Microsoft::WRL::ComPtr<ID3D12PipelineState>, 3> m_reflDenoisePso;
    std::array<Microsoft::WRL::ComPtr<ID3D12PipelineState>, 3> m_fusedDenoisePso;

    // DXR 1.1+ Inline RayQuery PSOs (created only when RaytracingTier >= 1.1)
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_giInitialDxrPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_giSpatialDxrPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_reflInitialDxrPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_reflSpatialDxrPso;

    PyramidTarget m_maxHzb{};
    PyramidTarget m_prevRadiance{};

    std::array<TextureTarget, 2> m_traceDepthNormal{}; // R32G32B32A32_UINT: depth, shadedN, geoN, roughness
    std::array<ReservoirTexture, 2> m_giReservoirs{};
    std::array<ReservoirTexture, 2> m_reflReservoirs{};
    TextureTarget m_giRaw{};
    std::array<TextureTarget, 2> m_giHistory{};
    TextureTarget m_reflRaw{};
    std::array<TextureTarget, 2> m_reflHistory{};
    TextureTarget m_denoiseTemp{};
    TextureTarget m_denoiseTempRefl{};

    std::array<Microsoft::WRL::ComPtr<D3D12MA::Allocation>, kFrameCount> m_cbAlloc{};
    std::array<uint8_t*, kFrameCount> m_cbMapped{};
    std::array<uint32_t, kFrameCount> m_cbvIndices{ UINT32_MAX, UINT32_MAX, UINT32_MAX };

    DirectX::XMFLOAT4X4 m_prevViewProj{};
    DirectX::XMFLOAT4X4 m_prevInvViewProj{};
    DirectX::XMFLOAT4X4 m_prevRadViewProj{};
    DirectX::XMFLOAT2 m_prevJitterUv{ 0.0f, 0.0f };
    float m_prevPreExposure = 1.0f;

    uint32_t m_width = 0u;
    uint32_t m_height = 0u;
    uint32_t m_traceWidth = 0u;
    uint32_t m_traceHeight = 0u;
    uint32_t m_resShift = 1u;
    uint32_t m_currHistoryIdx = 0u;
    uint32_t m_lastHistoryIdx = 0u;

    bool m_historyValid = false;
    bool m_prevRadianceValid = false;
    bool m_prevRadianceFresh = false;
    bool m_dxrSupported = false;
    bool m_initialized = false;
};
