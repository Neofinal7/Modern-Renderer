#pragma once

#include <D3D12MemAlloc.h>
#include <DirectXMath.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>

class Camera;
class Dx12Context;
class GpuProfiler;

struct ScreenSpaceAoShadowParams {
    // VBAO settings
    bool enableAo = true;
    uint32_t aoResShift = 0u;        // 0 = Full-Res (default), 1 = Half-Res, 2 = Quarter-Res
    float aoRadius = 1.65f;          // World-space radius (meters)
    float aoIntensity = 1.45f;       // Power curve exponent (1.0 = linear)
    float aoThickness = 0.70f;       // Base assumed occluder thickness for bitmask arc (meters)
    float aoFalloffStart = 0.35f;    // Fraction of radius where attenuation begins
    float aoNormalBias = 0.015f;     // World-space offset along shaded normal
    uint32_t aoSliceCount = 4u;      // Slices per pixel
    uint32_t aoStepsPerSide = 6u;    // Steps per side per slice
    float aoTemporalBlend = 0.14f;   // Weight of current frame in temporal filter
    bool resetHistory = false;

    // Bend-style contact shadow settings
    bool enableContactShadows = true;
    uint32_t contactShadowMaxSteps = 32u;      // Clamped to [1, 64]
    float contactShadowMaxDistance = 1.75f;    // World-space ray length (meters)
    float contactShadowMaxThickness = 0.40f;   // World-space thickness heuristic (meters)
    float contactShadowDepthBias = 0.010f;     // Linear Z bias (meters)
    float contactShadowFadeStartRatio = 0.65f; // Fraction of maxSteps where distance fade starts

    // Frame & pyramid info
    uint32_t hzbMipCount = 1u;
    uint32_t frameIndex = 0u;
    DirectX::XMFLOAT3 sunDirection{ 0.0f, 1.0f, 0.0f }; // Normalized vector pointing toward the sun
};

struct ScreenSpaceAoRootConstants {
    uint32_t aoCbvIndex;
    uint32_t depthSrvIndex;
    uint32_t hzbSrvIndex;
    uint32_t gbufCSrvIndex;
    uint32_t aoTargetIndex;
    uint32_t aoHistorySrvIndex;
    uint32_t aoOutUavIndex;
    uint32_t pointClampSamplerIndex;
    uint32_t linearClampSamplerIndex;
    uint32_t screenWidth;
    uint32_t screenHeight;
    uint32_t reserved[5];
};
static_assert(sizeof(ScreenSpaceAoRootConstants) == 16 * sizeof(uint32_t),
    "ScreenSpaceAoRootConstants must match 16 DWORDs.");

struct ContactShadowRootConstants {
    uint32_t shadowCbvIndex;
    uint32_t depthSrvIndex;
    uint32_t shadowOutUavIndex;
    uint32_t screenWidth;
    uint32_t screenHeight;
    uint32_t reserved[11];
};
static_assert(sizeof(ContactShadowRootConstants) == 16 * sizeof(uint32_t),
    "ContactShadowRootConstants must match 16 DWORDs.");

struct alignas(16) ScreenSpaceAoConstantsData {
    DirectX::XMFLOAT4X4 viewProj;
    DirectX::XMFLOAT4X4 invViewProj;
    DirectX::XMFLOAT4X4 prevViewProj;
    DirectX::XMFLOAT4 cameraPos;
    DirectX::XMFLOAT4 camRight;
    DirectX::XMFLOAT4 camUp;
    DirectX::XMFLOAT4 camForward;
    DirectX::XMFLOAT2 resolution;
    DirectX::XMFLOAT2 invResolution;
    float radius;
    float intensity;
    float thickness;
    float falloffStart;
    uint32_t hzbMipCount;
    uint32_t frameIndex;
    uint32_t sliceCount;
    uint32_t stepsPerSide;
    float temporalBlend;
    uint32_t historyValid;
    float normalBias;
    float pad0;
};
static_assert((sizeof(ScreenSpaceAoConstantsData) % 16) == 0,
    "ScreenSpaceAoConstantsData must be 16-byte aligned.");

struct alignas(16) ContactShadowConstantsData {
    DirectX::XMFLOAT4X4 viewProj;
    DirectX::XMFLOAT4X4 invViewProj;
    DirectX::XMFLOAT4 cameraPos;
    DirectX::XMFLOAT4 sunDirection;
    DirectX::XMFLOAT2 resolution;
    DirectX::XMFLOAT2 invResolution;
    DirectX::XMFLOAT2 stepDirPx;
    float slope;
    uint32_t majorIsX;
    int32_t majorSign;
    int32_t minorSign;
    int32_t lineBaseOffset;
    uint32_t maxSteps;
    float maxRayDistance;
    float maxThickness;
    float depthBias;
    float fadeStartRatio;
};
static_assert((sizeof(ContactShadowConstantsData) % 16) == 0,
    "ContactShadowConstantsData must be 16-byte aligned.");

class ScreenSpaceAoShadows final {
public:
    static constexpr uint32_t kFrameCount = 3u;
    static constexpr uint32_t kContactShadowWaveSize = 64u;
    static constexpr DXGI_FORMAT kOutputFormat = DXGI_FORMAT_R8_UNORM;

    ScreenSpaceAoShadows() = default;
    ~ScreenSpaceAoShadows();

    ScreenSpaceAoShadows(const ScreenSpaceAoShadows&) = delete;
    ScreenSpaceAoShadows& operator=(const ScreenSpaceAoShadows&) = delete;
    ScreenSpaceAoShadows(ScreenSpaceAoShadows&&) = delete;
    ScreenSpaceAoShadows& operator=(ScreenSpaceAoShadows&&) = delete;

    [[nodiscard]] bool Initialize(Dx12Context& dx12, uint32_t width, uint32_t height);
    [[nodiscard]] bool Resize(Dx12Context& dx12, uint32_t width, uint32_t height);
    void Shutdown(Dx12Context& dx12);

    void ResetHistory() noexcept { m_historyValid = false; }

    // Runs VBAO + bilateral/temporal denoise and Bend-style epipolar contact shadows.
    // All input textures (depth, optional hzb, gbufC) must already be in SHADER_RESOURCE layout.
    // On return, GetAoSrvIndex(), GetRawAoSrvIndex(), and GetContactShadowSrvIndex() are
    // transitioned to SHADER_RESOURCE layout and ready for deferred lighting or debug view modes.
    void Render(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        const Camera& camera,
        uint32_t backBufferIndex,
        uint32_t depthSrvIndex,
        uint32_t hzbSrvIndex,
        uint32_t gbufCSrvIndex,
        uint32_t pointClampSamplerIndex,
        uint32_t linearClampSamplerIndex,
        const ScreenSpaceAoShadowParams& params,
        GpuProfiler* profiler = nullptr);

    [[nodiscard]] bool IsInitialized() const noexcept { return m_initialized; }
    // Denoised final AO (R8_UNORM, [0, 1], 1.0 = unoccluded).
    [[nodiscard]] uint32_t GetAoSrvIndex() const noexcept { return m_aoHistory[m_lastWrittenHistoryIndex].srvIndex; }
    // Raw pre-denoise AO (R8_UNORM, [0, 1], 1.0 = unoccluded).
    [[nodiscard]] uint32_t GetRawAoSrvIndex() const noexcept { return m_aoRaw.srvIndex; }
    // Contact shadow mask (R8_UNORM, [0, 1], 1.0 = lit, 0.0 = occluded).
    [[nodiscard]] uint32_t GetContactShadowSrvIndex() const noexcept { return m_contactShadow.srvIndex; }

private:
    struct TextureTarget {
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
    [[nodiscard]] bool CreateTargets(Dx12Context& dx12, uint32_t width, uint32_t height);
    void ReleaseTargets(Dx12Context& dx12);

    [[nodiscard]] bool CreateSingleTarget(
        Dx12Context& dx12,
        TextureTarget& outTarget,
        uint32_t width,
        uint32_t height,
        const wchar_t* debugName);
    void ReleaseSingleTarget(Dx12Context& dx12, TextureTarget& target);

    void TransitionTarget(
        ID3D12GraphicsCommandList10* commandList,
        TextureTarget& target,
        D3D12_BARRIER_LAYOUT layoutAfter,
        D3D12_BARRIER_SYNC syncAfter,
        D3D12_BARRIER_ACCESS accessAfter) noexcept;

    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_vbaoMainPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_vbaoDenoisePso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_contactShadowPso;

    TextureTarget m_aoRaw{};
    std::array<TextureTarget, 2> m_aoHistory{};
    TextureTarget m_contactShadow{};

    std::array<Microsoft::WRL::ComPtr<D3D12MA::Allocation>, kFrameCount> m_aoCbAlloc{};
    std::array<uint8_t*, kFrameCount> m_aoCbMapped{};
    std::array<uint32_t, kFrameCount> m_aoCbvIndices{ UINT32_MAX, UINT32_MAX, UINT32_MAX };

    std::array<Microsoft::WRL::ComPtr<D3D12MA::Allocation>, kFrameCount> m_csCbAlloc{};
    std::array<uint8_t*, kFrameCount> m_csCbMapped{};
    std::array<uint32_t, kFrameCount> m_csCbvIndices{ UINT32_MAX, UINT32_MAX, UINT32_MAX };

    DirectX::XMFLOAT4X4 m_prevViewProj{};
    uint32_t m_currHistoryIndex = 0u;
    uint32_t m_lastWrittenHistoryIndex = 0u;
    uint32_t m_width = 0u;
    uint32_t m_height = 0u;
    bool m_historyValid = false;
    uint32_t m_lastAoResShift = 0u;
    bool m_initialized = false;
};
