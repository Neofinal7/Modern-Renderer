#pragma once

#include "DxrAoShadows.hpp"
#include "LoadingScreen.hpp"
#include "EternaPolyCulling.hpp"
#include "EternaPolyScene.hpp"
#include "EternaPolyVisibility.hpp"
#include "EternaShadowMap.hpp"
#include "LocalLightSystem.hpp"
#include "RestirGiReflections.hpp"
#include "ScreenSpaceAoShadows.hpp"

#include <DirectXMath.h>
#include <d3d12.h>

#include <cstdint>
#include <filesystem>

class Camera;
class DepthBuffer;
class Dx12Context;
class GpuProfiler;
class HdrPipeline;

class EternaPolyPipeline final {
public:
    EternaPolyPipeline() = default;
    ~EternaPolyPipeline() = default;

    EternaPolyPipeline(const EternaPolyPipeline&) = delete;
    EternaPolyPipeline& operator=(const EternaPolyPipeline&) = delete;
    EternaPolyPipeline(EternaPolyPipeline&&) = delete;
    EternaPolyPipeline& operator=(EternaPolyPipeline&&) = delete;

    [[nodiscard]] bool Initialize(
        Dx12Context& dx12,
        const DepthBuffer& depthBuffer,
        uint32_t width,
        uint32_t height,
        const std::filesystem::path& scenePath = {},
        const EternaPolySceneBuildOptions& buildOptions = {},
        const LoadingProgressFn& onProgress = {});

    [[nodiscard]] bool Resize(
        Dx12Context& dx12,
        const DepthBuffer& depthBuffer,
        uint32_t width,
        uint32_t height);

    void Shutdown(Dx12Context& dx12);

    void PrepareFrame(
        ID3D12GraphicsCommandList10* commandList,
        uint32_t backBufferIndex,
        const Camera& camera,
        const EternaPolyRenderOptions& options);

    struct LightingAndShadowBindings {
        EternaShadowSceneBindings eternaShadow{};
        LocalLightsSceneBindings localLights{};
    };

    [[nodiscard]] LightingAndShadowBindings BeginLightingAndShadowFrame(
        uint32_t backBufferIndex,
        const Camera& camera,
        const SunLightSettings& sunSettings,
        uint32_t screenWidth,
        uint32_t screenHeight,
        ShadowQuality sunShadowQuality,
        ShadowQuality localShadowQuality,
        bool enableLocalLights,
        bool enableFlashlight,
        float deltaSeconds);

    void RenderVisibilityAndShade(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        DepthBuffer& depthBuffer,
        HdrPipeline& hdrPipeline,
        GpuProfiler& profiler,
        uint32_t sceneCbvIndex,
        const EternaPolyRenderOptions& options,
        const Camera* camera = nullptr,
        uint32_t backBufferIndex = 0u,
        uint32_t frameIndex = 0u,
        uint32_t pointClampSamplerIndex = UINT32_MAX,
        uint32_t linearClampSamplerIndex = UINT32_MAX,
        DirectX::XMFLOAT3 sunDirection = { 0.0f, 1.0f, 0.0f },
        const EternaPolyAoShadowContext* aoSettings = nullptr);

    void RenderAlphaBlend(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        DepthBuffer& depthBuffer,
        HdrPipeline& hdrPipeline,
        uint32_t sceneCbvIndex,
        const EternaPolyRenderOptions& options);

    void CapturePrevFrameRadiance(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        HdrPipeline& hdrPipeline,
        const DirectX::XMMATRIX& viewProj,
        float currentPreExposure);

    [[nodiscard]] bool SetRestirResolutionShift(Dx12Context& dx12, uint32_t resShift);
    [[nodiscard]] bool IsDxrActive() const noexcept { return m_dxrAoShadows.IsAvailable(); }

    void EndFrame(
        ID3D12GraphicsCommandList10* commandList,
        uint32_t backBufferIndex,
        const Camera& camera);

    [[nodiscard]] const EternaPolyScene& GetScene() const noexcept { return m_scene; }
    [[nodiscard]] const EternaPolyCulling& GetCulling() const noexcept { return m_culling; }
    [[nodiscard]] const EternaPolyVisibility& GetVisibility() const noexcept { return m_visibility; }
    [[nodiscard]] const EternaShadowMap& GetEternaShadowMap() const noexcept { return m_eternaShadow; }
    [[nodiscard]] const LocalLightSystem& GetLocalLightSystem() const noexcept { return m_localLights; }

    [[nodiscard]] DirectX::XMFLOAT3 GetBoundsCenter() const noexcept { return m_scene.GetBoundsCenter(); }
    [[nodiscard]] float GetBoundsRadius() const noexcept { return m_scene.GetBoundsRadius(); }
    [[nodiscard]] bool SupportsSwRaster() const noexcept { return m_visibility.SupportsSwRaster(); }

private:
    EternaPolyScene m_scene;
    EternaPolyCulling m_culling;
    EternaPolyVisibility m_visibility;
    EternaShadowMap m_eternaShadow;
    LocalLightSystem m_localLights;
    ScreenSpaceAoShadows m_ssAoShadows;
    DxrAoShadows m_dxrAoShadows;
    RestirGiReflections m_restirGiRefl;
    bool m_initialized = false;
};
