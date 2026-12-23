#pragma once

#include "LoadingScreen.hpp"
#include "NaniteCulling.hpp"
#include "NaniteScene.hpp"
#include "NaniteVisibility.hpp"
#include "VirtualShadowMap.hpp"

#include <DirectXMath.h>
#include <d3d12.h>

#include <cstdint>
#include <filesystem>

class Camera;
class DepthBuffer;
class Dx12Context;
class GpuProfiler;
class HdrPipeline;

class NanitePipeline final {
public:
    NanitePipeline() = default;
    ~NanitePipeline() = default;

    NanitePipeline(const NanitePipeline&) = delete;
    NanitePipeline& operator=(const NanitePipeline&) = delete;
    NanitePipeline(NanitePipeline&&) = delete;
    NanitePipeline& operator=(NanitePipeline&&) = delete;

    [[nodiscard]] bool Initialize(
        Dx12Context& dx12,
        const DepthBuffer& depthBuffer,
        uint32_t width,
        uint32_t height,
        const std::filesystem::path& scenePath = {},
        const NaniteSceneBuildOptions& buildOptions = {},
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
        const NaniteRenderOptions& options);

    [[nodiscard]] VsmSceneBindings BeginVsmFrame(
        uint32_t backBufferIndex,
        const Camera& camera,
        const SunLightSettings& sunSettings,
        uint32_t screenWidth,
        uint32_t screenHeight,
        bool enableShadows);

    void RenderVisibilityAndShade(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        DepthBuffer& depthBuffer,
        HdrPipeline& hdrPipeline,
        GpuProfiler& profiler,
        uint32_t sceneCbvIndex,
        const NaniteRenderOptions& options);

    void RenderAlphaBlend(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        DepthBuffer& depthBuffer,
        HdrPipeline& hdrPipeline,
        uint32_t sceneCbvIndex,
        const NaniteRenderOptions& options);

    void EndFrame(
        ID3D12GraphicsCommandList10* commandList,
        uint32_t backBufferIndex,
        const Camera& camera);

    [[nodiscard]] const NaniteScene& GetScene() const noexcept { return m_scene; }
    [[nodiscard]] const NaniteCulling& GetCulling() const noexcept { return m_culling; }
    [[nodiscard]] const NaniteVisibility& GetVisibility() const noexcept { return m_visibility; }
    [[nodiscard]] const VirtualShadowMap& GetVirtualShadowMap() const noexcept { return m_vsm; }

    [[nodiscard]] DirectX::XMFLOAT3 GetBoundsCenter() const noexcept { return m_scene.GetBoundsCenter(); }
    [[nodiscard]] float GetBoundsRadius() const noexcept { return m_scene.GetBoundsRadius(); }
    [[nodiscard]] bool SupportsSwRaster() const noexcept { return m_visibility.SupportsSwRaster(); }

private:
    NaniteScene m_scene;
    NaniteCulling m_culling;
    NaniteVisibility m_visibility;
    VirtualShadowMap m_vsm;
    bool m_initialized = false;
};
