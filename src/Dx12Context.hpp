#pragma once

#include "DebugOverlay.hpp"
#include "DepthBuffer.hpp"
#include "GpuProfiler.hpp"
#include "GpuUploader.hpp"
#include "HdrPipeline.hpp"
#include "LoadingScreen.hpp"
#include "MeshletScene.hpp"
#include "EternaPolyPipeline.hpp"
#include "SamplerManager.hpp"
#include "SceneConstants.hpp"
#include "ShadowQuality.hpp"
#include "SunAtmosphere.hpp"
#include "TemporalAA.hpp"
#include "TextureManager.hpp"
#include "ViewModes.hpp"

#include <d3d12.h>
#include <dxgi1_6.h>
#include <D3D12MemAlloc.h>
#include <wrl/client.h>

#include <array>
#include <atomic>
#include <bitset>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

class Camera;

enum class RenderPath : uint8_t {
    EternaPoly = 0,
    Lod0Meshlet = 1,
};

struct FrameDebugOptions {
    uint32_t viewMode = 0;
    bool cullingEnabled = true;
    bool enableHzbCull = true;
    bool enableSwRaster = true;
    ShadowQuality sunShadowQuality = ShadowQuality::High;
    ShadowQuality localShadowQuality = ShadowQuality::High;
    bool enableLocalLights = true;
    bool enableFlashlight = false;
    float deltaSeconds = 0.0f;
    float errorThresholdPx = 1.0f;
    bool showStatsOverlay = true;
    bool taaEnabled = true;
    float taaSharpen = 0.16f;
    float taaFeedbackMin = 0.04f;
    float taaFeedbackMax = 0.45f;
    float taaVarianceGamma = 1.50f;
    bool enableAo = true;
    uint32_t aoResShift = 0u; // 0 = Full, 1 = Half, 2 = Quarter
    float aoRadius = 1.65f;
    float aoIntensity = 1.45f;
    float aoThickness = 0.70f;
    bool enableContactShadows = true;
    float contactShadowDistance = 1.75f;
    float contactShadowThickness = 0.40f;
    bool enableRestirGi = true;
    bool enableRestirReflections = true;
    uint32_t restirResShift = 1u; // 1 = Half-Res (default), 0 = Full-Res
    float restirGiIntensity = 1.0f;
    float restirReflIntensity = 1.0f;
    float cpuFrameMs = 0.0f;
    float fps = 0.0f;
    float cameraMoveSpeed = 0.0f;
    HdrPostProcessSettings hdrSettings{};
};

static_assert(D3D12_SDK_VERSION == 620,
    "Must build against DirectX 12 Agility SDK 1.620.1 (D3D12_SDK_VERSION == 620).");
static_assert(D3D_SHADER_MODEL_6_9 == 0x69,
    "Must build against headers defining Shader Model 6.9.");

class Dx12Context final {
public:
    static constexpr uint32_t kBackBufferCount = 3;
    static constexpr uint32_t kMaxFramesInFlight = 2;
    static constexpr uint32_t kBindlessDescriptorCapacity = 16384;
    static constexpr uint32_t kInvalidDescriptorIndex = UINT32_MAX;

#ifdef _DEBUG
    static constexpr bool kDefaultDebugLayer = true;
#else
    static constexpr bool kDefaultDebugLayer = false;
#endif

    Dx12Context() = default;
    ~Dx12Context();

    Dx12Context(const Dx12Context&) = delete;
    Dx12Context& operator=(const Dx12Context&) = delete;
    Dx12Context(Dx12Context&&) = delete;
    Dx12Context& operator=(Dx12Context&&) = delete;

    [[nodiscard]] bool Initialize(
        HWND hwnd,
        uint32_t width,
        uint32_t height,
        bool enableDebugLayer = kDefaultDebugLayer,
        const std::filesystem::path& scenePath = {},
        const EternaPolySceneBuildOptions& eternaPolyBuildOptions = {},
        RenderPath renderPath = RenderPath::EternaPoly,
        const LoadingProgressFn& onProgress = {});
    void Shutdown();

    [[nodiscard]] bool Resize(uint32_t width, uint32_t height);
    void SetMinimized(bool minimized) noexcept { m_minimized = minimized; }
    [[nodiscard]] bool IsMinimized() const noexcept { return m_minimized; }
    void SetVSync(bool enabled) noexcept { m_vsyncEnabled = enabled; }
    [[nodiscard]] bool IsVSyncEnabled() const noexcept { return m_vsyncEnabled; }

    [[nodiscard]] bool RenderFrame(
        const Camera& camera,
        bool* outRendered = nullptr,
        const FrameDebugOptions& debugOptions = {},
        const SunLightSettings& sunSettings = {},
        const PhysicalCameraExposure& cameraExposure = {});

    [[nodiscard]] uint32_t GetErrorCount() const noexcept { return m_debugMessageErrorCount.load(std::memory_order_relaxed); }
    [[nodiscard]] uint32_t GetWarningCount() const noexcept { return m_debugMessageWarningCount.load(std::memory_order_relaxed); }
    [[nodiscard]] D3D_SHADER_MODEL GetHighestShaderModel() const noexcept { return m_highestShaderModel; }
    [[nodiscard]] D3D12_MESH_SHADER_TIER GetMeshShaderTier() const noexcept { return m_meshShaderTier; }
    [[nodiscard]] bool SupportsAtomicInt64Typed() const noexcept { return m_supportsAtomicInt64Typed; }

    // Minimal subsystem accessors
    [[nodiscard]] ID3D12Device16* GetDevice() const noexcept { return m_device.Get(); }
    [[nodiscard]] D3D12MA::Allocator* GetAllocator() const noexcept { return m_allocator.Get(); }
    [[nodiscard]] ID3D12CommandQueue* GetCommandQueue() const noexcept { return m_commandQueue.Get(); }
    [[nodiscard]] ID3D12RootSignature* GetUniversalRootSignature() const noexcept { return m_universalRootSignature.Get(); }
    [[nodiscard]] DXGI_FORMAT GetRtvFormat() const noexcept { return m_rtvFormat; }
    [[nodiscard]] GpuUploader& GetGpuUploader() noexcept { return m_gpuUploader; }
    [[nodiscard]] SamplerManager& GetSamplerManager() noexcept { return m_samplerManager; }
    [[nodiscard]] TextureManager& GetTextureManager() noexcept { return m_textureManager; }
    [[nodiscard]] RenderPath GetRenderPath() const noexcept { return m_renderPath; }
    [[nodiscard]] const EternaPolyPipeline& GetEternaPolyPipeline() const noexcept { return m_eternaPolyPipeline; }
    [[nodiscard]] const MeshletScene& GetMeshletScene() const noexcept { return m_meshletScene; }
    [[nodiscard]] DebugOverlay& GetDebugOverlay() noexcept { return m_debugOverlay; }
    [[nodiscard]] const GpuFrameTimings& GetLastGpuTimings() const noexcept { return m_gpuProfiler.GetLastTimings(); }
    [[nodiscard]] uint32_t GetWidth() const noexcept { return m_width; }
    [[nodiscard]] uint32_t GetHeight() const noexcept { return m_height; }
    [[nodiscard]] const std::string& GetAdapterName() const noexcept { return m_adapterName; }
    [[nodiscard]] bool CanWaitForGpu() const noexcept { return m_commandQueue && m_fence && m_fenceEvent; }
    [[nodiscard]] bool WaitForGpu();

    [[nodiscard]] uint32_t AllocateBindlessSlot();
    void FreeBindlessSlot(uint32_t index);
    [[nodiscard]] D3D12_CPU_DESCRIPTOR_HANDLE GetBindlessCpuHandle(uint32_t index) const noexcept;

private:
    struct FrameContext {
        Microsoft::WRL::ComPtr<ID3D12CommandAllocator> commandAllocator;
        uint64_t fenceValue = 0;
    };

    bool CreateDeviceAndQueue();
    bool VerifyModernFeatures();
    bool CreateAllocator();
    bool CreateBindlessDescriptorHeap();
    bool CreateSwapChain(HWND hwnd, uint32_t width, uint32_t height);
    bool CreateRtvHeapAndBackBuffers();
    bool CreateFrameResources();
    bool CreateUniversalRootSignature();
    [[nodiscard]] bool WaitForFenceValue(uint64_t fenceValue);

    [[nodiscard]] D3D12_CPU_DESCRIPTOR_HANDLE GetRtvHandle(uint32_t backBufferIndex) const noexcept;

    static void __stdcall OnD3d12DebugMessage(
        D3D12_MESSAGE_CATEGORY category,
        D3D12_MESSAGE_SEVERITY severity,
        D3D12_MESSAGE_ID id,
        LPCSTR description,
        void* context);

    Microsoft::WRL::ComPtr<IDXGIFactory7> m_factory;
    Microsoft::WRL::ComPtr<IDXGIAdapter1> m_adapter;
    std::string m_adapterName;
    Microsoft::WRL::ComPtr<ID3D12Device16> m_device;
    Microsoft::WRL::ComPtr<D3D12MA::Allocator> m_allocator;
    Microsoft::WRL::ComPtr<ID3D12InfoQueue1> m_infoQueue;
    DWORD m_infoQueueCookie = 0;

    Microsoft::WRL::ComPtr<ID3D12CommandQueue> m_commandQueue;
    Microsoft::WRL::ComPtr<IDXGISwapChain4> m_swapChain;
    HANDLE m_swapChainWaitableObject = nullptr;

    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> m_rtvHeap;
    uint32_t m_rtvDescriptorSize = 0;
    std::array<Microsoft::WRL::ComPtr<ID3D12Resource>, kBackBufferCount> m_backBuffers{};
    std::array<uint64_t, kBackBufferCount> m_backBufferFenceValues{};

    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> m_bindlessHeap;
    uint32_t m_bindlessDescriptorSize = 0;
    uint32_t m_bindlessNextSlot = 0;
    std::vector<uint32_t> m_bindlessFreeSlots;
    std::bitset<kBindlessDescriptorCapacity> m_bindlessSlotInUse{};

    std::array<FrameContext, kMaxFramesInFlight> m_frames{};
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList10> m_commandList;
    Microsoft::WRL::ComPtr<ID3D12RootSignature> m_universalRootSignature;

    DepthBuffer m_depthBuffer;
    GpuUploader m_gpuUploader;
    HdrPipeline m_hdrPipeline;
    TemporalAA m_temporalAA;
    SamplerManager m_samplerManager;
    TextureManager m_textureManager;
    SceneConstants m_sceneConstants;
    SunAtmosphere m_sunAtmosphere;
    EternaPolyPipeline m_eternaPolyPipeline;
    MeshletScene m_meshletScene;
    GpuProfiler m_gpuProfiler;
    DebugOverlay m_debugOverlay;
    RenderPath m_renderPath = RenderPath::EternaPoly;

    Microsoft::WRL::ComPtr<ID3D12Fence> m_fence;
    HANDLE m_fenceEvent = nullptr;
    uint64_t m_nextFenceValue = 0;

    uint32_t m_currentFrameIndex = 0;
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    uint32_t m_swapChainFlags = 0;
    DXGI_FORMAT m_swapChainFormat = DXGI_FORMAT_R8G8B8A8_UNORM;
    DXGI_FORMAT m_rtvFormat = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    D3D_SHADER_MODEL m_highestShaderModel = D3D_SHADER_MODEL_NONE;
    D3D12_MESH_SHADER_TIER m_meshShaderTier = D3D12_MESH_SHADER_TIER_NOT_SUPPORTED;
    bool m_supportsAtomicInt64Typed = false;

    bool m_initialized = false;
    bool m_minimized = false;
    bool m_tearingSupported = false;
    bool m_vsyncEnabled = true;
    bool m_debugLayerRequested = false;
    bool m_debugLayerActive = false;
    std::atomic<uint32_t> m_debugMessageErrorCount{ 0 };
    std::atomic<uint32_t> m_debugMessageWarningCount{ 0 };
};
