#pragma once

#include <D3D12MemAlloc.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <Windows.h>

#include <cstdint>
#include <string>
#include <vector>

class Dx12Context;

struct DebugOverlayRootConstants {
    uint32_t ldrUavIndex;
    uint32_t overlaySrvIndex;
    uint32_t screenWidth;
    uint32_t screenHeight;
    uint32_t overlayWidth;
    uint32_t overlayHeight;
    int32_t originX;
    int32_t originY;
    uint32_t panelWidth;
    uint32_t panelHeight;
    uint32_t panelAlpha;
    uint32_t reserved[5];
};
static_assert(sizeof(DebugOverlayRootConstants) == 16 * sizeof(uint32_t),
    "DebugOverlayRootConstants must match 16 DWORDs.");

enum class OverlayButtonId : uint8_t {
    None = 0,
    ToggleVSync,
    ToggleCulling,
    ToggleHzb,
    ToggleSwRaster,
    CycleViewMode,
    ErrorMinus,
    ErrorPlus,
    CycleTonemapper,
    ToggleAutoExposure,
    ToggleBloom,
    ExposureMinus,
    ExposurePlus,
    ApertureMinus,
    AperturePlus,
    ShutterMinus,
    ShutterPlus,
    IsoMinus,
    IsoPlus,
    ResetExposure,
    AutoExpMinEvMinus,
    AutoExpMinEvPlus,
    AutoExpMaxEvMinus,
    AutoExpMaxEvPlus,
    CycleSunShadowQuality,
    CycleLocalShadowQuality,
    ToggleLocalLights,
    ToggleFlashlight,
    TogglePcss,
};

struct OverlayUiData {
    bool isEternaPoly = true;
    std::string adapterName;
    uint32_t width = 0;
    uint32_t height = 0;
    bool vsyncEnabled = true;
    bool cullingEnabled = true;
    bool hzbEnabled = true;
    bool swRasterEnabled = true;
    bool sunShadowsOn = true;
    bool localShadowsOn = true;
    std::string sunShadowQualityName;
    std::string localShadowQualityName;
    bool localLightsEnabled = true;
    bool flashlightEnabled = false;
    bool pcssEnabled = true;
    bool swRasterSupported = true;
    float errorThresholdPx = 1.0f;
    std::string viewModeName;

    std::string tonemapOperatorName;
    bool autoExposureEnabled = true;
    bool bloomEnabled = true;
    float exposureCompensationEv = 0.0f;
    bool exposureTelemetryValid = false;
    float exposureMultiplier = 1.0f;
    float effectiveEv100 = 14.64f;
    float cameraAperture = 16.0f;
    float cameraShutterSpeed = 1.0f / 100.0f;
    float cameraIso = 100.0f;
    float cameraBaseEv100 = 14.64f;
    float autoExpMinEv100 = 11.0f;
    float autoExpMaxEv100 = 18.0f;

    float fps = 0.0f;
    float cpuFrameMs = 0.0f;
    float cameraMoveSpeed = 0.0f;
    bool gpuTimingsValid = false;
    double gpuFrameMs = 0.0;
    double cullMs = 0.0;
    double visRasterMs = 0.0;
    double hzbMs = 0.0;
    double eternaShadowMs = 0.0;
    double visShadeMs = 0.0;
    double skyMs = 0.0;
    double alphaBlendMs = 0.0;
    double postProcessMs = 0.0;
    double overlayMs = 0.0;

    uint64_t sourceTriangles = 0;
    uint32_t instanceCount = 0;
    uint32_t groupOrMeshletCount = 0;
    uint32_t residentPages = 0;
    uint32_t totalPages = 0;
    double residentMb = 0.0;
    double poolCapacityMb = 0.0;

    bool cullStatsValid = false;
    uint64_t visibleTriangles = 0;
    uint32_t visibleClusters = 0;
    uint32_t hwClusters = 0;
    uint32_t swClusters = 0;
    uint32_t maskClusters = 0;
    uint32_t blendClusters = 0;
    uint32_t culledFrustumCone = 0;
    uint32_t culledHzb = 0;

    bool eternaShadowStatsValid = false;
    uint32_t eternaShadowReqPages = 0;
    uint32_t eternaShadowCachedHits = 0;
    uint32_t eternaShadowDirtyPages = 0;
    uint32_t localShadowReqPages = 0;
    uint32_t localShadowCachedHits = 0;
    uint32_t localShadowDirtyPages = 0;
    uint32_t localShadowAllocFails = 0;
    uint32_t localLightCount = 0;
    uint32_t localShadowLights = 0;
    uint32_t localShadowViews = 0;
    uint32_t localViews1024 = 0;
    uint32_t localViews512 = 0;
    uint32_t localViews256 = 0;
    uint32_t localViews128 = 0;
};

// Renders a structured, interactive stats & controls HUD into an R8G8B8A8
// texture on the CPU (GDI) and blends it over the LDR target via compute.
class DebugOverlay final {
public:
    static constexpr uint32_t kWidth = 960;
    static constexpr uint32_t kHeight = 384;
    static constexpr uint32_t kBytesPerPixel = 4;
    static constexpr uint32_t kRowPitch = (kWidth * kBytesPerPixel + 255u) & ~255u;
    static constexpr uint32_t kUploadBufferCount = 3; // must match Dx12Context::kBackBufferCount
    static constexpr int32_t kOriginX = 16;
    static constexpr int32_t kOriginY = 16;

    DebugOverlay() = default;
    ~DebugOverlay();

    DebugOverlay(const DebugOverlay&) = delete;
    DebugOverlay& operator=(const DebugOverlay&) = delete;
    DebugOverlay(DebugOverlay&&) = delete;
    DebugOverlay& operator=(DebugOverlay&&) = delete;

    [[nodiscard]] bool Initialize(Dx12Context& dx12);
    void Shutdown(Dx12Context& dx12);

    void SetEnabled(bool enabled) noexcept { m_enabled = enabled; }
    [[nodiscard]] bool IsEnabled() const noexcept { return m_enabled; }

    [[nodiscard]] OverlayButtonId HitTest(int32_t clientX, int32_t clientY) const noexcept;
    void SetHoveredButton(OverlayButtonId id) noexcept { m_hoveredButton = id; }

    void Render(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        ID3D12Resource* ldrResource,
        uint32_t ldrUavIndex,
        uint32_t screenWidth,
        uint32_t screenHeight,
        uint32_t backBufferIndex,
        const OverlayUiData& data);

private:
    struct ButtonRect {
        OverlayButtonId id = OverlayButtonId::None;
        int32_t x = 0;
        int32_t y = 0;
        int32_t w = 0;
        int32_t h = 0;
    };

    [[nodiscard]] bool CreateResources(Dx12Context& dx12);
    [[nodiscard]] bool CreatePipeline(Dx12Context& dx12);
    void DrawUiToDib(const OverlayUiData& data);

    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_pipelineState;
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_textureAllocation;
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_uploadAllocations[kUploadBufferCount];
    uint8_t* m_uploadMapped[kUploadBufferCount]{};
    uint32_t m_srvIndex = UINT32_MAX;
    D3D12_BARRIER_LAYOUT m_layout = D3D12_BARRIER_LAYOUT_UNDEFINED;

    HDC m_dc = nullptr;
    HBITMAP m_dib = nullptr;
    HGDIOBJ m_oldDib = nullptr;
    HFONT m_font = nullptr;
    HFONT m_boldFont = nullptr;
    HGDIOBJ m_oldFont = nullptr;
    void* m_dibBits = nullptr;
    int m_lineHeight = 16;
    uint32_t m_panelWidth = 0;
    uint32_t m_panelHeight = 0;

    std::vector<ButtonRect> m_buttons;
    OverlayButtonId m_hoveredButton = OverlayButtonId::None;

    bool m_enabled = true;
    bool m_initialized = false;
};
