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
    uint32_t dstWidth;
    uint32_t dstHeight;
    uint32_t reserved[3];
};
static_assert(sizeof(DebugOverlayRootConstants) == 16 * sizeof(uint32_t),
    "DebugOverlayRootConstants must match 16 DWORDs.");

enum class HudDensity : uint8_t {
    Minimal = 0,
    Compact = 1,
    Full = 2,
};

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
    TaaToggle,
    TaaSharpenDown,
    TaaSharpenUp,
    TaaFeedbackMinDown,
    TaaFeedbackMinUp,
    TaaFeedbackMaxDown,
    TaaFeedbackMaxUp,
    TaaVarianceGammaDown,
    TaaVarianceGammaUp,
    AoToggle,
    AoHalfResToggle,
    AoRadiusDown,
    AoRadiusUp,
    AoIntensityDown,
    AoIntensityUp,
    AoThicknessDown,
    AoThicknessUp,
    ContactShadowToggle,
    ContactShadowDistDown,
    ContactShadowDistUp,
    ContactShadowThickDown,
    ContactShadowThickUp,
    RestirGiToggle,
    RestirReflToggle,
    RestirResToggle,
    RestirGiIntensityDown,
    RestirGiIntensityUp,
    RestirReflIntensityDown,
    RestirReflIntensityUp,
    HudDensityCycle,
    HudScaleDown,
    HudScaleUp,
    HudAlphaDown,
    HudAlphaUp,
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
    bool swRasterSupported = true;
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
    uint32_t restirResShift = 1u;
    float restirGiIntensity = 1.0f;
    float restirReflIntensity = 1.0f;
    bool dxrPathActive = false;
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
    double clearVisMs = 0.0;
    double cullMs = 0.0;
    double radixSortMs = 0.0;
    double visRasterMs = 0.0;
    double hzbMs = 0.0;
    double swDsvMs = 0.0;
    double localLightCullMs = 0.0;
    double eternaShadowOnlyMs = 0.0;
    double eternaShadowMs = 0.0;
    double visGbufferMs = 0.0;
    double sunShadowMaskMs = 0.0;
    double vbaoMainMs = 0.0;
    double vbaoDenoiseMs = 0.0;
    double contactShadowsMs = 0.0;
    double restirGiMs = 0.0;
    double restirReflMs = 0.0;
    double deferredLightMs = 0.0;
    double visShadeMs = 0.0;
    double skyMs = 0.0;
    double alphaBlendMs = 0.0;
    double taaMs = 0.0;
    double autoExposureMs = 0.0;
    double bloomMs = 0.0;
    double tonemapMs = 0.0;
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

// Renders a structured, interactive stats & controls HUD into a premultiplied
// B8G8R8A8 texture on the CPU (SDF glass cards + antialiased GDI text) and
// composites it over the LDR target via a bindless SM 6.9 compute shader.
class DebugOverlay final {
public:
    static constexpr uint32_t kWidth = 960;
    static constexpr uint32_t kHeight = 710;
    static constexpr uint32_t kBytesPerPixel = 4;
    static constexpr uint32_t kRowPitch = (kWidth * kBytesPerPixel + 255u) & ~255u;
    static constexpr uint32_t kUploadBufferCount = 3; // must match Dx12Context::kBackBufferCount
    static constexpr int32_t kOriginX = 16;
    static constexpr int32_t kOriginY = 16;
    static constexpr uint32_t kHistorySize = 64;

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

    void SetDensity(HudDensity density) noexcept;
    [[nodiscard]] HudDensity GetDensity() const noexcept { return m_density; }
    void CycleDensity() noexcept;

    void SetScale(float scale) noexcept;
    [[nodiscard]] float GetScale() const noexcept { return m_scale; }
    void StepScale(int32_t delta) noexcept;

    void SetPanelAlpha(float alpha) noexcept;
    [[nodiscard]] float GetPanelAlpha() const noexcept { return m_panelAlpha; }
    void StepPanelAlpha(float delta) noexcept;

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
    void ReleaseGdiObjects() noexcept;
    void RebuildStaticBackground(const OverlayUiData& data);
    void DrawUiToDib(const OverlayUiData& data);
    [[nodiscard]] uint64_t ComputeControlHash(const OverlayUiData& data) const noexcept;

    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_pipelineState;
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_textureAllocation;
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_uploadAllocations[kUploadBufferCount];
    uint8_t* m_uploadMapped[kUploadBufferCount]{};
    uint32_t m_srvIndex = UINT32_MAX;
    D3D12_BARRIER_LAYOUT m_layout = D3D12_BARRIER_LAYOUT_UNDEFINED;

    // Main premultiplied BGRA canvas
    HDC m_dc = nullptr;
    HBITMAP m_dib = nullptr;
    HGDIOBJ m_oldDib = nullptr;
    void* m_dibBits = nullptr;

    // Scratch grayscale text mask DIB (white text on black -> exact coverage)
    HDC m_textDc = nullptr;
    HBITMAP m_textDib = nullptr;
    HGDIOBJ m_oldTextDib = nullptr;
    void* m_textBits = nullptr;

    HFONT m_font = nullptr;
    HFONT m_boldFont = nullptr;
    HFONT m_titleFont = nullptr;
    HFONT m_uiFont = nullptr;
    HFONT m_uiBoldFont = nullptr;
    HFONT m_smallFont = nullptr;
    HGDIOBJ m_oldFont = nullptr;
    int m_lineHeight = 16;
    uint32_t m_panelWidth = 0;
    uint32_t m_panelHeight = 0;

    float m_frameTimeHistory[kHistorySize]{};
    uint32_t m_historyIndex = 0;
    uint32_t m_historyCount = 0;

    std::vector<ButtonRect> m_buttons;
    OverlayButtonId m_hoveredButton = OverlayButtonId::None;

    // Pre-rendered static background canvas (glass cards, drop shadows, borders,
    // accent bar, section headers, hairlines, sparkline track, hint pill).
    std::vector<uint32_t> m_staticBg;
    bool m_staticBgDirty = true;
    bool m_staticBgIsEternaPoly = true;
    HudDensity m_staticBgDensity = HudDensity::Compact;
    uint32_t m_staticBgWidth = 0;
    uint32_t m_staticBgHeight = 0;
    std::string m_staticBgAdapter;

    // Dirty/throttle tracking: redraw immediately on control/hover changes,
    // otherwise refresh telemetry/sparkline at ~10 Hz and skip redundant GPU uploads.
    uint64_t m_lastRedrawTickMs = 0;
    uint64_t m_overlayVersion = 0;
    uint64_t m_uploadedVersion = 0;
    uint64_t m_lastControlHash = 0;
    bool m_hasRenderedOnce = false;

    HudDensity m_density = HudDensity::Compact;
    float m_scale = 1.0f;
    float m_panelAlpha = 0.92f;
    bool m_enabled = true;
    bool m_initialized = false;
};
