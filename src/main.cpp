#include "Camera.hpp"
#include "Dx12Context.hpp"
#include "LoadingScreen.hpp"
#include "PerfBenchmark.hpp"
#include "ViewModes.hpp"

#include <Windows.h>
#include <windowsx.h>
#ifdef IsMinimized
#undef IsMinimized
#endif
#include <shellapi.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <thread>

// DirectX 12 Agility SDK exports (version 1.620.1 -> D3D12SDKVersion = 620).
extern "C" {
__declspec(dllexport) extern const UINT D3D12SDKVersion = D3D12_SDK_VERSION;
__declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
}

namespace {

constexpr UINT kInitDoneMessage = WM_APP + 1;

uint32_t QueryMonitorRefreshRateHz(HWND hwnd) noexcept {
    HMONITOR monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTOPRIMARY);
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    if (monitor && GetMonitorInfoW(monitor, &mi)) {
        DEVMODEW dm{};
        dm.dmSize = sizeof(dm);
        if (EnumDisplaySettingsW(mi.szDevice, ENUM_CURRENT_SETTINGS, &dm) &&
            dm.dmDisplayFrequency > 1) {
            return std::clamp<uint32_t>(dm.dmDisplayFrequency, 60u, 500u);
        }
    }
    return 120u;
}

struct AppState {
    Dx12Context dx12;
    Camera camera;
    Camera::InputState input{};
    SunLightSettings sunSettings{};
    PhysicalCameraExposure cameraExposure{};
    uint8_t sunLowerHeldMask = 0;
    uint8_t sunRaiseHeldMask = 0;
    bool sunCtrlHeld = false;
    bool sunLHeld = false;
    bool hasLastSunMousePos = false;
    POINT lastSunMousePos{};
    bool rightMouseDragging = false;
    bool cursorHidden = false;
    POINT savedCursorPos{};
    uint32_t viewMode = 0;
    bool cullingEnabled = true;
    bool enableHzbCull = true;
    bool enableSwRaster = true;
    ShadowQuality sunShadowQuality = ShadowQuality::High;
    ShadowQuality localShadowQuality = ShadowQuality::High;
    bool enableLocalLights = true;
    bool enableFlashlight = false;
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
    uint32_t restirResShift = 1u; // 1 = Half-Res (default, fast on GTX 1660 Super), 0 = Full-Res
    float restirGiIntensity = 1.0f;
    float restirReflIntensity = 1.0f;
    HdrPostProcessSettings hdrSettings{};
    float smoothedFps = 60.0f;
    float smoothedCpuMs = 16.6f;
    bool initializing = false;
    LoadingScreen* loadingScreen = nullptr;
    bool running = true;
    int exitCode = 0;
};

struct CliOptions {
    uint32_t maxFrames = 0;
    uint32_t width = 1280;
    uint32_t height = 720;
    bool debugLayer = false;
    bool enableVSync = true;
    bool forceProcedural = false;
    bool showStatsOverlay = true;
    bool perfReport = false;
    bool headless = false;
    bool hasCamPos = false;
    bool hasCamTarget = false;
    DirectX::XMFLOAT3 camPos{};
    DirectX::XMFLOAT3 camTarget{};
    uint32_t warmupFrames = 10;
    RenderPath renderPath = RenderPath::EternaPoly;
    uint32_t viewMode = 0;
    float errorThresholdPx = 1.0f;
    uint32_t vramBudgetMb = 256u;
    bool streamOnDemand = false;
    bool enableHzbCull = true;
    bool enableSwRaster = true;
    ShadowQuality sunShadowQuality = ShadowQuality::High;
    ShadowQuality localShadowQuality = ShadowQuality::High;
    bool enableLocalLights = true;
    bool enableFlashlight = false;
    TonemapOperator tonemapOperator = TonemapOperator::AgX;
    bool taaEnabled = true;
    float taaSharpen = 0.16f;
    int hudDensity = -1; // -1 = default
    float hudScale = -1.0f;
    float hudAlpha = -1.0f;
    bool autoExposureEnabled = true;
    bool bloomEnabled = true;
    float exposureCompensationEv = 0.0f;
    float minEv100 = HdrPipeline::kDefaultMinEv100;
    float maxEv100 = HdrPipeline::kDefaultMaxEv100;
    float aperture = PhysicalCameraExposure::kDefaultAperture;
    float shutterSpeed = PhysicalCameraExposure::kDefaultShutterSpeed;
    float iso = PhysicalCameraExposure::kDefaultIso;
    bool manualCameraCliSpecified = false;
    bool explicitAutoExposureCli = false;
    uint32_t proceduralSubdivisions = 6u;
    uint32_t stressGridSize = 1u;
    std::wstring cornellBoxVariant;
    std::filesystem::path scenePath;
};

std::filesystem::path ResolveRelativeScenePath(const std::filesystem::path& relPath) {
    std::error_code ec;
    if (std::filesystem::exists(relPath, ec)) {
        return relPath;
    }

    std::wstring exePath(MAX_PATH, L'\0');
    for (;;) {
        const DWORD len = GetModuleFileNameW(nullptr, exePath.data(), static_cast<DWORD>(exePath.size()));
        if (len == 0) {
            return {};
        }
        if (len < exePath.size() - 1) {
            exePath.resize(len);
            break;
        }
        exePath.resize(exePath.size() * 2);
    }

    std::filesystem::path dir = std::filesystem::path(exePath).parent_path();
    for (int depth = 0; depth < 6 && !dir.empty(); ++depth) {
        const std::filesystem::path candidate = dir / relPath;
        if (std::filesystem::exists(candidate, ec)) {
            return candidate;
        }
        const std::filesystem::path parent = dir.parent_path();
        if (parent == dir) {
            break;
        }
        dir = parent;
    }

    return {};
}

std::filesystem::path ResolveDefaultScenePath() {
    return ResolveRelativeScenePath(std::filesystem::path(L"niagara_bistro") / L"bistro.gltf");
}

bool IsValidCornellBoxVariant(std::wstring_view v) noexcept {
    constexpr std::wstring_view kVariants[] = {
        L"original",
        L"sphere",
        L"mirror",
        L"glossy",
        L"glossy_floor",
        L"empty_co",
        L"empty_rg",
        L"empty_white",
        L"water",
    };
    for (std::wstring_view candidate : kVariants) {
        if (v == candidate) {
            return true;
        }
    }
    return false;
}

void UpdateKeyInput(AppState& app, WPARAM key, bool isDown) noexcept {
    switch (key) {
    case 'W': app.input.moveForward = isDown; break;
    case 'S': app.input.moveBackward = isDown; break;
    case 'A': app.input.moveLeft = isDown; break;
    case 'D': app.input.moveRight = isDown; break;
    case 'E': app.input.moveUp = isDown; break;
    case 'Q': app.input.moveDown = isDown; break;
    case VK_SHIFT: app.input.boost = isDown; break;
    case VK_CONTROL:
    case VK_LCONTROL:
    case VK_RCONTROL:
        app.sunCtrlHeld = isDown;
        if (!isDown) {
            app.hasLastSunMousePos = false;
        }
        break;
    case 'L':
        app.sunLHeld = isDown;
        if (!isDown) {
            app.hasLastSunMousePos = false;
        }
        break;
    case VK_OEM_4: // '['
        if (isDown) { app.sunLowerHeldMask |= 0x01u; } else { app.sunLowerHeldMask &= ~0x01u; }
        break;
    case VK_DOWN:
        if (isDown) { app.sunLowerHeldMask |= 0x02u; } else { app.sunLowerHeldMask &= ~0x02u; }
        break;
    case VK_OEM_6: // ']'
        if (isDown) { app.sunRaiseHeldMask |= 0x01u; } else { app.sunRaiseHeldMask &= ~0x01u; }
        break;
    case VK_UP:
        if (isDown) { app.sunRaiseHeldMask |= 0x02u; } else { app.sunRaiseHeldMask &= ~0x02u; }
        break;
    default: break;
    }
}

POINT GetWindowCenterScreen(HWND hwnd) noexcept {
    RECT rc{};
    GetClientRect(hwnd, &rc);
    POINT center{
        (rc.right - rc.left) / 2,
        (rc.bottom - rc.top) / 2,
    };
    ClientToScreen(hwnd, &center);
    return center;
}

void EndRightMouseDrag(AppState& app, HWND hwnd) noexcept {
    if (app.rightMouseDragging) {
        app.rightMouseDragging = false;
        if (GetCapture() == hwnd) {
            ReleaseCapture();
        }
        SetCursorPos(app.savedCursorPos.x, app.savedCursorPos.y);
    }
    if (app.cursorHidden) {
        ShowCursor(TRUE);
        app.cursorHidden = false;
    }
}

LRESULT CALLBACK WindowProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    auto* app = reinterpret_cast<AppState*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));

    switch (msg) {
    case WM_NCCREATE: {
        const auto* createStruct = reinterpret_cast<const CREATESTRUCTW*>(lParam);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(createStruct->lpCreateParams));
        return DefWindowProcW(hwnd, msg, wParam, lParam);
    }
    case WM_ERASEBKGND: {
        if (app && app->initializing) {
            return 1;
        }
        break;
    }
    case WM_PAINT: {
        if (app && app->initializing && app->loadingScreen) {
            app->loadingScreen->HandlePaint();
            return 0;
        }
        break;
    }
    case WM_CLOSE: {
        if (app && app->initializing) {
            app->running = false;
            return 0;
        }
        break;
    }
    case WM_SIZE: {
        if (app && !app->initializing) {
            const uint32_t width = LOWORD(lParam);
            const uint32_t height = HIWORD(lParam);
            if (wParam == SIZE_MINIMIZED || width == 0 || height == 0) {
                app->dx12.SetMinimized(true);
            } else {
                app->dx12.SetMinimized(false);
                app->camera.SetAspectRatio(static_cast<float>(width) / static_cast<float>(height));
                if (!app->dx12.Resize(width, height)) {
                    app->exitCode = 1;
                    app->running = false;
                    DestroyWindow(hwnd);
                }
            }
        }
        return 0;
    }
    case WM_LBUTTONDOWN: {
        if (app && app->initializing && app->loadingScreen) {
            app->loadingScreen->HandleClick(GET_X_LPARAM(lParam), GET_Y_LPARAM(lParam));
            return 0;
        }
        if (app && !app->initializing && app->showStatsOverlay) {
            const int32_t x = GET_X_LPARAM(lParam);
            const int32_t y = GET_Y_LPARAM(lParam);
            switch (app->dx12.GetDebugOverlay().HitTest(x, y)) {
            case OverlayButtonId::ToggleVSync:
                app->dx12.SetVSync(!app->dx12.IsVSyncEnabled());
                break;
            case OverlayButtonId::ToggleCulling:
                app->cullingEnabled = !app->cullingEnabled;
                break;
            case OverlayButtonId::ToggleHzb:
                app->enableHzbCull = !app->enableHzbCull;
                break;
            case OverlayButtonId::ToggleSwRaster:
                app->enableSwRaster = !app->enableSwRaster;
                break;
            case OverlayButtonId::CycleViewMode:
                app->viewMode = (app->viewMode + 1u) % static_cast<uint32_t>(ViewMode::Count);
                break;
            case OverlayButtonId::ErrorMinus:
                app->errorThresholdPx = std::max(0.1f, app->errorThresholdPx / 1.25f);
                break;
            case OverlayButtonId::ErrorPlus:
                app->errorThresholdPx = std::min(32.0f, app->errorThresholdPx * 1.25f);
                break;
            case OverlayButtonId::CycleTonemapper: {
                const uint32_t next = (static_cast<uint32_t>(app->hdrSettings.tonemapOperator) + 1u) %
                    static_cast<uint32_t>(TonemapOperator::Count);
                app->hdrSettings.tonemapOperator = static_cast<TonemapOperator>(next);
                break;
            }
            case OverlayButtonId::ToggleAutoExposure:
                app->hdrSettings.autoExposureEnabled = !app->hdrSettings.autoExposureEnabled;
                break;
            case OverlayButtonId::ToggleBloom:
                app->hdrSettings.bloomEnabled = !app->hdrSettings.bloomEnabled;
                break;
            case OverlayButtonId::ExposureMinus:
                app->hdrSettings.exposureCompensationEv = std::max(-6.0f, app->hdrSettings.exposureCompensationEv - 0.25f);
                break;
            case OverlayButtonId::ExposurePlus:
                app->hdrSettings.exposureCompensationEv = std::min(6.0f, app->hdrSettings.exposureCompensationEv + 0.25f);
                break;
            case OverlayButtonId::ApertureMinus:
                app->cameraExposure.StepAperture(-1);
                app->hdrSettings.autoExposureEnabled = false;
                break;
            case OverlayButtonId::AperturePlus:
                app->cameraExposure.StepAperture(1);
                app->hdrSettings.autoExposureEnabled = false;
                break;
            case OverlayButtonId::ShutterMinus:
                app->cameraExposure.StepShutter(-1);
                app->hdrSettings.autoExposureEnabled = false;
                break;
            case OverlayButtonId::ShutterPlus:
                app->cameraExposure.StepShutter(1);
                app->hdrSettings.autoExposureEnabled = false;
                break;
            case OverlayButtonId::IsoMinus:
                app->cameraExposure.StepIso(-1);
                app->hdrSettings.autoExposureEnabled = false;
                break;
            case OverlayButtonId::IsoPlus:
                app->cameraExposure.StepIso(1);
                app->hdrSettings.autoExposureEnabled = false;
                break;
            case OverlayButtonId::ResetExposure:
                app->cameraExposure.ResetToDefault();
                app->hdrSettings.exposureCompensationEv = 0.0f;
                app->hdrSettings.autoExposureMinEv100 = HdrPipeline::kDefaultMinEv100;
                app->hdrSettings.autoExposureMaxEv100 = HdrPipeline::kDefaultMaxEv100;
                app->hdrSettings.autoExposureEnabled = true;
                break;
            case OverlayButtonId::AutoExpMinEvMinus:
                app->hdrSettings.autoExposureMinEv100 = std::max(
                    HdrPipeline::kMinEv100Limit,
                    app->hdrSettings.autoExposureMinEv100 - 0.5f);
                app->hdrSettings.autoExposureEnabled = true;
                break;
            case OverlayButtonId::AutoExpMinEvPlus:
                app->hdrSettings.autoExposureMinEv100 = std::min(
                    HdrPipeline::kMaxEv100Limit,
                    app->hdrSettings.autoExposureMinEv100 + 0.5f);
                if (app->hdrSettings.autoExposureMinEv100 > app->hdrSettings.autoExposureMaxEv100) {
                    app->hdrSettings.autoExposureMaxEv100 = app->hdrSettings.autoExposureMinEv100;
                }
                app->hdrSettings.autoExposureEnabled = true;
                break;
            case OverlayButtonId::AutoExpMaxEvMinus:
                app->hdrSettings.autoExposureMaxEv100 = std::max(
                    HdrPipeline::kMinEv100Limit,
                    app->hdrSettings.autoExposureMaxEv100 - 0.5f);
                if (app->hdrSettings.autoExposureMaxEv100 < app->hdrSettings.autoExposureMinEv100) {
                    app->hdrSettings.autoExposureMinEv100 = app->hdrSettings.autoExposureMaxEv100;
                }
                app->hdrSettings.autoExposureEnabled = true;
                break;
            case OverlayButtonId::AutoExpMaxEvPlus:
                app->hdrSettings.autoExposureMaxEv100 = std::min(
                    HdrPipeline::kMaxEv100Limit,
                    app->hdrSettings.autoExposureMaxEv100 + 0.5f);
                app->hdrSettings.autoExposureEnabled = true;
                break;
            case OverlayButtonId::CycleSunShadowQuality:
                app->sunShadowQuality = NextShadowQuality(app->sunShadowQuality);
                std::fprintf(stderr, "[ETERNASHADOW] Sun Shadow Quality: %s\n", GetShadowQualityName(app->sunShadowQuality));
                break;
            case OverlayButtonId::CycleLocalShadowQuality:
                app->localShadowQuality = NextShadowQuality(app->localShadowQuality);
                std::fprintf(stderr, "[ETERNASHADOW] Local Shadow Quality: %s\n", GetShadowQualityName(app->localShadowQuality));
                break;
            case OverlayButtonId::ToggleLocalLights:
                app->enableLocalLights = !app->enableLocalLights;
                break;
            case OverlayButtonId::ToggleFlashlight:
                app->enableFlashlight = !app->enableFlashlight;
                break;
            case OverlayButtonId::TaaToggle:
                app->taaEnabled = !app->taaEnabled;
                std::fprintf(stderr, "[TAA] Enabled: %s\n", app->taaEnabled ? "On" : "Off");
                break;
            case OverlayButtonId::TaaSharpenDown:
                app->taaSharpen = std::max(0.0f, app->taaSharpen - 0.05f);
                break;
            case OverlayButtonId::TaaSharpenUp:
                app->taaSharpen = std::min(1.0f, app->taaSharpen + 0.05f);
                break;
            case OverlayButtonId::TaaFeedbackMinDown:
                app->taaFeedbackMin = std::max(0.01f, app->taaFeedbackMin - 0.01f);
                break;
            case OverlayButtonId::TaaFeedbackMinUp:
                app->taaFeedbackMin = std::min(app->taaFeedbackMax, app->taaFeedbackMin + 0.01f);
                break;
            case OverlayButtonId::TaaFeedbackMaxDown:
                app->taaFeedbackMax = std::max(app->taaFeedbackMin, app->taaFeedbackMax - 0.05f);
                break;
            case OverlayButtonId::TaaFeedbackMaxUp:
                app->taaFeedbackMax = std::min(1.0f, app->taaFeedbackMax + 0.05f);
                break;
            case OverlayButtonId::TaaVarianceGammaDown:
                app->taaVarianceGamma = std::max(0.50f, app->taaVarianceGamma - 0.10f);
                break;
            case OverlayButtonId::TaaVarianceGammaUp:
                app->taaVarianceGamma = std::min(4.00f, app->taaVarianceGamma + 0.10f);
                break;
            case OverlayButtonId::AoToggle:
                app->enableAo = !app->enableAo;
                break;
            case OverlayButtonId::AoHalfResToggle:
                app->aoResShift = (app->aoResShift + 1u) % 3u;
                std::fprintf(stderr, "[VBAO] Resolution: %s\n",
                    (app->aoResShift == 0u) ? "Full" : (app->aoResShift == 1u ? "Half" : "Quarter"));
                break;
            case OverlayButtonId::AoRadiusDown:
                app->aoRadius = std::max(0.10f, app->aoRadius - 0.15f);
                break;
            case OverlayButtonId::AoRadiusUp:
                app->aoRadius = std::min(5.0f, app->aoRadius + 0.15f);
                break;
            case OverlayButtonId::AoIntensityDown:
                app->aoIntensity = std::max(0.10f, app->aoIntensity - 0.10f);
                break;
            case OverlayButtonId::AoIntensityUp:
                app->aoIntensity = std::min(4.0f, app->aoIntensity + 0.10f);
                break;
            case OverlayButtonId::AoThicknessDown:
                app->aoThickness = std::max(0.05f, app->aoThickness - 0.05f);
                break;
            case OverlayButtonId::AoThicknessUp:
                app->aoThickness = std::min(2.0f, app->aoThickness + 0.05f);
                break;
            case OverlayButtonId::ContactShadowToggle:
                app->enableContactShadows = !app->enableContactShadows;
                break;
            case OverlayButtonId::ContactShadowDistDown:
                app->contactShadowDistance = std::max(0.20f, app->contactShadowDistance - 0.20f);
                break;
            case OverlayButtonId::ContactShadowDistUp:
                app->contactShadowDistance = std::min(6.0f, app->contactShadowDistance + 0.20f);
                break;
            case OverlayButtonId::ContactShadowThickDown:
                app->contactShadowThickness = std::max(0.02f, app->contactShadowThickness - 0.03f);
                break;
            case OverlayButtonId::ContactShadowThickUp:
                app->contactShadowThickness = std::min(1.5f, app->contactShadowThickness + 0.03f);
                break;
            case OverlayButtonId::RestirGiToggle:
                app->enableRestirGi = !app->enableRestirGi;
                std::fprintf(stderr, "[RESTIR] GI: %s\n", app->enableRestirGi ? "On" : "Off");
                break;
            case OverlayButtonId::RestirReflToggle:
                app->enableRestirReflections = !app->enableRestirReflections;
                std::fprintf(stderr, "[RESTIR] Reflections: %s\n", app->enableRestirReflections ? "On" : "Off");
                break;
            case OverlayButtonId::RestirResToggle:
                app->restirResShift = (app->restirResShift + 1u) % 3u;
                std::fprintf(stderr, "[RESTIR] Resolution: %s\n",
                    (app->restirResShift == 0u) ? "Full" : (app->restirResShift == 1u ? "Half" : "Quarter"));
                break;
            case OverlayButtonId::RestirGiIntensityDown:
                app->restirGiIntensity = std::max(0.10f, app->restirGiIntensity - 0.15f);
                break;
            case OverlayButtonId::RestirGiIntensityUp:
                app->restirGiIntensity = std::min(3.0f, app->restirGiIntensity + 0.15f);
                break;
            case OverlayButtonId::RestirReflIntensityDown:
                app->restirReflIntensity = std::max(0.10f, app->restirReflIntensity - 0.15f);
                break;
            case OverlayButtonId::RestirReflIntensityUp:
                app->restirReflIntensity = std::min(3.0f, app->restirReflIntensity + 0.15f);
                break;
            case OverlayButtonId::HudDensityCycle:
                app->dx12.GetDebugOverlay().CycleDensity();
                break;
            case OverlayButtonId::HudScaleDown:
                app->dx12.GetDebugOverlay().StepScale(-1);
                break;
            case OverlayButtonId::HudScaleUp:
                app->dx12.GetDebugOverlay().StepScale(1);
                break;
            case OverlayButtonId::HudAlphaDown:
                app->dx12.GetDebugOverlay().StepPanelAlpha(-0.08f);
                break;
            case OverlayButtonId::HudAlphaUp:
                app->dx12.GetDebugOverlay().StepPanelAlpha(0.08f);
                break;
            case OverlayButtonId::None:
                break;
            }
        }
        return 0;
    }
    case WM_RBUTTONDOWN: {
        if (app && !app->initializing) {
            GetCursorPos(&app->savedCursorPos);
            app->rightMouseDragging = true;
            SetCapture(hwnd);
            if (!app->cursorHidden) {
                ShowCursor(FALSE);
                app->cursorHidden = true;
            }
            const POINT center = GetWindowCenterScreen(hwnd);
            SetCursorPos(center.x, center.y);
        }
        return 0;
    }
    case WM_RBUTTONUP: {
        if (app && !app->initializing) {
            EndRightMouseDrag(*app, hwnd);
        }
        return 0;
    }
    case WM_MOUSEMOVE: {
        if (app && app->initializing && app->loadingScreen) {
            app->loadingScreen->HandleMouseMove(GET_X_LPARAM(lParam), GET_Y_LPARAM(lParam));
            return 0;
        }
        if (app && !app->initializing) {
            const bool ctrlLActive = app->sunCtrlHeld && app->sunLHeld &&
                ((GetKeyState(VK_CONTROL) & 0x8000) != 0) &&
                ((GetKeyState('L') & 0x8000) != 0);
            if (ctrlLActive) {
                POINT pt{};
                GetCursorPos(&pt);
                if (app->hasLastSunMousePos) {
                    const int dx = pt.x - app->lastSunMousePos.x;
                    const int dy = pt.y - app->lastSunMousePos.y;
                    if (dx != 0 || dy != 0) {
                        constexpr float kSunMouseSensitivity = 0.0045f;
                        app->sunSettings.azimuthRadians += static_cast<float>(dx) * kSunMouseSensitivity;
                        app->sunSettings.elevationRadians = std::clamp(
                            app->sunSettings.elevationRadians - static_cast<float>(dy) * kSunMouseSensitivity,
                            SunLightSettings::kMinElevationRadians,
                            SunLightSettings::kMaxElevationRadians);
                    }
                }
                app->lastSunMousePos = pt;
                app->hasLastSunMousePos = true;
            } else {
                app->hasLastSunMousePos = false;
            }

            if (app->rightMouseDragging) {
                POINT pt{};
                GetCursorPos(&pt);
                const POINT center = GetWindowCenterScreen(hwnd);
                const int dx = pt.x - center.x;
                const int dy = pt.y - center.y;
                if (dx != 0 || dy != 0) {
                    app->camera.AddLookDelta(static_cast<float>(dx), static_cast<float>(dy));
                    SetCursorPos(center.x, center.y);
                }
            } else {
                const int x = GET_X_LPARAM(lParam);
                const int y = GET_Y_LPARAM(lParam);
                const OverlayButtonId hovered = app->showStatsOverlay
                    ? app->dx12.GetDebugOverlay().HitTest(x, y)
                    : OverlayButtonId::None;
                app->dx12.GetDebugOverlay().SetHoveredButton(hovered);
            }
        }
        return 0;
    }
    case WM_MOUSEWHEEL: {
        if (app && !app->initializing) {
            const int delta = GET_WHEEL_DELTA_WPARAM(wParam);
            const float steps = static_cast<float>(delta) / static_cast<float>(WHEEL_DELTA);
            const float newSpeed = std::clamp(
                app->camera.GetMoveSpeed() * std::pow(1.25f, steps),
                0.1f,
                5000.0f);
            app->camera.SetMoveSpeed(newSpeed);
        }
        return 0;
    }
    case WM_CAPTURECHANGED:
    case WM_KILLFOCUS: {
        if (app) {
            EndRightMouseDrag(*app, hwnd);
            app->input = {};
            app->sunLowerHeldMask = 0;
            app->sunRaiseHeldMask = 0;
            app->sunCtrlHeld = false;
            app->sunLHeld = false;
            app->hasLastSunMousePos = false;
        }
        return 0;
    }
    case WM_KEYDOWN: {
        if (wParam == VK_ESCAPE) {
            if (app && app->initializing) {
                app->running = false;
            } else {
                DestroyWindow(hwnd);
            }
            return 0;
        }
        if (app && app->initializing && app->loadingScreen) {
            if ((lParam & (1LL << 30)) == 0) {
                app->loadingScreen->HandleKeyDown(wParam);
            }
            return 0;
        }
        if (app && !app->initializing) {
            UpdateKeyInput(*app, wParam, true);
            if (wParam == VK_F1 && (lParam & (1LL << 30)) == 0) {
                app->dx12.SetVSync(!app->dx12.IsVSyncEnabled());
            }
            if (wParam == 'M' && (lParam & (1LL << 30)) == 0) {
                app->viewMode = (app->viewMode + 1u) % static_cast<uint32_t>(ViewMode::Count);
                std::fprintf(stderr, "[VIEW] %s\n", GetViewModeName(app->viewMode));
            }
            if (wParam == 'V' && (lParam & (1LL << 30)) == 0) {
                app->showStatsOverlay = !app->showStatsOverlay;
            }
            if (wParam == 'N' && (lParam & (1LL << 30)) == 0) {
                app->taaEnabled = !app->taaEnabled;
                std::fprintf(stderr, "[TAA] Enabled: %s\n", app->taaEnabled ? "On" : "Off");
            }
            if (wParam == VK_TAB && (lParam & (1LL << 30)) == 0) {
                app->dx12.GetDebugOverlay().CycleDensity();
            }
            if (wParam == VK_OEM_4 && (lParam & (1LL << 30)) == 0) {
                app->dx12.GetDebugOverlay().StepScale(-1);
            }
            if (wParam == VK_OEM_6 && (lParam & (1LL << 30)) == 0) {
                app->dx12.GetDebugOverlay().StepScale(1);
            }
            if (wParam >= '1' && wParam <= '9' && (lParam & (1LL << 30)) == 0) {
                const uint32_t mode = static_cast<uint32_t>(wParam - '1');
                if (mode < static_cast<uint32_t>(ViewMode::Count)) {
                    app->viewMode = mode;
                    std::fprintf(stderr, "[VIEW] %s\n", GetViewModeName(app->viewMode));
                }
            }
            if (wParam == '0' && (lParam & (1LL << 30)) == 0) {
                const uint32_t mode = static_cast<uint32_t>(ViewMode::RasterizerMode);
                if (mode < static_cast<uint32_t>(ViewMode::Count)) {
                    app->viewMode = mode;
                    std::fprintf(stderr, "[VIEW] %s\n", GetViewModeName(app->viewMode));
                }
            }
            if (wParam == 'C' && (lParam & (1LL << 30)) == 0) {
                app->cullingEnabled = !app->cullingEnabled;
            }
            if (wParam == 'H' && (lParam & (1LL << 30)) == 0) {
                app->enableHzbCull = !app->enableHzbCull;
                std::fprintf(stderr, "[ETERNAPOLY] HZB Occlusion: %s\n", app->enableHzbCull ? "On" : "Off");
            }
            if (wParam == 'R' && (lParam & (1LL << 30)) == 0) {
                app->enableSwRaster = !app->enableSwRaster;
                std::fprintf(stderr, "[ETERNAPOLY] SW Rasterizer: %s\n", app->enableSwRaster ? "On" : "Off");
            }
            if (wParam == 'G' && (lParam & (1LL << 30)) == 0) {
                if ((GetKeyState(VK_SHIFT) & 0x8000) != 0) {
                    app->localShadowQuality = NextShadowQuality(app->localShadowQuality);
                    std::fprintf(stderr, "[ETERNASHADOW] Local Shadow Quality: %s\n", GetShadowQualityName(app->localShadowQuality));
                } else {
                    app->sunShadowQuality = NextShadowQuality(app->sunShadowQuality);
                    std::fprintf(stderr, "[ETERNASHADOW] Sun Shadow Quality: %s\n", GetShadowQualityName(app->sunShadowQuality));
                }
            }
            if (wParam == 'L' && (lParam & (1LL << 30)) == 0 && (GetKeyState(VK_CONTROL) & 0x8000) == 0) {
                app->enableLocalLights = !app->enableLocalLights;
                std::fprintf(stderr, "[LOCAL LIGHTS] Local Lights: %s\n", app->enableLocalLights ? "On" : "Off");
            }
            if (wParam == 'F' && (lParam & (1LL << 30)) == 0) {
                app->enableFlashlight = !app->enableFlashlight;
                std::fprintf(stderr, "[LOCAL LIGHTS] Flashlight: %s\n", app->enableFlashlight ? "On" : "Off");
            }
            if (wParam == VK_OEM_PLUS && (lParam & (1LL << 30)) == 0) {
                app->errorThresholdPx = std::min(32.0f, app->errorThresholdPx * 1.25f);
                std::fprintf(stderr, "[ETERNAPOLY] Error threshold: %.2f px\n", app->errorThresholdPx);
            }
            if (wParam == VK_OEM_MINUS && (lParam & (1LL << 30)) == 0) {
                app->errorThresholdPx = std::max(0.1f, app->errorThresholdPx / 1.25f);
                std::fprintf(stderr, "[ETERNAPOLY] Error threshold: %.2f px\n", app->errorThresholdPx);
            }
            if (wParam == 'T' && (lParam & (1LL << 30)) == 0) {
                const uint32_t next = (static_cast<uint32_t>(app->hdrSettings.tonemapOperator) + 1u) %
                    static_cast<uint32_t>(TonemapOperator::Count);
                app->hdrSettings.tonemapOperator = static_cast<TonemapOperator>(next);
                std::fprintf(stderr, "[HDR] Tonemapper: %s\n", GetTonemapOperatorName(app->hdrSettings.tonemapOperator));
            }
            if (wParam == 'X' && (lParam & (1LL << 30)) == 0) {
                app->hdrSettings.autoExposureEnabled = !app->hdrSettings.autoExposureEnabled;
                std::fprintf(stderr, "[HDR] Auto-Exposure: %s\n", app->hdrSettings.autoExposureEnabled ? "On" : "Off");
            }
            if (wParam == 'B' && (lParam & (1LL << 30)) == 0) {
                app->hdrSettings.bloomEnabled = !app->hdrSettings.bloomEnabled;
                std::fprintf(stderr, "[HDR] Bloom: %s\n", app->hdrSettings.bloomEnabled ? "On" : "Off");
            }
            if (wParam == VK_OEM_COMMA && (lParam & (1LL << 30)) == 0) {
                app->hdrSettings.exposureCompensationEv = std::max(-6.0f, app->hdrSettings.exposureCompensationEv - 0.25f);
                std::fprintf(stderr, "[HDR] EV Bias: %+.2f\n", app->hdrSettings.exposureCompensationEv);
            }
            if (wParam == VK_OEM_PERIOD && (lParam & (1LL << 30)) == 0) {
                app->hdrSettings.exposureCompensationEv = std::min(6.0f, app->hdrSettings.exposureCompensationEv + 0.25f);
                std::fprintf(stderr, "[HDR] EV Bias: %+.2f\n", app->hdrSettings.exposureCompensationEv);
            }
            if ((wParam == 'U' || wParam == 'I') && (lParam & (1LL << 30)) == 0) {
                app->cameraExposure.StepAperture((wParam == 'I') ? 1 : -1);
                app->hdrSettings.autoExposureEnabled = false;
                char shBuf[32];
                PhysicalCameraExposure::FormatShutterSpeed(app->cameraExposure.shutterSpeed, shBuf, sizeof(shBuf));
                std::fprintf(stderr, "[CAMERA] f/%.1f  %s  ISO %.0f  (EV100=%.2f, Manual)\n",
                    app->cameraExposure.aperture, shBuf, app->cameraExposure.iso, app->cameraExposure.GetEv100());
            }
            if ((wParam == 'O' || wParam == 'P') && (lParam & (1LL << 30)) == 0) {
                app->cameraExposure.StepShutter((wParam == 'P') ? 1 : -1);
                app->hdrSettings.autoExposureEnabled = false;
                char shBuf[32];
                PhysicalCameraExposure::FormatShutterSpeed(app->cameraExposure.shutterSpeed, shBuf, sizeof(shBuf));
                std::fprintf(stderr, "[CAMERA] f/%.1f  %s  ISO %.0f  (EV100=%.2f, Manual)\n",
                    app->cameraExposure.aperture, shBuf, app->cameraExposure.iso, app->cameraExposure.GetEv100());
            }
            if ((wParam == 'J' || wParam == 'K') && (lParam & (1LL << 30)) == 0) {
                app->cameraExposure.StepIso((wParam == 'K') ? 1 : -1);
                app->hdrSettings.autoExposureEnabled = false;
                char shBuf[32];
                PhysicalCameraExposure::FormatShutterSpeed(app->cameraExposure.shutterSpeed, shBuf, sizeof(shBuf));
                std::fprintf(stderr, "[CAMERA] f/%.1f  %s  ISO %.0f  (EV100=%.2f, Manual)\n",
                    app->cameraExposure.aperture, shBuf, app->cameraExposure.iso, app->cameraExposure.GetEv100());
            }
            if (wParam == VK_BACK && (lParam & (1LL << 30)) == 0) {
                app->cameraExposure.ResetToDefault();
                app->hdrSettings.exposureCompensationEv = 0.0f;
                app->hdrSettings.autoExposureMinEv100 = HdrPipeline::kDefaultMinEv100;
                app->hdrSettings.autoExposureMaxEv100 = HdrPipeline::kDefaultMaxEv100;
                app->hdrSettings.autoExposureEnabled = true;
                std::fprintf(stderr, "[CAMERA] Reset to Sunny 16 (f/16, 1/100s, ISO 100, EV bias +0.00, Min/Max EV100 %.1f/%.1f, Auto-Exp On)\n",
                    app->hdrSettings.autoExposureMinEv100, app->hdrSettings.autoExposureMaxEv100);
            }
            if ((wParam == VK_F2 || wParam == VK_F3) && (lParam & (1LL << 30)) == 0) {
                const float delta = (wParam == VK_F3) ? 0.5f : -0.5f;
                app->hdrSettings.autoExposureMinEv100 = std::clamp(
                    app->hdrSettings.autoExposureMinEv100 + delta,
                    HdrPipeline::kMinEv100Limit,
                    HdrPipeline::kMaxEv100Limit);
                if (app->hdrSettings.autoExposureMinEv100 > app->hdrSettings.autoExposureMaxEv100) {
                    app->hdrSettings.autoExposureMaxEv100 = app->hdrSettings.autoExposureMinEv100;
                }
                app->hdrSettings.autoExposureEnabled = true;
                std::fprintf(stderr, "[HDR] Auto-Exp EV100 range: [%.1f, %.1f]\n",
                    app->hdrSettings.autoExposureMinEv100, app->hdrSettings.autoExposureMaxEv100);
            }
            if ((wParam == VK_F4 || wParam == VK_F5) && (lParam & (1LL << 30)) == 0) {
                const float delta = (wParam == VK_F5) ? 0.5f : -0.5f;
                app->hdrSettings.autoExposureMaxEv100 = std::clamp(
                    app->hdrSettings.autoExposureMaxEv100 + delta,
                    HdrPipeline::kMinEv100Limit,
                    HdrPipeline::kMaxEv100Limit);
                if (app->hdrSettings.autoExposureMaxEv100 < app->hdrSettings.autoExposureMinEv100) {
                    app->hdrSettings.autoExposureMinEv100 = app->hdrSettings.autoExposureMaxEv100;
                }
                app->hdrSettings.autoExposureEnabled = true;
                std::fprintf(stderr, "[HDR] Auto-Exp EV100 range: [%.1f, %.1f]\n",
                    app->hdrSettings.autoExposureMinEv100, app->hdrSettings.autoExposureMaxEv100);
            }
        }
        return 0;
    }
    case WM_KEYUP: {
        if (app && !app->initializing) {
            UpdateKeyInput(*app, wParam, false);
        }
        return 0;
    }
    case WM_DESTROY: {
        if (app) {
            app->running = false;
        }
        PostQuitMessage(0);
        return 0;
    }
    default:
        break;
    }

    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

bool IsStdHandleAttached(DWORD stdHandleId) noexcept {
    const HANDLE handle = GetStdHandle(stdHandleId);
    return handle != nullptr && handle != INVALID_HANDLE_VALUE && GetFileType(handle) != FILE_TYPE_UNKNOWN;
}

void AttachParentConsoleIfAvailable() {
    const bool hasStdout = IsStdHandleAttached(STD_OUTPUT_HANDLE);
    const bool hasStderr = IsStdHandleAttached(STD_ERROR_HANDLE);
    if (hasStdout && hasStderr) {
        return;
    }
    if (AttachConsole(ATTACH_PARENT_PROCESS) || GetLastError() == ERROR_ACCESS_DENIED) {
        FILE* stream = nullptr;
        if (!hasStdout) {
            freopen_s(&stream, "CONOUT$", "w", stdout);
        }
        if (!hasStderr) {
            freopen_s(&stream, "CONOUT$", "w", stderr);
        }
    }
}

bool ParseUnsignedInt(const wchar_t* valueStart, uint32_t& outValue) noexcept {
    if (!valueStart || valueStart[0] < L'0' || valueStart[0] > L'9') {
        return false;
    }
    wchar_t* endPtr = nullptr;
    errno = 0;
    const unsigned long parsed = std::wcstoul(valueStart, &endPtr, 10);
    if (endPtr == valueStart || *endPtr != L'\0' || errno == ERANGE ||
        parsed == 0 || parsed > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    outValue = static_cast<uint32_t>(parsed);
    return true;
}

bool ParseFloatRange(const wchar_t* valueStart, float minVal, float maxVal, float& outValue) noexcept {
    if (!valueStart || *valueStart == L'\0') {
        return false;
    }
    wchar_t* endPtr = nullptr;
    errno = 0;
    const double parsed = std::wcstod(valueStart, &endPtr);
    if (endPtr == valueStart || *endPtr != L'\0' || errno == ERANGE ||
        parsed < static_cast<double>(minVal) || parsed > static_cast<double>(maxVal)) {
        return false;
    }
    outValue = static_cast<float>(parsed);
    return true;
}

bool ParseShutterSpeed(const wchar_t* valueStart, float& outSeconds) noexcept {
    if (!valueStart || *valueStart == L'\0') {
        return false;
    }
    const wchar_t* slash = std::wcschr(valueStart, L'/');
    if (slash) {
        if (slash == valueStart || slash[1] == L'\0') {
            return false;
        }
        std::wstring numStr(valueStart, slash);
        float num = 0.0f;
        float den = 0.0f;
        if (!ParseFloatRange(numStr.c_str(), 1e-4f, 1e6f, num) ||
            !ParseFloatRange(slash + 1, 1e-4f, 1e6f, den)) {
            return false;
        }
        const float seconds = num / den;
        if (seconds < 0.0001f || seconds > 10.0f) {
            return false;
        }
        outSeconds = seconds;
        return true;
    }
    return ParseFloatRange(valueStart, 0.0001f, 10.0f, outSeconds);
}

bool ParseViewMode(const wchar_t* valueStart, uint32_t& outMode) noexcept {
    if (!valueStart || valueStart[0] < L'0' || valueStart[0] > L'9') {
        return false;
    }
    wchar_t* endPtr = nullptr;
    errno = 0;
    const unsigned long parsed = std::wcstoul(valueStart, &endPtr, 10);
    if (endPtr == valueStart || *endPtr != L'\0' || errno == ERANGE ||
        parsed >= static_cast<unsigned long>(ViewMode::Count)) {
        return false;
    }
    outMode = static_cast<uint32_t>(parsed);
    return true;
}

bool ParseCliArgs(CliOptions& outOptions) {
    outOptions.debugLayer = Dx12Context::kDefaultDebugLayer;

    int argc = 0;
    LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (!argv) {
        return true;
    }

    bool ok = true;
    for (int i = 1; i < argc; ++i) {
        const std::wstring_view arg(argv[i]);
        if (arg == L"--debug-layer") {
            outOptions.debugLayer = true;
        } else if (arg == L"--no-vsync") {
            outOptions.enableVSync = false;
        } else if (arg == L"--lod0") {
            outOptions.renderPath = RenderPath::Lod0Meshlet;
        } else if (arg == L"--no-overlay") {
            outOptions.showStatsOverlay = false;
        } else if (arg == L"--perf-report") {
            outOptions.perfReport = true;
        } else if (arg == L"--headless") {
            outOptions.headless = true;
        } else if (arg == L"--cam-pos") {
            if (i + 3 >= argc ||
                !ParseFloatRange(argv[i + 1], -100000.0f, 100000.0f, outOptions.camPos.x) ||
                !ParseFloatRange(argv[i + 2], -100000.0f, 100000.0f, outOptions.camPos.y) ||
                !ParseFloatRange(argv[i + 3], -100000.0f, 100000.0f, outOptions.camPos.z)) {
                std::fprintf(stderr, "[CLI ERROR] Invalid or missing values for --cam-pos X Y Z.\n");
                ok = false;
                break;
            }
            outOptions.hasCamPos = true;
            i += 3;
        } else if (arg == L"--cam-target") {
            if (i + 3 >= argc ||
                !ParseFloatRange(argv[i + 1], -100000.0f, 100000.0f, outOptions.camTarget.x) ||
                !ParseFloatRange(argv[i + 2], -100000.0f, 100000.0f, outOptions.camTarget.y) ||
                !ParseFloatRange(argv[i + 3], -100000.0f, 100000.0f, outOptions.camTarget.z)) {
                std::fprintf(stderr, "[CLI ERROR] Invalid or missing values for --cam-target X Y Z.\n");
                ok = false;
                break;
            }
            outOptions.hasCamTarget = true;
            i += 3;
        } else if (arg == L"--warmup") {
            if (i + 1 >= argc || !ParseUnsignedInt(argv[i + 1], outOptions.warmupFrames)) {
                std::fprintf(stderr, "[CLI ERROR] Invalid or missing value for --warmup.\n");
                ok = false;
                break;
            }
            ++i;
        } else if (arg == L"--width") {
            if (i + 1 >= argc || !ParseUnsignedInt(argv[i + 1], outOptions.width) ||
                outOptions.width < 320u || outOptions.width > 7680u) {
                std::fprintf(stderr, "[CLI ERROR] Invalid or missing value for --width (320-7680).\n");
                ok = false;
                break;
            }
            ++i;
        } else if (arg == L"--height") {
            if (i + 1 >= argc || !ParseUnsignedInt(argv[i + 1], outOptions.height) ||
                outOptions.height < 240u || outOptions.height > 4320u) {
                std::fprintf(stderr, "[CLI ERROR] Invalid or missing value for --height (240-4320).\n");
                ok = false;
                break;
            }
            ++i;
        } else if (arg == L"--procedural") {
            outOptions.forceProcedural = true;
        } else if (arg == L"--meshlet-colors") {
            outOptions.viewMode = static_cast<uint32_t>(ViewMode::MeshletColors);
        } else if (arg == L"--stream-on-demand") {
            outOptions.streamOnDemand = true;
        } else if (arg == L"--no-sw-raster") {
            outOptions.enableSwRaster = false;
        } else if (arg == L"--no-hzb") {
            outOptions.enableHzbCull = false;
        } else if (arg == L"--no-shadows") {
            outOptions.sunShadowQuality = ShadowQuality::Off;
            outOptions.localShadowQuality = ShadowQuality::Off;
        } else if (arg == L"--shadow-quality") {
            ShadowQuality q = ShadowQuality::High;
            if (i + 1 >= argc || !ParseShadowQuality(argv[i + 1], q)) {
                std::fprintf(stderr, "[CLI ERROR] Invalid value for --shadow-quality (off|low|medium|high|ultra|eterna).\n");
                ok = false;
                break;
            }
            outOptions.sunShadowQuality = q;
            outOptions.localShadowQuality = q;
            ++i;
        } else if (arg == L"--sun-shadow-quality") {
            ShadowQuality q = ShadowQuality::High;
            if (i + 1 >= argc || !ParseShadowQuality(argv[i + 1], q)) {
                std::fprintf(stderr, "[CLI ERROR] Invalid value for --sun-shadow-quality (off|low|medium|high|ultra|eterna).\n");
                ok = false;
                break;
            }
            outOptions.sunShadowQuality = q;
            ++i;
        } else if (arg == L"--local-shadow-quality") {
            ShadowQuality q = ShadowQuality::High;
            if (i + 1 >= argc || !ParseShadowQuality(argv[i + 1], q)) {
                std::fprintf(stderr, "[CLI ERROR] Invalid value for --local-shadow-quality (off|low|medium|high|ultra|eterna).\n");
                ok = false;
                break;
            }
            outOptions.localShadowQuality = q;
            ++i;
        } else if (arg == L"--no-local-lights") {
            outOptions.enableLocalLights = false;
        } else if (arg == L"--flashlight") {
            outOptions.enableFlashlight = true;
        } else if (arg == L"--no-taa") {
            outOptions.taaEnabled = false;
        } else if (arg == L"--taa-sharpen") {
            if (i + 1 >= argc || !ParseFloatRange(argv[i + 1], 0.0f, 1.0f, outOptions.taaSharpen)) {
                std::fprintf(stderr, "[CLI ERROR] Invalid or missing value for --taa-sharpen (0.0-1.0).\n");
                return false;
            }
            ++i;
        } else if (arg == L"--hud-density") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[CLI ERROR] Missing value for --hud-density (min|compact|full).\n");
                return false;
            }
            const std::wstring_view dv = argv[i + 1];
            if (dv == L"min" || dv == L"minimal" || dv == L"0") {
                outOptions.hudDensity = 0;
            } else if (dv == L"compact" || dv == L"cmp" || dv == L"1") {
                outOptions.hudDensity = 1;
            } else if (dv == L"full" || dv == L"2") {
                outOptions.hudDensity = 2;
            } else {
                std::fprintf(stderr, "[CLI ERROR] Invalid value for --hud-density (min|compact|full).\n");
                return false;
            }
            ++i;
        } else if (arg == L"--hud-scale") {
            if (i + 1 >= argc || !ParseFloatRange(argv[i + 1], 0.75f, 1.50f, outOptions.hudScale)) {
                std::fprintf(stderr, "[CLI ERROR] Invalid or missing value for --hud-scale (0.75-1.50).\n");
                return false;
            }
            ++i;
        } else if (arg == L"--hud-alpha") {
            if (i + 1 >= argc || !ParseFloatRange(argv[i + 1], 0.35f, 1.0f, outOptions.hudAlpha)) {
                std::fprintf(stderr, "[CLI ERROR] Invalid or missing value for --hud-alpha (0.35-1.0).\n");
                return false;
            }
            ++i;
        } else if (arg == L"--auto-exposure") {
            outOptions.autoExposureEnabled = true;
            outOptions.explicitAutoExposureCli = true;
        } else if (arg == L"--no-auto-exposure") {
            outOptions.autoExposureEnabled = false;
            outOptions.explicitAutoExposureCli = true;
        } else if (arg == L"--aperture") {
            if (i + 1 >= argc || !ParseFloatRange(argv[i + 1], 1.0f, 32.0f, outOptions.aperture)) {
                std::fprintf(stderr, "[CLI ERROR] Invalid or missing value for --aperture (1.0-32.0).\n");
                ok = false;
                break;
            }
            outOptions.manualCameraCliSpecified = true;
            ++i;
        } else if (arg == L"--shutter") {
            if (i + 1 >= argc || !ParseShutterSpeed(argv[i + 1], outOptions.shutterSpeed)) {
                std::fprintf(stderr, "[CLI ERROR] Invalid or missing value for --shutter (0.0001-10.0 or 1/N).\n");
                ok = false;
                break;
            }
            outOptions.manualCameraCliSpecified = true;
            ++i;
        } else if (arg == L"--iso") {
            if (i + 1 >= argc || !ParseFloatRange(argv[i + 1], 25.0f, 25600.0f, outOptions.iso)) {
                std::fprintf(stderr, "[CLI ERROR] Invalid or missing value for --iso (25-25600).\n");
                ok = false;
                break;
            }
            outOptions.manualCameraCliSpecified = true;
            ++i;
        } else if (arg == L"--no-bloom") {
            outOptions.bloomEnabled = false;
        } else if (arg == L"--ev-bias") {
            if (i + 1 >= argc || !ParseFloatRange(argv[i + 1], -6.0f, 6.0f, outOptions.exposureCompensationEv)) {
                std::fprintf(stderr, "[CLI ERROR] Invalid or missing value for --ev-bias (-6.0 to 6.0).\n");
                ok = false;
                break;
            }
            ++i;
        } else if (arg == L"--min-ev") {
            if (i + 1 >= argc || !ParseFloatRange(argv[i + 1], HdrPipeline::kMinEv100Limit, HdrPipeline::kMaxEv100Limit, outOptions.minEv100)) {
                std::fprintf(stderr, "[CLI ERROR] Invalid or missing value for --min-ev (-4.0 to 20.0).\n");
                ok = false;
                break;
            }
            ++i;
        } else if (arg == L"--max-ev") {
            if (i + 1 >= argc || !ParseFloatRange(argv[i + 1], HdrPipeline::kMinEv100Limit, HdrPipeline::kMaxEv100Limit, outOptions.maxEv100)) {
                std::fprintf(stderr, "[CLI ERROR] Invalid or missing value for --max-ev (-4.0 to 20.0).\n");
                ok = false;
                break;
            }
            ++i;
        } else if (arg == L"--tonemap") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[CLI ERROR] Missing value for --tonemap (agx|agx-punchy|pbr-neutral|aces).\n");
                ok = false;
                break;
            }
            const std::wstring_view tm(argv[++i]);
            if (tm == L"agx") {
                outOptions.tonemapOperator = TonemapOperator::AgX;
            } else if (tm == L"agx-punchy") {
                outOptions.tonemapOperator = TonemapOperator::AgXPunchy;
            } else if (tm == L"pbr-neutral") {
                outOptions.tonemapOperator = TonemapOperator::KhronosPbrNeutral;
            } else if (tm == L"aces") {
                outOptions.tonemapOperator = TonemapOperator::AcesFitted;
            } else {
                std::fprintf(stderr, "[CLI ERROR] Invalid value for --tonemap (agx|agx-punchy|pbr-neutral|aces).\n");
                ok = false;
                break;
            }
        } else if (arg == L"--error-threshold") {
            if (i + 1 >= argc || !ParseFloatRange(argv[i + 1], 0.1f, 32.0f, outOptions.errorThresholdPx)) {
                std::fprintf(stderr, "[CLI ERROR] Invalid or missing value for --error-threshold (0.1-32.0).\n");
                ok = false;
                break;
            }
            ++i;
        } else if (arg == L"--vram-budget-mb") {
            if (i + 1 >= argc || !ParseUnsignedInt(argv[i + 1], outOptions.vramBudgetMb) ||
                outOptions.vramBudgetMb < 8u || outOptions.vramBudgetMb > 4096u) {
                std::fprintf(stderr, "[CLI ERROR] Invalid or missing value for --vram-budget-mb (8-4096).\n");
                ok = false;
                break;
            }
            ++i;
        } else if (arg == L"--procedural-subdiv") {
            if (i + 1 >= argc || !ParseUnsignedInt(argv[i + 1], outOptions.proceduralSubdivisions) ||
                outOptions.proceduralSubdivisions < 1u || outOptions.proceduralSubdivisions > 9u) {
                std::fprintf(stderr, "[CLI ERROR] Invalid or missing value for --procedural-subdiv (1-9).\n");
                ok = false;
                break;
            }
            ++i;
        } else if (arg == L"--stress-grid") {
            if (i + 1 >= argc || !ParseUnsignedInt(argv[i + 1], outOptions.stressGridSize) ||
                outOptions.stressGridSize < 1u || outOptions.stressGridSize > 16u) {
                std::fprintf(stderr, "[CLI ERROR] Invalid or missing value for --stress-grid (1-16).\n");
                ok = false;
                break;
            }
            ++i;
        } else if (arg == L"--view-mode") {
            if (i + 1 >= argc || !ParseViewMode(argv[i + 1], outOptions.viewMode)) {
                std::fprintf(stderr, "[CLI ERROR] Invalid or missing value for --view-mode (0-%u).\n",
                    static_cast<uint32_t>(ViewMode::Count) - 1u);
                ok = false;
                break;
            }
            ++i;
        } else if (arg == L"--frames") {
            if (i + 1 >= argc || !ParseUnsignedInt(argv[i + 1], outOptions.maxFrames)) {
                std::fprintf(stderr, "[CLI ERROR] Invalid or missing value for --frames.\n");
                ok = false;
                break;
            }
            ++i;
        } else if (arg.starts_with(L"--frames=")) {
            if (!ParseUnsignedInt(arg.data() + 9, outOptions.maxFrames)) {
                std::fprintf(stderr, "[CLI ERROR] Invalid value for --frames.\n");
                ok = false;
                break;
            }
        } else if (arg == L"--cornell-box") {
            std::wstring variant = L"original";
            if (i + 1 < argc && !std::wstring_view(argv[i + 1]).starts_with(L"--")) {
                variant = argv[++i];
            }
            if (!IsValidCornellBoxVariant(variant)) {
                std::fprintf(
                    stderr,
                    "[CLI ERROR] Invalid Cornell Box variant. Valid: original|sphere|mirror|glossy|glossy_floor|empty_co|empty_rg|empty_white|water.\n");
                ok = false;
                break;
            }
            outOptions.cornellBoxVariant = std::move(variant);
        } else if (arg.starts_with(L"--cornell-box=")) {
            const std::wstring_view variantView = arg.substr(14);
            if (!IsValidCornellBoxVariant(variantView)) {
                std::fprintf(
                    stderr,
                    "[CLI ERROR] Invalid Cornell Box variant. Valid: original|sphere|mirror|glossy|glossy_floor|empty_co|empty_rg|empty_white|water.\n");
                ok = false;
                break;
            }
            outOptions.cornellBoxVariant = variantView;
        } else if (arg == L"--scene") {
            if (i + 1 >= argc || argv[i + 1][0] == L'\0') {
                std::fprintf(stderr, "[CLI ERROR] Missing path after --scene.\n");
                ok = false;
                break;
            }
            outOptions.scenePath = argv[++i];
        } else if (arg.starts_with(L"--scene=")) {
            const std::wstring_view pathView = arg.substr(8);
            if (pathView.empty()) {
                std::fprintf(stderr, "[CLI ERROR] Missing path after --scene=.\n");
                ok = false;
                break;
            }
            outOptions.scenePath = pathView;
        } else {
            const int utf8Len = WideCharToMultiByte(
                CP_UTF8, 0, arg.data(), static_cast<int>(arg.size()), nullptr, 0, nullptr, nullptr);
            std::string utf8Arg(static_cast<size_t>(std::max(0, utf8Len)), '\0');
            if (utf8Len > 0) {
                WideCharToMultiByte(
                    CP_UTF8, 0, arg.data(), static_cast<int>(arg.size()), utf8Arg.data(), utf8Len, nullptr, nullptr);
            }
            std::fprintf(stderr, "[CLI ERROR] Unrecognized CLI argument: %s\n", utf8Arg.c_str());
            ok = false;
            break;
        }
    }

    LocalFree(argv);
    if (ok && outOptions.minEv100 > outOptions.maxEv100) {
        std::swap(outOptions.minEv100, outOptions.maxEv100);
    }
    if (ok && outOptions.manualCameraCliSpecified && !outOptions.explicitAutoExposureCli) {
        outOptions.autoExposureEnabled = false;
    }
    return ok;
}

void ReportStartupError(const wchar_t* dialogMessage, const char* stderrMessage, bool skipMessageBox) {
    std::fprintf(stderr, "[STARTUP ERROR] %s\n", stderrMessage);
    if (!skipMessageBox) {
        MessageBoxW(nullptr, dialogMessage, L"Modern Renderer", MB_ICONERROR | MB_OK);
    }
}

} // namespace

int WINAPI wWinMain(HINSTANCE hInstance, HINSTANCE /*hPrevInstance*/, PWSTR /*pCmdLine*/, int nCmdShow) {
    AttachParentConsoleIfAvailable();

    CliOptions cli{};
    if (!ParseCliArgs(cli)) {
        return 1;
    }
    const bool skipStartupDialog = (cli.maxFrames > 0) || cli.headless;

    if (cli.forceProcedural) {
        cli.scenePath.clear();
    } else if (!cli.cornellBoxVariant.empty()) {
        const std::filesystem::path relPath = std::filesystem::path(L"cornell_box") / (cli.cornellBoxVariant + L".gltf");
        cli.scenePath = ResolveRelativeScenePath(relPath);
        if (cli.scenePath.empty()) {
            ReportStartupError(
                L"Failed to locate requested Cornell Box glTF scene.",
                "Failed to locate requested Cornell Box glTF scene under cornell_box/.",
                skipStartupDialog);
            return 1;
        }
    } else if (cli.scenePath.empty()) {
        cli.scenePath = ResolveDefaultScenePath();
    }

    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    constexpr wchar_t kWindowClassName[] = L"ModernRendererWindowClass";
    constexpr wchar_t kWindowTitle[] = L"Modern Renderer (DX12 Agility 1.620.1 | SM 6.9 | Meshlet Pipeline)";
    const int kInitialWidth = static_cast<int>(cli.width);
    const int kInitialHeight = static_cast<int>(cli.height);

    WNDCLASSEXW wc{
        .cbSize = sizeof(WNDCLASSEXW),
        .style = CS_HREDRAW | CS_VREDRAW,
        .lpfnWndProc = WindowProc,
        .cbClsExtra = 0,
        .cbWndExtra = 0,
        .hInstance = hInstance,
        .hIcon = nullptr,
        .hCursor = LoadCursorW(nullptr, IDC_ARROW),
        .hbrBackground = nullptr,
        .lpszMenuName = nullptr,
        .lpszClassName = kWindowClassName,
        .hIconSm = nullptr,
    };

    if (!RegisterClassExW(&wc)) {
        ReportStartupError(
            L"Failed to register Win32 window class.",
            "Failed to register Win32 window class.",
            skipStartupDialog);
        return 1;
    }

    const DWORD windowExStyle = cli.headless ? (WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE) : 0;
    const DWORD windowStyle = cli.headless ? WS_POPUP : WS_OVERLAPPEDWINDOW;
    RECT windowRect{ 0, 0, kInitialWidth, kInitialHeight };
    AdjustWindowRectEx(&windowRect, windowStyle, FALSE, windowExStyle);

    AppState app{};
    app.viewMode = cli.viewMode;
    app.enableHzbCull = cli.enableHzbCull;
    app.enableSwRaster = cli.enableSwRaster;
    app.sunShadowQuality = cli.sunShadowQuality;
    app.localShadowQuality = cli.localShadowQuality;
    app.enableLocalLights = cli.enableLocalLights;
    app.enableFlashlight = cli.enableFlashlight;
    app.taaEnabled = cli.taaEnabled;
    app.taaSharpen = cli.taaSharpen;
    app.errorThresholdPx = cli.errorThresholdPx;
    app.showStatsOverlay = cli.showStatsOverlay;
    app.hdrSettings.tonemapOperator = cli.tonemapOperator;
    app.hdrSettings.autoExposureEnabled = cli.autoExposureEnabled;
    app.hdrSettings.bloomEnabled = cli.bloomEnabled;
    app.hdrSettings.exposureCompensationEv = cli.exposureCompensationEv;
    app.hdrSettings.autoExposureMinEv100 = cli.minEv100;
    app.hdrSettings.autoExposureMaxEv100 = cli.maxEv100;
    app.cameraExposure.aperture = cli.aperture;
    app.cameraExposure.shutterSpeed = cli.shutterSpeed;
    app.cameraExposure.iso = cli.iso;

    HWND hwnd = CreateWindowExW(
        windowExStyle,
        kWindowClassName,
        kWindowTitle,
        windowStyle,
        cli.headless ? 0 : CW_USEDEFAULT,
        cli.headless ? 0 : CW_USEDEFAULT,
        windowRect.right - windowRect.left,
        windowRect.bottom - windowRect.top,
        nullptr,
        nullptr,
        hInstance,
        &app);

    if (!hwnd) {
        ReportStartupError(
            L"Failed to create Win32 window.",
            "Failed to create Win32 window.",
            skipStartupDialog);
        return 1;
    }

    RECT clientRect{};
    GetClientRect(hwnd, &clientRect);
    const uint32_t clientWidth = static_cast<uint32_t>(clientRect.right - clientRect.left);
    const uint32_t clientHeight = static_cast<uint32_t>(clientRect.top < clientRect.bottom ? clientRect.bottom - clientRect.top : 0);

    if (!cli.headless) {
        ShowWindow(hwnd, nCmdShow);
        UpdateWindow(hwnd);
    }

    LoadingScreen loadingScreen;

    const EternaPolySceneBuildOptions buildOptions{
        .vramBudgetMb = cli.vramBudgetMb,
        .proceduralSubdivisions = cli.proceduralSubdivisions,
        .stressGridSize = cli.stressGridSize,
        .streamOnDemand = cli.streamOnDemand,
    };

    bool initOk = false;
    if (!skipStartupDialog) {
        loadingScreen.Begin(hwnd);
        app.initializing = true;
        app.loadingScreen = &loadingScreen;

        const uint32_t targetHz = QueryMonitorRefreshRateHz(hwnd);
        LARGE_INTEGER qpcFreq{};
        QueryPerformanceFrequency(&qpcFreq);
        const LONGLONG frameTicks = std::max<LONGLONG>(
            1, qpcFreq.QuadPart / static_cast<LONGLONG>(targetHz));

        HANDLE frameTimer = CreateWaitableTimerExW(
            nullptr,
            nullptr,
            CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
            TIMER_ALL_ACCESS);
        if (!frameTimer) {
            frameTimer = CreateWaitableTimerW(nullptr, FALSE, nullptr);
        }

        const LoadingProgressFn progressCb(
            [&loadingScreen](float p, const char* stage) { loadingScreen.Update(p, stage); });

        std::atomic<bool> initDone{ false };
        std::thread initWorker([&]() {
            initOk = app.dx12.Initialize(
                hwnd,
                clientWidth,
                clientHeight,
                cli.debugLayer,
                cli.scenePath,
                buildOptions,
                cli.renderPath,
                progressCb);
            initDone.store(true, std::memory_order_release);
            PostMessageW(hwnd, kInitDoneMessage, 0, 0);
        });

        LARGE_INTEGER now{};
        QueryPerformanceCounter(&now);
        LONGLONG nextFrameTick = now.QuadPart + frameTicks;
        bool quitRequested = false;

        while (!initDone.load(std::memory_order_acquire) && !quitRequested) {
            MSG initMsg{};
            while (PeekMessageW(&initMsg, nullptr, 0, 0, PM_REMOVE)) {
                if (initMsg.message == WM_QUIT || initMsg.message == kInitDoneMessage) {
                    quitRequested = true;
                    break;
                }
                TranslateMessage(&initMsg);
                DispatchMessageW(&initMsg);
            }
            if (quitRequested || initDone.load(std::memory_order_acquire)) {
                break;
            }

            QueryPerformanceCounter(&now);
            if (now.QuadPart >= nextFrameTick) {
                loadingScreen.Refresh();
                QueryPerformanceCounter(&now);
                nextFrameTick += frameTicks;
                if (nextFrameTick <= now.QuadPart) {
                    nextFrameTick = now.QuadPart + frameTicks;
                }
            }

            const LONGLONG remainingTicks = nextFrameTick - now.QuadPart;
            if (remainingTicks > 0 && qpcFreq.QuadPart > 0) {
                if (frameTimer) {
                    LARGE_INTEGER dueTime{};
                    const LONGLONG wait100ns = std::max<LONGLONG>(
                        1, (remainingTicks * 10000000LL) / qpcFreq.QuadPart);
                    dueTime.QuadPart = -wait100ns;
                    SetWaitableTimer(frameTimer, &dueTime, 0, nullptr, nullptr, FALSE);
                    MsgWaitForMultipleObjects(1, &frameTimer, FALSE, INFINITE, QS_ALLINPUT);
                } else {
                    const DWORD waitMs = static_cast<DWORD>(std::clamp<LONGLONG>(
                        (remainingTicks * 1000LL) / qpcFreq.QuadPart, 1, 16));
                    MsgWaitForMultipleObjects(0, nullptr, FALSE, waitMs, QS_ALLINPUT);
                }
            }
        }

        if (frameTimer) {
            CloseHandle(frameTimer);
        }
        initWorker.join();
        loadingScreen.End();
        app.loadingScreen = nullptr;
        app.initializing = false;
    } else {
        initOk = app.dx12.Initialize(
            hwnd,
            clientWidth,
            clientHeight,
            cli.debugLayer,
            cli.scenePath,
            buildOptions,
            cli.renderPath,
            LoadingProgressFn{});
    }

    if (!initOk) {
        if (app.running) {
            ReportStartupError(
                L"Failed to initialize DirectX 12 or load scene.",
                "Failed to initialize DirectX 12 or load scene.",
                skipStartupDialog);
        }
        DestroyWindow(hwnd);
        return app.running ? 1 : 0;
    }
    if (!app.running) {
        app.dx12.Shutdown();
        DestroyWindow(hwnd);
        return 0;
    }
    app.dx12.SetVSync(cli.enableVSync);

    uint32_t finalWidth = clientWidth;
    uint32_t finalHeight = clientHeight;
    if (!cli.headless) {
        RECT finalClient{};
        GetClientRect(hwnd, &finalClient);
        finalWidth = static_cast<uint32_t>(std::max<LONG>(0, finalClient.right - finalClient.left));
        finalHeight = static_cast<uint32_t>(std::max<LONG>(0, finalClient.bottom - finalClient.top));
        if (IsIconic(hwnd) || finalWidth == 0 || finalHeight == 0) {
            app.dx12.SetMinimized(true);
            finalWidth = clientWidth;
            finalHeight = clientHeight;
        } else if (finalWidth != clientWidth || finalHeight != clientHeight) {
            if (!app.dx12.Resize(finalWidth, finalHeight)) {
                app.dx12.Shutdown();
                DestroyWindow(hwnd);
                return 1;
            }
        }
    }

    PerfBenchmark perfBenchmark;
    perfBenchmark.Configure(cli.perfReport, cli.warmupFrames);

    // Frame camera on the loaded scene's bounding sphere using Infinite Reverse-Z projection.
    const DirectX::XMFLOAT3 sceneCenter = (cli.renderPath == RenderPath::EternaPoly)
        ? app.dx12.GetEternaPolyPipeline().GetBoundsCenter()
        : app.dx12.GetMeshletScene().GetBoundsCenter();
    const float sceneRadius = (cli.renderPath == RenderPath::EternaPoly)
        ? app.dx12.GetEternaPolyPipeline().GetBoundsRadius()
        : app.dx12.GetMeshletScene().GetBoundsRadius();
    const float aspectRatio = static_cast<float>(finalWidth) / static_cast<float>(std::max(1u, finalHeight));
    // Use a tight near plane in Infinite Reverse-Z so close-range inspection never clips
    // or clamps ComputeBoundsErrorPx distance denominators on Bistro-scale scenes.
    const float nearPlane = std::clamp(sceneRadius * 0.0005f, 0.01f, 0.05f);
    app.camera.SetPerspective(
        DirectX::XMConvertToRadians(60.0f),
        aspectRatio,
        nearPlane);
    app.camera.SetMoveSpeed(std::max(1.0f, sceneRadius * 2.0f));
    if (cli.hudDensity >= 0) {
        app.dx12.GetDebugOverlay().SetDensity(static_cast<HudDensity>(cli.hudDensity));
    }
    if (cli.hudScale > 0.0f) {
        app.dx12.GetDebugOverlay().SetScale(cli.hudScale);
    }
    if (cli.hudAlpha > 0.0f) {
        app.dx12.GetDebugOverlay().SetPanelAlpha(cli.hudAlpha);
    }

    const bool isCornellBox = !cli.cornellBoxVariant.empty() ||
        (!cli.forceProcedural && cli.scenePath.parent_path().filename() == L"cornell_box");
    if (isCornellBox) {
        // Pure interior Cornell Box lighting: disable the outdoor sun/sky so only the
        // ceiling area light illuminates the room and drives red/green GI bounce & reflections.
        app.sunSettings.illuminanceLux = 0.0f;
    }

    if (cli.hasCamPos && cli.hasCamTarget) {
        app.camera.LookAt(cli.camPos, cli.camTarget);
    } else if (isCornellBox) {
        // Frame straight into the open front of the 2.5x-scaled Cornell Box (LH coords: open front is Z = -2.48).
        const bool isShortBoxVariant =
            cli.cornellBoxVariant == L"sphere" ||
            cli.cornellBoxVariant == L"glossy" ||
            cli.cornellBoxVariant == L"glossy_floor" ||
            cli.cornellBoxVariant == L"water" ||
            cli.scenePath.filename() == L"sphere.gltf" ||
            cli.scenePath.filename() == L"glossy.gltf" ||
            cli.scenePath.filename() == L"glossy_floor.gltf" ||
            cli.scenePath.filename() == L"water.gltf";
        const float centerY = isShortBoxVariant ? 1.99f : 2.49f;
        const float camZ = isShortBoxVariant ? -6.30f : -7.25f;
        app.camera.LookAt(
            DirectX::XMFLOAT3{ -0.025f, centerY, camZ },
            DirectX::XMFLOAT3{ -0.025f, centerY, 0.0f });
    } else if (!cli.forceProcedural && cli.scenePath.filename() == L"bistro.gltf") {
        // Default Bistro view: matches the iconic Le Petit Coin street perspective
        // (cafe doorway, blue Vespa, MENU board, streetlamp, archway, brick wall & hedge).
        app.camera.LookAt(
            DirectX::XMFLOAT3{ -21.8f, 2.05f, -13.9f },
            DirectX::XMFLOAT3{ -11.0f, 1.9f, -18.2f });
    } else {
        app.camera.LookAt(
            DirectX::XMFLOAT3{ sceneCenter.x, sceneCenter.y, sceneCenter.z - sceneRadius * 2.5f },
            sceneCenter);
    }

    LARGE_INTEGER freq{};
    LARGE_INTEGER prevCounter{};
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&prevCounter);

    uint32_t renderedFrames = 0;
    float titleUpdateTimer = 0.0f;

    MSG msg{};
    while (app.running) {
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (msg.message == WM_QUIT) {
                app.running = false;
                break;
            }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }

        if (!app.running) {
            break;
        }

        if (app.dx12.IsMinimized()) {
            WaitMessage();
            QueryPerformanceCounter(&prevCounter);
            continue;
        }

        LARGE_INTEGER nowCounter{};
        QueryPerformanceCounter(&nowCounter);
        const float frameSeconds = static_cast<float>(nowCounter.QuadPart - prevCounter.QuadPart) /
            static_cast<float>(freq.QuadPart);
        const float deltaSeconds = std::min(0.1f, frameSeconds);
        prevCounter = nowCounter;

        const float frameMs = frameSeconds * 1000.0f;
        app.smoothedCpuMs = app.smoothedCpuMs + (frameMs - app.smoothedCpuMs) * 0.05f;
        app.smoothedFps = (app.smoothedCpuMs > 1e-4f) ? 1000.0f / app.smoothedCpuMs : 0.0f;

        titleUpdateTimer += frameSeconds;
        if (!cli.headless && titleUpdateTimer >= 0.25f) {
            titleUpdateTimer = 0.0f;
            wchar_t title[256];
            swprintf_s(
                title,
                L"Modern Renderer (DX12 Agility 1.620.1 | SM 6.9 | EternaPoly Virtual Geometry) | %.0f FPS | %hs",
                app.smoothedFps,
                GetViewModeName(app.viewMode));
            SetWindowTextW(hwnd, title);
        }

        app.camera.Update(deltaSeconds, app.input);

        const bool sunLowerHeld = (app.sunLowerHeldMask != 0);
        const bool sunRaiseHeld = (app.sunRaiseHeldMask != 0);
        if (sunLowerHeld != sunRaiseHeld) {
            constexpr float kSunElevationSpeedRadPerSec = 0.45f;
            const float deltaEl = (sunRaiseHeld ? 1.0f : -1.0f) * kSunElevationSpeedRadPerSec * deltaSeconds;
            app.sunSettings.elevationRadians = std::clamp(
                app.sunSettings.elevationRadians + deltaEl,
                SunLightSettings::kMinElevationRadians,
                SunLightSettings::kMaxElevationRadians);
        }

        app.hdrSettings.deltaSeconds = deltaSeconds;

        const FrameDebugOptions debugOptions{
            .viewMode = app.viewMode,
            .cullingEnabled = app.cullingEnabled,
            .enableHzbCull = app.enableHzbCull,
            .enableSwRaster = app.enableSwRaster,
            .sunShadowQuality = app.sunShadowQuality,
            .localShadowQuality = app.localShadowQuality,
            .enableLocalLights = app.enableLocalLights,
            .enableFlashlight = app.enableFlashlight,
            .deltaSeconds = deltaSeconds,
            .errorThresholdPx = app.errorThresholdPx,
            .showStatsOverlay = app.showStatsOverlay,
            .taaEnabled = app.taaEnabled,
            .taaSharpen = app.taaSharpen,
            .taaFeedbackMin = app.taaFeedbackMin,
            .taaFeedbackMax = app.taaFeedbackMax,
            .taaVarianceGamma = app.taaVarianceGamma,
            .enableAo = app.enableAo,
            .aoResShift = app.aoResShift,
            .aoRadius = app.aoRadius,
            .aoIntensity = app.aoIntensity,
            .aoThickness = app.aoThickness,
            .enableContactShadows = app.enableContactShadows,
            .contactShadowDistance = app.contactShadowDistance,
            .contactShadowThickness = app.contactShadowThickness,
            .enableRestirGi = app.enableRestirGi,
            .enableRestirReflections = app.enableRestirReflections,
            .restirResShift = app.restirResShift,
            .restirGiIntensity = app.restirGiIntensity,
            .restirReflIntensity = app.restirReflIntensity,
            .cpuFrameMs = app.smoothedCpuMs,
            .fps = app.smoothedFps,
            .cameraMoveSpeed = app.camera.GetMoveSpeed(),
            .hdrSettings = app.hdrSettings,
        };

        bool frameRendered = false;
        if (!app.dx12.RenderFrame(
                app.camera,
                &frameRendered,
                debugOptions,
                app.sunSettings,
                app.cameraExposure)) {
            app.exitCode = 1;
            app.running = false;
            DestroyWindow(hwnd);
            break;
        }

        if (frameRendered) {
            perfBenchmark.RecordFrame(app.dx12.GetLastGpuTimings(), frameMs);
            ++renderedFrames;
            if (cli.maxFrames > 0 && renderedFrames >= cli.maxFrames) {
                DestroyWindow(hwnd);
            }
        }
    }

    if (perfBenchmark.IsEnabled()) {
        const std::string sceneLabel = cli.scenePath.empty()
            ? ("procedural_icosphere_subdiv_" + std::to_string(cli.proceduralSubdivisions))
            : cli.scenePath.filename().string();
        PerfSceneSummary summary{
            .pathName = (cli.renderPath == RenderPath::EternaPoly) ? "EternaPoly" : "LOD0_Meshlet",
            .adapterName = app.dx12.GetAdapterName(),
            .sceneName = sceneLabel,
            .width = app.dx12.GetWidth(),
            .height = app.dx12.GetHeight(),
            .vsyncEnabled = app.dx12.IsVSyncEnabled(),
            .cullingEnabled = app.cullingEnabled,
            .hzbEnabled = (cli.renderPath == RenderPath::EternaPoly) && app.enableHzbCull,
            .swRasterEnabled = (cli.renderPath == RenderPath::EternaPoly) && app.enableSwRaster && app.dx12.GetEternaPolyPipeline().SupportsSwRaster(),
            .shadowsEnabled = (cli.renderPath == RenderPath::EternaPoly) && (app.sunShadowQuality != ShadowQuality::Off || app.localShadowQuality != ShadowQuality::Off),
            .bloomEnabled = app.hdrSettings.bloomEnabled,
            .autoExposureEnabled = app.hdrSettings.autoExposureEnabled,
            .errorThresholdPx = app.errorThresholdPx,
        };
        if (cli.renderPath == RenderPath::EternaPoly) {
            const EternaPolyScene& ns = app.dx12.GetEternaPolyPipeline().GetScene();
            const EternaPolyCullingStats& cs = app.dx12.GetEternaPolyPipeline().GetCulling().GetLastStats();
            const EternaShadowStats& vs = app.dx12.GetEternaPolyPipeline().GetEternaShadowMap().GetLastStats();
            summary.sourceTriangles = ns.GetTotalInstancedTriangles();
            summary.instanceCount = ns.GetInstanceCount();
            if (cs.valid) {
                summary.visibleTriangles = cs.visibleTriangles;
                summary.visibleClusters = cs.visibleClusters;
                summary.hwClusters = cs.phase1HwClusters + cs.phase2HwClusters;
                summary.swClusters = cs.phase1SwClusters + cs.phase2SwClusters;
                summary.maskClusters = cs.phase1AlphaMaskClusters + cs.phase2AlphaMaskClusters;
                summary.blendClusters = cs.alphaBlendClusters;
                summary.culledFrustumCone = cs.culledFrustumCone;
                summary.culledHzb = cs.culledHzb;
            }
            if (vs.valid) {
                const LocalLightStats& ll = app.dx12.GetEternaPolyPipeline().GetLocalLightSystem().GetStats();
                summary.eternaShadowStatsValid = true;
                summary.eternaShadowRequestedPages = vs.requestedPages;
                summary.eternaShadowCachedHits = vs.cachedHits;
                summary.eternaShadowDirtyPages = vs.dirtyPages;
                summary.eternaShadowSunDirtyPages = vs.sunDirtyPages;
                summary.eternaShadowOpaqueClusters = vs.opaqueClusters;
                summary.eternaShadowMaskClusters = vs.maskClusters;
                summary.localLightCount = ll.totalLights;
                summary.localShadowLights = ll.activeShadowLights;
                summary.localShadowViews = ll.activeShadowViews;
                summary.localViews1024 = ll.views1024;
                summary.localViews512 = ll.views512;
                summary.localViews256 = ll.views256;
                summary.localViews128 = ll.views128;
                summary.localShadowRequestedPages = vs.localRequestedPages;
                summary.localShadowCachedHits = vs.localCachedHits;
                summary.localShadowDirtyPages = vs.localDirtyPages;
                summary.localShadowAllocFails = vs.localAllocFails;
                summary.localShadowOpaqueClusters = vs.localOpaqueClusters;
                summary.localShadowMaskClusters = vs.localMaskClusters;
            }
        } else {
            const MeshletScene& ms = app.dx12.GetMeshletScene();
            summary.sourceTriangles = ms.GetTotalTriangleCount();
            summary.instanceCount = ms.GetInstanceCount();
            summary.visibleTriangles = ms.GetTotalTriangleCount();
            summary.visibleClusters = ms.GetMeshletCount();
            summary.hwClusters = ms.GetOpaqueMeshletCount();
            summary.maskClusters = ms.GetAlphaMaskMeshletCount();
            summary.blendClusters = ms.GetAlphaBlendMeshletCount();
        }
        perfBenchmark.PrintReport(summary);
    }

    app.dx12.Shutdown();
    const uint32_t debugErrors = app.dx12.GetErrorCount();
    const uint32_t debugWarnings = app.dx12.GetWarningCount();

    if (debugErrors > 0 || debugWarnings > 0) {
        std::fprintf(
            stderr,
            "[DX12 ERROR] Detected %u D3D12 error(s) and %u warning(s).\n",
            debugErrors,
            debugWarnings);
        return 2;
    }

    return app.exitCode;
}
