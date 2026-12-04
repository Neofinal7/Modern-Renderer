#include "Camera.hpp"
#include "Dx12Context.hpp"
#include "ViewModes.hpp"

#include <Windows.h>
#include <windowsx.h>
#ifdef IsMinimized
#undef IsMinimized
#endif
#include <shellapi.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>

// DirectX 12 Agility SDK exports (version 1.620.1 -> D3D12SDKVersion = 620).
extern "C" {
__declspec(dllexport) extern const UINT D3D12SDKVersion = D3D12_SDK_VERSION;
__declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
}

namespace {

struct AppState {
    Dx12Context dx12;
    Camera camera;
    Camera::InputState input{};
    SunLightSettings sunSettings{};
    PhysicalCameraExposure cameraExposure{};
    uint8_t sunLowerHeldMask = 0;
    uint8_t sunRaiseHeldMask = 0;
    bool rightMouseDragging = false;
    int lastMouseX = 0;
    int lastMouseY = 0;
    uint32_t viewMode = 0;
    bool cullingEnabled = true;
    bool showStatsOverlay = true;
    float smoothedFps = 60.0f;
    float smoothedCpuMs = 16.6f;
    bool running = true;
    int exitCode = 0;
};

struct CliOptions {
    uint32_t maxFrames = 0;
    bool debugLayer = false;
    bool enableVSync = true;
    bool forceProcedural = false;
    uint32_t viewMode = 0;
    std::filesystem::path scenePath;
};

std::filesystem::path ResolveDefaultScenePath() {
    std::error_code ec;
    const std::filesystem::path relPath = std::filesystem::path(L"niagara_bistro") / L"bistro.gltf";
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

void UpdateKeyInput(AppState& app, WPARAM key, bool isDown) noexcept {
    switch (key) {
    case 'W': app.input.moveForward = isDown; break;
    case 'S': app.input.moveBackward = isDown; break;
    case 'A': app.input.moveLeft = isDown; break;
    case 'D': app.input.moveRight = isDown; break;
    case 'E': app.input.moveUp = isDown; break;
    case 'Q': app.input.moveDown = isDown; break;
    case VK_SHIFT: app.input.boost = isDown; break;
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

LRESULT CALLBACK WindowProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    auto* app = reinterpret_cast<AppState*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));

    switch (msg) {
    case WM_NCCREATE: {
        const auto* createStruct = reinterpret_cast<const CREATESTRUCTW*>(lParam);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(createStruct->lpCreateParams));
        return DefWindowProcW(hwnd, msg, wParam, lParam);
    }
    case WM_SIZE: {
        if (app) {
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
    case WM_RBUTTONDOWN: {
        if (app) {
            app->rightMouseDragging = true;
            app->lastMouseX = GET_X_LPARAM(lParam);
            app->lastMouseY = GET_Y_LPARAM(lParam);
            SetCapture(hwnd);
        }
        return 0;
    }
    case WM_RBUTTONUP: {
        if (app && app->rightMouseDragging) {
            app->rightMouseDragging = false;
            if (GetCapture() == hwnd) {
                ReleaseCapture();
            }
        }
        return 0;
    }
    case WM_MOUSEMOVE: {
        if (app && app->rightMouseDragging) {
            const int x = GET_X_LPARAM(lParam);
            const int y = GET_Y_LPARAM(lParam);
            const int dx = x - app->lastMouseX;
            const int dy = y - app->lastMouseY;
            app->lastMouseX = x;
            app->lastMouseY = y;
            app->camera.AddLookDelta(static_cast<float>(dx), static_cast<float>(dy));
        }
        return 0;
    }
    case WM_CAPTURECHANGED:
    case WM_KILLFOCUS: {
        if (app) {
            app->rightMouseDragging = false;
            app->input = {};
            app->sunLowerHeldMask = 0;
            app->sunRaiseHeldMask = 0;
        }
        return 0;
    }
    case WM_KEYDOWN: {
        if (wParam == VK_ESCAPE) {
            DestroyWindow(hwnd);
            return 0;
        }
        if (app) {
            UpdateKeyInput(*app, wParam, true);
            if (wParam == 'M' && (lParam & (1LL << 30)) == 0) {
                app->viewMode = (app->viewMode + 1u) % static_cast<uint32_t>(ViewMode::Count);
                std::fprintf(stderr, "[VIEW] %s\n", GetViewModeName(app->viewMode));
            }
            if (wParam == 'V' && (lParam & (1LL << 30)) == 0) {
                app->showStatsOverlay = !app->showStatsOverlay;
            }
            if (wParam >= '1' && wParam <= '8' && (lParam & (1LL << 30)) == 0) {
                app->viewMode = static_cast<uint32_t>(wParam - '1');
                std::fprintf(stderr, "[VIEW] %s\n", GetViewModeName(app->viewMode));
            }
            if (wParam == 'C' && (lParam & (1LL << 30)) == 0) {
                app->cullingEnabled = !app->cullingEnabled;
            }
        }
        return 0;
    }
    case WM_KEYUP: {
        if (app) {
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
        } else if (arg == L"--procedural") {
            outOptions.forceProcedural = true;
        } else if (arg == L"--meshlet-colors") {
            outOptions.viewMode = static_cast<uint32_t>(ViewMode::MeshletColors);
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
    if (cli.forceProcedural) {
        cli.scenePath.clear();
    } else if (cli.scenePath.empty()) {
        cli.scenePath = ResolveDefaultScenePath();
    }

    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    constexpr wchar_t kWindowClassName[] = L"ModernRendererWindowClass";
    constexpr wchar_t kWindowTitle[] = L"Modern Renderer (DX12 Agility 1.620.1 | SM 6.9 | Meshlet Pipeline)";
    constexpr int kInitialWidth = 1280;
    constexpr int kInitialHeight = 720;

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

    const bool skipStartupDialog = (cli.maxFrames > 0);

    if (!RegisterClassExW(&wc)) {
        ReportStartupError(
            L"Failed to register Win32 window class.",
            "Failed to register Win32 window class.",
            skipStartupDialog);
        return 1;
    }

    RECT windowRect{ 0, 0, kInitialWidth, kInitialHeight };
    AdjustWindowRectEx(&windowRect, WS_OVERLAPPEDWINDOW, FALSE, 0);

    AppState app{};
    app.viewMode = cli.viewMode;

    HWND hwnd = CreateWindowExW(
        0,
        kWindowClassName,
        kWindowTitle,
        WS_OVERLAPPEDWINDOW,
        CW_USEDEFAULT,
        CW_USEDEFAULT,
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
    const uint32_t clientHeight = static_cast<uint32_t>(clientRect.bottom - clientRect.top);

    if (!app.dx12.Initialize(hwnd, clientWidth, clientHeight, cli.debugLayer, cli.scenePath)) {
        ReportStartupError(
            L"Failed to initialize DirectX 12 or load scene.",
            "Failed to initialize DirectX 12 or load scene.",
            skipStartupDialog);
        DestroyWindow(hwnd);
        return 1;
    }
    app.dx12.SetVSync(cli.enableVSync);

    // Frame camera on the loaded scene's bounding sphere using Infinite Reverse-Z projection.
    const DirectX::XMFLOAT3 sceneCenter = app.dx12.GetMeshletScene().GetBoundsCenter();
    const float sceneRadius = app.dx12.GetMeshletScene().GetBoundsRadius();
    const float aspectRatio = static_cast<float>(clientWidth) / static_cast<float>(std::max(1u, clientHeight));
    app.camera.SetPerspective(
        DirectX::XMConvertToRadians(60.0f),
        aspectRatio,
        std::max(0.01f, sceneRadius * 0.02f));
    app.camera.SetMoveSpeed(std::max(1.0f, sceneRadius * 2.0f));
    app.camera.LookAt(
        DirectX::XMFLOAT3{ sceneCenter.x, sceneCenter.y, sceneCenter.z - sceneRadius * 2.5f },
        sceneCenter);

    ShowWindow(hwnd, nCmdShow);
    UpdateWindow(hwnd);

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
        if (titleUpdateTimer >= 0.25f) {
            titleUpdateTimer = 0.0f;
            wchar_t title[256];
            swprintf_s(
                title,
                L"Modern Renderer (DX12 Agility 1.620.1 | SM 6.9 | Meshlet Pipeline) | %.0f FPS | %hs",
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

        const FrameDebugOptions debugOptions{
            .viewMode = app.viewMode,
            .cullingEnabled = app.cullingEnabled,
            .showStatsOverlay = app.showStatsOverlay,
            .cpuFrameMs = app.smoothedCpuMs,
            .fps = app.smoothedFps,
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
            ++renderedFrames;
            if (cli.maxFrames > 0 && renderedFrames >= cli.maxFrames) {
                DestroyWindow(hwnd);
            }
        }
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
