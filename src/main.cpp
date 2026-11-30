#include "Dx12Context.hpp"

#include <Windows.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <limits>
#include <string_view>

// DirectX 12 Agility SDK exports (version 1.620.1 -> D3D12SDKVersion = 620).
extern "C" {
__declspec(dllexport) extern const UINT D3D12SDKVersion = D3D12_SDK_VERSION;
__declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
}

namespace {

struct AppState {
    Dx12Context dx12;
    bool running = true;
    int exitCode = 0;
};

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
                if (!app->dx12.Resize(width, height)) {
                    app->exitCode = 1;
                    app->running = false;
                    DestroyWindow(hwnd);
                }
            }
        }
        return 0;
    }
    case WM_KEYDOWN: {
        if (wParam == VK_ESCAPE) {
            DestroyWindow(hwnd);
            return 0;
        }
        break;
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

bool HasCliFlag(PWSTR pCmdLine, std::wstring_view flag) {
    if (!pCmdLine || flag.empty()) {
        return false;
    }
    const std::wstring_view cmdLine(pCmdLine);
    size_t pos = 0;
    while ((pos = cmdLine.find(flag, pos)) != std::wstring_view::npos) {
        const bool startOk = (pos == 0 || cmdLine[pos - 1] == L' ' || cmdLine[pos - 1] == L'\t');
        const size_t end = pos + flag.size();
        const bool endOk = (end == cmdLine.size() || cmdLine[end] == L' ' || cmdLine[end] == L'\t');
        if (startOk && endOk) {
            return true;
        }
        pos = end;
    }
    return false;
}

bool ParseMaxFramesArg(PWSTR pCmdLine, uint32_t& outMaxFrames) {
    outMaxFrames = 0;
    if (!pCmdLine) {
        return true;
    }

    const std::wstring_view cmdLine(pCmdLine);
    constexpr std::wstring_view flag = L"--frames";
    size_t pos = 0;
    while ((pos = cmdLine.find(flag, pos)) != std::wstring_view::npos) {
        const bool startOk = (pos == 0 || cmdLine[pos - 1] == L' ' || cmdLine[pos - 1] == L'\t');
        const size_t end = pos + flag.size();
        const bool isSpaceDelim = (end < cmdLine.size() && (cmdLine[end] == L' ' || cmdLine[end] == L'\t'));
        const bool isEqDelim = (end < cmdLine.size() && cmdLine[end] == L'=');
        const bool isEnd = (end == cmdLine.size());
        if (!startOk || (!isSpaceDelim && !isEqDelim && !isEnd)) {
            pos = end;
            continue;
        }

        size_t valuePos = end;
        if (isEqDelim) {
            ++valuePos;
        } else {
            while (valuePos < cmdLine.size() && (cmdLine[valuePos] == L' ' || cmdLine[valuePos] == L'\t')) {
                ++valuePos;
            }
        }

        if (valuePos >= cmdLine.size() || cmdLine[valuePos] < L'0' || cmdLine[valuePos] > L'9') {
            std::fprintf(stderr, "[CLI ERROR] Invalid or missing value for --frames (expected a positive integer).\n");
            return false;
        }

        const wchar_t* valueStart = pCmdLine + valuePos;
        wchar_t* endPtr = nullptr;
        errno = 0;
        const unsigned long parsed = std::wcstoul(valueStart, &endPtr, 10);
        const bool validDelimiter = (*endPtr == L'\0' || *endPtr == L' ' || *endPtr == L'\t');
        if (endPtr == valueStart || errno == ERANGE || !validDelimiter ||
            parsed == 0 || parsed > std::numeric_limits<uint32_t>::max()) {
            std::fprintf(
                stderr,
                "[CLI ERROR] Invalid value for --frames (expected an integer between 1 and %u).\n",
                std::numeric_limits<uint32_t>::max());
            return false;
        }

        outMaxFrames = static_cast<uint32_t>(parsed);
        pos = static_cast<size_t>(endPtr - pCmdLine);
    }

    return true;
}

void ReportStartupError(const wchar_t* dialogMessage, const char* stderrMessage, bool skipMessageBox) {
    std::fprintf(stderr, "[STARTUP ERROR] %s\n", stderrMessage);
    if (!skipMessageBox) {
        MessageBoxW(nullptr, dialogMessage, L"Modern Renderer", MB_ICONERROR | MB_OK);
    }
}

} // namespace

int WINAPI wWinMain(HINSTANCE hInstance, HINSTANCE /*hPrevInstance*/, PWSTR pCmdLine, int nCmdShow) {
    AttachParentConsoleIfAvailable();

    uint32_t maxFrames = 0;
    if (!ParseMaxFramesArg(pCmdLine, maxFrames)) {
        return 1;
    }

    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);

    constexpr wchar_t kWindowClassName[] = L"ModernRendererWindowClass";
    constexpr wchar_t kWindowTitle[] = L"Modern Renderer (DX12 Agility 1.620.1 | SM 6.9 | Enhanced Barriers)";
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

    const bool skipStartupDialog = (maxFrames > 0);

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

    const bool enableDebugLayer =
        Dx12Context::kDefaultDebugLayer || HasCliFlag(pCmdLine, L"--debug-layer");
    const bool enableVSync = !HasCliFlag(pCmdLine, L"--no-vsync");

    if (!app.dx12.Initialize(hwnd, clientWidth, clientHeight, enableDebugLayer)) {
        ReportStartupError(
            L"Failed to initialize DirectX 12.",
            "Failed to initialize DirectX 12.",
            skipStartupDialog);
        DestroyWindow(hwnd);
        return 1;
    }
    app.dx12.SetVSync(enableVSync);

    ShowWindow(hwnd, nCmdShow);
    UpdateWindow(hwnd);

    uint32_t renderedFrames = 0;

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
            continue;
        }

        bool frameRendered = false;
        if (!app.dx12.RenderFrame(&frameRendered)) {
            app.exitCode = 1;
            app.running = false;
            DestroyWindow(hwnd);
            break;
        }

        if (frameRendered) {
            ++renderedFrames;
            if (maxFrames > 0 && renderedFrames >= maxFrames) {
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
