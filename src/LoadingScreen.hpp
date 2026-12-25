#pragma once

#include <Windows.h>

#include <cstdint>
#include <functional>
#include <mutex>
#include <string>

using LoadingProgressFn = std::function<void(float progress, const char* stage)>;

// Displays a responsive Win32 GDI loading screen with progress bar, stage label,
// and live elapsed timer while DX12 and scene assets initialize on a worker thread.
class LoadingScreen final {
public:
    ~LoadingScreen();

    void Begin(HWND hwnd) noexcept;
    // Thread-safe: called from the initialization worker thread.
    void Update(float progress, const char* stage);
    // Main-thread only: handles WM_PAINT via BeginPaint/EndPaint.
    void HandlePaint();
    // Main-thread only: repaints the loading screen (e.g. from WM_TIMER).
    void Refresh();
    void End() noexcept;

    bool IsActive() const noexcept { return m_active; }

private:
    void PaintToDc(HDC targetDc, int width, int height);
    void ReleaseFonts() noexcept;

    HWND m_hwnd = nullptr;
    LARGE_INTEGER m_freq{};
    LARGE_INTEGER m_startCounter{};
    HFONT m_titleFont = nullptr;
    HFONT m_bodyFont = nullptr;
    mutable std::mutex m_mutex;
    float m_progress = 0.0f;
    std::string m_stage = "Starting...";
    bool m_active = false;
};
