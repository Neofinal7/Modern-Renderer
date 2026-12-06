#pragma once

#include <Windows.h>

#include <cstdint>
#include <functional>
#include <string>

using LoadingProgressFn = std::function<void(float progress, const char* stage)>;

// Displays a responsive Win32 GDI loading screen with progress bar, stage label,
// and live elapsed timer while DX12 and scene assets initialize.
class LoadingScreen final {
public:
    void Begin(HWND hwnd) noexcept;
    void Update(float progress, const char* stage);
    void End() noexcept;

private:
    void PaintNow();

    HWND m_hwnd = nullptr;
    LARGE_INTEGER m_freq{};
    LARGE_INTEGER m_startCounter{};
    LARGE_INTEGER m_lastPaintCounter{};
    float m_progress = 0.0f;
    std::string m_stage = "Starting...";
    bool m_active = false;
};
