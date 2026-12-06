#include "LoadingScreen.hpp"

#include <algorithm>
#include <cstdio>
#include <string_view>

namespace {

std::wstring Utf8ToWide(std::string_view input) {
    if (input.empty()) {
        return {};
    }
    const int required = MultiByteToWideChar(
        CP_UTF8, 0, input.data(), static_cast<int>(input.size()), nullptr, 0);
    if (required <= 0) {
        return std::wstring(input.begin(), input.end());
    }
    std::wstring result(static_cast<size_t>(required), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, input.data(), static_cast<int>(input.size()), result.data(), required);
    return result;
}

} // namespace

void LoadingScreen::Begin(HWND hwnd) noexcept {
    m_hwnd = hwnd;
    QueryPerformanceFrequency(&m_freq);
    QueryPerformanceCounter(&m_startCounter);
    m_lastPaintCounter = m_startCounter;
    m_progress = 0.0f;
    m_stage = "Initializing...";
    m_active = (hwnd != nullptr);
    if (m_active) {
        PaintNow();
    }
}

void LoadingScreen::Update(float progress, const char* stage) {
    if (!m_active || !m_hwnd) {
        return;
    }

    const float clamped = std::clamp(progress, 0.0f, 1.0f);
    const std::string nextStage = (stage && stage[0] != '\0') ? stage : m_stage;
    const bool stageChanged = (nextStage != m_stage);

    m_progress = clamped;
    m_stage = nextStage;

    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    const double sinceLastMs = (m_freq.QuadPart > 0)
        ? static_cast<double>(now.QuadPart - m_lastPaintCounter.QuadPart) * 1000.0 / static_cast<double>(m_freq.QuadPart)
        : 100.0;

    if (stageChanged || sinceLastMs >= 30.0 || clamped >= 1.0f) {
        m_lastPaintCounter = now;
        PaintNow();
    }

    MSG msg{};
    while (PeekMessageW(&msg, m_hwnd, WM_PAINT, WM_PAINT, PM_REMOVE)) {
        DispatchMessageW(&msg);
    }
}

void LoadingScreen::End() noexcept {
    m_active = false;
    m_hwnd = nullptr;
}

void LoadingScreen::PaintNow() {
    if (!m_hwnd || !IsWindow(m_hwnd)) {
        return;
    }

    RECT rc{};
    if (!GetClientRect(m_hwnd, &rc)) {
        return;
    }
    const int w = rc.right - rc.left;
    const int h = rc.bottom - rc.top;
    if (w <= 0 || h <= 0) {
        return;
    }

    HDC hdc = GetDC(m_hwnd);
    if (!hdc) {
        return;
    }

    HDC memDc = CreateCompatibleDC(hdc);
    HBITMAP bmp = CreateCompatibleBitmap(hdc, w, h);
    if (!memDc || !bmp) {
        if (bmp) {
            DeleteObject(bmp);
        }
        if (memDc) {
            DeleteDC(memDc);
        }
        ReleaseDC(m_hwnd, hdc);
        return;
    }

    HGDIOBJ oldBmp = SelectObject(memDc, bmp);

    // Background
    HBRUSH bgBrush = CreateSolidBrush(RGB(12, 16, 24));
    FillRect(memDc, &rc, bgBrush);
    DeleteObject(bgBrush);

    // Centered card
    const int cardW = std::min(560, std::max(300, w - 64));
    const int cardH = 190;
    const int cardX = (w - cardW) / 2;
    const int cardY = (h - cardH) / 2;
    const RECT cardRect{ cardX, cardY, cardX + cardW, cardY + cardH };

    HBRUSH cardBrush = CreateSolidBrush(RGB(20, 27, 40));
    FillRect(memDc, &cardRect, cardBrush);
    DeleteObject(cardBrush);

    HBRUSH cardBorder = CreateSolidBrush(RGB(52, 68, 92));
    FrameRect(memDc, &cardRect, cardBorder);
    DeleteObject(cardBorder);

    SetBkMode(memDc, TRANSPARENT);

    HFONT titleFont = CreateFontW(
        -22, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        CLEARTYPE_QUALITY, FF_SWISS, L"Segoe UI");
    HFONT bodyFont = CreateFontW(
        -15, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        CLEARTYPE_QUALITY, FF_SWISS, L"Segoe UI");

    HGDIOBJ oldFont = SelectObject(memDc, titleFont ? titleFont : GetStockObject(DEFAULT_GUI_FONT));

    // Title & subtitle
    SetTextColor(memDc, RGB(110, 231, 255));
    const wchar_t* title = L"MODERN RENDERER";
    TextOutW(memDc, cardX + 24, cardY + 22, title, static_cast<int>(wcslen(title)));

    SelectObject(memDc, bodyFont ? bodyFont : GetStockObject(DEFAULT_GUI_FONT));
    SetTextColor(memDc, RGB(148, 163, 184));
    const wchar_t* subtitle = L"DirectX 12 Agility SDK 1.620.1  |  Shader Model 6.9";
    TextOutW(memDc, cardX + 24, cardY + 50, subtitle, static_cast<int>(wcslen(subtitle)));

    // Stage text
    SetTextColor(memDc, RGB(241, 245, 249));
    const std::wstring wideStage = Utf8ToWide(m_stage);
    TextOutW(memDc, cardX + 24, cardY + 86, wideStage.c_str(), static_cast<int>(wideStage.size()));

    // Progress bar
    const int barX = cardX + 24;
    const int barY = cardY + 116;
    const int barW = cardW - 48;
    const int barH = 18;
    const RECT barBg{ barX, barY, barX + barW, barY + barH };
    HBRUSH barBgBrush = CreateSolidBrush(RGB(30, 41, 59));
    FillRect(memDc, &barBg, barBgBrush);
    DeleteObject(barBgBrush);

    const int fillW = static_cast<int>(static_cast<float>(barW) * m_progress);
    if (fillW > 0) {
        const RECT barFill{ barX, barY, barX + fillW, barY + barH };
        HBRUSH fillBrush = CreateSolidBrush(RGB(56, 189, 248));
        FillRect(memDc, &barFill, fillBrush);
        DeleteObject(fillBrush);
    }

    HBRUSH barBorder = CreateSolidBrush(RGB(71, 85, 105));
    FrameRect(memDc, &barBg, barBorder);
    DeleteObject(barBorder);

    // Elapsed time + percentage
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    const double elapsedSec = (m_freq.QuadPart > 0)
        ? static_cast<double>(now.QuadPart - m_startCounter.QuadPart) / static_cast<double>(m_freq.QuadPart)
        : 0.0;

    char footerBuf[128];
    std::snprintf(
        footerBuf,
        sizeof(footerBuf),
        "Progress: %d%%    |    Elapsed: %.2f s",
        static_cast<int>(m_progress * 100.0f + 0.5f),
        elapsedSec);
    const std::wstring wideFooter = Utf8ToWide(footerBuf);
    SetTextColor(memDc, RGB(148, 163, 184));
    TextOutW(memDc, cardX + 24, cardY + 146, wideFooter.c_str(), static_cast<int>(wideFooter.size()));

    BitBlt(hdc, 0, 0, w, h, memDc, 0, 0, SRCCOPY);

    SelectObject(memDc, oldFont);
    if (titleFont) {
        DeleteObject(titleFont);
    }
    if (bodyFont) {
        DeleteObject(bodyFont);
    }
    SelectObject(memDc, oldBmp);
    DeleteObject(bmp);
    DeleteDC(memDc);
    ReleaseDC(m_hwnd, hdc);
}
