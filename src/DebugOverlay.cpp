#include "DebugOverlay.hpp"

#include "Dx12Context.hpp"
#include "SceneConstants.hpp"

#include <d3dx12.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <vector>

namespace {

constexpr DXGI_FORMAT kOverlayFormat = DXGI_FORMAT_B8G8R8A8_UNORM;
constexpr float kScalePresets[] = { 0.75f, 0.90f, 1.00f, 1.15f, 1.30f, 1.50f };
constexpr float kMinScale = 0.75f;
constexpr float kMaxScale = 1.50f;
constexpr float kMinPanelAlpha = 0.35f;
constexpr float kMaxPanelAlpha = 1.00f;

struct Rgba {
    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;
    uint8_t a = 255;
};

constexpr Rgba MakeRgba(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255) noexcept {
    return Rgba{ r, g, b, a };
}

inline uint8_t MulDiv255(uint32_t a, uint32_t b) noexcept {
    const uint32_t t = a * b + 128u;
    return static_cast<uint8_t>((t + (t >> 8)) >> 8);
}

inline Rgba LerpRgba(Rgba c0, Rgba c1, float t) noexcept {
    const float u = std::clamp(t, 0.0f, 1.0f);
    const uint32_t t256 = static_cast<uint32_t>(u * 256.0f + 0.5f);
    const uint32_t inv = 256u - t256;
    return Rgba{
        static_cast<uint8_t>((c0.r * inv + c1.r * t256 + 128u) >> 8),
        static_cast<uint8_t>((c0.g * inv + c1.g * t256 + 128u) >> 8),
        static_cast<uint8_t>((c0.b * inv + c1.b * t256 + 128u) >> 8),
        static_cast<uint8_t>((c0.a * inv + c1.a * t256 + 128u) >> 8),
    };
}

// Fast integer premultiplied src-over blend onto B8G8R8A8 (little-endian: [B, G, R, A]).
inline uint32_t BlendPremulU32(uint32_t dst, uint32_t srcR, uint32_t srcG, uint32_t srcB, uint32_t srcA) noexcept {
    if (srcA == 0u) {
        return dst;
    }
    if (srcA >= 255u) {
        return (255u << 24) | (srcR << 16) | (srcG << 8) | srcB;
    }
    const uint32_t invA = 255u - srcA;
    const uint32_t dstA = (dst >> 24) & 0xFFu;
    const uint32_t dstR = (dst >> 16) & 0xFFu;
    const uint32_t dstG = (dst >> 8) & 0xFFu;
    const uint32_t dstB = dst & 0xFFu;

    const uint32_t outA = srcA + MulDiv255(dstA, invA);
    const uint32_t outR = MulDiv255(srcR, srcA) + MulDiv255(dstR, invA);
    const uint32_t outG = MulDiv255(srcG, srcA) + MulDiv255(dstG, invA);
    const uint32_t outB = MulDiv255(srcB, srcA) + MulDiv255(dstB, invA);
    return (std::min(outA, 255u) << 24) |
           (std::min(outR, 255u) << 16) |
           (std::min(outG, 255u) << 8) |
           std::min(outB, 255u);
}

constexpr float SmoothStep(float edge0, float edge1, float x) noexcept {
    const float denom = (edge1 - edge0);
    if (denom == 0.0f) {
        return x >= edge1 ? 1.0f : 0.0f;
    }
    const float t = std::clamp((x - edge0) / denom, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Signed distance to a rounded box centered at (0,0) with half-extents (hx, hy).
float SdRoundedBox(float px, float py, float hx, float hy, float radius) noexcept {
    const float qx = std::abs(px) - hx + radius;
    const float qy = std::abs(py) - hy + radius;
    const float ox = std::max(qx, 0.0f);
    const float oy = std::max(qy, 0.0f);
    return std::sqrt(ox * ox + oy * oy) + std::min(std::max(qx, qy), 0.0f) - radius;
}

// Premultiplied src-over blend onto a B8G8R8A8 canvas (little-endian: [B, G, R, A]).
inline void BlendPixelPremul(
    uint32_t* dib,
    uint32_t stridePx,
    int32_t x,
    int32_t y,
    float srcR,
    float srcG,
    float srcB,
    float srcA) noexcept {
    if (x < 0 || y < 0 || x >= static_cast<int32_t>(DebugOverlay::kWidth) ||
        y >= static_cast<int32_t>(DebugOverlay::kHeight)) {
        return;
    }
    const int32_t a = static_cast<int32_t>(srcA * 255.0f + 0.5f);
    if (a <= 0) {
        return;
    }
    const uint32_t sr = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(srcR * 255.0f + 0.5f), 0, 255));
    const uint32_t sg = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(srcG * 255.0f + 0.5f), 0, 255));
    const uint32_t sb = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(srcB * 255.0f + 0.5f), 0, 255));
    const uint32_t sa = static_cast<uint32_t>(std::min(a, 255));
    const size_t idx = static_cast<size_t>(y) * stridePx + static_cast<size_t>(x);
    dib[idx] = BlendPremulU32(dib[idx], sr, sg, sb, sa);
}

void DrawRoundedRect(
    uint32_t* dib,
    uint32_t stridePx,
    int32_t x,
    int32_t y,
    int32_t w,
    int32_t h,
    float radius,
    Rgba topFill,
    Rgba bottomFill,
    Rgba borderCol = MakeRgba(0, 0, 0, 0),
    float borderThickness = 0.0f) noexcept {
    if (w <= 0 || h <= 0) {
        return;
    }
    const float r = std::clamp(radius, 0.0f, 0.5f * static_cast<float>(std::min(w, h)));
    const float hx = 0.5f * static_cast<float>(w);
    const float hy = 0.5f * static_cast<float>(h);
    const float cx = static_cast<float>(x) + hx;
    const float cy = static_cast<float>(y) + hy;
    const float invH = (h > 1) ? (1.0f / static_cast<float>(h - 1)) : 0.0f;

    const int32_t minX = std::max(0, x - 1);
    const int32_t minY = std::max(0, y - 1);
    const int32_t maxX = std::min(static_cast<int32_t>(DebugOverlay::kWidth), x + w + 1);
    const int32_t maxY = std::min(static_cast<int32_t>(DebugOverlay::kHeight), y + h + 1);

    const float br = static_cast<float>(borderCol.r) * (1.0f / 255.0f);
    const float bg = static_cast<float>(borderCol.g) * (1.0f / 255.0f);
    const float bb = static_cast<float>(borderCol.b) * (1.0f / 255.0f);
    const float ba = static_cast<float>(borderCol.a) * (1.0f / 255.0f);

    const int32_t pad = static_cast<int32_t>(std::ceil(borderThickness + 1.0f));
    const int32_t rPad = static_cast<int32_t>(std::ceil(r + 1.0f));
    const int32_t innerTop = y + pad;
    const int32_t innerBot = y + h - pad;
    const int32_t innerLeft = x + pad;
    const int32_t innerRight = x + w - pad;
    const int32_t straightTop = y + rPad;
    const int32_t straightBot = y + h - rPad;

    for (int32_t py = minY; py < maxY; ++py) {
        const float ty = std::clamp(static_cast<float>(py - y) * invH, 0.0f, 1.0f);
        const Rgba fc = LerpRgba(topFill, bottomFill, ty);
        const uint32_t rowOffset = static_cast<uint32_t>(py) * stridePx;

        // Fast integer span path for interior pixels away from corners and border
        if (py >= innerTop && py < innerBot && py >= straightTop && py < straightBot && innerRight > innerLeft) {
            const int32_t spanL = std::max(minX, innerLeft);
            const int32_t spanR = std::min(maxX, innerRight);
            if (fc.a > 0u) {
                for (int32_t px = spanL; px < spanR; ++px) {
                    dib[rowOffset + static_cast<uint32_t>(px)] =
                        BlendPremulU32(dib[rowOffset + static_cast<uint32_t>(px)], fc.r, fc.g, fc.b, fc.a);
                }
            }
            const float fr = static_cast<float>(fc.r) * (1.0f / 255.0f);
            const float fg = static_cast<float>(fc.g) * (1.0f / 255.0f);
            const float fb = static_cast<float>(fc.b) * (1.0f / 255.0f);
            const float fa = static_cast<float>(fc.a) * (1.0f / 255.0f);
            for (int32_t px = minX; px < spanL; ++px) {
                const float dist = SdRoundedBox(
                    (static_cast<float>(px) + 0.5f) - cx,
                    (static_cast<float>(py) + 0.5f) - cy,
                    hx, hy, r);
                const float fillCov = 1.0f - SmoothStep(-0.6f, 0.6f, dist);
                if (fillCov <= 0.001f) continue;
                if (fa > 0.001f) BlendPixelPremul(dib, stridePx, px, py, fr, fg, fb, fa * fillCov);
                if (borderThickness > 0.0f && ba > 0.001f) {
                    const float innerCov = 1.0f - SmoothStep(-0.6f, 0.6f, dist + borderThickness);
                    const float borderCov = std::clamp(fillCov - innerCov, 0.0f, 1.0f);
                    if (borderCov > 0.001f) BlendPixelPremul(dib, stridePx, px, py, br, bg, bb, ba * borderCov);
                }
            }
            for (int32_t px = spanR; px < maxX; ++px) {
                const float dist = SdRoundedBox(
                    (static_cast<float>(px) + 0.5f) - cx,
                    (static_cast<float>(py) + 0.5f) - cy,
                    hx, hy, r);
                const float fillCov = 1.0f - SmoothStep(-0.6f, 0.6f, dist);
                if (fillCov <= 0.001f) continue;
                if (fa > 0.001f) BlendPixelPremul(dib, stridePx, px, py, fr, fg, fb, fa * fillCov);
                if (borderThickness > 0.0f && ba > 0.001f) {
                    const float innerCov = 1.0f - SmoothStep(-0.6f, 0.6f, dist + borderThickness);
                    const float borderCov = std::clamp(fillCov - innerCov, 0.0f, 1.0f);
                    if (borderCov > 0.001f) BlendPixelPremul(dib, stridePx, px, py, br, bg, bb, ba * borderCov);
                }
            }
            continue;
        }

        const float fr = static_cast<float>(fc.r) * (1.0f / 255.0f);
        const float fg = static_cast<float>(fc.g) * (1.0f / 255.0f);
        const float fb = static_cast<float>(fc.b) * (1.0f / 255.0f);
        const float fa = static_cast<float>(fc.a) * (1.0f / 255.0f);

        for (int32_t px = minX; px < maxX; ++px) {
            const float dist = SdRoundedBox(
                (static_cast<float>(px) + 0.5f) - cx,
                (static_cast<float>(py) + 0.5f) - cy,
                hx,
                hy,
                r);
            const float fillCov = 1.0f - SmoothStep(-0.6f, 0.6f, dist);
            if (fillCov <= 0.001f) {
                continue;
            }
            if (fa > 0.001f) {
                BlendPixelPremul(dib, stridePx, px, py, fr, fg, fb, fa * fillCov);
            }
            if (borderThickness > 0.0f && ba > 0.001f) {
                const float innerCov = 1.0f - SmoothStep(-0.6f, 0.6f, dist + borderThickness);
                const float borderCov = std::clamp(fillCov - innerCov, 0.0f, 1.0f);
                if (borderCov > 0.001f) {
                    BlendPixelPremul(dib, stridePx, px, py, br, bg, bb, ba * borderCov);
                }
            }
        }
    }
}

void DrawDropShadow(
    uint32_t* dib,
    uint32_t stridePx,
    int32_t x,
    int32_t y,
    int32_t w,
    int32_t h,
    float radius,
    float spread,
    int32_t offsetY,
    uint8_t maxAlpha) noexcept {
    if (w <= 0 || h <= 0 || maxAlpha == 0) {
        return;
    }
    const float r = std::clamp(radius, 0.0f, 0.5f * static_cast<float>(std::min(w, h)));
    const float hx = 0.5f * static_cast<float>(w);
    const float hy = 0.5f * static_cast<float>(h);
    const float cx = static_cast<float>(x) + hx;
    const float cy = static_cast<float>(y + offsetY) + hy;
    const int32_t pad = static_cast<int32_t>(std::ceil(spread));

    const int32_t minX = std::max(0, x - pad);
    const int32_t minY = std::max(0, y + offsetY - pad);
    const int32_t maxX = std::min(static_cast<int32_t>(DebugOverlay::kWidth), x + w + pad);
    const int32_t maxY = std::min(static_cast<int32_t>(DebugOverlay::kHeight), y + offsetY + h + pad);
    const float alphaScale = static_cast<float>(maxAlpha) * (1.0f / 255.0f);

    for (int32_t py = minY; py < maxY; ++py) {
        for (int32_t px = minX; px < maxX; ++px) {
            const float dist = SdRoundedBox(
                (static_cast<float>(px) + 0.5f) - cx,
                (static_cast<float>(py) + 0.5f) - cy,
                hx,
                hy,
                r);
            if (dist <= 0.0f) {
                continue;
            }
            const float falloff = 1.0f - SmoothStep(0.0f, spread, dist);
            const float a = falloff * falloff * alphaScale;
            if (a > 0.002f) {
                BlendPixelPremul(dib, stridePx, px, py, 0.0f, 0.0f, 0.0f, a);
            }
        }
    }
}

void DrawGlassCard(
    uint32_t* dib,
    uint32_t stridePx,
    int32_t x,
    int32_t y,
    int32_t w,
    int32_t h,
    float radius = 10.0f) noexcept {
    // Soft ambient shadow
    DrawDropShadow(dib, stridePx, x, y, w, h, radius, 9.0f, 3, 95);
    // Translucent dark-slate glass fill with subtle crisp border
    DrawRoundedRect(
        dib, stridePx, x, y, w, h, radius,
        MakeRgba(17, 24, 39, 212),
        MakeRgba(10, 15, 26, 224),
        MakeRgba(148, 163, 184, 52),
        1.0f);
    // Subtle top-edge specular glass highlight
    const int32_t inset = static_cast<int32_t>(std::ceil(radius * 0.65f));
    const int32_t startX = std::max(0, x + inset);
    const int32_t endX = std::min(static_cast<int32_t>(DebugOverlay::kWidth), x + w - inset);
    const int32_t topY = y + 1;
    if (topY >= 0 && topY < static_cast<int32_t>(DebugOverlay::kHeight)) {
        for (int32_t px = startX; px < endX; ++px) {
            const float t = (endX > startX + 1)
                ? static_cast<float>(px - startX) / static_cast<float>(endX - startX - 1)
                : 0.5f;
            const float bell = std::sin(t * 3.14159265f);
            BlendPixelPremul(dib, stridePx, px, topY, 0.90f, 0.95f, 1.0f, 0.14f * bell);
        }
    }
}

void DrawHorizontalGradientAccent(
    uint32_t* dib,
    uint32_t stridePx,
    int32_t x,
    int32_t y,
    int32_t w,
    int32_t h,
    Rgba leftCol,
    Rgba rightCol,
    float radius) noexcept {
    if (w <= 0 || h <= 0) {
        return;
    }
    const float r = std::clamp(radius, 0.0f, 0.5f * static_cast<float>(std::min(w, h)));
    const float hx = 0.5f * static_cast<float>(w);
    const float hy = 0.5f * static_cast<float>(h);
    const float cx = static_cast<float>(x) + hx;
    const float cy = static_cast<float>(y) + hy;
    const float invW = (w > 1) ? (1.0f / static_cast<float>(w - 1)) : 0.0f;

    const int32_t minX = std::max(0, x - 1);
    const int32_t minY = std::max(0, y - 1);
    const int32_t maxX = std::min(static_cast<int32_t>(DebugOverlay::kWidth), x + w + 1);
    const int32_t maxY = std::min(static_cast<int32_t>(DebugOverlay::kHeight), y + h + 1);

    for (int32_t py = minY; py < maxY; ++py) {
        for (int32_t px = minX; px < maxX; ++px) {
            const float dist = SdRoundedBox(
                (static_cast<float>(px) + 0.5f) - cx,
                (static_cast<float>(py) + 0.5f) - cy,
                hx,
                hy,
                r);
            const float cov = 1.0f - SmoothStep(-0.6f, 0.6f, dist);
            if (cov <= 0.001f) {
                continue;
            }
            const float tx = std::clamp(static_cast<float>(px - x) * invW, 0.0f, 1.0f);
            const Rgba c = LerpRgba(leftCol, rightCol, tx);
            BlendPixelPremul(
                dib, stridePx, px, py,
                static_cast<float>(c.r) * (1.0f / 255.0f),
                static_cast<float>(c.g) * (1.0f / 255.0f),
                static_cast<float>(c.b) * (1.0f / 255.0f),
                static_cast<float>(c.a) * (1.0f / 255.0f) * cov);
        }
    }
}

void DrawCircleDot(
    uint32_t* dib,
    uint32_t stridePx,
    float cx,
    float cy,
    float radius,
    Rgba color) noexcept {
    const int32_t minX = std::max(0, static_cast<int32_t>(std::floor(cx - radius - 1.5f)));
    const int32_t minY = std::max(0, static_cast<int32_t>(std::floor(cy - radius - 1.5f)));
    const int32_t maxX = std::min(static_cast<int32_t>(DebugOverlay::kWidth), static_cast<int32_t>(std::ceil(cx + radius + 1.5f)));
    const int32_t maxY = std::min(static_cast<int32_t>(DebugOverlay::kHeight), static_cast<int32_t>(std::ceil(cy + radius + 1.5f)));

    const float cr = static_cast<float>(color.r) * (1.0f / 255.0f);
    const float cg = static_cast<float>(color.g) * (1.0f / 255.0f);
    const float cb = static_cast<float>(color.b) * (1.0f / 255.0f);
    const float ca = static_cast<float>(color.a) * (1.0f / 255.0f);

    for (int32_t py = minY; py < maxY; ++py) {
        for (int32_t px = minX; px < maxX; ++px) {
            const float dx = (static_cast<float>(px) + 0.5f) - cx;
            const float dy = (static_cast<float>(py) + 0.5f) - cy;
            const float dist = std::sqrt(dx * dx + dy * dy) - radius;
            const float cov = 1.0f - SmoothStep(-0.6f, 0.6f, dist);
            if (cov > 0.001f) {
                BlendPixelPremul(dib, stridePx, px, py, cr, cg, cb, ca * cov);
            }
        }
    }
}

void DrawHairline(
    uint32_t* dib,
    uint32_t stridePx,
    int32_t x,
    int32_t y,
    int32_t w,
    Rgba color) noexcept {
    if (y < 0 || y >= static_cast<int32_t>(DebugOverlay::kHeight) || w <= 0) {
        return;
    }
    const int32_t startX = std::max(0, x);
    const int32_t endX = std::min(static_cast<int32_t>(DebugOverlay::kWidth), x + w);
    const float cr = static_cast<float>(color.r) * (1.0f / 255.0f);
    const float cg = static_cast<float>(color.g) * (1.0f / 255.0f);
    const float cb = static_cast<float>(color.b) * (1.0f / 255.0f);
    const float ca = static_cast<float>(color.a) * (1.0f / 255.0f);
    for (int32_t px = startX; px < endX; ++px) {
        BlendPixelPremul(dib, stridePx, px, y, cr, cg, cb, ca);
    }
}

void DrawProgressBar(
    uint32_t* dib,
    uint32_t stridePx,
    int32_t x,
    int32_t y,
    int32_t w,
    int32_t h,
    float fraction,
    Rgba leftCol,
    Rgba rightCol) noexcept {
    const float r = 0.5f * static_cast<float>(h);
    DrawRoundedRect(
        dib, stridePx, x, y, w, h, r,
        MakeRgba(30, 41, 59, 195),
        MakeRgba(22, 31, 46, 210),
        MakeRgba(100, 116, 139, 45),
        1.0f);
    const float f = std::clamp(fraction, 0.0f, 1.0f);
    const int32_t fillW = static_cast<int32_t>(std::lround(static_cast<float>(w) * f));
    if (fillW >= 2) {
        DrawHorizontalGradientAccent(dib, stridePx, x, y, fillW, h, leftCol, rightCol, r);
    }
}

void FormatCountCompact(uint64_t value, char* outBuf, size_t outSize) {
    if (value >= 1'000'000ull) {
        std::snprintf(outBuf, outSize, "%.2fM", static_cast<double>(value) / 1'000'000.0);
    } else if (value >= 1'000ull) {
        std::snprintf(outBuf, outSize, "%.1fk", static_cast<double>(value) / 1'000.0);
    } else {
        std::snprintf(outBuf, outSize, "%llu", static_cast<unsigned long long>(value));
    }
}

std::filesystem::path GetExecutableDir() {
    std::wstring pathBuffer(MAX_PATH, L'\0');
    for (;;) {
        const DWORD length = GetModuleFileNameW(nullptr, pathBuffer.data(), static_cast<DWORD>(pathBuffer.size()));
        if (length == 0) {
            return {};
        }
        if (length < pathBuffer.size() - 1) {
            pathBuffer.resize(length);
            return std::filesystem::path(pathBuffer).parent_path();
        }
        pathBuffer.resize(pathBuffer.size() * 2);
    }
}

bool ReadShaderBytecode(const std::filesystem::path& filePath, std::vector<uint8_t>& outBytes) {
    std::ifstream file(filePath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::fprintf(stderr, "[DX12 ERROR] Failed to open shader binary: %s\n", filePath.string().c_str());
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size <= 0) {
        std::fprintf(stderr, "[DX12 ERROR] Shader binary is empty or unreadable: %s\n", filePath.string().c_str());
        return false;
    }
    outBytes.resize(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(outBytes.data()), size)) {
        std::fprintf(stderr, "[DX12 ERROR] Failed to read shader binary: %s\n", filePath.string().c_str());
        return false;
    }
    return true;
}

int Utf8ToWideStack(const char* input, wchar_t* outBuf, size_t outCap) noexcept {
    if (!input || input[0] == '\0' || outCap == 0) {
        if (outCap > 0) {
            outBuf[0] = L'\0';
        }
        return 0;
    }
    const int len = MultiByteToWideChar(
        CP_UTF8, 0, input, -1, outBuf, static_cast<int>(outCap));
    if (len > 1) {
        return len - 1;
    }
    size_t i = 0;
    while (input[i] != '\0' && i + 1 < outCap) {
        outBuf[i] = static_cast<wchar_t>(static_cast<unsigned char>(input[i]));
        ++i;
    }
    outBuf[i] = L'\0';
    return static_cast<int>(i);
}

inline void HashBytes(uint64_t& h, const void* data, size_t size) noexcept {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= 1099511628211ull;
    }
}

inline void HashString(uint64_t& h, const std::string& s) noexcept {
    const uint32_t len = static_cast<uint32_t>(s.size());
    HashBytes(h, &len, sizeof(len));
    if (len > 0) {
        HashBytes(h, s.data(), s.size());
    }
}

template <typename T>
inline void HashValue(uint64_t& h, const T& v) noexcept {
    HashBytes(h, &v, sizeof(T));
}

struct PendingTextSpan {
    int32_t x = 0;
    int32_t y = 0;
    int32_t w = 0;
    int32_t h = 0;
    Rgba color{};
};

// Shared layout constants inside 960 x 560 canvas
namespace HudLayout {
constexpr int32_t kMarginX = 10;
constexpr int32_t kHudW = static_cast<int32_t>(DebugOverlay::kWidth) - kMarginX * 2; // 940px
constexpr int32_t kCardGap = 10;
constexpr int32_t kPadX = 14;
constexpr int32_t kBtnH = 24;
constexpr int32_t kBtnGap = 6;
constexpr int32_t kHeaderY = 8;
constexpr int32_t kHeaderH = 48;

// Minimal mode: sleek corner pill
constexpr int32_t kMinCardW = 500;
constexpr int32_t kMinCardH = 38;
constexpr uint32_t kMinPanelW = static_cast<uint32_t>(kMarginX + kMinCardW + 14); // 524
constexpr uint32_t kMinPanelH = static_cast<uint32_t>(kHeaderY + kMinCardH + 10); // 56

// Compact mode: slim header + compact 2-row controls strip
constexpr int32_t kCmpHeaderH = 42;
constexpr int32_t kCmpCtrlY = kHeaderY + kCmpHeaderH + 8; // 58
constexpr int32_t kCmpCtrlH = 74;
constexpr uint32_t kCmpPanelW = DebugOverlay::kWidth; // 960
constexpr uint32_t kCmpPanelH = static_cast<uint32_t>(kCmpCtrlY + kCmpCtrlH + 10); // 142

// Full mode: multi-card dashboard + 5-row controls + hint pill
constexpr int32_t kMidY = kHeaderY + kHeaderH + kCardGap; // 66
constexpr int32_t kLeftW = 508;
constexpr int32_t kRightW = kHudW - kLeftW - kCardGap; // 422px
constexpr int32_t kRightX = kMarginX + kLeftW + kCardGap;
constexpr int32_t kMidH = 279;
constexpr int32_t kSparkH = 38;
constexpr int32_t kSparkY = kMidY + 11 + 17 + 8; // 102
constexpr int32_t kCtrlY = kMidY + kMidH + kCardGap; // 355
constexpr int32_t kCtrlH = 286;
constexpr int32_t kHintY = kCtrlY + kCtrlH + 8; // 649
constexpr int32_t kHintH = 26;
constexpr uint32_t kFullPanelH = static_cast<uint32_t>(kHintY + kHintH + 10); // 685
constexpr uint32_t kStridePx = DebugOverlay::kRowPitch / DebugOverlay::kBytesPerPixel;
} // namespace HudLayout

void DrawSparklineBarsOnly(
    uint32_t* dib,
    uint32_t stridePx,
    int32_t x,
    int32_t y,
    int32_t w,
    int32_t h,
    const float* history,
    uint32_t historySize,
    uint32_t historyIndex,
    uint32_t historyCount) noexcept {
    const float scaleMs = 33.33f; // 30 FPS ceiling
    if (historyCount == 0 || historySize == 0) {
        return;
    }

    const uint32_t padX = 4;
    const int32_t innerW = w - static_cast<int32_t>(padX * 2);
    const int32_t innerH = h - 4;
    if (innerW <= 0 || innerH <= 0) {
        return;
    }

    const float slotW = static_cast<float>(innerW) / static_cast<float>(historySize);
    const uint32_t startOffset = historySize - historyCount;
    for (uint32_t i = 0; i < historyCount; ++i) {
        const uint32_t ringIdx = (historyIndex + historySize - historyCount + i) % historySize;
        const float ms = std::max(0.0f, history[ringIdx]);
        const float norm = std::clamp(ms / scaleMs, 0.04f, 1.0f);
        const int32_t barH = std::max(2, static_cast<int32_t>(norm * static_cast<float>(innerH) + 0.5f));
        const int32_t bx = x + static_cast<int32_t>(padX) + static_cast<int32_t>(std::floor(static_cast<float>(startOffset + i) * slotW));
        const int32_t bw = std::max(1, static_cast<int32_t>(std::ceil(slotW)) - 1);
        const int32_t by = y + h - 2 - barH;
        const int32_t barMaxX = std::min(x + w - 2, bx + bw);

        Rgba barCol = MakeRgba(52, 211, 153, 215); // emerald (< 16.7ms)
        if (ms > 33.33f) {
            barCol = MakeRgba(248, 113, 113, 225); // rose (> 33.3ms)
        } else if (ms > 16.67f) {
            barCol = MakeRgba(251, 191, 36, 220); // amber (16.7..33.3ms)
        }

        const float invBarH = 1.0f / static_cast<float>(std::max(1, barH));
        for (int32_t py = by; py < y + h - 2; ++py) {
            const float vFade = 0.72f + 0.28f * (static_cast<float>(y + h - 2 - py) * invBarH);
            const uint32_t a = static_cast<uint32_t>(std::clamp(barCol.a * vFade + 0.5f, 0.0f, 255.0f));
            const uint32_t rowOffset = static_cast<uint32_t>(py) * stridePx;
            for (int32_t px = bx; px < barMaxX; ++px) {
                dib[rowOffset + static_cast<uint32_t>(px)] =
                    BlendPremulU32(dib[rowOffset + static_cast<uint32_t>(px)], barCol.r, barCol.g, barCol.b, a);
            }
        }
    }
}

} // namespace

DebugOverlay::~DebugOverlay() {
    ReleaseGdiObjects();
}

void DebugOverlay::ReleaseGdiObjects() noexcept {
    if (m_textDc) {
        if (m_oldFont) {
            SelectObject(m_textDc, m_oldFont);
            m_oldFont = nullptr;
        }
        if (m_oldTextDib) {
            SelectObject(m_textDc, m_oldTextDib);
            m_oldTextDib = nullptr;
        }
        DeleteDC(m_textDc);
        m_textDc = nullptr;
    }
    if (m_textDib) {
        DeleteObject(m_textDib);
        m_textDib = nullptr;
        m_textBits = nullptr;
    }
    if (m_dc) {
        if (m_oldDib) {
            SelectObject(m_dc, m_oldDib);
            m_oldDib = nullptr;
        }
        DeleteDC(m_dc);
        m_dc = nullptr;
    }
    if (m_dib) {
        DeleteObject(m_dib);
        m_dib = nullptr;
        m_dibBits = nullptr;
    }
    auto deleteFont = [](HFONT& f) noexcept {
        if (f) {
            DeleteObject(f);
            f = nullptr;
        }
    };
    deleteFont(m_font);
    deleteFont(m_boldFont);
    deleteFont(m_titleFont);
    deleteFont(m_uiFont);
    deleteFont(m_uiBoldFont);
    deleteFont(m_smallFont);
}

bool DebugOverlay::Initialize(Dx12Context& dx12) {
    static_assert(kUploadBufferCount == Dx12Context::kBackBufferCount,
        "DebugOverlay upload buffers must match swapchain back buffer count.");

    if (m_initialized) {
        return true;
    }
    if (!dx12.GetDevice() || !dx12.GetAllocator()) {
        return false;
    }

    BITMAPINFO bmi{};
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = static_cast<LONG>(kWidth);
    bmi.bmiHeader.biHeight = -static_cast<LONG>(kHeight); // top-down
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;

    m_dc = CreateCompatibleDC(nullptr);
    if (!m_dc) {
        std::fprintf(stderr, "[DX12 ERROR] CreateCompatibleDC(DebugOverlay) failed.\n");
        return false;
    }
    m_dib = CreateDIBSection(m_dc, &bmi, DIB_RGB_COLORS, &m_dibBits, nullptr, 0);
    if (!m_dib || !m_dibBits) {
        std::fprintf(stderr, "[DX12 ERROR] CreateDIBSection(DebugOverlay) failed.\n");
        Shutdown(dx12);
        return false;
    }
    m_oldDib = SelectObject(m_dc, m_dib);

    m_textDc = CreateCompatibleDC(nullptr);
    if (!m_textDc) {
        std::fprintf(stderr, "[DX12 ERROR] CreateCompatibleDC(DebugOverlayText) failed.\n");
        Shutdown(dx12);
        return false;
    }
    m_textDib = CreateDIBSection(m_textDc, &bmi, DIB_RGB_COLORS, &m_textBits, nullptr, 0);
    if (!m_textDib || !m_textBits) {
        std::fprintf(stderr, "[DX12 ERROR] CreateDIBSection(DebugOverlayText) failed.\n");
        Shutdown(dx12);
        return false;
    }
    m_oldTextDib = SelectObject(m_textDc, m_textDib);

    // Monospace Consolas for numeric telemetry + Segoe UI for crisp headings/buttons/labels
    m_font = CreateFontW(
        -13, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        ANTIALIASED_QUALITY, FIXED_PITCH | FF_MODERN, L"Consolas");
    m_boldFont = CreateFontW(
        -13, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        ANTIALIASED_QUALITY, FIXED_PITCH | FF_MODERN, L"Consolas");
    m_titleFont = CreateFontW(
        -15, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        ANTIALIASED_QUALITY, VARIABLE_PITCH | FF_SWISS, L"Segoe UI");
    m_uiFont = CreateFontW(
        -13, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        ANTIALIASED_QUALITY, VARIABLE_PITCH | FF_SWISS, L"Segoe UI");
    m_uiBoldFont = CreateFontW(
        -12, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        ANTIALIASED_QUALITY, VARIABLE_PITCH | FF_SWISS, L"Segoe UI");
    m_smallFont = CreateFontW(
        -11, 0, 0, 0, FW_SEMIBOLD, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        ANTIALIASED_QUALITY, VARIABLE_PITCH | FF_SWISS, L"Segoe UI");

    if (!m_font) {
        m_font = static_cast<HFONT>(GetStockObject(ANSI_FIXED_FONT));
    }
    if (!m_font) {
        std::fprintf(stderr, "[DX12 ERROR] Failed to create DebugOverlay font.\n");
        Shutdown(dx12);
        return false;
    }

    m_oldFont = SelectObject(m_textDc, m_font);
    SetBkMode(m_textDc, OPAQUE);
    SetBkColor(m_textDc, RGB(0, 0, 0));
    SetTextColor(m_textDc, RGB(255, 255, 255));

    TEXTMETRICW textMetrics{};
    if (GetTextMetricsW(m_textDc, &textMetrics)) {
        m_lineHeight = std::max(1, static_cast<int>(textMetrics.tmHeight + textMetrics.tmExternalLeading));
    }

    if (!CreateResources(dx12) || !CreatePipeline(dx12)) {
        Shutdown(dx12);
        return false;
    }

    std::memset(m_frameTimeHistory, 0, sizeof(m_frameTimeHistory));
    m_historyIndex = 0;
    m_historyCount = 0;

    m_initialized = true;
    return true;
}

void DebugOverlay::Shutdown(Dx12Context& dx12) {
    if (m_srvIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_srvIndex);
        m_srvIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    for (uint32_t i = 0; i < kUploadBufferCount; ++i) {
        if (m_uploadAllocations[i] && m_uploadMapped[i]) {
            m_uploadAllocations[i]->GetResource()->Unmap(0, nullptr);
            m_uploadMapped[i] = nullptr;
        }
        m_uploadAllocations[i].Reset();
    }
    m_textureAllocation.Reset();
    m_pipelineState.Reset();
    m_layout = D3D12_BARRIER_LAYOUT_UNDEFINED;

    ReleaseGdiObjects();

    m_buttons.clear();
    m_hoveredButton = OverlayButtonId::None;
    m_staticBg.clear();
    m_staticBgDirty = true;
    m_lastRedrawTickMs = 0;
    m_overlayVersion = 0;
    m_uploadedVersion = 0;
    m_lastControlHash = 0;
    m_hasRenderedOnce = false;
    m_initialized = false;
}

bool DebugOverlay::CreateResources(Dx12Context& dx12) {
    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();

    const D3D12_RESOURCE_DESC1 textureDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        .Alignment = 0,
        .Width = kWidth,
        .Height = kHeight,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = kOverlayFormat,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };
    const D3D12MA::ALLOCATION_DESC defaultAllocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_DEFAULT,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    HRESULT hr = allocator->CreateResource3(
        &defaultAllocDesc,
        &textureDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &m_textureAllocation,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreateResource3(DebugOverlayTexture) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        return false;
    }
    m_textureAllocation->SetName(L"DebugOverlayTexture");
    m_textureAllocation->GetResource()->SetName(L"DebugOverlayTexture");

    m_srvIndex = dx12.AllocateBindlessSlot();
    if (m_srvIndex == Dx12Context::kInvalidDescriptorIndex) {
        std::fprintf(stderr, "[DX12 ERROR] Bindless descriptor heap exhausted for DebugOverlay SRV.\n");
        return false;
    }
    const D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{
        .Format = kOverlayFormat,
        .ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D,
        .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        .Texture2D = {
            .MostDetailedMip = 0,
            .MipLevels = 1,
            .PlaneSlice = 0,
            .ResourceMinLODClamp = 0.0f,
        },
    };
    device->CreateShaderResourceView(
        m_textureAllocation->GetResource(),
        &srvDesc,
        dx12.GetBindlessCpuHandle(m_srvIndex));

    const D3D12_RESOURCE_DESC1 uploadDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = static_cast<uint64_t>(kRowPitch) * kHeight,
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };
    const D3D12MA::ALLOCATION_DESC uploadAllocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_UPLOAD,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    for (uint32_t i = 0; i < kUploadBufferCount; ++i) {
        hr = allocator->CreateResource3(
            &uploadAllocDesc,
            &uploadDesc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            nullptr,
            0,
            nullptr,
            &m_uploadAllocations[i],
            IID_NULL,
            nullptr);
        if (FAILED(hr)) {
            std::fprintf(stderr, "[DX12 ERROR] CreateResource3(DebugOverlayUpload_%u) failed (0x%08lX)\n", i, static_cast<unsigned long>(hr));
            return false;
        }
        wchar_t name[64];
        swprintf_s(name, L"DebugOverlayUpload_%u", i);
        m_uploadAllocations[i]->SetName(name);
        m_uploadAllocations[i]->GetResource()->SetName(name);

        const D3D12_RANGE readRange{ 0, 0 };
        hr = m_uploadAllocations[i]->GetResource()->Map(0, &readRange, reinterpret_cast<void**>(&m_uploadMapped[i]));
        if (FAILED(hr)) {
            std::fprintf(stderr, "[DX12 ERROR] Map(DebugOverlayUpload_%u) failed (0x%08lX)\n", i, static_cast<unsigned long>(hr));
            return false;
        }
    }

    m_layout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    return true;
}

bool DebugOverlay::CreatePipeline(Dx12Context& dx12) {
    const std::filesystem::path exeDir = GetExecutableDir();
    if (exeDir.empty()) {
        std::fprintf(stderr, "[DX12 ERROR] Failed to determine executable directory for DebugOverlay shader.\n");
        return false;
    }

    std::vector<uint8_t> csBytecode;
    if (!ReadShaderBytecode(exeDir / L"shaders" / L"debug_overlay.cs.dxil", csBytecode)) {
        return false;
    }

    struct alignas(void*) ComputePipelineStateStream {
        CD3DX12_PIPELINE_STATE_STREAM_ROOT_SIGNATURE pRootSignature;
        CD3DX12_PIPELINE_STATE_STREAM_CS CS;
    } psoStream{
        .pRootSignature = dx12.GetUniversalRootSignature(),
        .CS = D3D12_SHADER_BYTECODE{ csBytecode.data(), csBytecode.size() },
    };

    const D3D12_PIPELINE_STATE_STREAM_DESC streamDesc{
        .SizeInBytes = sizeof(psoStream),
        .pPipelineStateSubobjectStream = &psoStream,
    };

    const HRESULT hr = dx12.GetDevice()->CreatePipelineState(&streamDesc, IID_PPV_ARGS(&m_pipelineState));
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreatePipelineState(DebugOverlayComputePSO) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        return false;
    }
    m_pipelineState->SetName(L"DebugOverlayComputePSO");
    return true;
}

void DebugOverlay::SetDensity(HudDensity density) noexcept {
    if (m_density != density) {
        m_density = density;
        m_staticBgDirty = true;
    }
}

void DebugOverlay::CycleDensity() noexcept {
    switch (m_density) {
    case HudDensity::Minimal:
        SetDensity(HudDensity::Compact);
        break;
    case HudDensity::Compact:
        SetDensity(HudDensity::Full);
        break;
    case HudDensity::Full:
    default:
        SetDensity(HudDensity::Minimal);
        break;
    }
}

void DebugOverlay::SetScale(float scale) noexcept {
    m_scale = std::clamp(scale, kMinScale, kMaxScale);
}

void DebugOverlay::StepScale(int32_t delta) noexcept {
    constexpr int32_t kCount = static_cast<int32_t>(sizeof(kScalePresets) / sizeof(kScalePresets[0]));
    int32_t bestIdx = 0;
    float bestDiff = std::abs(m_scale - kScalePresets[0]);
    for (int32_t i = 1; i < kCount; ++i) {
        const float d = std::abs(m_scale - kScalePresets[i]);
        if (d < bestDiff) {
            bestDiff = d;
            bestIdx = i;
        }
    }
    const int32_t nextIdx = std::clamp(bestIdx + delta, 0, kCount - 1);
    m_scale = kScalePresets[nextIdx];
}

void DebugOverlay::SetPanelAlpha(float alpha) noexcept {
    m_panelAlpha = std::clamp(alpha, kMinPanelAlpha, kMaxPanelAlpha);
}

void DebugOverlay::StepPanelAlpha(float delta) noexcept {
    SetPanelAlpha(m_panelAlpha + delta);
}

OverlayButtonId DebugOverlay::HitTest(int32_t clientX, int32_t clientY) const noexcept {
    if (!m_enabled || !m_initialized) {
        return OverlayButtonId::None;
    }
    const int32_t dx = clientX - kOriginX;
    const int32_t dy = clientY - kOriginY;
    if (dx < 0 || dy < 0) {
        return OverlayButtonId::None;
    }
    const float invScale = 1.0f / std::max(0.1f, m_scale);
    const int32_t lx = static_cast<int32_t>(std::floor(static_cast<float>(dx) * invScale));
    const int32_t ly = static_cast<int32_t>(std::floor(static_cast<float>(dy) * invScale));
    for (const ButtonRect& btn : m_buttons) {
        if (lx >= btn.x && lx < btn.x + btn.w && ly >= btn.y && ly < btn.y + btn.h) {
            return btn.id;
        }
    }
    return OverlayButtonId::None;
}

uint64_t DebugOverlay::ComputeControlHash(const OverlayUiData& data) const noexcept {
    uint64_t h = 14695981039346656037ull;
    HashValue(h, m_hoveredButton);
    HashValue(h, m_density);
    HashValue(h, m_scale);
    HashValue(h, m_panelAlpha);
    HashValue(h, data.isEternaPoly);
    HashValue(h, data.width);
    HashValue(h, data.height);
    HashValue(h, data.vsyncEnabled);
    HashValue(h, data.cullingEnabled);
    HashValue(h, data.hzbEnabled);
    HashValue(h, data.swRasterEnabled);
    HashValue(h, data.swRasterSupported);
    HashValue(h, data.sunShadowsOn);
    HashValue(h, data.localShadowsOn);
    HashValue(h, data.localLightsEnabled);
    HashValue(h, data.flashlightEnabled);
    HashValue(h, data.taaEnabled);
    HashValue(h, data.taaSharpen);
    HashValue(h, data.taaFeedbackMin);
    HashValue(h, data.taaFeedbackMax);
    HashValue(h, data.taaVarianceGamma);
    HashValue(h, data.enableAo);
    HashValue(h, data.aoResShift);
    HashValue(h, data.aoRadius);
    HashValue(h, data.aoIntensity);
    HashValue(h, data.aoThickness);
    HashValue(h, data.enableContactShadows);
    HashValue(h, data.contactShadowDistance);
    HashValue(h, data.contactShadowThickness);
    HashValue(h, data.enableRestirGi);
    HashValue(h, data.enableRestirReflections);
    HashValue(h, data.restirResShift);
    HashValue(h, data.restirGiIntensity);
    HashValue(h, data.restirReflIntensity);
    HashValue(h, data.dxrPathActive);
    HashValue(h, data.autoExposureEnabled);
    HashValue(h, data.bloomEnabled);
    HashValue(h, data.errorThresholdPx);
    HashValue(h, data.exposureCompensationEv);
    HashValue(h, data.cameraAperture);
    HashValue(h, data.cameraShutterSpeed);
    HashValue(h, data.cameraIso);
    HashValue(h, data.autoExpMinEv100);
    HashValue(h, data.autoExpMaxEv100);
    HashString(h, data.viewModeName);
    HashString(h, data.tonemapOperatorName);
    HashString(h, data.sunShadowQualityName);
    HashString(h, data.localShadowQualityName);
    HashString(h, data.adapterName);
    return h;
}

void DebugOverlay::RebuildStaticBackground(const OverlayUiData& data) {
    using namespace HudLayout;
    const size_t totalPx = static_cast<size_t>(kStridePx) * kHeight;
    if (m_staticBg.size() != totalPx) {
        m_staticBg.resize(totalPx);
    }
    std::memset(m_staticBg.data(), 0, totalPx * sizeof(uint32_t));

    uint32_t* dib = m_staticBg.data();
    auto* textDib = static_cast<uint32_t*>(m_textBits);

    // Design tokens
    const Rgba kAccentLeft = data.isEternaPoly ? MakeRgba(56, 189, 248, 255) : MakeRgba(245, 158, 11, 255);
    const Rgba kAccentRight = data.isEternaPoly ? MakeRgba(129, 140, 248, 255) : MakeRgba(251, 146, 60, 255);
    constexpr Rgba kColTextPrimary = MakeRgba(241, 245, 249, 255);
    constexpr Rgba kColTextLabel = MakeRgba(148, 163, 184, 255);
    constexpr Rgba kColTextMuted = MakeRgba(100, 116, 139, 255);
    constexpr Rgba kColSection = MakeRgba(125, 211, 252, 235);
    constexpr Rgba kColSectionAlt = MakeRgba(253, 186, 116, 235);
    constexpr Rgba kColDivider = MakeRgba(148, 163, 184, 42);
    const Rgba secAccent = data.isEternaPoly ? kColSection : kColSectionAlt;

    auto resolveFont = [&](HFONT preferred) -> HFONT {
        return preferred ? preferred : m_font;
    };

    auto measureText = [&](HFONT font, const char* text) -> SIZE {
        wchar_t wbuf[256];
        const int wlen = Utf8ToWideStack(text, wbuf, 256);
        SelectObject(m_textDc, resolveFont(font));
        SIZE sz{};
        GetTextExtentPoint32W(m_textDc, wbuf, wlen, &sz);
        return sz;
    };

    auto drawStaticText = [&](int32_t x, int32_t y, Rgba color, HFONT font, const char* text) -> int32_t {
        wchar_t wbuf[256];
        const int wlen = Utf8ToWideStack(text, wbuf, 256);
        if (wlen <= 0) {
            return 0;
        }
        SelectObject(m_textDc, resolveFont(font));
        SIZE sz{};
        GetTextExtentPoint32W(m_textDc, wbuf, wlen, &sz);
        const int32_t tw = std::min<int32_t>(static_cast<int32_t>(sz.cx) + 4, static_cast<int32_t>(kWidth));
        const int32_t th = std::min<int32_t>(static_cast<int32_t>(sz.cy) + 2, static_cast<int32_t>(kHeight));
        if (tw <= 0 || th <= 0) {
            return 0;
        }
        for (int32_t row = 0; row < th; ++row) {
            std::memset(textDib + static_cast<size_t>(row) * kStridePx, 0, static_cast<size_t>(tw) * kBytesPerPixel);
        }
        SetBkMode(m_textDc, OPAQUE);
        SetBkColor(m_textDc, RGB(0, 0, 0));
        SetTextColor(m_textDc, RGB(255, 255, 255));
        TextOutW(m_textDc, 0, 0, wbuf, wlen);
        GdiFlush();
        for (int32_t row = 0; row < th; ++row) {
            const int32_t dstY = y + row;
            if (dstY < 0 || dstY >= static_cast<int32_t>(kHeight)) {
                continue;
            }
            const uint32_t* srcRow = textDib + static_cast<size_t>(row) * kStridePx;
            uint32_t* dstRow = dib + static_cast<size_t>(dstY) * kStridePx;
            for (int32_t col = 0; col < tw; ++col) {
                const int32_t dstX = x + col;
                if (dstX < 0 || dstX >= static_cast<int32_t>(kWidth)) {
                    continue;
                }
                const uint32_t px = srcRow[col];
                const uint32_t lum = std::max({ (px >> 16) & 0xFFu, (px >> 8) & 0xFFu, px & 0xFFu });
                if (lum != 0u) {
                    const uint32_t cov = MulDiv255(lum, color.a);
                    dstRow[dstX] = BlendPremulU32(dstRow[dstX], color.r, color.g, color.b, cov);
                }
            }
        }
        return static_cast<int32_t>(sz.cx);
    };

    auto drawStaticTextRight = [&](int32_t rightX, int32_t y, Rgba color, HFONT font, const char* text) {
        const SIZE sz = measureText(font, text);
        drawStaticText(rightX - static_cast<int32_t>(sz.cx), y, color, font, text);
    };

    // Helper to record static cache signature and panel bounds
    auto finalizeStaticBg = [&](uint32_t panelW, uint32_t panelH) {
        m_staticBgIsEternaPoly = data.isEternaPoly;
        m_staticBgDensity = m_density;
        m_staticBgWidth = data.width;
        m_staticBgHeight = data.height;
        m_staticBgAdapter = data.adapterName;
        m_staticBgDirty = false;
        m_panelWidth = std::clamp<uint32_t>(panelW, 1u, kWidth);
        m_panelHeight = std::clamp<uint32_t>(panelH, 1u, kHeight);
    };

    if (m_density == HudDensity::Minimal) {
        DrawGlassCard(dib, kStridePx, kMarginX, kHeaderY, kMinCardW, kMinCardH, 19.0f);
        DrawHorizontalGradientAccent(dib, kStridePx, kMarginX + 18, kHeaderY, kMinCardW - 36, 2, kAccentLeft, kAccentRight, 1.0f);
        finalizeStaticBg(kMinPanelW, kMinPanelH);
        return;
    }

    if (m_density == HudDensity::Compact) {
        // Slim Header Bar
        DrawGlassCard(dib, kStridePx, kMarginX, kHeaderY, kHudW, kCmpHeaderH, 10.0f);
        DrawHorizontalGradientAccent(dib, kStridePx, kMarginX + 12, kHeaderY, kHudW - 24, 3, kAccentLeft, kAccentRight, 1.5f);
        DrawCircleDot(dib, kStridePx, static_cast<float>(kMarginX + kPadX + 4), static_cast<float>(kHeaderY + 22), 4.0f, kAccentLeft);

        const char* pipelineTitle = data.isEternaPoly ? "ETERNAPOLY" : "LOD 0 MESHLET";
        const int32_t titleW = drawStaticText(kMarginX + kPadX + 15, kHeaderY + 12, kColTextPrimary, m_titleFont, pipelineTitle);
        char subBuf[160];
        std::snprintf(subBuf, sizeof(subBuf), "%ux%u", data.width, data.height);
        drawStaticText(kMarginX + kPadX + 15 + titleW + 12, kHeaderY + 14, kColTextLabel, m_uiFont, subBuf);

        // Compact 2-Row Controls Card
        DrawGlassCard(dib, kStridePx, kMarginX, kCmpCtrlY, kHudW, kCmpCtrlH, 10.0f);
        finalizeStaticBg(kCmpPanelW, kCmpPanelH);
        return;
    }

    // ---- FULL DENSITY MODE ----
    // CARD 1: Header Bar
    DrawGlassCard(dib, kStridePx, kMarginX, kHeaderY, kHudW, kHeaderH, 10.0f);
    DrawHorizontalGradientAccent(dib, kStridePx, kMarginX + 12, kHeaderY, kHudW - 24, 3, kAccentLeft, kAccentRight, 1.5f);
    DrawCircleDot(dib, kStridePx, static_cast<float>(kMarginX + kPadX + 4), static_cast<float>(kHeaderY + 25), 4.0f, kAccentLeft);

    const char* pipelineTitle = data.isEternaPoly ? "ETERNAPOLY VIRTUAL GEOMETRY" : "LOD 0 MESHLET PIPELINE";
    const int32_t titleW = drawStaticText(kMarginX + kPadX + 15, kHeaderY + 14, kColTextPrimary, m_titleFont, pipelineTitle);

    char subBuf[160];
    std::snprintf(
        subBuf, sizeof(subBuf), "%s  ·  %ux%u",
        data.adapterName.empty() ? "Unknown GPU" : data.adapterName.c_str(),
        data.width, data.height);
    drawStaticText(kMarginX + kPadX + 15 + titleW + 14, kHeaderY + 16, kColTextLabel, m_uiFont, subBuf);

    // CARD 2A (LEFT): Performance & GPU Pass Breakdown + Sparkline Track
    DrawGlassCard(dib, kStridePx, kMarginX, kMidY, kLeftW, kMidH, 10.0f);
    drawStaticText(kMarginX + kPadX, kMidY + 11, secAccent, m_smallFont, "PERFORMANCE & GPU PASS BREAKDOWN");
    DrawHairline(dib, kStridePx, kMarginX + kPadX, kMidY + 28, kLeftW - kPadX * 2, kColDivider);

    // Sparkline background track & 60fps reference line (bars drawn dynamically)
    DrawRoundedRect(
        dib, kStridePx,
        kMarginX + kPadX, kSparkY, kLeftW - kPadX * 2, kSparkH, 5.0f,
        MakeRgba(15, 23, 42, 190),
        MakeRgba(12, 18, 32, 200),
        MakeRgba(71, 85, 105, 65),
        1.0f);
    const int32_t refY = kSparkY + kSparkH - static_cast<int32_t>((16.67f / 33.33f) * static_cast<float>(kSparkH - 4) + 0.5f) - 2;
    if (refY > kSparkY && refY < kSparkY + kSparkH - 1) {
        const uint32_t rowOffset = static_cast<uint32_t>(refY) * kStridePx;
        for (int32_t px = kMarginX + kPadX + 3; px < kMarginX + kLeftW - kPadX - 3; ++px) {
            if (((px - (kMarginX + kPadX)) & 3) < 2) {
                dib[rowOffset + static_cast<uint32_t>(px)] =
                    BlendPremulU32(dib[rowOffset + static_cast<uint32_t>(px)], 97u, 217u, 166u, 89u);
            }
        }
    }
    drawStaticText(kMarginX + kPadX + 6, kSparkY + 3, MakeRgba(148, 163, 184, 150), m_smallFont, "33ms");
    drawStaticText(kMarginX + kPadX + 6, kSparkY + kSparkH - 14, MakeRgba(52, 211, 153, 175), m_smallFont, "60fps");

    // Static pass labels
    {
        if (data.isEternaPoly) {
            constexpr int32_t kColGap = 16;
            constexpr int32_t kColW = (kLeftW - kPadX * 2 - kColGap) / 2; // 232px
            constexpr int32_t kRowStep = 15;
            const int32_t startY = kSparkY + kSparkH + 8;
            const char* names[23] = {
                "ClearVis", "Cull (2P)", "RadixSort",
                "VisRaster", "HZB Build", "SW DSV",
                "LightCull", "Shadows", "VisGBuffer",
                "SunMask", "VBAO Main", "VBAO Den",
                "ContactSh", "ReSTIR GI", "ReSTIR Rfl",
                "DefLight", "Sky", "AlphaBlend",
                "TAA", "AutoExp", "Bloom",
                "Tonemap", "Overlay"
            };
            for (int32_t i = 0; i < 23; ++i) {
                const int32_t col = i / 12;
                const int32_t row = i % 12;
                const int32_t lx = kMarginX + kPadX + col * (kColW + kColGap);
                const int32_t ly = startY + row * kRowStep;
                drawStaticText(lx, ly + 1, kColTextLabel, m_smallFont, names[i]);
            }
        } else {
            int32_t ly = kSparkY + kSparkH + 10;
            const int32_t rowStep = 26;
            const char* names[3] = { "LOD0 Opaque+Mask", "Sky + AlphaBlend", "Tonemap + UI" };
            for (const char* name : names) {
                drawStaticText(kMarginX + kPadX, ly + 1, kColTextLabel, m_uiFont, name);
                ly += rowStep;
            }
        }
    }

    // CARD 2B (RIGHT): Scene, Streaming & Shadows
    DrawGlassCard(dib, kStridePx, kRightX, kMidY, kRightW, kMidH, 10.0f);
    drawStaticText(kRightX + kPadX, kMidY + 11, secAccent, m_smallFont, data.isEternaPoly ? "SCENE, STREAMING & SHADOWS" : "SCENE & MESHLET STATS");
    DrawHairline(dib, kStridePx, kRightX + kPadX, kMidY + 28, kRightW - kPadX * 2, kColDivider);

    // CARD 3: Controls & Pipeline
    DrawGlassCard(dib, kStridePx, kMarginX, kCtrlY, kHudW, kCtrlH, 10.0f);
    drawStaticText(kMarginX + kPadX, kCtrlY + 10, secAccent, m_smallFont, "CONTROLS & PIPELINE");
    drawStaticTextRight(kMarginX + kHudW - kPadX, kCtrlY + 10, kColTextMuted, m_smallFont, "CLICK PILLS OR USE HOTKEYS");
    DrawHairline(dib, kStridePx, kMarginX + kPadX, kCtrlY + 27, kHudW - kPadX * 2, kColDivider);

    // CARD 4: Compact Bottom Controls Hint Pill (Full mode only)
    const char* hintText = "Ctrl+L Sun  ·  G Shadows  ·  L Lights  ·  N TAA  ·  Tab Density  ·  [/] Scale  ·  M View  ·  V Hide HUD";
    const SIZE hintSz = measureText(m_smallFont, hintText);
    const int32_t hintW = std::min(kHudW, static_cast<int32_t>(hintSz.cx) + 32);
    const int32_t hintX = kMarginX + (kHudW - hintW) / 2;
    DrawDropShadow(dib, kStridePx, hintX, kHintY, hintW, kHintH, 13.0f, 6.0f, 2, 70);
    DrawRoundedRect(
        dib, kStridePx, hintX, kHintY, hintW, kHintH, 13.0f,
        MakeRgba(15, 23, 42, 198),
        MakeRgba(10, 15, 26, 212),
        MakeRgba(148, 163, 184, 52),
        1.0f);
    drawStaticText(
        hintX + (hintW - static_cast<int32_t>(hintSz.cx)) / 2,
        kHintY + (kHintH - static_cast<int32_t>(hintSz.cy)) / 2,
        kColTextLabel, m_smallFont, hintText);

    finalizeStaticBg(kWidth, kFullPanelH);
}

void DebugOverlay::DrawUiToDib(const OverlayUiData& data) {
    if (!m_dc || !m_dibBits || !m_textDc || !m_textBits) {
        return;
    }

    if (m_staticBgDirty ||
        m_staticBgIsEternaPoly != data.isEternaPoly ||
        m_staticBgDensity != m_density ||
        m_staticBgWidth != data.width ||
        m_staticBgHeight != data.height ||
        m_staticBgAdapter != data.adapterName) {
        RebuildStaticBackground(data);
    }

    using namespace HudLayout;
    auto* dib = static_cast<uint32_t*>(m_dibBits);
    auto* textDib = static_cast<uint32_t*>(m_textBits);

    // Fast copy of pre-rendered static glass cards, shadows, borders, headers & hint pill
    std::memcpy(dib, m_staticBg.data(), static_cast<size_t>(kRowPitch) * m_panelHeight);
    m_buttons.clear();

    // Design tokens (modern dark-slate glass palette)
    const Rgba kAccentLeft = data.isEternaPoly ? MakeRgba(56, 189, 248, 255) : MakeRgba(245, 158, 11, 255);
    const Rgba kAccentRight = data.isEternaPoly ? MakeRgba(129, 140, 248, 255) : MakeRgba(251, 146, 60, 255);
    constexpr Rgba kColTextPrimary = MakeRgba(241, 245, 249, 255);
    constexpr Rgba kColTextLabel = MakeRgba(148, 163, 184, 255);
    constexpr Rgba kColTextMuted = MakeRgba(100, 116, 139, 255);
    constexpr Rgba kColDivider = MakeRgba(148, 163, 184, 42);
    constexpr Rgba kColEmerald = MakeRgba(52, 211, 153, 255);
    constexpr Rgba kColAmber = MakeRgba(251, 191, 36, 255);
    constexpr Rgba kColRose = MakeRgba(248, 113, 113, 255);
    constexpr Rgba kColSky = MakeRgba(56, 189, 248, 255);

    auto resolveFont = [&](HFONT preferred) -> HFONT {
        return preferred ? preferred : m_font;
    };

    auto measureText = [&](HFONT font, const char* text) -> SIZE {
        wchar_t wbuf[256];
        const int wlen = Utf8ToWideStack(text, wbuf, 256);
        SelectObject(m_textDc, resolveFont(font));
        SIZE sz{};
        GetTextExtentPoint32W(m_textDc, wbuf, wlen, &sz);
        return sz;
    };

    // Batched GDI text queue: clear each bounding box, issue ALL TextOutW calls,
    // call GdiFlush() ONCE, then blend all text spans with fast integer math.
    PendingTextSpan textSpans[256];
    uint32_t textSpanCount = 0;

    auto flushTextSpans = [&]() {
        if (textSpanCount == 0) {
            return;
        }
        GdiFlush();
        for (uint32_t i = 0; i < textSpanCount; ++i) {
            const PendingTextSpan& sp = textSpans[i];
            const int32_t x0 = std::max(0, sp.x);
            const int32_t x1 = std::min(static_cast<int32_t>(kWidth), sp.x + sp.w);
            const int32_t y0 = std::max(0, sp.y);
            const int32_t y1 = std::min(static_cast<int32_t>(kHeight), sp.y + sp.h);
            for (int32_t dstY = y0; dstY < y1; ++dstY) {
                const uint32_t* srcRow = textDib + static_cast<size_t>(dstY) * kStridePx;
                uint32_t* dstRow = dib + static_cast<size_t>(dstY) * kStridePx;
                for (int32_t dstX = x0; dstX < x1; ++dstX) {
                    const uint32_t px = srcRow[dstX];
                    const uint32_t lum = std::max({ (px >> 16) & 0xFFu, (px >> 8) & 0xFFu, px & 0xFFu });
                    if (lum != 0u) {
                        const uint32_t cov = MulDiv255(lum, sp.color.a);
                        dstRow[dstX] = BlendPremulU32(dstRow[dstX], sp.color.r, sp.color.g, sp.color.b, cov);
                    }
                }
            }
        }
        textSpanCount = 0;
    };

    SetBkMode(m_textDc, OPAQUE);
    SetBkColor(m_textDc, RGB(0, 0, 0));
    SetTextColor(m_textDc, RGB(255, 255, 255));

    auto drawTextAt = [&](int32_t x, int32_t y, Rgba color, HFONT font, const char* fmt, ...) -> int32_t {
        char buf[512];
        va_list args;
        va_start(args, fmt);
        std::vsnprintf(buf, sizeof(buf), fmt, args);
        va_end(args);

        wchar_t wbuf[256];
        const int wlen = Utf8ToWideStack(buf, wbuf, 256);
        if (wlen <= 0) {
            return 0;
        }
        SelectObject(m_textDc, resolveFont(font));
        SIZE sz{};
        GetTextExtentPoint32W(m_textDc, wbuf, wlen, &sz);
        const int32_t tw = std::min<int32_t>(static_cast<int32_t>(sz.cx) + 4, static_cast<int32_t>(kWidth));
        const int32_t th = std::min<int32_t>(static_cast<int32_t>(sz.cy) + 2, static_cast<int32_t>(kHeight));
        if (tw <= 0 || th <= 0) {
            return 0;
        }
        if (textSpanCount >= 256) {
            flushTextSpans();
        }
        const int32_t x0 = std::max(0, x);
        const int32_t x1 = std::min(static_cast<int32_t>(kWidth), x + tw);
        const int32_t y0 = std::max(0, y);
        const int32_t y1 = std::min(static_cast<int32_t>(kHeight), y + th);
        if (x1 > x0 && y1 > y0) {
            for (int32_t row = y0; row < y1; ++row) {
                std::memset(textDib + static_cast<size_t>(row) * kStridePx + x0, 0, static_cast<size_t>(x1 - x0) * kBytesPerPixel);
            }
            TextOutW(m_textDc, x, y, wbuf, wlen);
            textSpans[textSpanCount++] = PendingTextSpan{ x, y, tw, th, color };
        }
        return static_cast<int32_t>(sz.cx);
    };

    auto drawTextRight = [&](int32_t rightX, int32_t y, Rgba color, HFONT font, const char* fmt, ...) {
        char buf[256];
        va_list args;
        va_start(args, fmt);
        std::vsnprintf(buf, sizeof(buf), fmt, args);
        va_end(args);
        const SIZE sz = measureText(font, buf);
        drawTextAt(rightX - static_cast<int32_t>(sz.cx), y, color, font, "%s", buf);
    };

    auto drawPillBadge = [&](int32_t x, int32_t y, int32_t h, Rgba dotCol, Rgba fillTop, Rgba fillBot, Rgba borderCol, Rgba textCol, const char* label, bool showDot = true) -> int32_t {
        const SIZE sz = measureText(m_boldFont, label);
        const int32_t dotSpace = showDot ? 12 : 0;
        const int32_t w = static_cast<int32_t>(sz.cx) + 18 + dotSpace;
        DrawRoundedRect(dib, kStridePx, x, y, w, h, 0.5f * static_cast<float>(h), fillTop, fillBot, borderCol, 1.0f);
        if (showDot) {
            DrawCircleDot(dib, kStridePx, static_cast<float>(x) + 11.0f, static_cast<float>(y) + 0.5f * static_cast<float>(h), 3.0f, dotCol);
        }
        const int32_t ty = y + (h - static_cast<int32_t>(sz.cy)) / 2;
        drawTextAt(x + 9 + dotSpace, ty, textCol, m_boldFont, "%s", label);
        return w;
    };

    enum class ButtonStyle : uint8_t {
        Neutral,
        ActiveOn,
        ActiveOff,
        AccentInfo,
    };

    auto drawButton = [&](OverlayButtonId id, int32_t x, int32_t y, int32_t minW, int32_t h,
                          ButtonStyle style, const char* label, int32_t maxW = 0) -> int32_t {
        const bool isStepper = (minW <= 26);
        const bool hasDot = !isStepper && (style == ButtonStyle::ActiveOn || style == ButtonStyle::ActiveOff);
        const int32_t dotPad = hasDot ? 10 : 0;
        const int32_t padX = isStepper ? 10 : 18;
        std::string displayLabel = label ? label : "";
        SIZE sz = measureText(m_uiBoldFont, displayLabel.c_str());
        if (maxW > 0) {
            const int32_t maxTextW = std::max(0, maxW - padX - dotPad);
            if (static_cast<int32_t>(sz.cx) > maxTextW) {
                while (!displayLabel.empty()) {
                    displayLabel.pop_back();
                    std::string candidate = displayLabel + "...";
                    sz = measureText(m_uiBoldFont, candidate.c_str());
                    if (static_cast<int32_t>(sz.cx) <= maxTextW) {
                        displayLabel = std::move(candidate);
                        break;
                    }
                }
            }
        }
        int32_t w = std::max(minW, static_cast<int32_t>(sz.cx) + padX + dotPad);
        if (maxW > 0) {
            w = std::min(w, maxW);
        }
        const bool hovered = (m_hoveredButton == id && id != OverlayButtonId::None);

        Rgba fillTop = MakeRgba(34, 46, 66, 215);
        Rgba fillBot = MakeRgba(24, 33, 49, 225);
        Rgba border = MakeRgba(100, 116, 139, 105);
        Rgba textCol = kColTextPrimary;
        Rgba dotCol = kColEmerald;

        switch (style) {
        case ButtonStyle::ActiveOn:
            fillTop = MakeRgba(16, 68, 56, 215);
            fillBot = MakeRgba(11, 48, 40, 225);
            border = MakeRgba(52, 211, 153, 155);
            textCol = MakeRgba(209, 250, 229, 255);
            dotCol = kColEmerald;
            break;
        case ButtonStyle::ActiveOff:
            fillTop = MakeRgba(76, 29, 38, 210);
            fillBot = MakeRgba(56, 21, 28, 225);
            border = MakeRgba(248, 113, 113, 145);
            textCol = MakeRgba(254, 202, 202, 255);
            dotCol = kColRose;
            break;
        case ButtonStyle::AccentInfo:
            fillTop = MakeRgba(20, 56, 92, 215);
            fillBot = MakeRgba(15, 42, 72, 225);
            border = MakeRgba(56, 189, 248, 160);
            textCol = MakeRgba(224, 242, 254, 255);
            dotCol = kColSky;
            break;
        case ButtonStyle::Neutral:
        default:
            break;
        }

        if (hovered) {
            fillTop = LerpRgba(fillTop, MakeRgba(148, 197, 255, 240), 0.24f);
            fillBot = LerpRgba(fillBot, MakeRgba(96, 165, 250, 235), 0.18f);
            border = MakeRgba(186, 230, 253, 230);
            textCol = MakeRgba(255, 255, 255, 255);
        }

        DrawRoundedRect(dib, kStridePx, x, y, w, h, 6.0f, fillTop, fillBot, border, 1.0f);

        if (hasDot) {
            DrawCircleDot(dib, kStridePx, static_cast<float>(x) + 10.0f, static_cast<float>(y) + 0.5f * static_cast<float>(h), 2.75f, dotCol);
        }
        const int32_t contentX = x + (hasDot ? 10 : 0);
        const int32_t contentW = w - (hasDot ? 10 : 0);
        const int32_t tx = contentX + std::max(0, (contentW - static_cast<int32_t>(sz.cx)) / 2);
        const int32_t ty = y + std::max(0, (h - static_cast<int32_t>(sz.cy)) / 2) - 1;
        drawTextAt(tx, ty, textCol, m_uiBoldFont, "%s", displayLabel.c_str());

        if (id != OverlayButtonId::None) {
            m_buttons.push_back(ButtonRect{ id, x, y, w, h });
        }
        return w;
    };

    auto drawStepper = [&](OverlayButtonId minusId, OverlayButtonId plusId,
                           int32_t x, int32_t y, int32_t h, int32_t minValW, const char* valueText) -> int32_t {
        constexpr int32_t kStepW = 24;
        int32_t cx = x;
        cx += drawButton(minusId, cx, y, kStepW, h, ButtonStyle::Neutral, "-") + 4;
        const SIZE vsz = measureText(m_font, valueText);
        const int32_t valW = std::max(minValW, static_cast<int32_t>(vsz.cx) + 8);
        DrawRoundedRect(
            dib, kStridePx, cx, y, valW, h, 5.0f,
            MakeRgba(15, 23, 42, 185),
            MakeRgba(12, 18, 32, 200),
            MakeRgba(71, 85, 105, 70),
            1.0f);
        drawTextAt(
            cx + (valW - static_cast<int32_t>(vsz.cx)) / 2,
            y + (h - static_cast<int32_t>(vsz.cy)) / 2,
            kColTextPrimary, m_font, "%s", valueText);
        cx += valW + 4;
        cx += drawButton(plusId, cx, y, kStepW, h, ButtonStyle::Neutral, "+");
        return cx - x;
    };

    // Pre-format shared telemetry & HUD control labels
    const Rgba fpsDot = (data.fps >= 58.0f) ? kColEmerald : ((data.fps >= 30.0f) ? kColAmber : kColRose);
    char fpsBuf[32];
    std::snprintf(fpsBuf, sizeof(fpsBuf), "%.1f FPS", data.fps);
    char gpuBuf[32];
    if (data.gpuTimingsValid) {
        std::snprintf(gpuBuf, sizeof(gpuBuf), "GPU %.2f ms", data.gpuFrameMs);
    } else {
        std::snprintf(gpuBuf, sizeof(gpuBuf), "CPU %.2f ms", data.cpuFrameMs);
    }
    char cpuBuf[32];
    std::snprintf(cpuBuf, sizeof(cpuBuf), "CPU %.2f ms", data.cpuFrameMs);
    char spdBuf[32];
    std::snprintf(spdBuf, sizeof(spdBuf), "%.1f m/s", data.cameraMoveSpeed);

    const char* densityName = (m_density == HudDensity::Minimal) ? "Min"
        : ((m_density == HudDensity::Compact) ? "Compact" : "Full");
    char hudBtnBuf[32];
    std::snprintf(hudBtnBuf, sizeof(hudBtnBuf), "HUD: %s", densityName);
    char scaleBuf[24];
    std::snprintf(scaleBuf, sizeof(scaleBuf), "%d%%", static_cast<int>(std::lround(m_scale * 100.0f)));
    char alphaBuf[24];
    std::snprintf(alphaBuf, sizeof(alphaBuf), "%d%%", static_cast<int>(std::lround(m_panelAlpha * 100.0f)));
    const char* taaText = data.taaEnabled ? "TAA: ON" : "TAA: OFF";
    char sharpenBuf[24];
    std::snprintf(sharpenBuf, sizeof(sharpenBuf), "%.2f", data.taaSharpen);

    // =========================================================================
    // MINIMAL DENSITY: Sleek compact corner pill
    // =========================================================================
    if (m_density == HudDensity::Minimal) {
        const int32_t cy = kHeaderY + 7;
        int32_t mx = kMarginX + 12;
        DrawCircleDot(dib, kStridePx, static_cast<float>(mx + 4), static_cast<float>(kHeaderY) + 0.5f * static_cast<float>(kMinCardH), 3.75f, fpsDot);
        mx += 14;
        mx += drawTextAt(mx, cy + 4, kColTextPrimary, m_boldFont, "%s", fpsBuf) + 12;
        drawTextAt(mx, cy + 4, MakeRgba(186, 230, 253, 255), m_boldFont, "%s", gpuBuf);
        mx += static_cast<int32_t>(measureText(m_boldFont, gpuBuf).cx) + 12;
        if (data.gpuTimingsValid) {
            drawTextAt(mx, cy + 4, kColTextLabel, m_font, "%s", cpuBuf);
            mx += static_cast<int32_t>(measureText(m_font, cpuBuf).cx) + 12;
        }
        // Right-aligned quick controls: More + Scale stepper
        const int32_t cardRight = kMarginX + kMinCardW - 10;
        constexpr int32_t kStepW = 24;
        const int32_t scaleStepW = kStepW * 2 + 44 + 8;
        int32_t rx = cardRight - scaleStepW;
        drawStepper(OverlayButtonId::HudScaleDown, OverlayButtonId::HudScaleUp, rx, cy, kBtnH, 44, scaleBuf);
        const SIZE moreSz = measureText(m_uiBoldFont, "More");
        const int32_t moreW = std::max(46, static_cast<int32_t>(moreSz.cx) + 16);
        rx -= moreW + 6;
        drawButton(OverlayButtonId::HudDensityCycle, rx, cy, moreW, kBtnH, ButtonStyle::AccentInfo, "More");

        flushTextSpans();
        m_panelWidth = std::clamp<uint32_t>(kMinPanelW, 1u, kWidth);
        m_panelHeight = std::clamp<uint32_t>(kMinPanelH, 1u, kHeight);
        ++m_overlayVersion;
        return;
    }

    // =========================================================================
    // COMPACT DENSITY: Slim header + 2-row controls strip
    // =========================================================================
    if (m_density == HudDensity::Compact) {
        const SIZE cpuSz = measureText(m_boldFont, cpuBuf);
        const SIZE gpuSz = measureText(m_boldFont, gpuBuf);
        const SIZE fpsSz = measureText(m_boldFont, fpsBuf);
        int32_t pillRight = kMarginX + kHudW - kPadX;

        if (data.gpuTimingsValid) {
            pillRight -= (static_cast<int32_t>(cpuSz.cx) + 18);
            drawPillBadge(
                pillRight, kHeaderY + 9, 24, kColSky,
                MakeRgba(30, 41, 59, 200), MakeRgba(20, 29, 44, 210),
                MakeRgba(100, 116, 139, 90), kColTextLabel, cpuBuf, false);
            pillRight -= 8;
        }
        pillRight -= (static_cast<int32_t>(gpuSz.cx) + 18);
        drawPillBadge(
            pillRight, kHeaderY + 9, 24, kColSky,
            MakeRgba(20, 44, 72, 205), MakeRgba(14, 32, 54, 215),
            MakeRgba(56, 189, 248, 120), MakeRgba(186, 230, 253, 255), gpuBuf, false);
        pillRight -= 8 + (static_cast<int32_t>(fpsSz.cx) + 30);
        drawPillBadge(
            pillRight, kHeaderY + 9, 24, fpsDot,
            MakeRgba(16, 48, 42, 205), MakeRgba(12, 36, 32, 215),
            LerpRgba(fpsDot, MakeRgba(255, 255, 255, 255), 0.15f),
            kColTextPrimary, fpsBuf, true);

        const char* vsyncText = data.vsyncEnabled ? "VSync: ON" : "VSync: OFF";
        const char* cullText = data.cullingEnabled ? "Cull: ON" : "Cull: OFF";
        const char* autoExpText = data.autoExposureEnabled ? "AutoExp: ON" : "AutoExp: OFF";
        const char* bloomText = data.bloomEnabled ? "Bloom: ON" : "Bloom: OFF";
        char viewBuf[96];
        std::snprintf(viewBuf, sizeof(viewBuf), "View: %s", data.viewModeName.c_str());
        char tmBuf[48];
        std::snprintf(tmBuf, sizeof(tmBuf), "TM: %s", data.tonemapOperatorName.c_str());
        char sunShBuf[40];
        std::snprintf(sunShBuf, sizeof(sunShBuf), "SunSh: %s", data.sunShadowQualityName.empty() ? "Off" : data.sunShadowQualityName.c_str());
        char locShBuf[40];
        std::snprintf(locShBuf, sizeof(locShBuf), "LocSh: %s", data.localShadowQualityName.empty() ? "Off" : data.localShadowQualityName.c_str());

        // Row 1: TAA, Sharpen, View, Shadows, VSync, Cull
        int32_t cy = kCmpCtrlY + 9;
        int32_t bx = kMarginX + kPadX;
        bx += drawButton(
            OverlayButtonId::TaaToggle, bx, cy, 80, kBtnH,
            data.taaEnabled ? ButtonStyle::ActiveOn : ButtonStyle::ActiveOff,
            taaText) + kBtnGap;
        bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "SHARP") + 5;
        bx += drawStepper(OverlayButtonId::TaaSharpenDown, OverlayButtonId::TaaSharpenUp, bx, cy, kBtnH, 42, sharpenBuf) + 10;
        bx += drawButton(OverlayButtonId::CycleViewMode, bx, cy, 118, kBtnH, ButtonStyle::Neutral, viewBuf, 228) + kBtnGap;
        if (data.isEternaPoly) {
            bx += drawButton(
                OverlayButtonId::CycleSunShadowQuality, bx, cy, 96, kBtnH,
                data.sunShadowsOn ? ButtonStyle::ActiveOn : ButtonStyle::ActiveOff,
                sunShBuf) + kBtnGap;
            bx += drawButton(
                OverlayButtonId::CycleLocalShadowQuality, bx, cy, 94, kBtnH,
                data.localShadowsOn ? ButtonStyle::ActiveOn : ButtonStyle::ActiveOff,
                locShBuf) + kBtnGap;
        }
        bx += drawButton(
            OverlayButtonId::ToggleVSync, bx, cy, 84, kBtnH,
            data.vsyncEnabled ? ButtonStyle::AccentInfo : ButtonStyle::ActiveOn,
            vsyncText) + kBtnGap;
        drawButton(
            OverlayButtonId::ToggleCulling, bx, cy, 78, kBtnH,
            data.cullingEnabled ? ButtonStyle::ActiveOn : ButtonStyle::ActiveOff,
            cullText);

        // Row 2: Tonemap, AutoExp, Bloom, HUD Scale, HUD Alpha, Density cycle
        cy += kBtnH + 8;
        bx = kMarginX + kPadX;
        bx += drawButton(OverlayButtonId::CycleTonemapper, bx, cy, 100, kBtnH, ButtonStyle::Neutral, tmBuf) + kBtnGap;
        bx += drawButton(
            OverlayButtonId::ToggleAutoExposure, bx, cy, 102, kBtnH,
            data.autoExposureEnabled ? ButtonStyle::ActiveOn : ButtonStyle::ActiveOff,
            autoExpText) + kBtnGap;
        bx += drawButton(
            OverlayButtonId::ToggleBloom, bx, cy, 86, kBtnH,
            data.bloomEnabled ? ButtonStyle::ActiveOn : ButtonStyle::ActiveOff,
            bloomText) + 12;
        bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "SCALE") + 5;
        bx += drawStepper(OverlayButtonId::HudScaleDown, OverlayButtonId::HudScaleUp, bx, cy, kBtnH, 46, scaleBuf) + 10;
        bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "ALPHA") + 5;
        bx += drawStepper(OverlayButtonId::HudAlphaDown, OverlayButtonId::HudAlphaUp, bx, cy, kBtnH, 42, alphaBuf) + 12;
        drawButton(OverlayButtonId::HudDensityCycle, bx, cy, 104, kBtnH, ButtonStyle::AccentInfo, hudBtnBuf);

        flushTextSpans();
        m_panelWidth = std::clamp<uint32_t>(kCmpPanelW, 1u, kWidth);
        m_panelHeight = std::clamp<uint32_t>(kCmpPanelH, 1u, kHeight);
        ++m_overlayVersion;
        return;
    }

    // =========================================================================
    // FULL DENSITY MODE — CARD 1: Header Bar dynamic telemetry pills
    // =========================================================================
    int32_t cursorY = kHeaderY;

    const SIZE spdSz = measureText(m_boldFont, spdBuf);
    const SIZE gpuSz = measureText(m_boldFont, gpuBuf);
    const SIZE fpsSz = measureText(m_boldFont, fpsBuf);
    int32_t pillRight = kMarginX + kHudW - kPadX;

    const int32_t spdPillW = static_cast<int32_t>(spdSz.cx) + 18;
    pillRight -= spdPillW;
    drawPillBadge(
        pillRight, cursorY + 12, 24, kColSky,
        MakeRgba(30, 41, 59, 200), MakeRgba(20, 29, 44, 210),
        MakeRgba(100, 116, 139, 90), kColTextLabel, spdBuf, false);

    pillRight -= 8 + (static_cast<int32_t>(gpuSz.cx) + 18);
    drawPillBadge(
        pillRight, cursorY + 12, 24, kColSky,
        MakeRgba(20, 44, 72, 205), MakeRgba(14, 32, 54, 215),
        MakeRgba(56, 189, 248, 120), MakeRgba(186, 230, 253, 255), gpuBuf, false);

    pillRight -= 8 + (static_cast<int32_t>(fpsSz.cx) + 30);
    drawPillBadge(
        pillRight, cursorY + 12, 24, fpsDot,
        MakeRgba(16, 48, 42, 205), MakeRgba(12, 36, 32, 215),
        LerpRgba(fpsDot, MakeRgba(255, 255, 255, 255), 0.15f),
        kColTextPrimary, fpsBuf, true);

    cursorY = kMidY;

    // ---- LEFT CARD: Dynamic CPU header + sparkline bars + pass bars ----
    int32_t ly = cursorY + 11;
    drawTextRight(
        kMarginX + kLeftW - kPadX, ly, kColTextLabel, m_font,
        "CPU %.2f ms  |  GPU %s",
        data.cpuFrameMs,
        data.gpuTimingsValid ? "LIVE" : "WAIT");
    ly = kSparkY;

    DrawSparklineBarsOnly(
        dib, kStridePx,
        kMarginX + kPadX, ly, kLeftW - kPadX * 2, kSparkH,
        m_frameTimeHistory, kHistorySize, m_historyIndex, m_historyCount);
    ly += kSparkH + 10;

    // Horizontal Pass Breakdown Bars (labels are baked into m_staticBg)
    struct PassBar {
        double ms;
        Rgba c0;
        Rgba c1;
    };

    const double barDenom = std::max(0.25, data.gpuTimingsValid ? data.gpuFrameMs : 1.0);
    if (data.isEternaPoly) {
        const PassBar bars[23]{
            { data.clearVisMs,         MakeRgba(125, 211, 252, 235), MakeRgba(56, 189, 248, 235) },
            { data.cullMs,             MakeRgba(56, 189, 248, 240),  MakeRgba(14, 165, 233, 240) },
            { data.radixSortMs,        MakeRgba(99, 102, 241, 240),  MakeRgba(79, 70, 229, 240) },
            { data.visRasterMs,        MakeRgba(129, 140, 248, 245), MakeRgba(99, 102, 241, 245) },
            { data.hzbMs,              MakeRgba(45, 212, 191, 235),  MakeRgba(20, 184, 166, 235) },
            { data.swDsvMs,            MakeRgba(52, 211, 153, 235),  MakeRgba(16, 185, 129, 235) },
            { data.localLightCullMs,   MakeRgba(253, 224, 71, 240),  MakeRgba(234, 179, 8, 240) },
            { data.eternaShadowOnlyMs, MakeRgba(251, 191, 36, 240),  MakeRgba(245, 158, 11, 240) },
            { data.visGbufferMs,       MakeRgba(216, 180, 254, 240), MakeRgba(192, 132, 252, 240) },
            { data.sunShadowMaskMs,    MakeRgba(251, 146, 60, 240),  MakeRgba(234, 88, 12, 240) },
            { data.vbaoMainMs,         MakeRgba(34, 211, 238, 240),  MakeRgba(6, 182, 212, 240) },
            { data.vbaoDenoiseMs,      MakeRgba(103, 232, 249, 235), MakeRgba(34, 211, 238, 235) },
            { data.contactShadowsMs,   MakeRgba(251, 191, 36, 235),  MakeRgba(217, 119, 6, 235) },
            { data.restirGiMs,         MakeRgba(52, 211, 153, 245),  MakeRgba(5, 150, 105, 245) },
            { data.restirReflMs,       MakeRgba(56, 189, 248, 245),  MakeRgba(2, 132, 199, 245) },
            { data.deferredLightMs,    MakeRgba(192, 132, 252, 240), MakeRgba(168, 85, 247, 240) },
            { data.skyMs,              MakeRgba(96, 165, 250, 235),  MakeRgba(59, 130, 246, 235) },
            { data.alphaBlendMs,       MakeRgba(59, 130, 246, 235),  MakeRgba(37, 99, 235, 235) },
            { data.taaMs,              MakeRgba(244, 114, 182, 235), MakeRgba(236, 72, 153, 235) },
            { data.autoExposureMs,     MakeRgba(251, 113, 133, 235), MakeRgba(244, 63, 94, 235) },
            { data.bloomMs,            MakeRgba(253, 186, 116, 235), MakeRgba(249, 115, 22, 235) },
            { data.tonemapMs,          MakeRgba(232, 121, 249, 235), MakeRgba(217, 70, 239, 235) },
            { data.overlayMs,          MakeRgba(148, 163, 184, 235), MakeRgba(100, 116, 139, 235) },
        };

        constexpr int32_t kColGap = 16;
        constexpr int32_t kColW = (kLeftW - kPadX * 2 - kColGap) / 2; // 232px
        constexpr int32_t kLabelW = 74;
        constexpr int32_t kValueW = 58;
        constexpr int32_t kBarTrackW = kColW - kLabelW - kValueW; // 100px
        constexpr int32_t kRowStep = 15;
        const int32_t startY = kSparkY + kSparkH + 8;

        for (int32_t i = 0; i < 23; ++i) {
            const int32_t col = i / 12;
            const int32_t row = i % 12;
            const int32_t colX = kMarginX + kPadX + col * (kColW + kColGap);
            const int32_t rowY = startY + row * kRowStep;
            const auto& b = bars[i];
            const float frac = data.gpuTimingsValid ? static_cast<float>(std::clamp(b.ms / barDenom, 0.0, 1.0)) : 0.0f;
            DrawProgressBar(dib, kStridePx, colX + kLabelW, rowY + 4, kBarTrackW, 6, frac, b.c0, b.c1);
            if (data.gpuTimingsValid) {
                drawTextRight(colX + kColW, rowY, kColTextPrimary, m_font, "%4.2f ms", b.ms);
            } else {
                drawTextRight(colX + kColW, rowY, kColTextMuted, m_font, "  -- ms");
            }
        }
    } else {
        const PassBar bars[3]{
            { data.visShadeMs, MakeRgba(245, 158, 11, 240), MakeRgba(217, 119, 6, 240) },
            { data.skyMs + data.alphaBlendMs, MakeRgba(96, 165, 250, 235), MakeRgba(59, 130, 246, 235) },
            { data.postProcessMs + data.overlayMs, MakeRgba(244, 114, 182, 235), MakeRgba(236, 72, 153, 235) },
        };
        constexpr int32_t kBarLabelW = 128;
        constexpr int32_t kBarValueW = 68;
        const int32_t barTrackX = kMarginX + kPadX + kBarLabelW;
        const int32_t barTrackW = kLeftW - kPadX * 2 - kBarLabelW - kBarValueW;
        const int32_t rowStep = 26;

        for (int32_t i = 0; i < 3; ++i) {
            const auto& b = bars[i];
            const float frac = data.gpuTimingsValid ? static_cast<float>(std::clamp(b.ms / barDenom, 0.0, 1.0)) : 0.0f;
            DrawProgressBar(dib, kStridePx, barTrackX, ly + 4, barTrackW, 8, frac, b.c0, b.c1);
            if (data.gpuTimingsValid) {
                drawTextRight(kMarginX + kLeftW - kPadX, ly + 1, kColTextPrimary, m_font, "%5.2f ms", b.ms);
            } else {
                drawTextRight(kMarginX + kLeftW - kPadX, ly + 1, kColTextMuted, m_font, "  -- ms");
            }
            ly += rowStep;
        }
    }

    // ---- RIGHT CARD: Scene, Streaming, Culling & Shadows ----
    int32_t ry = cursorY + 36;

    auto drawStatRow = [&](int32_t yPos, const char* label, const char* value, Rgba valColor = MakeRgba(241, 245, 249, 255)) {
        drawTextAt(kRightX + kPadX, yPos, kColTextLabel, m_uiFont, "%s", label);
        drawTextRight(kRightX + kRightW - kPadX, yPos, valColor, m_font, "%s", value);
    };

    char srcTrisCompact[32];
    FormatCountCompact(data.sourceTriangles, srcTrisCompact, sizeof(srcTrisCompact));
    char valBuf[128];

    if (data.isEternaPoly) {
        std::snprintf(valBuf, sizeof(valBuf), "%s  (%llu)", srcTrisCompact, static_cast<unsigned long long>(data.sourceTriangles));
        drawStatRow(ry, "Source Triangles", valBuf);
        ry += 18;

        std::snprintf(valBuf, sizeof(valBuf), "%u inst  ·  %u groups", data.instanceCount, data.groupOrMeshletCount);
        drawStatRow(ry, "Instances / Groups", valBuf);
        ry += 18;

        const float pageFrac = (data.totalPages > 0)
            ? static_cast<float>(data.residentPages) / static_cast<float>(data.totalPages)
            : 0.0f;
        const float mbPct = (data.poolCapacityMb > 0.0)
            ? static_cast<float>(data.residentMb / data.poolCapacityMb)
            : pageFrac;
        std::snprintf(valBuf, sizeof(valBuf), "%u/%u  (%.1f/%.1f MB)", data.residentPages, data.totalPages, data.residentMb, data.poolCapacityMb);
        drawStatRow(ry, "Page Pool", valBuf);
        ry += 17;
        DrawProgressBar(
            dib, kStridePx,
            kRightX + kPadX, ry, kRightW - kPadX * 2, 7,
            std::max(pageFrac, mbPct),
            kAccentLeft, kAccentRight);
        ry += 13;

        DrawHairline(dib, kStridePx, kRightX + kPadX, ry, kRightW - kPadX * 2, kColDivider);
        ry += 7;

        if (data.cullStatsValid) {
            char visCompact[32];
            FormatCountCompact(data.visibleTriangles, visCompact, sizeof(visCompact));
            std::snprintf(valBuf, sizeof(valBuf), "%s tris  ·  %u clusters", visCompact, data.visibleClusters);
            drawStatRow(ry, "Visible Cut", valBuf, kColEmerald);
            ry += 18;

            std::snprintf(
                valBuf, sizeof(valBuf), "HW:%u  SW:%u  M:%u  B:%u",
                data.hwClusters, data.swClusters, data.maskClusters, data.blendClusters);
            drawStatRow(ry, "Cluster Split", valBuf);
            ry += 18;

            std::snprintf(valBuf, sizeof(valBuf), "F/Cone:%u  HZB:%u", data.culledFrustumCone, data.culledHzb);
            drawStatRow(ry, "Culled", valBuf, kColAmber);
            ry += 18;
        } else {
            drawStatRow(ry, "Visible Cut", "collecting...", kColTextMuted);
            ry += 18;
        }

        if (data.eternaShadowStatsValid) {
            DrawHairline(dib, kStridePx, kRightX + kPadX, ry, kRightW - kPadX * 2, kColDivider);
            ry += 7;

            std::snprintf(
                valBuf, sizeof(valBuf), "hit %u/%u (dirty:%u)",
                data.eternaShadowCachedHits, data.eternaShadowReqPages, data.eternaShadowDirtyPages);
            drawStatRow(ry, "Sun Shadow Cache", valBuf);
            ry += 17;

            std::snprintf(
                valBuf, sizeof(valBuf), "%u/%u (d:%u f:%u) %u/%uL %uV",
                data.localShadowCachedHits, data.localShadowReqPages,
                data.localShadowDirtyPages, data.localShadowAllocFails,
                data.localShadowLights, data.localLightCount, data.localShadowViews);
            drawStatRow(ry, "Local Shadows", valBuf);
            ry += 17;

            std::snprintf(
                valBuf, sizeof(valBuf), "1k:%u  512:%u  256:%u  128:%u",
                data.localViews1024, data.localViews512, data.localViews256, data.localViews128);
            drawStatRow(ry, "Shadow Views", valBuf, kColTextLabel);
        }
    } else {
        std::snprintf(valBuf, sizeof(valBuf), "%s  (%llu)", srcTrisCompact, static_cast<unsigned long long>(data.sourceTriangles));
        drawStatRow(ry, "Source Triangles", valBuf);
        ry += 22;

        std::snprintf(valBuf, sizeof(valBuf), "%u", data.instanceCount);
        drawStatRow(ry, "Instances", valBuf);
        ry += 22;

        std::snprintf(valBuf, sizeof(valBuf), "%u", data.groupOrMeshletCount);
        drawStatRow(ry, "Total Meshlets", valBuf);
        ry += 22;

        std::snprintf(valBuf, sizeof(valBuf), "HW:%u  Mask:%u  Blend:%u", data.hwClusters, data.maskClusters, data.blendClusters);
        drawStatRow(ry, "Meshlet Split", valBuf);
    }

    // =========================================================================
    // CARD 3: Interactive Pipeline, Exposure & Shadow Controls (card chrome in m_staticBg)
    // =========================================================================
    cursorY = kCtrlY;
    int32_t cy = cursorY + 36;

    // Pre-format button labels
    const char* vsyncText = data.vsyncEnabled ? "VSync: ON" : "VSync: OFF";
    const char* cullText = data.cullingEnabled ? "Cull: ON" : "Cull: OFF";
    const char* hzbText = data.hzbEnabled ? "HZB: ON" : "HZB: OFF";
    const bool swOn = data.swRasterEnabled && data.swRasterSupported;
    const char* swText = swOn ? "SW: ON" : "SW: OFF";
    char viewBuf[96];
    std::snprintf(viewBuf, sizeof(viewBuf), "View: %s", data.viewModeName.c_str());
    char errBuf[32];
    std::snprintf(errBuf, sizeof(errBuf), "%.2f px", data.errorThresholdPx);

    char tmBuf[48];
    std::snprintf(tmBuf, sizeof(tmBuf), "TM: %s", data.tonemapOperatorName.c_str());
    const char* autoExpText = data.autoExposureEnabled ? "AutoExp: ON" : "AutoExp: OFF";
    const char* bloomText = data.bloomEnabled ? "Bloom: ON" : "Bloom: OFF";
    char evBuf[32];
    std::snprintf(evBuf, sizeof(evBuf), "%+.2f EV", data.exposureCompensationEv);
    char adapBuf[64]{};
    if (data.exposureTelemetryValid) {
        std::snprintf(adapBuf, sizeof(adapBuf), "Adap %.2fx  (EV %.1f)", data.exposureMultiplier, data.effectiveEv100);
    }

    char apBuf[32];
    if (data.cameraAperture >= 4.0f && std::abs(data.cameraAperture - std::round(data.cameraAperture)) < 0.05f) {
        std::snprintf(apBuf, sizeof(apBuf), "f/%.0f", data.cameraAperture);
    } else {
        std::snprintf(apBuf, sizeof(apBuf), "f/%.1f", data.cameraAperture);
    }
    char shBuf[32];
    PhysicalCameraExposure::FormatShutterSpeed(data.cameraShutterSpeed, shBuf, sizeof(shBuf));
    char isoBuf[32];
    std::snprintf(isoBuf, sizeof(isoBuf), "ISO %.0f", data.cameraIso);
    char camEvBuf[48];
    std::snprintf(
        camEvBuf, sizeof(camEvBuf),
        "%s EV %.1f",
        data.autoExposureEnabled ? "Base" : "Manual",
        data.cameraBaseEv100);

    char minEvBuf[32];
    std::snprintf(minEvBuf, sizeof(minEvBuf), "%.1f", data.autoExpMinEv100);
    char maxEvBuf[32];
    std::snprintf(maxEvBuf, sizeof(maxEvBuf), "%.1f", data.autoExpMaxEv100);
    char sunShBuf[40];
    std::snprintf(sunShBuf, sizeof(sunShBuf), "SunSh: %s", data.sunShadowQualityName.empty() ? "Off" : data.sunShadowQualityName.c_str());
    char locShBuf[40];
    std::snprintf(locShBuf, sizeof(locShBuf), "LocSh: %s", data.localShadowQualityName.empty() ? "Off" : data.localShadowQualityName.c_str());
    const char* lightsText = data.localLightsEnabled ? "Lights: ON" : "Lights: OFF";
    const char* flashText = data.flashlightEnabled ? "Flash: ON" : "Flash: OFF";

    // Row 1: Raster / Culling / View / Error threshold
    int32_t bx = kMarginX + kPadX;
    bx += drawButton(
        OverlayButtonId::ToggleVSync, bx, cy, 86, kBtnH,
        data.vsyncEnabled ? ButtonStyle::AccentInfo : ButtonStyle::ActiveOn,
        vsyncText) + kBtnGap;
    bx += drawButton(
        OverlayButtonId::ToggleCulling, bx, cy, 82, kBtnH,
        data.cullingEnabled ? ButtonStyle::ActiveOn : ButtonStyle::ActiveOff,
        cullText) + kBtnGap;
    if (data.isEternaPoly) {
        bx += drawButton(
            OverlayButtonId::ToggleHzb, bx, cy, 78, kBtnH,
            data.hzbEnabled ? ButtonStyle::ActiveOn : ButtonStyle::ActiveOff,
            hzbText) + kBtnGap;
        bx += drawButton(
            OverlayButtonId::ToggleSwRaster, bx, cy, 72, kBtnH,
            swOn ? ButtonStyle::ActiveOn : ButtonStyle::ActiveOff,
            swText) + kBtnGap;
    }
    bx += drawButton(
        OverlayButtonId::CycleViewMode, bx, cy, 128, kBtnH,
        ButtonStyle::Neutral, viewBuf, 340) + 14;
    if (data.isEternaPoly) {
        bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "ERR") + 6;
        drawStepper(OverlayButtonId::ErrorMinus, OverlayButtonId::ErrorPlus, bx, cy, kBtnH, 60, errBuf);
    }
    cy += kBtnH + 7;

    // Row 2: HDR Tonemap, AutoExposure, Bloom, EV Comp
    bx = kMarginX + kPadX;
    bx += drawButton(
        OverlayButtonId::CycleTonemapper, bx, cy, 114, kBtnH,
        ButtonStyle::Neutral, tmBuf) + kBtnGap;
    bx += drawButton(
        OverlayButtonId::ToggleAutoExposure, bx, cy, 108, kBtnH,
        data.autoExposureEnabled ? ButtonStyle::ActiveOn : ButtonStyle::ActiveOff,
        autoExpText) + kBtnGap;
    bx += drawButton(
        OverlayButtonId::ToggleBloom, bx, cy, 92, kBtnH,
        data.bloomEnabled ? ButtonStyle::ActiveOn : ButtonStyle::ActiveOff,
        bloomText) + 14;
    bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "COMP") + 6;
    bx += drawStepper(OverlayButtonId::ExposureMinus, OverlayButtonId::ExposurePlus, bx, cy, kBtnH, 68, evBuf);
    if (data.exposureTelemetryValid) {
        drawTextAt(bx + 14, cy + 5, kColTextLabel, m_font, "%s", adapBuf);
    }
    cy += kBtnH + 7;

    // Row 3: Physical Camera Exposure (Aperture / Shutter / ISO / Reset)
    bx = kMarginX + kPadX;
    bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "AP") + 5;
    bx += drawStepper(OverlayButtonId::ApertureMinus, OverlayButtonId::AperturePlus, bx, cy, kBtnH, 48, apBuf) + 12;
    bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "SHUTTER") + 5;
    bx += drawStepper(OverlayButtonId::ShutterMinus, OverlayButtonId::ShutterPlus, bx, cy, kBtnH, 58, shBuf) + 12;
    bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "ISO") + 5;
    bx += drawStepper(OverlayButtonId::IsoMinus, OverlayButtonId::IsoPlus, bx, cy, kBtnH, 66, isoBuf) + 12;
    bx += drawButton(OverlayButtonId::ResetExposure, bx, cy, 62, kBtnH, ButtonStyle::Neutral, "Reset");
    drawTextAt(bx + 12, cy + 5, data.autoExposureEnabled ? kColTextLabel : kColTextPrimary, m_font, "%s", camEvBuf);
    cy += kBtnH + 7;

    // Row 4: Auto-Exposure EV100 Clamps + Shadows & Lighting Pills
    bx = kMarginX + kPadX;
    bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "MIN EV") + 5;
    bx += drawStepper(OverlayButtonId::AutoExpMinEvMinus, OverlayButtonId::AutoExpMinEvPlus, bx, cy, kBtnH, 42, minEvBuf) + 10;
    bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "MAX EV") + 5;
    bx += drawStepper(OverlayButtonId::AutoExpMaxEvMinus, OverlayButtonId::AutoExpMaxEvPlus, bx, cy, kBtnH, 42, maxEvBuf) + 12;
    if (data.isEternaPoly) {
        bx += drawButton(
            OverlayButtonId::CycleSunShadowQuality, bx, cy, 98, kBtnH,
            data.sunShadowsOn ? ButtonStyle::ActiveOn : ButtonStyle::ActiveOff,
            sunShBuf) + kBtnGap;
        bx += drawButton(
            OverlayButtonId::CycleLocalShadowQuality, bx, cy, 98, kBtnH,
            data.localShadowsOn ? ButtonStyle::ActiveOn : ButtonStyle::ActiveOff,
            locShBuf) + kBtnGap;
        bx += drawButton(
            OverlayButtonId::ToggleLocalLights, bx, cy, 90, kBtnH,
            data.localLightsEnabled ? ButtonStyle::ActiveOn : ButtonStyle::ActiveOff,
            lightsText) + kBtnGap;
        drawButton(
            OverlayButtonId::ToggleFlashlight, bx, cy, 82, kBtnH,
            data.flashlightEnabled ? ButtonStyle::ActiveOn : ButtonStyle::ActiveOff,
            flashText);
    }
    cy += kBtnH + 7;

    // Row 5: TAA & HUD controls (Density / Scale / Opacity)
    bx = kMarginX + kPadX;
    bx += drawButton(
        OverlayButtonId::TaaToggle, bx, cy, 86, kBtnH,
        data.taaEnabled ? ButtonStyle::ActiveOn : ButtonStyle::ActiveOff,
        taaText) + kBtnGap;
    bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "SHARP") + 5;
    bx += drawStepper(OverlayButtonId::TaaSharpenDown, OverlayButtonId::TaaSharpenUp, bx, cy, kBtnH, 46, sharpenBuf) + 14;
    bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "SCALE") + 5;
    bx += drawStepper(OverlayButtonId::HudScaleDown, OverlayButtonId::HudScaleUp, bx, cy, kBtnH, 48, scaleBuf) + 14;
    bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "ALPHA") + 5;
    bx += drawStepper(OverlayButtonId::HudAlphaDown, OverlayButtonId::HudAlphaUp, bx, cy, kBtnH, 44, alphaBuf) + 14;
    drawButton(OverlayButtonId::HudDensityCycle, bx, cy, 108, kBtnH, ButtonStyle::AccentInfo, hudBtnBuf);
    cy += kBtnH + 7;

    // Row 6: Ambient Occlusion & Contact Shadows tuning
    if (data.isEternaPoly) {
        char aoRadBuf[24], aoIntBuf[24], aoThkBuf[24], csDistBuf[24], csThkBuf[24];
        std::snprintf(aoRadBuf, sizeof(aoRadBuf), "%.2fm", data.aoRadius);
        std::snprintf(aoIntBuf, sizeof(aoIntBuf), "%.2f", data.aoIntensity);
        std::snprintf(aoThkBuf, sizeof(aoThkBuf), "%.2f", data.aoThickness);
        std::snprintf(csDistBuf, sizeof(csDistBuf), "%.2fm", data.contactShadowDistance);
        std::snprintf(csThkBuf, sizeof(csThkBuf), "%.2f", data.contactShadowThickness);

        bx = kMarginX + kPadX;
        bx += drawButton(
            OverlayButtonId::AoToggle, bx, cy, 70, kBtnH,
            data.enableAo ? ButtonStyle::ActiveOn : ButtonStyle::ActiveOff,
            data.enableAo ? "AO: ON" : "AO: OFF") + kBtnGap;
        bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "Radius") + 4;
        bx += drawStepper(OverlayButtonId::AoRadiusDown, OverlayButtonId::AoRadiusUp, bx, cy, kBtnH, 48, aoRadBuf) + 8;
        bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "Power") + 4;
        bx += drawStepper(OverlayButtonId::AoIntensityDown, OverlayButtonId::AoIntensityUp, bx, cy, kBtnH, 44, aoIntBuf) + 8;
        bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "Thick") + 4;
        bx += drawStepper(OverlayButtonId::AoThicknessDown, OverlayButtonId::AoThicknessUp, bx, cy, kBtnH, 44, aoThkBuf) + 12;

        bx += drawButton(
            OverlayButtonId::ContactShadowToggle, bx, cy, 76, kBtnH,
            data.enableContactShadows ? ButtonStyle::ActiveOn : ButtonStyle::ActiveOff,
            data.enableContactShadows ? "CS: ON" : "CS: OFF") + kBtnGap;
        bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "Dist") + 4;
        bx += drawStepper(OverlayButtonId::ContactShadowDistDown, OverlayButtonId::ContactShadowDistUp, bx, cy, kBtnH, 48, csDistBuf) + 8;
        bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "Thick") + 4;
        drawStepper(OverlayButtonId::ContactShadowThickDown, OverlayButtonId::ContactShadowThickUp, bx, cy, kBtnH, 44, csThkBuf);
        cy += kBtnH + 7;
    }

    // Row 7: TAA tuning (defaults: Min 0.04, Max 0.45, Clamp 1.50)
    {
        char minBuf[24], maxBuf[24], gammaBuf[24];
        std::snprintf(minBuf, sizeof(minBuf), "%.2f", data.taaFeedbackMin);
        std::snprintf(maxBuf, sizeof(maxBuf), "%.2f", data.taaFeedbackMax);
        std::snprintf(gammaBuf, sizeof(gammaBuf), "%.2f", data.taaVarianceGamma);

        bx = kMarginX + kPadX;
        bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "TAA TUNING:") + 8;
        bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "Min Blend") + 5;
        bx += drawStepper(OverlayButtonId::TaaFeedbackMinDown, OverlayButtonId::TaaFeedbackMinUp, bx, cy, kBtnH, 46, minBuf) + 12;
        bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "Max Blend") + 5;
        bx += drawStepper(OverlayButtonId::TaaFeedbackMaxDown, OverlayButtonId::TaaFeedbackMaxUp, bx, cy, kBtnH, 46, maxBuf) + 12;
        bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "Clamp Gamma") + 5;
        bx += drawStepper(OverlayButtonId::TaaVarianceGammaDown, OverlayButtonId::TaaVarianceGammaUp, bx, cy, kBtnH, 46, gammaBuf) + 18;
        if (data.isEternaPoly) {
            const char* aoResText = (data.aoResShift == 0u) ? "AO Res: FULL"
                                  : (data.aoResShift == 1u) ? "AO Res: HALF"
                                                            : "AO Res: QTR";
            drawButton(
                OverlayButtonId::AoHalfResToggle, bx, cy, 118, kBtnH,
                (data.aoResShift == 0u) ? ButtonStyle::ActiveOn : ButtonStyle::AccentInfo,
                aoResText);
        }
        cy += kBtnH + 7;
    }

    // Row 8: Dual-Path ReSTIR GI & ReSTIR Reflections controls
    if (data.isEternaPoly) {
        char giIntBuf[24], reflIntBuf[24];
        std::snprintf(giIntBuf, sizeof(giIntBuf), "%.2f", data.restirGiIntensity);
        std::snprintf(reflIntBuf, sizeof(reflIntBuf), "%.2f", data.restirReflIntensity);

        bx = kMarginX + kPadX;
        bx += drawButton(
            OverlayButtonId::RestirGiToggle, bx, cy, 110, kBtnH,
            data.enableRestirGi ? ButtonStyle::ActiveOn : ButtonStyle::ActiveOff,
            data.enableRestirGi ? "ReSTIR GI: ON" : "ReSTIR GI: OFF") + kBtnGap;
        bx += drawButton(
            OverlayButtonId::RestirReflToggle, bx, cy, 120, kBtnH,
            data.enableRestirReflections ? ButtonStyle::ActiveOn : ButtonStyle::ActiveOff,
            data.enableRestirReflections ? "ReSTIR Refl: ON" : "ReSTIR Refl: OFF") + kBtnGap;
        const char* restirResText = (data.restirResShift == 0u) ? "ReSTIR: FULL"
                                  : (data.restirResShift == 1u) ? "ReSTIR: HALF"
                                                                : "ReSTIR: QTR";
        bx += drawButton(
            OverlayButtonId::RestirResToggle, bx, cy, 108, kBtnH,
            (data.restirResShift == 0u) ? ButtonStyle::ActiveOn : ButtonStyle::AccentInfo,
            restirResText) + 10;
        bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "GI") + 4;
        bx += drawStepper(OverlayButtonId::RestirGiIntensityDown, OverlayButtonId::RestirGiIntensityUp, bx, cy, kBtnH, 44, giIntBuf) + 10;
        bx += drawTextAt(bx, cy + 5, kColTextLabel, m_smallFont, "Refl") + 4;
        bx += drawStepper(OverlayButtonId::RestirReflIntensityDown, OverlayButtonId::RestirReflIntensityUp, bx, cy, kBtnH, 44, reflIntBuf) + 12;
        drawTextAt(
            bx, cy + 5,
            data.dxrPathActive ? MakeRgba(52, 211, 153, 255) : MakeRgba(56, 189, 248, 255),
            m_smallFont,
            data.dxrPathActive ? "PATH: DXR 1.1+ RQ" : "PATH: GPU Hi-Z CS");
    }

    // Flush ALL batched GDI text spans in a single GdiFlush() + fast integer blend pass
    flushTextSpans();

    m_panelWidth = kWidth;
    m_panelHeight = std::clamp<uint32_t>(kFullPanelH, 1u, kHeight);
    ++m_overlayVersion;
}

void DebugOverlay::Render(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    ID3D12Resource* ldrResource,
    uint32_t ldrUavIndex,
    uint32_t screenWidth,
    uint32_t screenHeight,
    uint32_t backBufferIndex,
    const OverlayUiData& data) {
    if (!m_initialized || !m_enabled || !m_pipelineState || !m_textureAllocation ||
        backBufferIndex >= kUploadBufferCount || !ldrResource) {
        return;
    }

    // Always push latest sample to the sparkline ring buffer (1 float write, ~1 ns).
    const float sampleMs = data.gpuTimingsValid
        ? static_cast<float>(data.gpuFrameMs)
        : data.cpuFrameMs;
    if (sampleMs > 0.0f) {
        m_frameTimeHistory[m_historyIndex] = sampleMs;
        m_historyIndex = (m_historyIndex + 1u) % kHistorySize;
        if (m_historyCount < kHistorySize) {
            ++m_historyCount;
        }
    }

    // Throttle CPU redraws to ~10 Hz (100 ms), or redraw immediately on hover/control change.
    const uint64_t nowMs = GetTickCount64();
    const uint64_t controlHash = ComputeControlHash(data);
    const bool needsRedraw =
        !m_hasRenderedOnce ||
        m_staticBgDirty ||
        m_staticBgIsEternaPoly != data.isEternaPoly ||
        m_staticBgDensity != m_density ||
        m_staticBgWidth != data.width ||
        m_staticBgHeight != data.height ||
        m_staticBgAdapter != data.adapterName ||
        controlHash != m_lastControlHash ||
        (nowMs - m_lastRedrawTickMs) >= 100ull;

    if (needsRedraw) {
        DrawUiToDib(data);
        m_lastControlHash = controlHash;
        m_lastRedrawTickMs = nowMs;
        m_hasRenderedOnce = true;
    }

    const uint32_t copyHeight = std::clamp(m_panelHeight, 1u, kHeight);
    const bool needsUpload = (m_uploadedVersion != m_overlayVersion) || (m_layout == D3D12_BARRIER_LAYOUT_UNDEFINED);

    if (needsUpload) {
        const uint8_t* srcRows = static_cast<const uint8_t*>(m_dibBits);
        uint8_t* dstRows = m_uploadMapped[backBufferIndex];
        for (uint32_t y = 0; y < copyHeight; ++y) {
            std::memcpy(
                dstRows + static_cast<size_t>(y) * kRowPitch,
                srcRows + static_cast<size_t>(y) * kRowPitch,
                static_cast<size_t>(kWidth) * kBytesPerPixel);
        }

        const bool fromUndefined = (m_layout == D3D12_BARRIER_LAYOUT_UNDEFINED);
        const D3D12_TEXTURE_BARRIER toCopyBarrier{
            .SyncBefore = fromUndefined ? D3D12_BARRIER_SYNC_NONE : D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .SyncAfter = D3D12_BARRIER_SYNC_COPY,
            .AccessBefore = fromUndefined ? D3D12_BARRIER_ACCESS_NO_ACCESS : D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            .AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST,
            .LayoutBefore = m_layout,
            .LayoutAfter = D3D12_BARRIER_LAYOUT_COPY_DEST,
            .pResource = m_textureAllocation->GetResource(),
            .Subresources = {
                .IndexOrFirstMipLevel = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                .NumMipLevels = 0,
                .FirstArraySlice = 0,
                .NumArraySlices = 0,
                .FirstPlane = 0,
                .NumPlanes = 0,
            },
            .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
        };
        const D3D12_BARRIER_GROUP toCopyGroup{
            .Type = D3D12_BARRIER_TYPE_TEXTURE,
            .NumBarriers = 1,
            .pTextureBarriers = &toCopyBarrier,
        };
        commandList->Barrier(1, &toCopyGroup);

        const D3D12_PLACED_SUBRESOURCE_FOOTPRINT srcFootprint{
            .Offset = 0,
            .Footprint = {
                .Format = kOverlayFormat,
                .Width = kWidth,
                .Height = kHeight,
                .Depth = 1,
                .RowPitch = kRowPitch,
            },
        };
        const D3D12_TEXTURE_COPY_LOCATION srcLocation{
            .pResource = m_uploadAllocations[backBufferIndex]->GetResource(),
            .Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            .PlacedFootprint = srcFootprint,
        };
        const D3D12_TEXTURE_COPY_LOCATION dstLocation{
            .pResource = m_textureAllocation->GetResource(),
            .Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            .SubresourceIndex = 0,
        };
        const D3D12_BOX copyBox{
            .left = 0,
            .top = 0,
            .front = 0,
            .right = kWidth,
            .bottom = copyHeight,
            .back = 1,
        };
        commandList->CopyTextureRegion(&dstLocation, 0, 0, 0, &srcLocation, &copyBox);

        const D3D12_TEXTURE_BARRIER postCopyBarriers[2] = {
            {
                .SyncBefore = D3D12_BARRIER_SYNC_COPY,
                .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                .AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST,
                .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                .LayoutBefore = D3D12_BARRIER_LAYOUT_COPY_DEST,
                .LayoutAfter = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                .pResource = m_textureAllocation->GetResource(),
                .Subresources = {
                    .IndexOrFirstMipLevel = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    .NumMipLevels = 0,
                    .FirstArraySlice = 0,
                    .NumArraySlices = 0,
                    .FirstPlane = 0,
                    .NumPlanes = 0,
                },
                .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
            },
            {
                .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                .LayoutBefore = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                .LayoutAfter = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                .pResource = ldrResource,
                .Subresources = {
                    .IndexOrFirstMipLevel = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    .NumMipLevels = 0,
                    .FirstArraySlice = 0,
                    .NumArraySlices = 0,
                    .FirstPlane = 0,
                    .NumPlanes = 0,
                },
                .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
            },
        };
        const D3D12_BARRIER_GROUP postCopyGroup{
            .Type = D3D12_BARRIER_TYPE_TEXTURE,
            .NumBarriers = 2,
            .pTextureBarriers = postCopyBarriers,
        };
        commandList->Barrier(1, &postCopyGroup);
        m_layout = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
        m_uploadedVersion = m_overlayVersion;
    } else {
        const D3D12_TEXTURE_BARRIER ldrBarrier{
            .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .LayoutBefore = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            .LayoutAfter = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            .pResource = ldrResource,
            .Subresources = {
                .IndexOrFirstMipLevel = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                .NumMipLevels = 0,
                .FirstArraySlice = 0,
                .NumArraySlices = 0,
                .FirstPlane = 0,
                .NumPlanes = 0,
            },
            .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
        };
        const D3D12_BARRIER_GROUP ldrGroup{
            .Type = D3D12_BARRIER_TYPE_TEXTURE,
            .NumBarriers = 1,
            .pTextureBarriers = &ldrBarrier,
        };
        commandList->Barrier(1, &ldrGroup);
    }

    const uint32_t panelW = std::clamp(m_panelWidth, 1u, kWidth);
    const uint32_t panelH = std::clamp(m_panelHeight, 1u, kHeight);
    const uint32_t dstW = std::max(1u, static_cast<uint32_t>(std::lround(static_cast<float>(panelW) * m_scale)));
    const uint32_t dstH = std::max(1u, static_cast<uint32_t>(std::lround(static_cast<float>(panelH) * m_scale)));
    const uint32_t alphaU8 = static_cast<uint32_t>(std::clamp(static_cast<int32_t>(std::lround(m_panelAlpha * 255.0f)), 0, 255));

    const DebugOverlayRootConstants rootConstants{
        .ldrUavIndex = ldrUavIndex,
        .overlaySrvIndex = m_srvIndex,
        .screenWidth = screenWidth,
        .screenHeight = screenHeight,
        .overlayWidth = kWidth,
        .overlayHeight = kHeight,
        .originX = kOriginX,
        .originY = kOriginY,
        .panelWidth = panelW,
        .panelHeight = panelH,
        .panelAlpha = alphaU8,
        .dstWidth = dstW,
        .dstHeight = dstH,
        .reserved = {},
    };

    commandList->SetComputeRootSignature(rootSignature);
    commandList->SetPipelineState(m_pipelineState.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &rootConstants, 0);
    commandList->Dispatch((dstW + 7u) / 8u, (dstH + 7u) / 8u, 1);
}
