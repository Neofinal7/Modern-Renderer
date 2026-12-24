#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string_view>

enum class ShadowQuality : uint32_t {
    Off = 0,
    Low,
    Medium,
    High,
    Ultra,
    Eterna,
    Count
};

enum ShadowFilterMode : uint32_t {
    kShadowFilterOff = 0u,
    kShadowFilterBilinear1 = 1u,
    kShadowFilterPcf4 = 2u,
    kShadowFilterPcf8 = 3u,
    kShadowFilterPcssHigh = 4u,
    kShadowFilterPcssEterna = 5u,
};

struct SunShadowTierConfig {
    uint32_t activeClipmapLevels = 0u;
    float baseClipmapExtent = 8.0f;
    float errorThresholdPx = 2.0f;
    int32_t pageMarginTexels = 6;
    uint32_t physicalPageBudget = 0u;
    uint32_t filterMode = kShadowFilterOff;
    float fadeStartRatio = 0.84f;
    float searchMaxWorld = 0.18f;
};

struct LocalShadowTierConfig {
    uint32_t maxShadowViews = 0u;
    float maxShadowDistance = 0.0f;
    float fadeStartRatio = 0.72f;
    float errorThresholdPx = 2.25f;
    int32_t pageMarginTexels = 4;
    uint32_t physicalPageBudget = 0u;
    uint32_t filterMode = kShadowFilterOff;
    uint32_t markStridePx = 2u;
    float tier1024Dist = 0.0f;
    float tier512Dist = 0.0f;
    float tier256Dist = 0.0f;
    uint32_t max1024Views = 0u;
    uint32_t max512Views = 0u;
    uint32_t max256Views = 0u;
    uint32_t pcssMinVirtualSize = 0u;
};

[[nodiscard]] inline const char* GetShadowQualityName(ShadowQuality quality) noexcept {
    switch (quality) {
    case ShadowQuality::Off:    return "Off";
    case ShadowQuality::Low:    return "Low";
    case ShadowQuality::Medium: return "Medium";
    case ShadowQuality::High:   return "High";
    case ShadowQuality::Ultra:  return "Ultra";
    case ShadowQuality::Eterna: return "Eterna";
    default:                    return "Unknown";
    }
}

[[nodiscard]] inline ShadowQuality NextShadowQuality(ShadowQuality quality) noexcept {
    const uint32_t next = (static_cast<uint32_t>(quality) + 1u) % static_cast<uint32_t>(ShadowQuality::Count);
    return static_cast<ShadowQuality>(next);
}

[[nodiscard]] inline bool ParseShadowQuality(std::wstring_view text, ShadowQuality& outQuality) noexcept {
    if (text == L"off" || text == L"0")         { outQuality = ShadowQuality::Off;    return true; }
    if (text == L"low" || text == L"1")         { outQuality = ShadowQuality::Low;    return true; }
    if (text == L"medium" || text == L"med" || text == L"2") { outQuality = ShadowQuality::Medium; return true; }
    if (text == L"high" || text == L"3")        { outQuality = ShadowQuality::High;   return true; }
    if (text == L"ultra" || text == L"4")       { outQuality = ShadowQuality::Ultra;  return true; }
    if (text == L"eterna" || text == L"epic" || text == L"5") { outQuality = ShadowQuality::Eterna; return true; }
    return false;
}

[[nodiscard]] inline constexpr SunShadowTierConfig GetSunShadowTierConfig(ShadowQuality quality) noexcept {
    constexpr std::array<SunShadowTierConfig, static_cast<size_t>(ShadowQuality::Count)> kTiers{{
        // Off
        {  0u,  0.0f, 0.0f,  0,    0u, kShadowFilterOff,        0.0f,  0.0f  },
        // Low: 8 clipmaps (~2048m total / ~1024m half), 1-tap hw 2x2 PCF, safe 512-page budget & margin
        {  8u, 16.0f, 3.25f, 3,  512u, kShadowFilterBilinear1,  0.84f, 0.0f  },
        // Medium: 9 clipmaps (~3072m total / ~1536m half), 4-tap rotated Vogel PCF
        {  9u, 12.0f, 2.75f, 4,  768u, kShadowFilterPcf4,       0.86f, 0.0f  },
        // High: 10 clipmaps (~5120m total / ~2560m half), 8-tap rotated Vogel PCF
        { 10u, 10.0f, 2.0f,  6, 1024u, kShadowFilterPcf8,       0.88f, 0.0f  },
        // Ultra: 11 clipmaps (~8192m total / ~4096m half), contact-hardening PCSS (8 blocker / 12 PCF)
        { 11u,  8.0f, 1.35f, 8, 1536u, kShadowFilterPcssHigh,   0.90f, 0.22f },
        // Eterna: 12 clipmaps (~16384m total / ~8192m half), full PCSS (12 blocker / 16 PCF)
        { 12u,  8.0f, 1.0f, 12, 2048u, kShadowFilterPcssEterna, 0.92f, 0.30f },
    }};
    const uint32_t idx = std::min(static_cast<uint32_t>(quality), static_cast<uint32_t>(ShadowQuality::Count) - 1u);
    return kTiers[idx];
}

[[nodiscard]] inline constexpr LocalShadowTierConfig GetLocalShadowTierConfig(ShadowQuality quality) noexcept {
    constexpr std::array<LocalShadowTierConfig, static_cast<size_t>(ShadowQuality::Count)> kTiers{{
        // Off
        {   0u,    0.0f, 0.0f,  0.0f, 0,    0u, kShadowFilterOff,        4u,  0.0f,  0.0f,  0.0f,  0u,  0u,   0u,    0u },
        // Low: up to 192 views (~32 point lights), 256->128 virtual res, 1-tap hw 2x2 PCF, 200m reach
        { 192u,  200.0f, 0.84f, 4.0f, 2,  512u, kShadowFilterBilinear1,  4u,  0.0f,  0.0f, 16.0f,  0u,  0u,  32u,    0u },
        // Medium: up to 288 views (~48 point lights), 512->256->128, 4-tap rotated Vogel PCF, 320m reach
        { 288u,  320.0f, 0.86f, 3.0f, 3,  768u, kShadowFilterPcf4,       3u,  0.0f, 18.0f, 36.0f,  0u, 18u,  54u,    0u },
        // High: up to 432 views (~72 point lights), 1024/512/256/128, PCSS on 1024px hero views (PCF4 below), 480m reach
        { 432u,  480.0f, 0.88f, 2.25f, 4, 1152u, kShadowFilterPcssHigh,  2u, 12.0f, 28.0f, 52.0f, 12u, 24u,  72u, 1024u },
        // Ultra: up to 528 views (~88 point lights), 1024/512/256/128, PCSS on >=512px views, 700m reach
        { 528u,  700.0f, 0.90f, 1.5f, 5, 1344u, kShadowFilterPcssHigh,   2u, 16.0f, 34.0f, 64.0f, 18u, 36u,  96u,  512u },
        // Eterna: up to 576 views (all 96 Bistro point lights!), 1024/512/256/128, full PCSS on >=256px views, 1024m reach
        { 576u, 1024.0f, 0.92f, 1.15f, 6, 1536u, kShadowFilterPcssEterna, 2u, 20.0f, 42.0f, 76.0f, 24u, 48u, 120u,  256u },
    }};
    const uint32_t idx = std::min(static_cast<uint32_t>(quality), static_cast<uint32_t>(ShadowQuality::Count) - 1u);
    return kTiers[idx];
}

// Smoothstep distance shadow fade: 1.0 within fadeStart, ramping smoothly to 0.0 at maxShadowDistance.
[[nodiscard]] inline float ComputeLocalShadowDistanceFade(const LocalShadowTierConfig& tier, float camDist) noexcept {
    if (tier.maxShadowDistance <= 0.0f || tier.maxShadowViews == 0u) {
        return 0.0f;
    }
    const float fadeStart = tier.maxShadowDistance * std::clamp(tier.fadeStartRatio, 0.05f, 0.98f);
    if (camDist <= fadeStart) {
        return 1.0f;
    }
    if (camDist >= tier.maxShadowDistance) {
        return 0.0f;
    }
    const float t = (camDist - fadeStart) / std::max(tier.maxShadowDistance - fadeStart, 1e-4f);
    const float s = t * t * (3.0f - 2.0f * t);
    return 1.0f - s;
}

// Select per-light virtual shadow resolution (128, 256, 512, or 1024) with +/-15% hysteresis.
[[nodiscard]] inline uint32_t SelectLocalShadowVirtualSize(
    const LocalShadowTierConfig& tier,
    float camDist,
    float lightRange,
    uint32_t prevVirtualSize) noexcept {
    if (tier.maxShadowViews == 0u) {
        return 0u;
    }
    // Scale effective distance slightly down for very wide-range lights so hero fixtures stay sharp.
    const float rangeScale = std::clamp(12.0f / std::max(lightRange, 6.0f), 0.70f, 1.35f);
    const float effDist = camDist * rangeScale;

    auto thresholdWithHysteresis = [&](float baseDist, uint32_t higherSize) noexcept -> float {
        if (baseDist <= 0.0f) {
            return -1.0f;
        }
        if (prevVirtualSize == 0u) {
            return baseDist;
        }
        // Keep higher resolution a bit longer before dropping down; require closer before stepping up.
        return (prevVirtualSize >= higherSize) ? (baseDist * 1.15f) : (baseDist * 0.85f);
    };

    if (tier.tier1024Dist > 0.0f && effDist <= thresholdWithHysteresis(tier.tier1024Dist, 1024u)) {
        return 1024u;
    }
    if (tier.tier512Dist > 0.0f && effDist <= thresholdWithHysteresis(tier.tier512Dist, 512u)) {
        return 512u;
    }
    if (tier.tier256Dist > 0.0f && effDist <= thresholdWithHysteresis(tier.tier256Dist, 256u)) {
        return 256u;
    }
    return 128u;
}
