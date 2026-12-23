#pragma once

static const uint kHdrHistogramBins = 256u;
static const float kHdrMinAutoExposure = 0.0625f; // -4 EV relative to base Sunny 16
static const float kHdrMaxAutoExposure = 16.0f;   // +4 EV relative to base Sunny 16

static const uint kAutoExposureFlagEnabled     = 1u << 0u;
static const uint kAutoExposureFlagSnapInstant = 1u << 1u;

static const uint kTonemapFlagBypass      = 1u << 0u;
static const uint kTonemapFlagEnableBloom = 1u << 1u;

static const uint kTonemapOpAgx        = 0u;
static const uint kTonemapOpAgxPunchy  = 1u;
static const uint kTonemapOpPbrNeutral = 2u;
static const uint kTonemapOpAcesFitted = 3u;

struct GpuExposureState {
    float adaptedLuminance;
    float exposureMultiplier;
    float targetLuminance;
    uint  initialized;
    float effectiveEv100;
    uint  validPixelWeight;
    uint  reserved0;
    uint  reserved1;
};

float Rec709Luminance(float3 rgb) {
    return dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));
}
