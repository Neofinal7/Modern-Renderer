#pragma once

#include "scene_constants.hlsli"

// Sebastien Hillaire (EGSR 2020) Earth atmosphere parameters (km / km^-1)
static const float kPlanetRadiusKm = 6360.0f;
static const float kAtmosphereTopRadiusKm = 6460.0f;
static const float kRayleighScaleHeightKm = 8.0f;
static const float kMieScaleHeightKm = 1.2f;
static const float kOzoneCenterAltitudeKm = 25.0f;
static const float kOzoneHalfWidthKm = 15.0f;

static const float3 kRayleighScattering = float3(0.005802f, 0.013558f, 0.033100f);
static const float3 kMieScattering = float3(0.003996f, 0.003996f, 0.003996f);
static const float3 kMieAbsorption = float3(0.000440f, 0.000440f, 0.000440f);
static const float3 kMieExtinction = float3(0.004436f, 0.004436f, 0.004436f);
static const float3 kOzoneAbsorption = float3(0.000650f, 0.001881f, 0.000085f);

static const float kTransmittanceLutWidth = 256.0f;
static const float kTransmittanceLutHeight = 64.0f;

float FromUnitToSubUvs(float u, float resolution) {
    return 0.5f / resolution + u * (1.0f - 1.0f / resolution);
}

float FromSubUvsToUnit(float u, float resolution) {
    return (u - 0.5f / resolution) * (resolution / (resolution - 1.0f));
}

float GetAtmosphereObserverRadiusKm(float cameraWorldY) {
    // Scene coordinates are in meters; clamp observer inside [2m, 99km] above planet surface.
    const float altitudeKm = clamp(max(cameraWorldY, 2.0f) * 0.001f, 0.002f, 99.0f);
    return kPlanetRadiusKm + altitudeKm;
}

float GetHorizonCosZenith(float r) {
    const float rho = sqrt(max(0.0f, r * r - kPlanetRadiusKm * kPlanetRadiusKm));
    return -rho / max(r, kPlanetRadiusKm);
}

float2 TransmittanceLutParamsToUv(float r, float mu) {
    const float clampedR = clamp(r, kPlanetRadiusKm, kAtmosphereTopRadiusKm);
    const float H = sqrt(kAtmosphereTopRadiusKm * kAtmosphereTopRadiusKm - kPlanetRadiusKm * kPlanetRadiusKm);
    const float rho = sqrt(max(0.0f, clampedR * clampedR - kPlanetRadiusKm * kPlanetRadiusKm));

    const float discriminant = clampedR * clampedR * (mu * mu - 1.0f) + kAtmosphereTopRadiusKm * kAtmosphereTopRadiusKm;
    const float d = max(0.0f, -clampedR * mu + sqrt(max(0.0f, discriminant)));

    const float dMin = kAtmosphereTopRadiusKm - clampedR;
    const float dMax = rho + H;
    const float xMu = saturate((d - dMin) / max(dMax - dMin, 1e-6f));
    const float xR = saturate(rho / H);

    return float2(
        FromUnitToSubUvs(xMu, kTransmittanceLutWidth),
        FromUnitToSubUvs(xR, kTransmittanceLutHeight));
}

void UvToTransmittanceLutParams(float2 uv, out float r, out float mu) {
    const float xMu = FromSubUvsToUnit(uv.x, kTransmittanceLutWidth);
    const float xR = FromSubUvsToUnit(uv.y, kTransmittanceLutHeight);

    const float H = sqrt(kAtmosphereTopRadiusKm * kAtmosphereTopRadiusKm - kPlanetRadiusKm * kPlanetRadiusKm);
    const float rho = H * xR;
    r = sqrt(rho * rho + kPlanetRadiusKm * kPlanetRadiusKm);

    const float dMin = kAtmosphereTopRadiusKm - r;
    const float dMax = rho + H;
    const float d = dMin + xMu * (dMax - dMin);
    mu = (d <= 0.0f) ? 1.0f : clamp((H * H - rho * rho - d * d) / (2.0f * r * d), -1.0f, 1.0f);
}

float3 SampleTransmittanceLut(uint lutSrvIndex, uint samplerIndex, float r, float mu) {
    Texture2D<float4> lut = ResourceDescriptorHeap[lutSrvIndex];
    SamplerState samp = SamplerDescriptorHeap[samplerIndex];
    const float2 uv = TransmittanceLutParamsToUv(r, mu);
    return lut.SampleLevel(samp, uv, 0.0f).rgb;
}

float3 EvaluateSunTransmittance(uint lutSrvIndex, uint samplerIndex, float r, float sunMu, float sunAngularRadius) {
    const float muHorizon = GetHorizonCosZenith(r);
    const float horizonVisibility = smoothstep(muHorizon - sunAngularRadius, muHorizon + sunAngularRadius, sunMu);
    return SampleTransmittanceLut(lutSrvIndex, samplerIndex, r, sunMu) * horizonVisibility;
}

float3 ClosestPointOnSunDiscPrecomp(float3 reflDir, float3 sunDir, float cosRadius, float sinRadius) {
    const float cosAngle = dot(reflDir, sunDir);
    if (cosAngle >= cosRadius) {
        return reflDir;
    }

    const float3 perp = reflDir - sunDir * cosAngle;
    const float perpLenSq = dot(perp, perp);
    if (perpLenSq > 1e-12f) {
        return normalize(sunDir * cosRadius + (perp * rsqrt(perpLenSq)) * sinRadius);
    }
    return sunDir;
}

float3 ClosestPointOnSunDisc(float3 reflDir, float3 sunDir, float sunAngularRadius) {
    return ClosestPointOnSunDiscPrecomp(reflDir, sunDir, cos(sunAngularRadius), sin(sunAngularRadius));
}

float E_FON_Approx(float mu, float roughness, float AF) {
    const float x = saturate(1.0f - mu);
    const float g = x * (0.0571085289f + x * (0.491881867f + x * (-0.332181442f + x * 0.0714429953f)));
    return AF * (1.0f + roughness * g);
}

// Portsmouth et al. (2025) / OpenPBR Energy-Preserving Oren-Nayar (EON)
float3 EvaluateEonDiffuse(float3 albedo, float roughness, float ndotv, float ndotl, float ldotv) {
    const float constant1 = 0.5f - 2.0f / (3.0f * PI);
    const float constant2 = 2.0f / 3.0f - 28.0f / (15.0f * PI);

    const float r = saturate(roughness);
    const float AF = 1.0f / (1.0f + constant1 * r);

    const float s = ldotv - ndotl * ndotv;
    const float t = (s > 0.0f) ? max(max(ndotl, ndotv), 1e-6f) : 1.0f;
    const float3 f_ss = (albedo / PI) * AF * max(1.0f + r * (s / t), 0.0f);

    const float E_o = E_FON_Approx(ndotv, r, AF);
    const float E_i = E_FON_Approx(ndotl, r, AF);
    const float E_avg = AF * (1.0f + r * constant2);
    const float3 rho_ms = (albedo * albedo * E_avg) / max(1.0f - albedo * (1.0f - E_avg), 1e-6f);
    const float3 f_ms = (rho_ms / PI) * saturate(1.0f - E_o) * saturate(1.0f - E_i) / max(1.0f - E_avg, 1e-6f);

    return f_ss + f_ms;
}
