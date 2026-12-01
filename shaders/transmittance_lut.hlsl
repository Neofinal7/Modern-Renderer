#include "atmosphere_common.hlsli"

cbuffer RootConstants : register(b0) {
    uint  lutUavIndex;
    uint  width;
    uint  height;
    float rayleighScale;
    float mieScale;
    float ozoneScale;
    uint2 reserved0;
    uint4 reserved1;
    uint4 reserved2;
};

static const uint kTransmittanceSampleCount = 40u;

float3 ComputeTransmittanceToTopAtmosphere(float r, float mu) {
    const float discriminant = r * r * (mu * mu - 1.0f) + kAtmosphereTopRadiusKm * kAtmosphereTopRadiusKm;
    const float rayLength = max(0.0f, -r * mu + sqrt(max(0.0f, discriminant)));
    const float dt = rayLength / float(kTransmittanceSampleCount);

    float3 opticalDepth = float3(0.0f, 0.0f, 0.0f);
    for (uint i = 0u; i < kTransmittanceSampleCount; ++i) {
        const float t = (float(i) + 0.5f) * dt;
        const float sampleR = sqrt(max(kPlanetRadiusKm * kPlanetRadiusKm, r * r + t * t + 2.0f * r * mu * t));
        const float altitudeKm = max(0.0f, sampleR - kPlanetRadiusKm);

        const float rayleighDensity = exp(-altitudeKm / kRayleighScaleHeightKm) * rayleighScale;
        const float mieDensity = exp(-altitudeKm / kMieScaleHeightKm) * mieScale;
        const float ozoneDensity = max(0.0f, 1.0f - abs(altitudeKm - kOzoneCenterAltitudeKm) / kOzoneHalfWidthKm) * ozoneScale;

        const float3 extinction =
            kRayleighScattering * rayleighDensity +
            kMieExtinction * mieDensity +
            kOzoneAbsorption * ozoneDensity;
        opticalDepth += extinction * dt;
    }

    return exp(-opticalDepth);
}

[numthreads(8, 8, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= width || dtid.y >= height) {
        return;
    }

    const float2 uv = (float2(dtid.xy) + 0.5f) / float2(width, height);
    float r = 0.0f;
    float mu = 0.0f;
    UvToTransmittanceLutParams(uv, r, mu);

    const float3 transmittance = ComputeTransmittanceToTopAtmosphere(r, mu);
    RWTexture2D<float4> lutOutput = ResourceDescriptorHeap[lutUavIndex];
    lutOutput[dtid.xy] = float4(transmittance, 1.0f);
}
