#include "atmosphere_common.hlsli"

cbuffer RootConstants : register(b0) {
    uint  sceneCbvIndex;
    uint3 reserved0;
    uint4 reserved1;
    uint4 reserved2;
    uint4 reserved3;
};

struct SkyVertex {
    float4 position : SV_Position;
    float2 ndc      : TEXCOORD0;
};

[outputtopology("triangle")]
[numthreads(3, 1, 1)]
void MSMain(
    uint gtid : SV_GroupThreadID,
    out vertices SkyVertex verts[3],
    out indices uint3 tris[1])
{
    SetMeshOutputCounts(3, 1);

    const float2 uv = float2((gtid << 1) & 2, gtid & 2);
    const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    // Infinite Reverse-Z far plane sits at z_ndc = 0.0f; PSO uses DepthFunc = EQUAL with DepthWrite = ZERO.
    verts[gtid].position = float4(ndc, 0.0f, 1.0f);
    verts[gtid].ndc = ndc;

    if (gtid == 0u) {
        tris[0] = uint3(0u, 1u, 2u);
    }
}

float RayleighPhase(float cosTheta) {
    return (3.0f / (16.0f * PI)) * (1.0f + cosTheta * cosTheta);
}

float CornetteShanksMiePhase(float cosTheta, float g) {
    const float g2 = g * g;
    const float denom = max(1.0f + g2 - 2.0f * g * cosTheta, 1e-4f);
    return (3.0f / (8.0f * PI)) * ((1.0f - g2) * (1.0f + cosTheta * cosTheta)) / ((2.0f + g2) * denom * sqrt(denom));
}

float HenyeyGreensteinPhase(float cosTheta, float g) {
    const float g2 = g * g;
    const float denom = max(1.0f + g2 - 2.0f * g * cosTheta, 1e-4f);
    return (1.0f - g2) / (4.0f * PI * denom * sqrt(denom));
}

bool RayIntersectsPlanet(float r, float mu) {
    const float discriminant = r * r * (mu * mu - 1.0f) + kPlanetRadiusKm * kPlanetRadiusKm;
    return (mu < 0.0f) && (discriminant >= 0.0f);
}

float RaySphereExitDistance(float r, float mu, float radius) {
    const float discriminant = r * r * (mu * mu - 1.0f) + radius * radius;
    return max(0.0f, -r * mu + sqrt(max(0.0f, discriminant)));
}

float RayPlanetHitDistance(float r, float mu) {
    const float discriminant = r * r * (mu * mu - 1.0f) + kPlanetRadiusKm * kPlanetRadiusKm;
    if (mu >= 0.0f || discriminant < 0.0f) {
        return -1.0f;
    }
    return max(0.0f, -r * mu - sqrt(discriminant));
}

float3 IntegrateSkyScattering(
    uint lutSrvIndex,
    uint samplerIndex,
    float r,
    float mu,
    float cosRaySun,
    float sunMu,
    float3 sunIlluminanceToa,
    float3 atmosphereScales,
    out bool hitGround,
    out float3 outViewTransmittance)
{
    const float groundDist = RayPlanetHitDistance(r, mu);
    hitGround = (groundDist >= 0.0f);
    const float maxDist = hitGround ? groundDist : RaySphereExitDistance(r, mu, kAtmosphereTopRadiusKm);

    const float phaseR = RayleighPhase(cosRaySun);
    // Dual-lobe Mie phase: broad aerosol haze + sharp circumsolar aureole (normalized convex combination).
    const float phaseM = 0.65f * CornetteShanksMiePhase(cosRaySun, 0.76f) + 0.35f * HenyeyGreensteinPhase(cosRaySun, 0.985f);
    const float phaseIso = 1.0f / (4.0f * PI);

    static const uint kSkySteps = 20u;
    const float invSteps = 1.0f / float(kSkySteps);

    float3 inScatter = float3(0.0f, 0.0f, 0.0f);
    float3 opticalDepth = float3(0.0f, 0.0f, 0.0f);

    for (uint i = 0u; i < kSkySteps; ++i) {
        // Quadratic step distribution concentrates samples near sea level where Mie/Rayleigh density peaks.
        const float f0 = float(i) * invSteps;
        const float f1 = float(i + 1u) * invSteps;
        const float t0 = maxDist * f0 * f0;
        const float t1 = maxDist * f1 * f1;
        const float dt = t1 - t0;
        const float t = 0.5f * (t0 + t1);

        const float sampleR = sqrt(max(kPlanetRadiusKm * kPlanetRadiusKm, r * r + t * t + 2.0f * r * mu * t));
        const float altitudeKm = max(0.0f, sampleR - kPlanetRadiusKm);

        const float densityR = exp(-altitudeKm / kRayleighScaleHeightKm) * atmosphereScales.x;
        const float densityM = exp(-altitudeKm / kMieScaleHeightKm) * atmosphereScales.y;
        const float densityO = max(0.0f, 1.0f - abs(altitudeKm - kOzoneCenterAltitudeKm) / kOzoneHalfWidthKm) * atmosphereScales.z;

        const float3 sigmaS = kRayleighScattering * densityR + kMieScattering * densityM;
        const float3 sigmaT = kRayleighScattering * densityR + kMieExtinction * densityM + kOzoneAbsorption * densityO;

        const float3 stepTransmittance = exp(-sigmaT * dt);
        const float3 viewTransmittance = exp(-opticalDepth);

        const float muSunAtSample = clamp((r * sunMu + t * cosRaySun) / max(sampleR, kPlanetRadiusKm), -1.0f, 1.0f);
        const float3 sunTransmittance = RayIntersectsPlanet(sampleR, muSunAtSample)
            ? float3(0.0f, 0.0f, 0.0f)
            : SampleTransmittanceLut(lutSrvIndex, samplerIndex, sampleR, muSunAtSample);

        const float3 zenithTransmittance = SampleTransmittanceLut(lutSrvIndex, samplerIndex, sampleR, 1.0f);

        const float3 singleScatter = (kRayleighScattering * (densityR * phaseR) + kMieScattering * (densityM * phaseM)) * sunTransmittance;
        const float3 multiScatter = sigmaS * (phaseIso * 0.65f * max(muSunAtSample + 0.25f, 0.0f)) * zenithTransmittance;

        // Exact exponential step integration (Hillaire EGSR 2020, Eq. 7) with thin-air limit -> dt
        const float3 stepIntegral = select(
            sigmaT > 1e-6f,
            (1.0f - stepTransmittance) / max(sigmaT, 1e-6f),
            float3(dt, dt, dt));
        inScatter += sunIlluminanceToa * (singleScatter + multiScatter) * viewTransmittance * stepIntegral;

        opticalDepth += sigmaT * dt;
    }

    outViewTransmittance = exp(-opticalDepth);
    return inScatter;
}

float4 PSMain(SkyVertex input) : SV_Target0 {
    ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[sceneCbvIndex];

    // Reconstruct world-space view ray from Infinite Reverse-Z near plane (z_ndc = 1.0f).
    const float4 worldNear = mul(float4(input.ndc.x, input.ndc.y, 1.0f, 1.0f), scene.invViewProj);
    const float3 worldNearPos = worldNear.xyz / max(abs(worldNear.w), 1e-6f);
    const float3 rayDir = normalize(worldNearPos - scene.cameraPos.xyz);
    const float3 sunDir = normalize(scene.sun.sunDirection);

    const float observerRadiusKm = GetAtmosphereObserverRadiusKm(scene.cameraPos.y);
    const float mu = rayDir.y;
    const float cosRaySun = dot(rayDir, sunDir);
    const float3 sunIlluminanceToa = scene.sun.sunIlluminanceLux * scene.sun.sunColor;

    bool hitGround = false;
    float3 viewTransmittance = float3(1.0f, 1.0f, 1.0f);
    float3 skyRadianceNits = IntegrateSkyScattering(
        scene.transmittanceLutSrvIndex,
        scene.linearClampSamplerIndex,
        observerRadiusKm,
        mu,
        cosRaySun,
        sunDir.y,
        sunIlluminanceToa,
        scene.atmosphereScales.xyz,
        hitGround,
        viewTransmittance);

    // Compute pixel derivatives before branching so fwidth() is quad-uniform.
    const float theta = 2.0f * asin(clamp(0.5f * length(rayDir - sunDir), 0.0f, 1.0f));
    const float pixelAngleWidth = max(fwidth(theta), 1e-5f);
    const float horizonDeltaMu = max(fwidth(mu), 1e-5f);

    if (hitGround) {
        const float3 groundSunT = EvaluateSunTransmittance(
            scene.transmittanceLutSrvIndex,
            scene.linearClampSamplerIndex,
            observerRadiusKm,
            sunDir.y,
            scene.sun.sunAngularRadius);
        const float3 groundAlbedo = float3(0.10f, 0.095f, 0.09f);
        const float sunHeightFactor = saturate(sunDir.y * 2.0f + 0.12f);
        const float3 groundDirectNits = (groundAlbedo / PI) * (sunIlluminanceToa * groundSunT * max(sunDir.y, 0.0f));
        const float3 groundSkyFillNits = groundAlbedo * (float3(3000.0f, 3800.0f, 4800.0f) * sunHeightFactor);
        skyRadianceNits += (groundDirectNits + groundSkyFillNits) * viewTransmittance;
    } else if (cosRaySun > 0.0f) {
        // Physical Sun Disc with exact angular radius, Eddington limb darkening, and Transmittance LUT tint
        const float sunRadius = max(scene.sun.sunAngularRadius, 1e-4f);
        const float discMask = 1.0f - smoothstep(sunRadius - pixelAngleWidth * 0.5f, sunRadius + pixelAngleWidth * 0.5f, theta);

        if (discMask > 0.0f) {
            const float rNorm = saturate(theta / sunRadius);
            const float muDisc = sqrt(saturate(1.0f - rNorm * rNorm));
            const float limbDarkening = 0.5f + 0.75f * muDisc;

            const float halfSin = sin(0.5f * sunRadius);
            const float omegaSun = max(4.0f * PI * halfSin * halfSin, 1e-9f);
            const float3 discTransmittance = SampleTransmittanceLut(
                scene.transmittanceLutSrvIndex,
                scene.linearClampSamplerIndex,
                observerRadiusKm,
                mu);

            const float muHorizon = GetHorizonCosZenith(observerRadiusKm);
            const float horizonClip = smoothstep(muHorizon, muHorizon + horizonDeltaMu, mu);
            const float3 sunDiscNits = (sunIlluminanceToa / omegaSun) * discTransmittance * limbDarkening;
            skyRadianceNits += sunDiscNits * discMask * horizonClip;
        }
    }

    const float3 preExposed = min(max(skyRadianceNits, 0.0f) * scene.preExposure, kFp16SafeMax);
    return float4(preExposed, 1.0f);
}
