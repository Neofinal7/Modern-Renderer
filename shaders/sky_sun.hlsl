#include "atmosphere_common.hlsli"

cbuffer RootConstants : register(b0) {
    uint  sceneCbvIndex;
    uint  skyViewLutIndex;
    uint2 reserved0;
    uint4 reserved1;
    uint4 reserved2;
    uint4 reserved3;
};

static const float kSkyLutScale = 1e-3f;
static const float kSkyLutWidth = 256.0f;
static const float kSkyLutHeight = 128.0f;
static const float kSkyLutHalfH = 64.0f;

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

float RayPlanetHitDistanceClamped(float r, float mu) {
    const float discriminant = r * r * (mu * mu - 1.0f) + kPlanetRadiusKm * kPlanetRadiusKm;
    return max(0.0f, -r * mu - sqrt(max(0.0f, discriminant)));
}

void IntegrateSkyScatteringSplit(
    uint lutSrvIndex,
    uint samplerIndex,
    float r,
    float mu,
    float cosRaySun,
    float sunMu,
    float3 sunIlluminanceToa,
    float3 atmosphereScales,
    bool hitGround,
    out float3 outBaseInScatter,
    out float3 outMieInScatter,
    out float3 outViewTransmittance)
{
    const float maxDist = hitGround
        ? RayPlanetHitDistanceClamped(r, mu)
        : RaySphereExitDistance(r, mu, kAtmosphereTopRadiusKm);

    const float phaseR = RayleighPhase(cosRaySun);
    const float phaseIso = 1.0f / (4.0f * PI);

    static const uint kSkySteps = 20u;
    const float invSteps = 1.0f / float(kSkySteps);
    static const float kInvRayleighH = 1.0f / kRayleighScaleHeightKm;
    static const float kInvMieH = 1.0f / kMieScaleHeightKm;
    static const float kInvOzoneHW = 1.0f / kOzoneHalfWidthKm;

    float3 baseInScatter = float3(0.0f, 0.0f, 0.0f);
    float3 mieInScatter = float3(0.0f, 0.0f, 0.0f);
    float3 viewTransmittance = float3(1.0f, 1.0f, 1.0f);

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

        const float densityR = exp(-altitudeKm * kInvRayleighH) * atmosphereScales.x;
        const float densityM = exp(-altitudeKm * kInvMieH) * atmosphereScales.y;
        const float densityO = max(0.0f, 1.0f - abs(altitudeKm - kOzoneCenterAltitudeKm) * kInvOzoneHW) * atmosphereScales.z;

        const float3 sigmaS = kRayleighScattering * densityR + kMieScattering * densityM;
        const float3 sigmaT = kRayleighScattering * densityR + kMieExtinction * densityM + kOzoneAbsorption * densityO;

        const float3 stepTransmittance = exp(-sigmaT * dt);

        const float muSunAtSample = clamp((r * sunMu + t * cosRaySun) / max(sampleR, kPlanetRadiusKm), -1.0f, 1.0f);
        const float3 sunTransmittance = RayIntersectsPlanet(sampleR, muSunAtSample)
            ? float3(0.0f, 0.0f, 0.0f)
            : SampleTransmittanceLut(lutSrvIndex, samplerIndex, sampleR, muSunAtSample);

        const float3 zenithTransmittance = SampleTransmittanceLut(lutSrvIndex, samplerIndex, sampleR, 1.0f);

        const float3 rayleighSingle = (kRayleighScattering * (densityR * phaseR)) * sunTransmittance;
        const float3 mieSingleBase = (kMieScattering * densityM) * sunTransmittance;
        const float3 multiScatter = sigmaS * (phaseIso * 0.65f * max(muSunAtSample + 0.25f, 0.0f)) * zenithTransmittance;

        // Exact exponential step integration (Hillaire EGSR 2020, Eq. 7) with thin-air limit -> dt
        const float3 stepIntegral = select(
            sigmaT > 1e-6f,
            (1.0f - stepTransmittance) / max(sigmaT, 1e-6f),
            float3(dt, dt, dt));
        const float3 weight = sunIlluminanceToa * viewTransmittance * stepIntegral;
        baseInScatter += (rayleighSingle + multiScatter) * weight;
        mieInScatter += mieSingleBase * weight;

        viewTransmittance *= stepTransmittance;
    }

    outBaseInScatter = baseInScatter;
    outMieInScatter = mieInScatter;
    outViewTransmittance = viewTransmittance;
}

// -----------------------------------------------------------------------------
// Precompute 256x128x2 Sky-View LUT split strictly at the horizon to avoid seam bleeding.
// Slice 0: Rayleigh + multi-scatter + ground radiance (scaled by kSkyLutScale).
// Slice 1: Un-phased Mie single-scattering (scaled by kSkyLutScale; exact phaseM evaluated per pixel).
// -----------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void SkyViewLutCS(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= uint(kSkyLutWidth) || dtid.y >= uint(kSkyLutHeight)) {
        return;
    }

    ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[sceneCbvIndex];
    RWTexture2DArray<float4> lutOut = ResourceDescriptorHeap[skyViewLutIndex];

    const float observerRadiusKm = GetAtmosphereObserverRadiusKm(scene.cameraPos.y);
    const float3 sunDir = normalize(scene.sun.sunDirection);
    const float sunMu = sunDir.y;
    const float sinSun = sqrt(saturate(1.0f - sunMu * sunMu));
    const float3 sunIlluminanceToa = scene.sun.sunIlluminanceLux * scene.sun.sunColor;

    const float muHorizon = GetHorizonCosZenith(observerRadiusKm);
    const float elevHorizon = asin(clamp(muHorizon, -1.0f, 1.0f));

    const float u = float(dtid.x) / (kSkyLutWidth - 1.0f);
    const float azimuth = u * PI;

    bool hitGround = false;
    float elev = elevHorizon;
    if (dtid.y < uint(kSkyLutHalfH)) {
        const float t = float(dtid.y) / (kSkyLutHalfH - 1.0f);
        elev = elevHorizon + t * t * (0.5f * PI - elevHorizon);
        hitGround = false;
    } else {
        const float t = float(dtid.y - uint(kSkyLutHalfH)) / (kSkyLutHalfH - 1.0f);
        elev = elevHorizon - t * t * (elevHorizon + 0.5f * PI);
        hitGround = true;
    }

    const float mu = sin(elev);
    const float cosElev = cos(elev);
    const float cosRaySun = clamp(mu * sunMu + cosElev * sinSun * cos(azimuth), -1.0f, 1.0f);

    float3 baseInScatter = float3(0.0f, 0.0f, 0.0f);
    float3 mieInScatter = float3(0.0f, 0.0f, 0.0f);
    float3 viewTransmittance = float3(1.0f, 1.0f, 1.0f);
    IntegrateSkyScatteringSplit(
        scene.transmittanceLutSrvIndex,
        scene.linearClampSamplerIndex,
        observerRadiusKm,
        mu,
        cosRaySun,
        sunMu,
        sunIlluminanceToa,
        scene.atmosphereScales.xyz,
        hitGround,
        baseInScatter,
        mieInScatter,
        viewTransmittance);

    if (hitGround) {
        const float3 groundSunT = EvaluateSunTransmittance(
            scene.transmittanceLutSrvIndex,
            scene.linearClampSamplerIndex,
            observerRadiusKm,
            sunMu,
            scene.sun.sunAngularRadius);
        const float3 groundAlbedo = float3(0.10f, 0.095f, 0.09f);
        const float sunHeightFactor = saturate(sunMu * 2.0f + 0.12f);
        const float3 groundDirectNits = (groundAlbedo / PI) * (sunIlluminanceToa * groundSunT * max(sunMu, 0.0f));
        const float groundSunScale = max(scene.sun.sunIlluminanceLux, 0.0f) * (1.0f / 120000.0f);
        const float3 groundSkyFillNits = groundAlbedo * (float3(3000.0f, 3800.0f, 4800.0f) * sunHeightFactor * groundSunScale);
        baseInScatter += (groundDirectNits + groundSkyFillNits) * viewTransmittance;
    }

    lutOut[uint3(dtid.xy, 0u)] = float4(min(max(baseInScatter, 0.0f) * kSkyLutScale, kFp16SafeMax), 1.0f);
    lutOut[uint3(dtid.xy, 1u)] = float4(min(max(mieInScatter, 0.0f) * kSkyLutScale, kFp16SafeMax), 1.0f);
}

float4 PSMain(SkyVertex input) : SV_Target0 {
    ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[sceneCbvIndex];
    Texture2DArray<float4> skyLut = ResourceDescriptorHeap[skyViewLutIndex];
    SamplerState linearClamp = SamplerDescriptorHeap[scene.linearClampSamplerIndex];

    // Reconstruct world-space view ray from Infinite Reverse-Z near plane (z_ndc = 1.0f).
    const float4 worldNear = mul(float4(input.ndc.x, input.ndc.y, 1.0f, 1.0f), scene.invViewProj);
    const float3 worldNearPos = worldNear.xyz / max(abs(worldNear.w), 1e-6f);
    const float3 rayDir = normalize(worldNearPos - scene.cameraPos.xyz);
    const float3 sunDir = normalize(scene.sun.sunDirection);

    const float observerRadiusKm = GetAtmosphereObserverRadiusKm(scene.cameraPos.y);
    const float mu = rayDir.y;
    const float sunMu = sunDir.y;
    const float cosRaySun = dot(rayDir, sunDir);
    const float3 sunIlluminanceToa = scene.sun.sunIlluminanceLux * scene.sun.sunColor;

    const float muHorizon = GetHorizonCosZenith(observerRadiusKm);
    const float elevHorizon = asin(clamp(muHorizon, -1.0f, 1.0f));
    const bool hitGround = (mu <= muHorizon);

    const float cosElev = sqrt(saturate(1.0f - mu * mu));
    const float sinSun = sqrt(saturate(1.0f - sunMu * sunMu));
    const float denom = cosElev * sinSun;
    const float cosAz = (denom > 1e-6f) ? clamp((cosRaySun - mu * sunMu) / denom, -1.0f, 1.0f) : 1.0f;
    const float u = acos(cosAz) * (1.0f / PI);
    const float uTex = (0.5f + u * (kSkyLutWidth - 1.0f)) / kSkyLutWidth;

    const float elev = asin(clamp(mu, -1.0f, 1.0f));
    float vTex;
    if (!hitGround) {
        const float t = sqrt(saturate((elev - elevHorizon) / max(0.5f * PI - elevHorizon, 1e-5f)));
        vTex = (0.5f + t * (kSkyLutHalfH - 1.0f)) / kSkyLutHeight;
    } else {
        const float t = sqrt(saturate((elevHorizon - elev) / max(elevHorizon + 0.5f * PI, 1e-5f)));
        vTex = (kSkyLutHalfH + 0.5f + t * (kSkyLutHalfH - 1.0f)) / kSkyLutHeight;
    }

    const float3 baseRad = skyLut.SampleLevel(linearClamp, float3(uTex, vTex, 0.0f), 0.0f).rgb;
    const float3 mieBaseRad = skyLut.SampleLevel(linearClamp, float3(uTex, vTex, 1.0f), 0.0f).rgb;

    // Exact per-pixel dual-lobe Mie phase (no angular blur on circumsolar aureole).
    const float phaseM = 0.65f * CornetteShanksMiePhase(cosRaySun, 0.76f) + 0.35f * HenyeyGreensteinPhase(cosRaySun, 0.985f);
    float3 skyRadianceNits = (baseRad + mieBaseRad * phaseM) * (1.0f / kSkyLutScale);

    // Compute pixel derivatives before branching so fwidth() is quad-uniform.
    const float theta = 2.0f * asin(clamp(0.5f * length(rayDir - sunDir), 0.0f, 1.0f));
    const float horizonDeltaMu = max(fwidth(mu), 1e-5f);

    if (!hitGround) {
        const float sunRadius = max(scene.sun.sunAngularRadius, 1e-4f);
        const float sunX = theta / sunRadius;
        const float sunProfile = 1.8f * exp(-sunX * sunX * 0.9f) + 0.12f * exp(-sunX * 0.45f);

        if (sunProfile > 1e-4f) {
            const float3 sunTransmittance = SampleTransmittanceLut(
                scene.transmittanceLutSrvIndex,
                scene.linearClampSamplerIndex,
                observerRadiusKm,
                mu);
            const float horizonClip = smoothstep(muHorizon, muHorizon + horizonDeltaMu, mu);
            skyRadianceNits += sunIlluminanceToa * sunTransmittance * sunProfile * horizonClip;
        }
    }

    const float3 preExposed = min(max(skyRadianceNits, 0.0f) * scene.preExposure, kFp16SafeMax);
    return float4(preExposed, 1.0f);
}
