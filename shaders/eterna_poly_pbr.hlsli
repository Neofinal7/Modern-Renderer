#pragma once

#include "atmosphere_common.hlsli"
#include "eterna_poly_common.hlsli"
#include "eterna_shadow_common.hlsli"
#include "local_lights_common.hlsli"

float3 SafeNormalize3(float3 v, float3 fallback) {
    const float lenSq = dot(v, v);
    return (lenSq > 1e-12f) ? (v * rsqrt(lenSq)) : fallback;
}

float4 SampleMaterialTextureUniform(
    uint texIdx,
    uint samplerIdx,
    float2 uv0,
    float2 uv0Ddx,
    float2 uv0Ddy,
    float2 uv1,
    float2 uv1Ddx,
    float2 uv1Ddy,
    bool useUv1)
{
    const float2 uv = useUv1 ? uv1 : uv0;
    const float2 duvx = useUv1 ? uv1Ddx : uv0Ddx;
    const float2 duvy = useUv1 ? uv1Ddy : uv0Ddy;
    Texture2D<float4> tex = ResourceDescriptorHeap[NonUniformResourceIndex(texIdx)];
    SamplerState samp = SamplerDescriptorHeap[NonUniformResourceIndex(samplerIdx)];
    return tex.SampleGrad(samp, uv, duvx, duvy);
}

float DistributionGGX(float ndoth, float alpha) {
    const float a2 = alpha * alpha;
    const float denom = (ndoth * ndoth) * (a2 - 1.0f) + 1.0f;
    return a2 / max(PI * denom * denom, 1e-6f);
}

float V_SmithGGXCorrelated(float ndotv, float ndotl, float a) {
    const float a2 = a * a;
    const float ggxv = ndotl * sqrt(ndotv * ndotv * (1.0f - a2) + a2);
    const float ggxl = ndotv * sqrt(ndotl * ndotl * (1.0f - a2) + a2);
    return 0.5f / max(ggxv + ggxl, 1e-5f);
}

float2 EnvBRDFApprox(float roughness, float ndotv) {
    const float4 c0 = float4(-1.0f, -0.0275f, -0.572f, 0.022f);
    const float4 c1 = float4(1.0f, 0.0425f, 1.04f, -0.04f);
    const float4 r = roughness * c0 + c1;
    const float a004 = min(r.x * r.x, exp2(-9.28f * ndotv)) * r.x + r.y;
    return float2(-1.04f, 1.04f) * a004 + r.zw;
}

float3 FresnelSchlick(float cosTheta, float3 f0, float f90) {
    const float m = saturate(1.0f - cosTheta);
    const float m2 = m * m;
    return f0 + (f90 - f0) * (m2 * m2 * m);
}

float EvaluateAlphaTest(
    MaterialData mat,
    float2 uv0,
    float2 uv0Ddx,
    float2 uv0Ddy,
    float2 uv1,
    float2 uv1Ddx,
    float2 uv1Ddy)
{
    float alpha = mat.baseColorFactor.a;
    if ((mat.flags & MATERIAL_FLAG_HAS_ALBEDO_MAP) != 0u) {
        const bool useUv1 = (mat.flags & MATERIAL_FLAG_ALBEDO_UV1) != 0u;
        alpha *= SampleMaterialTextureUniform(
            mat.albedoTexIdx, mat.albedoSamplerIdx,
            uv0, uv0Ddx, uv0Ddy, uv1, uv1Ddx, uv1Ddy, useUv1).a;
    }
    return alpha;
}

float4 SampleMaterialTextureScalar(
    uint texIdx,
    uint samplerIdx,
    float2 uv0,
    float2 uv0Ddx,
    float2 uv0Ddy,
    float2 uv1,
    float2 uv1Ddx,
    float2 uv1Ddy,
    bool useUv1)
{
    const float2 uv = useUv1 ? uv1 : uv0;
    const float2 duvx = useUv1 ? uv1Ddx : uv0Ddx;
    const float2 duvy = useUv1 ? uv1Ddy : uv0Ddy;
    Texture2D<float4> tex = ResourceDescriptorHeap[texIdx];
    SamplerState samp = SamplerDescriptorHeap[samplerIdx];
    return tex.SampleGrad(samp, uv, duvx, duvy);
}

float3 ComputeWaveUniformSunTransmittance(SceneConstants scene, float3 lightDir) {
    float3 sunTransmittance = float3(0.0f, 0.0f, 0.0f);
    if (WaveIsFirstLane()) {
        const float observerRadiusKm = GetAtmosphereObserverRadiusKm(scene.cameraPos.y);
        sunTransmittance = EvaluateSunTransmittance(
            scene.transmittanceLutSrvIndex,
            scene.linearClampSamplerIndex,
            observerRadiusKm,
            lightDir.y,
            scene.sun.sunAngularRadius);
    }
    return WaveReadLaneFirst(sunTransmittance);
}

void ComputeWaveUniformSunData(
    SceneConstants scene,
    float3 lightDir,
    out float3 outSunIlluminance,
    out float outSunSin,
    out float outSunCos)
{
    float3 sunIllum = float3(0.0f, 0.0f, 0.0f);
    float sSin = 0.0f;
    float sCos = 1.0f;
    if (WaveIsFirstLane()) {
        const float observerRadiusKm = GetAtmosphereObserverRadiusKm(scene.cameraPos.y);
        const float3 sunTransmittance = EvaluateSunTransmittance(
            scene.transmittanceLutSrvIndex,
            scene.linearClampSamplerIndex,
            observerRadiusKm,
            lightDir.y,
            scene.sun.sunAngularRadius);
        sunIllum = scene.sun.sunIlluminanceLux * scene.sun.sunColor * sunTransmittance;
        sincos(scene.sun.sunAngularRadius, sSin, sCos);
    }
    outSunIlluminance = WaveReadLaneFirst(sunIllum);
    outSunSin = WaveReadLaneFirst(sSin);
    outSunCos = WaveReadLaneFirst(sCos);
}

// Jimenez et al. (2016) Practical Realtime Strategies for Accurate Indirect Occlusion:
// Colored multi-bounce AO approximation preserves chromatic saturation inside occluded corners.
float3 MultiBounceAo(float visibility, float3 albedo) {
    const float v = saturate(visibility);
    const float3 a =  2.0404f * albedo - 0.3324f;
    const float3 b = -4.7951f * albedo + 0.6417f;
    const float3 c =  2.7552f * albedo + 0.6903f;
    return max(float3(v, v, v), ((v * a + b) * v + c) * v);
}

float3 EvaluateEternaPolyPbrLitWithSunShadow(
    SceneConstants scene,
    float3 diffuseBase,
    float3 f0,
    float f90,
    float roughness,
    float3 shadedNormal,
    float3 geoNormal,
    float3 emissive,
    float3 worldPos,
    float2 screenPx,
    float3 lightDir,
    float3 sunIlluminance,
    float sunSin,
    float sunCos,
    float sunShadow,
    float ambientOcclusion = 1.0f,
    bool hasRestirGi = false,
    float3 restirGiPreExp = float3(0.0f, 0.0f, 0.0f),
    bool hasRestirRefl = false,
    float4 restirReflPreExp = float4(0.0f, 0.0f, 0.0f, 0.0f),
    uint contactDepthSrvIndex = 0xFFFFFFFFu,
    uint2 screenDims = uint2(0u, 0u))
{
    const float ndotl = max(dot(shadedNormal, lightDir), 0.0f);
    const float3 toCam = scene.cameraPos.xyz - worldPos;
    const float toCamLenSq = dot(toCam, toCam);
    const float3 viewDir = (toCamLenSq > 1e-12f) ? (toCam * rsqrt(toCamLenSq)) : float3(0.0f, 0.0f, -1.0f);
    const float ndotv = max(dot(shadedNormal, viewDir), 1e-4f);
    const float2 dfg = EnvBRDFApprox(roughness, ndotv);

    // Exact zero-work early-out when back-lit (ndotl <= 0) or fully shadowed (sunShadow <= 0).
    float3 directLight = float3(0.0f, 0.0f, 0.0f);
    if (ndotl > 0.0f && sunShadow > 0.0f) {
        const float3 reflDir = reflect(-viewDir, shadedNormal);
        const float3 specLightDir = ClosestPointOnSunDiscPrecomp(reflDir, lightDir, sunCos, sunSin);
        const float3 halfVecSum = viewDir + specLightDir;
        const float halfVecLenSq = dot(halfVecSum, halfVecSum);
        const float3 halfVec = (halfVecLenSq > 1e-12f) ? (halfVecSum * rsqrt(halfVecLenSq)) : float3(0.0f, 0.0f, 0.0f);

        const float ndoth = saturate(dot(shadedNormal, halfVec));
        const float hdotv = saturate(dot(halfVec, viewDir));

        const float alpha = roughness * roughness;
        const float alphaSun = 0.5f * sunSin;
        const float alpha2 = alpha * alpha;
        const float alphaSun2 = alphaSun * alphaSun;
        const float alphaPrime = sqrt(alpha2 + alphaSun2);
        const float specEnergyNorm = (alpha2 + alphaSun2) / max(alpha2 + 2.0f * alphaSun2, 1e-10f);

        const float3 F = FresnelSchlick(hdotv, f0, f90);
        const float NDF = DistributionGGX(ndoth, alphaPrime) * specEnergyNorm;
        const float V = V_SmithGGXCorrelated(ndotv, ndotl, alpha);
        const float singleScatterEnergy = max(dfg.x + dfg.y, 1e-4f);
        const float3 energyCompensation = 1.0f + f0 * (1.0f / singleScatterEnergy - 1.0f);
        const float3 specular = (NDF * V * F) * energyCompensation;

        const float3 kD = saturate(1.0f - F);
        const float3 diffuse = kD * EvaluateEonDiffuse(diffuseBase, roughness, ndotv, ndotl, dot(lightDir, viewDir));
        directLight = (diffuse + specular) * sunIlluminance * ndotl * sunShadow;
    }

    // Add tiled local lights (Point, Spot, Rect Area) with unified EternaShadow VSM + screen-space contact shadows.
    directLight += EvaluateAllLocalLights(
        scene, diffuseBase, f0, f90, roughness, shadedNormal, geoNormal, worldPos, viewDir, ndotv, dfg, screenPx,
        contactDepthSrvIndex, screenDims);

    const float sunLuxScale = clamp(max(scene.sun.sunIlluminanceLux, 0.0f) * (1.0f / 120000.0f), 0.0f, 2.0f);
    const float sunHeightFactor = saturate(lightDir.y * 2.0f + 0.12f) * sunLuxScale;
    const float3 groundAmbientNits = float3(1600.0f, 1800.0f, 2000.0f) * sunHeightFactor;
    const float3 skyAmbientNits = float3(3600.0f, 4500.0f, 6000.0f) * sunHeightFactor;
    const float3 ambientEnvPreExp = lerp(groundAmbientNits, skyAmbientNits, shadedNormal.y * 0.5f + 0.5f) * scene.preExposure;

    const float3 FssEss = f0 * dfg.x + f90 * dfg.y;
    const float Ems = saturate(1.0f - (dfg.x + dfg.y));
    const float3 Favg = f0 + (f90 - f0) / 21.0f;
    const float3 FmsEms = FssEss * Favg / max(1.0f - Favg * Ems, 1e-4f) * Ems;
    const float3 kS_env = FssEss + FmsEms;
    const float3 kD_env = saturate(1.0f - kS_env);
    const float ao = saturate(ambientOcclusion);
    const float3 mbAo = MultiBounceAo(ao, diffuseBase);
    // Frostbite specular micro-occlusion (Lagarde & de Rousiers) so raw diffuse AO does not kill metal reflections.
    const float specAo = saturate(pow(max(ndotv + ao, 0.0f), exp2(-16.0f * roughness - 1.0f)) - 1.0f + ao);

    const float3 diffuseEnvPreExp = hasRestirGi ? restirGiPreExp : ambientEnvPreExp;
    const float3 diffuseAoFactor = hasRestirGi ? lerp(float3(1.0f, 1.0f, 1.0f), mbAo, 0.42f) : mbAo;
    const float3 diffuseIndirectPreExp = kD_env * diffuseBase * diffuseAoFactor * diffuseEnvPreExp;

    float3 specEnvPreExp = ambientEnvPreExp;
    float specAoFactor = specAo;
    if (hasRestirRefl) {
        const float roughBlend = smoothstep(0.74f, 0.94f, roughness);
        const float3 fallbackSpec = hasRestirGi ? restirGiPreExp : ambientEnvPreExp;
        const float reflWeight = saturate(restirReflPreExp.a) * (1.0f - roughBlend);
        specEnvPreExp = lerp(fallbackSpec, restirReflPreExp.rgb, reflWeight);
        specAoFactor = lerp(1.0f, specAo, 0.35f);
    } else if (hasRestirGi) {
        specEnvPreExp = lerp(ambientEnvPreExp, restirGiPreExp, saturate(roughness));
    }
    const float3 specularIndirectPreExp = kS_env * specAoFactor * specEnvPreExp;

    const float3 litColor = (directLight + emissive) * scene.preExposure + diffuseIndirectPreExp + specularIndirectPreExp;
    return min(max(litColor, 0.0f), kFp16SafeMax);
}

float3 EvaluateEternaPolyPbrLitConverged(
    SceneConstants scene,
    float3 diffuseBase,
    float3 f0,
    float f90,
    float roughness,
    float3 shadedNormal,
    float3 geoNormal,
    float3 emissive,
    float3 worldPos,
    float2 screenPx,
    float3 lightDir,
    float3 sunIlluminance,
    float sunSin,
    float sunCos)
{
    const float ndotl = max(dot(shadedNormal, lightDir), 0.0f);
    const float3 toCam = scene.cameraPos.xyz - worldPos;
    const float toCamLenSq = dot(toCam, toCam);
    const float3 viewDir = (toCamLenSq > 1e-12f) ? (toCam * rsqrt(toCamLenSq)) : float3(0.0f, 0.0f, -1.0f);
    const float ndotv = max(dot(shadedNormal, viewDir), 1e-4f);
    const float2 dfg = EnvBRDFApprox(roughness, ndotv);

    // Exact zero-work early-out when back-lit (ndotl <= 0) or fully shadowed (sunShadow <= 0).
    float3 directLight = float3(0.0f, 0.0f, 0.0f);
    if (ndotl > 0.0f) {
        const float sunShadow = EvaluateEternaShadowSunShadow(scene, worldPos, geoNormal, screenPx);
        if (sunShadow > 0.0f) {
            const float3 reflDir = reflect(-viewDir, shadedNormal);
            const float3 specLightDir = ClosestPointOnSunDiscPrecomp(reflDir, lightDir, sunCos, sunSin);
            const float3 halfVecSum = viewDir + specLightDir;
            const float halfVecLenSq = dot(halfVecSum, halfVecSum);
            const float3 halfVec = (halfVecLenSq > 1e-12f) ? (halfVecSum * rsqrt(halfVecLenSq)) : float3(0.0f, 0.0f, 0.0f);

            const float ndoth = saturate(dot(shadedNormal, halfVec));
            const float hdotv = saturate(dot(halfVec, viewDir));

            const float alpha = roughness * roughness;
            const float alphaSun = 0.5f * sunSin;
            const float alpha2 = alpha * alpha;
            const float alphaSun2 = alphaSun * alphaSun;
            const float alphaPrime = sqrt(alpha2 + alphaSun2);
            const float specEnergyNorm = (alpha2 + alphaSun2) / max(alpha2 + 2.0f * alphaSun2, 1e-10f);

            const float3 F = FresnelSchlick(hdotv, f0, f90);
            const float NDF = DistributionGGX(ndoth, alphaPrime) * specEnergyNorm;
            const float V = V_SmithGGXCorrelated(ndotv, ndotl, alpha);
            const float singleScatterEnergy = max(dfg.x + dfg.y, 1e-4f);
            const float3 energyCompensation = 1.0f + f0 * (1.0f / singleScatterEnergy - 1.0f);
            const float3 specular = (NDF * V * F) * energyCompensation;

            const float3 kD = saturate(1.0f - F);
            const float3 diffuse = kD * EvaluateEonDiffuse(diffuseBase, roughness, ndotv, ndotl, dot(lightDir, viewDir));
            directLight = (diffuse + specular) * sunIlluminance * ndotl * sunShadow;
        }
    }

    // Add tiled local lights (Point, Spot, Rect Area) with unified EternaShadow VSM shadows.
    directLight += EvaluateAllLocalLights(
        scene, diffuseBase, f0, f90, roughness, shadedNormal, geoNormal, worldPos, viewDir, ndotv, dfg, screenPx);

    const float sunLuxScale = clamp(max(scene.sun.sunIlluminanceLux, 0.0f) * (1.0f / 120000.0f), 0.0f, 2.0f);
    const float sunHeightFactor = saturate(lightDir.y * 2.0f + 0.12f) * sunLuxScale;
    const float3 groundAmbientNits = float3(1600.0f, 1800.0f, 2000.0f) * sunHeightFactor;
    const float3 skyAmbientNits = float3(3600.0f, 4500.0f, 6000.0f) * sunHeightFactor;
    const float3 ambientEnv = lerp(groundAmbientNits, skyAmbientNits, shadedNormal.y * 0.5f + 0.5f);

    const float3 FssEss = f0 * dfg.x + f90 * dfg.y;
    const float Ems = saturate(1.0f - (dfg.x + dfg.y));
    const float3 Favg = f0 + (f90 - f0) / 21.0f;
    const float3 FmsEms = FssEss * Favg / max(1.0f - Favg * Ems, 1e-4f) * Ems;
    const float3 kS_env = FssEss + FmsEms;
    const float3 kD_env = saturate(1.0f - kS_env);
    const float3 ambient = (kD_env * diffuseBase + kS_env) * ambientEnv;

    const float3 litColor = (directLight + ambient + emissive) * scene.preExposure;
    return min(max(litColor, 0.0f), kFp16SafeMax);
}

float4 EvaluateEternaPolyPbrShading(
    SceneConstants scene,
    MaterialData mat,
    float4 baseSample,
    float2 normalSample,
    float4 roughMetalSample,
    float3 emissiveSample,
    float  specWeightSample,
    float3 specColorSample,
    float3 worldPos,
    float3 worldNormal,
    float4 worldTangent,
    bool isFrontFace,
    uint clusterId,
    uint viewMode,
    float2 screenPx,
    float3 sunTransmittance)
{
    const float4 albedo = float4(mat.baseColorFactor.rgb * baseSample.rgb, mat.baseColorFactor.a * baseSample.a);
    if (viewMode == VIEW_MODE_ALBEDO) {
        return float4(saturate(albedo.rgb), 1.0f);
    }

    float3 n = SafeNormalize3(worldNormal, float3(0.0f, 1.0f, 0.0f));
    float3 geoNormal = n;
    if ((mat.flags & MATERIAL_FLAG_HAS_NORMAL_MAP) != 0u) {
        float2 rawXY = normalSample;
        if ((mat.flags & MATERIAL_FLAG_NORMAL_SNORM) == 0u) {
            rawXY = rawXY * 2.0f - 1.0f;
        }
        const float tsZ = sqrt(saturate(1.0f - dot(rawXY, rawXY)));
        const float3 tsNormal = SafeNormalize3(float3(rawXY * mat.normalScale, tsZ), float3(0.0f, 0.0f, 1.0f));
        const float3 t = SafeNormalize3(worldTangent.xyz - n * dot(n, worldTangent.xyz), float3(1.0f, 0.0f, 0.0f));
        const float3 b = cross(n, t) * worldTangent.w;
        n = SafeNormalize3(t * tsNormal.x + b * tsNormal.y + n * tsNormal.z, n);
    }
    if (!isFrontFace) {
        n = -n;
        geoNormal = -geoNormal;
    }

    if (viewMode == VIEW_MODE_WORLD_NORMALS) {
        return float4(n * 0.5f + 0.5f, 1.0f);
    }

    const float3 lightDir = normalize(scene.sun.sunDirection);
    const float ndotl = max(dot(n, lightDir), 0.0f);

    if (viewMode == VIEW_MODE_MESHLET_COLORS) {
        return float4(HashColor(clusterId) * (0.35f + 0.65f * ndotl), albedo.a);
    }

    const bool lightingOnly = (viewMode == VIEW_MODE_LIGHTING_ONLY);

    if ((mat.flags & MATERIAL_FLAG_UNLIT) != 0u && viewMode == VIEW_MODE_LIT) {
        const float3 unlitEmissive = mat.emissiveFactor * kGltfEmissiveLuminanceNits *
            (((mat.flags & MATERIAL_FLAG_HAS_EMISSIVE_MAP) != 0u) ? emissiveSample : float3(1.0f, 1.0f, 1.0f));
        const float3 unlitHdr = (albedo.rgb * kGltfEmissiveLuminanceNits + unlitEmissive) * scene.preExposure;
        return float4(min(max(unlitHdr, 0.0f), kFp16SafeMax), albedo.a);
    }

    float3 emissive = lightingOnly ? float3(0.0f, 0.0f, 0.0f) : mat.emissiveFactor * kGltfEmissiveLuminanceNits;
    if (!lightingOnly && (mat.flags & MATERIAL_FLAG_HAS_EMISSIVE_MAP) != 0u) {
        emissive *= emissiveSample;
    }

    float roughness = saturate(mat.roughnessFactor);
    float metallic = saturate(mat.metallicFactor);
    if ((mat.flags & MATERIAL_FLAG_HAS_ROUGH_METAL) != 0u) {
        roughness *= roughMetalSample.g;
        metallic *= roughMetalSample.b;
    }
    if (lightingOnly) {
        roughness = 0.5f;
        metallic = 0.0f;
    }
    roughness = max(roughness, 0.045f);

    float3 specColor = mat.specularColorAndFactor.rgb;
    if ((mat.flags & MATERIAL_FLAG_HAS_SPEC_COLOR_MAP) != 0u) {
        specColor *= specColorSample;
    }
    float specWeight = saturate(mat.specularColorAndFactor.w);
    if ((mat.flags & MATERIAL_FLAG_HAS_SPECULAR_MAP) != 0u) {
        specWeight *= specWeightSample;
    }
    if (lightingOnly) {
        specColor = float3(1.0f, 1.0f, 1.0f);
        specWeight = 1.0f;
    }

    const float3 dielectricF0 = min(mat.dielectricBaseF0 * specColor, 1.0f) * specWeight;
    const float3 f0 = lightingOnly ? float3(0.04f, 0.04f, 0.04f) : lerp(dielectricF0, albedo.rgb, metallic);
    const float f90 = lightingOnly ? 1.0f : lerp(specWeight, 1.0f, metallic);
    const float3 diffuseBase = lightingOnly ? float3(1.0f, 1.0f, 1.0f) : albedo.rgb * (1.0f - metallic);

    const float3 toCam = scene.cameraPos.xyz - worldPos;
    const float toCamLenSq = dot(toCam, toCam);
    const float3 viewDir = (toCamLenSq > 1e-12f) ? (toCam * rsqrt(toCamLenSq)) : float3(0.0f, 0.0f, -1.0f);
    const float ndotv = max(dot(n, viewDir), 1e-4f);
    const float2 dfg = EnvBRDFApprox(roughness, ndotv);

    // Exact zero-work early-out when back-lit (ndotl <= 0) or fully shadowed (sunShadow <= 0).
    float3 directLight = float3(0.0f, 0.0f, 0.0f);
    if (ndotl > 0.0f) {
        const float sunShadow = EvaluateEternaShadowSunShadow(scene, worldPos, geoNormal, screenPx);
        if (sunShadow > 0.0f) {
            const float3 reflDir = reflect(-viewDir, n);
            const float3 specLightDir = ClosestPointOnSunDisc(reflDir, lightDir, scene.sun.sunAngularRadius);
            const float3 halfVecSum = viewDir + specLightDir;
            const float halfVecLenSq = dot(halfVecSum, halfVecSum);
            const float3 halfVec = (halfVecLenSq > 1e-12f) ? (halfVecSum * rsqrt(halfVecLenSq)) : float3(0.0f, 0.0f, 0.0f);

            const float ndoth = saturate(dot(n, halfVec));
            const float hdotv = saturate(dot(halfVec, viewDir));

            const float alpha = roughness * roughness;
            const float alphaSun = 0.5f * sin(scene.sun.sunAngularRadius);
            const float alphaPrime = sqrt(alpha * alpha + alphaSun * alphaSun);
            const float specEnergyNorm = (alpha * alpha + alphaSun * alphaSun) / max(alpha * alpha + 2.0f * alphaSun * alphaSun, 1e-10f);

            const float3 F = FresnelSchlick(hdotv, f0, f90);
            const float NDF = DistributionGGX(ndoth, alphaPrime) * specEnergyNorm;
            const float V = V_SmithGGXCorrelated(ndotv, ndotl, alpha);
            const float singleScatterEnergy = max(dfg.x + dfg.y, 1e-4f);
            const float3 energyCompensation = 1.0f + f0 * (1.0f / singleScatterEnergy - 1.0f);
            const float3 specular = (NDF * V * F) * energyCompensation;

            const float3 kD = saturate(1.0f - F);
            const float3 diffuse = kD * EvaluateEonDiffuse(diffuseBase, roughness, ndotv, ndotl, dot(lightDir, viewDir));
            const float3 sunIlluminance = scene.sun.sunIlluminanceLux * scene.sun.sunColor * sunTransmittance;
            directLight = (diffuse + specular) * sunIlluminance * ndotl * sunShadow;
        }
    }

    directLight += EvaluateAllLocalLights(
        scene, diffuseBase, f0, f90, roughness, n, geoNormal, worldPos, viewDir, ndotv, dfg, screenPx);

    const float sunLuxScale = clamp(max(scene.sun.sunIlluminanceLux, 0.0f) * (1.0f / 120000.0f), 0.0f, 2.0f);
    const float sunHeightFactor = saturate(lightDir.y * 2.0f + 0.12f) * sunLuxScale;
    const float3 groundAmbientNits = float3(1600.0f, 1800.0f, 2000.0f) * sunHeightFactor;
    const float3 skyAmbientNits = float3(3600.0f, 4500.0f, 6000.0f) * sunHeightFactor;
    const float3 ambientEnv = lerp(groundAmbientNits, skyAmbientNits, n.y * 0.5f + 0.5f);
    const float3 FssEss = f0 * dfg.x + f90 * dfg.y;
    const float Ems = saturate(1.0f - (dfg.x + dfg.y));
    const float3 Favg = f0 + (f90 - f0) / 21.0f;
    const float3 FmsEms = FssEss * Favg / max(1.0f - Favg * Ems, 1e-4f) * Ems;
    const float3 kS_env = FssEss + FmsEms;
    const float3 kD_env = saturate(1.0f - kS_env);
    const float3 ambient = (kD_env * diffuseBase + kS_env) * ambientEnv;

    const float3 litColor = (directLight + ambient + emissive) * scene.preExposure;
    return float4(min(max(litColor, 0.0f), kFp16SafeMax), albedo.a);
}

// Scalarized path for VisShadeCS: call inside wave-scalarized `if (matIdx == firstMat)` so
// MaterialData and texture handles are wave-uniform and only float4 shaded stays live across loop iterations.
float4 EvaluateEternaPolyPbrSurfaceScalar(
    SceneConstants scene,
    MaterialData mat,
    float3 worldPos,
    float3 worldNormal,
    float4 worldTangent,
    float2 uv0,
    float2 uv0Ddx,
    float2 uv0Ddy,
    float2 uv1,
    float2 uv1Ddx,
    float2 uv1Ddy,
    bool isFrontFace,
    uint clusterId,
    uint viewMode,
    float2 screenPx,
    float3 sunTransmittance)
{
    const bool isLitMode = (viewMode == VIEW_MODE_LIT);
    const bool needAlbedo = isLitMode || (viewMode == VIEW_MODE_ALBEDO);
    const bool needNormal = isLitMode || (viewMode == VIEW_MODE_LIGHTING_ONLY) ||
        (viewMode == VIEW_MODE_WORLD_NORMALS) || (viewMode == VIEW_MODE_MESHLET_COLORS);
    const bool isMatLit = (mat.flags & MATERIAL_FLAG_UNLIT) == 0u;

    float4 baseSample = float4(1.0f, 1.0f, 1.0f, 1.0f);
    if (needAlbedo && (mat.flags & MATERIAL_FLAG_HAS_ALBEDO_MAP) != 0u) {
        baseSample = SampleMaterialTextureScalar(
            mat.albedoTexIdx, mat.albedoSamplerIdx,
            uv0, uv0Ddx, uv0Ddy, uv1, uv1Ddx, uv1Ddy,
            (mat.flags & MATERIAL_FLAG_ALBEDO_UV1) != 0u);
    }

    float2 normalSample = float2(0.5f, 0.5f);
    if (needNormal && (mat.flags & MATERIAL_FLAG_HAS_NORMAL_MAP) != 0u) {
        normalSample = SampleMaterialTextureScalar(
            mat.normalTexIdx, mat.normalSamplerIdx,
            uv0, uv0Ddx, uv0Ddy, uv1, uv1Ddx, uv1Ddy,
            (mat.flags & MATERIAL_FLAG_NORMAL_UV1) != 0u).xy;
    }

    float3 emissiveSample = float3(1.0f, 1.0f, 1.0f);
    if (isLitMode && (mat.flags & MATERIAL_FLAG_HAS_EMISSIVE_MAP) != 0u) {
        emissiveSample = SampleMaterialTextureScalar(
            mat.emissiveTexIdx, mat.emissiveSamplerIdx,
            uv0, uv0Ddx, uv0Ddy, uv1, uv1Ddx, uv1Ddy,
            (mat.flags & MATERIAL_FLAG_EMISSIVE_UV1) != 0u).rgb;
    }

    float4 roughMetalSample = float4(1.0f, 1.0f, 1.0f, 1.0f);
    float specWeightSample = 1.0f;
    float3 specColorSample = float3(1.0f, 1.0f, 1.0f);
    if (isLitMode && isMatLit) {
        if ((mat.flags & MATERIAL_FLAG_HAS_ROUGH_METAL) != 0u) {
            roughMetalSample = SampleMaterialTextureScalar(
                mat.roughnessMetalTexIdx, mat.roughnessMetalSamplerIdx,
                uv0, uv0Ddx, uv0Ddy, uv1, uv1Ddx, uv1Ddy,
                (mat.flags & MATERIAL_FLAG_ROUGH_METAL_UV1) != 0u);
        }
        if ((mat.flags & MATERIAL_FLAG_HAS_SPECULAR_MAP) != 0u) {
            specWeightSample = SampleMaterialTextureScalar(
                mat.specularTexIdx, mat.specularSamplerIdx,
                uv0, uv0Ddx, uv0Ddy, uv1, uv1Ddx, uv1Ddy,
                (mat.flags & MATERIAL_FLAG_SPECULAR_UV1) != 0u).a;
        }
        if ((mat.flags & MATERIAL_FLAG_HAS_SPEC_COLOR_MAP) != 0u) {
            specColorSample = SampleMaterialTextureScalar(
                mat.specularColorTexIdx, mat.specularColorSamplerIdx,
                uv0, uv0Ddx, uv0Ddy, uv1, uv1Ddx, uv1Ddy,
                (mat.flags & MATERIAL_FLAG_SPEC_COLOR_UV1) != 0u).rgb;
        }
    }

    return EvaluateEternaPolyPbrShading(
        scene, mat,
        baseSample, normalSample, roughMetalSample, emissiveSample, specWeightSample, specColorSample,
        worldPos, worldNormal, worldTangent, isFrontFace, clusterId, viewMode, screenPx, sunTransmittance);
}

float4 EvaluateEternaPolyPbrSurface(
    SceneConstants scene,
    MaterialData mat,
    uint materialIndex,
    float3 worldPos,
    float3 worldNormal,
    float4 worldTangent,
    float2 uv0,
    float2 uv0Ddx,
    float2 uv0Ddy,
    float2 uv1,
    float2 uv1Ddx,
    float2 uv1Ddy,
    bool isFrontFace,
    uint clusterId,
    uint clusterDepth,
    uint pageId,
    uint rasterMode, // 0=HW Opaque, 1=HW AlphaMask, 2=SW Opaque, 3=AlphaBlend
    float reverseZDepth,
    uint viewMode,
    float2 screenPx)
{
    if (viewMode == VIEW_MODE_MATERIAL_ID) {
        return float4(HashColor(materialIndex), 1.0f);
    }
    if (viewMode == VIEW_MODE_ETERNA_SHADOW_DEBUG) {
        return float4(EvaluateEternaShadowDebugColor(scene, worldPos), 1.0f);
    }
    if (viewMode == VIEW_MODE_LOCAL_LIGHT_TILES) {
        return float4(EvaluateLocalLightsAndShadowsDebug(scene, worldPos, worldNormal, screenPx), 1.0f);
    }
    if (viewMode == VIEW_MODE_DEPTH) {
        const float visDepth = pow(saturate(reverseZDepth), 0.35f);
        return float4(visDepth.xxx, 1.0f);
    }
    if (viewMode == VIEW_MODE_LOD_LEVEL) {
        return float4(HeatMapColor(float(clusterDepth) / 7.0f), 1.0f);
    }
    if (viewMode == VIEW_MODE_RASTERIZER_MODE) {
        if (rasterMode == 0u) return float4(0.10f, 0.85f, 0.35f, 1.0f); // HW Opaque: Green
        if (rasterMode == 1u) return float4(0.95f, 0.78f, 0.12f, 1.0f); // HW AlphaMask: Gold
        if (rasterMode == 2u) return float4(0.95f, 0.18f, 0.58f, 1.0f); // SW Compute: Magenta
        return float4(0.15f, 0.65f, 0.98f, 1.0f);                       // AlphaBlend: Sky Blue
    }
    if (viewMode == VIEW_MODE_GROUP_RESIDENCY) {
        return float4(HashColor(pageId + 17u), 1.0f);
    }
    if (viewMode == VIEW_MODE_UV0) {
        const float2 checker = floor(uv0 * 16.0f);
        const float pat = fmod(abs(checker.x + checker.y), 2.0f);
        return float4(lerp(float3(0.18f, 0.22f, 0.28f), float3(frac(uv0.x), frac(uv0.y), 0.85f), 0.7f + 0.3f * pat), 1.0f);
    }

    const bool isMatLit = (mat.flags & MATERIAL_FLAG_UNLIT) == 0u;
    const bool isLitMode = (viewMode == VIEW_MODE_LIT);

    float4 baseSample = float4(1.0f, 1.0f, 1.0f, 1.0f);
    if ((mat.flags & MATERIAL_FLAG_HAS_ALBEDO_MAP) != 0u) {
        baseSample = SampleMaterialTextureUniform(
            mat.albedoTexIdx, mat.albedoSamplerIdx,
            uv0, uv0Ddx, uv0Ddy, uv1, uv1Ddx, uv1Ddy,
            (mat.flags & MATERIAL_FLAG_ALBEDO_UV1) != 0u);
    }
    float2 normalSample = float2(0.5f, 0.5f);
    if ((!isLitMode || isMatLit) && (mat.flags & MATERIAL_FLAG_HAS_NORMAL_MAP) != 0u) {
        normalSample = SampleMaterialTextureUniform(
            mat.normalTexIdx, mat.normalSamplerIdx,
            uv0, uv0Ddx, uv0Ddy, uv1, uv1Ddx, uv1Ddy,
            (mat.flags & MATERIAL_FLAG_NORMAL_UV1) != 0u).xy;
    }
    float4 roughMetalSample = float4(1.0f, 1.0f, 1.0f, 1.0f);
    if ((!isLitMode || isMatLit) && (mat.flags & MATERIAL_FLAG_HAS_ROUGH_METAL) != 0u) {
        roughMetalSample = SampleMaterialTextureUniform(
            mat.roughnessMetalTexIdx, mat.roughnessMetalSamplerIdx,
            uv0, uv0Ddx, uv0Ddy, uv1, uv1Ddx, uv1Ddy,
            (mat.flags & MATERIAL_FLAG_ROUGH_METAL_UV1) != 0u);
    }
    float3 emissiveSample = float3(1.0f, 1.0f, 1.0f);
    if ((mat.flags & MATERIAL_FLAG_HAS_EMISSIVE_MAP) != 0u) {
        emissiveSample = SampleMaterialTextureUniform(
            mat.emissiveTexIdx, mat.emissiveSamplerIdx,
            uv0, uv0Ddx, uv0Ddy, uv1, uv1Ddx, uv1Ddy,
            (mat.flags & MATERIAL_FLAG_EMISSIVE_UV1) != 0u).rgb;
    }
    float specWeightSample = 1.0f;
    if ((!isLitMode || isMatLit) && (mat.flags & MATERIAL_FLAG_HAS_SPECULAR_MAP) != 0u) {
        specWeightSample = SampleMaterialTextureUniform(
            mat.specularTexIdx, mat.specularSamplerIdx,
            uv0, uv0Ddx, uv0Ddy, uv1, uv1Ddx, uv1Ddy,
            (mat.flags & MATERIAL_FLAG_SPECULAR_UV1) != 0u).a;
    }
    float3 specColorSample = float3(1.0f, 1.0f, 1.0f);
    if ((!isLitMode || isMatLit) && (mat.flags & MATERIAL_FLAG_HAS_SPEC_COLOR_MAP) != 0u) {
        specColorSample = SampleMaterialTextureUniform(
            mat.specularColorTexIdx, mat.specularColorSamplerIdx,
            uv0, uv0Ddx, uv0Ddy, uv1, uv1Ddx, uv1Ddy,
            (mat.flags & MATERIAL_FLAG_SPEC_COLOR_UV1) != 0u).rgb;
    }

    const float3 lightDir = scene.sun.sunDirection;
    const float3 sunTransmittance = ComputeWaveUniformSunTransmittance(scene, lightDir);

    return EvaluateEternaPolyPbrShading(
        scene, mat,
        baseSample, normalSample, roughMetalSample, emissiveSample, specWeightSample, specColorSample,
        worldPos, worldNormal, worldTangent, isFrontFace, clusterId, viewMode, screenPx, sunTransmittance);
}

// Fast wave-uniform path for AlphaBlendPS when every active lane shares the same material index.
float4 EvaluateEternaPolyPbrSurfaceWaveUniform(
    SceneConstants scene,
    MaterialData mat,
    float3 worldPos,
    float3 worldNormal,
    float4 worldTangent,
    float2 uv0,
    float2 uv0Ddx,
    float2 uv0Ddy,
    float2 uv1,
    float2 uv1Ddx,
    float2 uv1Ddy,
    bool isFrontFace,
    uint clusterId,
    uint viewMode,
    float2 screenPx)
{
    if (viewMode == VIEW_MODE_ETERNA_SHADOW_DEBUG) {
        return float4(EvaluateEternaShadowDebugColor(scene, worldPos), 1.0f);
    }
    if (viewMode == VIEW_MODE_LOCAL_LIGHT_TILES) {
        return float4(EvaluateLocalLightsAndShadowsDebug(scene, worldPos, worldNormal, screenPx), 1.0f);
    }
    const float3 lightDir = scene.sun.sunDirection;
    const float3 sunTransmittance = ComputeWaveUniformSunTransmittance(scene, lightDir);
    return EvaluateEternaPolyPbrSurfaceScalar(
        scene, mat, worldPos, worldNormal, worldTangent,
        uv0, uv0Ddx, uv0Ddy, uv1, uv1Ddx, uv1Ddy,
        isFrontFace, clusterId, viewMode, screenPx, sunTransmittance);
}
