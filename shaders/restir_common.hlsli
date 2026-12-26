#pragma once

#include "atmosphere_common.hlsli"
#include "eterna_poly_common.hlsli"

static const uint RESTIR_INVALID_DESCRIPTOR = 0xFFFFFFFFu;
static const float RESTIR_SKY_DIST = 10000.0f;
static const float RESTIR_SKY_LUT_SCALE = 1e-3f;
static const float RESTIR_SKY_LUT_WIDTH = 256.0f;
static const float RESTIR_SKY_LUT_HEIGHT = 128.0f;
static const float RESTIR_SKY_LUT_HALF_H = 64.0f;

static const uint RESTIR_FLAG_HISTORY_VALID       = 1u << 0u;
static const uint RESTIR_FLAG_PREV_RADIANCE_VALID = 1u << 1u;
static const uint RESTIR_FLAG_ENABLE_GI           = 1u << 2u;
static const uint RESTIR_FLAG_ENABLE_REFL         = 1u << 3u;
static const uint RESTIR_FLAG_DXR_ACTIVE          = 1u << 4u;
static const uint RESTIR_FLAG_PREV_RADIANCE_FRESH = 1u << 5u;

static const uint RESTIR_RES_FLAG_IS_SKY   = 1u << 16u;
static const uint RESTIR_RES_FLAG_IS_VALID = 1u << 17u;

struct DxrBlasMeta {
    uint vertexOffset;
    uint indexOffset;
};

struct DxrInstanceMeta {
    uint blasIndex;
    uint materialIndex;
    uint flags; // bit 0: flipWinding
    uint pad;
};

struct RestirConstants {
    row_major float4x4 viewProj;
    row_major float4x4 invViewProj;
    row_major float4x4 prevViewProj;
    row_major float4x4 prevInvViewProj;
    row_major float4x4 prevRadViewProj;
    float4             cameraPos;
    float4             sunDirectionAndPreExp; // xyz = sunDir, w = preExposure
    uint2              fullResolution;
    uint2              traceResolution;
    float2             invFullResolution;
    float2             invTraceResolution;
    uint               resShift;
    uint               frameIndex;
    uint               hzbMipCount;
    uint               radMipCount;
    float              preExposure;
    float              prevPreExposure;
    float              preExposureRatio;
    float              giIntensity;
    float              reflIntensity;
    float              maxRayDistance;
    float              giBounceDamping;
    float              reflRoughnessCutoff;
    uint               flags;
    uint               sceneCbvIndex;
    uint               skyViewLutSrvIndex;
    uint               linearClampSamplerIndex;
    uint               pointClampSamplerIndex;
    uint               depthSrvIndex;
    uint               prevDepthSrvIndex;
    uint               gbufASrvIndex;
    uint               gbufBSrvIndex;
    uint               gbufCSrvIndex;
    uint               maxHzbFullSrvIndex;
    uint               prevRadianceFullSrvIndex;
    uint               currTraceDepthNormalSrvIndex;
    uint               prevTraceDepthNormalSrvIndex;
    uint               tlasSrvIndex;
    uint               dxrPositionsSrvIndex;
    uint               dxrIndicesSrvIndex;
    uint               dxrBlasMetaSrvIndex;
    uint               dxrInstanceMetaSrvIndex;
    uint               materialsSrvIndex;
    float2             currJitterUv;
    float2             prevJitterUv;
    uint               sunShadowSrvIndex;
    uint3              reservedPad;
    float4             hzbMipDimsInv[7];
};

// Compact 32-byte reservoir (2 x uint4) shared by ReSTIR GI and ReSTIR Reflections.
// Stored side-by-side in a 2D Texture2D<uint4> of size (traceW*2, traceH) so both uint4s
// share the exact same 32B/128B hardware cache line and TLB entry with 2D Morton locality!
struct RestirReservoir {
    float3 samplePos;    // world hit pos (or origin + dir * RESTIR_SKY_DIST on sky miss)
    uint   packedNormal; // oct32 hit normal (or oct32 rayDir on sky miss)
    uint   radRG;        // f32tof16(r) | (f32tof16(g) << 16)
    uint   radB_Flags_M; // [0..15]: f32tof16(b), [16]: isSky, [17]: isValid, [18..31]: M (0..16383)
    float  W;            // unbiased contribution weight
    float  aux;          // GI: pHat; Reflections: sampleRoughness
};

void RestirStoreReservoir(RWTexture2D<uint4> tex, uint2 tpx, RestirReservoir r) {
    const uint x2 = tpx.x * 2u;
    tex[uint2(x2, tpx.y)]      = uint4(asuint(r.samplePos), r.packedNormal);
    tex[uint2(x2 + 1u, tpx.y)] = uint4(r.radRG, r.radB_Flags_M, asuint(r.W), asuint(r.aux));
}

void RestirStoreEmptyReservoir(RWTexture2D<uint4> tex, uint2 tpx) {
    const uint x2 = tpx.x * 2u;
    tex[uint2(x2, tpx.y)]      = uint4(0u, 0u, 0u, 0u);
    tex[uint2(x2 + 1u, tpx.y)] = uint4(0u, 0u, 0u, 0u);
}

RestirReservoir RestirLoadReservoir(Texture2D<uint4> tex, int2 tpx) {
    const int x2 = tpx.x * 2;
    const uint4 a = tex.Load(int3(x2, tpx.y, 0));
    const uint4 b = tex.Load(int3(x2 + 1, tpx.y, 0));
    RestirReservoir r;
    r.samplePos = asfloat(a.xyz);
    r.packedNormal = a.w;
    r.radRG = b.x;
    r.radB_Flags_M = b.y;
    r.W = asfloat(b.z);
    r.aux = asfloat(b.w);
    return r;
}

bool RestirTryLoadValidReservoir(Texture2D<uint4> tex, int2 tpx, out RestirReservoir r) {
    const int x2 = tpx.x * 2;
    const uint4 b = tex.Load(int3(x2 + 1, tpx.y, 0));
    const float w = asfloat(b.z);
    if ((b.y & RESTIR_RES_FLAG_IS_VALID) == 0u || w <= 0.0f) {
        r = (RestirReservoir)0;
        return false;
    }
    const uint4 a = tex.Load(int3(x2, tpx.y, 0));
    r.samplePos = asfloat(a.xyz);
    r.packedNormal = a.w;
    r.radRG = b.x;
    r.radB_Flags_M = b.y;
    r.W = w;
    r.aux = asfloat(b.w);
    return true;
}

// Precomputes a screen-space plane equation planeSs such that:
//   dot(float4(uv.x, uv.y, depth, 1.0f), planeSs) > 0.0f
// is mathematically equivalent to:
//   dot(RestirReconstructWorldPos(uv, depth, invViewProj) - originPos, normal) > clearance
// (assuming clip.w > 0, i.e., strictly in front of the camera).
float4 RestirBuildScreenSpacePlane(
    row_major float4x4 invViewProj,
    float3 originPos,
    float3 normal,
    float clearance)
{
    const float4 planeW = float4(normal, -(dot(normal, originPos) + clearance));
    const float4 pc = mul(invViewProj, planeW);
    return float4(2.0f * pc.x, -2.0f * pc.y, pc.z, pc.w - pc.x + pc.y);
}

// -----------------------------------------------------------------------------
// Math, Packing & RNG Helpers
// -----------------------------------------------------------------------------

float RestirLuminance(float3 c) {
    return dot(max(c, 0.0f), float3(0.2126f, 0.7152f, 0.0722f));
}

float3 RestirSafeNormalize(float3 v, float3 fallback) {
    const float lenSq = dot(v, v);
    return (lenSq > 1e-12f) ? (v * rsqrt(lenSq)) : fallback;
}

uint RestirPackOctNormal32(float3 n) {
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6f);
    float2 enc = (n.z >= 0.0f)
        ? n.xy
        : ((1.0f - abs(n.yx)) * float2(n.x >= 0.0f ? 1.0f : -1.0f, n.y >= 0.0f ? 1.0f : -1.0f));
    const int2 q = int2(round(clamp(enc, -1.0f, 1.0f) * 32767.0f));
    return (uint(q.x) & 0xFFFFu) | ((uint(q.y) & 0xFFFFu) << 16u);
}

float3 RestirUnpackOctNormal32(uint packed) {
    int2 q;
    q.x = int(packed << 16u) >> 16;
    q.y = int(packed) >> 16;
    float2 f = clamp(float2(q) * (1.0f / 32767.0f), -1.0f, 1.0f);
    float3 n = float3(f.x, f.y, 1.0f - abs(f.x) - abs(f.y));
    const float t = saturate(-n.z);
    n.x += (n.x >= 0.0f) ? -t : t;
    n.y += (n.y >= 0.0f) ? -t : t;
    return normalize(n);
}

void RestirPackRadiance(float3 rad, bool isSky, bool isValid, uint M, out uint outRG, out uint outBFlagsM) {
    const float3 c = clamp(rad, 0.0f, 65000.0f);
    outRG = (f32tof16(c.r) & 0xFFFFu) | ((f32tof16(c.g) & 0xFFFFu) << 16u);
    const uint b16 = f32tof16(c.b) & 0xFFFFu;
    const uint clampedM = min(M, 16383u);
    outBFlagsM = b16
        | (isSky ? RESTIR_RES_FLAG_IS_SKY : 0u)
        | (isValid ? RESTIR_RES_FLAG_IS_VALID : 0u)
        | (clampedM << 18u);
}

float3 RestirUnpackRadiance(uint radRG, uint radBFlagsM) {
    const float r = f16tof32(radRG & 0xFFFFu);
    const float g = f16tof32(radRG >> 16u);
    const float b = f16tof32(radBFlagsM & 0xFFFFu);
    return max(float3(r, g, b), 0.0f);
}

bool RestirIsSky(uint radBFlagsM) {
    return (radBFlagsM & RESTIR_RES_FLAG_IS_SKY) != 0u;
}

bool RestirIsValid(uint radBFlagsM) {
    return (radBFlagsM & RESTIR_RES_FLAG_IS_VALID) != 0u;
}

uint RestirGetM(uint radBFlagsM) {
    return radBFlagsM >> 18u;
}

RestirReservoir MakeEmptyReservoir() {
    RestirReservoir r;
    r.samplePos = float3(0.0f, 0.0f, 0.0f);
    r.packedNormal = 0u;
    r.radRG = 0u;
    r.radB_Flags_M = 0u;
    r.W = 0.0f;
    r.aux = 0.0f;
    return r;
}

uint RestirPcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

uint RestirInitRng(uint2 px, uint frame, uint salt) {
    return RestirPcgHash(px.x + RestirPcgHash(px.y + RestirPcgHash(frame * 1664525u + salt)));
}

float RestirNextFloat(inout uint rng) {
    rng = RestirPcgHash(rng);
    return float(rng & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

float RestirIgn(float2 px) {
    return frac(52.9829189f * frac(dot(px, float2(0.06711056f, 0.00583715f))));
}

float2 RestirBlueNoise2(uint2 px, uint frame, uint salt) {
    const float2 r2 = float2(0.7548776662466927f, 0.5698402909980532f);
    const float t = float((frame + salt * 13u) & 2047u);
    return float2(
        frac(RestirIgn(float2(px) + float2(salt * 7.0f, salt * 11.0f)) + t * r2.x),
        frac(RestirIgn(float2(px) + float2(17.0f + salt * 13.0f, 59.0f + salt * 5.0f)) + t * r2.y));
}

void RestirBuildOnb(float3 n, out float3 t, out float3 b) {
    const float s = (n.z >= 0.0f) ? 1.0f : -1.0f;
    const float a = -1.0f / (s + n.z);
    const float k = n.x * n.y * a;
    t = float3(1.0f + s * n.x * n.x * a, s * k, -s * n.x);
    b = float3(k, s + n.y * n.y * a, -n.y);
}

float3 RestirCosineHemisphere(float2 u) {
    const float phi = 2.0f * PI * u.x;
    const float sinTheta = sqrt(saturate(u.y));
    const float cosTheta = sqrt(saturate(1.0f - u.y));
    return float3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
}

// Heitz (2018) "Sampling the GGX Distribution of Visible Normals"
float3 RestirSampleGGXVNDF(float3 Ve, float alpha, float2 u) {
    const float3 Vh = normalize(float3(alpha * Ve.x, alpha * Ve.y, Ve.z));
    const float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
    const float3 T1 = (lensq > 1e-7f) ? (float3(-Vh.y, Vh.x, 0.0f) * rsqrt(lensq)) : float3(1.0f, 0.0f, 0.0f);
    const float3 T2 = cross(Vh, T1);

    const float r = sqrt(saturate(u.x));
    const float phi = 2.0f * PI * u.y;
    float t1 = r * cos(phi);
    float t2 = r * sin(phi);
    const float s = 0.5f * (1.0f + Vh.z);
    t2 = (1.0f - s) * sqrt(max(0.0f, 1.0f - t1 * t1)) + s * t2;

    const float3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0f, 1.0f - t1 * t1 - t2 * t2)) * Vh;
    return normalize(float3(alpha * Nh.x, alpha * Nh.y, max(0.0f, Nh.z)));
}

float RestirGgxD(float ndoth, float alpha) {
    const float a2 = alpha * alpha;
    const float d = (ndoth * ndoth) * (a2 - 1.0f) + 1.0f;
    return a2 / max(PI * d * d, 1e-6f);
}

float RestirGgxG1(float ndotv, float alpha) {
    const float a2 = alpha * alpha;
    return (2.0f * ndotv) / max(ndotv + sqrt(a2 + (1.0f - a2) * ndotv * ndotv), 1e-5f);
}

// PDF of sampling outgoing reflection direction L via GGX VNDF (zero-rsqrt algebraic ndoth^2!)
float RestirEvalGgxVndfPdf(float3 N, float3 V, float3 L, float roughness) {
    const float ndotv = max(dot(N, V), 1e-4f);
    const float ndotl = dot(N, L);
    if (ndotl <= 1e-4f) {
        return 0.0f;
    }
    const float3 Hraw = V + L;
    const float hLenSq = max(dot(Hraw, Hraw), 1e-8f);
    const float ndothRaw = max(dot(N, Hraw), 0.0f);
    const float ndoth2 = (ndothRaw * ndothRaw) * rcp(hLenSq);
    const float alpha = max(roughness * roughness, 0.002f);
    const float a2 = alpha * alpha;
    const float d = ndoth2 * (a2 - 1.0f) + 1.0f;
    const float D = a2 * rcp(max(PI * d * d, 1e-6f));
    const float G1 = RestirGgxG1(ndotv, alpha);
    return (D * G1) * rcp(max(4.0f * ndotv, 1e-5f));
}

float3 RestirReconstructWorldPos(float2 uv, float depth, row_major float4x4 invViewProj) {
    const float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    const float4 worldH = mul(float4(ndc, depth, 1.0f), invViewProj);
    return worldH.xyz / max(abs(worldH.w), 1e-6f);
}

// Canonical full-res pixel coordinate for trace pixel tpx at resShift = 0 (Full), 1 (Half), 2 (Quarter).
uint2 RestirTraceToFullPx(RestirConstants rc, uint2 tracePx) {
    const uint subOff = (rc.resShift >= 2u) ? 1u : 0u;
    return min((tracePx << rc.resShift) + subOff, rc.fullResolution - 1u);
}

// Reprojects a current jittered full-res UV & worldPos into previous frame's jitter-matched UV
// using exact previous-frame jitter (prevUnjitteredUv + prevJitterUv), and outputs unjittered screen velocity in pixels.
bool RestirReprojectPrevFullUvEx(
    RestirConstants rc,
    float2 currFullUv,
    float3 worldPos,
    out float2 outPrevFullUv,
    out float outExpectedPrevDepth,
    out float outUnjitVelPx)
{
    outPrevFullUv = float2(-1.0f, -1.0f);
    outExpectedPrevDepth = 0.0f;
    outUnjitVelPx = 0.0f;
    const float4 prevClip = mul(float4(worldPos, 1.0f), rc.prevViewProj);
    if (prevClip.w <= 1e-5f) {
        return false;
    }
    const float invW = rcp(prevClip.w);
    const float2 prevNdc = prevClip.xy * invW;
    const float2 prevUnjitteredUv = float2(prevNdc.x * 0.5f + 0.5f, 0.5f - prevNdc.y * 0.5f);
    const float2 currUnjitteredUv = currFullUv - rc.currJitterUv;
    outUnjitVelPx = length((currUnjitteredUv - prevUnjitteredUv) * float2(rc.fullResolution));
    outPrevFullUv = prevUnjitteredUv + rc.prevJitterUv;
    outExpectedPrevDepth = saturate(prevClip.z * invW);
    return all(outPrevFullUv >= 0.0f) && all(outPrevFullUv <= 1.0f);
}

bool RestirReprojectPrevFullUv(
    RestirConstants rc,
    float2 currFullUv,
    float3 worldPos,
    out float2 outPrevFullUv,
    out float outExpectedPrevDepth)
{
    float unjitVelPx;
    return RestirReprojectPrevFullUvEx(rc, currFullUv, worldPos, outPrevFullUv, outExpectedPrevDepth, unjitVelPx);
}

// Exact mapping from full-res UV to continuous trace-res texel index (0..traceRes-1), exact for odd viewports (e.g. 1920x991).
float2 RestirFullUvToTraceCoord(RestirConstants rc, float2 fullUv) {
    if (rc.resShift == 0u) {
        return fullUv * float2(rc.fullResolution) - 0.5f;
    }
    const float invScale = 1.0f / float(1u << rc.resShift);
    const float subOff = (rc.resShift >= 2u) ? 1.0f : 0.0f;
    const float2 fullPxF = fullUv * float2(rc.fullResolution) - 0.5f;
    return (fullPxF - subOff) * invScale;
}

float3 RestirSoftClampRadiance(float3 c, float maxLum) {
    c = max(c, 0.0f);
    if (any(isnan(c)) || any(isinf(c))) {
        return float3(0.0f, 0.0f, 0.0f);
    }
    const float lum = RestirLuminance(c);
    if (lum > maxLum && lum > 1e-6f) {
        return c * (maxLum / lum);
    }
    return c;
}

// -----------------------------------------------------------------------------
// Physical Atmospheric Sky-View LUT Evaluation (matches shaders/sky_sun.hlsl)
// Returns pre-exposed HDR radiance for any world-space direction.
// -----------------------------------------------------------------------------

float RestirCornetteShanksMie(float cosTheta, float g) {
    const float g2 = g * g;
    const float denom = max(1.0f + g2 - 2.0f * g * cosTheta, 1e-4f);
    return (3.0f / (8.0f * PI)) * ((1.0f - g2) * (1.0f + cosTheta * cosTheta)) / ((2.0f + g2) * denom * sqrt(denom));
}

float RestirHenyeyGreenstein(float cosTheta, float g) {
    const float g2 = g * g;
    const float denom = max(1.0f + g2 - 2.0f * g * cosTheta, 1e-4f);
    return (1.0f - g2) / (4.0f * PI * denom * sqrt(denom));
}

float RestirGetSunLuxScale(RestirConstants rc) {
    if (rc.sceneCbvIndex == RESTIR_INVALID_DESCRIPTOR) {
        return 1.0f;
    }
    ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[rc.sceneCbvIndex];
    return clamp(max(scene.sun.sunIlluminanceLux, 0.0f) * (1.0f / 120000.0f), 0.0f, 2.0f);
}

float3 RestirSampleSkyPreExposedWithLux(RestirConstants rc, float3 rayDir, bool includeSunLobe, float sunLuxScale) {
    const float3 dir = normalize(rayDir);
    if (sunLuxScale <= 1e-5f) {
        return float3(0.0f, 0.0f, 0.0f);
    }

    if (rc.skyViewLutSrvIndex == RESTIR_INVALID_DESCRIPTOR) {
        const float sunHeight = saturate(rc.sunDirectionAndPreExp.y * 2.0f + 0.12f) * sunLuxScale;
        const float3 groundNits = float3(900.0f, 1000.0f, 1100.0f) * sunHeight;
        const float3 skyNits = float3(3000.0f, 3800.0f, 5200.0f) * sunHeight;
        return lerp(groundNits, skyNits, saturate(dir.y * 1.5f + 0.35f)) * rc.preExposure;
    }

    Texture2DArray<float4> skyLut = ResourceDescriptorHeap[rc.skyViewLutSrvIndex];
    SamplerState linearClamp = SamplerDescriptorHeap[rc.linearClampSamplerIndex];

    const float3 sunDir = normalize(rc.sunDirectionAndPreExp.xyz);
    const float observerRadiusKm = GetAtmosphereObserverRadiusKm(rc.cameraPos.y);

    const float mu = dir.y;
    const float sunMu = sunDir.y;
    const float cosRaySun = clamp(dot(dir, sunDir), -1.0f, 1.0f);

    const float muHorizon = GetHorizonCosZenith(observerRadiusKm);
    const float elevHorizon = asin(clamp(muHorizon, -1.0f, 1.0f));
    const bool hitGround = (mu <= muHorizon);

    const float cosElev = sqrt(saturate(1.0f - mu * mu));
    const float sinSun = sqrt(saturate(1.0f - sunMu * sunMu));
    const float denom = cosElev * sinSun;
    const float cosAz = (denom > 1e-6f) ? clamp((cosRaySun - mu * sunMu) / denom, -1.0f, 1.0f) : 1.0f;
    const float u = acos(cosAz) * (1.0f / PI);
    const float uTex = (0.5f + u * (RESTIR_SKY_LUT_WIDTH - 1.0f)) / RESTIR_SKY_LUT_WIDTH;

    const float elev = asin(clamp(mu, -1.0f, 1.0f));
    float vTex;
    if (!hitGround) {
        const float t = sqrt(saturate((elev - elevHorizon) / max(0.5f * PI - elevHorizon, 1e-5f)));
        vTex = (0.5f + t * (RESTIR_SKY_LUT_HALF_H - 1.0f)) / RESTIR_SKY_LUT_HEIGHT;
    } else {
        const float t = sqrt(saturate((elevHorizon - elev) / max(elevHorizon + 0.5f * PI, 1e-5f)));
        vTex = (RESTIR_SKY_LUT_HALF_H + 0.5f + t * (RESTIR_SKY_LUT_HALF_H - 1.0f)) / RESTIR_SKY_LUT_HEIGHT;
    }

    const float3 baseRad = skyLut.SampleLevel(linearClamp, float3(uTex, vTex, 0.0f), 0.0f).rgb;
    const float3 mieBaseRad = skyLut.SampleLevel(linearClamp, float3(uTex, vTex, 1.0f), 0.0f).rgb;

    if (includeSunLobe) {
        // Reflections: keep crisp sky + Mie sun lobe above horizon, softly grounded below horizon
        const float phaseM = 0.65f * RestirCornetteShanksMie(cosRaySun, 0.76f) + 0.35f * RestirHenyeyGreenstein(cosRaySun, 0.94f);
        float3 skyNits = (baseRad + mieBaseRad * phaseM) * (1.0f / RESTIR_SKY_LUT_SCALE);
        const float horizonDamp = lerp(0.28f, 0.85f, smoothstep(-0.15f, 0.25f, mu));
        return min(max(skyNits * horizonDamp * rc.preExposure, 0.0f), 48.0f);
    } else {
        // Diffuse GI: physically balanced open sky overhead (~3x dimmer than sunlit diffuse walls, matching real daylight!)
        // + sun-warmed grounded architectural fill for horizontal/downward canyon misses so warm sunlit wall bounces
        // and colored surfaces are NEVER washed out by pure Rayleigh blue.
        const float phaseSoft = 0.30f * RestirCornetteShanksMie(cosRaySun, 0.55f);
        float3 skyNits = (baseRad + mieBaseRad * phaseSoft) * (1.0f / RESTIR_SKY_LUT_SCALE);
        const float skyLum = RestirLuminance(skyNits);
        const float horizonDesat = lerp(0.50f, 0.15f, smoothstep(0.0f, 0.65f, mu));
        skyNits = lerp(skyNits, float3(skyLum * 1.05f, skyLum * 1.00f, skyLum * 0.92f), horizonDesat);

        const float sunHeight = saturate(sunMu * 2.0f + 0.12f) * sunLuxScale;
        // Sun-warmed architectural/ground bounce for below-horizon misses (physically scaled by sun illuminance)
        const float3 warmGroundNits = float3(2100.0f, 1780.0f, 1450.0f) * sunHeight;
        const float skyMix = smoothstep(-0.08f, 0.45f, mu);
        const float3 envNits = lerp(warmGroundNits, skyNits * 0.48f, skyMix);
        return min(max(envNits * rc.preExposure, 0.0f), 16.0f);
    }
}

float3 RestirSampleSkyPreExposed(RestirConstants rc, float3 rayDir, bool includeSunLobe) {
    return RestirSampleSkyPreExposedWithLux(rc, rayDir, includeSunLobe, RestirGetSunLuxScale(rc));
}

// -----------------------------------------------------------------------------
// Solid-Angle Jacobian for Spatiotemporal Reservoir Reuse (Ouyang et al. 2021)
// Returns |d omega_q / d omega_r| clamped smoothly so surface bounces survive reuse.
// -----------------------------------------------------------------------------

float ComputeRestirJacobian(
    float3 qPos,
    float3 rPos,
    float3 samplePos,
    float3 sampleNormal,
    bool isSky)
{
    if (isSky) {
        return 1.0f;
    }

    const float3 vr = samplePos - rPos;
    const float3 vq = samplePos - qPos;
    const float distR2 = dot(vr, vr);
    const float distQ2 = dot(vq, vq);
    if (distR2 < 1e-4f || distQ2 < 1e-4f) {
        return 0.0f;
    }

    const float invDistR = rsqrt(distR2);
    const float invDistQ = rsqrt(distQ2);
    const float dotR = max(dot(sampleNormal, -vr), 0.0f);
    const float dotQ = max(dot(sampleNormal, -vq), 0.0f);
    const float cosPhiR = dotR * invDistR;
    const float cosPhiQ = dotQ * invDistQ;

    if (cosPhiR < 0.02f || cosPhiQ < 0.02f) {
        return 0.0f;
    }

    const float invDistR3 = invDistR * rcp(distR2);
    const float invDistQ3 = invDistQ * rcp(distQ2);
    const float jac = (dotQ * invDistQ3) * rcp(max(dotR * invDistR3, 1e-12f));
    if (isnan(jac) || isinf(jac)) {
        return 0.0f;
    }
    return clamp(jac, 0.25f, 4.0f);
}

// Combined Jacobian + normalized direction from qPos -> samplePos (eliminates redundant rsqrt + fdiv in spatial reuse!)
float ComputeRestirJacobianAndDir(
    float3 qPos,
    float3 rPos,
    float3 samplePos,
    float3 sampleNormal,
    bool isSky,
    out float3 outQDir)
{
    if (isSky) {
        outQDir = sampleNormal;
        return 1.0f;
    }

    const float3 vr = samplePos - rPos;
    const float3 vq = samplePos - qPos;
    const float distR2 = dot(vr, vr);
    const float distQ2 = dot(vq, vq);
    if (distR2 < 1e-4f || distQ2 < 1e-4f) {
        outQDir = float3(0.0f, 1.0f, 0.0f);
        return 0.0f;
    }

    const float invDistR = rsqrt(distR2);
    const float invDistQ = rsqrt(distQ2);
    outQDir = vq * invDistQ;
    const float cosPhiR = max(dot(sampleNormal, -vr) * invDistR, 0.0f);
    const float cosPhiQ = max(dot(sampleNormal, -outQDir), 0.0f);

    if (cosPhiR < 0.02f || cosPhiQ < 0.02f) {
        return 0.0f;
    }

    const float jac = (cosPhiQ * distR2) * rcp(max(cosPhiR * distQ2, 1e-12f));
    if (isnan(jac) || isinf(jac)) {
        return 0.0f;
    }
    return clamp(jac, 0.25f, 4.0f);
}

// -----------------------------------------------------------------------------
// Screen-Space Radiance Lookup (Previous-Frame HDR Radiance Pyramid)
// -----------------------------------------------------------------------------

bool SamplePrevScreenRadiance(
    RestirConstants rc,
    float3 hitWorldPos,
    float mipLevel,
    float maxRadianceClamp,
    out float3 outPreExposedRad)
{
    outPreExposedRad = float3(0.0f, 0.0f, 0.0f);
    if ((rc.flags & RESTIR_FLAG_PREV_RADIANCE_VALID) == 0u ||
        (rc.flags & RESTIR_FLAG_PREV_RADIANCE_FRESH) == 0u ||
        rc.prevRadianceFullSrvIndex == RESTIR_INVALID_DESCRIPTOR) {
        return false;
    }

    const float4 prevClip = mul(float4(hitWorldPos, 1.0f), rc.prevRadViewProj);
    if (prevClip.w <= 1e-5f) {
        return false;
    }
    const float3 prevNdc = prevClip.xyz / prevClip.w;
    const float2 prevUv = float2(prevNdc.x * 0.5f + 0.5f, 0.5f - prevNdc.y * 0.5f);
    if (any(prevUv < 0.004f) || any(prevUv > 0.996f) || prevNdc.z <= 0.0f || prevNdc.z >= 1.0f) {
        return false;
    }

    // Validate against previous depth to prevent reading background/foreground radiance on disoccluded hits.
    if (rc.prevDepthSrvIndex != RESTIR_INVALID_DESCRIPTOR) {
        Texture2D<float> prevDepthTex = ResourceDescriptorHeap[rc.prevDepthSrvIndex];
        SamplerState ptClamp = SamplerDescriptorHeap[rc.pointClampSamplerIndex];
        const float prevZ = prevDepthTex.SampleLevel(ptClamp, prevUv, 0.0f);
        if (prevZ <= 0.0f) {
            return false;
        }
        const float relDiff = abs(prevZ - prevNdc.z) / max(prevZ, 1e-4f);
        if (relDiff > 0.14f) {
            return false;
        }
    }

    Texture2D<float4> prevRadTex = ResourceDescriptorHeap[rc.prevRadianceFullSrvIndex];
    SamplerState linClamp = SamplerDescriptorHeap[rc.linearClampSamplerIndex];
    const float clampedMip = clamp(mipLevel, 0.0f, float(max(rc.radMipCount, 1u) - 1u));
    const float3 rad = prevRadTex.SampleLevel(linClamp, prevUv, clampedMip).rgb * rc.preExposureRatio;
    outPreExposedRad = RestirSoftClampRadiance(rad, maxRadianceClamp);
    return true;
}

// Lightweight direct-lit (sun + pre-evaluated env) fallback for confirmed screen-space hits when
// prevRadiance is disoccluded or stale (single shared env evaluation keeps shader compact!).
float3 RestirEvaluateHitDirectFallbackWithEnv(
    RestirConstants rc,
    int2 hitPx,
    float3 hitNormal,
    float3 hitEnv,
    float maxRadianceClamp)
{
    Texture2D<float4> gbufA = ResourceDescriptorHeap[rc.gbufASrvIndex];
    const float3 hitAlbedo = gbufA.Load(int3(hitPx, 0)).rgb;

    float3 directPreExp = float3(0.0f, 0.0f, 0.0f);
    if (rc.sceneCbvIndex != RESTIR_INVALID_DESCRIPTOR) {
        ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[rc.sceneCbvIndex];
        const float3 sunDir = normalize(scene.sun.sunDirection);
        const float ndotl = max(dot(hitNormal, sunDir), 0.0f);
        if (ndotl > 0.0f && scene.sun.sunIlluminanceLux > 0.0f) {
            float sunShadow = 0.5f;
            if (rc.sunShadowSrvIndex != RESTIR_INVALID_DESCRIPTOR) {
                Texture2D<float> sunShadowTex = ResourceDescriptorHeap[rc.sunShadowSrvIndex];
                sunShadow = saturate(sunShadowTex.Load(int3(hitPx, 0)));
            }
            if (sunShadow > 0.0f) {
                const float observerRadiusKm = GetAtmosphereObserverRadiusKm(scene.cameraPos.y);
                const float3 sunT = EvaluateSunTransmittance(
                    scene.transmittanceLutSrvIndex,
                    scene.linearClampSamplerIndex,
                    observerRadiusKm,
                    sunDir.y,
                    scene.sun.sunAngularRadius);
                const float3 sunIllum = scene.sun.sunIlluminanceLux * scene.sun.sunColor * sunT;
                directPreExp = (hitAlbedo * (1.0f / PI)) * sunIllum * (ndotl * sunShadow * rc.preExposure);
            }
        }
    }

    return RestirSoftClampRadiance(directPreExp + hitAlbedo * hitEnv, maxRadianceClamp);
}

// Estimates a robust firefly-resistant geometric mean luminance from m_prevRadiance mips 1..4 alpha
// (ignores empty black void texels and is 10-20x less poisoned by bright emissive light panels than arithmetic mean!).
float RestirSampleSceneGeoMeanLum(RestirConstants rc, float2 fallbackUv) {
    if ((rc.flags & RESTIR_FLAG_PREV_RADIANCE_VALID) == 0u ||
        (rc.flags & RESTIR_FLAG_PREV_RADIANCE_FRESH) == 0u ||
        rc.prevRadianceFullSrvIndex == RESTIR_INVALID_DESCRIPTOR ||
        rc.radMipCount < 2u) {
        return -1.0f;
    }
    Texture2D<float4> prevRadTex = ResourceDescriptorHeap[rc.prevRadianceFullSrvIndex];
    SamplerState ptClamp = SamplerDescriptorHeap[rc.pointClampSamplerIndex];
    const float coarseMip = float(max(rc.radMipCount, 2u) - 1u);

    // 5 spread probes across the viewport ignore localized ceiling lamps & empty sky/void borders
    static const float2 kProbes[5] = {
        float2(0.50f, 0.52f),
        float2(0.36f, 0.50f),
        float2(0.64f, 0.50f),
        float2(0.50f, 0.72f),
        float2(0.50f, 0.34f)
    };
    // Branchless register sorting network over 5 probes (empty void texels sort to +100.0f, zero scratch spill!)
    float v0 = prevRadTex.SampleLevel(ptClamp, kProbes[0], coarseMip).a;
    float v1 = prevRadTex.SampleLevel(ptClamp, kProbes[1], coarseMip).a;
    float v2 = prevRadTex.SampleLevel(ptClamp, kProbes[2], coarseMip).a;
    float v3 = prevRadTex.SampleLevel(ptClamp, kProbes[3], coarseMip).a;
    float v4 = prevRadTex.SampleLevel(ptClamp, kProbes[4], coarseMip).a;
    uint cnt = (v0 > -29.0f ? 1u : 0u) + (v1 > -29.0f ? 1u : 0u) + (v2 > -29.0f ? 1u : 0u)
             + (v3 > -29.0f ? 1u : 0u) + (v4 > -29.0f ? 1u : 0u);
    if (cnt == 0u) {
        const float lv = prevRadTex.SampleLevel(ptClamp, clamp(fallbackUv, 0.05f, 0.95f), coarseMip).a;
        return (lv > -29.0f) ? (exp2(lv) * rc.preExposureRatio) : -1.0f;
    }
    v0 = (v0 > -29.0f) ? v0 : 100.0f;
    v1 = (v1 > -29.0f) ? v1 : 100.0f;
    v2 = (v2 > -29.0f) ? v2 : 100.0f;
    v3 = (v3 > -29.0f) ? v3 : 100.0f;
    v4 = (v4 > -29.0f) ? v4 : 100.0f;
    float tmp;
    if (v0 > v1) { tmp = v0; v0 = v1; v1 = tmp; }
    if (v3 > v4) { tmp = v3; v3 = v4; v4 = tmp; }
    if (v2 > v4) { tmp = v2; v2 = v4; v4 = tmp; }
    if (v2 > v3) { tmp = v2; v2 = v3; v3 = tmp; }
    if (v0 > v3) { tmp = v0; v0 = v3; v3 = tmp; }
    if (v0 > v2) { tmp = v0; v0 = v2; v2 = tmp; }
    if (v1 > v4) { tmp = v1; v1 = v4; v4 = tmp; }
    if (v1 > v3) { tmp = v1; v1 = v3; v3 = tmp; }
    if (v1 > v2) { tmp = v1; v1 = v2; v2 = tmp; }
    // Lower-median of valid probes (stays locked on diffuse walls even if 1-2 probes hit a bright lamp or empty void)
    const float pickLog = (cnt >= 4u) ? v1 : ((cnt == 3u) ? v1 : v0);
    return exp2(pickLog) * rc.preExposureRatio;
}

// Clamped coarse off-screen bounce assist for screen-space GI misses (takes pre-evaluated baseEnv!).
float3 RestirSampleGiMissRadianceWithEnv(RestirConstants rc, float3 rayDirWorld, float2 exitUv, float3 baseEnv, float sceneGeoMeanLum) {
    if ((rc.flags & RESTIR_FLAG_PREV_RADIANCE_VALID) != 0u &&
        (rc.flags & RESTIR_FLAG_PREV_RADIANCE_FRESH) != 0u &&
        rc.prevRadianceFullSrvIndex != RESTIR_INVALID_DESCRIPTOR) {
        const float baseLum = RestirLuminance(baseEnv);
        const bool isSunlessInterior = (baseLum < 1e-3f);
        Texture2D<float4> prevRadTex = ResourceDescriptorHeap[rc.prevRadianceFullSrvIndex];
        SamplerState linClamp = SamplerDescriptorHeap[rc.linearClampSamplerIndex];
        const float coarseMip = float(max(rc.radMipCount, 1u) - 1u);

        if (isSunlessInterior) {
            // Exposure- & room-relative miss cap kills 150x ceiling-light smears inside mip 4!
            const float missMaxLum = (sceneGeoMeanLum > 0.0f) ? min(2.1f, sceneGeoMeanLum * 2.25f) : 2.1f;
            const float3 camRight = RestirSafeNormalize(
                float3(rc.viewProj[0][0], rc.viewProj[1][0], rc.viewProj[2][0]),
                float3(1.0f, 0.0f, 0.0f));
            const float3 camFwd = RestirSafeNormalize(
                float3(rc.viewProj[0][3], rc.viewProj[1][3], rc.viewProj[2][3]),
                float3(0.0f, 0.0f, 1.0f));

            const float fwdAlign = dot(rayDirWorld, camFwd);
            const float sideSign = dot(rayDirWorld, camRight);
            const float sideBias = abs(sideSign);
            const float vertAlign = abs(rayDirWorld.y);
            const float interiorReach = saturate(max(
                smoothstep(-0.30f, 0.35f, fwdAlign),
                max(smoothstep(0.45f, 0.85f, sideBias), smoothstep(0.55f, 0.90f, vertAlign))));
            if (interiorReach <= 1e-3f) {
                return float3(0.0f, 0.0f, 0.0f);
            }

            Texture2D<float> maxHzb = ResourceDescriptorHeap[rc.maxHzbFullSrvIndex];
            SamplerState ptClamp = SamplerDescriptorHeap[rc.pointClampSamplerIndex];
            const float hzbCoarseMip = float(max(rc.hzbMipCount, 1u) - 1u);

            const float sideY = clamp(0.56f - rayDirWorld.y * 0.22f, 0.30f, 0.85f);
            const float2 sideUvOuter = float2(clamp(0.5f + sideSign * 0.20f, 0.08f, 0.92f), sideY);
            const float2 sideUvInner = float2(clamp(0.5f + sideSign * 0.12f, 0.08f, 0.92f), sideY);
            const float2 exitClamped = clamp(exitUv, float2(0.08f, 0.08f), float2(0.92f, 0.92f));

            float3 radSum = float3(0.0f, 0.0f, 0.0f);
            float wSum = 0.0f;
            const float sw = 0.8f + 1.8f * sideBias;
            if (maxHzb.SampleLevel(ptClamp, sideUvOuter, hzbCoarseMip) > 0.0f) {
                radSum += RestirSoftClampRadiance(prevRadTex.SampleLevel(linClamp, sideUvOuter, coarseMip).rgb * rc.preExposureRatio, missMaxLum) * sw;
                wSum += sw;
            } else if (maxHzb.SampleLevel(ptClamp, sideUvInner, hzbCoarseMip) > 0.0f) {
                radSum += RestirSoftClampRadiance(prevRadTex.SampleLevel(linClamp, sideUvInner, coarseMip).rgb * rc.preExposureRatio, missMaxLum) * sw;
                wSum += sw;
            }
            if (maxHzb.SampleLevel(ptClamp, exitClamped, hzbCoarseMip) > 0.0f) {
                const float ew = lerp(1.8f, 0.8f, sideBias);
                radSum += RestirSoftClampRadiance(prevRadTex.SampleLevel(linClamp, exitClamped, coarseMip).rgb * rc.preExposureRatio, missMaxLum) * ew;
                wSum += ew;
            }

            const float3 localEnv = (wSum > 1e-4f)
                ? ((radSum / wSum) * interiorReach * 0.65f)
                : float3(0.0f, 0.0f, 0.0f);
            return RestirSoftClampRadiance(localEnv * rc.giBounceDamping, missMaxLum);
        }

        const float canyonWeight = 1.0f - smoothstep(0.28f, 0.85f, rayDirWorld.y);
        if (canyonWeight > 0.01f) {
            const float2 clampedUv = clamp(exitUv, float2(0.05f, 0.05f), float2(0.95f, 0.95f));
            const float2 inwardUv = lerp(clampedUv, float2(0.5f, 0.5f), 0.10f);
            const float3 edgeRadA = prevRadTex.SampleLevel(linClamp, clampedUv, coarseMip).rgb * rc.preExposureRatio;
            const float3 edgeRadB = prevRadTex.SampleLevel(linClamp, inwardUv, coarseMip).rgb * rc.preExposureRatio;
            const float3 edgeRad = lerp(edgeRadA, edgeRadB, 0.35f);
            const float safeBaseLum = max(baseLum, 1e-4f);
            const float edgeLum = RestirLuminance(edgeRad);
            const float energyConf = smoothstep(safeBaseLum * 0.18f, safeBaseLum * 0.85f, edgeLum);
            const float maxAllowedLum = max(safeBaseLum * 2.8f, 0.22f);
            const float3 safeEdgeRad = RestirSoftClampRadiance(edgeRad * 0.92f, maxAllowedLum);
            return lerp(baseEnv, safeEdgeRad, canyonWeight * energyConf * 0.58f);
        }
    }
    return baseEnv;
}

// -----------------------------------------------------------------------------
// Trace Result Struct shared by Non-DXR Hi-Z Path and DXR 1.1+ RayQuery Path
// -----------------------------------------------------------------------------

struct RestirTraceHit {
    bool   hit;
    float3 hitPos;
    float3 hitNormal;
    float3 radiance; // pre-exposed HDR radiance
    float  hitDist;
};

// -----------------------------------------------------------------------------
// Path B: GPU-Accelerated Non-DXR Conservative Reverse-Z Max-Hi-Z Raymarch
// Works at high framerate on GTX 1660 Super and any SM 6.9 GPU!
// Pure single-exit raymarch structs keep ray loops compact (low VGPR, high occupancy)
// and ensure Sky/Miss/DirectFallback shading is emitted ONCE outside the loop.
// -----------------------------------------------------------------------------

struct RestirSsHitInfo {
    bool   hit;
    float  hitDepth;
    float2 hitUv;
    float2 exitUv;
};

RestirSsHitInfo RestirMarchScreenSpaceGi(
    RestirConstants rc,
    row_major float4x4 currViewProj,
    row_major float4x4 currInvViewProj,
    float3 surfWorldPos,
    float3 originGeoNormal,
    float3 originWorld,
    float3 rayDirWorld,
    float maxDist,
    float jitter01)
{
    RestirSsHitInfo info;
    info.hit = false;
    info.hitDepth = 0.0f;
    info.hitUv = float2(0.0f, 0.0f);
    info.exitUv = float2(0.5f, 0.5f);

    const float4 clip0 = mul(float4(originWorld, 1.0f), currViewProj);
    if (clip0.w <= 1e-4f) {
        return info;
    }

    float3 endWorld = originWorld + rayDirWorld * maxDist;
    float4 clip1 = mul(float4(endWorld, 1.0f), currViewProj);
    if (clip1.w < 0.05f) {
        const float tClip = (clip0.w - 0.05f) / max(clip0.w - clip1.w, 1e-5f);
        if (tClip <= 0.01f) {
            return info;
        }
        endWorld = originWorld + rayDirWorld * (maxDist * saturate(tClip));
        clip1 = mul(float4(endWorld, 1.0f), currViewProj);
    }

    const float invW0 = rcp(clip0.w);
    const float invW1 = rcp(clip1.w);
    const float3 ndc0 = clip0.xyz * invW0;
    const float3 ndc1 = clip1.xyz * invW1;
    const float3 ss0 = float3(ndc0.x * 0.5f + 0.5f, 0.5f - ndc0.y * 0.5f, ndc0.z);
    const float3 ss1 = float3(ndc1.x * 0.5f + 0.5f, 0.5f - ndc1.y * 0.5f, ndc1.z);

    const float3 delta = ss1 - ss0;
    const float2 fullDims = float2(rc.fullResolution);
    const float pxLen = length(delta.xy * fullDims);
    if (pxLen < 2.0f) {
        return info;
    }

    const float invDeltaX = (abs(delta.x) > 1e-6f) ? rcp(delta.x) : 0.0f;
    const float invDeltaY = (abs(delta.y) > 1e-6f) ? rcp(delta.y) : 0.0f;
    const float ss0BiasX = (abs(delta.x) > 1e-6f) ? (-ss0.x * invDeltaX) : 1e9f;
    const float ss0BiasY = (abs(delta.y) > 1e-6f) ? (-ss0.y * invDeltaY) : 1e9f;

    float tEnd = 1.0f;
    if (abs(delta.x) > 1e-6f) {
        tEnd = min(tEnd, (delta.x > 0.0f ? 1.0f : 0.0f) * invDeltaX + ss0BiasX);
    }
    if (abs(delta.y) > 1e-6f) {
        tEnd = min(tEnd, (delta.y > 0.0f ? 1.0f : 0.0f) * invDeltaY + ss0BiasY);
    }
    tEnd = saturate(tEnd);
    info.exitUv = (ss0 + delta * tEnd).xy;
    if (tEnd <= 1e-4f) {
        return info;
    }

    Texture2D<float> srcDepth = ResourceDescriptorHeap[rc.depthSrvIndex];
    Texture2D<float> maxHzb = ResourceDescriptorHeap[rc.maxHzbFullSrvIndex];
    SamplerState ptClamp = SamplerDescriptorHeap[rc.pointClampSamplerIndex];

    // maxHzb is a half-res R16_FLOAT conservative pyramid (~1.26 MB -> fits 100% in GTX 1660 Super L2!).
    const float camDist = length(surfWorldPos - rc.cameraPos.xyz);
    const float minPlaneClearance = max(0.012f, camDist * 0.0012f);
    // Exact screen-space half-space plane test replaces 4x4 matrix multiply inside the loop!
    const float4 planeSs = RestirBuildScreenSpacePlane(currInvViewProj, surfWorldPos, originGeoNormal, minPlaneClearance);

    // LH Infinite Reverse-Z: worldThick <= maxThick  <==>  (surfZ - p.z) <= (maxThick / nearPlane) * (p.z * surfZ)
    const float invNearPlane = rcp(max(clip0.z, 1e-4f));
    const float maxNearThickK = max(0.85f, camDist * 0.10f) * invNearPlane;
    const float minNearThickK = 0.005f * invNearPlane;
    const float maxHzbThickK = max(1.60f, camDist * 0.18f) * invNearPlane;
    const float minHzbThickK = 0.006f * invNearPlane;
    const float minRefThickK = 0.004f * invNearPlane;

    // Single unified L2-resident Max-Hi-Z march (up to 7 mips: half-res down to 1/128-res, ~1.27 MB R16_FLOAT!)
    // Preserves near-field sensitivity via 1-step exit gate + exact FP32 verification on mip-0 candidate hits.
    const float invPxLen = rcp(max(pxLen, 1.0f));
    const float tMin = max(1.5f * invPxLen, 0.0008f);
    const float tinyStep = max(invPxLen, 1e-4f);
    const float2 dirSign = float2(delta.x >= 0.0f ? 1.0f : -1.0f, delta.y >= 0.0f ? 1.0f : -1.0f);
    const float2 nextCorner = float2(delta.x >= 0.0f ? 1.0f : 0.0f, delta.y >= 0.0f ? 1.0f : 0.0f);

    bool foundHit = false;
    float hitTLo = tMin;
    float hitTHi = tMin;
    float hitDepth = 0.0f;

    float t = tMin + tinyStep * jitter01;
    float tPrevSafe = tMin;
    // GI is cosine-hemisphere integrated + 5+5 A-Trous denoised: minMip=1 (4x4 full-res px cell)
    // eliminates half of all mipUp/mipDn ping-ponging while staying inside L2-resident maxHzb!
    const int minMip = 1;
    int mip = minMip;
    const int maxHzbMip = int(min(max(rc.hzbMipCount, 1u), 6u) - 1u);
    bool hasExited = false;
    const float fastSkipStep = max(4.0f * tinyStep, 0.015f * tEnd);
    const float baseCrawl = 3.0f * tinyStep;
    float crawlStep = baseCrawl;
    // Keep raymarch loop decoupled from post-loop shading in DXC/driver compiler so register pressure stays low
    const uint kGiHzbSteps = 26u;
    uint giLoopIters = 0u;

    [loop]
    for (uint iter = 0u; iter < kGiHzbSteps && t < tEnd; ++iter) {
        giLoopIters += 1u;
        const float3 p = ss0 + delta * t;
        if (p.z <= 1e-6f || p.z >= 1.0f) {
            break;
        }
        const float cellZ = maxHzb.SampleLevel(ptClamp, p.xy, float(mip));
        if (p.z > cellZ) {
            if (iter > 0u) {
                hasExited = true;
            }
            crawlStep = baseCrawl;
            tPrevSafe = t;
            // Pure-ALU wave-uniform exact mip dimensions (bit-exact on odd viewports like 1920x991, zero divergent cbuffer load!)
            const uint mipShift = uint(mip) + 1u;
            const float2 mipDimsF = float2(
                float(max(1u, rc.fullResolution.x >> mipShift)),
                float(max(1u, rc.fullResolution.y >> mipShift)));
            const float2 cellIdx = floor(p.xy * mipDimsF + dirSign * 1e-4f);
            const float2 nextEdge = (cellIdx + nextCorner) * rcp(mipDimsF);
            const float tx = nextEdge.x * invDeltaX + ss0BiasX;
            const float ty = nextEdge.y * invDeltaY + ss0BiasY;
            t = max(min(tx, ty) + 0.15f * tinyStep, t + tinyStep);
            mip = min(mip + 1, maxHzbMip);
        } else if (mip > minMip) {
            mip -= 1;
        } else {
            if (hasExited && cellZ > 0.0f) {
                const float pzsz = max(p.z * cellZ, 1e-8f);
                const float dz = cellZ - p.z;
                if (dz > minHzbThickK * pzsz && dz <= maxHzbThickK * pzsz) {
                    if (dot(float4(p.xy, cellZ, 1.0f), planeSs) > 0.0f) {
                        foundHit = true;
                        hitTLo = tPrevSafe;
                        hitTHi = t;
                        hitDepth = cellZ;
                        break;
                    }
                }
                if (dz > maxHzbThickK * pzsz) {
                    tPrevSafe = t;
                    t += fastSkipStep;
                    continue;
                }
            }
            tPrevSafe = t;
            t += crawlStep;
            crawlStep = min(crawlStep * 1.5f, fastSkipStep);
        }
    }
    if (rc.reservedPad[0] != 0u) {
        info.exitUv = float2(asfloat(giLoopIters), t);
    }

    if (foundHit) {
        // 3-step exact FP32 mip-0 binary refinement confirms real geometry hit (eliminates phantom 4x4 maxHzb hits!).
        // Enforce planeSs > 0 inside refinement so curved corners/walls cannot snap back onto the origin surface.
        float tLo = hitTLo;
        float tHi = hitTHi;
        bool refinedHit = false;
        [unroll]
        for (uint r = 0u; r < 3u; ++r) {
            const float tMid = 0.5f * (tLo + tHi);
            const float3 pm = ss0 + delta * tMid;
            const float zm = srcDepth.SampleLevel(ptClamp, pm.xy, 0.0f);
            const float pzsz = max(pm.z * zm, 1e-8f);
            const float dz = zm - pm.z;
            if (zm > 0.0f && dz > minRefThickK * pzsz && dz <= maxHzbThickK * pzsz &&
                dot(float4(pm.xy, zm, 1.0f), planeSs) > 0.0f) {
                tHi = tMid;
                hitDepth = zm;
                refinedHit = true;
            } else {
                tLo = tMid;
            }
        }
        if (!refinedHit) {
            const float3 pe = ss0 + delta * tHi;
            const float ze = srcDepth.SampleLevel(ptClamp, pe.xy, 0.0f);
            const float pzsz = max(pe.z * ze, 1e-8f);
            const float dz = ze - pe.z;
            if (ze > 0.0f && dz > minRefThickK * pzsz && dz <= maxHzbThickK * pzsz &&
                dot(float4(pe.xy, ze, 1.0f), planeSs) > 0.0f) {
                hitDepth = ze;
                refinedHit = true;
            }
        }
        if (refinedHit) {
            info.hit = true;
            info.hitDepth = hitDepth;
            info.hitUv = (ss0 + delta * tHi).xy;
        }
    }
    return info;
}

RestirTraceHit RestirShadeScreenSpaceGiHit(
    RestirConstants rc,
    row_major float4x4 currInvViewProj,
    float3 surfWorldPos,
    float3 originGeoNormal,
    float3 originWorld,
    float3 rayDirWorld,
    RestirSsHitInfo info)
{
    RestirTraceHit result;
    result.hit = false;
    result.hitPos = originWorld + rayDirWorld * RESTIR_SKY_DIST;
    result.hitNormal = rayDirWorld;
    result.radiance = float3(0.0f, 0.0f, 0.0f);
    result.hitDist = RESTIR_SKY_DIST;

    bool validHit = false;
    bool gotPrevRad = false;
    bool isBackFaceHit = false;
    float edgeFade = 0.0f;
    float maxGiHitLum = 6.5f;
    int2 hitPx = int2(0, 0);
    float3 hitWorld = result.hitPos;
    float3 hitNormal = result.hitNormal;
    float3 hitRad = float3(0.0f, 0.0f, 0.0f);
    float hitDist = RESTIR_SKY_DIST;
    const float sunLuxScale = RestirGetSunLuxScale(rc);
    // Robust room/scene geometric mean luminance suppresses direct emissive light panels & chrome-ball specular spikes
    // inside sunless interiors (e.g. Cornell Box ceiling lamp is ~500x brighter than walls and is already directly lit!).
    const float sceneGeoMeanLum = (sunLuxScale <= 1e-5f)
        ? RestirSampleSceneGeoMeanLum(rc, info.hit ? info.hitUv : info.exitUv)
        : -1.0f;

    if (info.hit) {
        const float camDist = length(surfWorldPos - rc.cameraPos.xyz);
        const float minPlaneClearance = max(0.012f, camDist * 0.0012f);
        hitWorld = RestirReconstructWorldPos(info.hitUv, info.hitDepth, currInvViewProj);
        hitDist = length(hitWorld - surfWorldPos);

        if (hitDist > max(0.035f, camDist * 0.002f) && dot(hitWorld - surfWorldPos, originGeoNormal) > minPlaneClearance * 0.6f) {
            validHit = true;
            hitPx = clamp(int2(info.hitUv * float2(rc.fullResolution)), int2(0, 0), int2(rc.fullResolution) - int2(1, 1));
            Texture2D<uint2> gbufC = ResourceDescriptorHeap[rc.gbufCSrvIndex];
            const float3 rawHitNormal = RestirUnpackOctNormal32(gbufC.Load(int3(hitPx, 0)).x);
            const float hitFacing = dot(rawHitNormal, -rayDirWorld);
            isBackFaceHit = (hitFacing < -0.25f);
            hitNormal = (hitFacing < 0.0f) ? -rawHitNormal : rawHitNormal;

            float physMaxDiff = 2.0f;
            if (sunLuxScale > 1e-5f && rc.sceneCbvIndex != RESTIR_INVALID_DESCRIPTOR) {
                ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[rc.sceneCbvIndex];
                physMaxDiff = clamp(scene.sun.sunIlluminanceLux * rc.preExposure * (0.72f / PI), 0.35f, 1.5f);
            } else if (sceneGeoMeanLum > 0.0f) {
                physMaxDiff = clamp(sceneGeoMeanLum * 3.5f, 1e-4f, 1.5f);
            }
            maxGiHitLum = physMaxDiff;
            // Keep localized color bleeding vivid while still filtering single-pixel dappled/glint noise.
            const float radMip = clamp(
                log2(max(hitDist * 0.45f, 1.0f)) + 0.50f,
                0.5f,
                min(2.50f, float(max(rc.radMipCount, 1u) - 1u)));
            gotPrevRad = SamplePrevScreenRadiance(rc, hitWorld, radMip, (sunLuxScale <= 1e-5f) ? 64.0f : maxGiHitLum, hitRad);
            // In sunless interiors, ultra-bright hits (> 6x geometric mean) are emissive light panels or mirror specular
            // reflections (already shaded directly by LocalLightSystem) — treat as neutral diffuse bounce to kill campfire smoke!
            if (gotPrevRad && sunLuxScale <= 1e-5f && sceneGeoMeanLum > 0.0f) {
                const float hLum = RestirLuminance(hitRad);
                if (hLum > sceneGeoMeanLum * 6.0f) {
                    const float suppress = saturate((hLum - sceneGeoMeanLum * 6.0f) / max(sceneGeoMeanLum * 6.0f, 1e-5f));
                    const float3 softHit = hitRad * (min(maxGiHitLum, hLum) / max(hLum, 1e-6f));
                    const float3 neutralBounce = float3(sceneGeoMeanLum, sceneGeoMeanLum, sceneGeoMeanLum) * 0.65f;
                    hitRad = lerp(softHit, neutralBounce, suppress);
                } else {
                    hitRad = RestirSoftClampRadiance(hitRad, maxGiHitLum);
                }
            }

            const float2 edgeDist = min(info.hitUv, 1.0f - info.hitUv);
            edgeFade = saturate(min(edgeDist.x, edgeDist.y) * 28.0f);
        }
    }

    // All 3 env-requiring paths are mutually exclusive -> ONE Sky LUT eval AND ONE Miss eval (never duplicated by DXC!)
    const bool needDirectEnv = validHit && !gotPrevRad && !isBackFaceHit;
    const bool needMissRad = (!validHit) || (gotPrevRad && edgeFade < 0.999f);
    float3 envRad = float3(0.0f, 0.0f, 0.0f);
    if (needDirectEnv || needMissRad) {
        envRad = RestirSampleSkyPreExposedWithLux(rc, needDirectEnv ? hitNormal : rayDirWorld, false, sunLuxScale);
    }

    float3 missRad = envRad;
    if (needMissRad) {
        missRad = RestirSampleGiMissRadianceWithEnv(rc, rayDirWorld, info.exitUv, envRad, sceneGeoMeanLum);
    }

    if (validHit) {
        if (gotPrevRad) {
            hitRad = isBackFaceHit ? float3(0.0f, 0.0f, 0.0f) : (hitRad * rc.giBounceDamping);
            if (edgeFade < 0.999f) {
                hitRad = lerp(missRad, hitRad, edgeFade);
            }
            result.hit = (edgeFade > 0.01f);
        } else {
            hitRad = isBackFaceHit
                ? float3(0.0f, 0.0f, 0.0f)
                : (RestirEvaluateHitDirectFallbackWithEnv(rc, hitPx, hitNormal, envRad, maxGiHitLum) * rc.giBounceDamping);
            result.hit = true;
        }
        result.hitPos = hitWorld;
        result.hitNormal = hitNormal;
        result.radiance = hitRad;
        result.hitDist = hitDist;
        return result;
    }

    result.radiance = missRad;
    return result;
}

RestirTraceHit TraceScreenSpaceGi(
    RestirConstants rc,
    row_major float4x4 currViewProj,
    row_major float4x4 currInvViewProj,
    float3 surfWorldPos,
    float3 originGeoNormal,
    float3 originWorld,
    float3 rayDirWorld,
    float maxDist,
    float jitter01)
{
    const RestirSsHitInfo info = RestirMarchScreenSpaceGi(
        rc, currViewProj, currInvViewProj, surfWorldPos, originGeoNormal, originWorld, rayDirWorld, maxDist, jitter01);
    return RestirShadeScreenSpaceGiHit(rc, currInvViewProj, surfWorldPos, originGeoNormal, originWorld, rayDirWorld, info);
}

// -----------------------------------------------------------------------------
// Path B2: Conservative Reverse-Z Max-Hi-Z Raymarch for Specular Reflections
// Pure single-exit raymarch + screen-space planeSs + division-free stepping.
// -----------------------------------------------------------------------------

RestirSsHitInfo RestirMarchScreenSpaceHiZ(
    RestirConstants rc,
    row_major float4x4 currViewProj,
    row_major float4x4 currInvViewProj,
    float3 surfWorldPos,
    float3 originGeoNormal,
    float3 originWorld,
    float3 rayDirWorld,
    float maxDist,
    float jitter01,
    float roughness,
    bool isReflection,
    uint maxSteps)
{
    RestirSsHitInfo info;
    info.hit = false;
    info.hitDepth = 0.0f;
    info.hitUv = float2(0.0f, 0.0f);
    info.exitUv = float2(0.5f, 0.5f);

    const float4 clip0 = mul(float4(originWorld, 1.0f), currViewProj);
    if (clip0.w <= 1e-4f) {
        return info;
    }

    float3 endWorld = originWorld + rayDirWorld * maxDist;
    float4 clip1 = mul(float4(endWorld, 1.0f), currViewProj);
    if (clip1.w < 0.05f) {
        const float tClip = (clip0.w - 0.05f) / max(clip0.w - clip1.w, 1e-5f);
        if (tClip <= 0.01f) {
            return info;
        }
        endWorld = originWorld + rayDirWorld * (maxDist * saturate(tClip));
        clip1 = mul(float4(endWorld, 1.0f), currViewProj);
    }

    const float invW0 = rcp(clip0.w);
    const float invW1 = rcp(clip1.w);
    const float3 ndc0 = clip0.xyz * invW0;
    const float3 ndc1 = clip1.xyz * invW1;
    const float3 ss0 = float3(ndc0.x * 0.5f + 0.5f, 0.5f - ndc0.y * 0.5f, ndc0.z);
    const float3 ss1 = float3(ndc1.x * 0.5f + 0.5f, 0.5f - ndc1.y * 0.5f, ndc1.z);

    const float3 delta = ss1 - ss0;
    const float2 fullDims = float2(rc.fullResolution);
    const float pxLen = length(delta.xy * fullDims);
    if (pxLen < 2.0f) {
        return info;
    }

    const float invDeltaX = (abs(delta.x) > 1e-6f) ? rcp(delta.x) : 0.0f;
    const float invDeltaY = (abs(delta.y) > 1e-6f) ? rcp(delta.y) : 0.0f;
    const float ss0BiasX = (abs(delta.x) > 1e-6f) ? (-ss0.x * invDeltaX) : 1e9f;
    const float ss0BiasY = (abs(delta.y) > 1e-6f) ? (-ss0.y * invDeltaY) : 1e9f;

    float tEnd = 1.0f;
    if (abs(delta.x) > 1e-6f) {
        tEnd = min(tEnd, (delta.x > 0.0f ? 1.0f : 0.0f) * invDeltaX + ss0BiasX);
    }
    if (abs(delta.y) > 1e-6f) {
        tEnd = min(tEnd, (delta.y > 0.0f ? 1.0f : 0.0f) * invDeltaY + ss0BiasY);
    }
    tEnd = saturate(tEnd);
    if (tEnd <= 1e-4f) {
        return info;
    }

    Texture2D<float> srcDepth = ResourceDescriptorHeap[rc.depthSrvIndex];
    Texture2D<float> maxHzb = ResourceDescriptorHeap[rc.maxHzbFullSrvIndex];
    SamplerState ptClamp = SamplerDescriptorHeap[rc.pointClampSamplerIndex];

    const float camDist = length(surfWorldPos - rc.cameraPos.xyz);
    const float minPlaneClearance = isReflection
        ? max(0.055f, camDist * 0.004f)
        : max(0.035f, camDist * 0.0025f);
    const float4 planeSs = RestirBuildScreenSpacePlane(currInvViewProj, surfWorldPos, originGeoNormal, minPlaneClearance);

    // LH Infinite Reverse-Z: worldThick <= maxThick  <==>  (cellZ - p.z) <= (maxThick / nearPlane) * (p.z * cellZ)
    // Replaces raw relative NDC thickness (which swallowed rays 24% behind lampposts/railings!).
    const float invNearPlane = rcp(max(clip0.z, 1e-4f));
    const float roughThickScale = isReflection ? lerp(0.75f, 1.35f, saturate(roughness)) : 1.35f;
    const float maxHzbThickK = max(0.55f, camDist * 0.075f) * roughThickScale * invNearPlane;
    const float minHzbThickK = (isReflection ? 0.012f : 0.006f) * invNearPlane;
    const float maxRefThickK = maxHzbThickK * 1.15f;
    const float minRefThickK = (isReflection ? 0.008f : 0.004f) * invNearPlane;

    const float invPxLen = rcp(max(pxLen, 1.0f));
    const float tMin = max((isReflection ? 4.0f : 3.0f) * invPxLen, isReflection ? 0.002f : 0.0015f);
    // Keep mip 0 for mirror & glossy reflections (rough <= 0.32) so architectural shapes stay crisp!
    const int minMip = isReflection ? ((roughness > 0.58f) ? 2 : ((roughness > 0.32f) ? 1 : 0)) : 1;
    const int maxHzbMip = int(min(max(rc.hzbMipCount, 1u), 6u) - 1u);
    const uint effMaxSteps = isReflection
        ? ((roughness > 0.58f) ? 24u : ((roughness > 0.32f) ? 32u : maxSteps))
        : maxSteps;
    float t = tMin + (tMin * 0.5f) * jitter01;
    float tPrevSafe = tMin;
    int mip = minMip;
    bool hasExitedSurface = false;

    bool foundHit = false;
    float hitT = t;
    float hitDepth = 0.0f;
    const float tinyStep = max(invPxLen, 1e-4f);
    const float fastSkipStep = max(4.0f * tinyStep, 0.018f * tEnd);
    const float baseCrawl = float(2u << uint(minMip)) * tinyStep;
    float crawlStep = baseCrawl;
    const float2 dirSign = float2(delta.x >= 0.0f ? 1.0f : -1.0f, delta.y >= 0.0f ? 1.0f : -1.0f);
    const float2 nextCorner = float2(delta.x >= 0.0f ? 1.0f : 0.0f, delta.y >= 0.0f ? 1.0f : 0.0f);

    uint reflLoopIters = 0u;
    [loop]
    for (uint iter = 0u; iter < effMaxSteps && t < tEnd; ++iter) {
        reflLoopIters += 1u;
        const float3 p = ss0 + delta * t;
        if (p.z <= 1e-6f || p.z >= 1.0f) {
            break;
        }

        const float cellZ = maxHzb.SampleLevel(ptClamp, p.xy, float(mip));
        if (p.z > cellZ) {
            if (iter > 0u) {
                hasExitedSurface = true;
            }
            crawlStep = baseCrawl;
            tPrevSafe = t;
            // Pure-ALU wave-uniform exact mip dimensions (bit-exact on odd viewports like 1920x991, zero divergent cbuffer load!)
            const uint mipShift = uint(mip) + 1u;
            const float2 mipDimsF = float2(
                float(max(1u, rc.fullResolution.x >> mipShift)),
                float(max(1u, rc.fullResolution.y >> mipShift)));
            const float2 cellIdx = floor(p.xy * mipDimsF + dirSign * 1e-4f);
            const float2 nextEdge = (cellIdx + nextCorner) * rcp(mipDimsF);
            const float tx = nextEdge.x * invDeltaX + ss0BiasX;
            const float ty = nextEdge.y * invDeltaY + ss0BiasY;
            t = max(min(tx, ty) + 0.15f * tinyStep, t + tinyStep);
            mip = min(mip + 1, maxHzbMip);
        } else if (mip > minMip) {
            mip -= 1;
        } else {
            if (hasExitedSurface && cellZ > 0.0f) {
                const float pzsz = max(p.z * cellZ, 1e-8f);
                const float dz = cellZ - p.z;
                if (dz > minHzbThickK * pzsz && dz <= maxHzbThickK * pzsz) {
                    if (dot(float4(p.xy, cellZ, 1.0f), planeSs) > 0.0f) {
                        foundHit = true;
                        hitT = t;
                        hitDepth = cellZ;
                        break;
                    }
                }
                if (dz > maxHzbThickK * pzsz) {
                    tPrevSafe = t;
                    t += fastSkipStep;
                    continue;
                }
            }
            tPrevSafe = t;
            t += crawlStep;
            crawlStep = min(crawlStep * 1.5f, fastSkipStep);
        }
    }
    if (rc.reservedPad[0] != 0u) {
        info.exitUv = float2(asfloat(reflLoopIters), t);
    }

    if (foundHit) {
        // Confirm EVERY Hi-Z hit against exact FP32 mip-0 srcDepth + planeSs > 0 (eliminates phantom blobs
        // AND prevents curved meshes like the Vespa from snapping back onto their own body during refinement!).
        float tHi = hitT;
        float tLo = max(tMin, tPrevSafe);
        bool refinedHit = false;
        const uint refSteps = (!isReflection || roughness <= 0.30f) ? 4u : ((roughness <= 0.55f) ? 3u : 2u);
        [loop]
        for (uint r = 0u; r < refSteps; ++r) {
            const float tMid = 0.5f * (tLo + tHi);
            const float3 pm = ss0 + delta * tMid;
            const float zm = srcDepth.SampleLevel(ptClamp, pm.xy, 0.0f);
            const float pzsz = max(pm.z * zm, 1e-8f);
            const float dz = zm - pm.z;
            if (zm > 0.0f && dz > minRefThickK * pzsz && dz <= maxRefThickK * pzsz &&
                dot(float4(pm.xy, zm, 1.0f), planeSs) > 0.0f) {
                tHi = tMid;
                hitDepth = zm;
                refinedHit = true;
            } else {
                tLo = tMid;
            }
        }
        if (!refinedHit) {
            const float3 pe = ss0 + delta * tHi;
            const float ze = srcDepth.SampleLevel(ptClamp, pe.xy, 0.0f);
            const float pzsz = max(pe.z * ze, 1e-8f);
            const float dz = ze - pe.z;
            if (ze > 0.0f && dz > minRefThickK * pzsz && dz <= maxRefThickK * pzsz &&
                dot(float4(pe.xy, ze, 1.0f), planeSs) > 0.0f) {
                hitDepth = ze;
                refinedHit = true;
            }
        }
        if (refinedHit) {
            info.hit = true;
            info.hitDepth = hitDepth;
            info.hitUv = (ss0 + delta * tHi).xy;
        }
    }
    return info;
}

RestirTraceHit TraceScreenSpaceHiZ(
    RestirConstants rc,
    row_major float4x4 currViewProj,
    row_major float4x4 currInvViewProj,
    float3 surfWorldPos,
    float3 originGeoNormal,
    float3 originWorld,
    float3 rayDirWorld,
    float maxDist,
    float jitter01,
    float roughness,
    bool isReflection,
    uint maxSteps)
{
    const RestirSsHitInfo info = RestirMarchScreenSpaceHiZ(
        rc, currViewProj, currInvViewProj, surfWorldPos, originGeoNormal, originWorld, rayDirWorld, maxDist, jitter01, roughness, isReflection, maxSteps);

    RestirTraceHit result;
    result.hit = false;
    result.hitPos = originWorld + rayDirWorld * RESTIR_SKY_DIST;
    result.hitNormal = rayDirWorld;
    result.radiance = float3(0.0f, 0.0f, 0.0f);
    result.hitDist = RESTIR_SKY_DIST;

    bool validHit = false;
    bool gotPrevRad = false;
    float edgeFade = 0.0f;
    float maxClamp = isReflection ? 48.0f : 32.0f;
    if (isReflection && rc.sceneCbvIndex != RESTIR_INVALID_DESCRIPTOR) {
        ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[rc.sceneCbvIndex];
        if (scene.sun.sunIlluminanceLux > 1.0f) {
            // Exposure-relative reflection radiance ceiling: mirrors keep crisp highlights,
            // rough cones clamp extreme single-sample spikes that otherwise explode into motion blotches.
            const float physSpecMax = clamp(scene.sun.sunIlluminanceLux * rc.preExposure * (2.5f / PI), 1.2f, 24.0f);
            const float physRoughMax = clamp(scene.sun.sunIlluminanceLux * rc.preExposure * (1.15f / PI), 0.45f, 3.0f);
            maxClamp = lerp(physSpecMax, physRoughMax, smoothstep(0.10f, 0.78f, roughness));
        }
    }
    int2 hitPx = int2(0, 0);
    float3 hitWorld = result.hitPos;
    float3 hitNormal = result.hitNormal;
    float3 hitRad = float3(0.0f, 0.0f, 0.0f);
    float hitDist = RESTIR_SKY_DIST;

    if (info.hit) {
        const float camDist = length(surfWorldPos - rc.cameraPos.xyz);
        const float minPlaneClearance = isReflection
            ? max(0.055f, camDist * 0.004f)
            : max(0.035f, camDist * 0.0025f);
        hitWorld = RestirReconstructWorldPos(info.hitUv, info.hitDepth, currInvViewProj);
        hitDist = length(hitWorld - surfWorldPos);

        if (hitDist > (isReflection ? max(0.10f, camDist * 0.006f) : max(0.06f, camDist * 0.003f)) &&
            dot(hitWorld - surfWorldPos, originGeoNormal) > minPlaneClearance * 0.85f) {
            validHit = true;
            hitPx = clamp(int2(info.hitUv * float2(rc.fullResolution)), int2(0, 0), int2(rc.fullResolution) - int2(1, 1));
            Texture2D<uint2> gbufC = ResourceDescriptorHeap[rc.gbufCSrvIndex];
            hitNormal = RestirUnpackOctNormal32(gbufC.Load(int3(hitPx, 0)).x);
            if (dot(hitNormal, -rayDirWorld) < 0.0f) {
                hitNormal = -hitNormal;
            }

            const float maxRadMip = float(max(rc.radMipCount, 1u) - 1u);
            // Keep reflection shapes crisp and recognizable on mirrors & glossy surfaces while pre-filtering rough cones.
            const float coneMip = (roughness < 0.10f)
                ? 0.0f
                : (log2(max(1.0f, hitDist * roughness * 2.2f)) * 0.65f + max(roughness - 0.10f, 0.0f) * 2.0f);
            const float radMip = isReflection
                ? clamp(coneMip, 0.0f, maxRadMip)
                : clamp(log2(max(hitDist * 0.5f, 1.0f)), 0.0f, min(2.25f, maxRadMip));

            gotPrevRad = SamplePrevScreenRadiance(rc, hitWorld, radMip, maxClamp, hitRad);

            const float2 edgeDist = min(info.hitUv, 1.0f - info.hitUv);
            edgeFade = saturate(min(edgeDist.x, edgeDist.y) * 18.0f);
        }
    }

    // Mutually exclusive env paths -> ONE single Sky LUT evaluation!
    // Rough reflections suppress the sharp Mie sun lobe on misses so screen-edge misses do not pop bright!
    const bool useSunLobe = isReflection && (roughness < 0.30f);
    const bool needDirectEnv = validHit && !gotPrevRad;
    const bool needSkyEnv = (!validHit) || (gotPrevRad && edgeFade < 0.999f);
    float3 envRad = float3(0.0f, 0.0f, 0.0f);
    if (needDirectEnv || needSkyEnv) {
        envRad = RestirSoftClampRadiance(
            RestirSampleSkyPreExposed(rc, needDirectEnv ? hitNormal : rayDirWorld, needDirectEnv ? false : useSunLobe),
            maxClamp);
    }

    if (validHit) {
        if (gotPrevRad) {
            hitRad *= (isReflection ? 0.96f : rc.giBounceDamping);
            if (edgeFade < 0.999f) {
                hitRad = lerp(envRad, hitRad, edgeFade);
            }
            result.hit = (edgeFade > 0.01f);
        } else {
            hitRad = RestirEvaluateHitDirectFallbackWithEnv(rc, hitPx, hitNormal, envRad, maxClamp);
            result.hit = true;
        }
        result.hitPos = hitWorld;
        result.hitNormal = hitNormal;
        result.radiance = hitRad;
        result.hitDist = hitDist;
        return result;
    }

    result.radiance = envRad;
    return result;
}

// -----------------------------------------------------------------------------
// Path A: DXR 1.1+ Inline RayQuery World-Space Trace (RTX 3060+ / PS5+ / PS6)
// Hybrid Radiance: Screen-Space Multi-Bounce Cache + True World-Space Hit Shading!
// -----------------------------------------------------------------------------

#if RESTIR_DXR

float3 ComputeDxrHitWorldNormal(
    RestirConstants rc,
    uint instId,
    uint primIdx,
    float3x4 objToWorld,
    float3 rayDir)
{
    StructuredBuffer<DxrInstanceMeta> instMetas = ResourceDescriptorHeap[rc.dxrInstanceMetaSrvIndex];
    StructuredBuffer<DxrBlasMeta> blasMetas = ResourceDescriptorHeap[rc.dxrBlasMetaSrvIndex];
    StructuredBuffer<float3> positions = ResourceDescriptorHeap[rc.dxrPositionsSrvIndex];
    StructuredBuffer<uint> indices = ResourceDescriptorHeap[rc.dxrIndicesSrvIndex];

    const DxrInstanceMeta im = instMetas[instId];
    const DxrBlasMeta bm = blasMetas[im.blasIndex];
    const uint baseIdx = bm.indexOffset + primIdx * 3u;
    const uint i0 = bm.vertexOffset + indices[baseIdx + 0u];
    const uint i1 = bm.vertexOffset + indices[baseIdx + 1u];
    const uint i2 = bm.vertexOffset + indices[baseIdx + 2u];

    const float3 p0 = positions[i0];
    const float3 p1 = positions[i1];
    const float3 p2 = positions[i2];
    float3 localN = cross(p1 - p0, p2 - p0);
    if ((im.flags & 1u) != 0u) {
        localN = -localN;
    }
    const float3x3 rotScale = float3x3(objToWorld[0].xyz, objToWorld[1].xyz, objToWorld[2].xyz);
    float3 worldN = RestirSafeNormalize(mul(rotScale, localN), -rayDir);
    if (dot(worldN, -rayDir) < 0.0f) {
        worldN = -worldN;
    }
    return worldN;
}

// True world-space off-screen hit shading (albedo + emissive + inline DXR sun shadow + physical sky ambient)
float3 EvaluateDxrOffscreenHitRadiance(
    RestirConstants rc,
    uint instId,
    float3 hitPos,
    float3 hitNormal,
    RaytracingAccelerationStructure tlas)
{
    StructuredBuffer<DxrInstanceMeta> instMetas = ResourceDescriptorHeap[rc.dxrInstanceMetaSrvIndex];
    StructuredBuffer<MaterialData> materials = ResourceDescriptorHeap[rc.materialsSrvIndex];
    ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[rc.sceneCbvIndex];

    const DxrInstanceMeta im = instMetas[instId];
    const MaterialData mat = materials[im.materialIndex];

    const float3 albedo = saturate(mat.baseColorFactor.rgb) * (1.0f - saturate(mat.metallicFactor) * 0.5f);
    const float3 emissive = mat.emissiveFactor * kGltfEmissiveLuminanceNits;

    if ((mat.flags & MATERIAL_FLAG_UNLIT) != 0u) {
        return RestirSoftClampRadiance((albedo * kGltfEmissiveLuminanceNits + emissive) * rc.preExposure, 48.0f);
    }

    const float3 sunDir = normalize(scene.sun.sunDirection);
    const float ndotl = max(dot(hitNormal, sunDir), 0.0f);
    float3 directNits = float3(0.0f, 0.0f, 0.0f);
    if (ndotl > 0.0f) {
        RayDesc shadowRay;
        shadowRay.Origin = hitPos + hitNormal * 0.03f;
        shadowRay.Direction = sunDir;
        shadowRay.TMin = 0.002f;
        shadowRay.TMax = 250.0f;

        RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH |
                 RAY_FLAG_CULL_NON_OPAQUE |
                 RAY_FLAG_SKIP_CLOSEST_HIT_SHADER> sq;
        sq.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, shadowRay);
        sq.Proceed();

        if (sq.CommittedStatus() == COMMITTED_NOTHING) {
            const float observerRadiusKm = GetAtmosphereObserverRadiusKm(scene.cameraPos.y);
            const float3 sunT = EvaluateSunTransmittance(
                scene.transmittanceLutSrvIndex,
                scene.linearClampSamplerIndex,
                observerRadiusKm,
                sunDir.y,
                scene.sun.sunAngularRadius);
            const float3 sunIllum = scene.sun.sunIlluminanceLux * scene.sun.sunColor * sunT;
            directNits = (albedo / PI) * sunIllum * ndotl;
        }
    }

    const float3 skyAmbientPreExp = RestirSampleSkyPreExposed(rc, hitNormal, false) * albedo * 0.65f;
    const float3 totalPreExp = (directNits + emissive) * rc.preExposure + skyAmbientPreExp;
    return RestirSoftClampRadiance(totalPreExp, 48.0f);
}

RestirTraceHit TraceDxrWorldRay(
    RestirConstants rc,
    float3 originWorld,
    float3 rayDirWorld,
    float maxDist,
    float roughness,
    bool isReflection)
{
    RestirTraceHit result;
    result.hit = false;
    result.hitPos = originWorld + rayDirWorld * RESTIR_SKY_DIST;
    result.hitNormal = rayDirWorld;
    result.radiance = float3(0.0f, 0.0f, 0.0f);
    result.hitDist = RESTIR_SKY_DIST;

    RaytracingAccelerationStructure tlas = ResourceDescriptorHeap[rc.tlasSrvIndex];

    RayDesc ray;
    ray.Origin = originWorld;
    ray.Direction = rayDirWorld;
    ray.TMin = 0.005f;
    ray.TMax = maxDist;

    RayQuery<RAY_FLAG_CULL_NON_OPAQUE | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, ray);
    q.Proceed();

    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        const float hitT = q.CommittedRayT();
        const float3 hitPos = originWorld + rayDirWorld * hitT;
        const uint instId = q.CommittedInstanceID();
        const uint primIdx = q.CommittedPrimitiveIndex();
        const float3 hitNormal = ComputeDxrHitWorldNormal(
            rc, instId, primIdx, q.CommittedObjectToWorld3x4(), rayDirWorld);

        const float radMip = isReflection
            ? clamp(roughness * roughness * float(max(rc.radMipCount, 1u) - 1u) * 1.5f, 0.0f, float(max(rc.radMipCount, 1u) - 1u))
            : clamp(log2(max(hitT * 1.25f, 1.0f)) + 0.5f, 0.5f, float(max(rc.radMipCount, 1u) - 1u));

        float3 hitRad = float3(0.0f, 0.0f, 0.0f);
        const float maxClamp = isReflection ? 48.0f : 24.0f;
        if (SamplePrevScreenRadiance(rc, hitPos, radMip, maxClamp, hitRad)) {
            hitRad *= (isReflection ? 0.96f : rc.giBounceDamping);
        } else {
            hitRad = EvaluateDxrOffscreenHitRadiance(rc, instId, hitPos, hitNormal, tlas);
        }

        result.hit = true;
        result.hitPos = hitPos;
        result.hitNormal = hitNormal;
        result.radiance = hitRad;
        result.hitDist = hitT;
        return result;
    }

    result.radiance = RestirSampleSkyPreExposed(rc, rayDirWorld, isReflection);
    return result;
}

bool TraceDxrVisibility(RestirConstants rc, float3 originWorld, float3 targetWorld, float3 geoNormal) {
    const float3 toTarget = targetWorld - originWorld;
    const float dist = length(toTarget);
    if (dist <= 0.04f) {
        return true;
    }
    const float3 dir = toTarget / dist;
    if (dot(dir, geoNormal) <= 0.01f) {
        return false;
    }

    RaytracingAccelerationStructure tlas = ResourceDescriptorHeap[rc.tlasSrvIndex];
    RayDesc ray;
    ray.Origin = originWorld + geoNormal * 0.02f;
    ray.Direction = dir;
    ray.TMin = 0.005f;
    ray.TMax = max(dist - 0.06f, 0.006f);

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH |
             RAY_FLAG_CULL_NON_OPAQUE |
             RAY_FLAG_SKIP_CLOSEST_HIT_SHADER> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, 0xFFu, ray);
    q.Proceed();
    return q.CommittedStatus() == COMMITTED_NOTHING;
}

#endif // RESTIR_DXR
