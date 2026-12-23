#pragma once

static const float PI = 3.14159265359f;
static const float kGltfEmissiveLuminanceNits = 10000.0f;
static const float kFp16SafeMax = 65000.0f;

struct DirectionalLight {
    float3 sunDirection;
    float  sunIlluminanceLux;
    float3 sunColor;
    float  sunAngularRadius;
};

struct SceneConstants {
    row_major float4x4 viewProj;
    row_major float4x4 invViewProj;
    float4             cameraPos;
    float4             frustumPlanes[6];
    DirectionalLight   sun;
    float              preExposure;
    float              ev100;
    uint               transmittanceLutSrvIndex;
    uint               linearClampSamplerIndex;
    float4             atmosphereScales; // xyz = (rayleigh, mie, ozone), w = unused
    uint               eternaShadowCbvIndex;
    uint               eternaShadowPageTableSrvIndex;
    uint               eternaShadowPhysicalPoolSrvIndex;
    uint               eternaShadowFlags;
};
