#pragma once

#include "scene_constants.hlsli"

static const uint ETERNA_POLY_INVALID_PAGE_SLOT = 0xFFFFFFFFu;
static const uint ETERNA_POLY_MAX_VERTS_PER_CLUSTER = 64u;
static const uint ETERNA_POLY_MAX_TRIS_PER_CLUSTER = 124u;

static const uint ETERNA_POLY_INSTANCE_FLAG_FLIP_WINDING  = 1u << 0;
static const uint ETERNA_POLY_INSTANCE_FLAG_DOUBLE_SIDED  = 1u << 1;
static const uint ETERNA_POLY_INSTANCE_FLAG_ALPHA_MASK    = 1u << 2;
static const uint ETERNA_POLY_INSTANCE_FLAG_ALPHA_BLEND   = 1u << 3;
static const uint ETERNA_POLY_INSTANCE_FLAG_UNIFORM_SCALE = 1u << 4;

static const uint MATERIAL_FLAG_ALPHA_MASK        = 1u << 0;
static const uint MATERIAL_FLAG_DOUBLE_SIDED      = 1u << 1;
static const uint MATERIAL_FLAG_HAS_ALBEDO_MAP    = 1u << 2;
static const uint MATERIAL_FLAG_HAS_NORMAL_MAP    = 1u << 3;
static const uint MATERIAL_FLAG_HAS_ROUGH_METAL   = 1u << 4;
static const uint MATERIAL_FLAG_HAS_EMISSIVE_MAP  = 1u << 5;
static const uint MATERIAL_FLAG_UNLIT             = 1u << 6;
static const uint MATERIAL_FLAG_ALPHA_BLEND       = 1u << 7;
static const uint MATERIAL_FLAG_ALBEDO_UV1        = 1u << 8;
static const uint MATERIAL_FLAG_NORMAL_UV1        = 1u << 9;
static const uint MATERIAL_FLAG_ROUGH_METAL_UV1   = 1u << 10;
static const uint MATERIAL_FLAG_EMISSIVE_UV1      = 1u << 11;
static const uint MATERIAL_FLAG_NORMAL_SNORM      = 1u << 12;
static const uint MATERIAL_FLAG_HAS_SPECULAR_MAP  = 1u << 13;
static const uint MATERIAL_FLAG_SPECULAR_UV1      = 1u << 14;
static const uint MATERIAL_FLAG_HAS_SPEC_COLOR_MAP = 1u << 15;
static const uint MATERIAL_FLAG_SPEC_COLOR_UV1    = 1u << 16;
static const uint MATERIAL_FLAG_ANY_UV1 =
    MATERIAL_FLAG_ALBEDO_UV1 |
    MATERIAL_FLAG_NORMAL_UV1 |
    MATERIAL_FLAG_ROUGH_METAL_UV1 |
    MATERIAL_FLAG_EMISSIVE_UV1 |
    MATERIAL_FLAG_SPECULAR_UV1 |
    MATERIAL_FLAG_SPEC_COLOR_UV1;

// Keep in sync with ViewMode in src/ViewModes.hpp.
static const uint VIEW_MODE_LIT             = 0u;
static const uint VIEW_MODE_MESHLET_COLORS  = 1u;
static const uint VIEW_MODE_WORLD_NORMALS   = 2u;
static const uint VIEW_MODE_UV0             = 3u;
static const uint VIEW_MODE_MATERIAL_ID     = 4u;
static const uint VIEW_MODE_LIGHTING_ONLY   = 5u;
static const uint VIEW_MODE_ALBEDO          = 6u;
static const uint VIEW_MODE_DEPTH           = 7u;
static const uint VIEW_MODE_LOD_LEVEL       = 8u;
static const uint VIEW_MODE_RASTERIZER_MODE = 9u;
static const uint VIEW_MODE_GROUP_RESIDENCY = 10u;
static const uint VIEW_MODE_ETERNA_SHADOW_DEBUG       = 11u;
static const uint VIEW_MODE_LOCAL_LIGHT_TILES         = 12u;

static const uint COUNTER_BVH_QUEUE_A        = 0u;
static const uint COUNTER_BVH_QUEUE_B        = 1u;
static const uint COUNTER_CANDIDATE_GROUPS   = 2u;
static const uint COUNTER_PHASE2_INSTANCES   = 3u;
static const uint COUNTER_PHASE2_BVH_NODES   = 4u;
static const uint COUNTER_PHASE2_CLUSTERS    = 5u;
static const uint COUNTER_VISIBLE_CLUSTERS   = 6u;
static const uint COUNTER_PHASE1_HW          = 7u;
static const uint COUNTER_PHASE1_SW          = 8u;
static const uint COUNTER_PHASE1_ALPHA_MASK  = 9u;
static const uint COUNTER_PHASE2_HW          = 10u;
static const uint COUNTER_PHASE2_SW          = 11u;
static const uint COUNTER_PHASE2_ALPHA_MASK  = 12u;
static const uint COUNTER_ALPHA_BLEND        = 13u;
static const uint COUNTER_CULLED_FRUSTUM_CONE = 14u;
static const uint COUNTER_CULLED_HZB         = 15u;
static const uint COUNTER_VISIBLE_TRIANGLES  = 16u;

static const uint INDIRECT_BVH_A             = 0u;
static const uint INDIRECT_BVH_B             = 1u;
static const uint INDIRECT_GROUP_CUT         = 2u;
static const uint INDIRECT_PHASE2_INSTANCES  = 3u;
static const uint INDIRECT_PHASE2_CLUSTERS   = 4u;
static const uint INDIRECT_PHASE1_HW         = 5u;
static const uint INDIRECT_PHASE1_SW         = 6u;
static const uint INDIRECT_PHASE1_ALPHA_MASK = 7u;
static const uint INDIRECT_PHASE2_HW         = 8u;
static const uint INDIRECT_PHASE2_SW         = 9u;
static const uint INDIRECT_PHASE2_ALPHA_MASK = 10u;
static const uint INDIRECT_ALPHA_BLEND       = 11u;

struct Vertex {
    uint posXY;
    uint posZAndFlags;
    uint packedNormal;
    uint packedTangent;
    float2 uv0;
    float2 uv1;
};

struct MaterialData {
    float4 baseColorFactor;
    float4 specularColorAndFactor;
    float3 emissiveFactor;
    float  alphaCutoff;
    float  normalScale;
    float  metallicFactor;
    float  roughnessFactor;
    float  dielectricBaseF0;
    uint   albedoTexIdx;
    uint   albedoSamplerIdx;
    uint   normalTexIdx;
    uint   normalSamplerIdx;
    uint   roughnessMetalTexIdx;
    uint   roughnessMetalSamplerIdx;
    uint   emissiveTexIdx;
    uint   emissiveSamplerIdx;
    uint   specularTexIdx;
    uint   specularSamplerIdx;
    uint   specularColorTexIdx;
    uint   specularColorSamplerIdx;
    uint   flags;
    uint3  pad;
};

struct EternaPolyBvhNode {
    float3 center;
    float  radius;
    float  error;
    int    group;
    uint   childOffset;
    uint   childCount;
};

struct EternaPolyGroup {
    float3 center;
    float  radius;
    float  error;
    uint   clusterOffset;
    uint   clusterCountAndDepth;
    uint   pageId;
};

struct EternaPolyCluster {
    float3 center;
    float  radius;
    float3 coneApex;
    float  coneCutoff;
    float3 coneAxis;
    int    refinedGroup;
    uint   pageId;
    uint   countsAndDepth;
    uint   pageVertIdxByteOffset;
    uint   pageTriByteOffset;
};

struct EternaPolyPrimitiveInfo {
    uint bvhNodeOffset;
    uint bvhLevelCount;
    uint groupOffset;
    uint groupCount;
    uint clusterOffset;
    uint clusterCount;
    uint rootGroupIndex;
    uint pad;
};

struct EternaPolyInstanceData {
    row_major float4x4 worldMatrix;
    row_major float4x4 normalMatrix;
    float3             posOffset;
    uint               materialIndex;
    float3             posScale;
    uint               flags;
    float3             worldCenter;
    float              worldRadius;
    uint               primitiveIndex;
    float              boundScale;
    uint2              pad;
};

struct EternaPolyCandidateItem {
    uint itemIndex;
    uint instanceIndex;
};

struct EternaPolyVisibleCluster {
    uint clusterIndex;
    uint instanceIndex;
};

EternaPolyCandidateItem MakeCandidateItem(uint itemIndex, uint instanceIndex) {
    EternaPolyCandidateItem r;
    r.itemIndex = itemIndex;
    r.instanceIndex = instanceIndex;
    return r;
}

EternaPolyVisibleCluster MakeVisibleCluster(uint clusterIndex, uint instanceIndex) {
    EternaPolyVisibleCluster r;
    r.clusterIndex = clusterIndex;
    r.instanceIndex = instanceIndex;
    return r;
}

struct EternaPolyFrameConstants {
    row_major float4x4 viewProj;
    row_major float4x4 view;
    row_major float4x4 prevViewProj;
    row_major float4x4 prevView;
    float4             frustumPlanes[6];
    float4             cameraPos;
    uint               screenWidth;
    uint               screenHeight;
    float              proj00;
    float              proj11;
    float              zNear;
    float              prevProj00;
    float              prevProj11;
    float              prevZNear;
    float              errorThresholdPx;
    uint               hzbMipCount;
    uint               enableFrustumCull;
    uint               enableConeCull;
    uint               enableHzbCull;
    uint               enableSwRaster;
    float              swMaxExtentPx;
    uint               maxBvhQueueCapacity;
    uint               maxCandidateGroupCapacity;
    uint               maxPhase2ClusterCapacity;
    uint               maxVisibleClusterCapacity;
    uint               maxDrawQueueCapacity;
    uint               instanceCount;
    uint               pageSizeBytes;
    uint               hasValidPrevHzb;
    uint               viewMode;
};

struct EternaPolyQueueTable {
    uint visibleClustersUavIndex;
    uint hwQueueUavIndex;
    uint swQueueUavIndex;
    uint alphaMaskQueueUavIndex;
    uint alphaBlendQueueUavIndex;
    uint phase2ClustersUavIndex;
    uint phase2BvhQueueUavIndex;
    uint phase2InstancesUavIndex;
    uint indirectArgsUavIndex;
    uint phaseIndex;
    uint activeQueueIsB;
    uint indirectSlot;
};

float3 UnpackPosition(uint posXY, uint posZAndFlags, float3 posOffset, float3 posScale) {
    const float qx = float(posXY & 0xFFFFu) * (1.0f / 65535.0f);
    const float qy = float((posXY >> 16u) & 0xFFFFu) * (1.0f / 65535.0f);
    const float qz = float(posZAndFlags & 0xFFFFu) * (1.0f / 65535.0f);
    return posOffset + float3(qx, qy, qz) * posScale;
}

float3 DecodeOctahedral(float2 e) {
    float3 v = float3(e.x, e.y, 1.0f - abs(e.x) - abs(e.y));
    if (v.z < 0.0f) {
        v.xy = (1.0f - abs(v.yx)) * float2(v.x >= 0.0f ? 1.0f : -1.0f, v.y >= 0.0f ? 1.0f : -1.0f);
    }
    return normalize(v);
}

float3 UnpackNormal(uint packed) {
    const int ix = int(packed << 16u) >> 16;
    const int iy = int(packed) >> 16;
    const float2 e = clamp(float2(ix, iy) * (1.0f / 32767.0f), -1.0f, 1.0f);
    return DecodeOctahedral(e);
}

float4 UnpackTangent(uint packed) {
    const float ox = float(packed & 0x7FFFu) * (2.0f / 32766.0f) - 1.0f;
    const float oy = float((packed >> 15u) & 0x7FFFu) * (2.0f / 32766.0f) - 1.0f;
    const float3 t = DecodeOctahedral(float2(ox, oy));
    const float w = ((packed & (1u << 30u)) != 0u) ? -1.0f : 1.0f;
    return float4(t, w);
}

uint2 LoadPageVertexPositionPacked(ByteAddressBuffer pagePool, uint physicalPageSlot, uint pageSizeBytes, uint pageVertIdx) {
    const uint byteAddr = physicalPageSlot * pageSizeBytes + pageVertIdx * 32u;
    return pagePool.Load2(byteAddr);
}

void LoadPageVertexPosAndUvs(
    ByteAddressBuffer pagePool,
    uint physicalPageSlot,
    uint pageSizeBytes,
    uint pageVertIdx,
    out uint2 outPosPacked,
    out float2 outUv0,
    out float2 outUv1)
{
    const uint byteAddr = physicalPageSlot * pageSizeBytes + pageVertIdx * 32u;
    outPosPacked = pagePool.Load2(byteAddr);
    const uint4 uvs = pagePool.Load4(byteAddr + 16u);
    outUv0 = asfloat(uvs.xy);
    outUv1 = asfloat(uvs.zw);
}

Vertex LoadPageVertex(ByteAddressBuffer pagePool, uint physicalPageSlot, uint pageSizeBytes, uint pageVertIdx) {
    const uint byteAddr = physicalPageSlot * pageSizeBytes + pageVertIdx * 32u;
    const uint4 w0 = pagePool.Load4(byteAddr);
    const uint4 w1 = pagePool.Load4(byteAddr + 16u);
    Vertex v;
    v.posXY = w0.x;
    v.posZAndFlags = w0.y;
    v.packedNormal = w0.z;
    v.packedTangent = w0.w;
    v.uv0 = asfloat(w1.xy);
    v.uv1 = asfloat(w1.zw);
    return v;
}

uint LoadClusterLocalVertexIndex(
    ByteAddressBuffer pagePool,
    uint physicalPageSlot,
    uint pageSizeBytes,
    uint pageVertIdxByteOffset,
    uint localVertex)
{
    const uint byteAddr = physicalPageSlot * pageSizeBytes + pageVertIdxByteOffset + localVertex * 2u;
    const uint word = pagePool.Load(byteAddr & ~3u);
    return ((byteAddr & 2u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
}

uint LoadClusterPackedTriangle(
    ByteAddressBuffer pagePool,
    uint physicalPageSlot,
    uint pageSizeBytes,
    uint pageTriByteOffset,
    uint triIndex)
{
    const uint byteAddr = physicalPageSlot * pageSizeBytes + pageTriByteOffset + triIndex * 4u;
    return pagePool.Load(byteAddr);
}

float3 HashColor(uint idx) {
    uint x = idx * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return float3(
        float((x >> 0u) & 0xFFu) / 255.0f,
        float((x >> 8u) & 0xFFu) / 255.0f,
        float((x >> 16u) & 0xFFu) / 255.0f
    ) * 0.75f + 0.25f;
}

float3 HeatMapColor(float t) {
    t = saturate(t);
    const float3 c0 = float3(0.10f, 0.25f, 0.95f); // blue (finest LOD 0)
    const float3 c1 = float3(0.05f, 0.85f, 0.65f); // cyan-green
    const float3 c2 = float3(0.95f, 0.85f, 0.15f); // yellow
    const float3 c3 = float3(0.95f, 0.20f, 0.10f); // red (coarsest)
    if (t < 0.333f) return lerp(c0, c1, t * 3.0f);
    if (t < 0.666f) return lerp(c1, c2, (t - 0.333f) * 3.0f);
    return lerp(c2, c3, (t - 0.666f) * 3.0f);
}
