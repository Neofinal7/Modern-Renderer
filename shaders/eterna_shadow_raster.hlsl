#include "eterna_poly_pbr.hlsli"
#include "eterna_shadow_common.hlsli"
#include "local_lights_common.hlsli"

cbuffer RootConstants : register(b0) {
    uint eternaShadowCbvIndex;
    uint pagePoolSrvIndex;
    uint pageTableSrvIndex;
    uint clustersSrvIndex;
    uint instancesSrvIndex;
    uint drawQueueSrvIndex;
    uint materialsSrvIndex;
    uint pageTableUavOrSrvIndex;
    uint physicalPoolUavIndex;
    uint countersSrvIndex;
    uint counterIndex;
    uint reserved0;
    uint4 reserved1;
};

struct EternaShadowVertOut {
    float4 position : SV_Position;
#ifdef ALPHA_MASK
    float2 uv0 : TEXCOORD0;
    float2 uv1 : TEXCOORD1;
    nointerpolation uint matIdx : MATERIAL_INDEX;
#endif
};

struct EternaShadowPrimOut {
    nointerpolation uint level : CLIPMAP_LEVEL;
    bool cull : SV_CullPrimitive;
};

[numthreads(128, 1, 1)]
[outputtopology("triangle")]
void EternaShadowRasterMS(
    uint3 gid : SV_GroupID,
    uint gtid : SV_GroupThreadID,
    out vertices EternaShadowVertOut outVerts[ETERNA_POLY_MAX_VERTS_PER_CLUSTER],
    out primitives EternaShadowPrimOut outPrims[ETERNA_POLY_MAX_TRIS_PER_CLUSTER],
    out indices uint3 outTris[ETERNA_POLY_MAX_TRIS_PER_CLUSTER])
{
    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
    StructuredBuffer<uint> counters = ResourceDescriptorHeap[countersSrvIndex];
    StructuredBuffer<EternaShadowVisibleCluster> drawQueue = ResourceDescriptorHeap[drawQueueSrvIndex];
    StructuredBuffer<EternaPolyCluster> clusters = ResourceDescriptorHeap[clustersSrvIndex];
    StructuredBuffer<EternaPolyInstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];
    StructuredBuffer<uint> pageTable = ResourceDescriptorHeap[pageTableSrvIndex];
    ByteAddressBuffer pagePool = ResourceDescriptorHeap[pagePoolSrvIndex];

    const uint qIdx = gid.y * 65535u + gid.x;
    const uint count = min(counters[counterIndex], eternaShadow.maxDrawClusters);
    const uint safeQIdx = min(qIdx, max(count, 1u) - 1u);

    const EternaShadowVisibleCluster vc = drawQueue[safeQIdx];
    const uint instIdx = UnpackEternaShadowInstance(vc.instAndLevel);
    const uint level = UnpackEternaShadowLevel(vc.instAndLevel);
    const EternaPolyCluster cl = clusters[vc.clusterIndex];
    const uint physPage = pageTable[cl.pageId];
    const EternaPolyInstanceData inst = instances[instIdx];

    const uint inRange = (qIdx < count && level < ETERNA_SHADOW_CLIPMAP_LEVELS) ? 1u : 0u;
    const uint validPage = (physPage != ETERNA_POLY_INVALID_PAGE_SLOT) ? 1u : 0u;
    const uint validMask = inRange * validPage;
    const uint vertCount = min(cl.countsAndDepth & 0xFFu, ETERNA_POLY_MAX_VERTS_PER_CLUSTER) * validMask;
    const uint triCount = min((cl.countsAndDepth >> 8u) & 0xFFu, ETERNA_POLY_MAX_TRIS_PER_CLUSTER) * validMask;

    SetMeshOutputCounts(vertCount, triCount);
    if (validMask == 0u) {
        return;
    }

    if (gtid < vertCount) {
        const uint pageVertIdx = LoadClusterLocalVertexIndex(
            pagePool, physPage, eternaShadow.pageSizeBytes, cl.pageVertIdxByteOffset, gtid);
#ifdef ALPHA_MASK
        uint2 posPacked;
        float2 uv0;
        float2 uv1;
        LoadPageVertexPosAndUvs(pagePool, physPage, eternaShadow.pageSizeBytes, pageVertIdx, posPacked, uv0, uv1);
        const float3 localPos = UnpackPosition(posPacked.x, posPacked.y, inst.posOffset, inst.posScale);
        const float3 wp = mul(float4(localPos, 1.0f), inst.worldMatrix).xyz;
        outVerts[gtid].position = mul(float4(wp, 1.0f), eternaShadow.clipmaps[level].viewProj);
        outVerts[gtid].uv0 = uv0;
        outVerts[gtid].uv1 = uv1;
        outVerts[gtid].matIdx = inst.materialIndex;
#else
        const uint2 posPacked = LoadPageVertexPositionPacked(pagePool, physPage, eternaShadow.pageSizeBytes, pageVertIdx);
        const float3 localPos = UnpackPosition(posPacked.x, posPacked.y, inst.posOffset, inst.posScale);
        const float3 wp = mul(float4(localPos, 1.0f), inst.worldMatrix).xyz;
        outVerts[gtid].position = mul(float4(wp, 1.0f), eternaShadow.clipmaps[level].viewProj);
#endif
    }

    const bool flipWinding = (inst.flags & ETERNA_POLY_INSTANCE_FLAG_FLIP_WINDING) != 0u;
    if (gtid < triCount) {
        const uint packedTri = LoadClusterPackedTriangle(
            pagePool, physPage, eternaShadow.pageSizeBytes, cl.pageTriByteOffset, gtid);
        uint i0 = packedTri & 0xFFu;
        uint i1 = (packedTri >> 8u) & 0xFFu;
        uint i2 = (packedTri >> 16u) & 0xFFu;
        if (flipWinding) {
            const uint tmp = i1;
            i1 = i2;
            i2 = tmp;
        }
        outTris[gtid] = uint3(i0, i1, i2);
        outPrims[gtid].level = level;
        outPrims[gtid].cull = false; // No backface culling so thin walls/foliage never leak light
    }
}

void EternaShadowRasterPS(
    EternaShadowVertOut input,
    nointerpolation uint level : CLIPMAP_LEVEL)
{
    if (level >= ETERNA_SHADOW_CLIPMAP_LEVELS) {
        return;
    }

    const uint2 vPx = uint2(input.position.xy);
    if (vPx.x >= ETERNA_SHADOW_VIRTUAL_SIZE || vPx.y >= ETERNA_SHADOW_VIRTUAL_SIZE) {
        return;
    }

    StructuredBuffer<uint> eternaShadowPageTable = ResourceDescriptorHeap[pageTableUavOrSrvIndex];
    const uint2 vPage = vPx >> ETERNA_SHADOW_PAGE_SIZE_SHIFT;
    const uint entry = eternaShadowPageTable[level * ETERNA_SHADOW_PAGES_PER_LEVEL + vPage.y * ETERNA_SHADOW_PAGES_PER_AXIS + vPage.x];
    if ((entry & ETERNA_SHADOW_PAGE_DIRTY) == 0u) {
        return; // Preserve cached pages untouched
    }

#ifdef ALPHA_MASK
    StructuredBuffer<MaterialData> materials = ResourceDescriptorHeap[materialsSrvIndex];
    const float2 uv0Dx = ddx(input.uv0);
    const float2 uv0Dy = ddy(input.uv0);
    const float2 uv1Dx = ddx(input.uv1);
    const float2 uv1Dy = ddy(input.uv1);
    float alpha = 1.0f;
    float cutoff = 0.5f;
    if (WaveActiveAllEqual(input.matIdx)) {
        const MaterialData mat = materials[WaveReadLaneFirst(input.matIdx)];
        cutoff = mat.alphaCutoff;
        alpha = mat.baseColorFactor.a;
        if ((mat.flags & MATERIAL_FLAG_HAS_ALBEDO_MAP) != 0u) {
            alpha *= SampleMaterialTextureScalar(
                mat.albedoTexIdx, mat.albedoSamplerIdx,
                input.uv0, uv0Dx, uv0Dy, input.uv1, uv1Dx, uv1Dy,
                (mat.flags & MATERIAL_FLAG_ALBEDO_UV1) != 0u).a;
        }
    } else {
        const MaterialData mat = materials[input.matIdx];
        cutoff = mat.alphaCutoff;
        alpha = EvaluateAlphaTest(
            mat,
            input.uv0, uv0Dx, uv0Dy,
            input.uv1, uv1Dx, uv1Dy);
    }
    if (alpha < cutoff) {
        discard;
    }
#endif

    const uint physIdx = entry & ETERNA_SHADOW_PAGE_PHYS_MASK;
    const uint2 physOrigin = EternaShadowPhysOrigin(physIdx);
    const uint2 physPx = physOrigin + (vPx & (ETERNA_SHADOW_PAGE_SIZE - 1u));

    RWTexture2D<uint> physicalPool = ResourceDescriptorHeap[physicalPoolUavIndex];
    const uint depthBits = asuint(saturate(input.position.z));
    if (depthBits > physicalPool[physPx]) {
        uint prev;
        InterlockedMax(physicalPool[physPx], depthBits, prev);
    }
}

// -----------------------------------------------------------------------------
// Local Perspective Shadow Rasterization (128/256/512/1024 virtual, DepthClipEnable=TRUE)
// Remaps NDC into top-left [0, view.virtualSize] and clips +X / -Y via SV_ClipDistance0.
// -----------------------------------------------------------------------------
struct EternaShadowLocalVertOut {
    float4 position : SV_Position;
    float2 clipDist : SV_ClipDistance0;
#ifdef ALPHA_MASK
    float2 uv0 : TEXCOORD0;
    float2 uv1 : TEXCOORD1;
    nointerpolation uint matIdx : MATERIAL_INDEX;
#endif
};

struct EternaShadowLocalPrimOut {
    nointerpolation uint level : CLIPMAP_LEVEL;
    nointerpolation uint viewSize : VIEW_SIZE;
    bool cull : SV_CullPrimitive;
};

[numthreads(128, 1, 1)]
[outputtopology("triangle")]
void EternaShadowLocalRasterMS(
    uint3 gid : SV_GroupID,
    uint gtid : SV_GroupThreadID,
    out vertices EternaShadowLocalVertOut outVerts[ETERNA_POLY_MAX_VERTS_PER_CLUSTER],
    out primitives EternaShadowLocalPrimOut outPrims[ETERNA_POLY_MAX_TRIS_PER_CLUSTER],
    out indices uint3 outTris[ETERNA_POLY_MAX_TRIS_PER_CLUSTER])
{
    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
    StructuredBuffer<uint> counters = ResourceDescriptorHeap[countersSrvIndex];
    StructuredBuffer<EternaShadowVisibleCluster> drawQueue = ResourceDescriptorHeap[drawQueueSrvIndex];
    StructuredBuffer<EternaPolyCluster> clusters = ResourceDescriptorHeap[clustersSrvIndex];
    StructuredBuffer<EternaPolyInstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];
    StructuredBuffer<uint> pageTable = ResourceDescriptorHeap[pageTableSrvIndex];
    ByteAddressBuffer pagePool = ResourceDescriptorHeap[pagePoolSrvIndex];
    StructuredBuffer<EternaLocalShadowView> localViews = ResourceDescriptorHeap[eternaShadow.localShadowViewsSrvIndex];

    const uint qIdx = gid.y * 65535u + gid.x;
    const uint count = min(counters[counterIndex], eternaShadow.maxDrawClusters);
    const uint safeQIdx = min(qIdx, max(count, 1u) - 1u);

    const EternaShadowVisibleCluster vc = drawQueue[safeQIdx];
    const uint instIdx = UnpackEternaShadowInstance(vc.instAndLevel);
    const uint viewIdx = UnpackEternaShadowLevel(vc.instAndLevel);
    const EternaPolyCluster cl = clusters[vc.clusterIndex];
    const uint physPage = pageTable[cl.pageId];
    const EternaPolyInstanceData inst = instances[instIdx];

    const uint inRange = (qIdx < count && viewIdx < eternaShadow.activeLocalViewCount && viewIdx < ETERNA_SHADOW_MAX_LOCAL_VIEWS) ? 1u : 0u;
    const uint validPage = (physPage != ETERNA_POLY_INVALID_PAGE_SLOT) ? 1u : 0u;
    const uint validMask = inRange * validPage;
    const uint vertCount = min(cl.countsAndDepth & 0xFFu, ETERNA_POLY_MAX_VERTS_PER_CLUSTER) * validMask;
    const uint triCount = min((cl.countsAndDepth >> 8u) & 0xFFu, ETERNA_POLY_MAX_TRIS_PER_CLUSTER) * validMask;

    SetMeshOutputCounts(vertCount, triCount);
    if (validMask == 0u) {
        return;
    }

    const EternaLocalShadowView view = localViews[viewIdx];
    const row_major float4x4 vp = view.viewProj;
    const float viewScale = clamp(view.uvScale, 0.125f, 1.0f);
    const uint viewVirtualSize = max(128u, min(view.virtualSize, ETERNA_SHADOW_LOCAL_VIRTUAL_SIZE));

    if (gtid < vertCount) {
        const uint pageVertIdx = LoadClusterLocalVertexIndex(
            pagePool, physPage, eternaShadow.pageSizeBytes, cl.pageVertIdxByteOffset, gtid);
#ifdef ALPHA_MASK
        uint2 posPacked;
        float2 uv0;
        float2 uv1;
        LoadPageVertexPosAndUvs(pagePool, physPage, eternaShadow.pageSizeBytes, pageVertIdx, posPacked, uv0, uv1);
        const float3 localPos = UnpackPosition(posPacked.x, posPacked.y, inst.posOffset, inst.posScale);
        const float3 wp = mul(float4(localPos, 1.0f), inst.worldMatrix).xyz;
        const float4 clipPos = mul(float4(wp, 1.0f), vp);
        outVerts[gtid].uv0 = uv0;
        outVerts[gtid].uv1 = uv1;
        outVerts[gtid].matIdx = inst.materialIndex;
#else
        const uint2 posPacked = LoadPageVertexPositionPacked(pagePool, physPage, eternaShadow.pageSizeBytes, pageVertIdx);
        const float3 localPos = UnpackPosition(posPacked.x, posPacked.y, inst.posOffset, inst.posScale);
        const float3 wp = mul(float4(localPos, 1.0f), inst.worldMatrix).xyz;
        const float4 clipPos = mul(float4(wp, 1.0f), vp);
#endif
        float4 outPos = clipPos;
        outPos.x = (clipPos.x + clipPos.w) * viewScale - clipPos.w;
        outPos.y = clipPos.w - (clipPos.w - clipPos.y) * viewScale;
        outVerts[gtid].position = outPos;
        outVerts[gtid].clipDist = float2(clipPos.w - clipPos.x, clipPos.w + clipPos.y);
    }

    const bool flipWinding = (inst.flags & ETERNA_POLY_INSTANCE_FLAG_FLIP_WINDING) != 0u;
    if (gtid < triCount) {
        const uint packedTri = LoadClusterPackedTriangle(
            pagePool, physPage, eternaShadow.pageSizeBytes, cl.pageTriByteOffset, gtid);
        uint i0 = packedTri & 0xFFu;
        uint i1 = (packedTri >> 8u) & 0xFFu;
        uint i2 = (packedTri >> 16u) & 0xFFu;
        if (flipWinding) {
            const uint tmp = i1;
            i1 = i2;
            i2 = tmp;
        }
        outTris[gtid] = uint3(i0, i1, i2);
        outPrims[gtid].level = viewIdx;
        outPrims[gtid].viewSize = viewVirtualSize;
        outPrims[gtid].cull = false;
    }
}

void EternaShadowLocalRasterPS(
    EternaShadowLocalVertOut input,
    nointerpolation uint viewIdx : CLIPMAP_LEVEL,
    nointerpolation uint viewSize : VIEW_SIZE)
{
    if (viewIdx >= ETERNA_SHADOW_MAX_LOCAL_VIEWS) {
        return;
    }

    const uint2 vPx = uint2(input.position.xy);
    if (vPx.x >= viewSize || vPx.y >= viewSize) {
        return;
    }

    ConstantBuffer<EternaShadowFrameConstants> eternaShadow = ResourceDescriptorHeap[eternaShadowCbvIndex];
    StructuredBuffer<EternaLocalShadowView> localViews = ResourceDescriptorHeap[eternaShadow.localShadowViewsSrvIndex];
    const EternaLocalShadowView view = localViews[viewIdx];
    const uint pagesPerAxis = EternaShadowLocalPagesPerAxis(view);
    const uint2 vPage = vPx >> ETERNA_SHADOW_PAGE_SIZE_SHIFT;
    if (vPage.x >= pagesPerAxis || vPage.y >= pagesPerAxis) {
        return;
    }
    StructuredBuffer<uint> eternaShadowPageTable = ResourceDescriptorHeap[pageTableUavOrSrvIndex];
    const uint vIdx = ETERNA_SHADOW_LOCAL_PAGE_OFFSET +
        EternaShadowLocalPageTableOffset(view) +
        vPage.y * pagesPerAxis + vPage.x;
    const uint entry = eternaShadowPageTable[vIdx];
    if ((entry & ETERNA_SHADOW_PAGE_DIRTY) == 0u) {
        return;
    }

#ifdef ALPHA_MASK
    StructuredBuffer<MaterialData> materials = ResourceDescriptorHeap[materialsSrvIndex];
    const float2 uv0Dx = ddx(input.uv0);
    const float2 uv0Dy = ddy(input.uv0);
    const float2 uv1Dx = ddx(input.uv1);
    const float2 uv1Dy = ddy(input.uv1);
    float alpha = 1.0f;
    float cutoff = 0.5f;
    if (WaveActiveAllEqual(input.matIdx)) {
        const MaterialData mat = materials[WaveReadLaneFirst(input.matIdx)];
        cutoff = mat.alphaCutoff;
        alpha = mat.baseColorFactor.a;
        if ((mat.flags & MATERIAL_FLAG_HAS_ALBEDO_MAP) != 0u) {
            alpha *= SampleMaterialTextureScalar(
                mat.albedoTexIdx, mat.albedoSamplerIdx,
                input.uv0, uv0Dx, uv0Dy, input.uv1, uv1Dx, uv1Dy,
                (mat.flags & MATERIAL_FLAG_ALBEDO_UV1) != 0u).a;
        }
    } else {
        const MaterialData mat = materials[input.matIdx];
        cutoff = mat.alphaCutoff;
        alpha = EvaluateAlphaTest(
            mat,
            input.uv0, uv0Dx, uv0Dy,
            input.uv1, uv1Dx, uv1Dy);
    }
    if (alpha < cutoff) {
        discard;
    }
#endif

    const uint physIdx = entry & ETERNA_SHADOW_PAGE_PHYS_MASK;
    const uint2 physOrigin = EternaShadowPhysOrigin(physIdx);
    const uint2 physPx = physOrigin + (vPx & (ETERNA_SHADOW_PAGE_SIZE - 1u));

    RWTexture2D<uint> physicalPool = ResourceDescriptorHeap[physicalPoolUavIndex];
    const uint depthBits = asuint(saturate(input.position.z));
    if (depthBits > physicalPool[physPx]) {
        uint prev;
        InterlockedMax(physicalPool[physPx], depthBits, prev);
    }
}
