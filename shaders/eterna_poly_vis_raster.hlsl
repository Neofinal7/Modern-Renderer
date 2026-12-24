#include "eterna_poly_pbr.hlsli"

cbuffer RootConstants : register(b0) {
    uint sceneCbvIndex;
    uint eternaPolyCbvIndex;
    uint pagePoolSrvIndex;
    uint pageTableSrvIndex;
    uint clustersSrvIndex;
    uint instancesSrvIndex;
    uint visibleClustersSrvIndex;
    uint drawQueueSrvIndex;
    uint materialsSrvIndex;
    uint hwDepthSrvIndex;
    uint swVisUavIndex;
    uint hwVisUavIndex;
    uint hzbMip0UavIndex;
    uint countersSrvIndex;
    uint counterIndex;
    uint viewMode;
};

// -----------------------------------------------------------------------------
// Entry 1: Clear HW + SW Visibility Targets before Phase 1
// -----------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void ClearVisCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<EternaPolyFrameConstants> fc = ResourceDescriptorHeap[eternaPolyCbvIndex];
    if (dtid.x >= fc.screenWidth || dtid.y >= fc.screenHeight) {
        return;
    }

    if (swVisUavIndex != 0xFFFFFFFFu) {
        RWTexture2D<uint64_t> swVis = ResourceDescriptorHeap[swVisUavIndex];
        swVis[dtid.xy] = (uint64_t)0;
    }
    if (hwVisUavIndex != 0xFFFFFFFFu) {
        RWTexture2D<uint> hwVis = ResourceDescriptorHeap[hwVisUavIndex];
        hwVis[dtid.xy] = 0u;
    }
}

// -----------------------------------------------------------------------------
// Entry 2: Hardware Visibility Mesh Shader + Pixel Shader (Opaque & AlphaMask)
// -----------------------------------------------------------------------------
struct HwVisVertexOut {
    float4 position : SV_Position;
#ifdef ALPHA_MASK
    float2 uv0 : TEXCOORD0;
    float2 uv1 : TEXCOORD1;
    nointerpolation uint matIdx : MATERIAL_INDEX;
#endif
};

struct HwVisPrimOut {
    nointerpolation uint visId : VISIBILITY_ID;
    bool cull : SV_CullPrimitive;
};

groupshared float4 s_clipPos[ETERNA_POLY_MAX_VERTS_PER_CLUSTER];

[numthreads(128, 1, 1)]
[outputtopology("triangle")]
void HwVisMS(
    uint3 gid : SV_GroupID,
    uint gtid : SV_GroupThreadID,
    out vertices HwVisVertexOut outVerts[ETERNA_POLY_MAX_VERTS_PER_CLUSTER],
    out primitives HwVisPrimOut outPrims[ETERNA_POLY_MAX_TRIS_PER_CLUSTER],
    out indices uint3 outTris[ETERNA_POLY_MAX_TRIS_PER_CLUSTER])
{
    ConstantBuffer<EternaPolyFrameConstants> fc = ResourceDescriptorHeap[eternaPolyCbvIndex];
    StructuredBuffer<uint> counters = ResourceDescriptorHeap[countersSrvIndex];

    StructuredBuffer<uint> drawQueue = ResourceDescriptorHeap[drawQueueSrvIndex];
    StructuredBuffer<EternaPolyVisibleCluster> visibleClusters = ResourceDescriptorHeap[visibleClustersSrvIndex];
    StructuredBuffer<EternaPolyCluster> clusters = ResourceDescriptorHeap[clustersSrvIndex];
    StructuredBuffer<EternaPolyInstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];
    StructuredBuffer<uint> pageTable = ResourceDescriptorHeap[pageTableSrvIndex];
    ByteAddressBuffer pagePool = ResourceDescriptorHeap[pagePoolSrvIndex];

    const uint qIdx = gid.y * 65535u + gid.x;
    const uint count = min(counters[counterIndex], fc.maxDrawQueueCapacity);
    const uint safeQIdx = min(qIdx, max(count, 1u) - 1u);

    const uint visSlot = drawQueue[safeQIdx];
    const EternaPolyVisibleCluster vc = visibleClusters[visSlot];
    const EternaPolyCluster cl = clusters[vc.clusterIndex];
    const uint physPage = pageTable[cl.pageId];
    const EternaPolyInstanceData inst = instances[vc.instanceIndex];

    const uint inRange = (qIdx < count) ? 1u : 0u;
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
            pagePool, physPage, fc.pageSizeBytes, cl.pageVertIdxByteOffset, gtid);
#ifdef ALPHA_MASK
        uint2 posPacked;
        float2 uv0;
        float2 uv1;
        LoadPageVertexPosAndUvs(pagePool, physPage, fc.pageSizeBytes, pageVertIdx, posPacked, uv0, uv1);
        const float3 localPos = UnpackPosition(posPacked.x, posPacked.y, inst.posOffset, inst.posScale);
        const float3 wp = mul(float4(localPos, 1.0f), inst.worldMatrix).xyz;
        const float4 clipPos = mul(float4(wp, 1.0f), fc.viewProj);
        outVerts[gtid].uv0 = uv0;
        outVerts[gtid].uv1 = uv1;
        outVerts[gtid].matIdx = inst.materialIndex;
#else
        const uint2 posPacked = LoadPageVertexPositionPacked(pagePool, physPage, fc.pageSizeBytes, pageVertIdx);
        const float3 localPos = UnpackPosition(posPacked.x, posPacked.y, inst.posOffset, inst.posScale);
        const float3 wp = mul(float4(localPos, 1.0f), inst.worldMatrix).xyz;
        const float4 clipPos = mul(float4(wp, 1.0f), fc.viewProj);
#endif
        s_clipPos[gtid] = clipPos;
        outVerts[gtid].position = clipPos;
    }

    GroupMemoryBarrierWithGroupSync();

    const bool flipWinding = (inst.flags & ETERNA_POLY_INSTANCE_FLAG_FLIP_WINDING) != 0u;
    const bool doubleSided = (inst.flags & ETERNA_POLY_INSTANCE_FLAG_DOUBLE_SIDED) != 0u;

    if (gtid < triCount) {
        const uint packedTri = LoadClusterPackedTriangle(
            pagePool, physPage, fc.pageSizeBytes, cl.pageTriByteOffset, gtid);
        uint i0 = packedTri & 0xFFu;
        uint i1 = (packedTri >> 8u) & 0xFFu;
        uint i2 = (packedTri >> 16u) & 0xFFu;
        if (flipWinding) {
            const uint tmp = i1;
            i1 = i2;
            i2 = tmp;
        }
        outTris[gtid] = uint3(i0, i1, i2);

        bool cullPrim = false;
        const float4 c0 = s_clipPos[i0];
        const float4 c1 = s_clipPos[i1];
        const float4 c2 = s_clipPos[i2];
        if (c0.w > 0.0f && c1.w > 0.0f && c2.w > 0.0f) {
            if ((c0.x < -c0.w && c1.x < -c1.w && c2.x < -c2.w) ||
                (c0.x >  c0.w && c1.x >  c1.w && c2.x >  c2.w) ||
                (c0.y < -c0.w && c1.y < -c1.w && c2.y < -c2.w) ||
                (c0.y >  c0.w && c1.y >  c1.w && c2.y >  c2.w) ||
                (c0.z <  0.0f && c1.z <  0.0f && c2.z <  0.0f) ||
                (c0.z >  c0.w && c1.z >  c1.w && c2.z >  c2.w)) {
                cullPrim = true;
            } else {
                const float det = dot(c0.xyw, cross(c1.xyw, c2.xyw));
                if ((!doubleSided && det >= 0.0f) || det == 0.0f) {
                    cullPrim = true;
                }
            }
        }

#ifdef ALPHA_MASK
        const uint modeTag = 1u << 30u;
#else
        const uint modeTag = 0u;
#endif
        outPrims[gtid].visId = modeTag | ((visSlot + 1u) << 7u) | gtid;
        outPrims[gtid].cull = cullPrim;
    }
}

uint HwVisPS(
    HwVisVertexOut input,
    nointerpolation uint visId : VISIBILITY_ID) : SV_Target0
{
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
    return visId;
}

// -----------------------------------------------------------------------------
// Entry 3: Compute Software Rasterizer (Opaque small clusters <= swMaxExtentPx)
// Uses 24.8 fixed-point top-left rule & 64-bit InterlockedMax after HW Depth check
// -----------------------------------------------------------------------------
groupshared float3 s_screenPos[ETERNA_POLY_MAX_VERTS_PER_CLUSTER];

[numthreads(128, 1, 1)]
void SwRasterOpaqueCS(uint3 gid : SV_GroupID, uint gtid : SV_GroupThreadID) {
    ConstantBuffer<EternaPolyFrameConstants> fc = ResourceDescriptorHeap[eternaPolyCbvIndex];
    StructuredBuffer<uint> counters = ResourceDescriptorHeap[countersSrvIndex];

    const uint qIdx = gid.y * 65535u + gid.x;
    const uint count = min(counters[counterIndex], fc.maxDrawQueueCapacity);
    if (qIdx >= count) {
        return;
    }

    StructuredBuffer<uint> drawQueue = ResourceDescriptorHeap[drawQueueSrvIndex];
    StructuredBuffer<EternaPolyVisibleCluster> visibleClusters = ResourceDescriptorHeap[visibleClustersSrvIndex];
    StructuredBuffer<EternaPolyCluster> clusters = ResourceDescriptorHeap[clustersSrvIndex];
    StructuredBuffer<EternaPolyInstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];
    StructuredBuffer<uint> pageTable = ResourceDescriptorHeap[pageTableSrvIndex];
    ByteAddressBuffer pagePool = ResourceDescriptorHeap[pagePoolSrvIndex];

    const uint visSlot = drawQueue[qIdx];
    const EternaPolyVisibleCluster vc = visibleClusters[visSlot];
    const EternaPolyCluster cl = clusters[vc.clusterIndex];
    const uint physPage = pageTable[cl.pageId];
    if (physPage == ETERNA_POLY_INVALID_PAGE_SLOT) {
        return;
    }

    const EternaPolyInstanceData inst = instances[vc.instanceIndex];
    const uint vertCount = min(cl.countsAndDepth & 0xFFu, ETERNA_POLY_MAX_VERTS_PER_CLUSTER);
    const uint triCount = min((cl.countsAndDepth >> 8u) & 0xFFu, ETERNA_POLY_MAX_TRIS_PER_CLUSTER);

    if (gtid < vertCount) {
        const uint pageVertIdx = LoadClusterLocalVertexIndex(
            pagePool, physPage, fc.pageSizeBytes, cl.pageVertIdxByteOffset, gtid);
        const uint2 posPacked = LoadPageVertexPositionPacked(pagePool, physPage, fc.pageSizeBytes, pageVertIdx);
        const float3 localPos = UnpackPosition(posPacked.x, posPacked.y, inst.posOffset, inst.posScale);
        const float3 wp = mul(float4(localPos, 1.0f), inst.worldMatrix).xyz;
        const float4 clipPos = mul(float4(wp, 1.0f), fc.viewProj);

        const float invW = rcp(max(clipPos.w, 1e-6f));
        const float3 ndc = clipPos.xyz * invW;
        const float sx = (ndc.x * 0.5f + 0.5f) * float(fc.screenWidth);
        const float sy = (-ndc.y * 0.5f + 0.5f) * float(fc.screenHeight);
        const float sz = clamp(ndc.z, 0.0f, 1.0f);
        s_screenPos[gtid] = float3(sx, sy, sz);
    }

    GroupMemoryBarrierWithGroupSync();

    if (gtid >= triCount) {
        return;
    }

    const uint packedTri = LoadClusterPackedTriangle(
        pagePool, physPage, fc.pageSizeBytes, cl.pageTriByteOffset, gtid);
    uint i0 = packedTri & 0xFFu;
    uint i1 = (packedTri >> 8u) & 0xFFu;
    uint i2 = (packedTri >> 16u) & 0xFFu;
    if ((inst.flags & ETERNA_POLY_INSTANCE_FLAG_FLIP_WINDING) != 0u) {
        const uint tmp = i1;
        i1 = i2;
        i2 = tmp;
    }

    float3 v0 = s_screenPos[i0];
    float3 v1 = s_screenPos[i1];
    float3 v2 = s_screenPos[i2];

    float area2 = (v1.x - v0.x) * (v2.y - v0.y) - (v1.y - v0.y) * (v2.x - v0.x);
    if (abs(area2) < 1e-8f) {
        return;
    }
    if (area2 < 0.0f) {
        if ((inst.flags & ETERNA_POLY_INSTANCE_FLAG_DOUBLE_SIDED) == 0u) {
            return;
        }
        const float3 tmpV = v1;
        v1 = v2;
        v2 = tmpV;
    }

    // Shift by (-0.5, -0.5) so integer pixel centers lie cleanly on multiple-of-256 lattice
    const int2 f0 = int2(round((v0.xy - 0.5f) * 256.0f));
    const int2 f1 = int2(round((v1.xy - 0.5f) * 256.0f));
    const int2 f2 = int2(round((v2.xy - 0.5f) * 256.0f));

    const int minPx = max(0, (min(f0.x, min(f1.x, f2.x)) + 255) >> 8);
    const int maxPx = min(int(fc.screenWidth) - 1, max(f0.x, max(f1.x, f2.x)) >> 8);
    const int minPy = max(0, (min(f0.y, min(f1.y, f2.y)) + 255) >> 8);
    const int maxPy = min(int(fc.screenHeight) - 1, max(f0.y, max(f1.y, f2.y)) >> 8);
    if (minPx > maxPx || minPy > maxPy) {
        return;
    }

    const int2 d01 = f1 - f0;
    const int2 d12 = f2 - f1;
    const int2 d20 = f0 - f2;
    const int maxDelta = max(max(abs(d01.x), abs(d01.y)), max(max(abs(d12.x), abs(d12.y)), max(abs(d20.x), abs(d20.y))));

    Texture2D<float> hwDepthTex = ResourceDescriptorHeap[hwDepthSrvIndex];
    RWTexture2D<uint64_t> swVisUav = ResourceDescriptorHeap[swVisUavIndex];
    const uint swVisId = (2u << 30u) | ((visSlot + 1u) << 7u) | gtid;

    // Fast native 32-bit integer edge equations when |edge| <= 64 px (16384 subpixels);
    // max |twiceArea| and |rowC| <= 2 * 16384^2 = 5.36e8 << INT32_MAX (2.14e9).
    if (maxDelta <= 16384 && (maxPx - minPx) <= 64 && (maxPy - minPy) <= 64) {
        const int twiceArea32 = d01.x * (f2.y - f0.y) - d01.y * (f2.x - f0.x);
        if (twiceArea32 <= 0) {
            return;
        }
        const int bias0 = ((d12.y < 0) || (d12.y == 0 && d12.x > 0)) ? 0 : 1;
        const int bias1 = ((d20.y < 0) || (d20.y == 0 && d20.x > 0)) ? 0 : 1;
        const int bias2 = ((d01.y < 0) || (d01.y == 0 && d01.x > 0)) ? 0 : 1;

        const int stepX0 = -d12.y * 256;
        const int stepX1 = -d20.y * 256;
        const int stepX2 = -d01.y * 256;
        const int stepY0 =  d12.x * 256;
        const int stepY1 =  d20.x * 256;
        const int stepY2 =  d01.x * 256;

        int rowC0 = d12.x * (minPy * 256 - f1.y) - d12.y * (minPx * 256 - f1.x);
        int rowC1 = d20.x * (minPy * 256 - f2.y) - d20.y * (minPx * 256 - f2.x);
        int rowC2 = d01.x * (minPy * 256 - f0.y) - d01.y * (minPx * 256 - f0.x);

        const float invArea = rcp((float)twiceArea32);
        const float dz1 = (v1.z - v0.z) * invArea;
        const float dz2 = (v2.z - v0.z) * invArea;

        for (int py = minPy; py <= maxPy; ++py) {
            int c0 = rowC0;
            int c1 = rowC1;
            int c2 = rowC2;
            for (int px = minPx; px <= maxPx; ++px) {
                if (c0 >= bias0 && c1 >= bias1 && c2 >= bias2) {
                    const float z = saturate(v0.z + (float)c1 * dz1 + (float)c2 * dz2);
                    const float hwZ = hwDepthTex.Load(int3(px, py, 0));
                    if (z > hwZ) {
                        const uint64_t packed = ((uint64_t)asuint(z) << 32u) | (uint64_t)swVisId;
                        uint64_t prevVal = (uint64_t)0;
                        InterlockedMax(swVisUav[uint2(px, py)], packed, prevVal);
                    }
                }
                c0 += stepX0;
                c1 += stepX1;
                c2 += stepX2;
            }
            rowC0 += stepY0;
            rowC1 += stepY1;
            rowC2 += stepY2;
        }
        return;
    }

    const int64_t twiceAreaFx =
        (int64_t)d01.x * (int64_t)(f2.y - f0.y) -
        (int64_t)d01.y * (int64_t)(f2.x - f0.x);
    if (twiceAreaFx <= (int64_t)0) {
        return;
    }

    const int64_t bias0 = ((d12.y < 0) || (d12.y == 0 && d12.x > 0)) ? (int64_t)0 : (int64_t)1;
    const int64_t bias1 = ((d20.y < 0) || (d20.y == 0 && d20.x > 0)) ? (int64_t)0 : (int64_t)1;
    const int64_t bias2 = ((d01.y < 0) || (d01.y == 0 && d01.x > 0)) ? (int64_t)0 : (int64_t)1;

    const int64_t stepX0 = -(int64_t)d12.y * (int64_t)256;
    const int64_t stepX1 = -(int64_t)d20.y * (int64_t)256;
    const int64_t stepX2 = -(int64_t)d01.y * (int64_t)256;

    const int64_t stepY0 = (int64_t)d12.x * (int64_t)256;
    const int64_t stepY1 = (int64_t)d20.x * (int64_t)256;
    const int64_t stepY2 = (int64_t)d01.x * (int64_t)256;

    int64_t rowC0 = (int64_t)d12.x * (int64_t)(minPy * 256 - f1.y) - (int64_t)d12.y * (int64_t)(minPx * 256 - f1.x);
    int64_t rowC1 = (int64_t)d20.x * (int64_t)(minPy * 256 - f2.y) - (int64_t)d20.y * (int64_t)(minPx * 256 - f2.x);
    int64_t rowC2 = (int64_t)d01.x * (int64_t)(minPy * 256 - f0.y) - (int64_t)d01.y * (int64_t)(minPx * 256 - f0.x);

    const float invArea = rcp((float)twiceAreaFx);
    const float dz1 = (v1.z - v0.z) * invArea;
    const float dz2 = (v2.z - v0.z) * invArea;

    for (int py = minPy; py <= maxPy; ++py) {
        int64_t c0 = rowC0;
        int64_t c1 = rowC1;
        int64_t c2 = rowC2;

        for (int px = minPx; px <= maxPx; ++px) {
            if (c0 >= bias0 && c1 >= bias1 && c2 >= bias2) {
                const float z = saturate(v0.z + (float)c1 * dz1 + (float)c2 * dz2);
                const float hwZ = hwDepthTex.Load(int3(px, py, 0));
                if (z > hwZ) {
                    const uint64_t packed = ((uint64_t)asuint(z) << 32u) | (uint64_t)swVisId;
                    uint64_t prevVal = (uint64_t)0;
                    InterlockedMax(swVisUav[uint2(px, py)], packed, prevVal);
                }
            }
            c0 += stepX0;
            c1 += stepX1;
            c2 += stepX2;
        }

        rowC0 += stepY0;
        rowC1 += stepY1;
        rowC2 += stepY2;
    }
}

// -----------------------------------------------------------------------------
// Entry 4: Resolve HW Depth + SW 64-bit Vis -> HZB Mip 0 (+ Final VisID merge)
// Note: drawQueueSrvIndex carries swVisSrvIndex (0xFFFFFFFF if SW disabled)
//       counterIndex carries 0 = HZB only (Phase 1), 1 = HZB + Final VisID merge
// -----------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void ResolveVisAndDepthCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<EternaPolyFrameConstants> fc = ResourceDescriptorHeap[eternaPolyCbvIndex];
    if (dtid.x >= fc.screenWidth || dtid.y >= fc.screenHeight) {
        return;
    }

    const int2 px = int2(dtid.xy);
    Texture2D<float> hwDepthTex = ResourceDescriptorHeap[hwDepthSrvIndex];
    const float hwZ = hwDepthTex.Load(int3(px, 0));
    float finalZ = hwZ;

    if (drawQueueSrvIndex != 0xFFFFFFFFu) {
        Texture2D<uint2> swVisTex = ResourceDescriptorHeap[drawQueueSrvIndex];
        const uint2 swVal = swVisTex.Load(int3(px, 0));
        const float swZ = asfloat(swVal.y);
        if (swZ > hwZ) {
            finalZ = swZ;
            if (counterIndex != 0u && hwVisUavIndex != 0xFFFFFFFFu) {
                RWTexture2D<uint> hwVisUav = ResourceDescriptorHeap[hwVisUavIndex];
                hwVisUav[dtid.xy] = swVal.x;
            }
        }
    }

    RWTexture2D<float> hzbMip0 = ResourceDescriptorHeap[hzbMip0UavIndex];
    hzbMip0[dtid.xy] = finalZ;
}

// -----------------------------------------------------------------------------
// Entry 5: Sync SW Rasterizer Depth into Hardware D32_FLOAT before Sky / AlphaBlend
// Uses drawQueueSrvIndex to carry swVisSrvIndex.
// -----------------------------------------------------------------------------
struct FullscreenVertOut {
    float4 position : SV_Position;
};

[numthreads(1, 1, 1)]
[outputtopology("triangle")]
void SwDepthToDsvMS(
    out vertices FullscreenVertOut outVerts[3],
    out indices uint3 outTris[1])
{
    SetMeshOutputCounts(3u, 1u);
    outVerts[0].position = float4(-1.0f, -1.0f, 0.0f, 1.0f);
    outVerts[1].position = float4(-1.0f,  3.0f, 0.0f, 1.0f);
    outVerts[2].position = float4( 3.0f, -1.0f, 0.0f, 1.0f);
    outTris[0] = uint3(0u, 1u, 2u);
}

float SwDepthToDsvPS(FullscreenVertOut input) : SV_Depth {
    if (drawQueueSrvIndex == 0xFFFFFFFFu) {
        discard;
    }
    Texture2D<uint2> swVisTex = ResourceDescriptorHeap[drawQueueSrvIndex];
    const uint2 swVal = swVisTex.Load(int3(int2(input.position.xy), 0));
    if (swVal.x == 0u) {
        discard;
    }
    return asfloat(swVal.y);
}

// -----------------------------------------------------------------------------
// Entry 6: CLOD-Culled Alpha-Blend Forward Pass (MS + PS)
// -----------------------------------------------------------------------------
struct AlphaBlendVertOut {
    float4 position : SV_Position;
    float3 worldPos : POSITION0;
    float3 worldNormal : NORMAL0;
    float4 worldTangent : TANGENT0;
    float2 uv0 : TEXCOORD0;
    float2 uv1 : TEXCOORD1;
    nointerpolation uint matIdx : MATERIAL_INDEX;
    nointerpolation uint clusterId : CLUSTER_ID;
    nointerpolation uint clusterDepth : CLUSTER_DEPTH;
    nointerpolation uint pageId : PAGE_ID;
};

struct AlphaBlendPrimOut {
    bool cull : SV_CullPrimitive;
};

groupshared float4 s_blendClipPos[ETERNA_POLY_MAX_VERTS_PER_CLUSTER];

[numthreads(128, 1, 1)]
[outputtopology("triangle")]
void AlphaBlendMS(
    uint3 gid : SV_GroupID,
    uint gtid : SV_GroupThreadID,
    out vertices AlphaBlendVertOut outVerts[ETERNA_POLY_MAX_VERTS_PER_CLUSTER],
    out primitives AlphaBlendPrimOut outPrims[ETERNA_POLY_MAX_TRIS_PER_CLUSTER],
    out indices uint3 outTris[ETERNA_POLY_MAX_TRIS_PER_CLUSTER])
{
    ConstantBuffer<EternaPolyFrameConstants> fc = ResourceDescriptorHeap[eternaPolyCbvIndex];
    StructuredBuffer<uint> counters = ResourceDescriptorHeap[countersSrvIndex];

    StructuredBuffer<uint> drawQueue = ResourceDescriptorHeap[drawQueueSrvIndex];
    StructuredBuffer<EternaPolyVisibleCluster> visibleClusters = ResourceDescriptorHeap[visibleClustersSrvIndex];
    StructuredBuffer<EternaPolyCluster> clusters = ResourceDescriptorHeap[clustersSrvIndex];
    StructuredBuffer<EternaPolyInstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];
    StructuredBuffer<uint> pageTable = ResourceDescriptorHeap[pageTableSrvIndex];
    ByteAddressBuffer pagePool = ResourceDescriptorHeap[pagePoolSrvIndex];

    const uint qIdx = gid.y * 65535u + gid.x;
    const uint count = min(counters[counterIndex], fc.maxDrawQueueCapacity);
    const uint safeQIdx = min(qIdx, max(count, 1u) - 1u);

    const uint visSlot = drawQueue[safeQIdx];
    const EternaPolyVisibleCluster vc = visibleClusters[visSlot];
    const EternaPolyCluster cl = clusters[vc.clusterIndex];
    const uint physPage = pageTable[cl.pageId];
    const EternaPolyInstanceData inst = instances[vc.instanceIndex];

    const uint inRange = (qIdx < count) ? 1u : 0u;
    const uint validPage = (physPage != ETERNA_POLY_INVALID_PAGE_SLOT) ? 1u : 0u;
    const uint validMask = inRange * validPage;
    const uint vertCount = min(cl.countsAndDepth & 0xFFu, ETERNA_POLY_MAX_VERTS_PER_CLUSTER) * validMask;
    const uint triCount = min((cl.countsAndDepth >> 8u) & 0xFFu, ETERNA_POLY_MAX_TRIS_PER_CLUSTER) * validMask;
    const uint depth = (cl.countsAndDepth >> 16u) & 0xFFu;

    SetMeshOutputCounts(vertCount, triCount);
    if (validMask == 0u) {
        return;
    }

    if (gtid < vertCount) {
        const uint pageVertIdx = LoadClusterLocalVertexIndex(
            pagePool, physPage, fc.pageSizeBytes, cl.pageVertIdxByteOffset, gtid);
        const Vertex v = LoadPageVertex(pagePool, physPage, fc.pageSizeBytes, pageVertIdx);

        const float3 localPos = UnpackPosition(v.posXY, v.posZAndFlags, inst.posOffset, inst.posScale);
        const float4 worldPos = mul(float4(localPos, 1.0f), inst.worldMatrix);
        const float4 clipPos = mul(worldPos, fc.viewProj);

        const float3 localNormal = UnpackNormal(v.packedNormal);
        const float3 worldNormal = SafeNormalize3(mul(float4(localNormal, 0.0f), inst.normalMatrix).xyz, float3(0.0f, 1.0f, 0.0f));
        const float4 localTangent = UnpackTangent(v.packedTangent);
        const float3 worldTangentXyz = SafeNormalize3(mul(float4(localTangent.xyz, 0.0f), inst.worldMatrix).xyz, float3(1.0f, 0.0f, 0.0f));

        s_blendClipPos[gtid] = clipPos;
        outVerts[gtid].position = clipPos;
        outVerts[gtid].worldPos = worldPos.xyz;
        outVerts[gtid].worldNormal = worldNormal;
        outVerts[gtid].worldTangent = float4(worldTangentXyz, localTangent.w);
        outVerts[gtid].uv0 = v.uv0;
        outVerts[gtid].uv1 = v.uv1;
        outVerts[gtid].matIdx = inst.materialIndex;
        outVerts[gtid].clusterId = vc.clusterIndex;
        outVerts[gtid].clusterDepth = depth;
        outVerts[gtid].pageId = cl.pageId;
    }

    GroupMemoryBarrierWithGroupSync();

    const bool flipWinding = (inst.flags & ETERNA_POLY_INSTANCE_FLAG_FLIP_WINDING) != 0u;
    const bool doubleSided = (inst.flags & ETERNA_POLY_INSTANCE_FLAG_DOUBLE_SIDED) != 0u;

    if (gtid < triCount) {
        const uint packedTri = LoadClusterPackedTriangle(
            pagePool, physPage, fc.pageSizeBytes, cl.pageTriByteOffset, gtid);
        uint i0 = packedTri & 0xFFu;
        uint i1 = (packedTri >> 8u) & 0xFFu;
        uint i2 = (packedTri >> 16u) & 0xFFu;
        if (flipWinding) {
            const uint tmp = i1;
            i1 = i2;
            i2 = tmp;
        }
        outTris[gtid] = uint3(i0, i1, i2);

        bool cullPrim = false;
        const float4 c0 = s_blendClipPos[i0];
        const float4 c1 = s_blendClipPos[i1];
        const float4 c2 = s_blendClipPos[i2];
        if (c0.w > 0.0f && c1.w > 0.0f && c2.w > 0.0f) {
            if ((c0.x < -c0.w && c1.x < -c1.w && c2.x < -c2.w) ||
                (c0.x >  c0.w && c1.x >  c1.w && c2.x >  c2.w) ||
                (c0.y < -c0.w && c1.y < -c1.w && c2.y < -c2.w) ||
                (c0.y >  c0.w && c1.y >  c1.w && c2.y >  c2.w) ||
                (c0.z <  0.0f && c1.z <  0.0f && c2.z <  0.0f) ||
                (c0.z >  c0.w && c1.z >  c1.w && c2.z >  c2.w)) {
                cullPrim = true;
            } else {
                const float det = dot(c0.xyw, cross(c1.xyw, c2.xyw));
                if ((!doubleSided && det >= 0.0f) || det == 0.0f) {
                    cullPrim = true;
                }
            }
        }
        outPrims[gtid].cull = cullPrim;
    }
}

float4 AlphaBlendPS(AlphaBlendVertOut input, bool isFrontFace : SV_IsFrontFace) : SV_Target0 {
    ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[sceneCbvIndex];
    StructuredBuffer<MaterialData> materials = ResourceDescriptorHeap[materialsSrvIndex];
    const float2 uv0Dx = ddx(input.uv0);
    const float2 uv0Dy = ddy(input.uv0);
    const float2 uv1Dx = ddx(input.uv1);
    const float2 uv1Dy = ddy(input.uv1);

#ifdef ALPHA_BLEND_LIT_ONLY
    const uint activeViewMode = VIEW_MODE_LIT;
#else
    const uint activeViewMode = viewMode;
#endif

    if (WaveActiveAllEqual(input.matIdx)) {
        const MaterialData mat = materials[WaveReadLaneFirst(input.matIdx)];
        if (mat.baseColorFactor.a <= 1e-4f) {
            discard;
        }
        return EvaluateEternaPolyPbrSurfaceWaveUniform(
            scene,
            mat,
            input.worldPos,
            input.worldNormal,
            input.worldTangent,
            input.uv0, uv0Dx, uv0Dy,
            input.uv1, uv1Dx, uv1Dy,
            isFrontFace,
            input.clusterId,
            activeViewMode,
            input.position.xy);
    }

    const MaterialData mat = materials[input.matIdx];
    return EvaluateEternaPolyPbrSurface(
        scene,
        mat,
        input.matIdx,
        input.worldPos,
        input.worldNormal,
        input.worldTangent,
        input.uv0, uv0Dx, uv0Dy,
        input.uv1, uv1Dx, uv1Dy,
        isFrontFace,
        input.clusterId,
        input.clusterDepth,
        input.pageId,
        3u, // AlphaBlend tag
        input.position.z,
        activeViewMode,
        input.position.xy);
}
