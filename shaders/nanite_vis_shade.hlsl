#include "nanite_pbr.hlsli"

cbuffer RootConstants : register(b0) {
    uint sceneCbvIndex;
    uint naniteCbvIndex;
    uint pagePoolSrvIndex;
    uint pageTableSrvIndex;
    uint clustersSrvIndex;
    uint groupsSrvIndex;
    uint instancesSrvIndex;
    uint visibleClustersSrvIndex;
    uint materialsSrvIndex;
    uint visIdSrvIndex;
    uint depthSrvIndex;
    uint hdrUavIndex;
    uint swVisSrvIndex;
    uint hwVisSrvIndex;
    uint viewMode;
    uint pageResidencySrvIndex;
};

float2 Cross2DerivTerm(float4 cA, float4 cB) {
    // a = c.xy - pxNdc * c.w
    // returns (d(aA x aB) / d_ndc_x, d(aA x aB) / d_ndc_y)
    return float2(
        cB.w * cA.y - cA.w * cB.y,
        cA.w * cB.x - cB.w * cA.x);
}

float Cross2D(float2 a, float2 b) {
    return a.x * b.y - a.y * b.x;
}

// -----------------------------------------------------------------------------
// Wave-Scalarized Compute Visibility Buffer Shading with Exact Barycentric DDX/DDY
// -----------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void VisShadeCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<NaniteFrameConstants> fc = ResourceDescriptorHeap[naniteCbvIndex];
    if (dtid.x >= fc.screenWidth || dtid.y >= fc.screenHeight) {
        return;
    }

    const uint2 px = dtid.xy;
    Texture2D<uint> visIdTex = ResourceDescriptorHeap[visIdSrvIndex];
    RWTexture2D<float4> hdrOut = ResourceDescriptorHeap[hdrUavIndex];

    const uint visId = visIdTex.Load(int3(int2(px), 0));
    if (visId == 0u && viewMode != VIEW_MODE_LIT) {
        hdrOut[px] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    if (WaveActiveAllTrue(visId == 0u)) {
        return;
    }
    if (visId == 0u) {
        return;
    }

    const uint rasterMode = (visId >> 30u) & 0x3u;
    const uint rawVis = visId & 0x3FFFFFFFu;
    const uint visSlot = (rawVis >> 7u) - 1u;
    const uint triIdx = rawVis & 0x7Fu;

    StructuredBuffer<NaniteVisibleCluster> visibleClusters = ResourceDescriptorHeap[visibleClustersSrvIndex];
    StructuredBuffer<NaniteCluster> clusters = ResourceDescriptorHeap[clustersSrvIndex];
    StructuredBuffer<NaniteInstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];
    StructuredBuffer<uint> pageTable = ResourceDescriptorHeap[pageTableSrvIndex];
    ByteAddressBuffer pagePool = ResourceDescriptorHeap[pagePoolSrvIndex];
    StructuredBuffer<MaterialData> materials = ResourceDescriptorHeap[materialsSrvIndex];
    ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[sceneCbvIndex];

    const NaniteVisibleCluster vc = visibleClusters[visSlot];
    const NaniteCluster cl = clusters[vc.clusterIndex];
    const uint physPage = pageTable[cl.pageId];
    if (physPage == NANITE_INVALID_PAGE_SLOT) {
        hdrOut[px] = float4(1.0f, 0.0f, 1.0f, 1.0f);
        return;
    }

    const NaniteInstanceData inst = instances[vc.instanceIndex];
    const uint depth = (cl.countsAndDepth >> 16u) & 0xFFu;

    // Group residency visualization: distinguish pinned/complete cut vs streaming pending children
    if (viewMode == VIEW_MODE_GROUP_RESIDENCY && pageResidencySrvIndex != 0xFFFFFFFFu) {
        StructuredBuffer<uint> groupRes = ResourceDescriptorHeap[pageResidencySrvIndex];
        float3 col = HashColor(cl.pageId + 1u);
        if (cl.refinedGroup >= 0 && groupRes[uint(cl.refinedGroup)] == 0u) {
            // Finer LOD exists on disk/upload waiting to stream in -> warm amber tint
            col = lerp(col, float3(1.0f, 0.35f, 0.05f), 0.65f);
        }
        hdrOut[px] = float4(col, 1.0f);
        return;
    }

    // Early-out for non-textured debug view modes before vertex/material fetches where possible.
    if (viewMode == VIEW_MODE_MATERIAL_ID) {
        hdrOut[px] = float4(HashColor(inst.materialIndex), 1.0f);
        return;
    }
    if (viewMode == VIEW_MODE_DEPTH) {
        float revZ = 0.0f;
        if (depthSrvIndex != 0xFFFFFFFFu) {
            Texture2D<float> depthTex = ResourceDescriptorHeap[depthSrvIndex];
            revZ = depthTex.Load(int3(int2(px), 0));
        }
        const float visDepth = pow(saturate(revZ), 0.35f);
        hdrOut[px] = float4(visDepth.xxx, 1.0f);
        return;
    }
    if (viewMode == VIEW_MODE_LOD_LEVEL) {
        hdrOut[px] = float4(HeatMapColor(float(depth) / 7.0f), 1.0f);
        return;
    }
    if (viewMode == VIEW_MODE_RASTERIZER_MODE) {
        if (rasterMode == 0u) hdrOut[px] = float4(0.10f, 0.85f, 0.35f, 1.0f);
        else if (rasterMode == 1u) hdrOut[px] = float4(0.95f, 0.78f, 0.12f, 1.0f);
        else if (rasterMode == 2u) hdrOut[px] = float4(0.95f, 0.18f, 0.58f, 1.0f);
        else hdrOut[px] = float4(0.15f, 0.65f, 0.98f, 1.0f);
        return;
    }

    const uint packedTri = LoadClusterPackedTriangle(
        pagePool, physPage, fc.pageSizeBytes, cl.pageTriByteOffset, triIdx);
    uint i0 = packedTri & 0xFFu;
    uint i1 = (packedTri >> 8u) & 0xFFu;
    uint i2 = (packedTri >> 16u) & 0xFFu;
    if ((inst.flags & NANITE_INSTANCE_FLAG_FLIP_WINDING) != 0u) {
        const uint tmp = i1;
        i1 = i2;
        i2 = tmp;
    }

    const uint pvi0 = LoadClusterLocalVertexIndex(pagePool, physPage, fc.pageSizeBytes, cl.pageVertIdxByteOffset, i0);
    const uint pvi1 = LoadClusterLocalVertexIndex(pagePool, physPage, fc.pageSizeBytes, cl.pageVertIdxByteOffset, i1);
    const uint pvi2 = LoadClusterLocalVertexIndex(pagePool, physPage, fc.pageSizeBytes, cl.pageVertIdxByteOffset, i2);

    const Vertex v0 = LoadPageVertex(pagePool, physPage, fc.pageSizeBytes, pvi0);
    const Vertex v1 = LoadPageVertex(pagePool, physPage, fc.pageSizeBytes, pvi1);
    const Vertex v2 = LoadPageVertex(pagePool, physPage, fc.pageSizeBytes, pvi2);

    const float3 wp0 = mul(float4(UnpackPosition(v0.posXY, v0.posZAndFlags, inst.posOffset, inst.posScale), 1.0f), inst.worldMatrix).xyz;
    const float3 wp1 = mul(float4(UnpackPosition(v1.posXY, v1.posZAndFlags, inst.posOffset, inst.posScale), 1.0f), inst.worldMatrix).xyz;
    const float3 wp2 = mul(float4(UnpackPosition(v2.posXY, v2.posZAndFlags, inst.posOffset, inst.posScale), 1.0f), inst.worldMatrix).xyz;

    const float4 cp0 = mul(float4(wp0, 1.0f), fc.viewProj);
    const float4 cp1 = mul(float4(wp1, 1.0f), fc.viewProj);
    const float4 cp2 = mul(float4(wp2, 1.0f), fc.viewProj);

    // Homogeneous 2D perspective-correct barycentrics + analytical pixel gradients (zero w <= 0 division issues)
    const float2 pxNdc = float2(
        (float(px.x) + 0.5f) / float(fc.screenWidth) * 2.0f - 1.0f,
        1.0f - (float(px.y) + 0.5f) / float(fc.screenHeight) * 2.0f);

    const float2 a0 = cp0.xy - pxNdc * cp0.w;
    const float2 a1 = cp1.xy - pxNdc * cp1.w;
    const float2 a2 = cp2.xy - pxNdc * cp2.w;

    const float b0 = Cross2D(a1, a2);
    const float b1 = Cross2D(a2, a0);
    const float b2 = Cross2D(a0, a1);
    float bSum = b0 + b1 + b2;
    if (abs(bSum) < 1e-12f) {
        bSum = (bSum >= 0.0f) ? 1e-12f : -1e-12f;
    }
    const float invSum = rcp(bSum);
    const float3 bary = float3(b0, b1, b2) * invSum;

    const float2 db0 = Cross2DerivTerm(cp1, cp2);
    const float2 db1 = Cross2DerivTerm(cp2, cp0);
    const float2 db2 = Cross2DerivTerm(cp0, cp1);
    const float2 dSum = db0 + db1 + db2;

    const float ndcDx =  2.0f / float(fc.screenWidth);
    const float ndcDy = -2.0f / float(fc.screenHeight);
    const float3 baryDdx = (float3(db0.x, db1.x, db2.x) - bary * dSum.x) * (invSum * ndcDx);
    const float3 baryDdy = (float3(db0.y, db1.y, db2.y) - bary * dSum.y) * (invSum * ndcDy);

    const float3 worldPos = wp0 * bary.x + wp1 * bary.y + wp2 * bary.z;

    const float3 wn0 = UnpackNormal(v0.packedNormal);
    const float3 wn1 = UnpackNormal(v1.packedNormal);
    const float3 wn2 = UnpackNormal(v2.packedNormal);
    const float3 interpLocalNormal = SafeNormalize3(wn0 * bary.x + wn1 * bary.y + wn2 * bary.z, float3(0.0f, 1.0f, 0.0f));
    const float3 worldNormal = SafeNormalize3(mul(float4(interpLocalNormal, 0.0f), inst.normalMatrix).xyz, float3(0.0f, 1.0f, 0.0f));

    const float4 lt0 = UnpackTangent(v0.packedTangent);
    const float4 lt1 = UnpackTangent(v1.packedTangent);
    const float4 lt2 = UnpackTangent(v2.packedTangent);
    const float3 interpLocalTan = SafeNormalize3(lt0.xyz * bary.x + lt1.xyz * bary.y + lt2.xyz * bary.z, float3(1.0f, 0.0f, 0.0f));
    const float3 worldTangentXyz = SafeNormalize3(mul(float4(interpLocalTan, 0.0f), inst.worldMatrix).xyz, float3(1.0f, 0.0f, 0.0f));
    const float4 worldTangent = float4(worldTangentXyz, lt0.w);

    const float2 uv0 = v0.uv0 * bary.x + v1.uv0 * bary.y + v2.uv0 * bary.z;
    const float2 uv0Ddx = v0.uv0 * baryDdx.x + v1.uv0 * baryDdx.y + v2.uv0 * baryDdx.z;
    const float2 uv0Ddy = v0.uv0 * baryDdy.x + v1.uv0 * baryDdy.y + v2.uv0 * baryDdy.z;

    const float2 uv1 = v0.uv1 * bary.x + v1.uv1 * bary.y + v2.uv1 * bary.z;
    const float2 uv1Ddx = v0.uv1 * baryDdx.x + v1.uv1 * baryDdx.y + v2.uv1 * baryDdx.z;
    const float2 uv1Ddy = v0.uv1 * baryDdy.x + v1.uv1 * baryDdy.y + v2.uv1 * baryDdy.z;

    const float3 geomNormal = cross(wp1 - wp0, wp2 - wp0);
    const bool isFrontFace = (dot(geomNormal, worldPos - fc.cameraPos.xyz) <= 0.0f);

    if (viewMode == VIEW_MODE_UV0) {
        const float2 checker = floor(uv0 * 16.0f);
        const float pat = fmod(abs(checker.x + checker.y), 2.0f);
        hdrOut[px] = float4(lerp(float3(0.18f, 0.22f, 0.28f), float3(frac(uv0.x), frac(uv0.y), 0.85f), 0.7f + 0.3f * pat), 1.0f);
        return;
    }
    if (viewMode == VIEW_MODE_VSM_DEBUG) {
        hdrOut[px] = float4(EvaluateVsmDebugColor(scene, worldPos), 1.0f);
        return;
    }

    // Compute frame-constant sun transmittance once per wave before the material loop.
    const float3 sunLightDir = normalize(scene.sun.sunDirection);
    const float3 sunTransmittance = ComputeWaveUniformSunTransmittance(scene, sunLightDir);

    // Wave-scalarize MaterialData loads and bindless texture fetches, keeping only float4 shaded live.
    float4 shaded = float4(0.0f, 0.0f, 0.0f, 1.0f);
    const uint matIdx = inst.materialIndex;
    for (;;) {
        const uint firstMat = WaveReadLaneFirst(matIdx);
        if (matIdx == firstMat) {
            const MaterialData mat = materials[firstMat];
            shaded = EvaluateNanitePbrSurfaceScalar(
                scene,
                mat,
                worldPos,
                worldNormal,
                worldTangent,
                uv0, uv0Ddx, uv0Ddy,
                uv1, uv1Ddx, uv1Ddy,
                isFrontFace,
                vc.clusterIndex,
                viewMode,
                float2(px),
                sunTransmittance);
            break;
        }
    }

    hdrOut[px] = float4(shaded.rgb, 1.0f);
}
