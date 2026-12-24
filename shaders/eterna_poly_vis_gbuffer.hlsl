#include "eterna_poly_pbr.hlsli"

cbuffer RootConstants : register(b0) {
    uint sceneCbvIndex;
    uint eternaPolyCbvIndex;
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
    uint gbufAUavIndex;
    uint gbufBUavIndex;
    uint gbufCUavIndex;
    uint reserved0;
};

float2 Cross2DerivTerm(float4 cA, float4 cB) {
    return float2(
        cB.w * cA.y - cA.w * cB.y,
        cA.w * cB.x - cB.w * cA.x);
}

float Cross2D(float2 a, float2 b) {
    return a.x * b.y - a.y * b.x;
}

uint PackOctNormal32(float3 n) {
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6f);
    float2 enc = (n.z >= 0.0f)
        ? n.xy
        : ((1.0f - abs(n.yx)) * float2(n.x >= 0.0f ? 1.0f : -1.0f, n.y >= 0.0f ? 1.0f : -1.0f));
    const int2 q = int2(round(clamp(enc, -1.0f, 1.0f) * 32767.0f));
    return (uint(q.x) & 0xFFFFu) | ((uint(q.y) & 0xFFFFu) << 16u);
}

[numthreads(8, 8, 1)]
void VisGbufferCS(uint3 dtid : SV_DispatchThreadID) {
    ConstantBuffer<EternaPolyFrameConstants> fc = ResourceDescriptorHeap[eternaPolyCbvIndex];
    if (dtid.x >= fc.screenWidth || dtid.y >= fc.screenHeight) {
        return;
    }

    const uint2 px = dtid.xy;
    Texture2D<uint> visIdTex = ResourceDescriptorHeap[visIdSrvIndex];
    const uint visId = visIdTex.Load(int3(int2(px), 0));
    if (WaveActiveAllTrue(visId == 0u) || visId == 0u) {
        return;
    }

    const uint rawVis = visId & 0x3FFFFFFFu;
    uint visSlot = (rawVis >> 7u) - 1u;
    const uint triIdx = rawVis & 0x7Fu;

    if (WaveActiveAllEqual(visSlot)) {
        visSlot = WaveReadLaneFirst(visSlot);
    }

    StructuredBuffer<EternaPolyVisibleCluster> visibleClusters = ResourceDescriptorHeap[visibleClustersSrvIndex];
    StructuredBuffer<EternaPolyCluster> clusters = ResourceDescriptorHeap[clustersSrvIndex];
    StructuredBuffer<EternaPolyInstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];
    StructuredBuffer<uint> pageTable = ResourceDescriptorHeap[pageTableSrvIndex];
    ByteAddressBuffer pagePool = ResourceDescriptorHeap[pagePoolSrvIndex];
    StructuredBuffer<MaterialData> materials = ResourceDescriptorHeap[materialsSrvIndex];
    ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[sceneCbvIndex];

    RWTexture2D<float4> hdrOut = ResourceDescriptorHeap[hdrUavIndex];
    RWTexture2D<float4> gbufA = ResourceDescriptorHeap[gbufAUavIndex];
    RWTexture2D<float4> gbufB = ResourceDescriptorHeap[gbufBUavIndex];
    RWTexture2D<uint2>  gbufC = ResourceDescriptorHeap[gbufCUavIndex];

    const EternaPolyVisibleCluster vc = visibleClusters[visSlot];
    const EternaPolyCluster cl = clusters[vc.clusterIndex];
    const uint physPage = pageTable[cl.pageId];
    if (physPage == ETERNA_POLY_INVALID_PAGE_SLOT) {
        gbufA[px] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        hdrOut[px] = float4(1.0f, 0.0f, 1.0f, 1.0f);
        return;
    }

    const EternaPolyInstanceData inst = instances[vc.instanceIndex];

    const uint packedTri = LoadClusterPackedTriangle(
        pagePool, physPage, fc.pageSizeBytes, cl.pageTriByteOffset, triIdx);
    uint i0 = packedTri & 0xFFu;
    uint i1 = (packedTri >> 8u) & 0xFFu;
    uint i2 = (packedTri >> 16u) & 0xFFu;
    if ((inst.flags & ETERNA_POLY_INSTANCE_FLAG_FLIP_WINDING) != 0u) {
        const uint tmp = i1;
        i1 = i2;
        i2 = tmp;
    }

    const uint pvi0 = LoadClusterLocalVertexIndex(pagePool, physPage, fc.pageSizeBytes, cl.pageVertIdxByteOffset, i0);
    const uint pvi1 = LoadClusterLocalVertexIndex(pagePool, physPage, fc.pageSizeBytes, cl.pageVertIdxByteOffset, i1);
    const uint pvi2 = LoadClusterLocalVertexIndex(pagePool, physPage, fc.pageSizeBytes, cl.pageVertIdxByteOffset, i2);

    const uint matIdx = inst.materialIndex;
    const uint matFlags = materials[matIdx].flags;
    const bool waveNeedsUv1 = !WaveActiveAllTrue((matFlags & MATERIAL_FLAG_ANY_UV1) == 0u);
    const bool waveNeedsNormalMap = !WaveActiveAllTrue((matFlags & MATERIAL_FLAG_HAS_NORMAL_MAP) == 0u);

    const uint bAddr0 = physPage * fc.pageSizeBytes + pvi0 * 32u;
    const uint bAddr1 = physPage * fc.pageSizeBytes + pvi1 * 32u;
    const uint bAddr2 = physPage * fc.pageSizeBytes + pvi2 * 32u;

    const uint4 w0a = pagePool.Load4(bAddr0);
    const uint4 w1a = pagePool.Load4(bAddr1);
    const uint4 w2a = pagePool.Load4(bAddr2);

    const float2 v0_uv0 = asfloat(pagePool.Load2(bAddr0 + 16u));
    const float2 v1_uv0 = asfloat(pagePool.Load2(bAddr1 + 16u));
    const float2 v2_uv0 = asfloat(pagePool.Load2(bAddr2 + 16u));

    const float3 wp0 = mul(float4(UnpackPosition(w0a.x, w0a.y, inst.posOffset, inst.posScale), 1.0f), inst.worldMatrix).xyz;
    const float3 wp1 = mul(float4(UnpackPosition(w1a.x, w1a.y, inst.posOffset, inst.posScale), 1.0f), inst.worldMatrix).xyz;
    const float3 wp2 = mul(float4(UnpackPosition(w2a.x, w2a.y, inst.posOffset, inst.posScale), 1.0f), inst.worldMatrix).xyz;

    const float4 cp0 = mul(float4(wp0, 1.0f), fc.viewProj);
    const float4 cp1 = mul(float4(wp1, 1.0f), fc.viewProj);
    const float4 cp2 = mul(float4(wp2, 1.0f), fc.viewProj);

    const float2 pxNdc = float2(
        (float(px.x) + 0.5f) / float(fc.screenWidth) * 2.0f - 1.0f,
        1.0f - (float(px.y) + 0.5f) / float(fc.screenHeight) * 2.0f);

    const float2 db0 = Cross2DerivTerm(cp1, cp2);
    const float2 db1 = Cross2DerivTerm(cp2, cp0);
    const float2 db2 = Cross2DerivTerm(cp0, cp1);

    const float b0 = Cross2D(cp1.xy, cp2.xy) + dot(pxNdc, db0);
    const float b1 = Cross2D(cp2.xy, cp0.xy) + dot(pxNdc, db1);
    const float b2 = Cross2D(cp0.xy, cp1.xy) + dot(pxNdc, db2);
    float bSum = b0 + b1 + b2;
    if (abs(bSum) < 1e-12f) {
        bSum = (bSum >= 0.0f) ? 1e-12f : -1e-12f;
    }
    const float invSum = rcp(bSum);
    const float3 bary = float3(b0, b1, b2) * invSum;

    const float2 dSum = db0 + db1 + db2;
    const float ndcDx =  2.0f / float(fc.screenWidth);
    const float ndcDy = -2.0f / float(fc.screenHeight);
    const float3 baryDdx = (float3(db0.x, db1.x, db2.x) - bary * dSum.x) * (invSum * ndcDx);
    const float3 baryDdy = (float3(db0.y, db1.y, db2.y) - bary * dSum.y) * (invSum * ndcDy);

    const float3 worldPos = wp0 * bary.x + wp1 * bary.y + wp2 * bary.z;

    const float3 wn0 = UnpackNormal(w0a.z);
    const float3 wn1 = UnpackNormal(w1a.z);
    const float3 wn2 = UnpackNormal(w2a.z);
    const float3 interpLocalNormal = SafeNormalize3(wn0 * bary.x + wn1 * bary.y + wn2 * bary.z, float3(0.0f, 1.0f, 0.0f));
    float3 worldNormal = SafeNormalize3(mul(float4(interpLocalNormal, 0.0f), inst.normalMatrix).xyz, float3(0.0f, 1.0f, 0.0f));

    float4 worldTangent = float4(1.0f, 0.0f, 0.0f, 1.0f);
    if (waveNeedsNormalMap) {
        const float4 lt0 = UnpackTangent(w0a.w);
        const float4 lt1 = UnpackTangent(w1a.w);
        const float4 lt2 = UnpackTangent(w2a.w);
        const float3 interpLocalTan = SafeNormalize3(lt0.xyz * bary.x + lt1.xyz * bary.y + lt2.xyz * bary.z, float3(1.0f, 0.0f, 0.0f));
        const float3 worldTangentXyz = SafeNormalize3(mul(float4(interpLocalTan, 0.0f), inst.worldMatrix).xyz, float3(1.0f, 0.0f, 0.0f));
        worldTangent = float4(worldTangentXyz, lt0.w);
    }

    const float2 uv0 = v0_uv0 * bary.x + v1_uv0 * bary.y + v2_uv0 * bary.z;
    const float2 uv0Ddx = v0_uv0 * baryDdx.x + v1_uv0 * baryDdx.y + v2_uv0 * baryDdx.z;
    const float2 uv0Ddy = v0_uv0 * baryDdy.x + v1_uv0 * baryDdy.y + v2_uv0 * baryDdy.z;

    float2 uv1 = uv0;
    float2 uv1Ddx = uv0Ddx;
    float2 uv1Ddy = uv0Ddy;
    if (waveNeedsUv1) {
        const float2 v0_uv1 = asfloat(pagePool.Load2(bAddr0 + 24u));
        const float2 v1_uv1 = asfloat(pagePool.Load2(bAddr1 + 24u));
        const float2 v2_uv1 = asfloat(pagePool.Load2(bAddr2 + 24u));
        uv1 = v0_uv1 * bary.x + v1_uv1 * bary.y + v2_uv1 * bary.z;
        uv1Ddx = v0_uv1 * baryDdx.x + v1_uv1 * baryDdx.y + v2_uv1 * baryDdx.z;
        uv1Ddy = v0_uv1 * baryDdy.x + v1_uv1 * baryDdy.y + v2_uv1 * baryDdy.z;
    }

    const float3 geomNormal = cross(wp1 - wp0, wp2 - wp0);
    const bool isFrontFace = (dot(geomNormal, worldPos - fc.cameraPos.xyz) <= 0.0f);

    float3 resolvedDiffuseBase = float3(0.0f, 0.0f, 0.0f);
    float3 resolvedF0 = float3(0.04f, 0.04f, 0.04f);
    float  resolvedF90 = 1.0f;
    float  resolvedRoughness = 0.5f;
    float3 resolvedShadedNormal = worldNormal;
    float3 resolvedEmissive = float3(0.0f, 0.0f, 0.0f);
    bool   isUnlit = false;

    for (;;) {
        const uint firstMat = WaveReadLaneFirst(matIdx);
        if (matIdx == firstMat) {
            const MaterialData mat = materials[firstMat];
            const bool isMatLit = (mat.flags & MATERIAL_FLAG_UNLIT) == 0u;
            isUnlit = !isMatLit;

            float4 baseSample = float4(1.0f, 1.0f, 1.0f, 1.0f);
            if ((mat.flags & MATERIAL_FLAG_HAS_ALBEDO_MAP) != 0u) {
                baseSample = SampleMaterialTextureScalar(
                    mat.albedoTexIdx, mat.albedoSamplerIdx,
                    uv0, uv0Ddx, uv0Ddy, uv1, uv1Ddx, uv1Ddy,
                    (mat.flags & MATERIAL_FLAG_ALBEDO_UV1) != 0u);
            }

            float3 emissiveSample = float3(1.0f, 1.0f, 1.0f);
            if ((mat.flags & MATERIAL_FLAG_HAS_EMISSIVE_MAP) != 0u) {
                emissiveSample = SampleMaterialTextureScalar(
                    mat.emissiveTexIdx, mat.emissiveSamplerIdx,
                    uv0, uv0Ddx, uv0Ddy, uv1, uv1Ddx, uv1Ddy,
                    (mat.flags & MATERIAL_FLAG_EMISSIVE_UV1) != 0u).rgb;
            }

            const float3 albedoRgb = mat.baseColorFactor.rgb * baseSample.rgb;
            if (!isMatLit) {
                const float3 unlitEmissive = mat.emissiveFactor * kGltfEmissiveLuminanceNits *
                    (((mat.flags & MATERIAL_FLAG_HAS_EMISSIVE_MAP) != 0u) ? emissiveSample : float3(1.0f, 1.0f, 1.0f));
                resolvedEmissive = albedoRgb * kGltfEmissiveLuminanceNits + unlitEmissive;
            } else {
                float2 normalSample = float2(0.5f, 0.5f);
                if ((mat.flags & MATERIAL_FLAG_HAS_NORMAL_MAP) != 0u) {
                    normalSample = SampleMaterialTextureScalar(
                        mat.normalTexIdx, mat.normalSamplerIdx,
                        uv0, uv0Ddx, uv0Ddy, uv1, uv1Ddx, uv1Ddy,
                        (mat.flags & MATERIAL_FLAG_NORMAL_UV1) != 0u).xy;
                }

                float4 roughMetalSample = float4(1.0f, 1.0f, 1.0f, 1.0f);
                if ((mat.flags & MATERIAL_FLAG_HAS_ROUGH_METAL) != 0u) {
                    roughMetalSample = SampleMaterialTextureScalar(
                        mat.roughnessMetalTexIdx, mat.roughnessMetalSamplerIdx,
                        uv0, uv0Ddx, uv0Ddy, uv1, uv1Ddx, uv1Ddy,
                        (mat.flags & MATERIAL_FLAG_ROUGH_METAL_UV1) != 0u);
                }

                float specWeightSample = 1.0f;
                if ((mat.flags & MATERIAL_FLAG_HAS_SPECULAR_MAP) != 0u) {
                    specWeightSample = SampleMaterialTextureScalar(
                        mat.specularTexIdx, mat.specularSamplerIdx,
                        uv0, uv0Ddx, uv0Ddy, uv1, uv1Ddx, uv1Ddy,
                        (mat.flags & MATERIAL_FLAG_SPECULAR_UV1) != 0u).a;
                }

                float3 specColorSample = float3(1.0f, 1.0f, 1.0f);
                if ((mat.flags & MATERIAL_FLAG_HAS_SPEC_COLOR_MAP) != 0u) {
                    specColorSample = SampleMaterialTextureScalar(
                        mat.specularColorTexIdx, mat.specularColorSamplerIdx,
                        uv0, uv0Ddx, uv0Ddy, uv1, uv1Ddx, uv1Ddy,
                        (mat.flags & MATERIAL_FLAG_SPEC_COLOR_UV1) != 0u).rgb;
                }

                float3 n = worldNormal;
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
                resolvedShadedNormal = n;

                float roughness = saturate(mat.roughnessFactor);
                float metallic = saturate(mat.metallicFactor);
                if ((mat.flags & MATERIAL_FLAG_HAS_ROUGH_METAL) != 0u) {
                    roughness *= roughMetalSample.g;
                    metallic *= roughMetalSample.b;
                }
                resolvedRoughness = max(roughness, 0.045f);

                float3 specColor = mat.specularColorAndFactor.rgb;
                if ((mat.flags & MATERIAL_FLAG_HAS_SPEC_COLOR_MAP) != 0u) {
                    specColor *= specColorSample;
                }
                float specWeight = saturate(mat.specularColorAndFactor.w);
                if ((mat.flags & MATERIAL_FLAG_HAS_SPECULAR_MAP) != 0u) {
                    specWeight *= specWeightSample;
                }

                const float3 dielectricF0 = min(mat.dielectricBaseF0 * specColor, 1.0f) * specWeight;
                resolvedF0 = lerp(dielectricF0, albedoRgb, metallic);
                resolvedF90 = lerp(specWeight, 1.0f, metallic);
                resolvedDiffuseBase = albedoRgb * (1.0f - metallic);

                float3 emissive = mat.emissiveFactor * kGltfEmissiveLuminanceNits;
                if ((mat.flags & MATERIAL_FLAG_HAS_EMISSIVE_MAP) != 0u) {
                    emissive *= emissiveSample;
                }
                resolvedEmissive = emissive;
            }
            break;
        }
    }

    if (isUnlit) {
        gbufA[px] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float3 unlitHdr = min(max(resolvedEmissive * scene.preExposure, 0.0f), kFp16SafeMax);
        hdrOut[px] = float4(unlitHdr, 1.0f);
        return;
    }

    float3 geoNormal = worldNormal;
    if (!isFrontFace) {
        resolvedShadedNormal = -resolvedShadedNormal;
        geoNormal = -geoNormal;
    }

    gbufA[px] = float4(saturate(resolvedDiffuseBase), resolvedRoughness);
    gbufB[px] = float4(saturate(resolvedF0), saturate(resolvedF90));
    gbufC[px] = uint2(PackOctNormal32(resolvedShadedNormal), PackOctNormal32(geoNormal));
    hdrOut[px] = float4(resolvedEmissive, 1.0f);
}
