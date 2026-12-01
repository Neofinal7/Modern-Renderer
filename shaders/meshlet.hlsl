struct Vertex {
    float3 position;
    float3 normal;
    float2 uv;
    float4 tangent;
    float2 uv1;
};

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

struct GpuMeshlet {
    uint vertexOffset;
    uint triangleOffset;
    uint vertexCount;
    uint triangleCount;
    uint materialIndex;
};

struct GpuMeshletBounds {
    float3 center;
    float  radius;
    float3 coneApex;
    float  coneCutoff;
    float3 coneAxis;
    float  pad;
};

struct SceneConstants {
    row_major float4x4 viewProj;
    float4             cameraPos;
    float4             frustumPlanes[6];
};

cbuffer RootConstants : register(b0) {
    uint  sceneCbvIndex;
    uint  verticesSrvIndex;
    uint  meshletsSrvIndex;
    uint  meshletBoundsSrvIndex;
    uint  meshletVerticesSrvIndex;
    uint  meshletTrianglesSrvIndex;
    uint  meshletCount;
    uint  shadingMode;
    uint  materialsSrvIndex;
    uint  meshletOffset;
    uint  cullingEnabled;
    uint  reserved0;
    uint4 reserved1;
};

struct MeshPayload {
    uint meshletIndices[32];
};

struct MeshVertex {
    float4 position     : SV_Position;
    float3 normal       : NORMAL0;
    float2 uv           : TEXCOORD0;
    float2 uv1          : TEXCOORD1;
    float3 worldPos     : TEXCOORD2;
    float4 tangent      : TANGENT0;
    nointerpolation uint meshletIndex  : COLOR0;
    nointerpolation uint materialIndex : COLOR1;
};

groupshared MeshPayload s_payload;
groupshared uint s_visibleMask;

bool IsMeshletVisible(GpuMeshletBounds b, ConstantBuffer<SceneConstants> scene) {
    [unroll]
    for (uint i = 0; i < 6; ++i) {
        float4 plane = scene.frustumPlanes[i];
        if (dot(plane.xyz, b.center) + plane.w < -b.radius) {
            return false;
        }
    }

    // Backface cone culling (perspective formula matching meshopt_computeMeshletBounds).
    if (b.coneCutoff < 1.0f) {
        float3 apexToCam = b.coneApex - scene.cameraPos.xyz;
        float distSq = dot(apexToCam, apexToCam);
        if (distSq > 1e-10f) {
            float3 viewDir = apexToCam * rsqrt(distSq);
            if (dot(viewDir, b.coneAxis) >= b.coneCutoff) {
                return false;
            }
        }
    }

    return true;
}

[numthreads(32, 1, 1)]
void ASMain(uint dtid : SV_DispatchThreadID, uint gtid : SV_GroupThreadID) {
    if (gtid == 0u) {
        s_visibleMask = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint meshletIndex = meshletOffset + dtid;
    bool visible = false;
    if (dtid < meshletCount) {
        if (cullingEnabled != 0u) {
            ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[sceneCbvIndex];
            StructuredBuffer<GpuMeshletBounds> boundsBuffer = ResourceDescriptorHeap[meshletBoundsSrvIndex];
            visible = IsMeshletVisible(boundsBuffer[meshletIndex], scene);
        } else {
            visible = true;
        }
    }

    if (visible) {
        InterlockedOr(s_visibleMask, 1u << gtid);
    }
    GroupMemoryBarrierWithGroupSync();

    const uint mask = s_visibleMask;
    if (visible) {
        const uint belowMask = (1u << gtid) - 1u;
        const uint laneOffset = countbits(mask & belowMask);
        s_payload.meshletIndices[laneOffset] = meshletIndex;
    }

    const uint visibleCount = countbits(mask);
    GroupMemoryBarrierWithGroupSync();
    DispatchMesh(visibleCount, 1, 1, s_payload);
}

[outputtopology("triangle")]
[numthreads(128, 1, 1)]
void MSMain(
    uint gid : SV_GroupID,
    uint gtid : SV_GroupThreadID,
    in payload MeshPayload payload,
    out vertices MeshVertex verts[64],
    out indices uint3 tris[124])
{
    const uint meshletIndex = payload.meshletIndices[gid];

    StructuredBuffer<GpuMeshlet> meshlets = ResourceDescriptorHeap[meshletsSrvIndex];
    const GpuMeshlet m = meshlets[meshletIndex];

    SetMeshOutputCounts(m.vertexCount, m.triangleCount);

    if (gtid < m.vertexCount) {
        ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[sceneCbvIndex];
        StructuredBuffer<uint> meshletVertices = ResourceDescriptorHeap[meshletVerticesSrvIndex];
        StructuredBuffer<Vertex> vertices = ResourceDescriptorHeap[verticesSrvIndex];

        const uint vertexIndex = meshletVertices[m.vertexOffset + gtid];
        const Vertex v = vertices[vertexIndex];

        verts[gtid].position = mul(float4(v.position, 1.0f), scene.viewProj);
        verts[gtid].normal = v.normal;
        verts[gtid].uv = v.uv;
        verts[gtid].uv1 = v.uv1;
        verts[gtid].worldPos = v.position;
        verts[gtid].tangent = v.tangent;
        verts[gtid].meshletIndex = meshletIndex;
        verts[gtid].materialIndex = m.materialIndex;
    }

    if (gtid < m.triangleCount) {
        StructuredBuffer<uint> meshletTriangles = ResourceDescriptorHeap[meshletTrianglesSrvIndex];
        const uint packed = meshletTriangles[m.triangleOffset + gtid];
        tris[gtid] = uint3(packed & 0xFFu, (packed >> 8) & 0xFFu, (packed >> 16) & 0xFFu);
    }
}

float3 HashMeshletColor(uint idx) {
    uint x = idx * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return float3(
        float((x >> 0u) & 0xFFu) / 255.0f,
        float((x >> 8u) & 0xFFu) / 255.0f,
        float((x >> 16u) & 0xFFu) / 255.0f
    ) * 0.75f + 0.25f;
}

float4 SampleMaterialTexture(
    uint texIdx,
    uint samplerIdx,
    float2 uv0,
    float2 uv1,
    float2 uv0Ddx,
    float2 uv0Ddy,
    float2 uv1Ddx,
    float2 uv1Ddy,
    bool useUv1)
{
    Texture2D<float4> tex = ResourceDescriptorHeap[NonUniformResourceIndex(texIdx)];
    SamplerState samp = SamplerDescriptorHeap[NonUniformResourceIndex(samplerIdx)];
    const float2 uv = useUv1 ? uv1 : uv0;
    const float2 gradX = useUv1 ? uv1Ddx : uv0Ddx;
    const float2 gradY = useUv1 ? uv1Ddy : uv0Ddy;
    return tex.SampleGrad(samp, uv, gradX, gradY);
}

float DistributionGGX(float ndoth, float roughness) {
    const float a = roughness * roughness;
    const float a2 = a * a;
    const float denom = (ndoth * ndoth) * (a2 - 1.0f) + 1.0f;
    return a2 / max(3.14159265f * denom * denom, 1e-6f);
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
    return f0 + (f90 - f0) * pow(saturate(1.0f - cosTheta), 5.0f);
}

float4 PSMain(MeshVertex input, bool isFrontFace : SV_IsFrontFace) : SV_Target0 {
    // Evaluate UV gradients uniformly across the 2x2 quad before per-material branches.
    const float2 uv0Ddx = ddx(input.uv);
    const float2 uv0Ddy = ddy(input.uv);
    const float2 uv1Ddx = ddx(input.uv1);
    const float2 uv1Ddy = ddy(input.uv1);

    StructuredBuffer<MaterialData> materials = ResourceDescriptorHeap[materialsSrvIndex];
    const MaterialData mat = materials[NonUniformResourceIndex(input.materialIndex)];

    float4 albedo = mat.baseColorFactor;
    if ((mat.flags & MATERIAL_FLAG_HAS_ALBEDO_MAP) != 0u) {
        albedo *= SampleMaterialTexture(
            mat.albedoTexIdx,
            mat.albedoSamplerIdx,
            input.uv,
            input.uv1,
            uv0Ddx,
            uv0Ddy,
            uv1Ddx,
            uv1Ddy,
            (mat.flags & MATERIAL_FLAG_ALBEDO_UV1) != 0u);
    }

#ifdef ALPHA_MASK
    clip(albedo.a - mat.alphaCutoff);
#endif

#ifdef ALPHA_BLEND
    const float outAlpha = albedo.a;
#else
    const float outAlpha = 1.0f;
#endif

    float3 n = (dot(input.normal, input.normal) > 1e-12f)
        ? normalize(input.normal)
        : float3(0.0f, 1.0f, 0.0f);

    if ((mat.flags & MATERIAL_FLAG_HAS_NORMAL_MAP) != 0u) {
        float2 rawXY = SampleMaterialTexture(
            mat.normalTexIdx,
            mat.normalSamplerIdx,
            input.uv,
            input.uv1,
            uv0Ddx,
            uv0Ddy,
            uv1Ddx,
            uv1Ddy,
            (mat.flags & MATERIAL_FLAG_NORMAL_UV1) != 0u).xy;
        if ((mat.flags & MATERIAL_FLAG_NORMAL_SNORM) == 0u) {
            rawXY = rawXY * 2.0f - 1.0f;
        }
        const float tsZ = sqrt(saturate(1.0f - dot(rawXY, rawXY)));
        float3 tsNormal = float3(rawXY * mat.normalScale, tsZ);
        const float tsLenSq = dot(tsNormal, tsNormal);
        tsNormal = (tsLenSq > 1e-12f) ? (tsNormal * rsqrt(tsLenSq)) : float3(0.0f, 0.0f, 1.0f);

        float3 t = input.tangent.xyz - n * dot(n, input.tangent.xyz);
        const float tLenSq = dot(t, t);
        if (tLenSq > 1e-10f) {
            t *= rsqrt(tLenSq);
            const float3 b = cross(n, t) * input.tangent.w;
            n = normalize(t * tsNormal.x + b * tsNormal.y + n * tsNormal.z);
        }
    }

    if (!isFrontFace) {
        n = -n;
    }

    const float3 lightDir = normalize(float3(0.45f, 0.80f, -0.40f));
    const float ndotl = saturate(dot(n, lightDir));

    if (shadingMode == 1u) {
        return float4(HashMeshletColor(input.meshletIndex) * (0.35f + 0.65f * ndotl), outAlpha);
    }

    float3 emissive = mat.emissiveFactor;
    if ((mat.flags & MATERIAL_FLAG_HAS_EMISSIVE_MAP) != 0u) {
        emissive *= SampleMaterialTexture(
            mat.emissiveTexIdx,
            mat.emissiveSamplerIdx,
            input.uv,
            input.uv1,
            uv0Ddx,
            uv0Ddy,
            uv1Ddx,
            uv1Ddy,
            (mat.flags & MATERIAL_FLAG_EMISSIVE_UV1) != 0u).rgb;
    }

    if ((mat.flags & MATERIAL_FLAG_UNLIT) != 0u) {
        return float4(albedo.rgb + emissive, outAlpha);
    }

    float roughness = saturate(mat.roughnessFactor);
    float metallic = saturate(mat.metallicFactor);
    if ((mat.flags & MATERIAL_FLAG_HAS_ROUGH_METAL) != 0u) {
        const float4 rm = SampleMaterialTexture(
            mat.roughnessMetalTexIdx,
            mat.roughnessMetalSamplerIdx,
            input.uv,
            input.uv1,
            uv0Ddx,
            uv0Ddy,
            uv1Ddx,
            uv1Ddy,
            (mat.flags & MATERIAL_FLAG_ROUGH_METAL_UV1) != 0u);
        roughness *= rm.g;
        metallic *= rm.b;
    }
    roughness = max(roughness, 0.045f);

    float3 specColor = mat.specularColorAndFactor.rgb;
    if ((mat.flags & MATERIAL_FLAG_HAS_SPEC_COLOR_MAP) != 0u) {
        specColor *= SampleMaterialTexture(
            mat.specularColorTexIdx,
            mat.specularColorSamplerIdx,
            input.uv,
            input.uv1,
            uv0Ddx,
            uv0Ddy,
            uv1Ddx,
            uv1Ddy,
            (mat.flags & MATERIAL_FLAG_SPEC_COLOR_UV1) != 0u).rgb;
    }
    float specWeight = saturate(mat.specularColorAndFactor.w);
    if ((mat.flags & MATERIAL_FLAG_HAS_SPECULAR_MAP) != 0u) {
        specWeight *= SampleMaterialTexture(
            mat.specularTexIdx,
            mat.specularSamplerIdx,
            input.uv,
            input.uv1,
            uv0Ddx,
            uv0Ddy,
            uv1Ddx,
            uv1Ddy,
            (mat.flags & MATERIAL_FLAG_SPECULAR_UV1) != 0u).a;
    }

    const float3 dielectricF0 = min(mat.dielectricBaseF0 * specColor, 1.0f) * specWeight;
    const float3 f0 = lerp(dielectricF0, albedo.rgb, metallic);
    const float f90 = lerp(specWeight, 1.0f, metallic);
    const float maxDielectricF0 = max(dielectricF0.r, max(dielectricF0.g, dielectricF0.b));
    const float3 diffuseAlbedo = albedo.rgb * (1.0f - metallic) * (1.0f - maxDielectricF0);

    ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[sceneCbvIndex];
    const float3 toCam = scene.cameraPos.xyz - input.worldPos;
    const float toCamLenSq = dot(toCam, toCam);
    const float3 viewDir = (toCamLenSq > 1e-12f) ? (toCam * rsqrt(toCamLenSq)) : float3(0.0f, 0.0f, -1.0f);
    const float3 halfVec = normalize(viewDir + lightDir);

    const float ndotv = max(dot(n, viewDir), 1e-4f);
    const float ndoth = saturate(dot(n, halfVec));
    const float hdotv = saturate(dot(halfVec, viewDir));

    const float alpha = roughness * roughness;
    const float3 F = FresnelSchlick(hdotv, f0, f90);
    const float NDF = DistributionGGX(ndoth, roughness);
    const float V = V_SmithGGXCorrelated(ndotv, ndotl, alpha);
    const float2 dfg = EnvBRDFApprox(roughness, ndotv);
    const float singleScatterEnergy = max(dfg.x + dfg.y, 1e-4f);
    const float3 energyCompensation = 1.0f + f0 * (1.0f / singleScatterEnergy - 1.0f);
    const float3 specular = (NDF * V * F) * energyCompensation;

    const float3 kD = saturate(1.0f - F);
    const float3 diffuse = kD * diffuseAlbedo / 3.14159265f;

    const float3 sunRadiance = float3(1.0f, 0.96f, 0.90f) * 2.2f;
    const float3 directLight = (diffuse + specular) * sunRadiance * ndotl;

    const float3 ambientEnv = lerp(float3(0.16f, 0.18f, 0.22f), float3(0.30f, 0.34f, 0.40f), n.y * 0.5f + 0.5f);
    const float3 FssEss = f0 * dfg.x + f90 * dfg.y;
    const float Ems = saturate(1.0f - (dfg.x + dfg.y));
    const float3 Favg = f0 + (f90 - f0) / 21.0f;
    const float3 FmsEms = FssEss * Favg / max(1.0f - Favg * Ems, 1e-4f) * Ems;
    const float3 kS_env = FssEss + FmsEms;
    const float3 kD_env = saturate(1.0f - kS_env);
    const float3 ambient = (kD_env * diffuseAlbedo + kS_env) * ambientEnv;

    const float3 litColor = directLight + ambient + emissive;
    return float4(litColor, outAlpha);
}
