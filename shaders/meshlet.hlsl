#include "atmosphere_common.hlsli"

struct Vertex {
    uint posXY;         // UNORM16 x, y in local AABB
    uint posZAndFlags;  // low 16 bits: UNORM16 z in local AABB
    uint packedNormal;  // octahedral SNORM16x2
    uint packedTangent; // octahedral 15-bit x, 15-bit y, bit 30 = tangent.w sign
    float2 uv0;         // full precision: tiled scene UVs exceed float16 exactness
    float2 uv1;         // full precision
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

static const uint INSTANCE_FLAG_FLIP_WINDING  = 1u << 0;
static const uint INSTANCE_FLAG_DOUBLE_SIDED  = 1u << 1;
static const uint INSTANCE_FLAG_UNIFORM_SCALE = 1u << 2;

// Keep in sync with ViewMode in src/ViewModes.hpp.
static const uint VIEW_MODE_LIT = 0u;
static const uint VIEW_MODE_MESHLET_COLORS = 1u;
static const uint VIEW_MODE_WORLD_NORMALS = 2u;
static const uint VIEW_MODE_UV0 = 3u;
static const uint VIEW_MODE_MATERIAL_ID = 4u;
static const uint VIEW_MODE_LIGHTING_ONLY = 5u;
static const uint VIEW_MODE_ALBEDO = 6u;
static const uint VIEW_MODE_DEPTH = 7u;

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

struct InstanceData {
    row_major float4x4 worldMatrix;
    row_major float4x4 normalMatrix;
    float3             posOffset;
    uint               materialIndex;
    float3             posScale;
    uint               flags;
};

struct MeshletInstance {
    uint meshletIndex;
    uint instanceIndex;
};

cbuffer RootConstants : register(b0) {
    uint  sceneCbvIndex;
    uint  verticesSrvIndex;
    uint  meshletsSrvIndex;
    uint  meshletBoundsSrvIndex;
    uint  meshletVerticesSrvIndex;
    uint  meshletTrianglesSrvIndex;
    uint  meshletCount;
    uint  viewMode;
    uint  materialsSrvIndex;
    uint  meshletOffset;
    uint  cullingEnabled;
    uint  instancesSrvIndex;
    uint  meshletInstancesSrvIndex;
    uint3 reserved1;
};

struct MeshPayload {
    uint meshletInstanceIndices[64];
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

struct MeshPrimitive {
    bool cull : SV_CullPrimitive;
};

groupshared MeshPayload s_payload;
groupshared uint s_waveCounts[16];
groupshared uint s_groupMask[2];
groupshared float4 s_clipPositions[64];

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

bool IsMeshletVisible(GpuMeshletBounds b, InstanceData inst, ConstantBuffer<SceneConstants> scene) {
    const float3 worldCenter = mul(float4(b.center, 1.0f), inst.worldMatrix).xyz;
        const float3 r0 = inst.worldMatrix[0].xyz;
        const float3 r1 = inst.worldMatrix[1].xyz;
        const float3 r2 = inst.worldMatrix[2].xyz;
        const float sxSq = dot(r0, r0);
        const float sySq = dot(r1, r1);
        const float szSq = dot(r2, r2);
        const float maxScaleSq = max(sxSq, max(sySq, szSq));
        const float shearEps = maxScaleSq * 1e-3f + 1e-6f;
        const bool isOrthogonal =
            abs(dot(r0, r1)) <= shearEps &&
            abs(dot(r0, r2)) <= shearEps &&
            abs(dot(r1, r2)) <= shearEps;
        const float boundScale = isOrthogonal ? sqrt(maxScaleSq) : sqrt(sxSq + sySq + szSq);
        const float worldRadius = b.radius * boundScale;

    [unroll]
    for (uint i = 0; i < 6; ++i) {
        const float4 plane = scene.frustumPlanes[i];
        if (dot(plane.xyz, worldCenter) + plane.w < -worldRadius) {
            return false;
        }
    }

    // Backface cone culling for single-sided, uniformly scaled (non-sheared) instances.
    if ((inst.flags & INSTANCE_FLAG_DOUBLE_SIDED) == 0u &&
        (inst.flags & INSTANCE_FLAG_UNIFORM_SCALE) != 0u &&
        b.coneCutoff < 1.0f) {
        const float3 worldApex = mul(float4(b.coneApex, 1.0f), inst.worldMatrix).xyz;
        const float3 worldAxisRaw = mul(float4(b.coneAxis, 0.0f), inst.normalMatrix).xyz;
        const float axisLenSq = dot(worldAxisRaw, worldAxisRaw);
        const float3 apexToCam = worldApex - scene.cameraPos.xyz;
        const float distSq = dot(apexToCam, apexToCam);
        if (axisLenSq > 1e-10f && distSq > 1e-10f) {
            const float3 worldAxis = worldAxisRaw * rsqrt(axisLenSq);
            const float3 viewDir = apexToCam * rsqrt(distSq);
            if (dot(viewDir, worldAxis) >= b.coneCutoff) {
                return false;
            }
        }
    }

    return true;
}

[numthreads(64, 1, 1)]
void ASMain(uint dtid : SV_DispatchThreadID, uint gtid : SV_GroupThreadID) {
    const uint drawIndex = meshletOffset + dtid;
    bool visible = false;
    if (dtid < meshletCount) {
        if (cullingEnabled != 0u) {
            ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[sceneCbvIndex];
            StructuredBuffer<MeshletInstance> meshletInstances = ResourceDescriptorHeap[meshletInstancesSrvIndex];
            StructuredBuffer<GpuMeshletBounds> boundsBuffer = ResourceDescriptorHeap[meshletBoundsSrvIndex];
            StructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];

            const MeshletInstance mi = meshletInstances[drawIndex];
            visible = IsMeshletVisible(boundsBuffer[mi.meshletIndex], instances[mi.instanceIndex], scene);
        } else {
            visible = true;
        }
    }

    uint visibleCount = 0u;
    const uint laneCount = WaveGetLaneCount();
    if (laneCount == 64u) {
        const uint laneOffset = WavePrefixCountBits(visible);
        visibleCount = WaveActiveCountBits(visible);
        if (visible) {
            s_payload.meshletInstanceIndices[laneOffset] = drawIndex;
        }
        GroupMemoryBarrierWithGroupSync();
    } else if (laneCount < 64u) {
        const uint waveIdx = gtid / laneCount;
        const uint waveCountInGroup = (64u + laneCount - 1u) / laneCount;
        const uint waveOffset = WavePrefixCountBits(visible);
        const uint waveCount = WaveActiveCountBits(visible);
        if (WaveIsFirstLane()) {
            s_waveCounts[waveIdx] = waveCount;
        }
        GroupMemoryBarrierWithGroupSync();

        uint groupOffset = 0u;
        for (uint w = 0u; w < waveIdx; ++w) {
            groupOffset += s_waveCounts[w];
        }
        if (visible) {
            s_payload.meshletInstanceIndices[groupOffset + waveOffset] = drawIndex;
        }
        for (uint w = 0u; w < waveCountInGroup; ++w) {
            visibleCount += s_waveCounts[w];
        }
        GroupMemoryBarrierWithGroupSync();
    } else {
        if (gtid < 2u) {
            s_groupMask[gtid] = 0u;
        }
        GroupMemoryBarrierWithGroupSync();

        if (visible) {
            InterlockedOr(s_groupMask[gtid >> 5u], 1u << (gtid & 31u));
        }
        GroupMemoryBarrierWithGroupSync();

        const uint loMask = s_groupMask[0];
        const uint hiMask = s_groupMask[1];
        visibleCount = countbits(loMask) + countbits(hiMask);
        if (visible) {
            const uint belowBitMask = (1u << (gtid & 31u)) - 1u;
            const uint laneOffset = (gtid < 32u)
                ? countbits(loMask & belowBitMask)
                : (countbits(loMask) + countbits(hiMask & belowBitMask));
            s_payload.meshletInstanceIndices[laneOffset] = drawIndex;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    DispatchMesh(visibleCount, 1, 1, s_payload);
}

[outputtopology("triangle")]
[numthreads(128, 1, 1)]
void MSMain(
    uint gid : SV_GroupID,
    uint gtid : SV_GroupThreadID,
    in payload MeshPayload payload,
    out vertices MeshVertex verts[64],
    out indices uint3 tris[124],
    out primitives MeshPrimitive prims[124])
{
    const uint drawIndex = payload.meshletInstanceIndices[gid];

    StructuredBuffer<MeshletInstance> meshletInstances = ResourceDescriptorHeap[meshletInstancesSrvIndex];
    StructuredBuffer<GpuMeshlet> meshlets = ResourceDescriptorHeap[meshletsSrvIndex];
    StructuredBuffer<InstanceData> instances = ResourceDescriptorHeap[instancesSrvIndex];

    const MeshletInstance mi = meshletInstances[drawIndex];
    const GpuMeshlet m = meshlets[mi.meshletIndex];
    const InstanceData inst = instances[mi.instanceIndex];

    SetMeshOutputCounts(m.vertexCount, m.triangleCount);

    if (gtid < m.vertexCount) {
        ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[sceneCbvIndex];
        StructuredBuffer<uint> meshletVertices = ResourceDescriptorHeap[meshletVerticesSrvIndex];
        StructuredBuffer<Vertex> vertices = ResourceDescriptorHeap[verticesSrvIndex];

        const uint vertexIndex = meshletVertices[m.vertexOffset + gtid];
        const Vertex v = vertices[vertexIndex];

        const float4x4 mvp = mul(inst.worldMatrix, scene.viewProj);
        const float3 localPos = UnpackPosition(v.posXY, v.posZAndFlags, inst.posOffset, inst.posScale);
        const float3 worldPos = mul(float4(localPos, 1.0f), inst.worldMatrix).xyz;
        const float4 clipPos = mul(float4(localPos, 1.0f), mvp);

        const float3 localNormal = UnpackNormal(v.packedNormal);
        const float3 worldNormalRaw = mul(float4(localNormal, 0.0f), inst.normalMatrix).xyz;
        const float worldNormalLenSq = dot(worldNormalRaw, worldNormalRaw);
        const float3 worldNormal = (worldNormalLenSq > 1e-12f)
            ? (worldNormalRaw * rsqrt(worldNormalLenSq))
            : float3(0.0f, 1.0f, 0.0f);

        const float4 localTangent = UnpackTangent(v.packedTangent);
        const float3 worldTanRaw = mul(float4(localTangent.xyz, 0.0f), inst.worldMatrix).xyz;
        const float worldTanLenSq = dot(worldTanRaw, worldTanRaw);
        const float3 worldTan = (worldTanLenSq > 1e-12f)
            ? (worldTanRaw * rsqrt(worldTanLenSq))
            : float3(1.0f, 0.0f, 0.0f);

        s_clipPositions[gtid] = clipPos;
        verts[gtid].position = clipPos;
        verts[gtid].normal = worldNormal;
        verts[gtid].uv = v.uv0;
        verts[gtid].uv1 = v.uv1;
        verts[gtid].worldPos = worldPos;
        const float tangentSign = ((inst.flags & INSTANCE_FLAG_FLIP_WINDING) != 0u) ? -localTangent.w : localTangent.w;
        verts[gtid].tangent = float4(worldTan, tangentSign);
        // Color by the unique meshlet so instances of the same meshlet share
        // a color (drawIndex is the instance-meshlet index).
        verts[gtid].meshletIndex = mi.meshletIndex;
        verts[gtid].materialIndex = inst.materialIndex;
    }

    GroupMemoryBarrierWithGroupSync();

    if (gtid < m.triangleCount) {
        StructuredBuffer<uint> meshletTriangles = ResourceDescriptorHeap[meshletTrianglesSrvIndex];
        const uint packed = meshletTriangles[m.triangleOffset + gtid];
        uint i0 = packed & 0xFFu;
        uint i1 = (packed >> 8) & 0xFFu;
        uint i2 = (packed >> 16) & 0xFFu;
        if ((inst.flags & INSTANCE_FLAG_FLIP_WINDING) != 0u) {
            const uint tmp = i1;
            i1 = i2;
            i2 = tmp;
        }
        tris[gtid] = uint3(i0, i1, i2);

        bool cullPrim = false;
        if ((inst.flags & INSTANCE_FLAG_DOUBLE_SIDED) == 0u) {
            const float4 p0 = s_clipPositions[i0];
            const float4 p1 = s_clipPositions[i1];
            const float4 p2 = s_clipPositions[i2];
            if (p0.w > 1e-6f && p1.w > 1e-6f && p2.w > 1e-6f) {
                const float2 ndc0 = p0.xy / p0.w;
                const float2 ndc1 = p1.xy / p1.w;
                const float2 ndc2 = p2.xy / p2.w;
                const float2 e1 = ndc1 - ndc0;
                const float2 e2 = ndc2 - ndc0;
                // D3D12 clockwise front-face in Y-up NDC has negative 2D cross product.
                cullPrim = ((e1.x * e2.y - e1.y * e2.x) >= 0.0f);
            }
        }
        prims[gtid].cull = cullPrim;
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

float4 SampleMaterialTextureUniform(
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
    Texture2D<float4> tex = ResourceDescriptorHeap[texIdx];
    SamplerState samp = SamplerDescriptorHeap[samplerIdx];
    const float2 uv = useUv1 ? uv1 : uv0;
    const float2 gradX = useUv1 ? uv1Ddx : uv0Ddx;
    const float2 gradY = useUv1 ? uv1Ddy : uv0Ddy;
    return tex.SampleGrad(samp, uv, gradX, gradY);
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
    return f0 + (f90 - f0) * pow(saturate(1.0f - cosTheta), 5.0f);
}

float4 PSMain(MeshVertex input, bool isFrontFace : SV_IsFrontFace) : SV_Target0 {
    // Evaluate UV gradients uniformly across the 2x2 quad before helper-lane branching and scalarization.
    const float2 uv0Ddx = ddx(input.uv);
    const float2 uv0Ddy = ddy(input.uv);
    const float2 uv1Ddx = ddx(input.uv1);
    const float2 uv1Ddy = ddy(input.uv1);

    if (IsHelperLane()) {
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    StructuredBuffer<MaterialData> materials = ResourceDescriptorHeap[materialsSrvIndex];

    // Pass 1: wave-scalarize MaterialData + albedo fetch so ALPHA_MASK rejection happens before secondary fetches.
    MaterialData mat = (MaterialData)0;
    float4 albedo = float4(1.0f, 1.0f, 1.0f, 1.0f);

    for (;;) {
        const uint laneMat = WaveReadLaneFirst(input.materialIndex);
        if (input.materialIndex == laneMat) {
            mat = materials[laneMat];
            albedo = mat.baseColorFactor;
            if ((mat.flags & MATERIAL_FLAG_HAS_ALBEDO_MAP) != 0u) {
                albedo *= SampleMaterialTextureUniform(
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
            break;
        }
    }

    bool alphaRejected = false;
#ifdef ALPHA_MASK
    alphaRejected = (albedo.a < mat.alphaCutoff);
#endif

    float2 normalSampleXY = float2(0.5f, 0.5f);
    float3 emissiveSample = float3(1.0f, 1.0f, 1.0f);
    float4 roughMetalSample = float4(1.0f, 1.0f, 1.0f, 1.0f);
    float3 specColorSample = float3(1.0f, 1.0f, 1.0f);
    float specWeightSample = 1.0f;

    // Pass 2: wave-scalarize only the secondary textures actually required by surviving pixels.
    if (!alphaRejected) {
        const bool isLitMode = (viewMode == VIEW_MODE_LIT);
        const bool isLightingOnly = (viewMode == VIEW_MODE_LIGHTING_ONLY);
        const bool isMeshletColors = (viewMode == VIEW_MODE_MESHLET_COLORS);
        const bool isWorldNormals = (viewMode == VIEW_MODE_WORLD_NORMALS);
        const bool materialIsLit = (mat.flags & MATERIAL_FLAG_UNLIT) == 0u;

        uint neededFlags = 0u;
        if (isLitMode) {
            neededFlags = MATERIAL_FLAG_HAS_EMISSIVE_MAP;
            if (materialIsLit) {
                neededFlags |= MATERIAL_FLAG_HAS_NORMAL_MAP |
                    MATERIAL_FLAG_HAS_ROUGH_METAL |
                    MATERIAL_FLAG_HAS_SPEC_COLOR_MAP |
                    MATERIAL_FLAG_HAS_SPECULAR_MAP;
            }
        } else if (isLightingOnly || isMeshletColors || isWorldNormals) {
            neededFlags = MATERIAL_FLAG_HAS_NORMAL_MAP;
        }

        if (WaveActiveAnyTrue((mat.flags & neededFlags) != 0u)) {
            for (;;) {
                const uint laneMat = WaveReadLaneFirst(input.materialIndex);
                if (input.materialIndex == laneMat) {
                    const MaterialData scalarMat = materials[laneMat];
                    if (!isLitMode) {
                        if ((scalarMat.flags & MATERIAL_FLAG_HAS_NORMAL_MAP) != 0u) {
                            normalSampleXY = SampleMaterialTextureUniform(
                                scalarMat.normalTexIdx,
                                scalarMat.normalSamplerIdx,
                                input.uv,
                                input.uv1,
                                uv0Ddx,
                                uv0Ddy,
                                uv1Ddx,
                                uv1Ddy,
                                (scalarMat.flags & MATERIAL_FLAG_NORMAL_UV1) != 0u).xy;
                        }
                    } else {
                        if ((scalarMat.flags & MATERIAL_FLAG_HAS_EMISSIVE_MAP) != 0u) {
                            emissiveSample = SampleMaterialTextureUniform(
                                scalarMat.emissiveTexIdx,
                                scalarMat.emissiveSamplerIdx,
                                input.uv,
                                input.uv1,
                                uv0Ddx,
                                uv0Ddy,
                                uv1Ddx,
                                uv1Ddy,
                                (scalarMat.flags & MATERIAL_FLAG_EMISSIVE_UV1) != 0u).rgb;
                        }
                        if ((scalarMat.flags & MATERIAL_FLAG_UNLIT) == 0u) {
                            if ((scalarMat.flags & MATERIAL_FLAG_HAS_NORMAL_MAP) != 0u) {
                                normalSampleXY = SampleMaterialTextureUniform(
                                    scalarMat.normalTexIdx,
                                    scalarMat.normalSamplerIdx,
                                    input.uv,
                                    input.uv1,
                                    uv0Ddx,
                                    uv0Ddy,
                                    uv1Ddx,
                                    uv1Ddy,
                                    (scalarMat.flags & MATERIAL_FLAG_NORMAL_UV1) != 0u).xy;
                            }
                            if ((scalarMat.flags & MATERIAL_FLAG_HAS_ROUGH_METAL) != 0u) {
                                roughMetalSample = SampleMaterialTextureUniform(
                                    scalarMat.roughnessMetalTexIdx,
                                    scalarMat.roughnessMetalSamplerIdx,
                                    input.uv,
                                    input.uv1,
                                    uv0Ddx,
                                    uv0Ddy,
                                    uv1Ddx,
                                    uv1Ddy,
                                    (scalarMat.flags & MATERIAL_FLAG_ROUGH_METAL_UV1) != 0u);
                            }
                            if ((scalarMat.flags & MATERIAL_FLAG_HAS_SPEC_COLOR_MAP) != 0u) {
                                specColorSample = SampleMaterialTextureUniform(
                                    scalarMat.specularColorTexIdx,
                                    scalarMat.specularColorSamplerIdx,
                                    input.uv,
                                    input.uv1,
                                    uv0Ddx,
                                    uv0Ddy,
                                    uv1Ddx,
                                    uv1Ddy,
                                    (scalarMat.flags & MATERIAL_FLAG_SPEC_COLOR_UV1) != 0u).rgb;
                            }
                            if ((scalarMat.flags & MATERIAL_FLAG_HAS_SPECULAR_MAP) != 0u) {
                                specWeightSample = SampleMaterialTextureUniform(
                                    scalarMat.specularTexIdx,
                                    scalarMat.specularSamplerIdx,
                                    input.uv,
                                    input.uv1,
                                    uv0Ddx,
                                    uv0Ddy,
                                    uv1Ddx,
                                    uv1Ddy,
                                    (scalarMat.flags & MATERIAL_FLAG_SPECULAR_UV1) != 0u).a;
                            }
                        }
                    }
                    break;
                }
            }
        }
    }

#ifdef ALPHA_MASK
    if (alphaRejected) {
        discard;
    }
#endif

#ifdef ALPHA_BLEND
    const float outAlpha = albedo.a;
#else
    const float outAlpha = 1.0f;
#endif

    ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[sceneCbvIndex];

    if (viewMode == VIEW_MODE_DEPTH) {
        const float depth = saturate(input.position.z);
        return float4(depth, depth, depth, outAlpha);
    }
    if (viewMode == VIEW_MODE_UV0) {
        const float2 checkerCell = floor(input.uv * 8.0f);
        const float checker = frac((checkerCell.x + checkerCell.y) * 0.5f) * 2.0f;
        const float3 checkerColor = lerp(float3(0.12f, 0.12f, 0.12f), float3(0.85f, 0.85f, 0.85f), checker);
        return float4(checkerColor, outAlpha);
    }
    if (viewMode == VIEW_MODE_MATERIAL_ID) {
        return float4(HashMeshletColor(input.materialIndex), outAlpha);
    }
    if (viewMode == VIEW_MODE_ALBEDO) {
        return float4(albedo.rgb, outAlpha);
    }

    if (viewMode == VIEW_MODE_LIT && (mat.flags & MATERIAL_FLAG_UNLIT) != 0u) {
        float3 unlitEmissive = mat.emissiveFactor;
        if ((mat.flags & MATERIAL_FLAG_HAS_EMISSIVE_MAP) != 0u) {
            unlitEmissive *= emissiveSample;
        }
        const float3 unlitRadiance = albedo.rgb * 25000.0f + unlitEmissive * kGltfEmissiveLuminanceNits;
        return float4(min(max(unlitRadiance, 0.0f) * scene.preExposure, kFp16SafeMax), outAlpha);
    }

    float3 n = (dot(input.normal, input.normal) > 1e-12f)
        ? normalize(input.normal)
        : float3(0.0f, 1.0f, 0.0f);

    if ((mat.flags & MATERIAL_FLAG_HAS_NORMAL_MAP) != 0u) {
        float2 rawXY = normalSampleXY;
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

    if (viewMode == VIEW_MODE_WORLD_NORMALS) {
        return float4(n * 0.5f + 0.5f, outAlpha);
    }

    const float3 lightDir = normalize(scene.sun.sunDirection);
    const float ndotl = saturate(dot(n, lightDir));

    if (viewMode == VIEW_MODE_MESHLET_COLORS) {
        return float4(HashMeshletColor(input.meshletIndex) * (0.35f + 0.65f * ndotl), outAlpha);
    }

    const bool lightingOnly = (viewMode == VIEW_MODE_LIGHTING_ONLY);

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

    const float3 toCam = scene.cameraPos.xyz - input.worldPos;
    const float toCamLenSq = dot(toCam, toCam);
    const float3 viewDir = (toCamLenSq > 1e-12f) ? (toCam * rsqrt(toCamLenSq)) : float3(0.0f, 0.0f, -1.0f);
    const float ndotv = max(dot(n, viewDir), 1e-4f);
    const float2 dfg = EnvBRDFApprox(roughness, ndotv);

    // Wave-uniform sun transmittance (frame-constant inputs).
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
    sunTransmittance = WaveReadLaneFirst(sunTransmittance);

    float3 directLight = float3(0.0f, 0.0f, 0.0f);
    if (ndotl > 0.0f) {
        // Closest representative point on the physical sun disc to reflection vector R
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

        // Energy-Preserving Oren-Nayar (EON) rough diffuse using center sunDirection
        const float3 kD = saturate(1.0f - F);
        const float3 diffuse = kD * EvaluateEonDiffuse(diffuseBase, roughness, ndotv, ndotl, dot(lightDir, viewDir));

        const float3 sunIlluminance = scene.sun.sunIlluminanceLux * scene.sun.sunColor * sunTransmittance;
        directLight = (diffuse + specular) * sunIlluminance * ndotl;
    }

    // Physical sky/ground hemisphere ambient scaled with sun elevation (nits)
    const float sunHeightFactor = saturate(lightDir.y * 2.0f + 0.12f);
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
    return float4(min(max(litColor, 0.0f), kFp16SafeMax), outAlpha);
}
