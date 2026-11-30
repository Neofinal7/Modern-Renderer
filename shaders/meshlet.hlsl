struct Vertex {
    float3 position;
    float3 normal;
};

struct GpuMeshlet {
    uint vertexOffset;
    uint triangleOffset;
    uint vertexCount;
    uint triangleCount;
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
    uint sceneCbvIndex;
    uint verticesSrvIndex;
    uint meshletsSrvIndex;
    uint meshletBoundsSrvIndex;
    uint meshletVerticesSrvIndex;
    uint meshletTrianglesSrvIndex;
    uint meshletCount;
    uint shadingMode;
    uint4 reserved0;
    uint4 reserved1;
};

struct MeshPayload {
    uint meshletIndices[32];
};

struct MeshVertex {
    float4 position     : SV_Position;
    float3 normal       : NORMAL0;
    nointerpolation uint meshletIndex : COLOR0;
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

    bool visible = false;
    if (dtid < meshletCount) {
        ConstantBuffer<SceneConstants> scene = ResourceDescriptorHeap[sceneCbvIndex];
        StructuredBuffer<GpuMeshletBounds> boundsBuffer = ResourceDescriptorHeap[meshletBoundsSrvIndex];
        visible = IsMeshletVisible(boundsBuffer[dtid], scene);
    }

    if (visible) {
        InterlockedOr(s_visibleMask, 1u << gtid);
    }
    GroupMemoryBarrierWithGroupSync();

    const uint mask = s_visibleMask;
    if (visible) {
        const uint belowMask = (1u << gtid) - 1u;
        const uint laneOffset = countbits(mask & belowMask);
        s_payload.meshletIndices[laneOffset] = dtid;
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
        verts[gtid].meshletIndex = meshletIndex;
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

float4 PSMain(MeshVertex input) : SV_Target0 {
    const float3 n = (dot(input.normal, input.normal) > 1e-12f)
        ? normalize(input.normal)
        : float3(0.0f, 1.0f, 0.0f);
    const float3 lightDir = normalize(float3(0.45f, 0.80f, -0.40f));
    const float ndotl = saturate(dot(n, lightDir)) * 0.65f + 0.35f;

    if (shadingMode == 1u) {
        return float4(HashMeshletColor(input.meshletIndex) * ndotl, 1.0f);
    }

    const float3 normalColor = n * 0.5f + 0.5f;
    return float4(normalColor * ndotl, 1.0f);
}
