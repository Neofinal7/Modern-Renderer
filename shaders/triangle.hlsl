struct Vertex {
    float3 position;
    float3 color;
};

struct MeshVertex {
    float4 position : SV_Position;
    float3 color    : COLOR0;
};

cbuffer DrawConstants : register(b0) {
    uint vertexBufferIndex;
};

[outputtopology("triangle")]
[numthreads(3, 1, 1)]
void MSMain(
    uint gtid : SV_GroupThreadID,
    out vertices MeshVertex verts[3],
    out indices uint3 tris[1])
{
    SetMeshOutputCounts(3, 1);

    StructuredBuffer<Vertex> vertices = ResourceDescriptorHeap[vertexBufferIndex];
    const Vertex v = vertices[gtid];

    verts[gtid].position = float4(v.position, 1.0f);
    verts[gtid].color    = v.color;

    if (gtid == 0) {
        tris[0] = uint3(0, 1, 2);
    }
}

float4 PSMain(MeshVertex input) : SV_Target0 {
    return float4(input.color, 1.0f);
}
