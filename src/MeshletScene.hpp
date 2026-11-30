#pragma once

#include <DirectXMath.h>
#include <D3D12MemAlloc.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <cstdint>
#include <filesystem>
#include <vector>

class Dx12Context;

struct MeshletVertex {
    DirectX::XMFLOAT3 position;
    DirectX::XMFLOAT3 normal;
};
static_assert(sizeof(MeshletVertex) == 24, "MeshletVertex must stay tightly packed (6 floats).");

struct GpuMeshlet {
    uint32_t vertexOffset;
    uint32_t triangleOffset;
    uint32_t vertexCount;
    uint32_t triangleCount;
};
static_assert(sizeof(GpuMeshlet) == 16, "GpuMeshlet must be 16 bytes.");

struct GpuMeshletBounds {
    DirectX::XMFLOAT3 center;
    float radius;
    DirectX::XMFLOAT3 coneApex;
    float coneCutoff;
    DirectX::XMFLOAT3 coneAxis;
    float pad;
};
static_assert(sizeof(GpuMeshletBounds) == 48, "GpuMeshletBounds must be 48 bytes.");

struct MeshletRootConstants {
    uint32_t sceneCbvIndex;
    uint32_t verticesSrvIndex;
    uint32_t meshletsSrvIndex;
    uint32_t meshletBoundsSrvIndex;
    uint32_t meshletVerticesSrvIndex;
    uint32_t meshletTrianglesSrvIndex;
    uint32_t meshletCount;
    uint32_t shadingMode;
    uint32_t reserved[8];
};
static_assert(sizeof(MeshletRootConstants) == 16 * sizeof(uint32_t), "Root constants must match 16 DWORDs.");

class MeshletScene final {
public:
    static constexpr size_t kMaxMeshletVertices = 64;
    static constexpr size_t kMaxMeshletTriangles = 124;

    MeshletScene() = default;
    ~MeshletScene();

    MeshletScene(const MeshletScene&) = delete;
    MeshletScene& operator=(const MeshletScene&) = delete;
    MeshletScene(MeshletScene&&) = delete;
    MeshletScene& operator=(MeshletScene&&) = delete;

    [[nodiscard]] bool Initialize(Dx12Context& dx12, const std::filesystem::path& scenePath = {});
    void Shutdown(Dx12Context& dx12);

    void Render(
        ID3D12GraphicsCommandList10* commandList,
        uint32_t sceneCbvIndex,
        uint32_t shadingMode = 0) const;

    [[nodiscard]] DirectX::XMFLOAT3 GetBoundsCenter() const noexcept { return m_boundsCenter; }
    [[nodiscard]] float GetBoundsRadius() const noexcept { return m_boundsRadius; }
    [[nodiscard]] uint32_t GetMeshletCount() const noexcept { return m_meshletCount; }

private:
    struct CpuMeshData {
        std::vector<MeshletVertex> vertices;
        std::vector<uint32_t> indices;
    };

    struct BuiltMeshletData {
        std::vector<MeshletVertex> vertices;
        std::vector<GpuMeshlet> meshlets;
        std::vector<GpuMeshletBounds> bounds;
        std::vector<uint32_t> meshletVertices;
        std::vector<uint32_t> meshletTriangles;
    };

    [[nodiscard]] static bool LoadGltfMesh(const std::filesystem::path& scenePath, CpuMeshData& outMesh);
    [[nodiscard]] static CpuMeshData BuildProceduralIcosphere(uint32_t subdivisions);
    [[nodiscard]] static BuiltMeshletData BuildMeshlets(const CpuMeshData& cpuMesh);

    [[nodiscard]] bool UploadBuffers(Dx12Context& dx12, const BuiltMeshletData& data);
    [[nodiscard]] bool CreatePipeline(Dx12Context& dx12);

    struct GpuBuffer {
        Microsoft::WRL::ComPtr<D3D12MA::Allocation> allocation;
        uint32_t srvIndex = UINT32_MAX;
    };

    GpuBuffer m_verticesBuffer;
    GpuBuffer m_meshletsBuffer;
    GpuBuffer m_meshletBoundsBuffer;
    GpuBuffer m_meshletVerticesBuffer;
    GpuBuffer m_meshletTrianglesBuffer;

    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_pipelineState;

    DirectX::XMFLOAT3 m_boundsCenter{ 0.0f, 0.0f, 0.0f };
    float m_boundsRadius = 1.0f;
    uint32_t m_meshletCount = 0;
};
