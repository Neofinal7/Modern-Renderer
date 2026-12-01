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
    DirectX::XMFLOAT2 uv;
    DirectX::XMFLOAT4 tangent;
    DirectX::XMFLOAT2 uv1;
};
static_assert(sizeof(MeshletVertex) == 56, "MeshletVertex must stay tightly packed (14 floats = 56 bytes).");

enum MaterialFlags : uint32_t {
    kMaterialFlagNone             = 0u,
    kMaterialFlagAlphaMask        = 1u << 0,
    kMaterialFlagDoubleSided      = 1u << 1,
    kMaterialFlagHasAlbedoMap     = 1u << 2,
    kMaterialFlagHasNormalMap     = 1u << 3,
    kMaterialFlagHasRoughMetalMap = 1u << 4,
    kMaterialFlagHasEmissiveMap   = 1u << 5,
    kMaterialFlagUnlit            = 1u << 6,
    kMaterialFlagAlphaBlend       = 1u << 7,
    kMaterialFlagAlbedoUv1        = 1u << 8,
    kMaterialFlagNormalUv1        = 1u << 9,
    kMaterialFlagRoughMetalUv1    = 1u << 10,
    kMaterialFlagEmissiveUv1      = 1u << 11,
    kMaterialFlagNormalSnorm      = 1u << 12,
    kMaterialFlagHasSpecularMap   = 1u << 13,
    kMaterialFlagSpecularUv1      = 1u << 14,
    kMaterialFlagHasSpecColorMap  = 1u << 15,
    kMaterialFlagSpecColorUv1     = 1u << 16,
};

struct MaterialData {
    DirectX::XMFLOAT4 baseColorFactor;
    DirectX::XMFLOAT4 specularColorAndFactor; // xyz = specularColorFactor, w = specularFactor
    DirectX::XMFLOAT3 emissiveFactor;
    float alphaCutoff;
    float normalScale;
    float metallicFactor;
    float roughnessFactor;
    float dielectricBaseF0;
    uint32_t albedoTexIdx;
    uint32_t albedoSamplerIdx;
    uint32_t normalTexIdx;
    uint32_t normalSamplerIdx;
    uint32_t roughnessMetalTexIdx;
    uint32_t roughnessMetalSamplerIdx;
    uint32_t emissiveTexIdx;
    uint32_t emissiveSamplerIdx;
    uint32_t specularTexIdx;
    uint32_t specularSamplerIdx;
    uint32_t specularColorTexIdx;
    uint32_t specularColorSamplerIdx;
    uint32_t flags;
    uint32_t pad[3];
};
static_assert(sizeof(MaterialData) == 128, "MaterialData must be 128 bytes.");

struct GpuMeshlet {
    uint32_t vertexOffset;
    uint32_t triangleOffset;
    uint32_t vertexCount;
    uint32_t triangleCount;
    uint32_t materialIndex;
};
static_assert(sizeof(GpuMeshlet) == 20, "GpuMeshlet must be 20 bytes.");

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
    uint32_t materialsSrvIndex;
    uint32_t meshletOffset;
    uint32_t cullingEnabled;
    uint32_t reserved[5];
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
        uint32_t shadingMode = 0,
        bool cullingEnabled = true) const;

    [[nodiscard]] DirectX::XMFLOAT3 GetBoundsCenter() const noexcept { return m_boundsCenter; }
    [[nodiscard]] float GetBoundsRadius() const noexcept { return m_boundsRadius; }
    [[nodiscard]] uint32_t GetMeshletCount() const noexcept {
        return m_opaqueMeshletCount +
            m_opaqueDoubleSidedMeshletCount +
            m_alphaMaskMeshletCount +
            m_alphaMaskDoubleSidedMeshletCount +
            m_alphaBlendMeshletCount +
            m_alphaBlendDoubleSidedMeshletCount;
    }
    [[nodiscard]] uint32_t GetOpaqueMeshletCount() const noexcept { return m_opaqueMeshletCount; }
    [[nodiscard]] uint32_t GetOpaqueDoubleSidedMeshletCount() const noexcept { return m_opaqueDoubleSidedMeshletCount; }
    [[nodiscard]] uint32_t GetAlphaMaskMeshletCount() const noexcept {
        return m_alphaMaskMeshletCount + m_alphaMaskDoubleSidedMeshletCount;
    }
    [[nodiscard]] uint32_t GetAlphaBlendMeshletCount() const noexcept {
        return m_alphaBlendMeshletCount + m_alphaBlendDoubleSidedMeshletCount;
    }

private:
    struct CpuMaterialBucket {
        std::vector<MeshletVertex> vertices;
        std::vector<uint32_t> indices;
    };

    struct CpuSceneData {
        std::vector<MaterialData> materials;
        std::vector<CpuMaterialBucket> buckets;
    };

    struct BuiltMeshletData {
        std::vector<MeshletVertex> vertices;
        std::vector<GpuMeshlet> meshlets;
        std::vector<GpuMeshletBounds> bounds;
        std::vector<uint32_t> meshletVertices;
        std::vector<uint32_t> meshletTriangles;
        std::vector<MaterialData> materials;
        uint32_t opaqueMeshletCount = 0;
        uint32_t opaqueDoubleSidedMeshletCount = 0;
        uint32_t alphaMaskMeshletCount = 0;
        uint32_t alphaMaskDoubleSidedMeshletCount = 0;
        uint32_t alphaBlendMeshletCount = 0;
        uint32_t alphaBlendDoubleSidedMeshletCount = 0;
    };

    [[nodiscard]] static bool LoadGltfScene(
        Dx12Context& dx12,
        const std::filesystem::path& scenePath,
        CpuSceneData& outScene);
    [[nodiscard]] static CpuSceneData BuildProceduralIcosphere(Dx12Context& dx12, uint32_t subdivisions);
    [[nodiscard]] static BuiltMeshletData BuildMeshlets(const CpuSceneData& cpuScene);

    [[nodiscard]] bool UploadBuffers(Dx12Context& dx12, const BuiltMeshletData& data);
    [[nodiscard]] bool CreatePipelines(Dx12Context& dx12);

    struct GpuBuffer {
        Microsoft::WRL::ComPtr<D3D12MA::Allocation> allocation;
        uint32_t srvIndex = UINT32_MAX;
    };

    GpuBuffer m_verticesBuffer;
    GpuBuffer m_meshletsBuffer;
    GpuBuffer m_meshletBoundsBuffer;
    GpuBuffer m_meshletVerticesBuffer;
    GpuBuffer m_meshletTrianglesBuffer;
    GpuBuffer m_materialsBuffer;

    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_opaquePipelineState;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_opaqueDoubleSidedPipelineState;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_alphaMaskPipelineState;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_alphaMaskDoubleSidedPipelineState;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_alphaBlendPipelineState;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_alphaBlendDoubleSidedPipelineState;

    DirectX::XMFLOAT3 m_boundsCenter{ 0.0f, 0.0f, 0.0f };
    float m_boundsRadius = 1.0f;
    uint32_t m_opaqueMeshletCount = 0;
    uint32_t m_opaqueDoubleSidedMeshletCount = 0;
    uint32_t m_alphaMaskMeshletCount = 0;
    uint32_t m_alphaMaskDoubleSidedMeshletCount = 0;
    uint32_t m_alphaBlendMeshletCount = 0;
    uint32_t m_alphaBlendDoubleSidedMeshletCount = 0;
};
