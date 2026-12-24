#pragma once

#include "LoadingScreen.hpp"
#include "LocalLightSystem.hpp"

#include <DirectXMath.h>
#include <D3D12MemAlloc.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <vector>

class Dx12Context;

struct MeshletVertex {
    uint32_t posXY;         // UNORM16 x, y in local AABB
    uint32_t posZAndFlags;  // low 16 bits: UNORM16 z in local AABB
    uint32_t packedNormal;  // octahedral SNORM16x2
    uint32_t packedTangent; // octahedral 15-bit x, 15-bit y, bit 30 = tangent.w sign
    DirectX::XMFLOAT2 uv0;  // full precision: tiled scene UVs exceed float16 exactness
    DirectX::XMFLOAT2 uv1;  // full precision
};
static_assert(sizeof(MeshletVertex) == 32, "MeshletVertex must stay tightly packed (32 bytes).");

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

enum InstanceFlags : uint32_t {
    kInstanceFlagNone         = 0u,
    kInstanceFlagFlipWinding  = 1u << 0,
    kInstanceFlagDoubleSided  = 1u << 1,
    kInstanceFlagUniformScale = 1u << 2,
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

struct InstanceData {
    DirectX::XMFLOAT4X4 worldMatrix;
    DirectX::XMFLOAT4X4 normalMatrix;
    DirectX::XMFLOAT3 posOffset;
    uint32_t materialIndex;
    DirectX::XMFLOAT3 posScale;
    uint32_t flags;
};
static_assert(sizeof(InstanceData) == 160, "InstanceData must be 160 bytes.");

struct MeshletInstance {
    uint32_t meshletIndex;
    uint32_t instanceIndex;
};
static_assert(sizeof(MeshletInstance) == 8, "MeshletInstance must be 8 bytes.");

struct MeshletRootConstants {
    uint32_t sceneCbvIndex;
    uint32_t verticesSrvIndex;
    uint32_t meshletsSrvIndex;
    uint32_t meshletBoundsSrvIndex;
    uint32_t meshletVerticesSrvIndex;
    uint32_t meshletTrianglesSrvIndex;
    uint32_t meshletCount;
    uint32_t viewMode;
    uint32_t materialsSrvIndex;
    uint32_t meshletOffset;
    uint32_t cullingEnabled;
    uint32_t instancesSrvIndex;
    uint32_t meshletInstancesSrvIndex;
    uint32_t reserved[3];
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

    [[nodiscard]] bool Initialize(
        Dx12Context& dx12,
        const std::filesystem::path& scenePath = {},
        uint32_t proceduralSubdivisions = 4u,
        uint32_t stressGridSize = 1u,
        const LoadingProgressFn& onProgress = {});
    void Shutdown(Dx12Context& dx12);

    void Render(
        ID3D12GraphicsCommandList10* commandList,
        uint32_t sceneCbvIndex,
        uint32_t viewMode = 0,
        bool cullingEnabled = true) const;

    void RenderOpaqueAndAlphaMask(
        ID3D12GraphicsCommandList10* commandList,
        uint32_t sceneCbvIndex,
        uint32_t viewMode = 0,
        bool cullingEnabled = true) const;

    void RenderAlphaBlend(
        ID3D12GraphicsCommandList10* commandList,
        uint32_t sceneCbvIndex,
        uint32_t viewMode = 0,
        bool cullingEnabled = true) const;

    [[nodiscard]] DirectX::XMFLOAT3 GetBoundsCenter() const noexcept { return m_boundsCenter; }
    [[nodiscard]] float GetBoundsRadius() const noexcept { return m_boundsRadius; }
    [[nodiscard]] uint32_t GetMeshletCount() const noexcept {
        return m_opaqueMeshletCount + m_alphaMaskMeshletCount + m_alphaBlendMeshletCount;
    }
    [[nodiscard]] uint32_t GetOpaqueMeshletCount() const noexcept { return m_opaqueMeshletCount; }
    [[nodiscard]] uint32_t GetAlphaMaskMeshletCount() const noexcept { return m_alphaMaskMeshletCount; }
    [[nodiscard]] uint32_t GetAlphaBlendMeshletCount() const noexcept { return m_alphaBlendMeshletCount; }
    [[nodiscard]] uint32_t GetInstanceCount() const noexcept { return m_instanceCount; }
    [[nodiscard]] uint32_t GetUniqueMeshletCount() const noexcept { return m_uniqueMeshletCount; }
    [[nodiscard]] uint64_t GetTotalTriangleCount() const noexcept { return m_totalTriangleCount; }

    // Shared production vertex packing & bounds helpers (used by both scene builder and unit tests).
    static inline void EncodeOctahedral(const DirectX::XMFLOAT3& dir, float& outX, float& outY) noexcept {
        const float lenSq = dir.x * dir.x + dir.y * dir.y + dir.z * dir.z;
        float nx = 0.0f;
        float ny = 1.0f;
        float nz = 0.0f;
        if (lenSq > 1e-12f) {
            const float invLen = 1.0f / std::sqrt(lenSq);
            nx = dir.x * invLen;
            ny = dir.y * invLen;
            nz = dir.z * invLen;
        }
        const float l1 = std::abs(nx) + std::abs(ny) + std::abs(nz);
        float ox = nx / l1;
        float oy = ny / l1;
        if (nz < 0.0f) {
            const float tmpX = (1.0f - std::abs(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
            const float tmpY = (1.0f - std::abs(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
            ox = tmpX;
            oy = tmpY;
        }
        outX = std::clamp(ox, -1.0f, 1.0f);
        outY = std::clamp(oy, -1.0f, 1.0f);
    }

    [[nodiscard]] static inline uint32_t PackOctahedralNormal(const DirectX::XMFLOAT3& normal) noexcept {
        float ox = 0.0f;
        float oy = 0.0f;
        EncodeOctahedral(normal, ox, oy);
        const int16_t ix = static_cast<int16_t>(std::clamp(std::round(ox * 32767.0f), -32767.0f, 32767.0f));
        const int16_t iy = static_cast<int16_t>(std::clamp(std::round(oy * 32767.0f), -32767.0f, 32767.0f));
        return static_cast<uint32_t>(static_cast<uint16_t>(ix)) |
            (static_cast<uint32_t>(static_cast<uint16_t>(iy)) << 16u);
    }

    [[nodiscard]] static inline uint32_t PackOctahedralTangent(const DirectX::XMFLOAT4& tangent) noexcept {
        float ox = 0.0f;
        float oy = 0.0f;
        EncodeOctahedral(DirectX::XMFLOAT3{ tangent.x, tangent.y, tangent.z }, ox, oy);
        const uint32_t ux = static_cast<uint32_t>(std::clamp(std::round((ox * 0.5f + 0.5f) * 32766.0f), 0.0f, 32766.0f));
        const uint32_t uy = static_cast<uint32_t>(std::clamp(std::round((oy * 0.5f + 0.5f) * 32766.0f), 0.0f, 32766.0f));
        const uint32_t signBit = (tangent.w < 0.0f) ? 1u : 0u;
        return ux | (uy << 15u) | (signBit << 30u);
    }

    [[nodiscard]] static inline MeshletVertex PackVertex(
        const DirectX::XMFLOAT3& pos,
        const DirectX::XMFLOAT3& posOffset,
        const DirectX::XMFLOAT3& posScale,
        const DirectX::XMFLOAT3& normal,
        const DirectX::XMFLOAT4& tangent,
        const DirectX::XMFLOAT2& uv0,
        const DirectX::XMFLOAT2& uv1) noexcept {
        const float nx = std::clamp((pos.x - posOffset.x) / posScale.x, 0.0f, 1.0f);
        const float ny = std::clamp((pos.y - posOffset.y) / posScale.y, 0.0f, 1.0f);
        const float nz = std::clamp((pos.z - posOffset.z) / posScale.z, 0.0f, 1.0f);
        const uint16_t qx = static_cast<uint16_t>(std::clamp(std::round(nx * 65535.0f), 0.0f, 65535.0f));
        const uint16_t qy = static_cast<uint16_t>(std::clamp(std::round(ny * 65535.0f), 0.0f, 65535.0f));
        const uint16_t qz = static_cast<uint16_t>(std::clamp(std::round(nz * 65535.0f), 0.0f, 65535.0f));

        return MeshletVertex{
            .posXY = static_cast<uint32_t>(qx) | (static_cast<uint32_t>(qy) << 16u),
            .posZAndFlags = static_cast<uint32_t>(qz),
            .packedNormal = PackOctahedralNormal(normal),
            .packedTangent = PackOctahedralTangent(tangent),
            .uv0 = uv0,
            .uv1 = uv1,
        };
    }

    static inline void ComputeLocalAabb(
        const std::vector<DirectX::XMFLOAT3>& positions,
        DirectX::XMFLOAT3& outOffset,
        DirectX::XMFLOAT3& outScale) noexcept {
        if (positions.empty()) {
            outOffset = DirectX::XMFLOAT3{ 0.0f, 0.0f, 0.0f };
            outScale = DirectX::XMFLOAT3{ 1.0f, 1.0f, 1.0f };
            return;
        }

        DirectX::XMFLOAT3 minP{
            std::numeric_limits<float>::max(),
            std::numeric_limits<float>::max(),
            std::numeric_limits<float>::max()
        };
        DirectX::XMFLOAT3 maxP{
            std::numeric_limits<float>::lowest(),
            std::numeric_limits<float>::lowest(),
            std::numeric_limits<float>::lowest()
        };

        for (const auto& p : positions) {
            minP.x = std::min(minP.x, p.x);
            minP.y = std::min(minP.y, p.y);
            minP.z = std::min(minP.z, p.z);
            maxP.x = std::max(maxP.x, p.x);
            maxP.y = std::max(maxP.y, p.y);
            maxP.z = std::max(maxP.z, p.z);
        }

        outOffset = minP;
        outScale = DirectX::XMFLOAT3{
            std::max(maxP.x - minP.x, 1e-6f),
            std::max(maxP.y - minP.y, 1e-6f),
            std::max(maxP.z - minP.z, 1e-6f),
        };
    }

    struct CpuPrimitiveMesh {
        std::vector<DirectX::XMFLOAT3> positions;
        std::vector<DirectX::XMFLOAT3> normals;
        std::vector<DirectX::XMFLOAT4> tangents;
        std::vector<DirectX::XMFLOAT2> uv0;
        std::vector<DirectX::XMFLOAT2> uv1;
        std::vector<uint32_t> indices;
        DirectX::XMFLOAT3 posOffset{ 0.0f, 0.0f, 0.0f };
        DirectX::XMFLOAT3 posScale{ 1.0f, 1.0f, 1.0f };
        uint32_t defaultMaterialIndex = 0;
    };

    struct CpuInstance {
        uint32_t primitiveIndex = 0;
        uint32_t materialIndex = 0;
        DirectX::XMFLOAT4X4 worldMatrix{};
        DirectX::XMFLOAT4X4 normalMatrix{};
        bool flipWinding = false;
    };

    struct CpuSceneData {
        std::vector<MaterialData> materials;
        std::vector<CpuPrimitiveMesh> primitives;
        std::vector<CpuInstance> instances;
        std::vector<CpuLocalLight> lights;
    };

    [[nodiscard]] static bool LoadGltfScene(
        Dx12Context& dx12,
        const std::filesystem::path& scenePath,
        CpuSceneData& outScene);
    [[nodiscard]] static CpuSceneData BuildProceduralIcosphere(Dx12Context& dx12, uint32_t subdivisions);

private:
    struct BuiltMeshletData {
        std::vector<MeshletVertex> vertices;
        std::vector<GpuMeshlet> meshlets;
        std::vector<GpuMeshletBounds> bounds;
        std::vector<uint32_t> meshletVertices;
        std::vector<uint32_t> meshletTriangles;
        std::vector<MaterialData> materials;
        std::vector<InstanceData> instances;
        std::vector<MeshletInstance> meshletInstances;
        DirectX::XMFLOAT3 boundsCenter{ 0.0f, 0.0f, 0.0f };
        float boundsRadius = 1.0f;
        uint32_t opaqueMeshletCount = 0;
        uint32_t alphaMaskMeshletCount = 0;
        uint32_t alphaBlendMeshletCount = 0;
        uint64_t totalTriangleCount = 0;
    };

    [[nodiscard]] static BuiltMeshletData BuildMeshlets(const CpuSceneData& cpuScene);

    [[nodiscard]] bool UploadBuffers(Dx12Context& dx12, const BuiltMeshletData& data);
    [[nodiscard]] bool CreatePipelines(Dx12Context& dx12);
    void DispatchPass(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12PipelineState* pso,
        uint32_t offset,
        uint32_t count,
        uint32_t sceneCbvIndex,
        uint32_t viewMode,
        bool cullingEnabled) const;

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
    GpuBuffer m_instancesBuffer;
    GpuBuffer m_meshletInstancesBuffer;

    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_opaquePipelineState;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_alphaMaskPipelineState;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_alphaBlendPipelineState;

    DirectX::XMFLOAT3 m_boundsCenter{ 0.0f, 0.0f, 0.0f };
    float m_boundsRadius = 1.0f;
    uint32_t m_opaqueMeshletCount = 0;
    uint32_t m_alphaMaskMeshletCount = 0;
    uint32_t m_alphaBlendMeshletCount = 0;
    uint32_t m_instanceCount = 0;
    uint32_t m_uniqueMeshletCount = 0;
    uint64_t m_totalTriangleCount = 0;
};
