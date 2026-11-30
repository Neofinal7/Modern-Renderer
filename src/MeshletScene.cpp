#include "MeshletScene.hpp"

#include "DepthBuffer.hpp"
#include "Dx12Context.hpp"

#include <d3dx12.h>
#include <fastgltf/core.hpp>
#include <fastgltf/dxmath_element_traits.hpp>
#include <fastgltf/tools.hpp>
#include <fastgltf/types.hpp>
#include <meshoptimizer.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_map>

namespace {

std::filesystem::path GetExecutableDir() {
    std::wstring pathBuffer(MAX_PATH, L'\0');
    for (;;) {
        const DWORD length = GetModuleFileNameW(nullptr, pathBuffer.data(), static_cast<DWORD>(pathBuffer.size()));
        if (length == 0) {
            return {};
        }
        if (length < pathBuffer.size() - 1) {
            pathBuffer.resize(length);
            return std::filesystem::path(pathBuffer).parent_path();
        }
        pathBuffer.resize(pathBuffer.size() * 2);
    }
}

bool ReadShaderBytecode(const std::filesystem::path& filePath, std::vector<uint8_t>& outBytes) {
    std::ifstream file(filePath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::fprintf(stderr, "[DX12 ERROR] Failed to open shader binary: %s\n", filePath.string().c_str());
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size <= 0) {
        std::fprintf(stderr, "[DX12 ERROR] Shader binary is empty or unreadable: %s\n", filePath.string().c_str());
        return false;
    }
    outBytes.resize(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(outBytes.data()), size)) {
        std::fprintf(stderr, "[DX12 ERROR] Failed to read shader binary: %s\n", filePath.string().c_str());
        return false;
    }
    return true;
}

uint64_t AlignUp(uint64_t value, uint64_t alignment) noexcept {
    return (value + alignment - 1) & ~(alignment - 1);
}

void ComputeSceneBounds(
    const std::vector<MeshletVertex>& vertices,
    DirectX::XMFLOAT3& outCenter,
    float& outRadius) noexcept {
    if (vertices.empty()) {
        outCenter = DirectX::XMFLOAT3{ 0.0f, 0.0f, 0.0f };
        outRadius = 1.0f;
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

    for (const auto& v : vertices) {
        minP.x = std::min(minP.x, v.position.x);
        minP.y = std::min(minP.y, v.position.y);
        minP.z = std::min(minP.z, v.position.z);
        maxP.x = std::max(maxP.x, v.position.x);
        maxP.y = std::max(maxP.y, v.position.y);
        maxP.z = std::max(maxP.z, v.position.z);
    }

    outCenter = DirectX::XMFLOAT3{
        0.5f * (minP.x + maxP.x),
        0.5f * (minP.y + maxP.y),
        0.5f * (minP.z + maxP.z),
    };

    float maxDistSq = 0.0f;
    for (const auto& v : vertices) {
        const float dx = v.position.x - outCenter.x;
        const float dy = v.position.y - outCenter.y;
        const float dz = v.position.z - outCenter.z;
        maxDistSq = std::max(maxDistSq, dx * dx + dy * dy + dz * dz);
    }
    outRadius = std::max(std::sqrt(maxDistSq), 0.01f);
}

} // namespace

MeshletScene::~MeshletScene() {
    m_pipelineState.Reset();
    m_verticesBuffer.allocation.Reset();
    m_meshletsBuffer.allocation.Reset();
    m_meshletBoundsBuffer.allocation.Reset();
    m_meshletVerticesBuffer.allocation.Reset();
    m_meshletTrianglesBuffer.allocation.Reset();
}

bool MeshletScene::Initialize(Dx12Context& dx12, const std::filesystem::path& scenePath) {
    CpuMeshData cpuMesh{};
    if (!scenePath.empty()) {
        if (!LoadGltfMesh(scenePath, cpuMesh)) {
            return false;
        }
        std::fprintf(
            stderr,
            "[SCENE] Loaded glTF '%s': %zu vertices, %zu triangles.\n",
            scenePath.string().c_str(),
            cpuMesh.vertices.size(),
            cpuMesh.indices.size() / 3);
    } else {
        cpuMesh = BuildProceduralIcosphere(4);
        std::fprintf(
            stderr,
            "[SCENE] Generated procedural icosphere: %zu vertices, %zu triangles.\n",
            cpuMesh.vertices.size(),
            cpuMesh.indices.size() / 3);
    }

    if (cpuMesh.vertices.empty() || cpuMesh.indices.empty()) {
        std::fprintf(stderr, "[SCENE ERROR] Scene has no triangle geometry.\n");
        return false;
    }

    ComputeSceneBounds(cpuMesh.vertices, m_boundsCenter, m_boundsRadius);

    const BuiltMeshletData built = BuildMeshlets(cpuMesh);
    m_meshletCount = static_cast<uint32_t>(built.meshlets.size());

    std::fprintf(
        stderr,
        "[SCENE] Built %u meshlet(s) (max %zu verts, %zu tris per meshlet).\n",
        m_meshletCount,
        kMaxMeshletVertices,
        kMaxMeshletTriangles);

    if (!UploadBuffers(dx12, built)) {
        Shutdown(dx12);
        return false;
    }

    if (!CreatePipeline(dx12)) {
        Shutdown(dx12);
        return false;
    }

    return true;
}

void MeshletScene::Shutdown(Dx12Context& dx12) {
    m_pipelineState.Reset();

    auto releaseBuffer = [&dx12](GpuBuffer& buf) {
        if (buf.srvIndex != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(buf.srvIndex);
            buf.srvIndex = Dx12Context::kInvalidDescriptorIndex;
        }
        buf.allocation.Reset();
    };

    releaseBuffer(m_verticesBuffer);
    releaseBuffer(m_meshletsBuffer);
    releaseBuffer(m_meshletBoundsBuffer);
    releaseBuffer(m_meshletVerticesBuffer);
    releaseBuffer(m_meshletTrianglesBuffer);
    m_meshletCount = 0;
}

void MeshletScene::Render(
    ID3D12GraphicsCommandList10* commandList,
    uint32_t sceneCbvIndex,
    uint32_t shadingMode) const {
    if (!m_pipelineState || m_meshletCount == 0) {
        return;
    }

    const MeshletRootConstants rootConstants{
        .sceneCbvIndex = sceneCbvIndex,
        .verticesSrvIndex = m_verticesBuffer.srvIndex,
        .meshletsSrvIndex = m_meshletsBuffer.srvIndex,
        .meshletBoundsSrvIndex = m_meshletBoundsBuffer.srvIndex,
        .meshletVerticesSrvIndex = m_meshletVerticesBuffer.srvIndex,
        .meshletTrianglesSrvIndex = m_meshletTrianglesBuffer.srvIndex,
        .meshletCount = m_meshletCount,
        .shadingMode = shadingMode,
        .reserved = {},
    };

    commandList->SetGraphicsRoot32BitConstants(0, 16, &rootConstants, 0);
    commandList->SetPipelineState(m_pipelineState.Get());

    const uint32_t dispatchGroups = (m_meshletCount + 31u) / 32u;
    commandList->DispatchMesh(dispatchGroups, 1, 1);
}

bool MeshletScene::LoadGltfMesh(const std::filesystem::path& scenePath, CpuMeshData& outMesh) {
    if (!std::filesystem::exists(scenePath)) {
        std::fprintf(stderr, "[SCENE ERROR] File not found: %s\n", scenePath.string().c_str());
        return false;
    }

    fastgltf::Parser parser{};
    fastgltf::GltfFileStream dataStream(scenePath);
    if (!dataStream.isOpen()) {
        std::fprintf(stderr, "[SCENE ERROR] Failed to open glTF file: %s\n", scenePath.string().c_str());
        return false;
    }

    constexpr auto options =
        fastgltf::Options::LoadExternalBuffers |
        fastgltf::Options::GenerateMeshIndices;

    auto assetResult = parser.loadGltf(dataStream, scenePath.parent_path(), options);
    if (assetResult.error() != fastgltf::Error::None) {
        std::fprintf(
            stderr,
            "[SCENE ERROR] fastgltf failed to parse '%s': %s\n",
            scenePath.string().c_str(),
            fastgltf::getErrorMessage(assetResult.error()).data());
        return false;
    }

    const fastgltf::Asset& asset = assetResult.get();
    if (asset.scenes.empty()) {
        std::fprintf(stderr, "[SCENE ERROR] glTF asset contains no scenes.\n");
        return false;
    }

    const size_t sceneIndex = asset.defaultScene.value_or(0);
    if (sceneIndex >= asset.scenes.size()) {
        std::fprintf(stderr, "[SCENE ERROR] Invalid defaultScene index.\n");
        return false;
    }

    bool hasInvalidIndex = false;
    fastgltf::iterateSceneNodes(
        asset,
        sceneIndex,
        fastgltf::math::fmat4x4(),
        [&](const fastgltf::Node& node, const fastgltf::math::fmat4x4& worldMatrix) {
            if (hasInvalidIndex || !node.meshIndex.has_value()) {
                return;
            }

            // Convert column-major fastgltf matrix to DirectXMath row-major transform.
            const DirectX::XMMATRIX worldMat(
                worldMatrix[0][0], worldMatrix[0][1], worldMatrix[0][2], worldMatrix[0][3],
                worldMatrix[1][0], worldMatrix[1][1], worldMatrix[1][2], worldMatrix[1][3],
                worldMatrix[2][0], worldMatrix[2][1], worldMatrix[2][2], worldMatrix[2][3],
                worldMatrix[3][0], worldMatrix[3][1], worldMatrix[3][2], worldMatrix[3][3]);

            DirectX::XMMATRIX linearPart = worldMat;
            linearPart.r[3] = DirectX::XMVectorSet(0.0f, 0.0f, 0.0f, 1.0f);
            DirectX::XMVECTOR detVec{};
            const DirectX::XMMATRIX invLinear = DirectX::XMMatrixInverse(&detVec, linearPart);
            const float det = DirectX::XMVectorGetX(detVec);
            const DirectX::XMMATRIX normalMat = (std::abs(det) > 1e-8f)
                ? DirectX::XMMatrixTranspose(invLinear)
                : DirectX::XMMatrixIdentity();
            const bool flipWinding = (det >= 0.0f); // RH glTF -> LH renderer conversion

            const fastgltf::Mesh& mesh = asset.meshes[*node.meshIndex];
            for (const fastgltf::Primitive& prim : mesh.primitives) {
                if (prim.type != fastgltf::PrimitiveType::Triangles) {
                    continue;
                }

                const auto posAttr = prim.findAttribute("POSITION");
                if (posAttr == prim.attributes.end()) {
                    continue;
                }
                const fastgltf::Accessor& posAccessor = asset.accessors[posAttr->accessorIndex];
                if (posAccessor.count == 0) {
                    continue;
                }

                const uint32_t baseVertex = static_cast<uint32_t>(outMesh.vertices.size());
                std::vector<MeshletVertex> primVerts(posAccessor.count);

                fastgltf::iterateAccessorWithIndex<DirectX::XMFLOAT3>(
                    asset,
                    posAccessor,
                    [&](DirectX::XMFLOAT3 pos, size_t idx) {
                        const DirectX::XMVECTOR p = DirectX::XMVector3TransformCoord(
                            DirectX::XMLoadFloat3(&pos), worldMat);
                        DirectX::XMFLOAT3 wp{};
                        DirectX::XMStoreFloat3(&wp, p);
                        wp.z = -wp.z; // RH -> LH
                        primVerts[idx].position = wp;
                        primVerts[idx].normal = DirectX::XMFLOAT3{ 0.0f, 0.0f, 0.0f };
                    });

                bool hasNormals = false;
                if (const auto normAttr = prim.findAttribute("NORMAL"); normAttr != prim.attributes.end()) {
                    const fastgltf::Accessor& normAccessor = asset.accessors[normAttr->accessorIndex];
                    if (normAccessor.count == posAccessor.count) {
                        hasNormals = true;
                        fastgltf::iterateAccessorWithIndex<DirectX::XMFLOAT3>(
                            asset,
                            normAccessor,
                            [&](DirectX::XMFLOAT3 n, size_t idx) {
                                DirectX::XMVECTOR wn = DirectX::XMVector3TransformNormal(
                                    DirectX::XMLoadFloat3(&n), normalMat);
                                wn = DirectX::XMVector3Normalize(wn);
                                DirectX::XMFLOAT3 wnf{};
                                DirectX::XMStoreFloat3(&wnf, wn);
                                wnf.z = -wnf.z; // RH -> LH
                                primVerts[idx].normal = wnf;
                            });
                    }
                }

                std::vector<uint32_t> primIndices;
                if (prim.indicesAccessor.has_value()) {
                    const fastgltf::Accessor& idxAccessor = asset.accessors[*prim.indicesAccessor];
                    primIndices.reserve(idxAccessor.count);
                    fastgltf::iterateAccessor<uint32_t>(asset, idxAccessor, [&](uint32_t index) {
                        primIndices.push_back(index);
                    });
                } else {
                    primIndices.resize(posAccessor.count);
                    for (uint32_t i = 0; i < posAccessor.count; ++i) {
                        primIndices[i] = i;
                    }
                }

                const size_t triCount = primIndices.size() / 3;
                outMesh.indices.reserve(outMesh.indices.size() + triCount * 3);
                for (size_t t = 0; t < triCount; ++t) {
                    const uint32_t i0 = primIndices[t * 3 + 0];
                    const uint32_t i1 = primIndices[t * 3 + (flipWinding ? 2 : 1)];
                    const uint32_t i2 = primIndices[t * 3 + (flipWinding ? 1 : 2)];

                    if (i0 >= primVerts.size() || i1 >= primVerts.size() || i2 >= primVerts.size()) {
                        std::fprintf(
                            stderr,
                            "[SCENE ERROR] glTF primitive index out of bounds (%u, %u, %u >= %zu).\n",
                            i0, i1, i2, primVerts.size());
                        hasInvalidIndex = true;
                        return;
                    }

                    if (!hasNormals) {
                        const DirectX::XMVECTOR p0 = DirectX::XMLoadFloat3(&primVerts[i0].position);
                        const DirectX::XMVECTOR p1 = DirectX::XMLoadFloat3(&primVerts[i1].position);
                        const DirectX::XMVECTOR p2 = DirectX::XMLoadFloat3(&primVerts[i2].position);
                        const DirectX::XMVECTOR fn = DirectX::XMVector3Cross(
                            DirectX::XMVectorSubtract(p1, p0),
                            DirectX::XMVectorSubtract(p2, p0));
                        for (uint32_t vi : { i0, i1, i2 }) {
                            const DirectX::XMVECTOR acc = DirectX::XMVectorAdd(
                                DirectX::XMLoadFloat3(&primVerts[vi].normal), fn);
                            DirectX::XMStoreFloat3(&primVerts[vi].normal, acc);
                        }
                    }

                    outMesh.indices.push_back(baseVertex + i0);
                    outMesh.indices.push_back(baseVertex + i1);
                    outMesh.indices.push_back(baseVertex + i2);
                }

                if (!hasNormals) {
                    for (auto& v : primVerts) {
                        const DirectX::XMVECTOR n = DirectX::XMLoadFloat3(&v.normal);
                        if (DirectX::XMVectorGetX(DirectX::XMVector3LengthSq(n)) > 1e-12f) {
                            DirectX::XMStoreFloat3(&v.normal, DirectX::XMVector3Normalize(n));
                        } else {
                            v.normal = DirectX::XMFLOAT3{ 0.0f, 1.0f, 0.0f };
                        }
                    }
                }

                outMesh.vertices.insert(outMesh.vertices.end(), primVerts.begin(), primVerts.end());
            }
        });

    if (hasInvalidIndex) {
        return false;
    }

    return !outMesh.vertices.empty() && !outMesh.indices.empty();
}

MeshletScene::CpuMeshData MeshletScene::BuildProceduralIcosphere(uint32_t subdivisions) {
    const float t = (1.0f + std::sqrt(5.0f)) * 0.5f;

    std::vector<DirectX::XMFLOAT3> positions = {
        {-1,  t,  0}, { 1,  t,  0}, {-1, -t,  0}, { 1, -t,  0},
        { 0, -1,  t}, { 0,  1,  t}, { 0, -1, -t}, { 0,  1, -t},
        { t,  0, -1}, { t,  0,  1}, {-t,  0, -1}, {-t,  0,  1},
    };
    for (auto& p : positions) {
        const float invLen = 1.0f / std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
        p.x *= invLen;
        p.y *= invLen;
        p.z *= invLen;
    }

    std::vector<uint32_t> indices = {
        0, 11, 5,   0, 5, 1,    0, 1, 7,    0, 7, 10,   0, 10, 11,
        1, 5, 9,    5, 11, 4,   11, 10, 2,  10, 7, 6,   7, 1, 8,
        3, 9, 4,    3, 4, 2,    3, 2, 6,    3, 6, 8,    3, 8, 9,
        4, 9, 5,    2, 4, 11,   6, 2, 10,   8, 6, 7,    9, 8, 1,
    };

    // Ensure CW front-facing winding in LH (outward cross(p1 - p0, p2 - p0)).
    for (size_t i = 0; i < indices.size(); i += 3) {
        const DirectX::XMVECTOR p0 = DirectX::XMLoadFloat3(&positions[indices[i + 0]]);
        const DirectX::XMVECTOR p1 = DirectX::XMLoadFloat3(&positions[indices[i + 1]]);
        const DirectX::XMVECTOR p2 = DirectX::XMLoadFloat3(&positions[indices[i + 2]]);
        const DirectX::XMVECTOR n = DirectX::XMVector3Cross(
            DirectX::XMVectorSubtract(p1, p0),
            DirectX::XMVectorSubtract(p2, p0));
        if (DirectX::XMVectorGetX(DirectX::XMVector3Dot(n, p0)) < 0.0f) {
            std::swap(indices[i + 1], indices[i + 2]);
        }
    }

    for (uint32_t s = 0; s < subdivisions; ++s) {
        std::unordered_map<uint64_t, uint32_t> midpointCache;
        midpointCache.reserve(indices.size());

        auto getMidpoint = [&](uint32_t a, uint32_t b) -> uint32_t {
            const uint32_t lo = std::min(a, b);
            const uint32_t hi = std::max(a, b);
            const uint64_t key = (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
            if (const auto it = midpointCache.find(key); it != midpointCache.end()) {
                return it->second;
            }
            const DirectX::XMFLOAT3& pa = positions[a];
            const DirectX::XMFLOAT3& pb = positions[b];
            DirectX::XMFLOAT3 mid{
                0.5f * (pa.x + pb.x),
                0.5f * (pa.y + pb.y),
                0.5f * (pa.z + pb.z),
            };
            const float invLen = 1.0f / std::sqrt(mid.x * mid.x + mid.y * mid.y + mid.z * mid.z);
            mid.x *= invLen;
            mid.y *= invLen;
            mid.z *= invLen;

            const uint32_t newIdx = static_cast<uint32_t>(positions.size());
            positions.push_back(mid);
            midpointCache.emplace(key, newIdx);
            return newIdx;
        };

        std::vector<uint32_t> nextIndices;
        nextIndices.reserve(indices.size() * 4);
        for (size_t i = 0; i < indices.size(); i += 3) {
            const uint32_t v0 = indices[i + 0];
            const uint32_t v1 = indices[i + 1];
            const uint32_t v2 = indices[i + 2];

            const uint32_t m01 = getMidpoint(v0, v1);
            const uint32_t m12 = getMidpoint(v1, v2);
            const uint32_t m20 = getMidpoint(v2, v0);

            nextIndices.insert(nextIndices.end(), { v0, m01, m20 });
            nextIndices.insert(nextIndices.end(), { v1, m12, m01 });
            nextIndices.insert(nextIndices.end(), { v2, m20, m12 });
            nextIndices.insert(nextIndices.end(), { m01, m12, m20 });
        }
        indices = std::move(nextIndices);
    }

    CpuMeshData mesh{};
    mesh.vertices.resize(positions.size());
    for (size_t i = 0; i < positions.size(); ++i) {
        mesh.vertices[i].position = positions[i];
        mesh.vertices[i].normal = positions[i];
    }
    mesh.indices = std::move(indices);
    return mesh;
}

MeshletScene::BuiltMeshletData MeshletScene::BuildMeshlets(const CpuMeshData& cpuMesh) {
    BuiltMeshletData result{};

    // Deduplicate & optimize vertex/index layout via meshoptimizer.
    std::vector<uint32_t> remap(cpuMesh.indices.size());
    const size_t uniqueVertices = meshopt_generateVertexRemap(
        remap.data(),
        cpuMesh.indices.data(),
        cpuMesh.indices.size(),
        cpuMesh.vertices.data(),
        cpuMesh.vertices.size(),
        sizeof(MeshletVertex));

    std::vector<uint32_t> remappedIndices(cpuMesh.indices.size());
    meshopt_remapIndexBuffer(remappedIndices.data(), cpuMesh.indices.data(), cpuMesh.indices.size(), remap.data());

    result.vertices.resize(uniqueVertices);
    meshopt_remapVertexBuffer(
        result.vertices.data(),
        cpuMesh.vertices.data(),
        cpuMesh.vertices.size(),
        sizeof(MeshletVertex),
        remap.data());

    meshopt_optimizeVertexCache(remappedIndices.data(), remappedIndices.data(), remappedIndices.size(), uniqueVertices);
    meshopt_optimizeVertexFetch(
        result.vertices.data(),
        remappedIndices.data(),
        remappedIndices.size(),
        result.vertices.data(),
        uniqueVertices,
        sizeof(MeshletVertex));

    const size_t maxMeshlets = meshopt_buildMeshletsBound(
        remappedIndices.size(),
        kMaxMeshletVertices,
        kMaxMeshletTriangles);

    std::vector<meshopt_Meshlet> meshlets(maxMeshlets);
    std::vector<unsigned int> meshletVertices(maxMeshlets * kMaxMeshletVertices);
    std::vector<unsigned char> meshletTriangles(maxMeshlets * kMaxMeshletTriangles * 3);

    constexpr float kConeWeight = 0.5f;
    const size_t meshletCount = meshopt_buildMeshlets(
        meshlets.data(),
        meshletVertices.data(),
        meshletTriangles.data(),
        remappedIndices.data(),
        remappedIndices.size(),
        &result.vertices[0].position.x,
        result.vertices.size(),
        sizeof(MeshletVertex),
        kMaxMeshletVertices,
        kMaxMeshletTriangles,
        kConeWeight);

    meshlets.resize(meshletCount);
    result.meshlets.reserve(meshletCount);
    result.bounds.reserve(meshletCount);

    for (size_t i = 0; i < meshletCount; ++i) {
        const meshopt_Meshlet& m = meshlets[i];

        meshopt_optimizeMeshlet(
            &meshletVertices[m.vertex_offset],
            &meshletTriangles[m.triangle_offset],
            m.triangle_count,
            m.vertex_count);

        const meshopt_Bounds b = meshopt_computeMeshletBounds(
            &meshletVertices[m.vertex_offset],
            &meshletTriangles[m.triangle_offset],
            m.triangle_count,
            &result.vertices[0].position.x,
            result.vertices.size(),
            sizeof(MeshletVertex));

        const uint32_t gpuVertOffset = static_cast<uint32_t>(result.meshletVertices.size());
        const uint32_t gpuTriOffset = static_cast<uint32_t>(result.meshletTriangles.size());

        result.meshletVertices.insert(
            result.meshletVertices.end(),
            meshletVertices.begin() + m.vertex_offset,
            meshletVertices.begin() + m.vertex_offset + m.vertex_count);

        for (uint32_t t = 0; t < m.triangle_count; ++t) {
            const uint32_t i0 = meshletTriangles[m.triangle_offset + t * 3 + 0];
            const uint32_t i1 = meshletTriangles[m.triangle_offset + t * 3 + 1];
            const uint32_t i2 = meshletTriangles[m.triangle_offset + t * 3 + 2];
            result.meshletTriangles.push_back(i0 | (i1 << 8u) | (i2 << 16u));
        }

        result.meshlets.push_back(GpuMeshlet{
            .vertexOffset = gpuVertOffset,
            .triangleOffset = gpuTriOffset,
            .vertexCount = m.vertex_count,
            .triangleCount = m.triangle_count,
        });

        result.bounds.push_back(GpuMeshletBounds{
            .center = DirectX::XMFLOAT3{ b.center[0], b.center[1], b.center[2] },
            .radius = b.radius,
            .coneApex = DirectX::XMFLOAT3{ b.cone_apex[0], b.cone_apex[1], b.cone_apex[2] },
            .coneCutoff = b.cone_cutoff,
            .coneAxis = DirectX::XMFLOAT3{ b.cone_axis[0], b.cone_axis[1], b.cone_axis[2] },
            .pad = 0.0f,
        });
    }

    return result;
}

bool MeshletScene::UploadBuffers(Dx12Context& dx12, const BuiltMeshletData& data) {
    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();
    if (!device || !allocator) {
        return false;
    }

    struct BufferUploadDesc {
        GpuBuffer* target;
        const void* srcData;
        uint32_t elementCount;
        uint32_t elementStride;
        const wchar_t* debugName;
        uint64_t stagingOffset;
        uint64_t byteSize;
    };

    std::array<BufferUploadDesc, 5> uploads = { {
        { &m_verticesBuffer,         data.vertices.data(),         static_cast<uint32_t>(data.vertices.size()),         sizeof(MeshletVertex),    L"MeshletVerticesData",    0, 0 },
        { &m_meshletsBuffer,         data.meshlets.data(),         static_cast<uint32_t>(data.meshlets.size()),         sizeof(GpuMeshlet),       L"MeshletsBuffer",         0, 0 },
        { &m_meshletBoundsBuffer,    data.bounds.data(),           static_cast<uint32_t>(data.bounds.size()),           sizeof(GpuMeshletBounds), L"MeshletBoundsBuffer",    0, 0 },
        { &m_meshletVerticesBuffer,  data.meshletVertices.data(),  static_cast<uint32_t>(data.meshletVertices.size()),  sizeof(uint32_t),         L"MeshletVertexIndices",   0, 0 },
        { &m_meshletTrianglesBuffer, data.meshletTriangles.data(), static_cast<uint32_t>(data.meshletTriangles.size()), sizeof(uint32_t),         L"MeshletTriangleIndices", 0, 0 },
    } };

    uint64_t totalStagingBytes = 0;
    for (auto& u : uploads) {
        u.byteSize = static_cast<uint64_t>(u.elementCount) * static_cast<uint64_t>(u.elementStride);
        if (u.byteSize == 0 || u.srcData == nullptr) {
            std::fprintf(stderr, "[DX12 ERROR] Cannot upload empty meshlet buffer.\n");
            return false;
        }
        u.stagingOffset = totalStagingBytes;
        totalStagingBytes = AlignUp(totalStagingBytes + std::max<uint64_t>(u.byteSize, 16), 16);
    }

    const D3D12MA::ALLOCATION_DESC defaultAllocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_DEFAULT,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };

    for (auto& u : uploads) {
        const D3D12_RESOURCE_DESC1 bufDesc{
            .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
            .Alignment = 0,
            .Width = u.byteSize,
            .Height = 1,
            .DepthOrArraySize = 1,
            .MipLevels = 1,
            .Format = DXGI_FORMAT_UNKNOWN,
            .SampleDesc = { 1, 0 },
            .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            .Flags = D3D12_RESOURCE_FLAG_NONE,
            .SamplerFeedbackMipRegion = { 0, 0, 0 },
        };

        const HRESULT hr = allocator->CreateResource3(
            &defaultAllocDesc,
            &bufDesc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            nullptr,
            0,
            nullptr,
            &u.target->allocation,
            IID_NULL,
            nullptr);
        if (FAILED(hr)) {
            std::fprintf(stderr, "[DX12 ERROR] CreateResource3(meshlet buffer) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
            return false;
        }
        u.target->allocation->SetName(u.debugName);
        u.target->allocation->GetResource()->SetName(u.debugName);
    }

    const D3D12_RESOURCE_DESC1 stagingDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = totalStagingBytes,
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };
    const D3D12MA::ALLOCATION_DESC stagingAllocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_UPLOAD,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };

    Microsoft::WRL::ComPtr<D3D12MA::Allocation> stagingBuffer;
    HRESULT hr = allocator->CreateResource3(
        &stagingAllocDesc,
        &stagingDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &stagingBuffer,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreateResource3(MeshletStagingBuffer) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        return false;
    }
    stagingBuffer->SetName(L"MeshletStagingUploadBuffer");
    stagingBuffer->GetResource()->SetName(L"MeshletStagingUploadBuffer");

    uint8_t* mapped = nullptr;
    const D3D12_RANGE readRange{ 0, 0 };
    hr = stagingBuffer->GetResource()->Map(0, &readRange, reinterpret_cast<void**>(&mapped));
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] Staging Map failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        return false;
    }
    for (const auto& u : uploads) {
        std::memcpy(mapped + u.stagingOffset, u.srcData, static_cast<size_t>(u.byteSize));
    }
    stagingBuffer->GetResource()->Unmap(0, nullptr);

    const bool uploaded = dx12.ExecuteImmediateCommands([&](ID3D12GraphicsCommandList10* cmdList) -> bool {
        ID3D12Resource* const srcResource = stagingBuffer->GetResource();
        std::array<D3D12_BUFFER_BARRIER, 5> barriers{};
        for (size_t i = 0; i < uploads.size(); ++i) {
            ID3D12Resource* const dstResource = uploads[i].target->allocation->GetResource();
            cmdList->CopyBufferRegion(dstResource, 0, srcResource, uploads[i].stagingOffset, uploads[i].byteSize);

            barriers[i] = D3D12_BUFFER_BARRIER{
                .SyncBefore = D3D12_BARRIER_SYNC_COPY,
                .SyncAfter = D3D12_BARRIER_SYNC_NON_PIXEL_SHADING,
                .AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST,
                .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                .pResource = dstResource,
                .Offset = 0,
                .Size = UINT64_MAX,
            };
        }

        const D3D12_BARRIER_GROUP barrierGroup{
            .Type = D3D12_BARRIER_TYPE_BUFFER,
            .NumBarriers = static_cast<UINT32>(barriers.size()),
            .pBufferBarriers = barriers.data(),
        };
        cmdList->Barrier(1, &barrierGroup);
        return true;
    });
    if (!uploaded) {
        return false;
    }

    for (auto& u : uploads) {
        const uint32_t slot = dx12.AllocateBindlessSlot();
        if (slot == Dx12Context::kInvalidDescriptorIndex) {
            std::fprintf(stderr, "[DX12 ERROR] Bindless descriptor heap exhausted for meshlet SRV.\n");
            return false;
        }
        u.target->srvIndex = slot;

        const D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{
            .Format = DXGI_FORMAT_UNKNOWN,
            .ViewDimension = D3D12_SRV_DIMENSION_BUFFER,
            .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            .Buffer = {
                .FirstElement = 0,
                .NumElements = u.elementCount,
                .StructureByteStride = u.elementStride,
                .Flags = D3D12_BUFFER_SRV_FLAG_NONE,
            },
        };
        device->CreateShaderResourceView(
            u.target->allocation->GetResource(),
            &srvDesc,
            dx12.GetBindlessCpuHandle(slot));
    }

    return true;
}

bool MeshletScene::CreatePipeline(Dx12Context& dx12) {
    const std::filesystem::path exeDir = GetExecutableDir();
    if (exeDir.empty()) {
        std::fprintf(stderr, "[DX12 ERROR] Failed to determine executable directory.\n");
        return false;
    }

    const std::filesystem::path shaderDir = exeDir / L"shaders";
    std::vector<uint8_t> asBytecode;
    std::vector<uint8_t> msBytecode;
    std::vector<uint8_t> psBytecode;
    if (!ReadShaderBytecode(shaderDir / L"meshlet.as.dxil", asBytecode) ||
        !ReadShaderBytecode(shaderDir / L"meshlet.ms.dxil", msBytecode) ||
        !ReadShaderBytecode(shaderDir / L"meshlet.ps.dxil", psBytecode)) {
        return false;
    }

    CD3DX12_DEPTH_STENCIL_DESC depthStencilDesc(CD3DX12_DEFAULT{});
    depthStencilDesc.DepthEnable = TRUE;
    depthStencilDesc.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
    depthStencilDesc.DepthFunc = D3D12_COMPARISON_FUNC_GREATER_EQUAL;
    depthStencilDesc.StencilEnable = FALSE;

    D3D12_RT_FORMAT_ARRAY rtFormats{};
    rtFormats.NumRenderTargets = 1;
    rtFormats.RTFormats[0] = dx12.GetRtvFormat();

    struct alignas(void*) MeshletPipelineStateStream {
        CD3DX12_PIPELINE_STATE_STREAM_ROOT_SIGNATURE pRootSignature;
        CD3DX12_PIPELINE_STATE_STREAM_AS AS;
        CD3DX12_PIPELINE_STATE_STREAM_MS MS;
        CD3DX12_PIPELINE_STATE_STREAM_PS PS;
        CD3DX12_PIPELINE_STATE_STREAM_BLEND_DESC BlendState;
        CD3DX12_PIPELINE_STATE_STREAM_DEPTH_STENCIL DepthStencilState;
        CD3DX12_PIPELINE_STATE_STREAM_DEPTH_STENCIL_FORMAT DSVFormat;
        CD3DX12_PIPELINE_STATE_STREAM_RASTERIZER RasterizerState;
        CD3DX12_PIPELINE_STATE_STREAM_RENDER_TARGET_FORMATS RTVFormats;
        CD3DX12_PIPELINE_STATE_STREAM_SAMPLE_DESC SampleDesc;
        CD3DX12_PIPELINE_STATE_STREAM_SAMPLE_MASK SampleMask;
    } psoStream{
        .pRootSignature = dx12.GetUniversalRootSignature(),
        .AS = D3D12_SHADER_BYTECODE{ asBytecode.data(), asBytecode.size() },
        .MS = D3D12_SHADER_BYTECODE{ msBytecode.data(), msBytecode.size() },
        .PS = D3D12_SHADER_BYTECODE{ psBytecode.data(), psBytecode.size() },
        .BlendState = CD3DX12_BLEND_DESC(CD3DX12_DEFAULT{}),
        .DepthStencilState = CD3DX12_DEPTH_STENCIL_DESC(depthStencilDesc),
        .DSVFormat = DepthBuffer::kFormat,
        .RasterizerState = CD3DX12_RASTERIZER_DESC(CD3DX12_DEFAULT{}),
        .RTVFormats = rtFormats,
        .SampleDesc = DXGI_SAMPLE_DESC{ 1, 0 },
        .SampleMask = UINT_MAX,
    };

    const D3D12_PIPELINE_STATE_STREAM_DESC streamDesc{
        .SizeInBytes = sizeof(psoStream),
        .pPipelineStateSubobjectStream = &psoStream,
    };

    const HRESULT hr = dx12.GetDevice()->CreatePipelineState(&streamDesc, IID_PPV_ARGS(&m_pipelineState));
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreatePipelineState(MeshletPSO) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        return false;
    }
    m_pipelineState->SetName(L"MeshletPipelineState");
    return true;
}
