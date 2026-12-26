#include "EternaPolyScene.hpp"

#include "Dx12Context.hpp"
#include "GpuUploader.hpp"
#include "EternaPolyClodHelpers.hpp"

#include <clusterlod.h>
#include <d3dx12.h>
#include <meshoptimizer.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <unordered_map>

namespace {

struct ClodVertexAttr {
    float nx, ny, nz;
    float u0, v0;
};

struct BuiltLocalCluster {
    int32_t refinedLocalGroup = -1;
    clodBounds bounds{};
    DirectX::XMFLOAT3 coneApex{ 0.0f, 0.0f, 0.0f };
    float coneCutoff = 1.0f;
    DirectX::XMFLOAT3 coneAxis{ 0.0f, 1.0f, 0.0f };
    std::vector<uint32_t> primVertexIndices;
    std::vector<uint8_t> localTriangles;
};

struct BuiltLocalGroup {
    int32_t depth = 0;
    clodBounds simplified{};
    uint32_t clusterOffset = 0;
    uint32_t clusterCount = 0;
};

struct BuiltPrimitiveResult {
    bool valid = false;
    std::vector<MeshletVertex> uniqueVertices;
    std::vector<BuiltLocalGroup> groups;
    std::vector<BuiltLocalCluster> clusters;
    std::vector<EternaPolyBvhNode> bvhNodes;
    uint32_t bvhLevelCount = 0;
    uint32_t bvhTreeDepth = 1;
    uint32_t rootGroupLocalIndex = UINT32_MAX;
    uint32_t lod0ClusterCount = 0;
    uint64_t sourceTriangles = 0;
};

template <typename Fn>
void RunParallelItems(size_t itemCount, const Fn& fn) {
    if (itemCount == 0) {
        return;
    }
    const uint32_t hw = std::thread::hardware_concurrency();
    const size_t threadCount = std::min(itemCount, static_cast<size_t>(std::clamp(hw == 0 ? 4u : hw, 2u, 12u)));
    if (threadCount <= 1) {
        for (size_t i = 0; i < itemCount; ++i) {
            fn(i);
        }
        return;
    }

    std::atomic<size_t> nextIndex{ 0 };
    std::vector<std::thread> workers;
    workers.reserve(threadCount);
    for (size_t t = 0; t < threadCount; ++t) {
        workers.emplace_back([&]() {
            for (;;) {
                const size_t idx = nextIndex.fetch_add(1, std::memory_order_relaxed);
                if (idx >= itemCount) {
                    break;
                }
                fn(idx);
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }
}

BuiltPrimitiveResult BuildSinglePrimitiveClod(const MeshletScene::CpuPrimitiveMesh& prim) {
    BuiltPrimitiveResult out{};
    if (prim.positions.empty() || prim.indices.size() < 3) {
        return out;
    }

    out.sourceTriangles = prim.indices.size() / 3;

    std::vector<MeshletVertex> packedVerts(prim.positions.size());
    for (size_t v = 0; v < prim.positions.size(); ++v) {
        packedVerts[v] = MeshletScene::PackVertex(
            prim.positions[v],
            prim.posOffset,
            prim.posScale,
            prim.normals[v],
            prim.tangents[v],
            prim.uv0[v],
            prim.uv1[v]);
    }

    std::vector<uint32_t> remap(packedVerts.size());
    const size_t uniqueCount = meshopt_generateVertexRemap(
        remap.data(),
        prim.indices.data(),
        prim.indices.size(),
        packedVerts.data(),
        packedVerts.size(),
        sizeof(MeshletVertex));

    std::vector<uint32_t> remappedIndices(prim.indices.size());
    meshopt_remapIndexBuffer(remappedIndices.data(), prim.indices.data(), prim.indices.size(), remap.data());

    std::vector<MeshletVertex> remappedPacked(uniqueCount);
    meshopt_remapVertexBuffer(
        remappedPacked.data(), packedVerts.data(), packedVerts.size(), sizeof(MeshletVertex), remap.data());

    std::vector<DirectX::XMFLOAT3> remappedPositions(uniqueCount);
    meshopt_remapVertexBuffer(
        remappedPositions.data(), prim.positions.data(), prim.positions.size(), sizeof(DirectX::XMFLOAT3), remap.data());

    std::vector<DirectX::XMFLOAT3> remappedNormals(uniqueCount);
    meshopt_remapVertexBuffer(
        remappedNormals.data(), prim.normals.data(), prim.normals.size(), sizeof(DirectX::XMFLOAT3), remap.data());

    std::vector<DirectX::XMFLOAT2> remappedUv0(uniqueCount);
    meshopt_remapVertexBuffer(
        remappedUv0.data(), prim.uv0.data(), prim.uv0.size(), sizeof(DirectX::XMFLOAT2), remap.data());

    meshopt_optimizeVertexCache(remappedIndices.data(), remappedIndices.data(), remappedIndices.size(), uniqueCount);
    meshopt_optimizeVertexFetchRemap(remap.data(), remappedIndices.data(), remappedIndices.size(), uniqueCount);
    meshopt_remapIndexBuffer(remappedIndices.data(), remappedIndices.data(), remappedIndices.size(), remap.data());
    meshopt_remapVertexBuffer(
        remappedPacked.data(), remappedPacked.data(), uniqueCount, sizeof(MeshletVertex), remap.data());
    meshopt_remapVertexBuffer(
        remappedPositions.data(), remappedPositions.data(), uniqueCount, sizeof(DirectX::XMFLOAT3), remap.data());
    meshopt_remapVertexBuffer(
        remappedNormals.data(), remappedNormals.data(), uniqueCount, sizeof(DirectX::XMFLOAT3), remap.data());
    meshopt_remapVertexBuffer(
        remappedUv0.data(), remappedUv0.data(), uniqueCount, sizeof(DirectX::XMFLOAT2), remap.data());

    std::vector<ClodVertexAttr> clodAttrs(uniqueCount);
    for (size_t i = 0; i < uniqueCount; ++i) {
        clodAttrs[i] = ClodVertexAttr{
            .nx = remappedNormals[i].x,
            .ny = remappedNormals[i].y,
            .nz = remappedNormals[i].z,
            .u0 = remappedUv0[i].x,
            .v0 = remappedUv0[i].y,
        };
    }

    const clodConfig cfg = eterna_poly_clod::MakeEternaPolyClodConfig();

    static constexpr float kAttributeWeights[5] = { 0.5f, 0.5f, 0.5f, 0.25f, 0.25f };
    clodMesh clodInput{};
    clodInput.indices = remappedIndices.data();
    clodInput.index_count = remappedIndices.size();
    clodInput.vertex_count = uniqueCount;
    clodInput.vertex_positions = &remappedPositions[0].x;
    clodInput.vertex_positions_stride = sizeof(DirectX::XMFLOAT3);
    clodInput.vertex_attributes = &clodAttrs[0].nx;
    clodInput.vertex_attributes_stride = sizeof(ClodVertexAttr);
    clodInput.attribute_weights = kAttributeWeights;
    clodInput.attribute_count = 5;
    // Protect both shading-normal creases (0..2) and UV0 seams (3..4) from permissive wedge welding.
    clodInput.attribute_protect_mask = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4);

    std::vector<clodGroup> rawGroups;
    uint32_t rootCount = 0;
    uint32_t lastRootGroup = UINT32_MAX;

    clodBuild(cfg, clodInput, [&](clodGroup group, const clodCluster* clusters, size_t clusterCount) -> int {
        const uint32_t localGroupIdx = static_cast<uint32_t>(rawGroups.size());
        const uint32_t clusterOffset = static_cast<uint32_t>(out.clusters.size());

        rawGroups.push_back(group);
        out.groups.push_back(BuiltLocalGroup{
            .depth = group.depth,
            .simplified = group.simplified,
            .clusterOffset = clusterOffset,
            .clusterCount = static_cast<uint32_t>(clusterCount),
        });

        if (group.simplified.error >= 1e30f) {
            ++rootCount;
            lastRootGroup = localGroupIdx;
        }

        out.clusters.reserve(out.clusters.size() + clusterCount);
        for (size_t i = 0; i < clusterCount; ++i) {
            const clodCluster& c = clusters[i];
            if (c.refined < 0) {
                ++out.lod0ClusterCount;
            }

            const size_t triCount = c.index_count / 3;
            std::vector<uint32_t> localVerts(std::max<size_t>(c.vertex_count, 1));
            std::vector<uint8_t> localTris(std::max<size_t>(c.index_count, 3));
            const size_t extractedVerts = clodLocalIndices(
                localVerts.data(),
                localTris.data(),
                c.indices,
                c.index_count);
            localVerts.resize(extractedVerts);
            localTris.resize(triCount * 3);

            const meshopt_Bounds bounds = meshopt_computeMeshletBounds(
                localVerts.data(),
                localTris.data(),
                triCount,
                &remappedPositions[0].x,
                uniqueCount,
                sizeof(DirectX::XMFLOAT3));

            BuiltLocalCluster lc{};
            lc.refinedLocalGroup = c.refined;
            lc.bounds = c.bounds;
            lc.coneApex = DirectX::XMFLOAT3{ bounds.cone_apex[0], bounds.cone_apex[1], bounds.cone_apex[2] };
            lc.coneCutoff = bounds.cone_cutoff;
            lc.coneAxis = DirectX::XMFLOAT3{ bounds.cone_axis[0], bounds.cone_axis[1], bounds.cone_axis[2] };
            lc.primVertexIndices = std::move(localVerts);
            lc.localTriangles = std::move(localTris);
            out.clusters.push_back(std::move(lc));
        }

        return static_cast<int>(localGroupIdx);
    });

    if (rawGroups.empty() || out.clusters.empty()) {
        return out;
    }

    // Replace raw QEM error estimates with conservative accumulated bidirectional Hausdorff bounds
    // before building the BVH hierarchy so both groups and BVH nodes uphold <= threshold px guarantees.
    {
        std::vector<eterna_poly_clod::ErrorGroupView> errGroups(out.groups.size());
        for (size_t gi = 0; gi < out.groups.size(); ++gi) {
            errGroups[gi] = eterna_poly_clod::ErrorGroupView{
                .clusterOffset = out.groups[gi].clusterOffset,
                .clusterCount = out.groups[gi].clusterCount,
                .reportedError = rawGroups[gi].simplified.error,
            };
        }
        std::vector<eterna_poly_clod::ErrorClusterView> errClusters(out.clusters.size());
        for (size_t ci = 0; ci < out.clusters.size(); ++ci) {
            errClusters[ci] = eterna_poly_clod::ErrorClusterView{
                .refinedGroup = out.clusters[ci].refinedLocalGroup,
                .primVertexIndices = out.clusters[ci].primVertexIndices,
                .localTriangles = out.clusters[ci].localTriangles,
            };
        }
        const std::vector<float> conservativeErrors = eterna_poly_clod::ComputeConservativeGroupErrors(
            errGroups,
            errClusters,
            remappedPositions,
            remappedNormals);
        for (size_t gi = 0; gi < out.groups.size(); ++gi) {
            rawGroups[gi].simplified.error = conservativeErrors[gi];
            out.groups[gi].simplified.error = conservativeErrors[gi];
        }
    }

    int maxDepth = 0;
    for (const clodGroup& g : rawGroups) {
        maxDepth = std::max(maxDepth, g.depth);
    }
    const size_t levelCount = static_cast<size_t>(maxDepth + 1);
    std::vector<clodNode> nodes(clodBuildHierarchyBound(rawGroups.size(), kEternaPolyBvhNodeWidth, levelCount));
    const size_t actualNodes = clodBuildHierarchy(
        nodes.data(),
        rawGroups.data(),
        rawGroups.size(),
        kEternaPolyBvhNodeWidth,
        levelCount);
    nodes.resize(actualNodes);

    out.bvhNodes.resize(actualNodes);
    for (size_t i = 0; i < actualNodes; ++i) {
        const clodNode& src = nodes[i];
        out.bvhNodes[i] = EternaPolyBvhNode{
            .center = DirectX::XMFLOAT3{ src.bounds.center[0], src.bounds.center[1], src.bounds.center[2] },
            .radius = src.bounds.radius,
            .error = src.bounds.error,
            .group = src.group,
            .childOffset = src.child_offset,
            .childCount = src.child_count,
        };
    }

    out.uniqueVertices = std::move(remappedPacked);
    out.bvhLevelCount = static_cast<uint32_t>(levelCount);

    std::vector<uint32_t> levelCounts(levelCount, 0u);
    for (const clodGroup& g : rawGroups) {
        if (g.depth >= 0 && static_cast<size_t>(g.depth) < levelCount) {
            ++levelCounts[static_cast<size_t>(g.depth)];
        }
    }
    uint32_t maxLevelGroups = 1u;
    for (uint32_t lc : levelCounts) {
        maxLevelGroups = std::max(maxLevelGroups, lc);
    }
    uint32_t treeDepth = 1u;
    for (uint32_t c = maxLevelGroups; c > 1u; c = (c + kEternaPolyBvhNodeWidth - 1u) / kEternaPolyBvhNodeWidth) {
        ++treeDepth;
    }
    out.bvhTreeDepth = treeDepth;
    out.rootGroupLocalIndex = (rootCount == 1u) ? lastRootGroup : UINT32_MAX;
    out.valid = true;
    return out;
}

float ComputeWorldBoundScale(const DirectX::XMFLOAT4X4& m) noexcept {
    const float sxSq = m.m[0][0] * m.m[0][0] + m.m[0][1] * m.m[0][1] + m.m[0][2] * m.m[0][2];
    const float sySq = m.m[1][0] * m.m[1][0] + m.m[1][1] * m.m[1][1] + m.m[1][2] * m.m[1][2];
    const float szSq = m.m[2][0] * m.m[2][0] + m.m[2][1] * m.m[2][1] + m.m[2][2] * m.m[2][2];

    const float r0r1 = m.m[0][0] * m.m[1][0] + m.m[0][1] * m.m[1][1] + m.m[0][2] * m.m[1][2];
    const float r0r2 = m.m[0][0] * m.m[2][0] + m.m[0][1] * m.m[2][1] + m.m[0][2] * m.m[2][2];
    const float r1r2 = m.m[1][0] * m.m[2][0] + m.m[1][1] * m.m[2][1] + m.m[1][2] * m.m[2][2];

    const float maxScaleSq = std::max({ sxSq, sySq, szSq });
    const float shearEps = maxScaleSq * 1e-3f + 1e-6f;
    const bool orthogonal =
        std::abs(r0r1) <= shearEps &&
        std::abs(r0r2) <= shearEps &&
        std::abs(r1r2) <= shearEps;
    return orthogonal ? std::sqrt(std::max(maxScaleSq, 1e-12f)) : std::sqrt(std::max(sxSq + sySq + szSq, 1e-12f));
}

bool CreateBufferWithSrv(
    Dx12Context& dx12,
    D3D12_HEAP_TYPE heapType,
    D3D12_RESOURCE_FLAGS flags,
    uint64_t byteSize,
    uint32_t elementCount,
    uint32_t elementStride,
    bool rawSrv,
    bool allocateUav,
    const wchar_t* debugName,
    Microsoft::WRL::ComPtr<D3D12MA::Allocation>& outAlloc,
    uint32_t& outSrvIndex,
    uint32_t& outUavIndex) {
    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();
    if (!device || !allocator || byteSize == 0) {
        return false;
    }

    const D3D12MA::ALLOCATION_DESC allocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = heapType,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    const D3D12_RESOURCE_DESC1 bufDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = byteSize,
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = flags,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    const HRESULT hr = allocator->CreateResource3(
        &allocDesc,
        &bufDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &outAlloc,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[ETERNAPOLY ERROR] CreateResource3 failed for %ls (0x%08lX)\n", debugName, static_cast<unsigned long>(hr));
        return false;
    }
    outAlloc->SetName(debugName);
    outAlloc->GetResource()->SetName(debugName);

    outSrvIndex = dx12.AllocateBindlessSlot();
    if (outSrvIndex == Dx12Context::kInvalidDescriptorIndex) {
        std::fprintf(stderr, "[ETERNAPOLY ERROR] Bindless descriptor heap exhausted for SRV.\n");
        return false;
    }

    D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{};
    srvDesc.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    if (rawSrv) {
        srvDesc.Format = DXGI_FORMAT_R32_TYPELESS;
        srvDesc.Buffer.FirstElement = 0;
        srvDesc.Buffer.NumElements = static_cast<UINT>(byteSize / 4u);
        srvDesc.Buffer.StructureByteStride = 0;
        srvDesc.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    } else {
        srvDesc.Format = DXGI_FORMAT_UNKNOWN;
        srvDesc.Buffer.FirstElement = 0;
        srvDesc.Buffer.NumElements = elementCount;
        srvDesc.Buffer.StructureByteStride = elementStride;
        srvDesc.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_NONE;
    }
    device->CreateShaderResourceView(outAlloc->GetResource(), &srvDesc, dx12.GetBindlessCpuHandle(outSrvIndex));

    if (allocateUav) {
        outUavIndex = dx12.AllocateBindlessSlot();
        if (outUavIndex == Dx12Context::kInvalidDescriptorIndex) {
            std::fprintf(stderr, "[ETERNAPOLY ERROR] Bindless descriptor heap exhausted for UAV.\n");
            return false;
        }
        D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
        uavDesc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        uavDesc.Format = rawSrv ? DXGI_FORMAT_R32_TYPELESS : DXGI_FORMAT_UNKNOWN;
        uavDesc.Buffer.FirstElement = 0;
        uavDesc.Buffer.NumElements = rawSrv ? static_cast<UINT>(byteSize / 4u) : elementCount;
        uavDesc.Buffer.StructureByteStride = rawSrv ? 0 : elementStride;
        uavDesc.Buffer.CounterOffsetInBytes = 0;
        uavDesc.Buffer.Flags = rawSrv ? D3D12_BUFFER_UAV_FLAG_RAW : D3D12_BUFFER_UAV_FLAG_NONE;
        device->CreateUnorderedAccessView(outAlloc->GetResource(), nullptr, &uavDesc, dx12.GetBindlessCpuHandle(outUavIndex));
    }

    return true;
}

} // namespace

EternaPolyScene::~EternaPolyScene() {
    m_primInfoBuffer.allocation.Reset();
    m_bvhNodesBuffer.allocation.Reset();
    m_groupsBuffer.allocation.Reset();
    m_clustersBuffer.allocation.Reset();
    m_materialsBuffer.allocation.Reset();
    m_instancesBuffer.allocation.Reset();
    m_pagePoolBuffer.allocation.Reset();
    m_pageTableBuffer.allocation.Reset();
    m_groupResidencyBuffer.allocation.Reset();
    m_pageRequestsBuffer.allocation.Reset();
    for (uint32_t i = 0; i < kReadbackFrames; ++i) {
        if (m_requestReadbackAllocations[i] && m_requestReadbackMapped[i]) {
            const D3D12_RANGE writtenRange{ 0, 0 };
            m_requestReadbackAllocations[i]->GetResource()->Unmap(0, &writtenRange);
            m_requestReadbackMapped[i] = nullptr;
        }
        m_requestReadbackAllocations[i].Reset();
        if (m_streamStagingAllocations[i] && m_streamStagingMapped[i]) {
            m_streamStagingAllocations[i]->GetResource()->Unmap(0, nullptr);
            m_streamStagingMapped[i] = nullptr;
        }
        m_streamStagingAllocations[i].Reset();
    }
}

bool EternaPolyScene::BuildEternaPolySceneData(
    const MeshletScene::CpuSceneData& cpuScene,
    uint32_t stressGridSize,
    BuiltSceneData& outData) {
    outData = BuiltSceneData{};
    if (cpuScene.primitives.empty() || cpuScene.instances.empty() || cpuScene.materials.empty()) {
        return false;
    }

    outData.materials = cpuScene.materials;

    // 1. Build CLOD + BVH for all unique primitives in parallel.
    const size_t primCount = cpuScene.primitives.size();
    std::vector<BuiltPrimitiveResult> primResults(primCount);
    RunParallelItems(primCount, [&](size_t idx) {
        primResults[idx] = BuildSinglePrimitiveClod(cpuScene.primitives[idx]);
    });

    // 2. Merge primitive metadata into flat global buffers.
    outData.primInfos.resize(primCount);
    std::vector<uint32_t> groupOwnerPrim;

    for (size_t primIdx = 0; primIdx < primCount; ++primIdx) {
        const BuiltPrimitiveResult& pr = primResults[primIdx];
        if (!pr.valid) {
            outData.primInfos[primIdx] = EternaPolyPrimitiveInfo{
                .bvhNodeOffset = 0,
                .bvhLevelCount = 0,
                .groupOffset = 0,
                .groupCount = 0,
                .clusterOffset = 0,
                .clusterCount = 0,
                .rootGroupIndex = UINT32_MAX,
                .pad = 0,
            };
            continue;
        }

        const uint32_t bvhOffset = static_cast<uint32_t>(outData.bvhNodes.size());
        const uint32_t groupOffset = static_cast<uint32_t>(outData.groups.size());
        const uint32_t clusterOffset = static_cast<uint32_t>(outData.clusters.size());

        outData.maxDagLevels = std::max(outData.maxDagLevels, pr.bvhLevelCount);
        outData.maxBvhTreeDepth = std::max(outData.maxBvhTreeDepth, pr.bvhTreeDepth);
        outData.lod0ClusterCount += pr.lod0ClusterCount;
        outData.sourceUniqueTriangles += pr.sourceTriangles;

        outData.bvhNodes.reserve(outData.bvhNodes.size() + pr.bvhNodes.size());
        for (const EternaPolyBvhNode& n : pr.bvhNodes) {
            EternaPolyBvhNode gn = n;
            if (gn.group >= 0) {
                gn.group += static_cast<int32_t>(groupOffset);
            } else {
                gn.childOffset += bvhOffset;
            }
            outData.bvhNodes.push_back(gn);
        }

        outData.groups.reserve(outData.groups.size() + pr.groups.size());
        groupOwnerPrim.reserve(outData.groups.size() + pr.groups.size());
        for (const BuiltLocalGroup& lg : pr.groups) {
            outData.groups.push_back(EternaPolyGroup{
                .center = DirectX::XMFLOAT3{ lg.simplified.center[0], lg.simplified.center[1], lg.simplified.center[2] },
                .radius = lg.simplified.radius,
                .error = lg.simplified.error,
                .clusterOffset = clusterOffset + lg.clusterOffset,
                .clusterCountAndDepth =
                    (lg.clusterCount & 0xFFFFu) | ((static_cast<uint32_t>(lg.depth) & 0xFFFFu) << 16u),
                .pageId = 0,
            });
            groupOwnerPrim.push_back(static_cast<uint32_t>(primIdx));
        }

        outData.clusters.reserve(outData.clusters.size() + pr.clusters.size());
        for (size_t ci = 0; ci < pr.clusters.size(); ++ci) {
            const BuiltLocalCluster& lc = pr.clusters[ci];
            const uint32_t vertCount = static_cast<uint32_t>(lc.primVertexIndices.size());
            const uint32_t triCount = static_cast<uint32_t>(lc.localTriangles.size() / 3);
            assert(vertCount <= kEternaPolyMaxVerticesPerCluster);
            assert(triCount <= kEternaPolyMaxTrianglesPerCluster);

            // Find depth from parent group later; temporarily set 0, filled below.
            outData.clusters.push_back(EternaPolyCluster{
                .center = DirectX::XMFLOAT3{ lc.bounds.center[0], lc.bounds.center[1], lc.bounds.center[2] },
                .radius = lc.bounds.radius,
                .coneApex = lc.coneApex,
                .coneCutoff = lc.coneCutoff,
                .coneAxis = lc.coneAxis,
                .refinedGroup = (lc.refinedLocalGroup >= 0)
                    ? (static_cast<int32_t>(groupOffset) + lc.refinedLocalGroup)
                    : -1,
                .pageId = 0,
                .countsAndDepth = (vertCount & 0xFFu) | ((triCount & 0xFFu) << 8u),
                .pageVertIdxByteOffset = 0,
                .pageTriByteOffset = 0,
            });
        }

        outData.primInfos[primIdx] = EternaPolyPrimitiveInfo{
            .bvhNodeOffset = bvhOffset,
            .bvhLevelCount = pr.bvhLevelCount,
            .groupOffset = groupOffset,
            .groupCount = static_cast<uint32_t>(pr.groups.size()),
            .clusterOffset = clusterOffset,
            .clusterCount = static_cast<uint32_t>(pr.clusters.size()),
            .rootGroupIndex = (pr.rootGroupLocalIndex != UINT32_MAX)
                ? (groupOffset + pr.rootGroupLocalIndex)
                : UINT32_MAX,
            .pad = 0,
        };
    }

    if (outData.groups.empty() || outData.clusters.empty()) {
        return false;
    }

    // Fill cluster depth from owning group & build DAG parent map (groupParents[childGroup] = { parentGroups }).
    const uint32_t totalGroups = static_cast<uint32_t>(outData.groups.size());
    outData.groupParents.resize(totalGroups);
    for (uint32_t g = 0; g < totalGroups; ++g) {
        const EternaPolyGroup& grp = outData.groups[g];
        const uint32_t cOff = grp.clusterOffset;
        const uint32_t cCount = grp.clusterCountAndDepth & 0xFFFFu;
        const uint32_t depth = (grp.clusterCountAndDepth >> 16u) & 0xFFFFu;
        for (uint32_t i = 0; i < cCount; ++i) {
            EternaPolyCluster& cl = outData.clusters[cOff + i];
            cl.countsAndDepth = (cl.countsAndDepth & 0xFFFFu) | ((depth & 0xFFu) << 16u);
            if (cl.refinedGroup >= 0) {
                auto& parents = outData.groupParents[static_cast<size_t>(cl.refinedGroup)];
                if (std::find(parents.begin(), parents.end(), g) == parents.end()) {
                    parents.push_back(g);
                }
            }
        }
    }

    // 3. Partition groups into 128 KB Virtual Geometry Pages.
    //    - Root groups (groupParents[g].empty()) are packed into Pinned Root Pages.
    //    - Non-root groups are grouped by (depth DESC, primIdx ASC, groupIdx ASC) so pages form a strict acyclic DAG.
    std::vector<uint32_t> rootGroups;
    std::vector<uint32_t> streamGroups;
    rootGroups.reserve(totalGroups / 8 + 1);
    streamGroups.reserve(totalGroups);

    for (uint32_t g = 0; g < totalGroups; ++g) {
        if (outData.groupParents[g].empty()) {
            rootGroups.push_back(g);
        } else {
            streamGroups.push_back(g);
        }
    }

    std::sort(streamGroups.begin(), streamGroups.end(), [&](uint32_t a, uint32_t b) {
        const uint32_t da = (outData.groups[a].clusterCountAndDepth >> 16u) & 0xFFFFu;
        const uint32_t db = (outData.groups[b].clusterCountAndDepth >> 16u) & 0xFFFFu;
        if (da != db) {
            return da > db; // coarsest depths first
        }
        const uint32_t pa = groupOwnerPrim[a];
        const uint32_t pb = groupOwnerPrim[b];
        if (pa != pb) {
            return pa < pb;
        }
        return a < b;
    });

    auto packPageList = [&](const std::vector<uint32_t>& groupList, bool isRootBatch, bool splitOnDepthChange) -> bool {
        size_t cursor = 0;
        while (cursor < groupList.size()) {
            const uint32_t pageId = static_cast<uint32_t>(outData.pagePayloads.size());
            const uint32_t batchDepth = (outData.groups[groupList[cursor]].clusterCountAndDepth >> 16u) & 0xFFFFu;

            std::vector<uint32_t> chosenGroups;
            std::vector<MeshletVertex> pageVertices;
            std::unordered_map<uint64_t, uint16_t> vertDedup;
            size_t indexRegionBytes = 0;

            while (cursor < groupList.size()) {
                const uint32_t g = groupList[cursor];
                const uint32_t depth = (outData.groups[g].clusterCountAndDepth >> 16u) & 0xFFFFu;
                if (splitOnDepthChange && depth != batchDepth) {
                    break;
                }

                const uint32_t primIdx = groupOwnerPrim[g];
                const BuiltPrimitiveResult& pr = primResults[primIdx];
                const EternaPolyPrimitiveInfo& pi = outData.primInfos[primIdx];
                const EternaPolyGroup& grp = outData.groups[g];
                const uint32_t cCount = grp.clusterCountAndDepth & 0xFFFFu;

                // Estimate incremental bytes for group g
                size_t extraVerts = 0;
                size_t extraIdxBytes = 0;
                std::vector<uint64_t> tempNewVertKeys;
                for (uint32_t ci = 0; ci < cCount; ++ci) {
                    const uint32_t localClusterIdx = (grp.clusterOffset - pi.clusterOffset) + ci;
                    const BuiltLocalCluster& lc = pr.clusters[localClusterIdx];
                    const size_t vc = lc.primVertexIndices.size();
                    const size_t tc = lc.localTriangles.size() / 3;
                    extraIdxBytes += ((vc * 2u + 3u) & ~3u) + tc * 4u;

                    for (uint32_t pv : lc.primVertexIndices) {
                        const uint64_t key = (static_cast<uint64_t>(primIdx) << 32u) | static_cast<uint64_t>(pv);
                        if (!vertDedup.contains(key) &&
                            std::find(tempNewVertKeys.begin(), tempNewVertKeys.end(), key) == tempNewVertKeys.end()) {
                            tempNewVertKeys.push_back(key);
                            ++extraVerts;
                        }
                    }
                }

                const size_t candidateTotalBytes =
                    (pageVertices.size() + extraVerts) * sizeof(MeshletVertex) +
                    indexRegionBytes + extraIdxBytes;
                if (candidateTotalBytes > kEternaPolyPageSizeBytes) {
                    if (chosenGroups.empty()) {
                        std::fprintf(stderr, "[ETERNAPOLY ERROR] Single group %u exceeds page size (%zu > %u bytes).\n",
                            g, candidateTotalBytes, kEternaPolyPageSizeBytes);
                        return false;
                    }
                    break;
                }

                // Commit group g into this page
                chosenGroups.push_back(g);
                indexRegionBytes += extraIdxBytes;
                for (uint64_t key : tempNewVertKeys) {
                    const uint32_t pIdx = static_cast<uint32_t>(key >> 32u);
                    const uint32_t vIdx = static_cast<uint32_t>(key & 0xFFFFFFFFu);
                    const uint16_t pageLocalIdx = static_cast<uint16_t>(pageVertices.size());
                    vertDedup.emplace(key, pageLocalIdx);
                    pageVertices.push_back(primResults[pIdx].uniqueVertices[vIdx]);
                }
                ++cursor;
            }

            // Serialize page payload: [MeshletVertex[]][ClusterVertIdx_u16[] + Tri_u32[] ...]
            const uint32_t vertRegionBytes = static_cast<uint32_t>(pageVertices.size() * sizeof(MeshletVertex));
            std::vector<uint8_t> payload(vertRegionBytes + indexRegionBytes, 0);
            if (vertRegionBytes > 0) {
                std::memcpy(payload.data(), pageVertices.data(), vertRegionBytes);
            }

            uint32_t writeCursor = vertRegionBytes;
            for (uint32_t g : chosenGroups) {
                EternaPolyGroup& grp = outData.groups[g];
                grp.pageId = pageId;
                const uint32_t primIdx = groupOwnerPrim[g];
                const BuiltPrimitiveResult& pr = primResults[primIdx];
                const EternaPolyPrimitiveInfo& pi = outData.primInfos[primIdx];
                const uint32_t cCount = grp.clusterCountAndDepth & 0xFFFFu;

                for (uint32_t ci = 0; ci < cCount; ++ci) {
                    const uint32_t globalClusterIdx = grp.clusterOffset + ci;
                    const uint32_t localClusterIdx = globalClusterIdx - pi.clusterOffset;
                    const BuiltLocalCluster& lc = pr.clusters[localClusterIdx];
                    EternaPolyCluster& cl = outData.clusters[globalClusterIdx];

                    cl.pageId = pageId;
                    cl.pageVertIdxByteOffset = writeCursor;
                    for (size_t vi = 0; vi < lc.primVertexIndices.size(); ++vi) {
                        const uint64_t key =
                            (static_cast<uint64_t>(primIdx) << 32u) | static_cast<uint64_t>(lc.primVertexIndices[vi]);
                        const uint16_t localV = vertDedup.at(key);
                        std::memcpy(payload.data() + writeCursor + vi * 2u, &localV, sizeof(uint16_t));
                    }
                    writeCursor += static_cast<uint32_t>((lc.primVertexIndices.size() * 2u + 3u) & ~3u);

                    cl.pageTriByteOffset = writeCursor;
                    const size_t triCount = lc.localTriangles.size() / 3u;
                    for (size_t t = 0; t < triCount; ++t) {
                        const uint32_t packedTri =
                            static_cast<uint32_t>(lc.localTriangles[t * 3u + 0u]) |
                            (static_cast<uint32_t>(lc.localTriangles[t * 3u + 1u]) << 8u) |
                            (static_cast<uint32_t>(lc.localTriangles[t * 3u + 2u]) << 16u);
                        std::memcpy(payload.data() + writeCursor + t * 4u, &packedTri, sizeof(uint32_t));
                    }
                    writeCursor += static_cast<uint32_t>(triCount * 4u);
                }
            }
            assert(writeCursor == payload.size());
            outData.pagePayloads.push_back(std::move(payload));
            outData.pageGroups.push_back(std::move(chosenGroups));
            outData.pageIsRoot.push_back(isRootBatch);
        }
        return true;
    };

    if (!packPageList(rootGroups, true, false) || !packPageList(streamGroups, false, true)) {
        return false;
    }

    // Build pageParentPages and pageChildPages DAG edges.
    const uint32_t totalPages = static_cast<uint32_t>(outData.pagePayloads.size());
    outData.pageParentPages.resize(totalPages);
    outData.pageChildPages.resize(totalPages);
    for (uint32_t p = 0; p < totalPages; ++p) {
        for (uint32_t g : outData.pageGroups[p]) {
            for (uint32_t parentG : outData.groupParents[g]) {
                const uint32_t parentPage = outData.groups[parentG].pageId;
                if (parentPage != p) {
                    auto& parents = outData.pageParentPages[p];
                    if (std::find(parents.begin(), parents.end(), parentPage) == parents.end()) {
                        parents.push_back(parentPage);
                    }
                    auto& children = outData.pageChildPages[parentPage];
                    if (std::find(children.begin(), children.end(), p) == children.end()) {
                        children.push_back(p);
                    }
                }
            }
        }
    }

    // 4. Build base instances & compute single-copy world bounds (for stress-grid spacing).
    std::vector<EternaPolyInstanceData> baseInstances;
    baseInstances.reserve(cpuScene.instances.size());

    DirectX::XMFLOAT3 minWorld{
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max()
    };
    DirectX::XMFLOAT3 maxWorld{
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest()
    };

    uint64_t baseInstancedTris = 0;
    for (const MeshletScene::CpuInstance& ci : cpuScene.instances) {
        if (ci.primitiveIndex >= primCount || !primResults[ci.primitiveIndex].valid) {
            continue;
        }
        const MeshletScene::CpuPrimitiveMesh& prim = cpuScene.primitives[ci.primitiveIndex];
        const EternaPolyPrimitiveInfo& pi = outData.primInfos[ci.primitiveIndex];
        const uint32_t matFlags = cpuScene.materials[ci.materialIndex].flags;

        uint32_t instFlags = kEternaPolyInstanceFlagNone;
        if (ci.flipWinding) {
            instFlags |= kEternaPolyInstanceFlagFlipWinding;
        }
        if ((matFlags & kMaterialFlagDoubleSided) != 0u) {
            instFlags |= kEternaPolyInstanceFlagDoubleSided;
        }
        if ((matFlags & kMaterialFlagAlphaBlend) != 0u) {
            instFlags |= kEternaPolyInstanceFlagAlphaBlend;
        } else if ((matFlags & kMaterialFlagAlphaMask) != 0u) {
            instFlags |= kEternaPolyInstanceFlagAlphaMask;
        }

        // Precompute orthogonality & uniform-scale check for cone culling (mirrors shader check).
        {
            const auto& m = ci.worldMatrix.m;
            const float sxSq = m[0][0] * m[0][0] + m[0][1] * m[0][1] + m[0][2] * m[0][2];
            const float sySq = m[1][0] * m[1][0] + m[1][1] * m[1][1] + m[1][2] * m[1][2];
            const float szSq = m[2][0] * m[2][0] + m[2][1] * m[2][1] + m[2][2] * m[2][2];
            const float r0r1 = m[0][0] * m[1][0] + m[0][1] * m[1][1] + m[0][2] * m[1][2];
            const float r0r2 = m[0][0] * m[2][0] + m[0][1] * m[2][1] + m[0][2] * m[2][2];
            const float r1r2 = m[1][0] * m[2][0] + m[1][1] * m[2][1] + m[1][2] * m[2][2];
            const float minScale = std::sqrt(std::max(std::min({ sxSq, sySq, szSq }), 0.0f));
            const float maxScaleSq = std::max({ sxSq, sySq, szSq });
            const float maxScale = std::sqrt(maxScaleSq);
            const float shearEps = maxScaleSq * 1e-3f + 1e-6f;
            const bool isOrthogonal =
                std::abs(r0r1) <= shearEps &&
                std::abs(r0r2) <= shearEps &&
                std::abs(r1r2) <= shearEps;
            if (isOrthogonal && (maxScale <= minScale * 1.01f)) {
                instFlags |= kEternaPolyInstanceFlagUniformScale;
            }
        }

        // Compute conservative local bounding sphere from primitive AABB
        const DirectX::XMFLOAT3 localCenter{
            prim.posOffset.x + 0.5f * prim.posScale.x,
            prim.posOffset.y + 0.5f * prim.posScale.y,
            prim.posOffset.z + 0.5f * prim.posScale.z,
        };
        const float localRadius = 0.5f * std::sqrt(
            prim.posScale.x * prim.posScale.x +
            prim.posScale.y * prim.posScale.y +
            prim.posScale.z * prim.posScale.z);

        const DirectX::XMMATRIX worldMat = DirectX::XMLoadFloat4x4(&ci.worldMatrix);
        const DirectX::XMVECTOR wcVec = DirectX::XMVector3TransformCoord(
            DirectX::XMLoadFloat3(&localCenter), worldMat);
        DirectX::XMFLOAT3 worldCenter{};
        DirectX::XMStoreFloat3(&worldCenter, wcVec);

        const float boundScale = ComputeWorldBoundScale(ci.worldMatrix);
        const float worldRadius = localRadius * boundScale;

        for (uint32_t corner = 0; corner < 8u; ++corner) {
            const DirectX::XMFLOAT3 lc{
                prim.posOffset.x + ((corner & 1u) ? prim.posScale.x : 0.0f),
                prim.posOffset.y + ((corner & 2u) ? prim.posScale.y : 0.0f),
                prim.posOffset.z + ((corner & 4u) ? prim.posScale.z : 0.0f),
            };
            const DirectX::XMVECTOR wcv = DirectX::XMVector3TransformCoord(DirectX::XMLoadFloat3(&lc), worldMat);
            DirectX::XMFLOAT3 wcf{};
            DirectX::XMStoreFloat3(&wcf, wcv);
            minWorld.x = std::min(minWorld.x, wcf.x);
            minWorld.y = std::min(minWorld.y, wcf.y);
            minWorld.z = std::min(minWorld.z, wcf.z);
            maxWorld.x = std::max(maxWorld.x, wcf.x);
            maxWorld.y = std::max(maxWorld.y, wcf.y);
            maxWorld.z = std::max(maxWorld.z, wcf.z);
        }

        baseInstances.push_back(EternaPolyInstanceData{
            .worldMatrix = ci.worldMatrix,
            .normalMatrix = ci.normalMatrix,
            .posOffset = prim.posOffset,
            .materialIndex = ci.materialIndex,
            .posScale = prim.posScale,
            .flags = instFlags,
            .worldCenter = worldCenter,
            .worldRadius = worldRadius,
            .primitiveIndex = ci.primitiveIndex,
            .boundScale = boundScale,
            .pad = {},
        });
        baseInstancedTris += primResults[ci.primitiveIndex].sourceTriangles;
        static_cast<void>(pi);
    }

    if (baseInstances.empty()) {
        return false;
    }

    const uint32_t gridN = std::max(1u, stressGridSize);
    const float spanX = std::max(maxWorld.x - minWorld.x, 1.0f) * 1.15f;
    const float spanZ = std::max(maxWorld.z - minWorld.z, 1.0f) * 1.15f;

    outData.instances.reserve(baseInstances.size() * gridN * gridN);
    DirectX::XMFLOAT3 totalMinWorld = minWorld;
    DirectX::XMFLOAT3 totalMaxWorld = maxWorld;

    for (uint32_t gz = 0; gz < gridN; ++gz) {
        for (uint32_t gx = 0; gx < gridN; ++gx) {
            const float ox = (static_cast<float>(gx) - 0.5f * static_cast<float>(gridN - 1)) * spanX;
            const float oz = (static_cast<float>(gz) - 0.5f * static_cast<float>(gridN - 1)) * spanZ;
            const DirectX::XMMATRIX offsetMat = DirectX::XMMatrixTranslation(ox, 0.0f, oz);

            for (const EternaPolyInstanceData& base : baseInstances) {
                EternaPolyInstanceData inst = base;
                if (gridN > 1u) {
                    const DirectX::XMMATRIX w = DirectX::XMMatrixMultiply(
                        DirectX::XMLoadFloat4x4(&base.worldMatrix),
                        offsetMat);
                    DirectX::XMStoreFloat4x4(&inst.worldMatrix, w);
                    inst.worldCenter.x += ox;
                    inst.worldCenter.z += oz;
                }
                outData.instances.push_back(inst);
                totalMinWorld.x = std::min(totalMinWorld.x, inst.worldCenter.x - inst.worldRadius);
                totalMinWorld.y = std::min(totalMinWorld.y, inst.worldCenter.y - inst.worldRadius);
                totalMinWorld.z = std::min(totalMinWorld.z, inst.worldCenter.z - inst.worldRadius);
                totalMaxWorld.x = std::max(totalMaxWorld.x, inst.worldCenter.x + inst.worldRadius);
                totalMaxWorld.y = std::max(totalMaxWorld.y, inst.worldCenter.y + inst.worldRadius);
                totalMaxWorld.z = std::max(totalMaxWorld.z, inst.worldCenter.z + inst.worldRadius);
            }

            if (outData.lights.size() < LocalLightSystem::kMaxLocalLights) {
                const uint64_t cellIdOffset = (static_cast<uint64_t>(gz) * gridN + gx) << 32u;
                for (const CpuLocalLight& baseLight : cpuScene.lights) {
                    if (outData.lights.size() >= LocalLightSystem::kMaxLocalLights) {
                        break;
                    }
                    CpuLocalLight cloned = baseLight;
                    cloned.stableId = cellIdOffset | (baseLight.stableId & 0xFFFFFFFFull);
                    cloned.position.x += ox;
                    cloned.position.z += oz;
                    outData.lights.push_back(cloned);
                }
            }
        }
    }

    outData.totalInstancedTriangles = baseInstancedTris * static_cast<uint64_t>(gridN) * static_cast<uint64_t>(gridN);
    uint64_t alphaBlendClusterUpperBound = 0;
    for (const EternaPolyInstanceData& inst : outData.instances) {
        if ((inst.flags & kEternaPolyInstanceFlagAlphaBlend) != 0u) {
            alphaBlendClusterUpperBound += primResults[inst.primitiveIndex].lod0ClusterCount;
        }
    }
    outData.maxAlphaBlendClusters = static_cast<uint32_t>(
        std::min<uint64_t>(alphaBlendClusterUpperBound, std::numeric_limits<uint32_t>::max()));
    outData.boundsCenter = DirectX::XMFLOAT3{
        0.5f * (totalMinWorld.x + totalMaxWorld.x),
        0.5f * (totalMinWorld.y + totalMaxWorld.y),
        0.5f * (totalMinWorld.z + totalMaxWorld.z),
    };
    const float dx = 0.5f * (totalMaxWorld.x - totalMinWorld.x);
    const float dy = 0.5f * (totalMaxWorld.y - totalMinWorld.y);
    const float dz = 0.5f * (totalMaxWorld.z - totalMinWorld.z);
    outData.boundsRadius = std::max(std::sqrt(dx * dx + dy * dy + dz * dz), 0.01f);
    return true;
}

bool EternaPolyScene::Initialize(
    Dx12Context& dx12,
    const std::filesystem::path& scenePath,
    const EternaPolySceneBuildOptions& options,
    const LoadingProgressFn& onProgress,
    MeshletScene::CpuSceneData* outCpuScene) {
    static_cast<void>(dx12.WaitForGpu());
    static_cast<void>(dx12.GetGpuUploader().Flush());
    Shutdown(dx12);
    dx12.GetTextureManager().ClearSceneTextures(dx12);

    auto cleanupOnFailure = [&]() {
        static_cast<void>(dx12.WaitForGpu());
        static_cast<void>(dx12.GetGpuUploader().Flush());
        Shutdown(dx12);
        dx12.GetTextureManager().ClearSceneTextures(dx12);
    };

    MeshletScene::CpuSceneData cpuScene{};
    if (!scenePath.empty()) {
        if (onProgress) {
            onProgress(0.15f, "Loading glTF scene & decoding textures...");
        }
        if (!MeshletScene::LoadGltfScene(dx12, scenePath, cpuScene)) {
            cleanupOnFailure();
            return false;
        }
        std::fprintf(
            stderr,
            "[ETERNAPOLY] Loaded glTF '%s': %zu material(s), %zu unique primitive(s), %zu base instance(s).\n",
            scenePath.string().c_str(),
            cpuScene.materials.size(),
            cpuScene.primitives.size(),
            cpuScene.instances.size());
        std::fflush(stderr);
    } else {
        if (onProgress) {
            onProgress(0.15f, "Generating procedural geometry...");
        }
        const uint32_t subdiv = std::clamp(options.proceduralSubdivisions, 1u, 8u);
        cpuScene = MeshletScene::BuildProceduralIcosphere(dx12, subdiv);
        std::fprintf(
            stderr,
            "[ETERNAPOLY] Generated procedural icosphere (subdiv %u): %zu vertices, %zu triangles.\n",
            subdiv,
            cpuScene.primitives[0].positions.size(),
            cpuScene.primitives[0].indices.size() / 3);
        std::fflush(stderr);
    }

    if (onProgress) {
        onProgress(0.45f, "Building EternaPoly CLOD DAG & virtual geometry pages...");
    }
    BuiltSceneData builtData{};
    if (!BuildEternaPolySceneData(cpuScene, options.stressGridSize, builtData)) {
        std::fprintf(stderr, "[ETERNAPOLY ERROR] Failed to build EternaPoly CLOD DAG & Virtual Pages.\n");
        cleanupOnFailure();
        return false;
    }

    m_boundsCenter = builtData.boundsCenter;
    m_boundsRadius = builtData.boundsRadius;
    m_instanceCount = static_cast<uint32_t>(builtData.instances.size());
    m_uniqueClusterCount = static_cast<uint32_t>(builtData.clusters.size());
    m_lod0ClusterCount = builtData.lod0ClusterCount;
    m_groupCount = static_cast<uint32_t>(builtData.groups.size());
    m_bvhNodeCount = static_cast<uint32_t>(builtData.bvhNodes.size());
    m_maxDagLevels = builtData.maxDagLevels;
    m_maxBvhTreeDepth = builtData.maxBvhTreeDepth;
    m_maxAlphaBlendClusters = builtData.maxAlphaBlendClusters;
    m_sourceUniqueTriangles = builtData.sourceUniqueTriangles;
    m_totalInstancedTriangles = builtData.totalInstancedTriangles;
    m_sceneLights = std::move(builtData.lights);

    if (onProgress) {
        onProgress(0.75f, "Uploading EternaPoly GPU buffers & page pool...");
    }
    if (!CreateAndUploadBuffers(dx12, std::move(builtData), options)) {
        cleanupOnFailure();
        return false;
    }

    if (onProgress) {
        onProgress(0.86f, "Submitting GPU copy commands...");
    }
    if (!dx12.GetGpuUploader().Submit()) {
        cleanupOnFailure();
        return false;
    }

    if (outCpuScene) {
        *outCpuScene = std::move(cpuScene);
    }

    std::fprintf(
        stderr,
        "[ETERNAPOLY] Built %u cluster(s) (%u LOD0) in %u group(s) across %u DAG level(s), %u BVH node(s), %u page(s) (pool: %u/%u slots = %.1f MB), %llu total virtual tris, %zu local light(s).\n",
        m_uniqueClusterCount,
        m_lod0ClusterCount,
        m_groupCount,
        m_maxDagLevels,
        m_bvhNodeCount,
        m_totalPages,
        m_streamingStats.residentPages,
        m_physicalSlotCount,
        static_cast<double>(m_streamingStats.poolCapacityBytes) / (1024.0 * 1024.0),
        static_cast<unsigned long long>(m_totalInstancedTriangles),
        m_sceneLights.size());
    std::fflush(stderr);
    return true;
}

bool EternaPolyScene::CreateAndUploadBuffers(
    Dx12Context& dx12,
    BuiltSceneData&& builtData,
    const EternaPolySceneBuildOptions& options) {
    GpuUploader& uploader = dx12.GetGpuUploader();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();
    if (!allocator) {
        return false;
    }

    m_cpuPagePayloads = std::move(builtData.pagePayloads);
    m_pageGroups = std::move(builtData.pageGroups);
    m_pageParentPages = std::move(builtData.pageParentPages);
    m_pageChildPages = std::move(builtData.pageChildPages);
    m_groupParents = std::move(builtData.groupParents);
    m_pageIsRoot = std::move(builtData.pageIsRoot);

    m_totalPages = static_cast<uint32_t>(m_cpuPagePayloads.size());
    uint32_t pinnedCount = 0;
    for (bool isRoot : m_pageIsRoot) {
        if (isRoot) {
            ++pinnedCount;
        }
    }

    const uint32_t budgetPages = std::max<uint32_t>(1u, (options.vramBudgetMb * 1024u * 1024u) / kEternaPolyPageSizeBytes);
    // Ensure all pinned root pages plus at least a small streaming scratch pool fit.
    m_physicalSlotCount = std::min(m_totalPages, std::max(budgetPages, pinnedCount + 4u));
    if (m_physicalSlotCount < pinnedCount) {
        m_physicalSlotCount = pinnedCount;
    }

    m_pageTableCpu.assign(m_totalPages, kEternaPolyInvalidPageSlot);
    m_groupResidencyCpu.assign(m_groupCount, 0u);
    m_pageLastUsedFrame.assign(m_totalPages, 0u);
    m_pageResidentChildRefCount.assign(m_totalPages, 0u);
    m_freePhysicalSlots.clear();
    m_freePhysicalSlots.reserve(m_physicalSlotCount);
    for (uint32_t s = m_physicalSlotCount; s > 0; --s) {
        m_freePhysicalSlots.push_back(s - 1u);
    }
    m_pendingFreeSlots.clear();
    m_frameNumber = 1;
    m_requestsInitializedForClear = false;

    auto createAndUploadStatic = [&](
        GpuBuffer& dst,
        const void* srcData,
        uint32_t count,
        uint32_t stride,
        const wchar_t* name) -> bool {
        const uint64_t byteSize = static_cast<uint64_t>(count) * static_cast<uint64_t>(stride);
        if (!CreateBufferWithSrv(
                dx12,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_FLAG_NONE,
                byteSize,
                count,
                stride,
                false,
                false,
                name,
                dst.allocation,
                dst.srvIndex,
                dst.uavIndex)) {
            return false;
        }
        return uploader.UploadBuffer(dst.allocation->GetResource(), srcData, byteSize);
    };

    if (!createAndUploadStatic(m_primInfoBuffer, builtData.primInfos.data(), static_cast<uint32_t>(builtData.primInfos.size()), sizeof(EternaPolyPrimitiveInfo), L"EternaPolyPrimInfo") ||
        !createAndUploadStatic(m_bvhNodesBuffer, builtData.bvhNodes.data(), static_cast<uint32_t>(builtData.bvhNodes.size()), sizeof(EternaPolyBvhNode), L"EternaPolyBvhNodes") ||
        !createAndUploadStatic(m_groupsBuffer, builtData.groups.data(), static_cast<uint32_t>(builtData.groups.size()), sizeof(EternaPolyGroup), L"EternaPolyGroups") ||
        !createAndUploadStatic(m_clustersBuffer, builtData.clusters.data(), static_cast<uint32_t>(builtData.clusters.size()), sizeof(EternaPolyCluster), L"EternaPolyClusters") ||
        !createAndUploadStatic(m_materialsBuffer, builtData.materials.data(), static_cast<uint32_t>(builtData.materials.size()), sizeof(MaterialData), L"EternaPolyMaterials") ||
        !createAndUploadStatic(m_instancesBuffer, builtData.instances.data(), static_cast<uint32_t>(builtData.instances.size()), sizeof(EternaPolyInstanceData), L"EternaPolyInstances")) {
        return false;
    }

    const uint64_t poolBytes = static_cast<uint64_t>(m_physicalSlotCount) * static_cast<uint64_t>(kEternaPolyPageSizeBytes);
    if (!CreateBufferWithSrv(
            dx12,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_NONE,
            poolBytes,
            static_cast<uint32_t>(poolBytes / 4u),
            4u,
            true,
            false,
            L"EternaPolyVirtualPagePool",
            m_pagePoolBuffer.allocation,
            m_pagePoolBuffer.srvIndex,
            m_pagePoolBuffer.uavIndex)) {
        return false;
    }

    if (!CreateBufferWithSrv(
            dx12,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_NONE,
            static_cast<uint64_t>(m_totalPages) * sizeof(uint32_t),
            m_totalPages,
            sizeof(uint32_t),
            false,
            false,
            L"EternaPolyPageTable",
            m_pageTableBuffer.allocation,
            m_pageTableBuffer.srvIndex,
            m_pageTableBuffer.uavIndex)) {
        return false;
    }

    if (!CreateBufferWithSrv(
            dx12,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_NONE,
            static_cast<uint64_t>(m_groupCount) * sizeof(uint32_t),
            m_groupCount,
            sizeof(uint32_t),
            false,
            false,
            L"EternaPolyGroupResidency",
            m_groupResidencyBuffer.allocation,
            m_groupResidencyBuffer.srvIndex,
            m_groupResidencyBuffer.uavIndex)) {
        return false;
    }

    if (!CreateBufferWithSrv(
            dx12,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            static_cast<uint64_t>(m_totalPages) * sizeof(uint32_t),
            m_totalPages,
            sizeof(uint32_t),
            false,
            true,
            L"EternaPolyPageRequests",
            m_pageRequestsBuffer.allocation,
            m_pageRequestsBuffer.srvIndex,
            m_pageRequestsBuffer.uavIndex)) {
        return false;
    }

    // Create triple-buffered READBACK buffers for page requests
    const uint64_t reqBytes = static_cast<uint64_t>(m_totalPages) * sizeof(uint32_t);
    const D3D12MA::ALLOCATION_DESC rbAllocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_READBACK,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    const D3D12_RESOURCE_DESC1 rbDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = reqBytes,
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };
    for (uint32_t i = 0; i < kReadbackFrames; ++i) {
        const HRESULT hr = allocator->CreateResource3(
            &rbAllocDesc,
            &rbDesc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            nullptr,
            0,
            nullptr,
            &m_requestReadbackAllocations[i],
            IID_NULL,
            nullptr);
        if (FAILED(hr)) {
            std::fprintf(stderr, "[ETERNAPOLY ERROR] CreateResource3(PageRequestReadback) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
            return false;
        }
        wchar_t rbName[64];
        swprintf_s(rbName, L"EternaPolyPageRequestReadback_%u", i);
        m_requestReadbackAllocations[i]->SetName(rbName);
        m_requestReadbackAllocations[i]->GetResource()->SetName(rbName);

        const D3D12_RANGE readRange{ 0, static_cast<SIZE_T>(reqBytes) };
        if (FAILED(m_requestReadbackAllocations[i]->GetResource()->Map(
                0, &readRange, reinterpret_cast<void**>(&m_requestReadbackMapped[i])))) {
            return false;
        }
        m_requestReadbackValid[i] = false;
        m_requestReadbackUsedOnce[i] = false;
    }

    // Create triple-buffered UPLOAD staging buffers for race-free per-frame DIRECT queue streaming copies.
    m_streamStagingCapacity =
        static_cast<uint64_t>(kMaxPageUploadsPerFrame) * kEternaPolyPageSizeBytes +
        static_cast<uint64_t>(m_totalPages) * sizeof(uint32_t) +
        static_cast<uint64_t>(m_groupCount) * sizeof(uint32_t) +
        256u;
    const D3D12MA::ALLOCATION_DESC streamAllocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_UPLOAD,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    const D3D12_RESOURCE_DESC1 streamDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = m_streamStagingCapacity,
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };
    for (uint32_t i = 0; i < kReadbackFrames; ++i) {
        const HRESULT hr = allocator->CreateResource3(
            &streamAllocDesc,
            &streamDesc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            nullptr,
            0,
            nullptr,
            &m_streamStagingAllocations[i],
            IID_NULL,
            nullptr);
        if (FAILED(hr)) {
            std::fprintf(stderr, "[ETERNAPOLY ERROR] CreateResource3(StreamStaging) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
            return false;
        }
        wchar_t sName[64];
        swprintf_s(sName, L"EternaPolyStreamStaging_%u", i);
        m_streamStagingAllocations[i]->SetName(sName);
        m_streamStagingAllocations[i]->GetResource()->SetName(sName);

        const D3D12_RANGE readRange{ 0, 0 };
        if (FAILED(m_streamStagingAllocations[i]->GetResource()->Map(
                0, &readRange, reinterpret_cast<void**>(&m_streamStagingMapped[i])))) {
            return false;
        }
    }

    // Upload initial pages (always all root pages, plus remaining coarse-to-fine pages up to pool capacity unless streamOnDemand).
    std::vector<uint32_t> dirtyPages;
    std::vector<uint32_t> dirtyGroups;
    uint32_t residentCount = 0;
    std::vector<uint8_t> initialPoolStaging(static_cast<size_t>(m_physicalSlotCount) * kEternaPolyPageSizeBytes, 0);

    auto stageInitialPage = [&](uint32_t pageId, uint32_t slot) {
        const std::vector<uint8_t>& payload = m_cpuPagePayloads[pageId];
        if (!payload.empty()) {
            std::memcpy(
                initialPoolStaging.data() + static_cast<size_t>(slot) * kEternaPolyPageSizeBytes,
                payload.data(),
                payload.size());
        }
        ActivatePage(pageId, slot, dirtyPages, dirtyGroups);
        ++residentCount;
    };

    for (uint32_t p = 0; p < m_totalPages; ++p) {
        if (!m_pageIsRoot[p]) {
            continue;
        }
        if (m_freePhysicalSlots.empty()) {
            return false;
        }
        const uint32_t slot = m_freePhysicalSlots.back();
        m_freePhysicalSlots.pop_back();
        stageInitialPage(p, slot);
    }

    if (!options.streamOnDemand) {
        for (uint32_t p = 0; p < m_totalPages && !m_freePhysicalSlots.empty(); ++p) {
            if (m_pageTableCpu[p] != kEternaPolyInvalidPageSlot) {
                continue;
            }
            bool parentsReady = true;
            for (uint32_t parentPage : m_pageParentPages[p]) {
                if (m_pageTableCpu[parentPage] == kEternaPolyInvalidPageSlot) {
                    parentsReady = false;
                    break;
                }
            }
            if (!parentsReady) {
                continue;
            }
            const uint32_t slot = m_freePhysicalSlots.back();
            m_freePhysicalSlots.pop_back();
            stageInitialPage(p, slot);
        }
    }

    const uint64_t initialPoolBytes = static_cast<uint64_t>(residentCount) * kEternaPolyPageSizeBytes;
    if (initialPoolBytes > 0) {
        if (!uploader.UploadBuffer(
                m_pagePoolBuffer.allocation->GetResource(),
                initialPoolStaging.data(),
                initialPoolBytes,
                0)) {
            return false;
        }
    }

    // Ensure GPU sees initial tables + zeroed requests buffer.
    if (!uploader.UploadBuffer(
            m_pageTableBuffer.allocation->GetResource(),
            m_pageTableCpu.data(),
            static_cast<uint64_t>(m_totalPages) * sizeof(uint32_t)) ||
        !uploader.UploadBuffer(
            m_groupResidencyBuffer.allocation->GetResource(),
            m_groupResidencyCpu.data(),
            static_cast<uint64_t>(m_groupCount) * sizeof(uint32_t))) {
        return false;
    }

    const std::vector<uint32_t> zeroRequests(m_totalPages, 0u);
    if (!uploader.UploadBuffer(
            m_pageRequestsBuffer.allocation->GetResource(),
            zeroRequests.data(),
            static_cast<uint64_t>(m_totalPages) * sizeof(uint32_t),
            0,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS)) {
        return false;
    }
    m_requestsInitializedForClear = true;

    m_streamingStats = EternaPolyStreamingStats{
        .residentPages = residentCount,
        .pinnedPages = pinnedCount,
        .totalPages = m_totalPages,
        .physicalSlotCount = m_physicalSlotCount,
        .pagesUploadedLastFrame = residentCount,
        .pagesEvictedLastFrame = 0,
        .poolCapacityBytes = poolBytes,
        .residentBytes = static_cast<uint64_t>(residentCount) * kEternaPolyPageSizeBytes,
    };

    return true;
}

void EternaPolyScene::RecomputeGroupResidencyForPages(
    const std::vector<uint32_t>& affectedPages,
    std::vector<uint32_t>& outDirtyGroups) {
    // Propagate residency from modified pages to their groups and child groups.
    std::vector<uint32_t> pendingPages = affectedPages;
    std::vector<bool> visited(m_totalPages, false);

    size_t head = 0;
    while (head < pendingPages.size()) {
        const uint32_t p = pendingPages[head++];
        if (p >= m_totalPages || visited[p]) {
            continue;
        }
        visited[p] = true;

        bool pageChanged = false;
        for (uint32_t g : m_pageGroups[p]) {
            uint32_t nextRes = (m_pageTableCpu[p] != kEternaPolyInvalidPageSlot) ? 1u : 0u;
            if (nextRes != 0u) {
                for (uint32_t parentG : m_groupParents[g]) {
                    if (m_groupResidencyCpu[parentG] == 0u) {
                        nextRes = 0u;
                        break;
                    }
                }
            }
            if (m_groupResidencyCpu[g] != nextRes) {
                m_groupResidencyCpu[g] = nextRes;
                outDirtyGroups.push_back(g);
                pageChanged = true;
            }
        }

        if (pageChanged) {
            for (uint32_t childPage : m_pageChildPages[p]) {
                pendingPages.push_back(childPage);
            }
        }
    }
}

void EternaPolyScene::ActivatePage(
    uint32_t pageId,
    uint32_t physicalSlot,
    std::vector<uint32_t>& outDirtyPages,
    std::vector<uint32_t>& outDirtyGroups) {
    assert(m_pageTableCpu[pageId] == kEternaPolyInvalidPageSlot);
    m_pageTableCpu[pageId] = physicalSlot;
    m_pageLastUsedFrame[pageId] = m_frameNumber;
    for (uint32_t parentPage : m_pageParentPages[pageId]) {
        ++m_pageResidentChildRefCount[parentPage];
    }
    outDirtyPages.push_back(pageId);
    RecomputeGroupResidencyForPages({ pageId }, outDirtyGroups);
}

void EternaPolyScene::EvictUnusedPagesIfNeeded(
    uint32_t neededSlots,
    std::vector<uint32_t>& outDirtyPages,
    std::vector<uint32_t>& outDirtyGroups) {
    uint32_t evictedCount = 0;
    while (m_freePhysicalSlots.size() < neededSlots) {
        // Pick least-recently-used non-root resident page with 0 resident children.
        uint32_t bestPage = UINT32_MAX;
        uint64_t oldestFrame = UINT64_MAX;
        for (uint32_t p = 0; p < m_totalPages; ++p) {
            if (m_pageIsRoot[p] || m_pageTableCpu[p] == kEternaPolyInvalidPageSlot) {
                continue;
            }
            if (m_pageResidentChildRefCount[p] > 0u) {
                continue;
            }
            if (m_pageLastUsedFrame[p] < oldestFrame) {
                oldestFrame = m_pageLastUsedFrame[p];
                bestPage = p;
            }
        }
        if (bestPage == UINT32_MAX) {
            break;
        }
        // Only evict pages not touched in the last couple frames if possible; if pressure is tight, evict anyway
        // and place the physical slot in m_pendingFreeSlots so GPU frames in flight never see overwritten memory.
        const uint32_t slot = m_pageTableCpu[bestPage];
        m_pageTableCpu[bestPage] = kEternaPolyInvalidPageSlot;
        for (uint32_t parentPage : m_pageParentPages[bestPage]) {
            assert(m_pageResidentChildRefCount[parentPage] > 0u);
            --m_pageResidentChildRefCount[parentPage];
        }
        outDirtyPages.push_back(bestPage);
        RecomputeGroupResidencyForPages({ bestPage }, outDirtyGroups);

        // Defer physical slot reuse until all currently in-flight frames retire.
        m_pendingFreeSlots.push_back(PendingFreeSlot{
            .slot = slot,
            .freeAfterFrame = m_frameNumber + Dx12Context::kMaxFramesInFlight,
        });
        ++evictedCount;
        // Stop once pending + free doesn't help current frame immediately; caller will pick up slots in future frames.
        if (evictedCount >= kMaxPageUploadsPerFrame) {
            break;
        }
    }
    m_streamingStats.pagesEvictedLastFrame = evictedCount;
}

bool EternaPolyScene::UpdateStreaming(uint32_t backBufferIndex) {
    ++m_frameNumber;
    m_streamingStats.pagesUploadedLastFrame = 0;
    m_streamingStats.pagesEvictedLastFrame = 0;
    m_pendingCopyOps.clear();

    // Reclaim physical slots whose prior in-flight frames have completed.
    while (!m_pendingFreeSlots.empty() && m_pendingFreeSlots.front().freeAfterFrame <= m_frameNumber) {
        m_freePhysicalSlots.push_back(m_pendingFreeSlots.front().slot);
        m_pendingFreeSlots.pop_front();
    }

    if (backBufferIndex >= kReadbackFrames || !m_requestReadbackValid[backBufferIndex] ||
        !m_requestReadbackMapped[backBufferIndex] || !m_streamStagingMapped[backBufferIndex]) {
        return true;
    }

    const uint32_t* reqs = reinterpret_cast<const uint32_t*>(m_requestReadbackMapped[backBufferIndex]);
    m_requestReadbackValid[backBufferIndex] = false;

    struct PendingRequest {
        uint32_t pageId;
        uint32_t priority;
    };
    std::vector<PendingRequest> missingRequests;

    for (uint32_t p = 0; p < m_totalPages; ++p) {
        const uint32_t word = reqs[p];
        if ((word & 0x80000000u) != 0u) {
            m_pageLastUsedFrame[p] = m_frameNumber;
        }
        const uint32_t prio = word & 0x7FFFFFFFu;
        if (prio > 0u && m_pageTableCpu[p] == kEternaPolyInvalidPageSlot) {
            // Note: do not block page p on sibling/cross-group parents packed onto p;
            // group residency still strictly enforces parent-before-child cut activation.
            missingRequests.push_back(PendingRequest{ p, prio });
        }
    }

    if (missingRequests.empty()) {
        return true;
    }

    std::sort(missingRequests.begin(), missingRequests.end(), [](const PendingRequest& a, const PendingRequest& b) {
        return a.priority > b.priority;
    });

    const uint32_t maxUploads = std::min<uint32_t>(static_cast<uint32_t>(missingRequests.size()), kMaxPageUploadsPerFrame);

    std::vector<uint32_t> dirtyPages;
    std::vector<uint32_t> dirtyGroups;

    if (m_freePhysicalSlots.size() < maxUploads) {
        EvictUnusedPagesIfNeeded(maxUploads, dirtyPages, dirtyGroups);
    }

    uint8_t* stagingBase = m_streamStagingMapped[backBufferIndex];
    uint64_t stagingCursor = 0;
    m_pendingStreamFrameIndex = backBufferIndex;

    auto stageCopy = [&](ID3D12Resource* dstRes, uint64_t dstOffset, const void* srcData, uint64_t byteSize) -> bool {
        if (byteSize == 0) {
            return true;
        }
        const uint64_t alignedCursor = (stagingCursor + 15ull) & ~15ull;
        if (alignedCursor + byteSize > m_streamStagingCapacity) {
            return false;
        }
        std::memcpy(stagingBase + alignedCursor, srcData, static_cast<size_t>(byteSize));
        m_pendingCopyOps.push_back(PendingCopyOp{
            .dstResource = dstRes,
            .dstOffset = dstOffset,
            .srcOffset = alignedCursor,
            .byteSize = byteSize,
        });
        stagingCursor = alignedCursor + byteSize;
        return true;
    };

    uint32_t uploadedCount = 0;
    for (uint32_t i = 0; i < maxUploads && !m_freePhysicalSlots.empty(); ++i) {
        const uint32_t pageId = missingRequests[i].pageId;
        if (m_pageTableCpu[pageId] != kEternaPolyInvalidPageSlot) {
            continue;
        }
        const uint32_t slot = m_freePhysicalSlots.back();
        m_freePhysicalSlots.pop_back();

        if (!stageCopy(
                m_pagePoolBuffer.allocation->GetResource(),
                static_cast<uint64_t>(slot) * kEternaPolyPageSizeBytes,
                m_cpuPagePayloads[pageId].data(),
                m_cpuPagePayloads[pageId].size())) {
            m_freePhysicalSlots.push_back(slot);
            break;
        }
        ActivatePage(pageId, slot, dirtyPages, dirtyGroups);
        ++uploadedCount;
    }

    if (!dirtyPages.empty()) {
        if (!stageCopy(
                m_pageTableBuffer.allocation->GetResource(),
                0,
                m_pageTableCpu.data(),
                static_cast<uint64_t>(m_totalPages) * sizeof(uint32_t))) {
            return false;
        }
    }
    if (!dirtyGroups.empty()) {
        if (!stageCopy(
                m_groupResidencyBuffer.allocation->GetResource(),
                0,
                m_groupResidencyCpu.data(),
                static_cast<uint64_t>(m_groupCount) * sizeof(uint32_t))) {
            return false;
        }
    }

    uint32_t residentCount = 0;
    for (uint32_t slot : m_pageTableCpu) {
        if (slot != kEternaPolyInvalidPageSlot) {
            ++residentCount;
        }
    }
    m_streamingStats.residentPages = residentCount;
    m_streamingStats.pagesUploadedLastFrame = uploadedCount;
    m_streamingStats.residentBytes = static_cast<uint64_t>(residentCount) * kEternaPolyPageSizeBytes;

    return true;
}

void EternaPolyScene::RecordStreamingCopies(ID3D12GraphicsCommandList10* commandList) {
    if (!commandList || m_pendingCopyOps.empty()) {
        return;
    }

    ID3D12Resource* srcRes = m_streamStagingAllocations[m_pendingStreamFrameIndex]->GetResource();

    std::vector<ID3D12Resource*> uniqueDsts;
    uniqueDsts.reserve(3);
    for (const PendingCopyOp& op : m_pendingCopyOps) {
        if (std::find(uniqueDsts.begin(), uniqueDsts.end(), op.dstResource) == uniqueDsts.end()) {
            uniqueDsts.push_back(op.dstResource);
        }
    }

    std::vector<D3D12_BUFFER_BARRIER> barriers;
    barriers.reserve(uniqueDsts.size());
    for (ID3D12Resource* res : uniqueDsts) {
        barriers.push_back(D3D12_BUFFER_BARRIER{
            .SyncBefore = D3D12_BARRIER_SYNC_ALL_SHADING,
            .SyncAfter = D3D12_BARRIER_SYNC_COPY,
            .AccessBefore = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            .AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST,
            .pResource = res,
            .Offset = 0,
            .Size = UINT64_MAX,
        });
    }
    const D3D12_BARRIER_GROUP preGroup{
        .Type = D3D12_BARRIER_TYPE_BUFFER,
        .NumBarriers = static_cast<UINT32>(barriers.size()),
        .pBufferBarriers = barriers.data(),
    };
    commandList->Barrier(1, &preGroup);

    for (const PendingCopyOp& op : m_pendingCopyOps) {
        commandList->CopyBufferRegion(op.dstResource, op.dstOffset, srcRes, op.srcOffset, op.byteSize);
    }

    for (D3D12_BUFFER_BARRIER& b : barriers) {
        b.SyncBefore = D3D12_BARRIER_SYNC_COPY;
        b.SyncAfter = D3D12_BARRIER_SYNC_ALL_SHADING;
        b.AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST;
        b.AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
    }
    const D3D12_BARRIER_GROUP postGroup{
        .Type = D3D12_BARRIER_TYPE_BUFFER,
        .NumBarriers = static_cast<UINT32>(barriers.size()),
        .pBufferBarriers = barriers.data(),
    };
    commandList->Barrier(1, &postGroup);

    m_pendingCopyOps.clear();
}

void EternaPolyScene::RecordRequestReadback(ID3D12GraphicsCommandList10* commandList, uint32_t backBufferIndex) {
    if (!commandList || backBufferIndex >= kReadbackFrames ||
        !m_pageRequestsBuffer.allocation || !m_requestReadbackAllocations[backBufferIndex]) {
        return;
    }

    ID3D12Resource* reqRes = m_pageRequestsBuffer.allocation->GetResource();
    ID3D12Resource* rbRes = m_requestReadbackAllocations[backBufferIndex]->GetResource();
    const bool usedOnce = m_requestReadbackUsedOnce[backBufferIndex];

    const D3D12_BUFFER_BARRIER preBarriers[2] = {
        {
            .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .SyncAfter = D3D12_BARRIER_SYNC_COPY,
            .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .AccessAfter = D3D12_BARRIER_ACCESS_COPY_SOURCE,
            .pResource = reqRes,
            .Offset = 0,
            .Size = UINT64_MAX,
        },
        {
            .SyncBefore = usedOnce ? D3D12_BARRIER_SYNC_COPY : D3D12_BARRIER_SYNC_NONE,
            .SyncAfter = D3D12_BARRIER_SYNC_COPY,
            .AccessBefore = usedOnce ? D3D12_BARRIER_ACCESS_COPY_DEST : D3D12_BARRIER_ACCESS_NO_ACCESS,
            .AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST,
            .pResource = rbRes,
            .Offset = 0,
            .Size = UINT64_MAX,
        },
    };
    const D3D12_BARRIER_GROUP preGroup{
        .Type = D3D12_BARRIER_TYPE_BUFFER,
        .NumBarriers = 2,
        .pBufferBarriers = preBarriers,
    };
    commandList->Barrier(1, &preGroup);

    commandList->CopyBufferRegion(rbRes, 0, reqRes, 0, static_cast<uint64_t>(m_totalPages) * sizeof(uint32_t));

    const D3D12_BUFFER_BARRIER postBarrier{
        .SyncBefore = D3D12_BARRIER_SYNC_COPY,
        .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        .AccessBefore = D3D12_BARRIER_ACCESS_COPY_SOURCE,
        .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        .pResource = reqRes,
        .Offset = 0,
        .Size = UINT64_MAX,
    };
    const D3D12_BARRIER_GROUP postGroup{
        .Type = D3D12_BARRIER_TYPE_BUFFER,
        .NumBarriers = 1,
        .pBufferBarriers = &postBarrier,
    };
    commandList->Barrier(1, &postGroup);

    m_requestReadbackValid[backBufferIndex] = true;
    m_requestReadbackUsedOnce[backBufferIndex] = true;
}

void EternaPolyScene::Shutdown(Dx12Context& dx12) {
    auto releaseBuf = [&dx12](GpuBuffer& buf) {
        if (buf.srvIndex != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(buf.srvIndex);
            buf.srvIndex = Dx12Context::kInvalidDescriptorIndex;
        }
        if (buf.uavIndex != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(buf.uavIndex);
            buf.uavIndex = Dx12Context::kInvalidDescriptorIndex;
        }
        buf.allocation.Reset();
    };

    releaseBuf(m_primInfoBuffer);
    releaseBuf(m_bvhNodesBuffer);
    releaseBuf(m_groupsBuffer);
    releaseBuf(m_clustersBuffer);
    releaseBuf(m_materialsBuffer);
    releaseBuf(m_instancesBuffer);
    releaseBuf(m_pagePoolBuffer);
    releaseBuf(m_pageTableBuffer);
    releaseBuf(m_groupResidencyBuffer);
    releaseBuf(m_pageRequestsBuffer);

    for (uint32_t i = 0; i < kReadbackFrames; ++i) {
        if (m_requestReadbackAllocations[i] && m_requestReadbackMapped[i]) {
            const D3D12_RANGE writtenRange{ 0, 0 };
            m_requestReadbackAllocations[i]->GetResource()->Unmap(0, &writtenRange);
            m_requestReadbackMapped[i] = nullptr;
        }
        m_requestReadbackAllocations[i].Reset();
        m_requestReadbackValid[i] = false;
        m_requestReadbackUsedOnce[i] = false;
        if (m_streamStagingAllocations[i] && m_streamStagingMapped[i]) {
            m_streamStagingAllocations[i]->GetResource()->Unmap(0, nullptr);
            m_streamStagingMapped[i] = nullptr;
        }
        m_streamStagingAllocations[i].Reset();
    }
    m_streamStagingCapacity = 0;
    m_pendingCopyOps.clear();

    m_cpuPagePayloads.clear();
    m_pageGroups.clear();
    m_pageParentPages.clear();
    m_pageChildPages.clear();
    m_groupParents.clear();
    m_pageIsRoot.clear();
    m_pageTableCpu.clear();
    m_groupResidencyCpu.clear();
    m_pageLastUsedFrame.clear();
    m_pageResidentChildRefCount.clear();
    m_freePhysicalSlots.clear();
    m_pendingFreeSlots.clear();

    m_physicalSlotCount = 0;
    m_totalPages = 0;
    m_frameNumber = 0;
    m_instanceCount = 0;
    m_uniqueClusterCount = 0;
    m_lod0ClusterCount = 0;
    m_groupCount = 0;
    m_bvhNodeCount = 0;
    m_maxDagLevels = 1;
    m_maxBvhTreeDepth = 1;
    m_maxAlphaBlendClusters = 0;
    m_sourceUniqueTriangles = 0;
    m_totalInstancedTriangles = 0;
    m_streamingStats = {};
    m_sceneLights.clear();
    m_requestsInitializedForClear = false;
}
