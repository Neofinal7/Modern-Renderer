#pragma once

#include "EternaPolyTypes.hpp"

#include <DirectXMath.h>
#include <clusterlod.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace eterna_poly_clod {

struct ErrorClusterView {
    int32_t refinedGroup = -1;
    std::span<const uint32_t> primVertexIndices;
    std::span<const uint8_t> localTriangles;
};

struct ErrorGroupView {
    uint32_t clusterOffset = 0;
    uint32_t clusterCount = 0;
    float reportedError = 0.0f;
};

/// Returns the EternaPoly CLOD builder configuration tailored to avoid destructive
/// sloppy voxel fallbacks while preserving thin-feature fold edges, normal creases, and UV seams.
[[nodiscard]] inline clodConfig MakeEternaPolyClodConfig() noexcept {
    clodConfig cfg = clodDefaultConfig(kEternaPolyMaxTrianglesPerCluster);
    cfg.max_vertices = kEternaPolyMaxVerticesPerCluster;
    cfg.min_triangles = kEternaPolyMinTrianglesPerCluster;
    cfg.max_triangles = kEternaPolyMaxTrianglesPerCluster;
    cfg.partition_spatial = true;
    cfg.partition_sort = true;
    cfg.partition_size = kEternaPolyPartitionSize;
    cfg.optimize_bounds = true;
    cfg.optimize_clusters = true;
    cfg.optimize_clusters_level = 1;

    // Never fall back to grid-voxel sloppy simplification, which breaks silhouettes
    // and ignores attributes while reporting optimistic cell-vertex errors.
    cfg.simplify_fallback_sloppy = false;
    // Try strict seam-preserving simplification first; allow permissive only when stuck.
    cfg.simplify_permissive = false;
    cfg.simplify_fallback_permissive = true;
    cfg.simplify_preserve_folds = true;
    // Do not clamp attribute quadrics to triangle area so large shading-normal flips are penalized.
    cfg.simplify_error_clamped = false;
    return cfg;
}

namespace detail {

struct TriAabb {
    DirectX::XMFLOAT3 a;
    DirectX::XMFLOAT3 b;
    DirectX::XMFLOAT3 c;
    DirectX::XMFLOAT3 na;
    DirectX::XMFLOAT3 nb;
    DirectX::XMFLOAT3 nc;
    DirectX::XMFLOAT3 faceN;
    float maxEdge;
    float minX;
    float minY;
    float minZ;
    float maxX;
    float maxY;
    float maxZ;
};

[[nodiscard]] inline float Min3(float x, float y, float z) noexcept {
    const float xy = (x < y) ? x : y;
    return (xy < z) ? xy : z;
}

[[nodiscard]] inline float Max3(float x, float y, float z) noexcept {
    const float xy = (x > y) ? x : y;
    return (xy > z) ? xy : z;
}

[[nodiscard]] inline float DistSq(
    float ax, float ay, float az,
    float bx, float by, float bz) noexcept {
    const float dx = ax - bx;
    const float dy = ay - by;
    const float dz = az - bz;
    return dx * dx + dy * dy + dz * dz;
}

[[nodiscard]] inline DirectX::XMFLOAT3 SafeNormalize(
    float x, float y, float z,
    const DirectX::XMFLOAT3& fallback) noexcept {
    const float lenSq = x * x + y * y + z * z;
    if (lenSq <= 1e-12f) {
        return fallback;
    }
    const float invLen = 1.0f / std::sqrt(lenSq);
    return DirectX::XMFLOAT3{ x * invLen, y * invLen, z * invLen };
}

[[nodiscard]] inline float PointToAabbDistSq(const DirectX::XMFLOAT3& p, const TriAabb& tb) noexcept {
    const float dx = (p.x < tb.minX) ? (tb.minX - p.x) : ((p.x > tb.maxX) ? (p.x - tb.maxX) : 0.0f);
    const float dy = (p.y < tb.minY) ? (tb.minY - p.y) : ((p.y > tb.maxY) ? (p.y - tb.maxY) : 0.0f);
    const float dz = (p.z < tb.minZ) ? (tb.minZ - p.z) : ((p.z > tb.maxZ) ? (p.z - tb.maxZ) : 0.0f);
    return dx * dx + dy * dy + dz * dz;
}

// Ericson exact closest point on triangle to point (squared Euclidean distance + barycentrics).
[[nodiscard]] inline float PointToTriDistSq(
    const DirectX::XMFLOAT3& p,
    const TriAabb& tb,
    float* outU = nullptr,
    float* outV = nullptr,
    float* outW = nullptr) noexcept {
    const float abx = tb.b.x - tb.a.x;
    const float aby = tb.b.y - tb.a.y;
    const float abz = tb.b.z - tb.a.z;
    const float acx = tb.c.x - tb.a.x;
    const float acy = tb.c.y - tb.a.y;
    const float acz = tb.c.z - tb.a.z;
    const float apx = p.x - tb.a.x;
    const float apy = p.y - tb.a.y;
    const float apz = p.z - tb.a.z;

    const float d1 = abx * apx + aby * apy + abz * apz;
    const float d2 = acx * apx + acy * apy + acz * apz;
    if (d1 <= 0.0f && d2 <= 0.0f) {
        if (outU) { *outU = 1.0f; *outV = 0.0f; *outW = 0.0f; }
        return apx * apx + apy * apy + apz * apz;
    }

    const float bpx = p.x - tb.b.x;
    const float bpy = p.y - tb.b.y;
    const float bpz = p.z - tb.b.z;
    const float d3 = abx * bpx + aby * bpy + abz * bpz;
    const float d4 = acx * bpx + acy * bpy + acz * bpz;
    if (d3 >= 0.0f && d4 <= d3) {
        if (outU) { *outU = 0.0f; *outV = 1.0f; *outW = 0.0f; }
        return bpx * bpx + bpy * bpy + bpz * bpz;
    }

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float v = d1 / (d1 - d3);
        if (outU) { *outU = 1.0f - v; *outV = v; *outW = 0.0f; }
        return DistSq(p.x, p.y, p.z, tb.a.x + v * abx, tb.a.y + v * aby, tb.a.z + v * abz);
    }

    const float cpx = p.x - tb.c.x;
    const float cpy = p.y - tb.c.y;
    const float cpz = p.z - tb.c.z;
    const float d5 = abx * cpx + aby * cpy + abz * cpz;
    const float d6 = acx * cpx + acy * cpy + acz * cpz;
    if (d6 >= 0.0f && d5 <= d6) {
        if (outU) { *outU = 0.0f; *outV = 0.0f; *outW = 1.0f; }
        return cpx * cpx + cpy * cpy + cpz * cpz;
    }

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float w = d2 / (d2 - d6);
        if (outU) { *outU = 1.0f - w; *outV = 0.0f; *outW = w; }
        return DistSq(p.x, p.y, p.z, tb.a.x + w * acx, tb.a.y + w * acy, tb.a.z + w * acz);
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float bcx = tb.c.x - tb.b.x;
        const float bcy = tb.c.y - tb.b.y;
        const float bcz = tb.c.z - tb.b.z;
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        if (outU) { *outU = 0.0f; *outV = 1.0f - w; *outW = w; }
        return DistSq(p.x, p.y, p.z, tb.b.x + w * bcx, tb.b.y + w * bcy, tb.b.z + w * bcz);
    }

    const float denom = 1.0f / (va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    if (outU) { *outU = 1.0f - v - w; *outV = v; *outW = w; }
    return DistSq(
        p.x, p.y, p.z,
        tb.a.x + abx * v + acx * w,
        tb.a.y + aby * v + acy * w,
        tb.a.z + abz * v + acz * w);
}

[[nodiscard]] inline float NearestTriDistSq(
    const DirectX::XMFLOAT3& p,
    const std::vector<TriAabb>& tris) noexcept {
    if (tris.empty()) {
        return 0.0f;
    }
    size_t bestBoxIdx = 0;
    float minBoxSq = FLT_MAX;
    for (size_t ti = 0; ti < tris.size(); ++ti) {
        const float bd2 = PointToAabbDistSq(p, tris[ti]);
        if (bd2 < minBoxSq) {
            minBoxSq = bd2;
            bestBoxIdx = ti;
            if (bd2 == 0.0f) {
                break;
            }
        }
    }
    float bestSq = PointToTriDistSq(p, tris[bestBoxIdx]);
    for (size_t ti = 0; ti < tris.size(); ++ti) {
        if (ti == bestBoxIdx || PointToAabbDistSq(p, tris[ti]) >= bestSq) {
            continue;
        }
        const float d2 = PointToTriDistSq(p, tris[ti]);
        if (d2 < bestSq) {
            bestSq = d2;
        }
    }
    return bestSq;
}

// Finds nearest triangle with compatible orientation (preferring dot(faceN) > 0.25) and returns interpolated shading normal.
inline void NearestTriDistAndNormal(
    const DirectX::XMFLOAT3& p,
    const DirectX::XMFLOAT3& refFaceN,
    const std::vector<TriAabb>& tris,
    float& outBestDistSq,
    DirectX::XMFLOAT3& outNormal,
    bool& outMatchedOrientation) noexcept {
    outBestDistSq = 0.0f;
    outNormal = refFaceN;
    outMatchedOrientation = false;
    if (tris.empty()) {
        return;
    }

    auto findBest = [&](bool filterOrientation, size_t& bestIdx, float& bestSq, float& bestU, float& bestV, float& bestW) -> bool {
        size_t bestBoxIdx = SIZE_MAX;
        float minBoxSq = FLT_MAX;
        for (size_t ti = 0; ti < tris.size(); ++ti) {
            if (filterOrientation) {
                const float dp = refFaceN.x * tris[ti].faceN.x + refFaceN.y * tris[ti].faceN.y + refFaceN.z * tris[ti].faceN.z;
                if (dp <= 0.25f) {
                    continue;
                }
            }
            const float bd2 = PointToAabbDistSq(p, tris[ti]);
            if (bd2 < minBoxSq) {
                minBoxSq = bd2;
                bestBoxIdx = ti;
                if (bd2 == 0.0f) {
                    break;
                }
            }
        }
        if (bestBoxIdx == SIZE_MAX) {
            return false;
        }
        bestIdx = bestBoxIdx;
        bestSq = PointToTriDistSq(p, tris[bestBoxIdx], &bestU, &bestV, &bestW);
        for (size_t ti = 0; ti < tris.size(); ++ti) {
            if (ti == bestBoxIdx) {
                continue;
            }
            if (filterOrientation) {
                const float dp = refFaceN.x * tris[ti].faceN.x + refFaceN.y * tris[ti].faceN.y + refFaceN.z * tris[ti].faceN.z;
                if (dp <= 0.25f) {
                    continue;
                }
            }
            if (PointToAabbDistSq(p, tris[ti]) >= bestSq) {
                continue;
            }
            float u = 0.0f, v = 0.0f, w = 0.0f;
            const float d2 = PointToTriDistSq(p, tris[ti], &u, &v, &w);
            if (d2 < bestSq) {
                bestSq = d2;
                bestIdx = ti;
                bestU = u;
                bestV = v;
                bestW = w;
            }
        }
        return true;
    };

    size_t bestIdx = 0;
    float bestSq = 0.0f;
    float u = 0.0f, v = 0.0f, w = 0.0f;
    if (findBest(true, bestIdx, bestSq, u, v, w)) {
        outMatchedOrientation = true;
    } else if (!findBest(false, bestIdx, bestSq, u, v, w)) {
        return;
    }

    const TriAabb& bt = tris[bestIdx];
    outBestDistSq = bestSq;
    outNormal = SafeNormalize(
        u * bt.na.x + v * bt.nb.x + w * bt.nc.x,
        u * bt.na.y + v * bt.nb.y + w * bt.nc.y,
        u * bt.na.z + v * bt.nb.z + w * bt.nc.z,
        bt.faceN);
}

inline void AppendClusterTriangles(
    std::span<const uint32_t> clusterIndices,
    std::span<const ErrorClusterView> clusters,
    std::span<const DirectX::XMFLOAT3> positions,
    std::span<const DirectX::XMFLOAT3> normals,
    std::vector<TriAabb>& outTris) {
    outTris.clear();
    const bool hasNormals = (normals.size() == positions.size());
    for (uint32_t ci : clusterIndices) {
        const ErrorClusterView& cl = clusters[ci];
        const size_t triBytes = cl.localTriangles.size();
        for (size_t t = 0; t + 2 < triBytes; t += 3) {
            const uint32_t ia = cl.primVertexIndices[cl.localTriangles[t + 0]];
            const uint32_t ib = cl.primVertexIndices[cl.localTriangles[t + 1]];
            const uint32_t ic = cl.primVertexIndices[cl.localTriangles[t + 2]];
            const DirectX::XMFLOAT3& a = positions[ia];
            const DirectX::XMFLOAT3& b = positions[ib];
            const DirectX::XMFLOAT3& c = positions[ic];

            const float abx = b.x - a.x, aby = b.y - a.y, abz = b.z - a.z;
            const float acx = c.x - a.x, acy = c.y - a.y, acz = c.z - a.z;
            const float bcx = c.x - b.x, bcy = c.y - b.y, bcz = c.z - b.z;
            const DirectX::XMFLOAT3 faceN = SafeNormalize(
                aby * acz - abz * acy,
                abz * acx - abx * acz,
                abx * acy - aby * acx,
                DirectX::XMFLOAT3{ 0.0f, 1.0f, 0.0f });
            const float e2Max = Max3(
                abx * abx + aby * aby + abz * abz,
                bcx * bcx + bcy * bcy + bcz * bcz,
                acx * acx + acy * acy + acz * acz);

            outTris.push_back(TriAabb{
                .a = a,
                .b = b,
                .c = c,
                .na = hasNormals ? normals[ia] : faceN,
                .nb = hasNormals ? normals[ib] : faceN,
                .nc = hasNormals ? normals[ic] : faceN,
                .faceN = faceN,
                .maxEdge = std::sqrt(e2Max),
                .minX = Min3(a.x, b.x, c.x),
                .minY = Min3(a.y, b.y, c.y),
                .minZ = Min3(a.z, b.z, c.z),
                .maxX = Max3(a.x, b.x, c.x),
                .maxY = Max3(a.y, b.y, c.y),
                .maxZ = Max3(a.z, b.z, c.z),
            });
        }
    }
}

} // namespace detail

/// Computes conservative monotonic accumulated geometric + shading-normal error bounds
/// per group across the CLOD DAG by adding each simplification step's bidirectional
/// Hausdorff deviation and interior shading-normal error to its children's accumulated error
/// (bounded below by QEM error).
///
/// Groups must be ordered bottom-up (child refinedGroup < parent group index), as
/// emitted by clodBuild().
[[nodiscard]] inline std::vector<float> ComputeConservativeGroupErrors(
    std::span<const ErrorGroupView> groups,
    std::span<const ErrorClusterView> clusters,
    std::span<const DirectX::XMFLOAT3> positions,
    std::span<const DirectX::XMFLOAT3> normals = {}) {
    std::vector<float> outErrors(groups.size(), 0.0f);
    if (groups.empty() || clusters.empty() || positions.empty()) {
        return outErrors;
    }

    // Group simplified clusters by the child group index they refined from.
    std::vector<std::vector<uint32_t>> refinedChildren(groups.size());
    for (uint32_t ci = 0; ci < static_cast<uint32_t>(clusters.size()); ++ci) {
        const int32_t ref = clusters[ci].refinedGroup;
        if (ref >= 0 && static_cast<size_t>(ref) < refinedChildren.size()) {
            refinedChildren[static_cast<size_t>(ref)].push_back(ci);
        }
    }

    std::vector<uint32_t> inClusters;
    std::vector<uint32_t> inVerts;
    std::vector<uint8_t> seen(positions.size(), 0u);
    std::vector<detail::TriAabb> inTris;
    std::vector<detail::TriAabb> outTris;

    for (size_t gi = 0; gi < groups.size(); ++gi) {
        const ErrorGroupView& g = groups[gi];
        if (g.reportedError >= 1e29f || refinedChildren[gi].empty()) {
            outErrors[gi] = g.reportedError;
            continue;
        }

        inClusters.clear();
        inClusters.reserve(g.clusterCount);
        inVerts.clear();
        float childMaxAcc = 0.0f;

        for (uint32_t ci = 0; ci < g.clusterCount; ++ci) {
            const uint32_t cIdx = g.clusterOffset + ci;
            inClusters.push_back(cIdx);
            const ErrorClusterView& cl = clusters[cIdx];
            if (cl.refinedGroup >= 0 && static_cast<size_t>(cl.refinedGroup) < gi) {
                childMaxAcc = std::max(childMaxAcc, outErrors[static_cast<size_t>(cl.refinedGroup)]);
            }
            for (uint32_t vi : cl.primVertexIndices) {
                if (seen[vi] == 0u) {
                    seen[vi] = 1u;
                    inVerts.push_back(vi);
                }
            }
        }
        for (uint32_t vi : inVerts) {
            seen[vi] = 0u;
        }

        detail::AppendClusterTriangles(inClusters, clusters, positions, normals, inTris);
        detail::AppendClusterTriangles(refinedChildren[gi], clusters, positions, normals, outTris);

        float maxDistSq = 0.0f;
        for (uint32_t vi : inVerts) {
            const float d2 = detail::NearestTriDistSq(positions[vi], outTris);
            if (d2 > maxDistSq) {
                maxDistSq = d2;
            }
        }

        float stepShadingErr = 0.0f;
        const bool hasNormals = (normals.size() == positions.size());

        // Sample simplified triangles at edge midpoints, centroid, and interior vertex-biased points
        // to bound both geometric chord sagitta and shading-normal corruption over large triangles.
        for (const detail::TriAabb& ot : outTris) {
            const DirectX::XMFLOAT3 midProbes[3] = {
                { 0.5f * (ot.a.x + ot.b.x), 0.5f * (ot.a.y + ot.b.y), 0.5f * (ot.a.z + ot.b.z) },
                { 0.5f * (ot.b.x + ot.c.x), 0.5f * (ot.b.y + ot.c.y), 0.5f * (ot.b.z + ot.c.z) },
                { 0.5f * (ot.c.x + ot.a.x), 0.5f * (ot.c.y + ot.a.y), 0.5f * (ot.c.z + ot.a.z) },
            };
            for (const DirectX::XMFLOAT3& mp : midProbes) {
                const float d2 = detail::NearestTriDistSq(mp, inTris);
                if (d2 > maxDistSq) {
                    maxDistSq = d2;
                }
            }
            if (!hasNormals) {
                const DirectX::XMFLOAT3 centroid{
                    (ot.a.x + ot.b.x + ot.c.x) * (1.0f / 3.0f),
                    (ot.a.y + ot.b.y + ot.c.y) * (1.0f / 3.0f),
                    (ot.a.z + ot.b.z + ot.c.z) * (1.0f / 3.0f),
                };
                const float d2 = detail::NearestTriDistSq(centroid, inTris);
                if (d2 > maxDistSq) {
                    maxDistSq = d2;
                }
            }

            if (hasNormals && ot.maxEdge > 1e-6f) {
                static constexpr float kInteriorWeights[4][3] = {
                    { 0.70f, 0.15f, 0.15f },
                    { 0.15f, 0.70f, 0.15f },
                    { 0.15f, 0.15f, 0.70f },
                    { 1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f },
                };
                for (int si = 0; si < 4; ++si) {
                    const float w0 = kInteriorWeights[si][0];
                    const float w1 = kInteriorWeights[si][1];
                    const float w2 = kInteriorWeights[si][2];
                    const DirectX::XMFLOAT3 qp{
                        w0 * ot.a.x + w1 * ot.b.x + w2 * ot.c.x,
                        w0 * ot.a.y + w1 * ot.b.y + w2 * ot.c.y,
                        w0 * ot.a.z + w1 * ot.b.z + w2 * ot.c.z,
                    };
                    const DirectX::XMFLOAT3 nOut = detail::SafeNormalize(
                        w0 * ot.na.x + w1 * ot.nb.x + w2 * ot.nc.x,
                        w0 * ot.na.y + w1 * ot.nb.y + w2 * ot.nc.y,
                        w0 * ot.na.z + w1 * ot.nb.z + w2 * ot.nc.z,
                        ot.faceN);

                    float d2 = 0.0f;
                    DirectX::XMFLOAT3 nIn{};
                    bool matched = false;
                    detail::NearestTriDistAndNormal(qp, ot.faceN, inTris, d2, nIn, matched);
                    if (d2 > maxDistSq) {
                        maxDistSq = d2;
                    }
                    // Penalize corrupted vertex normals / flipped orientation scaled by triangle size.
                    const float normDelta = matched
                        ? std::sqrt(detail::DistSq(nOut.x, nOut.y, nOut.z, nIn.x, nIn.y, nIn.z))
                        : 1.5f;
                    constexpr float kSmoothNormalTolerance = 0.15f; // ~8.6 deg
                    if (normDelta > kSmoothNormalTolerance) {
                        const float shadedErr = ot.maxEdge * 0.5f * (normDelta - kSmoothNormalTolerance);
                        if (shadedErr > stepShadingErr) {
                            stepShadingErr = shadedErr;
                        }
                    }
                }
            }
        }

        const float stepGeom = std::max(std::sqrt(maxDistSq), stepShadingErr);
        outErrors[gi] = std::max(g.reportedError, childMaxAcc + stepGeom);
    }

    return outErrors;
}

} // namespace eterna_poly_clod
