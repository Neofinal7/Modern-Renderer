#include "GpuUploader.hpp"
#include "HdrPipeline.hpp"
#include "MeshletScene.hpp"
#include "SamplerManager.hpp"

#include <DirectXMath.h>
#include <DirectXPackedVector.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

#define CHECK(expr)                                                                            \
    do {                                                                                       \
        if (!(expr)) {                                                                         \
            std::fprintf(stderr, "Test check failed (%s:%d): %s\n", __FILE__, __LINE__, #expr); \
            std::fflush(stderr);                                                               \
            std::abort();                                                                      \
        }                                                                                      \
    } while (false)

namespace {

// -----------------------------------------------------------------------------
// 1. Production Struct Layouts & Vertex Packing Round-Trip Tests
// -----------------------------------------------------------------------------
static_assert(sizeof(MeshletVertex) == 24);
static_assert(sizeof(MaterialData) == 128);
static_assert(sizeof(GpuMeshlet) == 20);
static_assert(sizeof(GpuMeshletBounds) == 48);
static_assert(sizeof(InstanceData) == 160);
static_assert(sizeof(MeshletInstance) == 8);
static_assert(sizeof(MeshletRootConstants) == 64);

// Mirrors the HLSL unpack math in shaders/meshlet.hlsl to verify C++ <-> HLSL compatibility.
DirectX::XMFLOAT3 DecodeOctahedralHlsl(float ox, float oy) noexcept {
    float x = ox;
    float y = oy;
    const float z = 1.0f - std::abs(x) - std::abs(y);
    if (z < 0.0f) {
        const float nx = (1.0f - std::abs(y)) * (x >= 0.0f ? 1.0f : -1.0f);
        const float ny = (1.0f - std::abs(x)) * (y >= 0.0f ? 1.0f : -1.0f);
        x = nx;
        y = ny;
    }
    const float invLen = 1.0f / std::sqrt(x * x + y * y + z * z);
    return DirectX::XMFLOAT3{ x * invLen, y * invLen, z * invLen };
}

DirectX::XMFLOAT3 UnpackPositionHlsl(const MeshletVertex& v, const DirectX::XMFLOAT3& offset, const DirectX::XMFLOAT3& scale) noexcept {
    const float qx = static_cast<float>(v.posXY & 0xFFFFu) * (1.0f / 65535.0f);
    const float qy = static_cast<float>((v.posXY >> 16u) & 0xFFFFu) * (1.0f / 65535.0f);
    const float qz = static_cast<float>(v.posZAndFlags & 0xFFFFu) * (1.0f / 65535.0f);
    return DirectX::XMFLOAT3{
        offset.x + qx * scale.x,
        offset.y + qy * scale.y,
        offset.z + qz * scale.z,
    };
}

DirectX::XMFLOAT3 UnpackNormalHlsl(uint32_t packed) noexcept {
    const int32_t ix = static_cast<int16_t>(packed & 0xFFFFu);
    const int32_t iy = static_cast<int16_t>((packed >> 16u) & 0xFFFFu);
    const float ox = std::clamp(static_cast<float>(ix) * (1.0f / 32767.0f), -1.0f, 1.0f);
    const float oy = std::clamp(static_cast<float>(iy) * (1.0f / 32767.0f), -1.0f, 1.0f);
    return DecodeOctahedralHlsl(ox, oy);
}

DirectX::XMFLOAT4 UnpackTangentHlsl(uint32_t packed) noexcept {
    const float ox = static_cast<float>(packed & 0x7FFFu) * (2.0f / 32766.0f) - 1.0f;
    const float oy = static_cast<float>((packed >> 15u) & 0x7FFFu) * (2.0f / 32766.0f) - 1.0f;
    const DirectX::XMFLOAT3 t = DecodeOctahedralHlsl(ox, oy);
    const float w = ((packed & (1u << 30u)) != 0u) ? -1.0f : 1.0f;
    return DirectX::XMFLOAT4{ t.x, t.y, t.z, w };
}

DirectX::XMFLOAT2 UnpackHalf2Hlsl(uint32_t packed) noexcept {
    return DirectX::XMFLOAT2{
        DirectX::PackedVector::XMConvertHalfToFloat(static_cast<uint16_t>(packed & 0xFFFFu)),
        DirectX::PackedVector::XMConvertHalfToFloat(static_cast<uint16_t>((packed >> 16u) & 0xFFFFu)),
    };
}

void TestProductionVertexPacking() {
    const std::vector<DirectX::XMFLOAT3> positions = {
        { -12.5f, 0.25f, -3.0f },
        {  12.5f, 10.25f, -3.0f }, // flat in Z to exercise min scale guard
        {   3.75f, 7.125f, -3.0f },
    };
    DirectX::XMFLOAT3 offset{};
    DirectX::XMFLOAT3 scale{};
    MeshletScene::ComputeLocalAabb(positions, offset, scale);
    CHECK(offset.x == -12.5f && offset.y == 0.25f && offset.z == -3.0f);
    CHECK(scale.x == 25.0f && scale.y == 10.0f && scale.z >= 1e-6f);

    const std::array<DirectX::XMFLOAT3, 14> dirs = { {
        { 1, 0, 0 }, { -1, 0, 0 }, { 0, 1, 0 }, { 0, -1, 0 }, { 0, 0, 1 }, { 0, 0, -1 },
        { 1, 1, 1 }, { -1, 1, 1 }, { 1, -1, 1 }, { 1, 1, -1 },
        { -1, -1, 1 }, { -1, 1, -1 }, { 1, -1, -1 }, { -1, -1, -1 },
    } };

    const DirectX::XMFLOAT2 uv0{ 0.375f, 0.8125f };
    const DirectX::XMFLOAT2 uv1{ -1.25f, 2.5f };

    for (const auto& pos : positions) {
        for (DirectX::XMFLOAT3 d : dirs) {
            const float inv = 1.0f / std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
            d.x *= inv;
            d.y *= inv;
            d.z *= inv;

            for (float sign : { -1.0f, 1.0f }) {
                const MeshletVertex packed = MeshletScene::PackVertex(
                    pos, offset, scale, d, DirectX::XMFLOAT4{ d.x, d.y, d.z, sign }, uv0, uv1);

                const DirectX::XMFLOAT3 dp = UnpackPositionHlsl(packed, offset, scale);
                CHECK(std::abs(dp.x - pos.x) < 5e-4f);
                CHECK(std::abs(dp.y - pos.y) < 5e-4f);
                CHECK(std::abs(dp.z - pos.z) < 5e-4f);

                const DirectX::XMFLOAT3 dn = UnpackNormalHlsl(packed.packedNormal);
                const float dotN = d.x * dn.x + d.y * dn.y + d.z * dn.z;
                CHECK(dotN > 0.99999f);

                const DirectX::XMFLOAT4 dt = UnpackTangentHlsl(packed.packedTangent);
                const float dotT = d.x * dt.x + d.y * dt.y + d.z * dt.z;
                CHECK(dotT > 0.99995f);
                CHECK(dt.w == sign);

                const DirectX::XMFLOAT2 duv0 = UnpackHalf2Hlsl(packed.packedUv0);
                const DirectX::XMFLOAT2 duv1 = UnpackHalf2Hlsl(packed.packedUv1);
                CHECK(std::abs(duv0.x - uv0.x) < 1e-3f && std::abs(duv0.y - uv0.y) < 1e-3f);
                CHECK(std::abs(duv1.x - uv1.x) < 1e-3f && std::abs(duv1.y - uv1.y) < 1e-3f);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Production SamplerManager::SamplerKey & SamplerKeyHash Tests
// -----------------------------------------------------------------------------
void TestProductionSamplerBorderColor() {
    D3D12_SAMPLER_DESC blackDesc{
        .Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        .AddressU = D3D12_TEXTURE_ADDRESS_MODE_BORDER,
        .AddressV = D3D12_TEXTURE_ADDRESS_MODE_BORDER,
        .AddressW = D3D12_TEXTURE_ADDRESS_MODE_BORDER,
        .MipLODBias = 0.0f,
        .MaxAnisotropy = 1,
        .ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER,
        .BorderColor = { 0.0f, 0.0f, 0.0f, 1.0f },
        .MinLOD = 0.0f,
        .MaxLOD = D3D12_FLOAT32_MAX,
    };
    D3D12_SAMPLER_DESC whiteDesc = blackDesc;
    whiteDesc.BorderColor[0] = 1.0f;
    whiteDesc.BorderColor[1] = 1.0f;
    whiteDesc.BorderColor[2] = 1.0f;
    whiteDesc.BorderColor[3] = 1.0f;

    const SamplerManager::SamplerKey blackKey = SamplerManager::MakeSamplerKey(blackDesc);
    const SamplerManager::SamplerKey whiteKey = SamplerManager::MakeSamplerKey(whiteDesc);
    CHECK(blackKey != whiteKey);

    std::unordered_map<SamplerManager::SamplerKey, uint32_t, SamplerManager::SamplerKeyHash> cache;
    cache.emplace(blackKey, 0u);
    cache.emplace(whiteKey, 1u);
    CHECK(cache.size() == 2);
    CHECK(cache[blackKey] == 0u);
    CHECK(cache[whiteKey] == 1u);
}

// -----------------------------------------------------------------------------
// 3. Production GpuUploader::StagingRing Tests
// -----------------------------------------------------------------------------
void TestProductionStagingRing() {
    GpuUploader::StagingRing ring{};
    ring.Reset(1024);

    uint64_t off = 0;
    CHECK(ring.TryReserve(768, 16, off) && off == 0);
    uint64_t batch1End = 0;
    uint64_t batch1Bytes = 0;
    ring.CommitBatch(batch1End, batch1Bytes);
    CHECK(batch1End == 768 && batch1Bytes == 768);

    // Reclaim batch 1 partially by simulating an earlier 512-byte batch + 256-byte batch
    ring.Reset(1024);
    CHECK(ring.TryReserve(512, 16, off) && off == 0);
    uint64_t endA = 0, bytesA = 0;
    ring.CommitBatch(endA, bytesA);
    CHECK(ring.TryReserve(256, 16, off) && off == 512);
    uint64_t endB = 0, bytesB = 0;
    ring.CommitBatch(endB, bytesB);
    ring.ReclaimBatch(endA, bytesA);
    CHECK(ring.head == 512 && ring.tail == 768 && ring.usedBytes == 256);

    // Exact wrap-around fill to head (512 bytes at offset 0)
    CHECK(ring.TryReserve(512, 16, off) && off == 0);
    CHECK(ring.tail == 512 && ring.head == 512 && ring.usedBytes == 1024);

    // Ring is full: next reserve must fail
    CHECK(!ring.TryReserve(16, 16, off));

    // Rollback active batch restores tail and usedBytes
    ring.RollbackActiveBatch();
    CHECK(ring.tail == 768 && ring.usedBytes == 256 && ring.activeBatchBytes == 0);

    // Reclaiming remaining batch resets ring when idle
    ring.ReclaimBatch(endB, bytesB);
    ring.ResetIfIdle(false);
    CHECK(ring.head == 0 && ring.tail == 0 && ring.usedBytes == 0);
}

// -----------------------------------------------------------------------------
// 4. Production HdrPipeline Dispatch & Root Constants Tests
// -----------------------------------------------------------------------------
void TestProductionHdrPipeline() {
    static_assert(sizeof(TonemapRootConstants) == 16 * sizeof(uint32_t));
    static_assert(HdrPipeline::kHdrFormat == DXGI_FORMAT_R16G16B16A16_FLOAT);
    static_assert(HdrPipeline::kLdrFormat == DXGI_FORMAT_R8G8B8A8_UNORM);
    CHECK(HdrPipeline::ComputeThreadGroups(0) == 0);
    CHECK(HdrPipeline::ComputeThreadGroups(1) == 1);
    CHECK(HdrPipeline::ComputeThreadGroups(8) == 1);
    CHECK(HdrPipeline::ComputeThreadGroups(9) == 2);
    CHECK(HdrPipeline::ComputeThreadGroups(1280) == 160);
    CHECK(HdrPipeline::ComputeThreadGroups(720) == 90);
}

} // namespace

int main() {
    TestProductionVertexPacking();
    TestProductionSamplerBorderColor();
    TestProductionStagingRing();
    TestProductionHdrPipeline();
    std::printf("All ModernRenderer unit tests PASSED.\n");
    return 0;
}
