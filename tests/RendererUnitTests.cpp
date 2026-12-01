#include "GpuUploader.hpp"
#include "HdrPipeline.hpp"
#include "MeshletScene.hpp"
#include "SamplerManager.hpp"
#include "SceneConstants.hpp"
#include "SunAtmosphere.hpp"

#include <DirectXMath.h>
#include <DirectXPackedVector.h>

#include <algorithm>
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

// -----------------------------------------------------------------------------
// 5. SceneConstants Layout, EV100 Pre-Exposure & Sun Direction Tests
// -----------------------------------------------------------------------------
void TestSceneConstantsAndEv100() {
    static_assert(sizeof(DirectionalLightData) == 32);
    static_assert(alignof(DirectionalLightData) == 16);
    static_assert(sizeof(SceneConstantsData) == 304);
    static_assert(offsetof(SceneConstantsData, atmosphereScales) == 288);
    static_assert((sizeof(SceneConstantsData) % 16) == 0);
    static_assert(sizeof(TransmittanceLutRootConstants) == 16 * sizeof(uint32_t));
    static_assert(sizeof(SkySunRootConstants) == 16 * sizeof(uint32_t));
    static_assert(SunAtmosphere::kTransmittanceLutWidth == 256);
    static_assert(SunAtmosphere::kTransmittanceLutHeight == 64);
    static_assert(SunAtmosphere::kTransmittanceLutFormat == DXGI_FORMAT_R16G16B16A16_FLOAT);

    const PhysicalCameraExposure sunny16{};
    const float ev100 = sunny16.GetEv100();
    CHECK(ev100 >= 14.5f && ev100 <= 15.0f);

    const float preExposure = sunny16.GetPreExposure();
    const float expectedPreExposure = 1.0f / (1.2f * std::exp2(ev100));
    CHECK(std::abs(preExposure - expectedPreExposure) < 1e-10f);

    // 130,000 lux direct illuminance * preExposure must remain well below FP16 max (65,504)
    constexpr float kFp16Max = 65504.0f;
    const float preExposedSunLux = 130000.0f * preExposure;
    CHECK(preExposedSunLux > 1.0f && preExposedSunLux < 10.0f && preExposedSunLux < kFp16Max);

    // Verify default sun direction matches normalize(0.45, 0.80, -0.40)
    const SunLightSettings defaultSun{};
    const DirectX::XMFLOAT3 dir = defaultSun.ComputeDirection();
    const float expectedInvLen = 1.0f / std::sqrt(0.45f * 0.45f + 0.80f * 0.80f + 0.40f * 0.40f);
    CHECK(std::abs(dir.x - 0.45f * expectedInvLen) < 1e-5f);
    CHECK(std::abs(dir.y - 0.80f * expectedInvLen) < 1e-5f);
    CHECK(std::abs(dir.z - (-0.40f) * expectedInvLen) < 1e-5f);

    // Verify unit length across elevation sweep
    for (float el = SunLightSettings::kMinElevationRadians; el <= SunLightSettings::kMaxElevationRadians; el += 0.1f) {
        SunLightSettings sun = defaultSun;
        sun.elevationRadians = el;
        const DirectX::XMFLOAT3 d = sun.ComputeDirection();
        const float len = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
        CHECK(std::abs(len - 1.0f) < 1e-5f);
    }
}

// -----------------------------------------------------------------------------
// 6. Sun-Disc Area Specular Representative Point Clamping Tests
// -----------------------------------------------------------------------------
DirectX::XMFLOAT3 ClosestPointOnSunDiscHlsl(
    const DirectX::XMFLOAT3& reflDir,
    const DirectX::XMFLOAT3& sunDir,
    float sunAngularRadius) noexcept {
    const float cosRadius = std::cos(sunAngularRadius);
    const float sinRadius = std::sin(sunAngularRadius);
    const float cosAngle = reflDir.x * sunDir.x + reflDir.y * sunDir.y + reflDir.z * sunDir.z;
    if (cosAngle >= cosRadius) {
        return reflDir;
    }

    const DirectX::XMFLOAT3 perp{
        reflDir.x - sunDir.x * cosAngle,
        reflDir.y - sunDir.y * cosAngle,
        reflDir.z - sunDir.z * cosAngle,
    };
    const float perpLenSq = perp.x * perp.x + perp.y * perp.y + perp.z * perp.z;
    if (perpLenSq > 1e-12f) {
        const float invPerp = 1.0f / std::sqrt(perpLenSq);
        const DirectX::XMFLOAT3 candidate{
            sunDir.x * cosRadius + (perp.x * invPerp) * sinRadius,
            sunDir.y * cosRadius + (perp.y * invPerp) * sinRadius,
            sunDir.z * cosRadius + (perp.z * invPerp) * sinRadius,
        };
        const float invLen = 1.0f / std::sqrt(
            candidate.x * candidate.x + candidate.y * candidate.y + candidate.z * candidate.z);
        return DirectX::XMFLOAT3{ candidate.x * invLen, candidate.y * invLen, candidate.z * invLen };
    }
    return sunDir;
}

void TestSunDiscRepresentativePoint() {
    constexpr float kRadius = SunLightSettings::kDefaultAngularRadiusRad;
    const DirectX::XMFLOAT3 sunDir{ 0.0f, 1.0f, 0.0f };

    const auto dot3 = [](const DirectX::XMFLOAT3& a, const DirectX::XMFLOAT3& b) noexcept {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    };

    // 1. Inside disc (half-radius): returns reflDir unchanged
    {
        const float a = 0.5f * kRadius;
        const DirectX::XMFLOAT3 r{ std::sin(a), std::cos(a), 0.0f };
        const DirectX::XMFLOAT3 rep = ClosestPointOnSunDiscHlsl(r, sunDir, kRadius);
        CHECK(std::abs(rep.x - r.x) < 1e-6f && std::abs(rep.y - r.y) < 1e-6f && std::abs(rep.z - r.z) < 1e-6f);
    }

    // 2. Boundary & outside edge angles (including 90 deg, near-180 deg, exact 180 deg opposite)
    const std::array<float, 6> testAngles = {
        kRadius,
        2.0f * kRadius,
        0.5f,
        DirectX::XM_PIDIV2,
        DirectX::XM_PI - 1e-4f,
        DirectX::XM_PI,
    };
    const float cosRadius = std::cos(kRadius);
    for (float angle : testAngles) {
        const DirectX::XMFLOAT3 r{ std::sin(angle), std::cos(angle), 0.0f };
        const DirectX::XMFLOAT3 rep = ClosestPointOnSunDiscHlsl(r, sunDir, kRadius);
        const float len = std::sqrt(dot3(rep, rep));
        CHECK(std::isfinite(len) && std::abs(len - 1.0f) < 1e-5f);
        CHECK(dot3(rep, sunDir) >= cosRadius - 1e-6f);
    }
}

// -----------------------------------------------------------------------------
// 7. EON Rough Diffuse Energy Conservation & Non-Negativity Tests
// -----------------------------------------------------------------------------
float EvaluateEonDiffuseHlsl(float albedo, float roughness, float ndotv, float ndotl, float ldotv) noexcept {
    constexpr float kPi = 3.14159265359f;
    constexpr float c1 = 0.5f - 2.0f / (3.0f * kPi);
    constexpr float c2 = 2.0f / 3.0f - 28.0f / (15.0f * kPi);

    const float r = std::clamp(roughness, 0.0f, 1.0f);
    const float AF = 1.0f / (1.0f + c1 * r);

    const float s = ldotv - ndotl * ndotv;
    const float t = (s > 0.0f) ? std::max({ ndotl, ndotv, 1e-6f }) : 1.0f;
    const float fSs = (albedo / kPi) * AF * std::max(1.0f + r * (s / t), 0.0f);

    const auto evalEFonApprox = [r, AF](float mu) noexcept {
        const float x = std::clamp(1.0f - mu, 0.0f, 1.0f);
        const float g = x * (0.0571085289f + x * (0.491881867f + x * (-0.332181442f + x * 0.0714429953f)));
        return AF * (1.0f + r * g);
    };

    const float eO = evalEFonApprox(ndotv);
    const float eI = evalEFonApprox(ndotl);
    const float eAvg = AF * (1.0f + r * c2);
    const float rhoMs = (albedo * albedo * eAvg) / std::max(1.0f - albedo * (1.0f - eAvg), 1e-6f);
    const float fMs = (rhoMs / kPi) *
        std::clamp(1.0f - eO, 0.0f, 1.0f) *
        std::clamp(1.0f - eI, 0.0f, 1.0f) /
        std::max(1.0f - eAvg, 1e-6f);

    return fSs + fMs;
}

void TestEonDiffuseEnergyConservation() {
    constexpr float kPi = 3.14159265359f;

    // Roughness 0 must reduce identically to Lambert (albedo / PI)
    for (float albedo : { 0.1f, 0.5f, 1.0f }) {
        const float val = EvaluateEonDiffuseHlsl(albedo, 0.0f, 0.7f, 0.6f, 0.2f);
        CHECK(std::abs(val - albedo / kPi) < 1e-6f);
    }

    // White-furnace test (albedo = 1.0): directional albedo over hemisphere must be ~1.0 and BRDF >= 0
    constexpr int kMuSteps = 64;
    constexpr int kPhiSteps = 64;
    for (float roughness : { 0.0f, 0.25f, 0.5f, 0.75f, 1.0f }) {
        for (float ndotv : { 0.08f, 0.35f, 0.7f, 1.0f }) {
            const float sinV = std::sqrt(std::max(0.0f, 1.0f - ndotv * ndotv));
            double integral = 0.0;
            for (int im = 0; im < kMuSteps; ++im) {
                const float ndotl = (static_cast<float>(im) + 0.5f) / static_cast<float>(kMuSteps);
                const float sinL = std::sqrt(std::max(0.0f, 1.0f - ndotl * ndotl));
                for (int ip = 0; ip < kPhiSteps; ++ip) {
                    const float phi = (static_cast<float>(ip) + 0.5f) * (2.0f * kPi / static_cast<float>(kPhiSteps));
                    const float ldotv = ndotl * ndotv + sinL * sinV * std::cos(phi);
                    const float brdf = EvaluateEonDiffuseHlsl(1.0f, roughness, ndotv, ndotl, ldotv);
                    CHECK(std::isfinite(brdf) && brdf >= 0.0f);
                    integral += static_cast<double>(brdf) * static_cast<double>(ndotl) *
                        (1.0 / static_cast<double>(kMuSteps)) *
                        (2.0 * static_cast<double>(kPi) / static_cast<double>(kPhiSteps));
                }
            }
            CHECK(std::abs(integral - 1.0) < 2e-3);
        }
    }
}

} // namespace

int main() {
    TestProductionVertexPacking();
    TestProductionSamplerBorderColor();
    TestProductionStagingRing();
    TestProductionHdrPipeline();
    TestSceneConstantsAndEv100();
    TestSunDiscRepresentativePoint();
    TestEonDiffuseEnergyConservation();
    std::printf("All ModernRenderer unit tests PASSED.\n");
    return 0;
}
