#include "GpuUploader.hpp"
#include "HdrPipeline.hpp"
#include "MeshletScene.hpp"
#include "EternaPolyClodHelpers.hpp"
#include "EternaPolyTypes.hpp"
#include "SamplerManager.hpp"
#include "SceneConstants.hpp"
#include "SunAtmosphere.hpp"
#include "EternaShadowMap.hpp"
#include "LocalLightSystem.hpp"

#include <clusterlod.h>
#include <meshoptimizer.h>
#include <DirectXMath.h>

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
static_assert(sizeof(MeshletVertex) == 32);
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

    // Tiled scene UVs can be large; float16 would quantize away the fractional
    // part (e.g. 53768.98 -> 53760), breaking both texturing and the UV checker.
    const DirectX::XMFLOAT2 uv0{ 53768.98f, -23371.19f };
    const DirectX::XMFLOAT2 uv1{ 333.366f, 0.8125f };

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

                const DirectX::XMFLOAT2 duv0 = packed.uv0;
                const DirectX::XMFLOAT2 duv1 = packed.uv1;
                CHECK(std::abs(duv0.x - uv0.x) < 1e-6f && std::abs(duv0.y - uv0.y) < 1e-6f);
                CHECK(std::abs(duv1.x - uv1.x) < 1e-6f && std::abs(duv1.y - uv1.y) < 1e-6f);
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
// 4. Production HdrPipeline Dispatch, Root Constants, Tonemappers & Auto-Exposure Tests
// -----------------------------------------------------------------------------
struct Vec3 { float r, g, b; };

Vec3 Mul3x3(const float m[3][3], Vec3 v) noexcept {
    return Vec3{
        m[0][0] * v.r + m[0][1] * v.g + m[0][2] * v.b,
        m[1][0] * v.r + m[1][1] * v.g + m[1][2] * v.b,
        m[2][0] * v.r + m[2][1] * v.g + m[2][2] * v.b,
    };
}

float Rec709Lum(Vec3 c) noexcept {
    return c.r * 0.2126f + c.g * 0.7152f + c.b * 0.0722f;
}

Vec3 AgxDefaultContrastHlsl(Vec3 x) noexcept {
    auto poly = [](float v) noexcept {
        const float x2 = v * v;
        const float x4 = x2 * x2;
        return 15.5f * x4 * x2 - 40.14f * x4 * v + 31.96f * x4
             - 6.868f * x2 * v + 0.4298f * x2 + 0.1191f * v - 0.00232f;
    };
    return Vec3{
        std::clamp(poly(x.r), 0.0f, 1.0f),
        std::clamp(poly(x.g), 0.0f, 1.0f),
        std::clamp(poly(x.b), 0.0f, 1.0f),
    };
}

Vec3 AgxTonemapHlsl(Vec3 color, bool punchy) noexcept {
    static constexpr float kInset[3][3] = {
        { 0.842479062253094f,  0.0784335999999992f, 0.0792237451477643f },
        { 0.0423282422610123f, 0.878468636469772f,  0.0791661274605434f },
        { 0.0423756549057051f, 0.0784336f,          0.879142973793104f  },
    };
    static constexpr float kOutset[3][3] = {
        {  1.19687900512017f,   -0.0980208811401368f, -0.0990297440797205f },
        { -0.0528968517574562f,  1.15190312990417f,   -0.0989611768448433f },
        { -0.0529716355144438f, -0.0980434501171241f,  1.15107367264116f   },
    };
    static constexpr float kMinEv = -12.47393f;
    static constexpr float kMaxEv =   4.026069f;

    Vec3 val = Mul3x3(kInset, Vec3{ std::max(color.r, 0.0f), std::max(color.g, 0.0f), std::max(color.b, 0.0f) });
    auto logEnc = [](float v) noexcept {
        const float lv = std::clamp(std::log2(std::max(v, 1e-10f)), kMinEv, kMaxEv);
        return (lv - kMinEv) / (kMaxEv - kMinEv);
    };
    val = AgxDefaultContrastHlsl(Vec3{ logEnc(val.r), logEnc(val.g), logEnc(val.b) });
    if (punchy) {
        val.r = std::pow(std::max(val.r, 0.0f), 1.35f);
        val.g = std::pow(std::max(val.g, 0.0f), 1.35f);
        val.b = std::pow(std::max(val.b, 0.0f), 1.35f);
        const float luma = Rec709Lum(val);
        val.r = luma + 1.4f * (val.r - luma);
        val.g = luma + 1.4f * (val.g - luma);
        val.b = luma + 1.4f * (val.b - luma);
    }
    val = Mul3x3(kOutset, val);
    return Vec3{
        std::clamp(std::pow(std::max(val.r, 0.0f), 2.2f), 0.0f, 1.0f),
        std::clamp(std::pow(std::max(val.g, 0.0f), 2.2f), 0.0f, 1.0f),
        std::clamp(std::pow(std::max(val.b, 0.0f), 2.2f), 0.0f, 1.0f),
    };
}

Vec3 KhronosPbrNeutralHlsl(Vec3 color) noexcept {
    color = Vec3{ std::max(color.r, 0.0f), std::max(color.g, 0.0f), std::max(color.b, 0.0f) };
    constexpr float startCompression = 0.8f - 0.04f;
    constexpr float desaturation = 0.15f;

    const float x = std::min({ color.r, color.g, color.b });
    const float offset = (x < 0.08f) ? (x - 6.25f * x * x) : 0.04f;
    color = Vec3{ color.r - offset, color.g - offset, color.b - offset };

    const float peak = std::max({ color.r, color.g, color.b });
    if (peak < startCompression) {
        return Vec3{ std::clamp(color.r, 0.0f, 1.0f), std::clamp(color.g, 0.0f, 1.0f), std::clamp(color.b, 0.0f, 1.0f) };
    }
    const float d = 1.0f - startCompression;
    const float newPeak = 1.0f - d * d / (peak + d - startCompression);
    color = Vec3{ color.r * (newPeak / peak), color.g * (newPeak / peak), color.b * (newPeak / peak) };
    const float g = 1.0f - 1.0f / (desaturation * (peak - newPeak) + 1.0f);
    return Vec3{
        std::clamp(color.r + (newPeak - color.r) * g, 0.0f, 1.0f),
        std::clamp(color.g + (newPeak - color.g) * g, 0.0f, 1.0f),
        std::clamp(color.b + (newPeak - color.b) * g, 0.0f, 1.0f),
    };
}

Vec3 AcesFittedHlsl(Vec3 color) noexcept {
    static constexpr float kIn[3][3] = {
        { 0.59719f, 0.35458f, 0.04823f },
        { 0.07600f, 0.90834f, 0.01566f },
        { 0.02840f, 0.13383f, 0.83777f },
    };
    static constexpr float kOut[3][3] = {
        {  1.60475f, -0.53108f, -0.07367f },
        { -0.10208f,  1.10813f, -0.00605f },
        { -0.00327f, -0.07276f,  1.07602f },
    };
    Vec3 v = Mul3x3(kIn, Vec3{ std::max(color.r, 0.0f), std::max(color.g, 0.0f), std::max(color.b, 0.0f) });
    auto rrt = [](float x) noexcept {
        return (x * (x + 0.0245786f) - 0.000090537f) / (x * (0.983729f * x + 0.4329510f) + 0.238081f);
    };
    v = Mul3x3(kOut, Vec3{ rrt(v.r), rrt(v.g), rrt(v.b) });
    return Vec3{ std::clamp(v.r, 0.0f, 1.0f), std::clamp(v.g, 0.0f, 1.0f), std::clamp(v.b, 0.0f, 1.0f) };
}

float ComputeHistogramExposureMult(const std::vector<float>& lumas) noexcept {
    constexpr uint32_t kBins = HdrPipeline::kHistogramBinCount;
    constexpr float kMinLog = HdrPipeline::kMinLogLum;
    constexpr float kLogRange = HdrPipeline::kMaxLogLum - HdrPipeline::kMinLogLum;
    constexpr float kInvRange = 1.0f / kLogRange;

    std::array<uint32_t, kBins> hist{};
    for (float luma : lumas) {
        uint32_t bin = 0u;
        if (luma >= std::exp2(kMinLog)) {
            const float norm = std::clamp((std::log2(luma) - kMinLog) * kInvRange, 0.0f, 1.0f);
            bin = std::clamp(static_cast<uint32_t>(norm * 254.0f + 1.0f), 1u, 255u);
        }
        hist[bin] += 1u;
    }

    uint32_t totalWeight = 0u;
    for (uint32_t b = 1u; b < kBins; ++b) {
        totalWeight += hist[b];
    }
    const float lowCount = static_cast<float>(totalWeight) * 0.10f;
    const float highCount = static_cast<float>(totalWeight) * 0.90f;
    float cumulative = 0.0f;
    float keptWeight = 0.0f;
    float weightedLogSum = 0.0f;
    for (uint32_t b = 1u; b < kBins; ++b) {
        const float bw = static_cast<float>(hist[b]);
        const float bStart = cumulative;
        const float bEnd = cumulative + bw;
        cumulative = bEnd;
        const float overlap = std::max(0.0f, std::min(bEnd, highCount) - std::max(bStart, lowCount));
        if (overlap > 0.0f) {
            const float binLogLum = (static_cast<float>(b - 1u) / 254.0f) * kLogRange + kMinLog;
            weightedLogSum += binLogLum * overlap;
            keptWeight += overlap;
        }
    }
    const float targetLum = (keptWeight > 0.0f) ? std::exp2(weightedLogSum / keptWeight) : HdrPipeline::kKeyValue;
    return std::clamp(HdrPipeline::kKeyValue / std::max(targetLum, 1e-4f), 0.0625f, 16.0f);
}

void TestProductionHdrPipeline() {
    static_assert(sizeof(TonemapRootConstants) == 16 * sizeof(uint32_t));
    static_assert(sizeof(HdrAutoExposureRootConstants) == 16 * sizeof(uint32_t));
    static_assert(sizeof(HdrBloomRootConstants) == 16 * sizeof(uint32_t));
    static_assert(sizeof(GpuExposureState) == 32);
    static_assert(alignof(GpuExposureState) == 16);
    static_assert(HdrPipeline::kHdrFormat == DXGI_FORMAT_R16G16B16A16_FLOAT);
    static_assert(HdrPipeline::kLdrFormat == DXGI_FORMAT_R8G8B8A8_UNORM);
    CHECK(HdrPipeline::ComputeThreadGroups(0) == 0);
    CHECK(HdrPipeline::ComputeThreadGroups(1) == 1);
    CHECK(HdrPipeline::ComputeThreadGroups(8) == 1);
    CHECK(HdrPipeline::ComputeThreadGroups(9) == 2);
    CHECK(HdrPipeline::ComputeThreadGroups(1280) == 160);
    CHECK(HdrPipeline::ComputeThreadGroups(720) == 90);

    // Bloom mip chain calculation
    CHECK(HdrPipeline::ComputeBloomMipCount(0, 0) == 0);
    CHECK(HdrPipeline::ComputeBloomMipCount(1, 1) == 1);
    CHECK(HdrPipeline::ComputeBloomMipCount(2, 2) == 1);
    CHECK(HdrPipeline::ComputeBloomMipCount(8, 8) == 2);
    CHECK(HdrPipeline::ComputeBloomMipCount(320, 240) == 6);
    CHECK(HdrPipeline::ComputeBloomMipCount(1280, 720) == 6);
    CHECK(HdrPipeline::ComputeBloomMipCount(1920, 1080) == 6);

    // Verify all 4 tone mapping operators across black, gray ramp, and intense highlight
    auto checkOperator = [](auto fn, const char* /*name*/) {
        const Vec3 black = fn(Vec3{ 0.0f, 0.0f, 0.0f });
        CHECK(black.r == 0.0f && black.g == 0.0f && black.b == 0.0f);

        float prevLuma = -1.0f;
        const std::array<float, 9> ramp = { 0.0f, 0.01f, 0.05f, 0.18f, 0.5f, 1.0f, 4.0f, 16.0f, 1000.0f };
        for (float v : ramp) {
            const Vec3 out = fn(Vec3{ v, v, v });
            CHECK(std::isfinite(out.r) && std::isfinite(out.g) && std::isfinite(out.b));
            CHECK(out.r >= 0.0f && out.r <= 1.0f);
            CHECK(out.g >= 0.0f && out.g <= 1.0f);
            CHECK(out.b >= 0.0f && out.b <= 1.0f);
            // Neutral gray must remain achromatic
            CHECK(std::abs(out.r - out.g) < 1e-3f);
            CHECK(std::abs(out.g - out.b) < 1e-3f);
            const float luma = Rec709Lum(out);
            CHECK(luma >= prevLuma - 1e-5f);
            prevLuma = luma;
        }

        const Vec3 hot = fn(Vec3{ 50.0f, 2.0f, 0.5f });
        CHECK(std::isfinite(hot.r) && std::isfinite(hot.g) && std::isfinite(hot.b));
        CHECK(hot.r >= 0.0f && hot.r <= 1.0f && hot.g >= 0.0f && hot.g <= 1.0f && hot.b >= 0.0f && hot.b <= 1.0f);
        CHECK(hot.r >= hot.g && hot.g >= hot.b);
    };
    checkOperator([](Vec3 c) { return AgxTonemapHlsl(c, false); }, "AgX");
    checkOperator([](Vec3 c) { return AgxTonemapHlsl(c, true); }, "AgX Punchy");
    checkOperator([](Vec3 c) { return KhronosPbrNeutralHlsl(c); }, "PBR Neutral");
    checkOperator([](Vec3 c) { return AcesFittedHlsl(c); }, "ACES");

    // Verify AgX smoothly desaturates intense saturated highlight toward white
    const Vec3 agxHot = AgxTonemapHlsl(Vec3{ 50.0f, 2.0f, 0.5f }, false);
    CHECK(agxHot.b > 0.3f && agxHot.g > 0.4f);

    // Histogram auto-exposure convergence & outlier rejection
    {
        std::vector<float> midGray(1000, 0.18f);
        const float mult = ComputeHistogramExposureMult(midGray);
        CHECK(std::abs(mult - 1.0f) < 0.08f);
    }
    {
        std::vector<float> dimScene(1000, 0.0225f); // -3 EV below 0.18
        const float mult = ComputeHistogramExposureMult(dimScene);
        CHECK(mult > 7.2f && mult < 8.8f);
    }
    {
        std::vector<float> outlierScene(950, 0.18f);
        outlierScene.resize(1000, 1000.0f); // 5% extreme sun pixels
        const float mult = ComputeHistogramExposureMult(outlierScene);
        CHECK(std::abs(mult - 1.0f) < 0.10f);
    }
}

// -----------------------------------------------------------------------------
// 5. SceneConstants Layout, EV100 Pre-Exposure & Sun Direction Tests
// -----------------------------------------------------------------------------
void TestSceneConstantsAndEv100() {
    static_assert(sizeof(DirectionalLightData) == 32);
    static_assert(alignof(DirectionalLightData) == 16);
    static_assert(sizeof(SceneConstantsData) == 368);
    static_assert(offsetof(SceneConstantsData, atmosphereScales) == 288);
    static_assert(offsetof(SceneConstantsData, eternaShadowCbvIndex) == 304);
    static_assert(offsetof(SceneConstantsData, eternaShadowFlags) == 316);
    static_assert(offsetof(SceneConstantsData, localLightsSrvIndex) == 320);
    static_assert(offsetof(SceneConstantsData, clusterLightMasksSrvIndex) == 324);
    static_assert(offsetof(SceneConstantsData, clusterZMin) == 352);
    static_assert((sizeof(SceneConstantsData) % 16) == 0);
    static_assert(sizeof(EternaShadowClipmapLevel) == 80);
    static_assert(sizeof(EternaShadowPhysicalPageMeta) == 16);
    static_assert((sizeof(EternaShadowFrameConstantsData) % 16) == 0);
    static_assert(sizeof(GpuLocalLight) == 96);
    static_assert(sizeof(EternaLocalShadowView) == 256);
    static_assert(EternaShadowMap::kMaxLocalShadowViews == 576u);
    static_assert(EternaShadowMap::kLocalVirtualPages == 16384u);
    static_assert(EternaShadowMap::kTotalVirtualPages == 28672u);
    static_assert(EternaShadowMap::kVirtualSize == EternaShadowMap::kPagesPerAxis * EternaShadowMap::kPageSize);
    static_assert(EternaShadowMap::kSunVirtualPages == EternaShadowMap::kClipmapLevels * EternaShadowMap::kPagesPerLevel);
    static_assert(EternaShadowMap::kTotalVirtualPages == EternaShadowMap::kSunVirtualPages + EternaShadowMap::kLocalVirtualPages);
    static_assert(EternaShadowMap::kMaxPhysicalPages == EternaShadowMap::kPhysPagesX * EternaShadowMap::kPhysPagesY);
    static_assert(EternaShadowMap::kLocalPhysPageOffset == EternaShadowMap::kSunMaxPhysicalPages);
    static_assert(EternaShadowMap::kMaxPhysicalPages == EternaShadowMap::kSunMaxPhysicalPages + EternaShadowMap::kLocalMaxPhysicalPages);
    static_assert(EternaShadowMap::kLocalMaxPhysicalPages == 1536u);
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

    // Verify PhysicalCameraExposure stop stepping, EV deltas, formatting, and reset
    {
        PhysicalCameraExposure cam{};
        // Aperture stops: f/1.4 -> f/22 (~1 EV per stop, clamped at ends)
        cam.aperture = 1.4f;
        cam.StepAperture(-5);
        CHECK(cam.aperture == 1.4f);
        for (size_t i = 1; i < PhysicalCameraExposure::kApertureStops.size(); ++i) {
            const float prevEv = cam.GetEv100();
            cam.StepAperture(1);
            CHECK(cam.aperture == PhysicalCameraExposure::kApertureStops[i]);
            const float evDelta = cam.GetEv100() - prevEv;
            CHECK(evDelta > 0.90f && evDelta < 1.10f);
        }
        cam.StepAperture(5);
        CHECK(cam.aperture == 22.0f);

        // Shutter stops: 1/4000s -> 1.0s (clamped at ends)
        cam.shutterSpeed = 1.0f / 4000.0f;
        cam.StepShutter(-5);
        CHECK(cam.shutterSpeed == 1.0f / 4000.0f);
        for (size_t i = 1; i < PhysicalCameraExposure::kShutterStops.size(); ++i) {
            const float prevEv = cam.GetEv100();
            cam.StepShutter(1);
            CHECK(cam.shutterSpeed == PhysicalCameraExposure::kShutterStops[i]);
            CHECK(cam.GetEv100() < prevEv);
        }
        cam.StepShutter(5);
        CHECK(cam.shutterSpeed == 1.0f);

        char shBuf[32]{};
        PhysicalCameraExposure::FormatShutterSpeed(1.0f / 4000.0f, shBuf, sizeof(shBuf));
        CHECK(std::strcmp(shBuf, "1/4000s") == 0);
        PhysicalCameraExposure::FormatShutterSpeed(1.0f / 100.0f, shBuf, sizeof(shBuf));
        CHECK(std::strcmp(shBuf, "1/100s") == 0);
        PhysicalCameraExposure::FormatShutterSpeed(1.0f, shBuf, sizeof(shBuf));
        CHECK(std::strcmp(shBuf, "1.0s") == 0);

        // ISO stops: 50 -> 6400 (exact -1.0 EV per stop, clamped at ends)
        cam.iso = 50.0f;
        cam.StepIso(-5);
        CHECK(cam.iso == 50.0f);
        for (size_t i = 1; i < PhysicalCameraExposure::kIsoStops.size(); ++i) {
            const float prevEv = cam.GetEv100();
            cam.StepIso(1);
            CHECK(cam.iso == PhysicalCameraExposure::kIsoStops[i]);
            CHECK(std::abs((cam.GetEv100() - prevEv) - (-1.0f)) < 1e-4f);
        }
        cam.StepIso(5);
        CHECK(cam.iso == 6400.0f);

        // Reset restores exact Sunny 16 defaults
        cam.ResetToDefault();
        CHECK(cam.aperture == PhysicalCameraExposure::kDefaultAperture);
        CHECK(cam.shutterSpeed == PhysicalCameraExposure::kDefaultShutterSpeed);
        CHECK(cam.iso == PhysicalCameraExposure::kDefaultIso);
    }

    // Verify EternaShadow clipmap page-shift & Reverse-Z depth invariance across camera translation
    {
        const auto dot3 = [](const DirectX::XMFLOAT3& a, const DirectX::XMFLOAT3& b) {
            return a.x * b.x + a.y * b.y + a.z * b.z;
        };
        const auto norm3 = [&](const DirectX::XMFLOAT3& v) {
            const float inv = 1.0f / std::sqrt(dot3(v, v));
            return DirectX::XMFLOAT3{ v.x * inv, v.y * inv, v.z * inv };
        };
        const auto cross3 = [](const DirectX::XMFLOAT3& a, const DirectX::XMFLOAT3& b) {
            return DirectX::XMFLOAT3{ a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
        };

        const DirectX::XMFLOAT3 sunDir = norm3({ 0.45f, 0.80f, -0.40f });
        const DirectX::XMFLOAT3 lf{ -sunDir.x, -sunDir.y, -sunDir.z };
        const DirectX::XMFLOAT3 lr = norm3(cross3({ 0.0f, 1.0f, 0.0f }, lf));
        const DirectX::XMFLOAT3 lu = norm3(cross3(lf, lr));
        const DirectX::XMFLOAT3 sceneCenter{ 0.0f, 0.0f, 0.0f };
        const float depthOriginZ = dot3(sceneCenter, lf);
        const float depthHalfRange = 512.0f;
        const float sz = -1.0f / (2.0f * depthHalfRange);
        const float tz = (depthOriginZ + depthHalfRange) / (2.0f * depthHalfRange);

        const float extent = EternaShadowMap::kBaseClipmapExtent * 4.0f; // 32m
        const float pageWorld = extent / static_cast<float>(EternaShadowMap::kPagesPerAxis);
        const float sx = 2.0f / extent;
        const float sy = 2.0f / extent;

        const DirectX::XMFLOAT3 camA{ 0.0f, 0.0f, 0.0f };
        const DirectX::XMFLOAT3 camB{ 2.5f * lr.x - 1.3f * lu.x, 2.5f * lr.y - 1.3f * lu.y, 2.5f * lr.z - 1.3f * lu.z };

        auto project = [&](const DirectX::XMFLOAT3& camPos, const DirectX::XMFLOAT3& wp, int32_t& ox, int32_t& oy, DirectX::XMFLOAT3& ndc) {
            ox = static_cast<int32_t>(std::floor(dot3(camPos, lr) / pageWorld));
            oy = static_cast<int32_t>(std::floor(dot3(camPos, lu) / pageWorld));
            const float cx = static_cast<float>(ox) * pageWorld;
            const float cy = static_cast<float>(oy) * pageWorld;
            ndc.x = (dot3(wp, lr) - cx) * sx;
            ndc.y = (dot3(wp, lu) - cy) * sy;
            ndc.z = dot3(wp, lf) * sz + tz;
        };

        const DirectX::XMFLOAT3 pt{ 1.7f, 0.4f, -0.9f };
        int32_t oxA = 0, oyA = 0, oxB = 0, oyB = 0;
        DirectX::XMFLOAT3 ndcA{}, ndcB{};
        project(camA, pt, oxA, oyA, ndcA);
        project(camB, pt, oxB, oyB, ndcB);

        // Reverse-Z depth must be identical regardless of camera position
        CHECK(std::abs(ndcA.z - ndcB.z) < 1e-6f);

        // Page shift formula: oldVx = newVx + deltaX, oldVy = newVy - deltaY (DX12 UV.y flip)
        const int32_t dX = oxB - oxA;
        const int32_t dY = oyB - oyA;
        const int32_t vxA = static_cast<int32_t>(std::floor((ndcA.x * 0.5f + 0.5f) * EternaShadowMap::kPagesPerAxis));
        const int32_t vyA = static_cast<int32_t>(std::floor((0.5f - ndcA.y * 0.5f) * EternaShadowMap::kPagesPerAxis));
        const int32_t vxB = static_cast<int32_t>(std::floor((ndcB.x * 0.5f + 0.5f) * EternaShadowMap::kPagesPerAxis));
        const int32_t vyB = static_cast<int32_t>(std::floor((0.5f - ndcB.y * 0.5f) * EternaShadowMap::kPagesPerAxis));
        CHECK(vxB + dX == vxA);
        CHECK(vyB - dY == vyA);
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

// -----------------------------------------------------------------------------
// 8. EternaPoly CLOD DAG Error Monotonicity, Cluster Bounds & Struct Layout Tests
// -----------------------------------------------------------------------------
static_assert(sizeof(EternaPolyBvhNode) == 32);
static_assert(sizeof(EternaPolyGroup) == 32);
static_assert(sizeof(EternaPolyCluster) == 64);
static_assert(sizeof(EternaPolyPrimitiveInfo) == 32);
static_assert(sizeof(EternaPolyInstanceData) == 192);
static_assert((sizeof(EternaPolyFrameConstantsData) % 16) == 0);
static_assert(sizeof(EternaPolyQueueTable) == 48);

void TestEternaPolyClusterLodHierarchyAndInvariants() {
    // Build subdivided octahedron (20480 triangles) and run clodBuild + conservative error propagation + clodBuildHierarchy.
    std::vector<DirectX::XMFLOAT3> positions = {
        {  0.0f,  1.0f,  0.0f },
        {  1.0f,  0.0f,  0.0f },
        {  0.0f,  0.0f,  1.0f },
        { -1.0f,  0.0f,  0.0f },
        {  0.0f,  0.0f, -1.0f },
        {  0.0f, -1.0f,  0.0f },
    };
    std::vector<uint32_t> indices = {
        0, 1, 2,  0, 2, 3,  0, 3, 4,  0, 4, 1,
        5, 2, 1,  5, 3, 2,  5, 4, 3,  5, 1, 4,
    };
    for (int sub = 0; sub < 5; ++sub) {
        std::unordered_map<uint64_t, uint32_t> midpointCache;
        std::vector<uint32_t> nextIndices;
        nextIndices.reserve(indices.size() * 4);
        auto getMid = [&](uint32_t a, uint32_t b) -> uint32_t {
            const uint64_t key = (static_cast<uint64_t>(std::min(a, b)) << 32) | std::max(a, b);
            auto it = midpointCache.find(key);
            if (it != midpointCache.end()) return it->second;
            const DirectX::XMFLOAT3& va = positions[a];
            const DirectX::XMFLOAT3& vb = positions[b];
            DirectX::XMFLOAT3 m{ 0.5f * (va.x + vb.x), 0.5f * (va.y + vb.y), 0.5f * (va.z + vb.z) };
            const float invLen = 1.0f / std::sqrt(m.x * m.x + m.y * m.y + m.z * m.z);
            m.x *= invLen; m.y *= invLen; m.z *= invLen;
            const uint32_t idx = static_cast<uint32_t>(positions.size());
            positions.push_back(m);
            midpointCache[key] = idx;
            return idx;
        };
        for (size_t i = 0; i < indices.size(); i += 3) {
            const uint32_t a = indices[i];
            const uint32_t b = indices[i + 1];
            const uint32_t c = indices[i + 2];
            const uint32_t ab = getMid(a, b);
            const uint32_t bc = getMid(b, c);
            const uint32_t ca = getMid(c, a);
            nextIndices.insert(nextIndices.end(), { a, ab, ca,  ab, b, bc,  ca, bc, c,  ab, bc, ca });
        }
        indices.swap(nextIndices);
    }

    const clodConfig cfg = eterna_poly_clod::MakeEternaPolyClodConfig();
    CHECK(!cfg.simplify_fallback_sloppy);
    CHECK(!cfg.simplify_permissive);
    CHECK(cfg.simplify_fallback_permissive);
    CHECK(cfg.simplify_preserve_folds);
    CHECK(!cfg.simplify_error_clamped);

    clodMesh mesh{};
    mesh.indices = indices.data();
    mesh.index_count = indices.size();
    mesh.vertex_count = positions.size();
    mesh.vertex_positions = &positions[0].x;
    mesh.vertex_positions_stride = sizeof(DirectX::XMFLOAT3);

    struct RecCluster {
        int refined;
        size_t vertCount;
        size_t triCount;
        std::vector<uint32_t> localVerts;
        std::vector<uint8_t> localTris;
    };
    std::vector<clodGroup> groups;
    std::vector<uint32_t> groupClusterOffsets;
    std::vector<RecCluster> allClusters;

    clodBuild(cfg, mesh, [&](clodGroup g, const clodCluster* cls, size_t count) -> int {
        const int id = static_cast<int>(groups.size());
        groups.push_back(g);
        groupClusterOffsets.push_back(static_cast<uint32_t>(allClusters.size()));
        for (size_t i = 0; i < count; ++i) {
            CHECK(cls[i].vertex_count <= kEternaPolyMaxVerticesPerCluster);
            CHECK(cls[i].index_count / 3 <= kEternaPolyMaxTrianglesPerCluster);
            std::vector<uint32_t> lv(cls[i].vertex_count);
            std::vector<uint8_t> lt(cls[i].index_count);
            const size_t vc = clodLocalIndices(lv.data(), lt.data(), cls[i].indices, cls[i].index_count);
            CHECK(vc == cls[i].vertex_count && vc > 0);
            lv.resize(vc);
            allClusters.push_back(RecCluster{
                .refined = cls[i].refined,
                .vertCount = vc,
                .triCount = cls[i].index_count / 3,
                .localVerts = std::move(lv),
                .localTris = std::move(lt),
            });
        }
        return id;
    });

    CHECK(!groups.empty());
    std::vector<float> rawQemErrors(groups.size());
    std::vector<eterna_poly_clod::ErrorGroupView> errGroups(groups.size());
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        rawQemErrors[gi] = groups[gi].simplified.error;
        const uint32_t offset = groupClusterOffsets[gi];
        const uint32_t nextOffset = (gi + 1 < groups.size())
            ? groupClusterOffsets[gi + 1]
            : static_cast<uint32_t>(allClusters.size());
        errGroups[gi] = eterna_poly_clod::ErrorGroupView{
            .clusterOffset = offset,
            .clusterCount = nextOffset - offset,
            .reportedError = rawQemErrors[gi],
        };
    }
    std::vector<eterna_poly_clod::ErrorClusterView> errClusters(allClusters.size());
    for (size_t ci = 0; ci < allClusters.size(); ++ci) {
        errClusters[ci] = eterna_poly_clod::ErrorClusterView{
            .refinedGroup = allClusters[ci].refined,
            .primVertexIndices = allClusters[ci].localVerts,
            .localTriangles = allClusters[ci].localTris,
        };
    }
    const std::vector<float> conservativeErrors = eterna_poly_clod::ComputeConservativeGroupErrors(
        errGroups,
        errClusters,
        positions,
        positions);
    CHECK(conservativeErrors.size() == groups.size());
    size_t boundedTightlyCount = 0;
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        if (rawQemErrors[gi] < 1e29f) {
            CHECK(conservativeErrors[gi] >= rawQemErrors[gi]);
            if (groups[gi].depth >= 2 && conservativeErrors[gi] > rawQemErrors[gi] * 1.5f) {
                ++boundedTightlyCount;
            }
        }
        groups[gi].simplified.error = conservativeErrors[gi];
    }
    CHECK(boundedTightlyCount > 0);

    int maxDepth = 0;
    size_t rootCount = 0;
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        maxDepth = std::max(maxDepth, groups[gi].depth);
        if (groups[gi].simplified.error >= 1e30f) {
            ++rootCount;
        }
        const uint32_t offset = errGroups[gi].clusterOffset;
        const uint32_t count = errGroups[gi].clusterCount;
        // Continuous cut monotonicity: every cluster's refined child group must have <= parent's error
        for (uint32_t k = 0; k < count; ++k) {
            const RecCluster& rc = allClusters[offset + k];
            if (rc.refined >= 0) {
                CHECK(static_cast<size_t>(rc.refined) < groups.size());
                CHECK(groups[rc.refined].depth < groups[gi].depth);
                CHECK(groups[rc.refined].simplified.error <= groups[gi].simplified.error + 1e-6f);
            }
        }
    }
    CHECK(maxDepth >= 2);
    CHECK(rootCount >= 1);

    const size_t levelCount = static_cast<size_t>(maxDepth + 1);
    std::vector<clodNode> nodes(clodBuildHierarchyBound(groups.size(), kEternaPolyBvhNodeWidth, levelCount));
    const size_t nodeCount = clodBuildHierarchy(nodes.data(), groups.data(), groups.size(), kEternaPolyBvhNodeWidth, levelCount);
    CHECK(nodeCount > 0 && nodeCount <= nodes.size());
    for (size_t ni = 0; ni < nodeCount; ++ni) {
        const clodNode& n = nodes[ni];
        if (n.group >= 0) {
            CHECK(static_cast<size_t>(n.group) < groups.size());
            CHECK(n.bounds.error == groups[static_cast<size_t>(n.group)].simplified.error);
        } else {
            CHECK(n.child_count > 0 && n.child_offset + n.child_count <= nodeCount);
            for (unsigned int ci = 0; ci < n.child_count; ++ci) {
                CHECK(nodes[n.child_offset + ci].bounds.error <= n.bounds.error + 1e-6f);
            }
        }
    }
}

void TestEternaPolyNormalFlipErrorBound() {
    // 10m roof triangle where a 5cm chamfer corner collapse keeps position error tiny (0.05m)
    // but pulls a sideways wall normal (0, 0, 1) onto one corner of the flat roof.
    const std::vector<DirectX::XMFLOAT3> positions = {
        {  0.0f,  0.0f,  0.0f },  // 0: original roof corner
        { 10.0f,  0.0f,  0.0f },  // 1: roof corner
        {  0.0f,  0.0f, 10.0f },  // 2: roof corner
        {  0.0f, -0.05f, 0.0f },  // 3: 5cm chamfer vertex below corner 0
    };
    const std::vector<DirectX::XMFLOAT3> normals = {
        { 0.0f, 1.0f, 0.0f },
        { 0.0f, 1.0f, 0.0f },
        { 0.0f, 1.0f, 0.0f },
        { 0.0f, 0.0f, 1.0f },
    };

    const std::vector<uint32_t> cl0Verts = { 0u, 1u, 2u };
    const std::vector<uint8_t>  cl0Tris  = { 0u, 1u, 2u };
    const std::vector<uint32_t> cl1Verts = { 3u, 1u, 2u };
    const std::vector<uint8_t>  cl1Tris  = { 0u, 1u, 2u };

    const std::vector<eterna_poly_clod::ErrorGroupView> groups = {
        { .clusterOffset = 0u, .clusterCount = 1u, .reportedError = 0.01f },
        { .clusterOffset = 1u, .clusterCount = 1u, .reportedError = FLT_MAX },
    };
    const std::vector<eterna_poly_clod::ErrorClusterView> clusters = {
        { .refinedGroup = -1, .primVertexIndices = cl0Verts, .localTriangles = cl0Tris },
        { .refinedGroup =  0, .primVertexIndices = cl1Verts, .localTriangles = cl1Tris },
    };

    const std::vector<float> errs = eterna_poly_clod::ComputeConservativeGroupErrors(
        groups, clusters, positions, normals);
    CHECK(errs.size() == 2);
    // Shading-normal check must price the corrupted 10m roof triangle far above raw 0.05m position drift.
    CHECK(errs[0] > 2.0f);
    CHECK(errs[1] >= 1e29f);
}

// -----------------------------------------------------------------------------
// 9. SW Compute Rasterizer 24.8 Fixed-Point Top-Left Rule Shared-Edge Test
// -----------------------------------------------------------------------------
void TestSwRasterTopLeftSharedEdgeExclusivity() {
    struct Tri2D { float x0, y0, x1, y1, x2, y2; };
    auto rasterizeHits = [](const Tri2D& t, int width, int height, std::vector<int>& hits) {
        auto toFx = [](float p) -> int {
            return static_cast<int>(std::llround((p - 0.5f) * 256.0f));
        };
        const int fx0 = toFx(t.x0), fy0 = toFx(t.y0);
        const int fx1 = toFx(t.x1), fy1 = toFx(t.y1);
        const int fx2 = toFx(t.x2), fy2 = toFx(t.y2);

        const int minPx = std::max(0, (std::min({ fx0, fx1, fx2 }) + 255) >> 8);
        const int maxPx = std::min(width - 1, std::max({ fx0, fx1, fx2 }) >> 8);
        const int minPy = std::max(0, (std::min({ fy0, fy1, fy2 }) + 255) >> 8);
        const int maxPy = std::min(height - 1, std::max({ fy0, fy1, fy2 }) >> 8);

        const int dx01 = fx1 - fx0, dy01 = fy1 - fy0;
        const int dx12 = fx2 - fx1, dy12 = fy2 - fy1;
        const int dx20 = fx0 - fx2, dy20 = fy0 - fy2;
        const int64_t twiceArea =
            static_cast<int64_t>(dx01) * (fy2 - fy0) - static_cast<int64_t>(dy01) * (fx2 - fx0);
        CHECK(twiceArea > 0);

        auto bias = [](int dx, int dy) -> int64_t {
            return ((dy < 0) || (dy == 0 && dx > 0)) ? 0 : 1;
        };
        const int64_t b0 = bias(dx12, dy12);
        const int64_t b1 = bias(dx20, dy20);
        const int64_t b2 = bias(dx01, dy01);

        for (int py = minPy; py <= maxPy; ++py) {
            for (int px = minPx; px <= maxPx; ++px) {
                const int64_t sx = static_cast<int64_t>(px) * 256;
                const int64_t sy = static_cast<int64_t>(py) * 256;
                const int64_t c0 = static_cast<int64_t>(dx12) * (sy - fy1) - static_cast<int64_t>(dy12) * (sx - fx1);
                const int64_t c1 = static_cast<int64_t>(dx20) * (sy - fy2) - static_cast<int64_t>(dy20) * (sx - fx2);
                const int64_t c2 = static_cast<int64_t>(dx01) * (sy - fy0) - static_cast<int64_t>(dy01) * (sx - fx0);
                CHECK(c0 + c1 + c2 == twiceArea);
                if (c0 >= b0 && c1 >= b1 && c2 >= b2) {
                    hits[static_cast<size_t>(py) * width + px] += 1;
                }
            }
        }
    };

    // Test integer-aligned & axis-aligned shared edges across [2..12) x [2..12) quad split two ways:
    // Every strictly interior pixel center (px+0.5, py+0.5) must hit EXACTLY 1 triangle (0 cracks, 0 overdraw).
    constexpr int W = 16;
    constexpr int H = 16;
    {
        // Quad [2.5 .. 12.5] split along diagonal (12.5, 2.5) -> (2.5, 12.5) so ALL diagonal pixel centers lie strictly ON the shared edge!
        std::vector<int> hits(W * H, 0);
        rasterizeHits(Tri2D{ 2.5f, 2.5f, 12.5f, 2.5f, 2.5f, 12.5f }, W, H, hits);
        rasterizeHits(Tri2D{ 12.5f, 2.5f, 12.5f, 12.5f, 2.5f, 12.5f }, W, H, hits);
        for (int py = 3; py < 12; ++py) {
            for (int px = 3; px < 12; ++px) {
                CHECK(hits[static_cast<size_t>(py) * W + px] == 1);
            }
        }
        // Also verify pixel center at (2, 2) on Top-Left corner hits ONCE, while Bottom-Right corner (12, 12) hits ZERO
        CHECK(hits[2 * W + 2] == 1);
        CHECK(hits[12 * W + 12] == 0);
    }
    {
        // Vertical shared edge exactly along px = 7.5 (horizontal scanline test + left/right shared edge)
        std::vector<int> hits(W * H, 0);
        rasterizeHits(Tri2D{ 2.5f, 2.5f, 7.5f, 2.5f, 7.5f, 12.5f }, W, H, hits);
        rasterizeHits(Tri2D{ 2.5f, 2.5f, 7.5f, 12.5f, 2.5f, 12.5f }, W, H, hits);
        rasterizeHits(Tri2D{ 7.5f, 2.5f, 12.5f, 2.5f, 7.5f, 12.5f }, W, H, hits);
        rasterizeHits(Tri2D{ 12.5f, 2.5f, 12.5f, 12.5f, 7.5f, 12.5f }, W, H, hits);
        for (int py = 2; py < 12; ++py) {
            for (int px = 2; px < 12; ++px) {
                CHECK(hits[static_cast<size_t>(py) * W + px] == 1);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 10. VisShadeCS Homogeneous Barycentrics & Analytical UV Derivatives Test
// -----------------------------------------------------------------------------
void TestHomogeneousBarycentricsAndUvGradients() {
    struct Float4 { float x, y, z, w; };
    struct Float2 { float x, y; };

    auto evalAnalytic = [](
        const Float4& cp0, const Float4& cp1, const Float4& cp2,
        const Float2& uv0, const Float2& uv1, const Float2& uv2,
        float px, float py, uint32_t W, uint32_t H,
        Float2& outUv, Float2& outDdx, Float2& outDdy)
    {
        const float ndcX = (px + 0.5f) / static_cast<float>(W) * 2.0f - 1.0f;
        const float ndcY = 1.0f - (py + 0.5f) / static_cast<float>(H) * 2.0f;

        auto aX = [&](const Float4& c) { return c.x - ndcX * c.w; };
        auto aY = [&](const Float4& c) { return c.y - ndcY * c.w; };
        auto cross2 = [](float ux, float uy, float vx, float vy) { return ux * vy - uy * vx; };

        const float b0 = cross2(aX(cp1), aY(cp1), aX(cp2), aY(cp2));
        const float b1 = cross2(aX(cp2), aY(cp2), aX(cp0), aY(cp0));
        const float b2 = cross2(aX(cp0), aY(cp0), aX(cp1), aY(cp1));
        const float bSum = b0 + b1 + b2;
        const float invSum = 1.0f / bSum;

        const float l0 = b0 * invSum;
        const float l1 = b1 * invSum;
        const float l2 = b2 * invSum;

        auto dTerm = [](const Float4& cA, const Float4& cB) -> Float2 {
            return { cB.w * cA.y - cA.w * cB.y, cA.w * cB.x - cB.w * cA.x };
        };
        const Float2 db0 = dTerm(cp1, cp2);
        const Float2 db1 = dTerm(cp2, cp0);
        const Float2 db2 = dTerm(cp0, cp1);
        const float dSumX = db0.x + db1.x + db2.x;
        const float dSumY = db0.y + db1.y + db2.y;

        const float ndcDx = 2.0f / static_cast<float>(W);
        const float ndcDy = -2.0f / static_cast<float>(H);
        const float lDdx[3] = {
            (db0.x - l0 * dSumX) * invSum * ndcDx,
            (db1.x - l1 * dSumX) * invSum * ndcDx,
            (db2.x - l2 * dSumX) * invSum * ndcDx,
        };
        const float lDdy[3] = {
            (db0.y - l0 * dSumY) * invSum * ndcDy,
            (db1.y - l1 * dSumY) * invSum * ndcDy,
            (db2.y - l2 * dSumY) * invSum * ndcDy,
        };

        outUv = { uv0.x * l0 + uv1.x * l1 + uv2.x * l2, uv0.y * l0 + uv1.y * l1 + uv2.y * l2 };
        outDdx = { uv0.x * lDdx[0] + uv1.x * lDdx[1] + uv2.x * lDdx[2], uv0.y * lDdx[0] + uv1.y * lDdx[1] + uv2.y * lDdx[2] };
        outDdy = { uv0.x * lDdy[0] + uv1.x * lDdy[1] + uv2.x * lDdy[2], uv0.y * lDdy[0] + uv1.y * lDdy[1] + uv2.y * lDdy[2] };

        // Verify exact homogeneous clip-space NDC reconstruction (no w <= 0 instability!)
        const float cx = l0 * cp0.x + l1 * cp1.x + l2 * cp2.x;
        const float cy = l0 * cp0.y + l1 * cp1.y + l2 * cp2.y;
        const float cw = l0 * cp0.w + l1 * cp1.w + l2 * cp2.w;
        CHECK(cw > 0.0f);
        CHECK(std::abs(cx / cw - ndcX) < 1e-5f);
        CHECK(std::abs(cy / cw - ndcY) < 1e-5f);
    };

    const uint32_t W = 1280, H = 720;
    const Float2 uv0{ 0.1f, 0.2f }, uv1{ 0.85f, 0.35f }, uv2{ 0.45f, 0.92f };
    const struct Case { Float4 c0, c1, c2; float px, py; } cases[] = {
        // Case A: strong perspective foreshortening, all w > 0
        { { -0.6f, 0.4f, 0.2f, 2.0f }, { 2.4f, 1.2f, 0.6f, 6.0f }, { -1.2f, -3.6f, 1.0f, 12.0f }, 620.0f, 355.0f },
        // Case B: vertex 0 strictly BEHIND camera (c0.w = -1.75f < 0!), triangle spans screen
        { { 0.8f, -0.5f, -0.1f, -1.75f }, { 2.2f, 1.8f, 0.5f, 2.6f }, { -1.5f, -2.1f, 0.7f, 3.1f }, 680.0f, 380.0f },
    };

    constexpr float kEps = 1e-2f;
    for (const Case& tc : cases) {
        Float2 uv{}, ddx{}, ddy{}, uvXp{}, uvXm{}, uvYp{}, uvYm{}, dummy{};
        evalAnalytic(tc.c0, tc.c1, tc.c2, uv0, uv1, uv2, tc.px, tc.py, W, H, uv, ddx, ddy);
        evalAnalytic(tc.c0, tc.c1, tc.c2, uv0, uv1, uv2, tc.px + kEps, tc.py, W, H, uvXp, dummy, dummy);
        evalAnalytic(tc.c0, tc.c1, tc.c2, uv0, uv1, uv2, tc.px - kEps, tc.py, W, H, uvXm, dummy, dummy);
        evalAnalytic(tc.c0, tc.c1, tc.c2, uv0, uv1, uv2, tc.px, tc.py + kEps, W, H, uvYp, dummy, dummy);
        evalAnalytic(tc.c0, tc.c1, tc.c2, uv0, uv1, uv2, tc.px, tc.py - kEps, W, H, uvYm, dummy, dummy);

        const float fdDdxX = (uvXp.x - uvXm.x) / (2.0f * kEps);
        const float fdDdxY = (uvXp.y - uvXm.y) / (2.0f * kEps);
        const float fdDdyX = (uvYp.x - uvYm.x) / (2.0f * kEps);
        const float fdDdyY = (uvYp.y - uvYm.y) / (2.0f * kEps);

        CHECK(std::abs(ddx.x - fdDdxX) < 1e-4f);
        CHECK(std::abs(ddx.y - fdDdxY) < 1e-4f);
        CHECK(std::abs(ddy.x - fdDdyX) < 1e-4f);
        CHECK(std::abs(ddy.y - fdDdyY) < 1e-4f);
    }
}

// -----------------------------------------------------------------------------
// 11. Local Light Shadows (Point Cube 92°, Spot, Rect Area) Tests
// -----------------------------------------------------------------------------
void TestLocalLights() {
    auto mulRowVec = [](const DirectX::XMFLOAT3& p, const DirectX::XMFLOAT4X4& m) noexcept {
        return DirectX::XMFLOAT4{
            p.x * m._11 + p.y * m._21 + p.z * m._31 + m._41,
            p.x * m._12 + p.y * m._22 + p.z * m._32 + m._42,
            p.x * m._13 + p.y * m._23 + p.z * m._33 + m._43,
            p.x * m._14 + p.y * m._24 + p.z * m._34 + m._44,
        };
    };

    // 1. Point cube 6-face seam guard (92° FOV -> 45° cube edge maps inside |ndc| <= 0.97)
    //    and exact Reverse-Z depth linearization round-trip.
    {
        CpuLocalLight pt{};
        pt.type = LocalLightType::Point;
        pt.position = DirectX::XMFLOAT3{ 1.5f, 3.0f, -2.0f };
        pt.range = 12.0f;
        pt.sourceRadius = 0.08f;
        std::array<EternaLocalShadowView, 6> faces{};
        LocalLightSystem::BuildPointCubeShadowViews(pt, 0u, 0u, faces);

        // Point exactly on the +X/+Y 45-degree seam at 4m distance
        const DirectX::XMFLOAT3 seamPt{ pt.position.x + 4.0f, pt.position.y + 4.0f, pt.position.z };
        CHECK(LocalLightSystem::SelectPointCubeFace({ 4.0f, 4.0f, 0.0f }) == 0u);
        const DirectX::XMFLOAT4 clip0 = mulRowVec(seamPt, faces[0].viewProj);
        CHECK(clip0.w > 0.0f);
        const float ndcX0 = clip0.x / clip0.w;
        const float ndcY0 = clip0.y / clip0.w;
        const float ndcZ0 = clip0.z / clip0.w;
        CHECK(std::abs(ndcX0) <= 0.97f && std::abs(ndcY0) <= 0.97f);
        const float zLin = faces[0].depthB / std::max(ndcZ0 - faces[0].depthA, 1e-6f);
        CHECK(std::abs(zLin - 4.0f) < 1e-3f);
    }

    // 2. Spot cone angles & smooth attenuation
    {
        float cosOuter = 0.0f, invDelta = 0.0f;
        LocalLightSystem::ComputeSpotAngleParams(DirectX::XMConvertToRadians(15.0f), DirectX::XMConvertToRadians(30.0f), cosOuter, invDelta);
        CHECK(cosOuter > 0.86f && cosOuter < 0.87f);
        CHECK(invDelta > 0.0f);

        CpuLocalLight sp{};
        sp.type = LocalLightType::Spot;
        sp.position = { 0.0f, 5.0f, 0.0f };
        sp.direction = { 0.0f, -1.0f, 0.0f };
        sp.range = 10.0f;
        sp.sourceRadius = 0.08f;
        sp.innerConeAngle = DirectX::XMConvertToRadians(15.0f);
        sp.outerConeAngle = DirectX::XMConvertToRadians(30.0f);
        const EternaLocalShadowView v = LocalLightSystem::BuildSpotShadowView(sp, 1u, 0u);
        const DirectX::XMFLOAT4 cCenter = mulRowVec({ 0.0f, 1.0f, 0.0f }, v.viewProj);
        CHECK(cCenter.w > 0.0f);
        CHECK(std::abs(cCenter.x / cCenter.w) < 1e-5f);
        CHECK(std::abs(cCenter.y / cCenter.w) < 1e-5f);
        CHECK(cCenter.z / cCenter.w > 0.0f && cCenter.z / cCenter.w < 1.0f);
    }

    // 3. Rect area back-offset clips behind the rect (z < 0 or z > w) & diffuse irradiance matches analytical ceiling fixture
    {
        CpuLocalLight ar{};
        ar.type = LocalLightType::Area;
        ar.position = { 0.0f, 3.0f, 0.0f };
        ar.direction = { 0.0f, -1.0f, 0.0f };
        ar.right = { 1.0f, 0.0f, 0.0f };
        ar.halfWidth = 1.0f;
        ar.halfHeight = 1.0f;
        ar.range = 10.0f;
        const EternaLocalShadowView av = LocalLightSystem::BuildAreaShadowView(ar, 2u, 0u);

        // Point strictly behind the rect plane should fail Reverse-Z near clip (ndc.z > 1)
        CHECK(av.backOffset > 0.25f);
        const DirectX::XMFLOAT4 behind = mulRowVec({ 0.0f, 3.25f, 0.0f }, av.viewProj);
        CHECK((behind.z / std::max(behind.w, 1e-6f)) > 1.0f);

        // Compact page-table packing & f16 half-dims packing round-trip
        const uint32_t packedPt = LocalLightSystem::PackPagesPerAxisAndOffset(4u, 12345u);
        CHECK(LocalLightSystem::UnpackPagesPerAxis(packedPt) == 4u);
        CHECK(LocalLightSystem::UnpackPageTableOffset(packedPt) == 12345u);
        const uint32_t packedHd = LocalLightSystem::PackHalfDims(0.85f, 0.55f);
        float uw = 0.0f, uh = 0.0f;
        LocalLightSystem::UnpackHalfDims(packedHd, uw, uh);
        CHECK(std::abs(uw - 0.85f) < 0.002f && std::abs(uh - 0.55f) < 0.002f);

        // Point cube compact page-table offsets advance by pagesPerAxis^2 per face
        CpuLocalLight cp{};
        cp.type = LocalLightType::Point;
        cp.position = { 0.0f, 2.0f, 0.0f };
        cp.range = 10.0f;
        std::array<EternaLocalShadowView, 6> c256{};
        LocalLightSystem::BuildPointCubeShadowViews(cp, 0u, 0u, c256, 256u, 320u);
        for (uint32_t f = 0; f < 6u; ++f) {
            CHECK(LocalLightSystem::UnpackPagesPerAxis(c256[f].pagesPerAxisAndOffset) == 2u);
            CHECK(LocalLightSystem::UnpackPageTableOffset(c256[f].pagesPerAxisAndOffset) == 320u + f * 4u);
        }

        // Point in front of the rect on the floor should produce finite positive irradiance factor
        const float irrFront = LocalLightSystem::ComputeRectAreaDiffuseIrradianceFactor(
            { 0.0f, 0.0f, 0.0f }, { 0.0f, 1.0f, 0.0f },
            ar.position, ar.direction, ar.right, ar.halfWidth, ar.halfHeight);
        CHECK(irrFront > 0.05f && irrFront < 0.5f);

        // Point behind the single-sided rect must receive 0 irradiance
        const float irrBack = LocalLightSystem::ComputeRectAreaDiffuseIrradianceFactor(
            { 0.0f, 4.0f, 0.0f }, { 0.0f, -1.0f, 0.0f },
            ar.position, ar.direction, ar.right, ar.halfWidth, ar.halfHeight);
        CHECK(irrBack == 0.0f);
    }

    // 4. LH view-space tile frustum plane orientation regression check
    {
        auto cross3 = [](const DirectX::XMFLOAT3& a, const DirectX::XMFLOAT3& b) noexcept {
            return LocalLightSystem::Cross3(a, b);
        };
        auto norm3 = [](const DirectX::XMFLOAT3& v) noexcept {
            return LocalLightSystem::Normalize3(v, DirectX::XMFLOAT3{ 0.0f, 0.0f, 1.0f });
        };
        const auto dot3 = LocalLightSystem::Dot3;

        // Tile centered around view ray (0, 0, 1) with +X right, +Y up, +Z forward (LH)
        const DirectX::XMFLOAT3 tl{ -0.25f,  0.25f, 1.0f };
        const DirectX::XMFLOAT3 tr{  0.25f,  0.25f, 1.0f };
        const DirectX::XMFLOAT3 bl{ -0.25f, -0.25f, 1.0f };
        const DirectX::XMFLOAT3 br{  0.25f, -0.25f, 1.0f };

        const DirectX::XMFLOAT3 planeLeft   = norm3(cross3(tl, bl));
        const DirectX::XMFLOAT3 planeRight  = norm3(cross3(br, tr));
        const DirectX::XMFLOAT3 planeTop    = norm3(cross3(tr, tl));
        const DirectX::XMFLOAT3 planeBottom = norm3(cross3(bl, br));

        const DirectX::XMFLOAT3 pIn{ 0.0f, 0.0f, 5.0f };
        CHECK(dot3(pIn, planeLeft) > 0.0f);
        CHECK(dot3(pIn, planeRight) > 0.0f);
        CHECK(dot3(pIn, planeTop) > 0.0f);
        CHECK(dot3(pIn, planeBottom) > 0.0f);

        CHECK(dot3({ -5.0f,  0.0f, 5.0f }, planeLeft) < 0.0f);
        CHECK(dot3({  5.0f,  0.0f, 5.0f }, planeRight) < 0.0f);
        CHECK(dot3({  0.0f,  5.0f, 5.0f }, planeTop) < 0.0f);
        CHECK(dot3({  0.0f, -5.0f, 5.0f }, planeBottom) < 0.0f);
    }

    // 5. ShadowQuality tier monotonicity, parsing & smooth distance fade
    {
        ShadowQuality parsed = ShadowQuality::Off;
        CHECK(ParseShadowQuality(L"off", parsed) && parsed == ShadowQuality::Off);
        CHECK(ParseShadowQuality(L"low", parsed) && parsed == ShadowQuality::Low);
        CHECK(ParseShadowQuality(L"medium", parsed) && parsed == ShadowQuality::Medium);
        CHECK(ParseShadowQuality(L"high", parsed) && parsed == ShadowQuality::High);
        CHECK(ParseShadowQuality(L"ultra", parsed) && parsed == ShadowQuality::Ultra);
        CHECK(ParseShadowQuality(L"eterna", parsed) && parsed == ShadowQuality::Eterna);
        CHECK(std::strcmp(GetShadowQualityName(ShadowQuality::Eterna), "Eterna") == 0);

        for (uint32_t i = 1u; i + 1u < static_cast<uint32_t>(ShadowQuality::Count); ++i) {
            const auto aSun = GetSunShadowTierConfig(static_cast<ShadowQuality>(i));
            const auto bSun = GetSunShadowTierConfig(static_cast<ShadowQuality>(i + 1u));
            CHECK(bSun.activeClipmapLevels >= aSun.activeClipmapLevels);
            CHECK(bSun.physicalPageBudget >= aSun.physicalPageBudget);
            CHECK(bSun.errorThresholdPx <= aSun.errorThresholdPx);
            CHECK(bSun.filterMode >= aSun.filterMode);

            const auto aLoc = GetLocalShadowTierConfig(static_cast<ShadowQuality>(i));
            const auto bLoc = GetLocalShadowTierConfig(static_cast<ShadowQuality>(i + 1u));
            CHECK(bLoc.maxShadowViews >= aLoc.maxShadowViews);
            CHECK(bLoc.maxShadowDistance >= aLoc.maxShadowDistance);
            CHECK(bLoc.physicalPageBudget >= aLoc.physicalPageBudget);
            CHECK(bLoc.errorThresholdPx <= aLoc.errorThresholdPx);
            CHECK(bLoc.filterMode >= aLoc.filterMode);
        }

        const auto highLoc = GetLocalShadowTierConfig(ShadowQuality::High);
        CHECK(ComputeLocalShadowDistanceFade(highLoc, 1.0f) == 1.0f);
        CHECK(ComputeLocalShadowDistanceFade(highLoc, highLoc.maxShadowDistance) == 0.0f);
        const float midFade = ComputeLocalShadowDistanceFade(highLoc, highLoc.maxShadowDistance * 0.86f);
        CHECK(midFade > 0.05f && midFade < 0.95f);

        // Hysteresis prevents thrashing around tier512Dist
        const float thresh = highLoc.tier512Dist;
        CHECK(SelectLocalShadowVirtualSize(highLoc, thresh * 1.05f, 12.0f, 512u) == 512u);
        CHECK(SelectLocalShadowVirtualSize(highLoc, thresh * 0.95f, 12.0f, 256u) == 256u);
        CHECK(SelectLocalShadowVirtualSize(highLoc, thresh * 0.80f, 12.0f, 256u) == 512u);
        CHECK(SelectLocalShadowVirtualSize(highLoc, thresh * 1.20f, 12.0f, 512u) == 256u);
    }

    // 6. 3D clustered light Z-slice mapping & invertibility
    {
        CHECK(LocalLightSystem::ComputeClusterSlice(0.05f) == 0u);
        CHECK(LocalLightSystem::ComputeClusterSlice(LocalLightSystem::kClusterZMin) == 0u);
        CHECK(LocalLightSystem::ComputeClusterSlice(LocalLightSystem::kClusterZMax * 2.0f) == LocalLightSystem::kClusterSlices - 1u);
        for (uint32_t s = 0u; s < LocalLightSystem::kClusterSlices; ++s) {
            const float z0 = LocalLightSystem::ComputeClusterSliceNearZ(s, 0.02f);
            const float z1 = LocalLightSystem::ComputeClusterSliceFarZ(s);
            CHECK(z1 > z0);
            if (s > 0u) {
                const float zMid = 0.5f * (z0 + z1);
                CHECK(LocalLightSystem::ComputeClusterSlice(zMid) == s);
            }
        }
    }

    // 7. Conservative off-axis perspective sphere NDC bounds containment test
    {
        const float cx = 5.0f, cy = -3.0f, cz = 5.0f, r = 2.0f, zNear = 0.15f, cotHalf = 1.0f;
        float minX = 0.0f, maxX = 0.0f, minY = 0.0f, maxY = 0.0f;
        CHECK(LocalLightSystem::ComputeConservativePerspectiveSphereNdc(cx, cy, cz, r, zNear, cotHalf, minX, maxX, minY, maxY));
        for (int ix = -1; ix <= 1; ++ix) {
            for (int iy = -1; iy <= 1; ++iy) {
                for (int iz = -1; iz <= 1; ++iz) {
                    const float len = std::sqrt(static_cast<float>(ix * ix + iy * iy + iz * iz));
                    if (len < 1e-4f) continue;
                    const float px = cx + r * (ix / len);
                    const float py = cy + r * (iy / len);
                    const float pz = cz + r * (iz / len);
                    const float nx = (px / pz) * cotHalf;
                    const float ny = (py / pz) * cotHalf;
                    CHECK(nx >= minX - 1e-5f && nx <= maxX + 1e-5f);
                    CHECK(ny >= minY - 1e-5f && ny <= maxY + 1e-5f);
                }
            }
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
    TestEternaPolyClusterLodHierarchyAndInvariants();
    TestEternaPolyNormalFlipErrorBound();
    TestSwRasterTopLeftSharedEdgeExclusivity();
    TestHomogeneousBarycentricsAndUvGradients();
    TestLocalLights();
    std::printf("All ModernRenderer unit tests PASSED.\n");
    return 0;
}
