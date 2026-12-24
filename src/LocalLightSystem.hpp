#pragma once

#include "SceneConstants.hpp"
#include "ShadowQuality.hpp"

#include <D3D12MemAlloc.h>
#include <DirectXMath.h>
#include <DirectXPackedVector.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

class Camera;
class Dx12Context;

enum class LocalLightType : uint32_t {
    Point = 0u,
    Spot = 1u,
    Area = 2u,
};

struct CpuLocalLight {
    uint64_t stableId = 0;
    LocalLightType type = LocalLightType::Point;
    DirectX::XMFLOAT3 position{ 0.0f, 0.0f, 0.0f };
    DirectX::XMFLOAT3 direction{ 0.0f, -1.0f, 0.0f };
    DirectX::XMFLOAT3 right{ 1.0f, 0.0f, 0.0f };
    DirectX::XMFLOAT3 color{ 1.0f, 1.0f, 1.0f };
    float intensity = 100.0f;     // cd for point/spot, nits (cd/m^2) for rect area
    float range = 10.0f;
    float sourceRadius = 0.08f;   // physical bulb radius (m) for point/spot PCSS & attenuation
    float innerConeAngle = 0.35f; // rad
    float outerConeAngle = 0.70f; // rad
    float halfWidth = 0.5f;       // rect area half-width (m)
    float halfHeight = 0.5f;      // rect area half-height (m)
    bool castShadows = true;
    bool twoSided = false;
    bool dynamic = false;
};

struct alignas(16) GpuLocalLight {
    DirectX::XMFLOAT3 position{ 0.0f, 0.0f, 0.0f };
    float range = 10.0f;
    DirectX::XMFLOAT3 color{ 1.0f, 1.0f, 1.0f };
    float intensity = 0.0f;
    DirectX::XMFLOAT3 direction{ 0.0f, -1.0f, 0.0f };
    float sourceRadius = 0.08f;
    DirectX::XMFLOAT3 right{ 1.0f, 0.0f, 0.0f };
    float spotCosOuter = -1.0f;
    DirectX::XMFLOAT3 up{ 0.0f, 0.0f, 1.0f };
    float spotInvDeltaCos = 1.0f;
    uint32_t typeAndFlags = 0u;      // bits 0..1: type, bit 2: castShadows, bit 3: twoSided, bit 4: dynamic
    uint32_t shadowViewOffset = UINT32_MAX;
    float shadowStrength = 0.0f;     // [0..1] distance + rank fade blend factor
    uint32_t halfDimsPacked = 0u;    // low 16: halfWidth (f16), high 16: halfHeight (f16)
};
static_assert(sizeof(GpuLocalLight) == 96, "GpuLocalLight must be 96 bytes.");
static_assert((sizeof(GpuLocalLight) % 16) == 0, "GpuLocalLight must be 16-byte aligned.");

struct alignas(16) EternaLocalShadowView {
    DirectX::XMFLOAT4X4 viewProj{};
    std::array<DirectX::XMFLOAT4, 6> frustumPlanes{};
    DirectX::XMFLOAT4 lightPosAndRange{ 0.0f, 0.0f, 0.0f, 1.0f };         // eye.xyz, zFar
    DirectX::XMFLOAT4 lightForwardAndNear{ 0.0f, -1.0f, 0.0f, 0.1f };    // forward.xyz, zNear
    DirectX::XMFLOAT4 lightRightAndCotHalfFov{ 1.0f, 0.0f, 0.0f, 1.0f }; // right.xyz, cot(0.5*fov)
    DirectX::XMFLOAT4 lightUpAndPenumbraScale{ 0.0f, 1.0f, 0.0f, 0.1f }; // up.xyz, penumbraWorldSize
    float depthA = 0.0f;
    float depthB = 0.1f;
    float backOffset = 0.0f;          // area light virtual eye offset behind emitter plane
    uint32_t flags = 0u;
    uint32_t virtualSize = 1024u;     // 128, 256, 512, or 1024
    uint32_t pagesPerAxisAndOffset = 8u; // low 8: pagesPerAxis (1,2,4,8), high 24: local pageTableOffset
    float uvScale = 1.0f;             // virtualSize / 1024.0f
    float invVirtualSize = 1.0f / 1024.0f;
};
static_assert(sizeof(EternaLocalShadowView) == 256, "EternaLocalShadowView must be 256 bytes.");
static_assert((sizeof(EternaLocalShadowView) % 16) == 0, "EternaLocalShadowView must be 16-byte aligned.");

struct LocalLightStats {
    uint32_t totalLights = 0u;
    uint32_t activeShadowLights = 0u;
    uint32_t activeShadowViews = 0u;
    uint32_t pointLights = 0u;
    uint32_t spotLights = 0u;
    uint32_t areaLights = 0u;
    uint32_t views1024 = 0u;
    uint32_t views512 = 0u;
    uint32_t views256 = 0u;
    uint32_t views128 = 0u;
};

class LocalLightSystem final {
public:
    static constexpr uint32_t kMaxLocalLights = 256u;
    static constexpr uint32_t kMaskWordsPerCluster = kMaxLocalLights / 32u; // 8 uint32 words = 256 bits
    static constexpr uint32_t kMaxLocalShadowViews = 576u;
    static constexpr uint32_t kLocalVirtualPages = 16384u;
    static constexpr uint32_t kTileSize = 16u;
    static constexpr uint32_t kClusterSlices = 24u;
    static constexpr float kClusterZMin = 0.25f;
    static constexpr float kClusterZMax = 200.0f;
    static constexpr uint32_t kFrameCount = 3u; // matches Dx12Context::kBackBufferCount

    static constexpr uint32_t kLightTypeMask = 0x3u;
    static constexpr uint32_t kLightFlagCastShadows = 1u << 2u;
    static constexpr uint32_t kLightFlagTwoSided = 1u << 3u;
    static constexpr uint32_t kLightFlagDynamic = 1u << 4u;

    static constexpr uint32_t kLocalViewFlagActive = 1u << 0u;
    static constexpr uint32_t kLocalViewFlagInvalidate = 1u << 1u;
    static constexpr uint32_t kLocalViewFlagIsPoint = 1u << 2u;
    static constexpr uint32_t kLocalViewFlagIsArea = 1u << 3u;
    static constexpr uint32_t kLocalViewFlagHighPriority = 1u << 4u;

    static constexpr uint32_t kSceneFlagEnabled = 1u << 0u;
    static constexpr uint32_t kSceneFlagShadowsEnabled = 1u << 1u;

    LocalLightSystem() = default;
    ~LocalLightSystem();

    LocalLightSystem(const LocalLightSystem&) = delete;
    LocalLightSystem& operator=(const LocalLightSystem&) = delete;
    LocalLightSystem(LocalLightSystem&&) = delete;
    LocalLightSystem& operator=(LocalLightSystem&&) = delete;

    [[nodiscard]] bool Initialize(Dx12Context& dx12, uint32_t screenWidth, uint32_t screenHeight);
    [[nodiscard]] bool Resize(Dx12Context& dx12, uint32_t screenWidth, uint32_t screenHeight);
    void Shutdown(Dx12Context& dx12);

    [[nodiscard]] LocalLightsSceneBindings BeginFrame(
        uint32_t backBufferIndex,
        const Camera& camera,
        const std::vector<CpuLocalLight>& sceneLights,
        bool enableLocalLights,
        ShadowQuality localShadowQuality,
        bool enableFlashlight,
        float deltaSeconds,
        uint32_t& outLocalShadowViewsSrvIndex,
        uint32_t& outActiveLocalViewCount,
        bool& outInvalidateAllLocal);

    void ExecuteClusterCull(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        uint32_t hzbMipSrvIndex = UINT32_MAX,
        uint32_t hzbMipWidth = 0u,
        uint32_t hzbMipHeight = 0u,
        uint32_t hzbMipShift = 4u);

    [[nodiscard]] const LocalLightStats& GetStats() const noexcept { return m_stats; }
    [[nodiscard]] uint32_t GetTileCountX() const noexcept { return m_tileCountX; }
    [[nodiscard]] uint32_t GetTileCountY() const noexcept { return m_tileCountY; }
    [[nodiscard]] uint32_t GetClusterSliceCount() const noexcept { return kClusterSlices; }
    [[nodiscard]] uint32_t GetActiveLocalViewCount() const noexcept { return m_activeViewCount; }

    // -------------------------------------------------------------------------
    // CPU-testable pure math helpers (matching HLSL bit-for-bit in logic)
    // -------------------------------------------------------------------------
    static inline float ComputeClusterInvLogZRange() noexcept {
        return static_cast<float>(kClusterSlices) / std::log(kClusterZMax / kClusterZMin);
    }

    static inline uint32_t ComputeClusterSlice(float zView) noexcept {
        const float z = std::max(zView, kClusterZMin);
        const float f = std::log(z / kClusterZMin) * ComputeClusterInvLogZRange();
        const int32_t s = static_cast<int32_t>(std::floor(f));
        return static_cast<uint32_t>(std::clamp(s, 0, static_cast<int32_t>(kClusterSlices) - 1));
    }

    static inline float ComputeClusterSliceNearZ(uint32_t slice, float zNear) noexcept {
        if (slice == 0u) {
            return zNear;
        }
        return kClusterZMin * std::exp(static_cast<float>(slice) / ComputeClusterInvLogZRange());
    }

    static inline float ComputeClusterSliceFarZ(uint32_t slice) noexcept {
        return kClusterZMin * std::exp(static_cast<float>(slice + 1u) / ComputeClusterInvLogZRange());
    }

    static inline DirectX::XMFLOAT3 Normalize3(const DirectX::XMFLOAT3& v, const DirectX::XMFLOAT3& fallback) noexcept {
        const float lenSq = v.x * v.x + v.y * v.y + v.z * v.z;
        if (lenSq <= 1e-12f) {
            return fallback;
        }
        const float inv = 1.0f / std::sqrt(lenSq);
        return DirectX::XMFLOAT3{ v.x * inv, v.y * inv, v.z * inv };
    }

    static inline DirectX::XMFLOAT3 Cross3(const DirectX::XMFLOAT3& a, const DirectX::XMFLOAT3& b) noexcept {
        return DirectX::XMFLOAT3{
            a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x,
        };
    }

    static inline float Dot3(const DirectX::XMFLOAT3& a, const DirectX::XMFLOAT3& b) noexcept {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    }

    static inline void BuildOrthonormalBasis(
        const DirectX::XMFLOAT3& forward,
        const DirectX::XMFLOAT3& upHint,
        DirectX::XMFLOAT3& outRight,
        DirectX::XMFLOAT3& outUp) noexcept {
        const DirectX::XMFLOAT3 f = Normalize3(forward, DirectX::XMFLOAT3{ 0.0f, -1.0f, 0.0f });
        DirectX::XMFLOAT3 h = upHint;
        if (std::abs(Dot3(f, Normalize3(h, DirectX::XMFLOAT3{ 0.0f, 1.0f, 0.0f }))) > 0.99f) {
            h = (std::abs(f.y) > 0.9f)
                ? DirectX::XMFLOAT3{ 0.0f, 0.0f, 1.0f }
                : DirectX::XMFLOAT3{ 0.0f, 1.0f, 0.0f };
        }
        outRight = Normalize3(Cross3(h, f), DirectX::XMFLOAT3{ 1.0f, 0.0f, 0.0f });
        outUp = Normalize3(Cross3(f, outRight), DirectX::XMFLOAT3{ 0.0f, 1.0f, 0.0f });
    }

    static inline void ComputeSpotAngleParams(
        float innerConeAngleRad,
        float outerConeAngleRad,
        float& outCosOuter,
        float& outInvDeltaCos) noexcept {
        const float outer = std::clamp(outerConeAngleRad, 0.05f, 1.48f);
        const float inner = std::clamp(innerConeAngleRad, 0.01f, outer - 0.005f);
        const float cosInner = std::cos(inner);
        outCosOuter = std::cos(outer);
        outInvDeltaCos = 1.0f / std::max(cosInner - outCosOuter, 1e-4f);
    }

    static inline uint32_t SelectPointCubeFace(const DirectX::XMFLOAT3& dir) noexcept {
        const float ax = std::abs(dir.x);
        const float ay = std::abs(dir.y);
        const float az = std::abs(dir.z);
        if (ax >= ay && ax >= az) {
            return (dir.x >= 0.0f) ? 0u : 1u; // +X, -X
        }
        if (ay >= ax && ay >= az) {
            return (dir.y >= 0.0f) ? 2u : 3u; // +Y, -Y
        }
        return (dir.z >= 0.0f) ? 4u : 5u;     // +Z, -Z
    }

    static inline DirectX::XMFLOAT4 NormalizePlane(const DirectX::XMFLOAT4& p) noexcept {
        const float lenSq = p.x * p.x + p.y * p.y + p.z * p.z;
        if (lenSq <= 1e-12f) {
            return DirectX::XMFLOAT4{ 0.0f, 0.0f, 0.0f, 1.0f };
        }
        const float inv = 1.0f / std::sqrt(lenSq);
        return DirectX::XMFLOAT4{ p.x * inv, p.y * inv, p.z * inv, p.w * inv };
    }

    // Exact conservative perspective NDC bounds for a view-space sphere (matching HLSL bit-for-bit).
    static inline bool ComputeConservativePerspectiveSphereNdc(
        float xView,
        float yView,
        float zView,
        float radius,
        float zNear,
        float cotHalfFov,
        float& outMinNdcX,
        float& outMaxNdcX,
        float& outMinNdcY,
        float& outMaxNdcY) noexcept {
        const float zMin = std::max(zView - radius, zNear);
        const float zMax = std::max(zView + radius, zMin);
        const float xLo = xView - radius;
        const float xHi = xView + radius;
        const float yLo = yView - radius;
        const float yHi = yView + radius;
        outMinNdcX = ((xLo >= 0.0f) ? (xLo / zMax) : (xLo / zMin)) * cotHalfFov;
        outMaxNdcX = ((xHi >= 0.0f) ? (xHi / zMin) : (xHi / zMax)) * cotHalfFov;
        outMinNdcY = ((yLo >= 0.0f) ? (yLo / zMax) : (yLo / zMin)) * cotHalfFov;
        outMaxNdcY = ((yHi >= 0.0f) ? (yHi / zMin) : (yHi / zMax)) * cotHalfFov;
        return !(outMaxNdcX < -1.0f || outMinNdcX > 1.0f || outMaxNdcY < -1.0f || outMinNdcY > 1.0f);
    }

    static inline uint32_t PackHalfDims(float halfWidth, float halfHeight) noexcept {
        const uint32_t lo = static_cast<uint32_t>(DirectX::PackedVector::XMConvertFloatToHalf(halfWidth));
        const uint32_t hi = static_cast<uint32_t>(DirectX::PackedVector::XMConvertFloatToHalf(halfHeight));
        return lo | (hi << 16u);
    }

    static inline void UnpackHalfDims(uint32_t packed, float& outHalfWidth, float& outHalfHeight) noexcept {
        outHalfWidth = DirectX::PackedVector::XMConvertHalfToFloat(static_cast<DirectX::PackedVector::HALF>(packed & 0xFFFFu));
        outHalfHeight = DirectX::PackedVector::XMConvertHalfToFloat(static_cast<DirectX::PackedVector::HALF>(packed >> 16u));
    }

    static inline uint32_t PackPagesPerAxisAndOffset(uint32_t pagesPerAxis, uint32_t pageTableOffset) noexcept {
        return (pagesPerAxis & 0xFFu) | (pageTableOffset << 8u);
    }

    static inline uint32_t UnpackPagesPerAxis(uint32_t packed) noexcept {
        return std::max(1u, packed & 0xFFu);
    }

    static inline uint32_t UnpackPageTableOffset(uint32_t packed) noexcept {
        return packed >> 8u;
    }

    static inline EternaLocalShadowView BuildPerspectiveReverseZShadowView(
        const DirectX::XMFLOAT3& eye,
        const DirectX::XMFLOAT3& forward,
        const DirectX::XMFLOAT3& upHint,
        float fovRadians,
        float zNear,
        float zFar,
        float penumbraWorldSize,
        float backOffset,
        uint32_t flags,
        uint32_t virtualSize = 1024u,
        uint32_t pageTableOffset = 0u) noexcept {
        const DirectX::XMFLOAT3 f = Normalize3(forward, DirectX::XMFLOAT3{ 0.0f, 0.0f, 1.0f });
        DirectX::XMFLOAT3 r{}, u{};
        BuildOrthonormalBasis(f, upHint, r, u);

        const float clampedFov = std::clamp(fovRadians, 0.1f, 2.75f); // up to ~157 deg
        const float safeNear = std::max(zNear, 0.05f);
        const float safeFar = std::max(zFar, safeNear + 0.5f);
        const float cotHalf = 1.0f / std::tan(clampedFov * 0.5f);

        // Reverse-Z LH finite perspective matrix: zView = zNear -> zNdc = 1, zView = zFar -> zNdc = 0
        // z_ndc = (depthA * zView + depthB) / zView = depthA + depthB / zView
        const float depthA = -safeNear / (safeFar - safeNear);
        const float depthB = (safeFar * safeNear) / (safeFar - safeNear);

        const float tx = -Dot3(eye, r);
        const float ty = -Dot3(eye, u);
        const float tz = -Dot3(eye, f);

        const uint32_t clampedSize = std::clamp(virtualSize, 128u, 1024u);
        const uint32_t pagesPerAxis = std::max(1u, clampedSize / 128u);

        // Row-vector mul(float4(wp, 1), viewProj)
        EternaLocalShadowView view{};
        view.viewProj = DirectX::XMFLOAT4X4{
            r.x * cotHalf, u.x * cotHalf, f.x * depthA, f.x,
            r.y * cotHalf, u.y * cotHalf, f.y * depthA, f.y,
            r.z * cotHalf, u.z * cotHalf, f.z * depthA, f.z,
            tx * cotHalf,  ty * cotHalf,  tz * depthA + depthB, tz,
        };

        // Extract 6 normalized inward-facing frustum planes from row-vector viewProj columns
        const auto& m = view.viewProj.m;
        auto col = [&m](int j) noexcept {
            return DirectX::XMFLOAT4{ m[0][j], m[1][j], m[2][j], m[3][j] };
        };
        const DirectX::XMFLOAT4 c0 = col(0);
        const DirectX::XMFLOAT4 c1 = col(1);
        const DirectX::XMFLOAT4 c2 = col(2);
        const DirectX::XMFLOAT4 c3 = col(3);
        auto add4 = [](const DirectX::XMFLOAT4& a, const DirectX::XMFLOAT4& b) noexcept {
            return DirectX::XMFLOAT4{ a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w };
        };
        auto sub4 = [](const DirectX::XMFLOAT4& a, const DirectX::XMFLOAT4& b) noexcept {
            return DirectX::XMFLOAT4{ a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w };
        };
        view.frustumPlanes[0] = NormalizePlane(add4(c3, c0)); // left
        view.frustumPlanes[1] = NormalizePlane(sub4(c3, c0)); // right
        view.frustumPlanes[2] = NormalizePlane(add4(c3, c1)); // bottom
        view.frustumPlanes[3] = NormalizePlane(sub4(c3, c1)); // top
        view.frustumPlanes[4] = NormalizePlane(sub4(c3, c2)); // near (Reverse-Z: z <= w)
        view.frustumPlanes[5] = NormalizePlane(c2);           // far  (Reverse-Z: z >= 0)

        view.lightPosAndRange = DirectX::XMFLOAT4{ eye.x, eye.y, eye.z, safeFar };
        view.lightForwardAndNear = DirectX::XMFLOAT4{ f.x, f.y, f.z, safeNear };
        view.lightRightAndCotHalfFov = DirectX::XMFLOAT4{ r.x, r.y, r.z, cotHalf };
        view.lightUpAndPenumbraScale = DirectX::XMFLOAT4{ u.x, u.y, u.z, std::max(penumbraWorldSize, 0.01f) };
        view.depthA = depthA;
        view.depthB = depthB;
        view.backOffset = std::max(0.0f, backOffset);
        view.flags = flags;
        view.virtualSize = clampedSize;
        view.pagesPerAxisAndOffset = PackPagesPerAxisAndOffset(pagesPerAxis, pageTableOffset);
        view.uvScale = static_cast<float>(clampedSize) * (1.0f / 1024.0f);
        view.invVirtualSize = 1.0f / static_cast<float>(clampedSize);
        return view;
    }

    static inline void BuildPointCubeShadowViews(
        const CpuLocalLight& light,
        uint32_t /*lightIndex*/,
        uint32_t baseFlags,
        std::array<EternaLocalShadowView, 6>& outViews,
        uint32_t virtualSize = 1024u,
        uint32_t basePageTableOffset = 0u) noexcept {
        // 94 deg FOV (2 deg guard band per side) eliminates cube-edge PCF/PCSS seams even on 128px/256px mip views.
        static constexpr float kCubeFovRad = DirectX::XMConvertToRadians(94.0f);
        static constexpr std::array<DirectX::XMFLOAT3, 6> kDirs{{
            {  1.0f,  0.0f,  0.0f }, // +X
            { -1.0f,  0.0f,  0.0f }, // -X
            {  0.0f,  1.0f,  0.0f }, // +Y
            {  0.0f, -1.0f,  0.0f }, // -Y
            {  0.0f,  0.0f,  1.0f }, // +Z
            {  0.0f,  0.0f, -1.0f }, // -Z
        }};
        static constexpr std::array<DirectX::XMFLOAT3, 6> kUps{{
            { 0.0f, 1.0f,  0.0f },
            { 0.0f, 1.0f,  0.0f },
            { 0.0f, 0.0f, -1.0f },
            { 0.0f, 0.0f,  1.0f },
            { 0.0f, 1.0f,  0.0f },
            { 0.0f, 1.0f,  0.0f },
        }};
        // Keep cube-face near plane outside small emissive bulb meshes (<= ~0.062 m Chebyshev in Bistro)
        // without slicing tight lampshades (~0.095-0.12 m radius) down to just their top rim.
        const float zNear = std::clamp(light.sourceRadius * 0.9f, 0.072f, 0.14f);
        const float zFar = std::max(light.range, zNear + 1.0f);
        const float penumbra = 2.0f * std::max(light.sourceRadius, 0.02f);
        const uint32_t clampedSize = std::clamp(virtualSize, 128u, 1024u);
        const uint32_t pagesPerAxis = std::max(1u, clampedSize / 128u);
        const uint32_t pagesPerFace = pagesPerAxis * pagesPerAxis;
        for (uint32_t face = 0; face < 6u; ++face) {
            outViews[face] = BuildPerspectiveReverseZShadowView(
                light.position,
                kDirs[face],
                kUps[face],
                kCubeFovRad,
                zNear,
                zFar,
                penumbra,
                0.0f,
                baseFlags | kLocalViewFlagActive | kLocalViewFlagIsPoint,
                clampedSize,
                basePageTableOffset + face * pagesPerFace);
        }
    }

    static inline EternaLocalShadowView BuildSpotShadowView(
        const CpuLocalLight& light,
        uint32_t /*lightIndex*/,
        uint32_t baseFlags,
        uint32_t virtualSize = 1024u,
        uint32_t pageTableOffset = 0u) noexcept {
        const float fov = std::clamp(light.outerConeAngle * 2.0f + DirectX::XMConvertToRadians(4.0f), 0.15f, 2.55f);
        const float zNear = std::max(0.12f, light.sourceRadius * 1.75f);
        const float zFar = std::max(light.range, zNear + 1.0f);
        const float penumbra = 2.0f * std::max(light.sourceRadius, 0.02f);
        return BuildPerspectiveReverseZShadowView(
            light.position,
            light.direction,
            DirectX::XMFLOAT3{ 0.0f, 1.0f, 0.0f },
            fov,
            zNear,
            zFar,
            penumbra,
            0.0f,
            baseFlags | kLocalViewFlagActive,
            virtualSize,
            pageTableOffset);
    }

    static inline EternaLocalShadowView BuildAreaShadowView(
        const CpuLocalLight& light,
        uint32_t /*lightIndex*/,
        uint32_t baseFlags,
        uint32_t virtualSize = 1024u,
        uint32_t pageTableOffset = 0u) noexcept {
        const DirectX::XMFLOAT3 f = Normalize3(light.direction, DirectX::XMFLOAT3{ 0.0f, -1.0f, 0.0f });
        const float diagHalf = std::sqrt(light.halfWidth * light.halfWidth + light.halfHeight * light.halfHeight);
        // Wider 146 deg frustum covers far more of the area light's cosine-weighted hemisphere without harsh cutouts.
        constexpr float kAreaFovRad = DirectX::XMConvertToRadians(146.0f);
        const float tanHalf = std::tan(kAreaFovRad * 0.5f);
        const float backOffset = std::max(0.28f, diagHalf / std::max(tanHalf, 0.5f));
        const DirectX::XMFLOAT3 eye{
            light.position.x - f.x * backOffset,
            light.position.y - f.y * backOffset,
            light.position.z - f.z * backOffset,
        };
        const float zNear = std::max(0.1f, backOffset * 0.98f);
        const float zFar = backOffset + std::max(light.range, 1.0f);
        const float penumbra = std::max(light.halfWidth, light.halfHeight) * 2.0f;
        return BuildPerspectiveReverseZShadowView(
            eye,
            f,
            DirectX::XMFLOAT3{ 0.0f, 1.0f, 0.0f },
            kAreaFovRad,
            zNear,
            zFar,
            penumbra,
            backOffset,
            baseFlags | kLocalViewFlagActive | kLocalViewFlagIsArea,
            virtualSize,
            pageTableOffset);
    }

    // Analytic Baum/Arvo horizon-clipped rect irradiance (matching HLSL diffuse integral).
    static inline float ComputeRectAreaDiffuseIrradianceFactor(
        const DirectX::XMFLOAT3& worldPos,
        const DirectX::XMFLOAT3& worldNormal,
        const DirectX::XMFLOAT3& lightPos,
        const DirectX::XMFLOAT3& lightDir,
        const DirectX::XMFLOAT3& lightRight,
        float halfWidth,
        float halfHeight) noexcept {
        const DirectX::XMFLOAT3 f = Normalize3(lightDir, DirectX::XMFLOAT3{ 0.0f, -1.0f, 0.0f });
        DirectX::XMFLOAT3 r{}, u{};
        BuildOrthonormalBasis(f, Cross3(f, lightRight), r, u);
        r = Normalize3(lightRight, r);
        u = Normalize3(Cross3(f, r), u);

        const DirectX::XMFLOAT3 n = Normalize3(worldNormal, DirectX::XMFLOAT3{ 0.0f, 1.0f, 0.0f });
        const DirectX::XMFLOAT3 toLight{
            lightPos.x - worldPos.x,
            lightPos.y - worldPos.y,
            lightPos.z - worldPos.z,
        };
        if (Dot3(toLight, f) >= 0.0f) {
            return 0.0f;
        }

        auto makeCorner = [&](float sx, float sy) noexcept {
            return DirectX::XMFLOAT3{
                toLight.x + r.x * (sx * halfWidth) + u.x * (sy * halfHeight),
                toLight.y + r.y * (sx * halfWidth) + u.y * (sy * halfHeight),
                toLight.z + r.z * (sx * halfWidth) + u.z * (sy * halfHeight),
            };
        };
        std::array<DirectX::XMFLOAT3, 5> polyIn{ {
            makeCorner(-1.0f, -1.0f),
            makeCorner( 1.0f, -1.0f),
            makeCorner( 1.0f,  1.0f),
            makeCorner(-1.0f,  1.0f),
            {},
        } };
        std::array<DirectX::XMFLOAT3, 8> clipped{};
        uint32_t outCount = 0;
        constexpr uint32_t inCount = 4;
        for (uint32_t i = 0; i < inCount; ++i) {
            const DirectX::XMFLOAT3& a = polyIn[i];
            const DirectX::XMFLOAT3& b = polyIn[(i + 1u) % inCount];
            const float da = Dot3(a, n);
            const float db = Dot3(b, n);
            const bool aIn = (da >= 0.0f);
            const bool bIn = (db >= 0.0f);
            if (aIn) {
                clipped[outCount++] = a;
            }
            if (aIn != bIn) {
                const float t = std::clamp(da / (da - db), 0.0f, 1.0f);
                clipped[outCount++] = DirectX::XMFLOAT3{
                    a.x + (b.x - a.x) * t,
                    a.y + (b.y - a.y) * t,
                    a.z + (b.z - a.z) * t,
                };
            }
        }
        if (outCount < 3u) {
            return 0.0f;
        }
        DirectX::XMFLOAT3 phi{ 0.0f, 0.0f, 0.0f };
        for (uint32_t i = 0; i < outCount; ++i) {
            const DirectX::XMFLOAT3 v1 = Normalize3(clipped[i], DirectX::XMFLOAT3{ 0.0f, 1.0f, 0.0f });
            const DirectX::XMFLOAT3 v2 = Normalize3(clipped[(i + 1u) % outCount], DirectX::XMFLOAT3{ 0.0f, 1.0f, 0.0f });
            const float cosTheta = std::clamp(Dot3(v1, v2), -1.0f, 1.0f);
            const float theta = std::acos(cosTheta);
            const DirectX::XMFLOAT3 c = Cross3(v1, v2);
            const float cLen = std::sqrt(Dot3(c, c));
            if (cLen > 1e-6f) {
                const float s = theta / cLen;
                phi.x += c.x * s;
                phi.y += c.y * s;
                phi.z += c.z * s;
            }
        }
        return std::max(0.0f, 0.5f * std::abs(Dot3(phi, n)) / DirectX::XM_PI);
    }

private:
    struct CachedShadowSlot {
        uint64_t stableId = 0;
        uint32_t viewOffset = 0;
        uint32_t viewCount = 0;
        uint32_t pageTableOffset = 0;
        uint32_t pageTableCount = 0;
        uint32_t virtualSize = 1024u;
        float shadowWeight = 1.0f;
        DirectX::XMFLOAT3 position{ 0.0f, 0.0f, 0.0f };
        DirectX::XMFLOAT3 direction{ 0.0f, -1.0f, 0.0f };
        float range = 0.0f;
        bool dynamic = false;
        uint64_t lastSeenFrame = 0;
    };

    [[nodiscard]] bool CreateStaticResources(Dx12Context& dx12);
    [[nodiscard]] bool CreateClusterBuffers(Dx12Context& dx12, uint32_t screenWidth, uint32_t screenHeight);
    void ReleaseClusterBuffers(Dx12Context& dx12);
    [[nodiscard]] bool CreatePipeline(Dx12Context& dx12);

    uint32_t AllocateContiguousViewSlots(uint32_t count, uint32_t maxViews);
    void FreeViewSlots(uint32_t offset, uint32_t count);
    uint32_t AllocateContiguousPageTableSlots(uint32_t count);
    void FreePageTableSlots(uint32_t offset, uint32_t count);

    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_clusterCullPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_shadowAssignPso;

    // Per-frame UPLOAD staging buffers + single DEFAULT-heap VRAM buffers read by GPU shaders (zero PCIe reads on non-ReBAR GPUs!)
    std::array<Microsoft::WRL::ComPtr<D3D12MA::Allocation>, kFrameCount> m_lightsAlloc{};
    std::array<uint8_t*, kFrameCount> m_lightsMapped{};
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_lightsGpuAlloc;
    uint32_t m_lightsGpuSrvIndex = UINT32_MAX;
    uint32_t m_lightsGpuUavIndex = UINT32_MAX;
    D3D12_BARRIER_SYNC m_lightsGpuSync = D3D12_BARRIER_SYNC_NONE;
    D3D12_BARRIER_ACCESS m_lightsGpuAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;

    std::array<Microsoft::WRL::ComPtr<D3D12MA::Allocation>, kFrameCount> m_lightBoundsAlloc{};
    std::array<uint8_t*, kFrameCount> m_lightBoundsMapped{};
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_lightBoundsGpuAlloc;
    uint32_t m_lightBoundsGpuSrvIndex = UINT32_MAX;
    D3D12_BARRIER_SYNC m_lightBoundsGpuSync = D3D12_BARRIER_SYNC_NONE;
    D3D12_BARRIER_ACCESS m_lightBoundsGpuAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;

    std::array<Microsoft::WRL::ComPtr<D3D12MA::Allocation>, kFrameCount> m_shadowViewsAlloc{};
    std::array<uint8_t*, kFrameCount> m_shadowViewsMapped{};
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_shadowViewsGpuAlloc;
    uint32_t m_shadowViewsGpuSrvIndex = UINT32_MAX;
    uint32_t m_shadowViewsGpuUavIndex = UINT32_MAX;
    D3D12_BARRIER_SYNC m_shadowViewsGpuSync = D3D12_BARRIER_SYNC_NONE;
    D3D12_BARRIER_ACCESS m_shadowViewsGpuAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;

    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_shadowCacheGpuAlloc;
    uint32_t m_shadowCacheGpuUavIndex = UINT32_MAX;
    D3D12_BARRIER_SYNC m_shadowCacheGpuSync = D3D12_BARRIER_SYNC_NONE;
    D3D12_BARRIER_ACCESS m_shadowCacheGpuAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;

    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_assignStatsGpuAlloc;
    uint32_t m_assignStatsGpuUavIndex = UINT32_MAX;
    D3D12_BARRIER_SYNC m_assignStatsGpuSync = D3D12_BARRIER_SYNC_NONE;
    D3D12_BARRIER_ACCESS m_assignStatsGpuAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;

    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_assignStatsReadbackAlloc;
    uint8_t* m_assignStatsReadbackMapped = nullptr;
    std::array<bool, kFrameCount> m_assignStatsValid{};

    std::array<Microsoft::WRL::ComPtr<D3D12MA::Allocation>, kFrameCount> m_assignCbAlloc{};
    std::array<uint8_t*, kFrameCount> m_assignCbMapped{};
    std::array<uint32_t, kFrameCount> m_assignCbvIndices{ UINT32_MAX, UINT32_MAX, UINT32_MAX };

    std::array<Microsoft::WRL::ComPtr<D3D12MA::Allocation>, kFrameCount> m_cullCbAlloc{};
    std::array<uint8_t*, kFrameCount> m_cullCbMapped{};
    std::array<uint32_t, kFrameCount> m_cullCbvIndices{ UINT32_MAX, UINT32_MAX, UINT32_MAX };

    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_clusterMasksAlloc;
    uint32_t m_clusterMasksSrvIndex = UINT32_MAX;
    uint32_t m_clusterMasksUavIndex = UINT32_MAX;
    D3D12_BARRIER_SYNC m_clusterMasksSync = D3D12_BARRIER_SYNC_NONE;
    D3D12_BARRIER_ACCESS m_clusterMasksAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;

    std::vector<CachedShadowSlot> m_cachedSlots;
    std::vector<uint8_t> m_slotUsed;
    std::vector<uint8_t> m_pageTableUsed;
    uint64_t m_frameCounter = 0;

    uint32_t m_screenWidth = 0;
    uint32_t m_screenHeight = 0;
    uint32_t m_tileCountX = 0;
    uint32_t m_tileCountY = 0;
    uint32_t m_activeLightCount = 0;
    uint32_t m_activeViewCount = 0;
    uint32_t m_currentFrameSlot = 0;
    ShadowQuality m_prevShadowQuality = ShadowQuality::Off;
    bool m_hasPrevQuality = false;
    LocalLightStats m_stats{};
    bool m_initialized = false;
};
