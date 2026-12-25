#pragma once

#include <DirectXMath.h>
#include <D3D12MemAlloc.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>

class Camera;
class Dx12Context;

struct alignas(16) DirectionalLightData {
    DirectX::XMFLOAT3 sunDirection; // Normalized vector pointing toward the sun
    float sunIlluminanceLux;        // Top-of-atmosphere solar illuminance (lux)
    DirectX::XMFLOAT3 sunColor;     // Linear RGB tint
    float sunAngularRadius;         // Angular radius in radians (~0.00465 rad)
};
static_assert(sizeof(DirectionalLightData) == 32, "DirectionalLightData must be 32 bytes.");
static_assert(alignof(DirectionalLightData) == 16, "DirectionalLightData must be 16-byte aligned.");

struct alignas(16) SceneConstantsData {
    DirectX::XMFLOAT4X4 viewProj;
    DirectX::XMFLOAT4X4 invViewProj;
    DirectX::XMFLOAT4 cameraPos;
    std::array<DirectX::XMFLOAT4, 6> frustumPlanes;
    DirectionalLightData sun;
    float preExposure;
    float ev100;
    uint32_t transmittanceLutSrvIndex;
    uint32_t linearClampSamplerIndex;
    DirectX::XMFLOAT4 atmosphereScales;
    uint32_t eternaShadowCbvIndex;
    uint32_t eternaShadowPageTableSrvIndex;
    uint32_t eternaShadowPhysicalPoolSrvIndex;
    uint32_t eternaShadowFlags;
    // Offset 320: Local lights & 3D clustered culling (256-bit mask per cluster)
    uint32_t localLightsSrvIndex;
    uint32_t clusterLightMasksSrvIndex;
    uint32_t localShadowViewsSrvIndex;
    uint32_t localLightCount;
    // Offset 336
    uint32_t lightTileCountX;
    uint32_t lightTileCountY;
    uint32_t lightClusterSliceCount;
    uint32_t localLightFlags;
    // Offset 352
    float clusterZMin;
    float clusterZMax;
    float clusterInvLogZRange;
    uint32_t localLightBoundsSrvIndex;
};
static_assert(sizeof(SceneConstantsData) == 368, "SceneConstantsData must be 368 bytes.");
static_assert((sizeof(SceneConstantsData) % 16) == 0, "SceneConstantsData must remain 16-byte aligned.");
static_assert(offsetof(SceneConstantsData, viewProj) == 0);
static_assert(offsetof(SceneConstantsData, invViewProj) == 64);
static_assert(offsetof(SceneConstantsData, cameraPos) == 128);
static_assert(offsetof(SceneConstantsData, frustumPlanes) == 144);
static_assert(offsetof(SceneConstantsData, sun) == 240);
static_assert(offsetof(SceneConstantsData, preExposure) == 272);
static_assert(offsetof(SceneConstantsData, ev100) == 276);
static_assert(offsetof(SceneConstantsData, transmittanceLutSrvIndex) == 280);
static_assert(offsetof(SceneConstantsData, linearClampSamplerIndex) == 284);
static_assert(offsetof(SceneConstantsData, atmosphereScales) == 288);
static_assert(offsetof(SceneConstantsData, eternaShadowCbvIndex) == 304);
static_assert(offsetof(SceneConstantsData, eternaShadowPageTableSrvIndex) == 308);
static_assert(offsetof(SceneConstantsData, eternaShadowPhysicalPoolSrvIndex) == 312);
static_assert(offsetof(SceneConstantsData, eternaShadowFlags) == 316);
static_assert(offsetof(SceneConstantsData, localLightsSrvIndex) == 320);
static_assert(offsetof(SceneConstantsData, clusterLightMasksSrvIndex) == 324);
static_assert(offsetof(SceneConstantsData, localShadowViewsSrvIndex) == 328);
static_assert(offsetof(SceneConstantsData, localLightCount) == 332);
static_assert(offsetof(SceneConstantsData, lightTileCountX) == 336);
static_assert(offsetof(SceneConstantsData, lightTileCountY) == 340);
static_assert(offsetof(SceneConstantsData, lightClusterSliceCount) == 344);
static_assert(offsetof(SceneConstantsData, localLightFlags) == 348);
static_assert(offsetof(SceneConstantsData, clusterZMin) == 352);
static_assert(offsetof(SceneConstantsData, clusterZMax) == 356);
static_assert(offsetof(SceneConstantsData, clusterInvLogZRange) == 360);
static_assert(offsetof(SceneConstantsData, localLightBoundsSrvIndex) == 364);

struct EternaShadowSceneBindings {
    uint32_t cbvIndex = UINT32_MAX;
    uint32_t pageTableSrvIndex = UINT32_MAX;
    uint32_t physicalPoolSrvIndex = UINT32_MAX;
    uint32_t flags = 0u;
};

struct LocalLightsSceneBindings {
    uint32_t localLightsSrvIndex = UINT32_MAX;
    uint32_t clusterLightMasksSrvIndex = UINT32_MAX;
    uint32_t localShadowViewsSrvIndex = UINT32_MAX;
    uint32_t localLightBoundsSrvIndex = UINT32_MAX;
    uint32_t localLightCount = 0u;
    uint32_t tileCountX = 0u;
    uint32_t tileCountY = 0u;
    uint32_t clusterSliceCount = 0u;
    uint32_t flags = 0u;
    float clusterZMin = 0.25f;
    float clusterZMax = 160.0f;
    float clusterInvLogZRange = 0.0f;
};

struct PhysicalCameraExposure {
    static constexpr float kDefaultAperture = 16.0f;             // f-stop (Sunny 16 default)
    static constexpr float kDefaultShutterSpeed = 1.0f / 100.0f; // seconds
    static constexpr float kDefaultIso = 100.0f;                 // ISO speed

    static constexpr std::array<float, 9> kApertureStops{
        1.4f, 2.0f, 2.8f, 4.0f, 5.6f, 8.0f, 11.0f, 16.0f, 22.0f
    };
    static constexpr std::array<float, 13> kShutterStops{
        1.0f / 4000.0f, 1.0f / 2000.0f, 1.0f / 1000.0f, 1.0f / 500.0f,
        1.0f / 250.0f,  1.0f / 100.0f,  1.0f / 60.0f,   1.0f / 30.0f,
        1.0f / 15.0f,   1.0f / 8.0f,    1.0f / 4.0f,    1.0f / 2.0f,
        1.0f
    };
    static constexpr std::array<float, 8> kIsoStops{
        50.0f, 100.0f, 200.0f, 400.0f, 800.0f, 1600.0f, 3200.0f, 6400.0f
    };

    float aperture = kDefaultAperture;
    float shutterSpeed = kDefaultShutterSpeed;
    float iso = kDefaultIso;

    [[nodiscard]] static inline float ComputeEv100(float apertureValue, float shutterSeconds, float isoValue) noexcept {
        const float safeAperture = std::max(apertureValue, 0.5f);
        const float safeShutter = std::max(shutterSeconds, 1e-6f);
        const float safeIso = std::max(isoValue, 1.0f);
        return std::log2((safeAperture * safeAperture) / safeShutter * (100.0f / safeIso));
    }

    [[nodiscard]] static inline float ComputePreExposure(float ev100Value) noexcept {
        return 1.0f / (1.2f * std::exp2(ev100Value));
    }

    [[nodiscard]] inline float GetEv100() const noexcept {
        return ComputeEv100(aperture, shutterSpeed, iso);
    }

    [[nodiscard]] inline float GetPreExposure() const noexcept {
        return ComputePreExposure(GetEv100());
    }

    void ResetToDefault() noexcept {
        aperture = kDefaultAperture;
        shutterSpeed = kDefaultShutterSpeed;
        iso = kDefaultIso;
    }

    template <size_t N>
    [[nodiscard]] static inline float StepLogStop(
        float current,
        const std::array<float, N>& stops,
        int deltaSteps) noexcept {
        const float safeCurrent = std::max(current, 1e-6f);
        const float logCur = std::log2(safeCurrent);
        size_t bestIdx = 0;
        float bestDist = std::abs(std::log2(stops[0]) - logCur);
        for (size_t i = 1; i < N; ++i) {
            const float dist = std::abs(std::log2(stops[i]) - logCur);
            if (dist < bestDist) {
                bestDist = dist;
                bestIdx = i;
            }
        }
        const int targetIdx = std::clamp(
            static_cast<int>(bestIdx) + deltaSteps,
            0,
            static_cast<int>(N) - 1);
        return stops[static_cast<size_t>(targetIdx)];
    }

    void StepAperture(int deltaSteps) noexcept {
        aperture = StepLogStop(aperture, kApertureStops, deltaSteps);
    }

    void StepShutter(int deltaSteps) noexcept {
        shutterSpeed = StepLogStop(shutterSpeed, kShutterStops, deltaSteps);
    }

    void StepIso(int deltaSteps) noexcept {
        iso = StepLogStop(iso, kIsoStops, deltaSteps);
    }

    static inline void FormatShutterSpeed(float shutterSeconds, char* outBuf, size_t outSize) noexcept {
        if (!outBuf || outSize == 0) {
            return;
        }
        const float safeShutter = std::max(shutterSeconds, 1e-6f);
        if (safeShutter < 0.5f) {
            const unsigned int denom = std::max(1u, static_cast<unsigned int>(std::lround(1.0f / safeShutter)));
            std::snprintf(outBuf, outSize, "1/%us", denom);
        } else {
            std::snprintf(outBuf, outSize, "%.1fs", safeShutter);
        }
    }
};

struct SunLightSettings {
    // Default sun elevation/azimuth reproduces normalize(float3(0.45f, 0.80f, -0.40f))
    static constexpr float kDefaultElevationRadians = 0.92563351f; // atan2(0.80, sqrt(0.45^2 + 0.40^2))
    static constexpr float kDefaultAzimuthRadians = 2.29743867f;   // atan2(0.45, -0.40)
    static constexpr float kDefaultIlluminanceLux = 120000.0f;    // TOA solar illuminance (~100k lux ground midday)
    static constexpr float kDefaultAngularRadiusRad = 0.00465f;   // ~0.53 deg diameter
    static constexpr float kMinElevationRadians = -0.04f;         // Allow sunset just below horizon
    static constexpr float kMaxElevationRadians = 1.5533430f;     // ~89 degrees

    float elevationRadians = kDefaultElevationRadians;
    float azimuthRadians = kDefaultAzimuthRadians;
    float illuminanceLux = kDefaultIlluminanceLux;
    DirectX::XMFLOAT3 color{ 1.0f, 1.0f, 1.0f };
    float angularRadius = kDefaultAngularRadiusRad;

    [[nodiscard]] inline DirectX::XMFLOAT3 ComputeDirection() const noexcept {
        const float clampedEl = std::clamp(elevationRadians, -DirectX::XM_PIDIV2, DirectX::XM_PIDIV2);
        const float cosEl = std::cos(clampedEl);
        DirectX::XMFLOAT3 dir{
            cosEl * std::sin(azimuthRadians),
            std::sin(clampedEl),
            cosEl * std::cos(azimuthRadians),
        };
        const float lenSq = dir.x * dir.x + dir.y * dir.y + dir.z * dir.z;
        if (lenSq > 1e-12f) {
            const float invLen = 1.0f / std::sqrt(lenSq);
            dir.x *= invLen;
            dir.y *= invLen;
            dir.z *= invLen;
        }
        return dir;
    }
};

class SceneConstants final {
public:
    static constexpr uint32_t kBufferCount = 3;

    SceneConstants() = default;
    ~SceneConstants();

    SceneConstants(const SceneConstants&) = delete;
    SceneConstants& operator=(const SceneConstants&) = delete;
    SceneConstants(SceneConstants&&) = delete;
    SceneConstants& operator=(SceneConstants&&) = delete;

    [[nodiscard]] bool Initialize(Dx12Context& dx12);
    void Shutdown(Dx12Context& dx12);

    void Update(
        uint32_t bufferIndex,
        const Camera& camera,
        const SunLightSettings& sunSettings = {},
        const PhysicalCameraExposure& cameraExposure = {},
        uint32_t transmittanceLutSrvIndex = UINT32_MAX,
        uint32_t linearClampSamplerIndex = 1,
        const DirectX::XMFLOAT3& atmosphereScales = { 1.0f, 1.0f, 1.0f },
        const EternaShadowSceneBindings& eternaShadowBindings = {},
        const LocalLightsSceneBindings& localLightBindings = {},
        const DirectX::XMMATRIX* viewProjOverride = nullptr) noexcept;

    [[nodiscard]] uint32_t GetBindlessCbvIndex(uint32_t bufferIndex) const noexcept {
        return m_cbvIndices[bufferIndex % kBufferCount];
    }

private:
    struct FrameBuffer {
        Microsoft::WRL::ComPtr<D3D12MA::Allocation> allocation;
        void* mapped = nullptr;
    };

    std::array<FrameBuffer, kBufferCount> m_buffers{};
    std::array<uint32_t, kBufferCount> m_cbvIndices{};
    bool m_initialized = false;
};
