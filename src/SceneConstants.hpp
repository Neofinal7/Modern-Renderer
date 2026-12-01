#pragma once

#include <DirectXMath.h>
#include <D3D12MemAlloc.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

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
};
static_assert(sizeof(SceneConstantsData) == 304, "SceneConstantsData must be 304 bytes.");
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

struct PhysicalCameraExposure {
    float aperture = 16.0f;             // f-stop (Sunny 16 default)
    float shutterSpeed = 1.0f / 100.0f; // seconds
    float iso = 100.0f;                 // ISO speed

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
        const DirectX::XMFLOAT3& atmosphereScales = { 1.0f, 1.0f, 1.0f }) noexcept;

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
