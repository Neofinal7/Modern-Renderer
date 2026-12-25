#pragma once

#include <DirectXMath.h>

#include <array>
#include <cstdint>

class Camera final {
public:
    struct InputState {
        bool moveForward = false;
        bool moveBackward = false;
        bool moveLeft = false;
        bool moveRight = false;
        bool moveUp = false;
        bool moveDown = false;
        bool boost = false;
    };

    Camera() = default;

    void SetPerspective(float fovYRadians, float aspectRatio, float nearZ = 0.1f) noexcept;
    void SetAspectRatio(float aspectRatio) noexcept;
    void SetPosition(const DirectX::XMFLOAT3& position) noexcept;
    void SetMoveSpeed(float unitsPerSecond) noexcept { m_moveSpeed = unitsPerSecond; }
    [[nodiscard]] float GetMoveSpeed() const noexcept { return m_moveSpeed; }
    void LookAt(const DirectX::XMFLOAT3& position, const DirectX::XMFLOAT3& target) noexcept;

    void AddLookDelta(float deltaPixelsX, float deltaPixelsY) noexcept;
    void Update(float deltaSeconds, const InputState& input) noexcept;

    [[nodiscard]] DirectX::XMFLOAT3 GetPosition() const noexcept { return m_position; }
    [[nodiscard]] float GetNearZ() const noexcept { return m_nearZ; }
    [[nodiscard]] DirectX::XMFLOAT3 GetForward() const noexcept;
    [[nodiscard]] DirectX::XMMATRIX GetViewMatrix() const noexcept;
    [[nodiscard]] DirectX::XMMATRIX GetProjectionMatrix() const noexcept;
    [[nodiscard]] DirectX::XMMATRIX GetJitteredProjectionMatrix(
        float jitterPixelsX,
        float jitterPixelsY,
        uint32_t viewportWidth,
        uint32_t viewportHeight) const noexcept;
    [[nodiscard]] DirectX::XMMATRIX GetViewProjectionMatrix() const noexcept;
    [[nodiscard]] DirectX::XMMATRIX GetJitteredViewProjectionMatrix(
        float jitterPixelsX,
        float jitterPixelsY,
        uint32_t viewportWidth,
        uint32_t viewportHeight) const noexcept;

    // Extracts 6 normalized inward-facing frustum planes (ax + by + cz + d >= 0 is inside)
    // matched to the Infinite Reverse-Z projection (near -> 1.0, infinity -> 0.0).
    void ExtractFrustumPlanes(std::array<DirectX::XMFLOAT4, 6>& outPlanes) const noexcept;

private:
    DirectX::XMFLOAT3 m_position{ 0.0f, 0.0f, -3.5f };
    float m_yaw = 0.0f;
    float m_pitch = 0.0f;
    float m_fovYRadians = DirectX::XMConvertToRadians(60.0f);
    float m_aspectRatio = 16.0f / 9.0f;
    float m_nearZ = 0.1f;
    float m_moveSpeed = 3.5f;
    float m_lookSensitivity = 0.0025f;
};
