#include "Camera.hpp"

#include <algorithm>
#include <cmath>

namespace {

constexpr float kMaxPitchRadians = DirectX::XMConvertToRadians(89.0f);

DirectX::XMFLOAT4 NormalizeFrustumPlane(const DirectX::XMFLOAT4& plane) noexcept {
    const float lenSq = plane.x * plane.x + plane.y * plane.y + plane.z * plane.z;
    if (lenSq <= 1e-12f) {
        // Infinite far plane has zero normal length (0, 0, 0, nearZ); keep unconditionally visible.
        return DirectX::XMFLOAT4{ 0.0f, 0.0f, 0.0f, 1.0f };
    }
    const float invLen = 1.0f / std::sqrt(lenSq);
    return DirectX::XMFLOAT4{
        plane.x * invLen,
        plane.y * invLen,
        plane.z * invLen,
        plane.w * invLen,
    };
}

} // namespace

void Camera::SetPerspective(float fovYRadians, float aspectRatio, float nearZ) noexcept {
    m_fovYRadians = std::clamp(fovYRadians, DirectX::XMConvertToRadians(10.0f), DirectX::XMConvertToRadians(150.0f));
    m_aspectRatio = std::max(aspectRatio, 0.01f);
    m_nearZ = std::max(nearZ, 1e-4f);
}

void Camera::SetAspectRatio(float aspectRatio) noexcept {
    if (aspectRatio > 0.0f) {
        m_aspectRatio = aspectRatio;
    }
}

void Camera::SetPosition(const DirectX::XMFLOAT3& position) noexcept {
    m_position = position;
}

void Camera::LookAt(const DirectX::XMFLOAT3& position, const DirectX::XMFLOAT3& target) noexcept {
    m_position = position;

    const float dx = target.x - position.x;
    const float dy = target.y - position.y;
    const float dz = target.z - position.z;
    const float horizLen = std::sqrt(dx * dx + dz * dz);
    const float totalLen = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (totalLen < 1e-6f) {
        return;
    }

    m_yaw = std::atan2(dx, dz);
    m_pitch = std::clamp(std::atan2(dy, std::max(horizLen, 1e-6f)), -kMaxPitchRadians, kMaxPitchRadians);
}

void Camera::AddLookDelta(float deltaPixelsX, float deltaPixelsY) noexcept {
    m_yaw += deltaPixelsX * m_lookSensitivity;
    m_pitch = std::clamp(m_pitch - deltaPixelsY * m_lookSensitivity, -kMaxPitchRadians, kMaxPitchRadians);
}

DirectX::XMFLOAT3 Camera::GetForward() const noexcept {
    const float cosPitch = std::cos(m_pitch);
    return DirectX::XMFLOAT3{
        std::sin(m_yaw) * cosPitch,
        std::sin(m_pitch),
        std::cos(m_yaw) * cosPitch,
    };
}

void Camera::Update(float deltaSeconds, const InputState& input) noexcept {
    if (deltaSeconds <= 0.0f) {
        return;
    }

    using namespace DirectX;

    const XMFLOAT3 fwdFloat = GetForward();
    const XMVECTOR forward = XMVector3Normalize(XMLoadFloat3(&fwdFloat));
    const XMVECTOR worldUp = XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f);
    const XMVECTOR right = XMVector3Normalize(XMVector3Cross(worldUp, forward));

    XMVECTOR moveDir = XMVectorZero();
    if (input.moveForward) {
        moveDir = XMVectorAdd(moveDir, forward);
    }
    if (input.moveBackward) {
        moveDir = XMVectorSubtract(moveDir, forward);
    }
    if (input.moveRight) {
        moveDir = XMVectorAdd(moveDir, right);
    }
    if (input.moveLeft) {
        moveDir = XMVectorSubtract(moveDir, right);
    }
    if (input.moveUp) {
        moveDir = XMVectorAdd(moveDir, worldUp);
    }
    if (input.moveDown) {
        moveDir = XMVectorSubtract(moveDir, worldUp);
    }

    const float lenSq = XMVectorGetX(XMVector3LengthSq(moveDir));
    if (lenSq > 1e-6f) {
        moveDir = XMVector3Normalize(moveDir);
        const float speed = m_moveSpeed * (input.boost ? 3.0f : 1.0f);
        const XMVECTOR pos = XMVectorAdd(XMLoadFloat3(&m_position), XMVectorScale(moveDir, speed * deltaSeconds));
        XMStoreFloat3(&m_position, pos);
    }
}

DirectX::XMMATRIX Camera::GetViewMatrix() const noexcept {
    using namespace DirectX;
    const XMFLOAT3 fwdFloat = GetForward();
    const XMVECTOR eye = XMLoadFloat3(&m_position);
    const XMVECTOR forward = XMLoadFloat3(&fwdFloat);
    const XMVECTOR worldUp = XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f);
    return XMMatrixLookToLH(eye, forward, worldUp);
}

DirectX::XMMATRIX Camera::GetProjectionMatrix() const noexcept {
    // Left-handed Infinite Reverse-Z perspective matrix:
    // z_ndc = nearZ / z_view -> near plane maps to 1.0, +infinity maps to 0.0.
    const float f = 1.0f / std::tan(m_fovYRadians * 0.5f);
    return DirectX::XMMATRIX(
        f / m_aspectRatio, 0.0f, 0.0f,    0.0f,
        0.0f,              f,    0.0f,    0.0f,
        0.0f,              0.0f, 0.0f,    1.0f,
        0.0f,              0.0f, m_nearZ, 0.0f);
}

DirectX::XMMATRIX Camera::GetJitteredProjectionMatrix(
    float jitterPixelsX,
    float jitterPixelsY,
    uint32_t viewportWidth,
    uint32_t viewportHeight) const noexcept {
    DirectX::XMMATRIX proj = GetProjectionMatrix();
    if (viewportWidth > 0u && viewportHeight > 0u) {
        const float offsetX = (2.0f * jitterPixelsX) / static_cast<float>(viewportWidth);
        const float offsetY = (-2.0f * jitterPixelsY) / static_cast<float>(viewportHeight);
        proj.r[2] = DirectX::XMVectorSet(offsetX, offsetY, 0.0f, 1.0f);
    }
    return proj;
}

DirectX::XMMATRIX Camera::GetViewProjectionMatrix() const noexcept {
    return DirectX::XMMatrixMultiply(GetViewMatrix(), GetProjectionMatrix());
}

DirectX::XMMATRIX Camera::GetJitteredViewProjectionMatrix(
    float jitterPixelsX,
    float jitterPixelsY,
    uint32_t viewportWidth,
    uint32_t viewportHeight) const noexcept {
    return DirectX::XMMatrixMultiply(
        GetViewMatrix(),
        GetJitteredProjectionMatrix(jitterPixelsX, jitterPixelsY, viewportWidth, viewportHeight));
}

void Camera::ExtractFrustumPlanes(std::array<DirectX::XMFLOAT4, 6>& outPlanes) const noexcept {
    DirectX::XMFLOAT4X4 m{};
    DirectX::XMStoreFloat4x4(&m, GetViewProjectionMatrix());

    // Row-vector convention: clip = world * M -> col_j = (m[0][j], m[1][j], m[2][j], m[3][j]).
    const auto col = [&m](int j) noexcept -> DirectX::XMFLOAT4 {
        return DirectX::XMFLOAT4{ m.m[0][j], m.m[1][j], m.m[2][j], m.m[3][j] };
    };

    const DirectX::XMFLOAT4 c0 = col(0);
    const DirectX::XMFLOAT4 c1 = col(1);
    const DirectX::XMFLOAT4 c2 = col(2);
    const DirectX::XMFLOAT4 c3 = col(3);

    const auto add4 = [](const DirectX::XMFLOAT4& a, const DirectX::XMFLOAT4& b) noexcept {
        return DirectX::XMFLOAT4{ a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w };
    };
    const auto sub4 = [](const DirectX::XMFLOAT4& a, const DirectX::XMFLOAT4& b) noexcept {
        return DirectX::XMFLOAT4{ a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w };
    };

    outPlanes[0] = NormalizeFrustumPlane(add4(c3, c0)); // Left:   w + x >= 0
    outPlanes[1] = NormalizeFrustumPlane(sub4(c3, c0)); // Right:  w - x >= 0
    outPlanes[2] = NormalizeFrustumPlane(add4(c3, c1)); // Bottom: w + y >= 0
    outPlanes[3] = NormalizeFrustumPlane(sub4(c3, c1)); // Top:    w - y >= 0
    outPlanes[4] = NormalizeFrustumPlane(sub4(c3, c2)); // Near (Reverse-Z): w - z >= 0
    outPlanes[5] = NormalizeFrustumPlane(c2);           // Far  (Reverse-Z): z >= 0
}
