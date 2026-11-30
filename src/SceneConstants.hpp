#pragma once

#include <DirectXMath.h>
#include <D3D12MemAlloc.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>

class Camera;
class Dx12Context;

struct alignas(16) SceneConstantsData {
    DirectX::XMFLOAT4X4 viewProj;
    DirectX::XMFLOAT4 cameraPos;
    std::array<DirectX::XMFLOAT4, 6> frustumPlanes;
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

    void Update(uint32_t bufferIndex, const Camera& camera) noexcept;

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
