#pragma once

#include <d3d12.h>
#include <fastgltf/types.hpp>
#include <wrl/client.h>

#include <array>
#include <cstdint>
#include <unordered_map>

class SamplerManager final {
public:
    static constexpr uint32_t kMaxSamplers = 2048;

    SamplerManager() = default;
    ~SamplerManager();

    SamplerManager(const SamplerManager&) = delete;
    SamplerManager& operator=(const SamplerManager&) = delete;
    SamplerManager(SamplerManager&&) = delete;
    SamplerManager& operator=(SamplerManager&&) = delete;

    [[nodiscard]] bool Initialize(ID3D12Device16* device);
    void Shutdown();

    [[nodiscard]] uint32_t GetOrCreateSampler(const D3D12_SAMPLER_DESC& desc);
    [[nodiscard]] uint32_t GetOrCreateGltfSampler(const fastgltf::Sampler& sampler);

    [[nodiscard]] ID3D12DescriptorHeap* GetHeap() const noexcept { return m_samplerHeap.Get(); }
    [[nodiscard]] uint32_t GetDefaultAnisoWrapIndex() const noexcept { return m_defaultAnisoWrapIndex; }
    [[nodiscard]] uint32_t GetDefaultLinearClampIndex() const noexcept { return m_defaultLinearClampIndex; }
    [[nodiscard]] uint32_t GetDefaultShadowCmpLinearClampIndex() const noexcept { return m_defaultShadowCmpLinearClampIndex; }
    [[nodiscard]] uint32_t GetDefaultPointClampIndex() const noexcept { return m_defaultPointClampIndex; }

    struct SamplerKey {
        D3D12_FILTER filter = D3D12_FILTER_ANISOTROPIC;
        D3D12_TEXTURE_ADDRESS_MODE addressU = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
        D3D12_TEXTURE_ADDRESS_MODE addressV = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
        D3D12_TEXTURE_ADDRESS_MODE addressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
        uint32_t maxAnisotropy = 16;
        uint32_t mipLodBiasBits = 0;
        uint32_t minLodBits = 0;
        uint32_t maxLodBits = 0;
        D3D12_COMPARISON_FUNC comparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
        std::array<uint32_t, 4> borderColorBits = { 0, 0, 0, 0 };

        bool operator==(const SamplerKey& other) const noexcept = default;
    };

    struct SamplerKeyHash {
        size_t operator()(const SamplerKey& key) const noexcept;
    };

    [[nodiscard]] static SamplerKey MakeSamplerKey(const D3D12_SAMPLER_DESC& desc) noexcept;

private:

    ID3D12Device16* m_device = nullptr;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> m_samplerHeap;
    uint32_t m_descriptorSize = 0;
    uint32_t m_nextSlot = 0;
    uint32_t m_defaultAnisoWrapIndex = 0;
    uint32_t m_defaultLinearClampIndex = 0;
    uint32_t m_defaultShadowCmpLinearClampIndex = 0;
    uint32_t m_defaultPointClampIndex = 0;
    std::unordered_map<SamplerKey, uint32_t, SamplerKeyHash> m_cache;
    bool m_initialized = false;
};
