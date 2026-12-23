#include "SamplerManager.hpp"

#include <bit>
#include <cstdio>

namespace {

D3D12_TEXTURE_ADDRESS_MODE ToD3d12AddressMode(fastgltf::Wrap wrap) noexcept {
    switch (wrap) {
    case fastgltf::Wrap::ClampToEdge:    return D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    case fastgltf::Wrap::MirroredRepeat: return D3D12_TEXTURE_ADDRESS_MODE_MIRROR;
    case fastgltf::Wrap::Repeat:
    default:                             return D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    }
}

void ResolveGltfFilter(
    fastgltf::optional<fastgltf::Filter> magFilter,
    fastgltf::optional<fastgltf::Filter> minFilter,
    D3D12_FILTER& outFilter,
    UINT& outMaxAnisotropy,
    FLOAT& outMaxLod) noexcept {
    if (!magFilter.has_value() && !minFilter.has_value()) {
        outFilter = D3D12_FILTER_ANISOTROPIC;
        outMaxAnisotropy = 16;
        outMaxLod = D3D12_FLOAT32_MAX;
        return;
    }

    const bool magLinear = (magFilter.value_or(fastgltf::Filter::Linear) != fastgltf::Filter::Nearest);
    bool minLinear = true;
    bool mipLinear = true;
    bool disableMipmaps = false;

    if (minFilter.has_value()) {
        switch (*minFilter) {
        case fastgltf::Filter::Nearest:
            minLinear = false;
            mipLinear = false;
            disableMipmaps = true;
            break;
        case fastgltf::Filter::Linear:
            minLinear = true;
            mipLinear = false;
            disableMipmaps = true;
            break;
        case fastgltf::Filter::NearestMipMapNearest:
            minLinear = false;
            mipLinear = false;
            break;
        case fastgltf::Filter::LinearMipMapNearest:
            minLinear = true;
            mipLinear = false;
            break;
        case fastgltf::Filter::NearestMipMapLinear:
            minLinear = false;
            mipLinear = true;
            break;
        case fastgltf::Filter::LinearMipMapLinear:
        default:
            minLinear = true;
            mipLinear = true;
            break;
        }
    }

    outMaxLod = disableMipmaps ? 0.0f : D3D12_FLOAT32_MAX;

    if (magLinear && minLinear && mipLinear && !disableMipmaps) {
        outFilter = D3D12_FILTER_ANISOTROPIC;
        outMaxAnisotropy = 16;
        return;
    }

    outMaxAnisotropy = 1;
    const uint32_t bits = (minLinear ? 4u : 0u) | (magLinear ? 2u : 0u) | (mipLinear ? 1u : 0u);
    switch (bits) {
    case 0: outFilter = D3D12_FILTER_MIN_MAG_MIP_POINT; break;
    case 1: outFilter = D3D12_FILTER_MIN_MAG_POINT_MIP_LINEAR; break;
    case 2: outFilter = D3D12_FILTER_MIN_POINT_MAG_LINEAR_MIP_POINT; break;
    case 3: outFilter = D3D12_FILTER_MIN_POINT_MAG_MIP_LINEAR; break;
    case 4: outFilter = D3D12_FILTER_MIN_LINEAR_MAG_MIP_POINT; break;
    case 5: outFilter = D3D12_FILTER_MIN_LINEAR_MAG_POINT_MIP_LINEAR; break;
    case 6: outFilter = D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT; break;
    case 7:
    default: outFilter = D3D12_FILTER_MIN_MAG_MIP_LINEAR; break;
    }
}

void HashCombine(size_t& seed, size_t value) noexcept {
    seed ^= value + 0x9e3779b97f4a7c15ull + (seed << 6) + (seed >> 2);
}

} // namespace

size_t SamplerManager::SamplerKeyHash::operator()(const SamplerKey& key) const noexcept {
    size_t seed = 0;
    HashCombine(seed, static_cast<size_t>(key.filter));
    HashCombine(seed, static_cast<size_t>(key.addressU));
    HashCombine(seed, static_cast<size_t>(key.addressV));
    HashCombine(seed, static_cast<size_t>(key.addressW));
    HashCombine(seed, static_cast<size_t>(key.maxAnisotropy));
    HashCombine(seed, static_cast<size_t>(key.mipLodBiasBits));
    HashCombine(seed, static_cast<size_t>(key.minLodBits));
    HashCombine(seed, static_cast<size_t>(key.maxLodBits));
    HashCombine(seed, static_cast<size_t>(key.comparisonFunc));
    for (uint32_t bits : key.borderColorBits) {
        HashCombine(seed, static_cast<size_t>(bits));
    }
    return seed;
}

SamplerManager::~SamplerManager() {
    Shutdown();
}

bool SamplerManager::Initialize(ID3D12Device16* device) {
    if (m_initialized) {
        return true;
    }
    if (!device) {
        return false;
    }

    m_device = device;
    const D3D12_DESCRIPTOR_HEAP_DESC heapDesc{
        .Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
        .NumDescriptors = kMaxSamplers,
        .Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        .NodeMask = 0,
    };

    const HRESULT hr = m_device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&m_samplerHeap));
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreateDescriptorHeap(Bindless SAMPLER) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        Shutdown();
        return false;
    }
    m_samplerHeap->SetName(L"BindlessSamplerDescriptorHeap");
    m_descriptorSize = m_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    m_nextSlot = 0;
    m_cache.clear();
    m_initialized = true;

    const D3D12_SAMPLER_DESC anisoWrap{
        .Filter = D3D12_FILTER_ANISOTROPIC,
        .AddressU = D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        .AddressV = D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        .AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        .MipLODBias = 0.0f,
        .MaxAnisotropy = 16,
        .ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER,
        .BorderColor = { 0.0f, 0.0f, 0.0f, 0.0f },
        .MinLOD = 0.0f,
        .MaxLOD = D3D12_FLOAT32_MAX,
    };
    m_defaultAnisoWrapIndex = GetOrCreateSampler(anisoWrap);

    const D3D12_SAMPLER_DESC linearClamp{
        .Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        .AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        .AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        .AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        .MipLODBias = 0.0f,
        .MaxAnisotropy = 1,
        .ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER,
        .BorderColor = { 0.0f, 0.0f, 0.0f, 0.0f },
        .MinLOD = 0.0f,
        .MaxLOD = D3D12_FLOAT32_MAX,
    };
    m_defaultLinearClampIndex = GetOrCreateSampler(linearClamp);

    const D3D12_SAMPLER_DESC shadowCmpLinearClamp{
        .Filter = D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT,
        .AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        .AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        .AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        .MipLODBias = 0.0f,
        .MaxAnisotropy = 1,
        .ComparisonFunc = D3D12_COMPARISON_FUNC_GREATER_EQUAL,
        .BorderColor = { 0.0f, 0.0f, 0.0f, 0.0f },
        .MinLOD = 0.0f,
        .MaxLOD = D3D12_FLOAT32_MAX,
    };
    m_defaultShadowCmpLinearClampIndex = GetOrCreateSampler(shadowCmpLinearClamp);

    const D3D12_SAMPLER_DESC pointClamp{
        .Filter = D3D12_FILTER_MIN_MAG_MIP_POINT,
        .AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        .AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        .AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        .MipLODBias = 0.0f,
        .MaxAnisotropy = 1,
        .ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER,
        .BorderColor = { 0.0f, 0.0f, 0.0f, 0.0f },
        .MinLOD = 0.0f,
        .MaxLOD = D3D12_FLOAT32_MAX,
    };
    m_defaultPointClampIndex = GetOrCreateSampler(pointClamp);

    return true;
}

void SamplerManager::Shutdown() {
    m_cache.clear();
    m_samplerHeap.Reset();
    m_device = nullptr;
    m_descriptorSize = 0;
    m_nextSlot = 0;
    m_defaultAnisoWrapIndex = 0;
    m_defaultLinearClampIndex = 0;
    m_defaultShadowCmpLinearClampIndex = 0;
    m_defaultPointClampIndex = 0;
    m_initialized = false;
}

SamplerManager::SamplerKey SamplerManager::MakeSamplerKey(const D3D12_SAMPLER_DESC& desc) noexcept {
    return SamplerKey{
        .filter = desc.Filter,
        .addressU = desc.AddressU,
        .addressV = desc.AddressV,
        .addressW = desc.AddressW,
        .maxAnisotropy = desc.MaxAnisotropy,
        .mipLodBiasBits = std::bit_cast<uint32_t>(desc.MipLODBias),
        .minLodBits = std::bit_cast<uint32_t>(desc.MinLOD),
        .maxLodBits = std::bit_cast<uint32_t>(desc.MaxLOD),
        .comparisonFunc = desc.ComparisonFunc,
        .borderColorBits = {
            std::bit_cast<uint32_t>(desc.BorderColor[0]),
            std::bit_cast<uint32_t>(desc.BorderColor[1]),
            std::bit_cast<uint32_t>(desc.BorderColor[2]),
            std::bit_cast<uint32_t>(desc.BorderColor[3]),
        },
    };
}

uint32_t SamplerManager::GetOrCreateSampler(const D3D12_SAMPLER_DESC& desc) {
    if (!m_initialized || !m_device || !m_samplerHeap) {
        return m_defaultAnisoWrapIndex;
    }

    const SamplerKey key = MakeSamplerKey(desc);

    if (const auto it = m_cache.find(key); it != m_cache.end()) {
        return it->second;
    }

    if (m_nextSlot >= kMaxSamplers) {
        std::fprintf(stderr, "[DX12 WARN] Bindless sampler heap full (%u slots); using default sampler.\n", kMaxSamplers);
        return m_defaultAnisoWrapIndex;
    }

    const uint32_t slot = m_nextSlot++;
    D3D12_CPU_DESCRIPTOR_HANDLE handle = m_samplerHeap->GetCPUDescriptorHandleForHeapStart();
    handle.ptr += static_cast<SIZE_T>(slot) * static_cast<SIZE_T>(m_descriptorSize);
    m_device->CreateSampler(&desc, handle);

    m_cache.emplace(key, slot);
    return slot;
}

uint32_t SamplerManager::GetOrCreateGltfSampler(const fastgltf::Sampler& sampler) {
    D3D12_FILTER filter = D3D12_FILTER_ANISOTROPIC;
    UINT maxAnisotropy = 16;
    FLOAT maxLod = D3D12_FLOAT32_MAX;
    ResolveGltfFilter(sampler.magFilter, sampler.minFilter, filter, maxAnisotropy, maxLod);

    const D3D12_SAMPLER_DESC desc{
        .Filter = filter,
        .AddressU = ToD3d12AddressMode(sampler.wrapS),
        .AddressV = ToD3d12AddressMode(sampler.wrapT),
        .AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        .MipLODBias = 0.0f,
        .MaxAnisotropy = maxAnisotropy,
        .ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER,
        .BorderColor = { 0.0f, 0.0f, 0.0f, 0.0f },
        .MinLOD = 0.0f,
        .MaxLOD = maxLod,
    };
    return GetOrCreateSampler(desc);
}
