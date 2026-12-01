#pragma once

#include <D3D12MemAlloc.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

class Dx12Context;

namespace DirectX {
class ScratchImage;
struct TexMetadata;
} // namespace DirectX

enum class TextureUsage : uint8_t {
    Color = 0,      // sRGB color (albedo, emissive, specularColor) -> BC7_UNORM_SRGB
    LinearData = 1, // Linear data (roughness/metallic, specular weight) -> BC7_UNORM
    NormalMap = 2,  // 2-channel tangent-space normal map -> BC5_UNORM
};

class TextureManager final {
public:
    TextureManager() = default;
    ~TextureManager();

    TextureManager(const TextureManager&) = delete;
    TextureManager& operator=(const TextureManager&) = delete;
    TextureManager(TextureManager&&) = delete;
    TextureManager& operator=(TextureManager&&) = delete;

    [[nodiscard]] bool Initialize(Dx12Context& dx12);
    void ClearSceneTextures(Dx12Context& dx12);
    void Shutdown(Dx12Context& dx12);

    [[nodiscard]] uint32_t LoadFromFile(
        Dx12Context& dx12,
        const std::filesystem::path& filePath,
        TextureUsage usage,
        uint32_t fallbackOverride = UINT32_MAX);

    [[nodiscard]] uint32_t LoadFromMemory(
        Dx12Context& dx12,
        std::span<const std::byte> bytes,
        std::string_view cacheKey,
        TextureUsage usage,
        uint32_t fallbackOverride = UINT32_MAX);

    [[nodiscard]] static bool LoadRgba8Mip0FromFile(
        const std::filesystem::path& filePath,
        DirectX::ScratchImage& outImage);

    [[nodiscard]] static bool LoadRgba8Mip0FromMemory(
        std::span<const std::byte> bytes,
        DirectX::ScratchImage& outImage);

    [[nodiscard]] static bool PrepareConvertedImage(
        DirectX::ScratchImage& rgba8Mip0Image,
        TextureUsage usage,
        bool compressToBc,
        bool hasAlpha,
        DirectX::ScratchImage& outPreparedImage);

    [[nodiscard]] uint32_t RegisterPreparedImage(
        Dx12Context& dx12,
        const DirectX::ScratchImage& preparedImage,
        TextureUsage usage,
        std::string_view cacheKey,
        const wchar_t* debugName,
        uint32_t fallbackOverride = UINT32_MAX);

    [[nodiscard]] uint32_t GetDefaultWhiteSrgbIndex() const noexcept { return m_defaultWhiteSrgb.srvIndex; }
    [[nodiscard]] uint32_t GetDefaultFlatNormalIndex() const noexcept { return m_defaultFlatNormal.srvIndex; }
    [[nodiscard]] uint32_t GetDefaultWhiteLinearIndex() const noexcept { return m_defaultWhiteLinear.srvIndex; }
    [[nodiscard]] uint32_t GetDefaultBlackSrgbIndex() const noexcept { return m_defaultBlackSrgb.srvIndex; }
    [[nodiscard]] bool IsSnormTexture(uint32_t srvIndex) const noexcept;

private:
    struct GpuTexture {
        Microsoft::WRL::ComPtr<D3D12MA::Allocation> allocation;
        uint32_t srvIndex = UINT32_MAX;
    };

    [[nodiscard]] bool CreateSolid1x1Texture(
        Dx12Context& dx12,
        DXGI_FORMAT format,
        const uint8_t rgba[4],
        const wchar_t* debugName,
        GpuTexture& outTexture);

    [[nodiscard]] bool UploadScratchImage(
        Dx12Context& dx12,
        const DirectX::ScratchImage& image,
        const DirectX::TexMetadata& metadata,
        const wchar_t* debugName,
        GpuTexture& outTexture);

    [[nodiscard]] uint32_t FinalizeLoadedImage(
        Dx12Context& dx12,
        DirectX::ScratchImage& scratchImage,
        DirectX::TexMetadata& metadata,
        TextureUsage usage,
        uint32_t fallbackIdx,
        const std::string& cacheLookupKey,
        const wchar_t* debugName);

    GpuTexture m_defaultWhiteSrgb{};
    GpuTexture m_defaultFlatNormal{};
    GpuTexture m_defaultWhiteLinear{};
    GpuTexture m_defaultBlackSrgb{};

    std::vector<GpuTexture> m_sceneTextures;
    std::unordered_map<std::string, uint32_t> m_cache;
    std::unordered_set<uint32_t> m_snormSlots;
    bool m_comInitialized = false;
    bool m_initialized = false;
};
