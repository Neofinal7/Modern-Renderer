#include "TextureManager.hpp"

#include "Dx12Context.hpp"
#include "GpuUploader.hpp"

#include <DirectXTex.h>
#include <objbase.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace {

bool HasDdsMagicBytes(std::span<const std::byte> bytes) noexcept {
    static constexpr std::array<uint8_t, 4> kDdsMagic = { 'D', 'D', 'S', ' ' };
    return bytes.size() >= kDdsMagic.size() &&
        std::memcmp(bytes.data(), kDdsMagic.data(), kDdsMagic.size()) == 0;
}

bool FileHasDdsMagicBytes(const std::filesystem::path& filePath) {
    std::ifstream file(filePath, std::ios::binary);
    if (!file.is_open()) {
        return false;
    }
    std::array<std::byte, 4> header{};
    if (!file.read(reinterpret_cast<char*>(header.data()), static_cast<std::streamsize>(header.size()))) {
        return false;
    }
    return HasDdsMagicBytes(header);
}

bool IsStandard8BitRgbaOrBgra(DXGI_FORMAT fmt) noexcept {
    switch (fmt) {
    case DXGI_FORMAT_R8G8B8A8_UNORM:
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
    case DXGI_FORMAT_B8G8R8A8_UNORM:
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
        return true;
    default:
        return false;
    }
}

bool IsFloatFormat(DXGI_FORMAT fmt) noexcept {
    switch (fmt) {
    case DXGI_FORMAT_R32G32B32A32_FLOAT:
    case DXGI_FORMAT_R32G32B32_FLOAT:
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R32G32_FLOAT:
    case DXGI_FORMAT_R11G11B10_FLOAT:
    case DXGI_FORMAT_R16G16_FLOAT:
    case DXGI_FORMAT_R32_FLOAT:
    case DXGI_FORMAT_R16_FLOAT:
        return true;
    default:
        return false;
    }
}

bool IsSnormFormat(DXGI_FORMAT fmt) noexcept {
    switch (fmt) {
    case DXGI_FORMAT_BC5_SNORM:
    case DXGI_FORMAT_BC4_SNORM:
    case DXGI_FORMAT_R8G8B8A8_SNORM:
    case DXGI_FORMAT_R8G8_SNORM:
    case DXGI_FORMAT_R8_SNORM:
    case DXGI_FORMAT_R16G16B16A16_SNORM:
    case DXGI_FORMAT_R16G16_SNORM:
    case DXGI_FORMAT_R16_SNORM:
        return true;
    default:
        return false;
    }
}

std::string PathToUtf8(const std::filesystem::path& path) {
    const std::u8string u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::string MakeCacheKey(std::string_view baseKey, TextureUsage usage) {
    std::string key;
    key.reserve(baseKey.size() + 8);
    switch (usage) {
    case TextureUsage::Color:      key.append("srgb:"); break;
    case TextureUsage::LinearData: key.append("lin:"); break;
    case TextureUsage::NormalMap:  key.append("nrm:"); break;
    }
    key.append(baseKey);
    return key;
}

uint32_t GetDefaultFallbackForUsage(const TextureManager& mgr, TextureUsage usage) noexcept {
    switch (usage) {
    case TextureUsage::Color:      return mgr.GetDefaultWhiteSrgbIndex();
    case TextureUsage::NormalMap:  return mgr.GetDefaultFlatNormalIndex();
    case TextureUsage::LinearData:
    default:                       return mgr.GetDefaultWhiteLinearIndex();
    }
}

HRESULT LoadScratchFromFile(
    const std::filesystem::path& filePath,
    DirectX::TexMetadata& outMetadata,
    DirectX::ScratchImage& outImage) {
    const bool isDds = FileHasDdsMagicBytes(filePath);
    if (isDds) {
        return DirectX::LoadFromDDSFile(filePath.c_str(), DirectX::DDS_FLAGS_NONE, &outMetadata, outImage);
    }
    return DirectX::LoadFromWICFile(
        filePath.c_str(),
        DirectX::WIC_FLAGS_FORCE_RGB | DirectX::WIC_FLAGS_IGNORE_SRGB,
        &outMetadata,
        outImage);
}

HRESULT LoadScratchFromMemory(
    std::span<const std::byte> bytes,
    DirectX::TexMetadata& outMetadata,
    DirectX::ScratchImage& outImage) {
    const bool isDds = HasDdsMagicBytes(bytes);
    if (isDds) {
        return DirectX::LoadFromDDSMemory(
            bytes.data(),
            bytes.size(),
            DirectX::DDS_FLAGS_NONE,
            &outMetadata,
            outImage);
    }
    return DirectX::LoadFromWICMemory(
        bytes.data(),
        bytes.size(),
        DirectX::WIC_FLAGS_FORCE_RGB | DirectX::WIC_FLAGS_IGNORE_SRGB,
        &outMetadata,
        outImage);
}

bool DecodeToRgba8Mip0(
    DirectX::ScratchImage& srcImage,
    DirectX::TexMetadata& metadata,
    DirectX::ScratchImage& outImage) {
    if (metadata.dimension != DirectX::TEX_DIMENSION_TEXTURE2D ||
        metadata.arraySize != 1 ||
        metadata.IsCubemap() ||
        metadata.width == 0 ||
        metadata.height == 0 ||
        metadata.mipLevels == 0) {
        return false;
    }

    if (DirectX::IsTypeless(metadata.format)) {
        const DXGI_FORMAT untyped = DirectX::MakeTypelessUNORM(metadata.format);
        if (DirectX::IsTypeless(untyped) || !srcImage.OverrideFormat(untyped)) {
            return false;
        }
        metadata.format = untyped;
    }

    const DirectX::Image* mip0 = srcImage.GetImage(0, 0, 0);
    if (!mip0 || !mip0->pixels) {
        return false;
    }

    if (DirectX::IsCompressed(metadata.format)) {
        return SUCCEEDED(DirectX::Decompress(*mip0, DXGI_FORMAT_R8G8B8A8_UNORM, outImage));
    }

    if (DirectX::MakeLinear(metadata.format) != DXGI_FORMAT_R8G8B8A8_UNORM) {
        return SUCCEEDED(DirectX::Convert(
            *mip0,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DirectX::TEX_FILTER_DEFAULT,
            DirectX::TEX_THRESHOLD_DEFAULT,
            outImage));
    }

    if (FAILED(outImage.Initialize2D(DXGI_FORMAT_R8G8B8A8_UNORM, mip0->width, mip0->height, 1, 1))) {
        return false;
    }
    const DirectX::Image* dstMip0 = outImage.GetImage(0, 0, 0);
    if (!dstMip0 || !dstMip0->pixels) {
        return false;
    }
    const size_t copyRowBytes = std::min(mip0->rowPitch, dstMip0->rowPitch);
    for (size_t y = 0; y < mip0->height; ++y) {
        std::memcpy(
            dstMip0->pixels + y * dstMip0->rowPitch,
            mip0->pixels + y * mip0->rowPitch,
            copyRowBytes);
    }
    return true;
}

uint16_t PackRgb565(uint8_t r, uint8_t g, uint8_t b) noexcept {
    return static_cast<uint16_t>(((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3));
}

void UnpackRgb565(uint16_t c, int& r, int& g, int& b) noexcept {
    const int r5 = (c >> 11) & 31;
    const int g6 = (c >> 5) & 63;
    const int b5 = c & 31;
    r = (r5 << 3) | (r5 >> 2);
    g = (g6 << 2) | (g6 >> 4);
    b = (b5 << 3) | (b5 >> 2);
}

void EncodeBc1Block(const uint8_t* blockRgba, size_t rowPitch, uint8_t* outBlock) noexcept {
    int minR = 255, minG = 255, minB = 255;
    int maxR = 0, maxG = 0, maxB = 0;
    uint8_t px[16][3]{};

    for (size_t y = 0; y < 4; ++y) {
        const uint8_t* row = blockRgba + y * rowPitch;
        for (size_t x = 0; x < 4; ++x) {
            const uint8_t r = row[x * 4 + 0];
            const uint8_t g = row[x * 4 + 1];
            const uint8_t b = row[x * 4 + 2];
            const size_t idx = y * 4 + x;
            px[idx][0] = r;
            px[idx][1] = g;
            px[idx][2] = b;
            minR = std::min<int>(minR, r);
            minG = std::min<int>(minG, g);
            minB = std::min<int>(minB, b);
            maxR = std::max<int>(maxR, r);
            maxG = std::max<int>(maxG, g);
            maxB = std::max<int>(maxB, b);
        }
    }

    const int insetR = (maxR - minR) >> 4;
    const int insetG = (maxG - minG) >> 4;
    const int insetB = (maxB - minB) >> 4;
    minR = std::clamp(minR + insetR, 0, 255);
    minG = std::clamp(minG + insetG, 0, 255);
    minB = std::clamp(minB + insetB, 0, 255);
    maxR = std::clamp(maxR - insetR, 0, 255);
    maxG = std::clamp(maxG - insetG, 0, 255);
    maxB = std::clamp(maxB - insetB, 0, 255);

    uint16_t c0 = PackRgb565(static_cast<uint8_t>(maxR), static_cast<uint8_t>(maxG), static_cast<uint8_t>(maxB));
    uint16_t c1 = PackRgb565(static_cast<uint8_t>(minR), static_cast<uint8_t>(minG), static_cast<uint8_t>(minB));
    if (c0 < c1) {
        std::swap(c0, c1);
    }

    uint32_t indices = 0;
    if (c0 != c1) {
        int pal[4][3]{};
        UnpackRgb565(c0, pal[0][0], pal[0][1], pal[0][2]);
        UnpackRgb565(c1, pal[1][0], pal[1][1], pal[1][2]);
        for (int ch = 0; ch < 3; ++ch) {
            pal[2][ch] = (2 * pal[0][ch] + pal[1][ch]) / 3;
            pal[3][ch] = (pal[0][ch] + 2 * pal[1][ch]) / 3;
        }

        for (size_t i = 0; i < 16; ++i) {
            int bestErr = INT_MAX;
            uint32_t bestIdx = 0;
            for (uint32_t k = 0; k < 4; ++k) {
                const int dr = static_cast<int>(px[i][0]) - pal[k][0];
                const int dg = static_cast<int>(px[i][1]) - pal[k][1];
                const int db = static_cast<int>(px[i][2]) - pal[k][2];
                const int err = dr * dr + dg * dg + db * db;
                if (err < bestErr) {
                    bestErr = err;
                    bestIdx = k;
                }
            }
            indices |= (bestIdx << (i * 2));
        }
    }

    std::memcpy(outBlock + 0, &c0, 2);
    std::memcpy(outBlock + 2, &c1, 2);
    std::memcpy(outBlock + 4, &indices, 4);
}

void EncodeBc3AlphaBlock(const uint8_t* blockRgba, size_t rowPitch, uint8_t* outBlock) noexcept {
    uint8_t minA = 255;
    uint8_t maxA = 0;
    uint8_t aVals[16]{};

    for (size_t y = 0; y < 4; ++y) {
        const uint8_t* row = blockRgba + y * rowPitch;
        for (size_t x = 0; x < 4; ++x) {
            const uint8_t a = row[x * 4 + 3];
            aVals[y * 4 + x] = a;
            minA = std::min(minA, a);
            maxA = std::max(maxA, a);
        }
    }

    outBlock[0] = maxA;
    outBlock[1] = minA;

    uint64_t alphaBits = 0;
    if (maxA != minA) {
        int pal[8]{};
        pal[0] = maxA;
        pal[1] = minA;
        for (int k = 1; k <= 6; ++k) {
            pal[1 + k] = ((7 - k) * static_cast<int>(maxA) + k * static_cast<int>(minA)) / 7;
        }
        for (size_t i = 0; i < 16; ++i) {
            int bestErr = INT_MAX;
            uint64_t bestIdx = 0;
            for (uint64_t k = 0; k < 8; ++k) {
                const int err = std::abs(static_cast<int>(aVals[i]) - pal[k]);
                if (err < bestErr) {
                    bestErr = err;
                    bestIdx = k;
                }
            }
            alphaBits |= (bestIdx << (i * 3));
        }
    }

    for (size_t b = 0; b < 6; ++b) {
        outBlock[2 + b] = static_cast<uint8_t>((alphaBits >> (b * 8)) & 0xFFu);
    }
}

bool FastCompressRgba8ToBc(
    const DirectX::ScratchImage& srcImage,
    DXGI_FORMAT bcFormat,
    DirectX::ScratchImage& outImage) {
    const DirectX::TexMetadata& srcMeta = srcImage.GetMetadata();
    const bool isBc3 = (bcFormat == DXGI_FORMAT_BC3_UNORM || bcFormat == DXGI_FORMAT_BC3_UNORM_SRGB);
    const size_t blockBytes = isBc3 ? 16 : 8;

    if (FAILED(outImage.Initialize2D(bcFormat, srcMeta.width, srcMeta.height, 1, srcMeta.mipLevels))) {
        return false;
    }

    for (size_t mip = 0; mip < srcMeta.mipLevels; ++mip) {
        const DirectX::Image* srcMip = srcImage.GetImage(mip, 0, 0);
        const DirectX::Image* dstMip = outImage.GetImage(mip, 0, 0);
        if (!srcMip || !dstMip) {
            return false;
        }
        if (srcMip->width < 4 || srcMip->height < 4 || (srcMip->width % 4) != 0 || (srcMip->height % 4) != 0) {
            DirectX::ScratchImage tailBc;
            if (FAILED(DirectX::Compress(*srcMip, bcFormat, DirectX::TEX_COMPRESS_DEFAULT, DirectX::TEX_THRESHOLD_DEFAULT, tailBc))) {
                return false;
            }
            const DirectX::Image* tailImg = tailBc.GetImage(0, 0, 0);
            if (!tailImg) {
                return false;
            }
            const size_t rows = std::max<size_t>(1, (srcMip->height + 3) / 4);
            const size_t copyBytes = std::min(tailImg->rowPitch, dstMip->rowPitch);
            for (size_t r = 0; r < rows; ++r) {
                std::memcpy(dstMip->pixels + r * dstMip->rowPitch, tailImg->pixels + r * tailImg->rowPitch, copyBytes);
            }
            continue;
        }

        const size_t blocksX = srcMip->width / 4;
        const size_t blocksY = srcMip->height / 4;
        for (size_t by = 0; by < blocksY; ++by) {
            const uint8_t* srcBlockRow = srcMip->pixels + by * 4 * srcMip->rowPitch;
            uint8_t* dstBlockRow = dstMip->pixels + by * dstMip->rowPitch;
            for (size_t bx = 0; bx < blocksX; ++bx) {
                const uint8_t* blockPtr = srcBlockRow + bx * 4 * 4;
                uint8_t* outPtr = dstBlockRow + bx * blockBytes;
                if (isBc3) {
                    EncodeBc3AlphaBlock(blockPtr, srcMip->rowPitch, outPtr);
                    EncodeBc1Block(blockPtr, srcMip->rowPitch, outPtr + 8);
                } else {
                    EncodeBc1Block(blockPtr, srcMip->rowPitch, outPtr);
                }
            }
        }
    }

    return true;
}

} // namespace

TextureManager::~TextureManager() {
    m_sceneTextures.clear();
    m_defaultWhiteSrgb.allocation.Reset();
    m_defaultFlatNormal.allocation.Reset();
    m_defaultWhiteLinear.allocation.Reset();
    m_defaultBlackSrgb.allocation.Reset();
}

bool TextureManager::Initialize(Dx12Context& dx12) {
    if (m_initialized) {
        return true;
    }

    const HRESULT comHr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    m_comInitialized = (comHr == S_OK || comHr == S_FALSE);

    static constexpr uint8_t kWhite[4] = { 255, 255, 255, 255 };
    static constexpr uint8_t kFlatNormal[4] = { 128, 128, 255, 255 };
    static constexpr uint8_t kBlack[4] = { 0, 0, 0, 255 };

    if (!CreateSolid1x1Texture(dx12, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, kWhite, L"DefaultWhiteSrgbTex", m_defaultWhiteSrgb) ||
        !CreateSolid1x1Texture(dx12, DXGI_FORMAT_R8G8B8A8_UNORM, kFlatNormal, L"DefaultFlatNormalTex", m_defaultFlatNormal) ||
        !CreateSolid1x1Texture(dx12, DXGI_FORMAT_R8G8B8A8_UNORM, kWhite, L"DefaultWhiteLinearTex", m_defaultWhiteLinear) ||
        !CreateSolid1x1Texture(dx12, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, kBlack, L"DefaultBlackSrgbTex", m_defaultBlackSrgb)) {
        Shutdown(dx12);
        return false;
    }

    if (!dx12.GetGpuUploader().Submit()) {
        Shutdown(dx12);
        return false;
    }

    m_initialized = true;
    return true;
}

void TextureManager::ClearSceneTextures(Dx12Context& dx12) {
    if (!m_sceneTextures.empty()) {
        if (dx12.CanWaitForGpu()) {
            static_cast<void>(dx12.WaitForGpu());
        }
        static_cast<void>(dx12.GetGpuUploader().Flush());
    }
    for (auto& tex : m_sceneTextures) {
        if (tex.srvIndex != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(tex.srvIndex);
            tex.srvIndex = Dx12Context::kInvalidDescriptorIndex;
        }
        tex.allocation.Reset();
    }
    m_sceneTextures.clear();
    m_cache.clear();
    m_snormSlots.clear();
}

bool TextureManager::IsSnormTexture(uint32_t srvIndex) const noexcept {
    return m_snormSlots.contains(srvIndex);
}

void TextureManager::Shutdown(Dx12Context& dx12) {
    ClearSceneTextures(dx12);

    auto releaseTex = [&dx12](GpuTexture& tex) {
        if (tex.srvIndex != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(tex.srvIndex);
            tex.srvIndex = Dx12Context::kInvalidDescriptorIndex;
        }
        tex.allocation.Reset();
    };

    releaseTex(m_defaultWhiteSrgb);
    releaseTex(m_defaultFlatNormal);
    releaseTex(m_defaultWhiteLinear);
    releaseTex(m_defaultBlackSrgb);
    if (m_comInitialized) {
        DirectX::SetWICFactory(nullptr);
        CoUninitialize();
        m_comInitialized = false;
    }
    m_initialized = false;
}

bool TextureManager::CreateSolid1x1Texture(
    Dx12Context& dx12,
    DXGI_FORMAT format,
    const uint8_t rgba[4],
    const wchar_t* debugName,
    GpuTexture& outTexture) {
    DirectX::ScratchImage img;
    const HRESULT initHr = img.Initialize2D(format, 1, 1, 1, 1);
    if (FAILED(initHr)) {
        std::fprintf(stderr, "[TEXTURE ERROR] ScratchImage::Initialize2D failed (0x%08lX)\n", static_cast<unsigned long>(initHr));
        return false;
    }

    const DirectX::Image* mip0 = img.GetImage(0, 0, 0);
    if (!mip0 || !mip0->pixels) {
        return false;
    }
    std::memcpy(mip0->pixels, rgba, 4);

    return UploadScratchImage(dx12, img, img.GetMetadata(), debugName, outTexture);
}

bool TextureManager::UploadScratchImage(
    Dx12Context& dx12,
    const DirectX::ScratchImage& image,
    const DirectX::TexMetadata& metadata,
    const wchar_t* debugName,
    GpuTexture& outTexture) {
    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();
    if (!device || !allocator) {
        return false;
    }
    if (metadata.dimension != DirectX::TEX_DIMENSION_TEXTURE2D ||
        metadata.arraySize != 1 ||
        metadata.IsCubemap() ||
        metadata.width == 0 ||
        metadata.height == 0 ||
        metadata.mipLevels == 0) {
        std::fprintf(stderr, "[TEXTURE ERROR] Unsupported texture dimension, array/cubemap, or empty metadata.\n");
        return false;
    }

    const D3D12_RESOURCE_DESC1 texDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        .Alignment = 0,
        .Width = static_cast<UINT64>(metadata.width),
        .Height = static_cast<UINT>(metadata.height),
        .DepthOrArraySize = 1,
        .MipLevels = static_cast<UINT16>(metadata.mipLevels),
        .Format = metadata.format,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    const D3D12MA::ALLOCATION_DESC allocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_DEFAULT,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };

    const uint32_t slot = dx12.AllocateBindlessSlot();
    if (slot == Dx12Context::kInvalidDescriptorIndex) {
        std::fprintf(stderr, "[TEXTURE ERROR] Bindless descriptor heap exhausted for texture SRV.\n");
        return false;
    }

    const HRESULT hr = allocator->CreateResource3(
        &allocDesc,
        &texDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &outTexture.allocation,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[TEXTURE ERROR] CreateResource3(Texture2D) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        dx12.FreeBindlessSlot(slot);
        return false;
    }
    outTexture.allocation->SetName(debugName);
    outTexture.allocation->GetResource()->SetName(debugName);

    std::vector<D3D12_SUBRESOURCE_DATA> subresources;
    subresources.reserve(metadata.mipLevels);
    for (size_t mip = 0; mip < metadata.mipLevels; ++mip) {
        const DirectX::Image* img = image.GetImage(mip, 0, 0);
        if (!img || !img->pixels) {
            std::fprintf(stderr, "[TEXTURE ERROR] Missing mip %zu in ScratchImage.\n", mip);
            outTexture.allocation.Reset();
            dx12.FreeBindlessSlot(slot);
            return false;
        }
        subresources.push_back(D3D12_SUBRESOURCE_DATA{
            .pData = img->pixels,
            .RowPitch = static_cast<LONG_PTR>(img->rowPitch),
            .SlicePitch = static_cast<LONG_PTR>(img->slicePitch),
        });
    }

    if (!dx12.GetGpuUploader().UploadTexture(
            outTexture.allocation->GetResource(),
            texDesc,
            subresources,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE)) {
        outTexture.allocation.Reset();
        dx12.FreeBindlessSlot(slot);
        return false;
    }

    outTexture.srvIndex = slot;

    const D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{
        .Format = metadata.format,
        .ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D,
        .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        .Texture2D = {
            .MostDetailedMip = 0,
            .MipLevels = static_cast<UINT>(metadata.mipLevels),
            .PlaneSlice = 0,
            .ResourceMinLODClamp = 0.0f,
        },
    };
    device->CreateShaderResourceView(
        outTexture.allocation->GetResource(),
        &srvDesc,
        dx12.GetBindlessCpuHandle(slot));

    return true;
}

uint32_t TextureManager::FinalizeLoadedImage(
    Dx12Context& dx12,
    DirectX::ScratchImage& scratchImage,
    DirectX::TexMetadata& metadata,
    TextureUsage usage,
    uint32_t fallbackIdx,
    const std::string& cacheLookupKey,
    const wchar_t* debugName) {

    if (metadata.dimension != DirectX::TEX_DIMENSION_TEXTURE2D || metadata.arraySize != 1 || metadata.IsCubemap()) {
        std::fprintf(stderr, "[TEXTURE WARN] Non-2D, array, or cubemap texture not supported yet; using fallback.\n");
        return fallbackIdx;
    }

    if (DirectX::IsTypeless(metadata.format)) {
        const DXGI_FORMAT untypedFormat = DirectX::MakeTypelessUNORM(metadata.format);
        if (DirectX::IsTypeless(untypedFormat) || !scratchImage.OverrideFormat(untypedFormat)) {
            std::fprintf(stderr, "[TEXTURE WARN] Typeless DDS format (%d) could not be resolved; using fallback.\n", static_cast<int>(metadata.format));
            return fallbackIdx;
        }
        metadata.format = untypedFormat;
    }

    DirectX::ScratchImage convertedImage;
    const DirectX::ScratchImage* activeImage = &scratchImage;

    // Normalize non-compressed, non-float, non-SNORM, non-RGBA8 WIC/DDS images (e.g., R8 grayscale or 16-bit) to RGBA8.
    if (!DirectX::IsCompressed(metadata.format) &&
        !IsFloatFormat(metadata.format) &&
        !IsSnormFormat(metadata.format) &&
        !IsStandard8BitRgbaOrBgra(metadata.format)) {
        const HRESULT convHr = DirectX::Convert(
            scratchImage.GetImages(),
            scratchImage.GetImageCount(),
            metadata,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DirectX::TEX_FILTER_DEFAULT,
            DirectX::TEX_THRESHOLD_DEFAULT,
            convertedImage);
        if (FAILED(convHr)) {
            std::fprintf(stderr, "[TEXTURE WARN] DirectX::Convert to RGBA8 failed (0x%08lX); using fallback.\n", static_cast<unsigned long>(convHr));
            return fallbackIdx;
        }
        scratchImage = std::move(convertedImage);
        metadata = scratchImage.GetMetadata();
    }

    const bool isSrgb = (usage == TextureUsage::Color);
    const DXGI_FORMAT desiredFormat = isSrgb
        ? DirectX::MakeSRGB(metadata.format)
        : DirectX::MakeLinear(metadata.format);
    if (desiredFormat != metadata.format) {
        if (scratchImage.OverrideFormat(desiredFormat)) {
            metadata.format = desiredFormat;
        }
    }

    DirectX::ScratchImage mipChain;
    if (!DirectX::IsCompressed(metadata.format) &&
        metadata.mipLevels == 1 &&
        (metadata.width > 1 || metadata.height > 1)) {
        const HRESULT mipHr = DirectX::GenerateMipMaps(
            activeImage->GetImages(),
            activeImage->GetImageCount(),
            metadata,
            DirectX::TEX_FILTER_DEFAULT,
            0,
            mipChain);
        if (SUCCEEDED(mipHr)) {
            activeImage = &mipChain;
            metadata = mipChain.GetMetadata();
        } else {
            std::fprintf(stderr, "[TEXTURE WARN] DirectX::GenerateMipMaps failed (0x%08lX); uploading base mip only.\n", static_cast<unsigned long>(mipHr));
        }
    }

    // Compress uncompressed 8-bit textures to modern BC7 (Color/LinearData) or BC5 (NormalMap).
    DirectX::ScratchImage compressedImage;
    if (!DirectX::IsCompressed(metadata.format) &&
        !IsFloatFormat(metadata.format) &&
        !IsSnormFormat(metadata.format) &&
        metadata.width >= 4 &&
        metadata.height >= 4 &&
        (metadata.width % 4) == 0 &&
        (metadata.height % 4) == 0) {
        DXGI_FORMAT targetBcFormat = DXGI_FORMAT_BC7_UNORM;
        DWORD compressFlags = DirectX::TEX_COMPRESS_PARALLEL;
        if (usage == TextureUsage::NormalMap) {
            targetBcFormat = DXGI_FORMAT_BC5_UNORM;
        } else if (usage == TextureUsage::Color) {
            targetBcFormat = DXGI_FORMAT_BC7_UNORM_SRGB;
            compressFlags |= DirectX::TEX_COMPRESS_BC7_QUICK;
        } else {
            targetBcFormat = DXGI_FORMAT_BC7_UNORM;
            compressFlags |= DirectX::TEX_COMPRESS_BC7_QUICK;
        }

        const HRESULT compHr = DirectX::Compress(
            activeImage->GetImages(),
            activeImage->GetImageCount(),
            metadata,
            targetBcFormat,
            static_cast<DirectX::TEX_COMPRESS_FLAGS>(compressFlags),
            DirectX::TEX_THRESHOLD_DEFAULT,
            compressedImage);
        if (SUCCEEDED(compHr)) {
            activeImage = &compressedImage;
            metadata = compressedImage.GetMetadata();
        } else {
            std::fprintf(
                stderr,
                "[TEXTURE WARN] DirectX::Compress to format %d failed (0x%08lX); uploading uncompressed.\n",
                static_cast<int>(targetBcFormat),
                static_cast<unsigned long>(compHr));
        }
    }

    GpuTexture tex{};
    if (!UploadScratchImage(dx12, *activeImage, metadata, debugName, tex)) {
        return fallbackIdx;
    }

    const uint32_t srvIndex = tex.srvIndex;
    m_sceneTextures.push_back(std::move(tex));
    if (IsSnormFormat(metadata.format)) {
        m_snormSlots.insert(srvIndex);
    }
    if (!cacheLookupKey.empty()) {
        m_cache.emplace(cacheLookupKey, srvIndex);
    }
    return srvIndex;
}

uint32_t TextureManager::LoadFromFile(
    Dx12Context& dx12,
    const std::filesystem::path& filePath,
    TextureUsage usage,
    uint32_t fallbackOverride) {
    const uint32_t defaultFallback = GetDefaultFallbackForUsage(*this, usage);
    const uint32_t fallbackIdx = (fallbackOverride != UINT32_MAX) ? fallbackOverride : defaultFallback;

    if (!m_initialized || filePath.empty()) {
        return fallbackIdx;
    }

    std::error_code ec;
    const std::filesystem::path canonical = std::filesystem::weakly_canonical(filePath, ec);
    const std::string keyBase = PathToUtf8(ec ? filePath : canonical);
    const std::string cacheKey = MakeCacheKey(keyBase, usage);
    if (const auto it = m_cache.find(cacheKey); it != m_cache.end()) {
        return it->second;
    }

    if (!std::filesystem::exists(filePath, ec)) {
        std::fprintf(stderr, "[TEXTURE WARN] Image file not found '%s'; using fallback.\n", filePath.string().c_str());
        return fallbackIdx;
    }

    DirectX::TexMetadata metadata{};
    DirectX::ScratchImage scratchImage;
    const HRESULT hr = LoadScratchFromFile(filePath, metadata, scratchImage);

    if (FAILED(hr)) {
        std::fprintf(
            stderr,
            "[TEXTURE WARN] Failed to load texture '%s' (0x%08lX); using fallback.\n",
            filePath.string().c_str(),
            static_cast<unsigned long>(hr));
        return fallbackIdx;
    }

    const std::wstring wName = filePath.filename().wstring();
    return FinalizeLoadedImage(
        dx12,
        scratchImage,
        metadata,
        usage,
        fallbackIdx,
        cacheKey,
        wName.empty() ? L"SceneTextureFile" : wName.c_str());
}

uint32_t TextureManager::LoadFromMemory(
    Dx12Context& dx12,
    std::span<const std::byte> bytes,
    std::string_view cacheKey,
    TextureUsage usage,
    uint32_t fallbackOverride) {
    const uint32_t defaultFallback = GetDefaultFallbackForUsage(*this, usage);
    const uint32_t fallbackIdx = (fallbackOverride != UINT32_MAX) ? fallbackOverride : defaultFallback;

    if (!m_initialized || bytes.empty()) {
        return fallbackIdx;
    }

    const std::string fullCacheKey = cacheKey.empty() ? std::string{} : MakeCacheKey(cacheKey, usage);
    if (!fullCacheKey.empty()) {
        if (const auto it = m_cache.find(fullCacheKey); it != m_cache.end()) {
            return it->second;
        }
    }

    DirectX::TexMetadata metadata{};
    DirectX::ScratchImage scratchImage;
    const HRESULT hr = LoadScratchFromMemory(bytes, metadata, scratchImage);

    if (FAILED(hr)) {
        const std::string_view keyForLog = cacheKey.empty() ? std::string_view("<unnamed>") : cacheKey;
        std::fprintf(
            stderr,
            "[TEXTURE WARN] Failed to load embedded texture '%.*s' (0x%08lX); using fallback.\n",
            static_cast<int>(keyForLog.size()),
            keyForLog.data(),
            static_cast<unsigned long>(hr));
        return fallbackIdx;
    }

    return FinalizeLoadedImage(
        dx12,
        scratchImage,
        metadata,
        usage,
        fallbackIdx,
        fullCacheKey,
        L"SceneTextureEmbedded");
}

bool TextureManager::LoadRgba8Mip0FromFile(
    const std::filesystem::path& filePath,
    DirectX::ScratchImage& outImage) {
    std::error_code ec;
    if (filePath.empty() || !std::filesystem::exists(filePath, ec)) {
        return false;
    }

    DirectX::TexMetadata metadata{};
    DirectX::ScratchImage scratchImage;
    if (FAILED(LoadScratchFromFile(filePath, metadata, scratchImage))) {
        return false;
    }
    return DecodeToRgba8Mip0(scratchImage, metadata, outImage);
}

bool TextureManager::LoadRgba8Mip0FromMemory(
    std::span<const std::byte> bytes,
    DirectX::ScratchImage& outImage) {
    if (bytes.empty()) {
        return false;
    }

    DirectX::TexMetadata metadata{};
    DirectX::ScratchImage scratchImage;
    if (FAILED(LoadScratchFromMemory(bytes, metadata, scratchImage))) {
        return false;
    }
    return DecodeToRgba8Mip0(scratchImage, metadata, outImage);
}

bool TextureManager::PrepareConvertedImage(
    DirectX::ScratchImage& rgba8Mip0Image,
    TextureUsage usage,
    bool compressToBc,
    bool hasAlpha,
    DirectX::ScratchImage& outPreparedImage) {
    DirectX::TexMetadata metadata = rgba8Mip0Image.GetMetadata();
    const bool isSrgb = (usage == TextureUsage::Color);
    const DXGI_FORMAT desiredFormat = isSrgb
        ? DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        : DXGI_FORMAT_R8G8B8A8_UNORM;
    if (metadata.format != desiredFormat && rgba8Mip0Image.OverrideFormat(desiredFormat)) {
        metadata.format = desiredFormat;
    }

    DirectX::ScratchImage mipChain;
    bool hasMipChain = false;
    if (metadata.mipLevels == 1 && (metadata.width > 1 || metadata.height > 1)) {
        const HRESULT mipHr = DirectX::GenerateMipMaps(
            rgba8Mip0Image.GetImages(),
            rgba8Mip0Image.GetImageCount(),
            metadata,
            DirectX::TEX_FILTER_BOX | DirectX::TEX_FILTER_FORCE_NON_WIC,
            0,
            mipChain);
        if (SUCCEEDED(mipHr)) {
            hasMipChain = true;
            metadata = mipChain.GetMetadata();
        }
    }

    const DirectX::ScratchImage* activeImage = hasMipChain ? &mipChain : &rgba8Mip0Image;

    if (compressToBc &&
        metadata.width >= 4 &&
        metadata.height >= 4 &&
        (metadata.width % 4 == 0) &&
        (metadata.height % 4 == 0)) {
        const DXGI_FORMAT bcFormat = isSrgb
            ? (hasAlpha ? DXGI_FORMAT_BC3_UNORM_SRGB : DXGI_FORMAT_BC1_UNORM_SRGB)
            : (hasAlpha ? DXGI_FORMAT_BC3_UNORM : DXGI_FORMAT_BC1_UNORM);
        if (FastCompressRgba8ToBc(*activeImage, bcFormat, outPreparedImage)) {
            return true;
        }
    }

    if (hasMipChain) {
        outPreparedImage = std::move(mipChain);
        return true;
    }

    outPreparedImage = std::move(rgba8Mip0Image);
    return true;
}

uint32_t TextureManager::RegisterPreparedImage(
    Dx12Context& dx12,
    const DirectX::ScratchImage& preparedImage,
    TextureUsage usage,
    std::string_view cacheKey,
    const wchar_t* debugName,
    uint32_t fallbackOverride) {
    const uint32_t defaultFallback = GetDefaultFallbackForUsage(*this, usage);
    const uint32_t fallbackIdx = (fallbackOverride != UINT32_MAX) ? fallbackOverride : defaultFallback;

    if (!m_initialized) {
        return fallbackIdx;
    }

    const std::string fullCacheKey = cacheKey.empty() ? std::string{} : MakeCacheKey(cacheKey, usage);
    if (!fullCacheKey.empty()) {
        if (const auto it = m_cache.find(fullCacheKey); it != m_cache.end()) {
            return it->second;
        }
    }

    GpuTexture tex{};
    if (!UploadScratchImage(dx12, preparedImage, preparedImage.GetMetadata(), debugName, tex)) {
        return fallbackIdx;
    }

    const uint32_t srvIndex = tex.srvIndex;
    m_sceneTextures.push_back(std::move(tex));
    if (!fullCacheKey.empty()) {
        m_cache.emplace(fullCacheKey, srvIndex);
    }
    return srvIndex;
}
