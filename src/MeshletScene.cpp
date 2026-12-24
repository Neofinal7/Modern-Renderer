#include "MeshletScene.hpp"

#include "DepthBuffer.hpp"
#include "Dx12Context.hpp"
#include "GpuUploader.hpp"
#include "HdrPipeline.hpp"
#include "SamplerManager.hpp"
#include "TextureManager.hpp"

#include <DirectXTex.h>
#include <d3dx12.h>
#include <fastgltf/core.hpp>
#include <fastgltf/dxmath_element_traits.hpp>
#include <fastgltf/tools.hpp>
#include <fastgltf/types.hpp>
#include <meshoptimizer.h>
#include <objbase.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <variant>

namespace {

std::filesystem::path GetExecutableDir() {
    std::wstring pathBuffer(MAX_PATH, L'\0');
    for (;;) {
        const DWORD length = GetModuleFileNameW(nullptr, pathBuffer.data(), static_cast<DWORD>(pathBuffer.size()));
        if (length == 0) {
            return {};
        }
        if (length < pathBuffer.size() - 1) {
            pathBuffer.resize(length);
            return std::filesystem::path(pathBuffer).parent_path();
        }
        pathBuffer.resize(pathBuffer.size() * 2);
    }
}

bool ReadShaderBytecode(const std::filesystem::path& filePath, std::vector<uint8_t>& outBytes) {
    std::ifstream file(filePath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::fprintf(stderr, "[DX12 ERROR] Failed to open shader binary: %s\n", filePath.string().c_str());
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size <= 0) {
        std::fprintf(stderr, "[DX12 ERROR] Shader binary is empty or unreadable: %s\n", filePath.string().c_str());
        return false;
    }
    outBytes.resize(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(outBytes.data()), size)) {
        std::fprintf(stderr, "[DX12 ERROR] Failed to read shader binary: %s\n", filePath.string().c_str());
        return false;
    }
    return true;
}

DirectX::XMFLOAT4 MakeOrthogonalFallbackTangent(const DirectX::XMFLOAT3& normal) noexcept {
    const DirectX::XMVECTOR n = DirectX::XMVector3Normalize(DirectX::XMLoadFloat3(&normal));
    const DirectX::XMVECTOR ref = (std::abs(normal.x) < 0.9f)
        ? DirectX::XMVectorSet(1.0f, 0.0f, 0.0f, 0.0f)
        : DirectX::XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f);
    DirectX::XMVECTOR t = DirectX::XMVector3Cross(ref, n);
    if (DirectX::XMVectorGetX(DirectX::XMVector3LengthSq(t)) <= 1e-12f) {
        t = DirectX::XMVectorSet(1.0f, 0.0f, 0.0f, 0.0f);
    } else {
        t = DirectX::XMVector3Normalize(t);
    }
    DirectX::XMFLOAT3 tf{};
    DirectX::XMStoreFloat3(&tf, t);
    return DirectX::XMFLOAT4{ tf.x, tf.y, tf.z, 1.0f };
}

DirectX::XMFLOAT4 OrthogonalizeTangent(
    const DirectX::XMFLOAT3& normal,
    const DirectX::XMVECTOR& rawTangent,
    float handedness) noexcept {
    const DirectX::XMVECTOR n = DirectX::XMVector3Normalize(DirectX::XMLoadFloat3(&normal));
    const DirectX::XMVECTOR projected = DirectX::XMVectorSubtract(
        rawTangent,
        DirectX::XMVectorScale(n, DirectX::XMVectorGetX(DirectX::XMVector3Dot(n, rawTangent))));
    if (DirectX::XMVectorGetX(DirectX::XMVector3LengthSq(projected)) <= 1e-12f) {
        return MakeOrthogonalFallbackTangent(normal);
    }
    const DirectX::XMVECTOR t = DirectX::XMVector3Normalize(projected);
    DirectX::XMFLOAT3 tf{};
    DirectX::XMStoreFloat3(&tf, t);
    return DirectX::XMFLOAT4{ tf.x, tf.y, tf.z, (handedness < 0.0f) ? -1.0f : 1.0f };
}

void GeneratePrimitiveTangents(
    const std::vector<DirectX::XMFLOAT3>& positions,
    const std::vector<DirectX::XMFLOAT3>& normals,
    const std::vector<DirectX::XMFLOAT2>& uv0,
    const std::vector<uint32_t>& indices,
    std::vector<DirectX::XMFLOAT4>& outTangents) {
    const size_t vertCount = positions.size();
    outTangents.resize(vertCount);
    std::vector<DirectX::XMFLOAT3> tan1(vertCount, DirectX::XMFLOAT3{ 0.0f, 0.0f, 0.0f });
    std::vector<DirectX::XMFLOAT3> tan2(vertCount, DirectX::XMFLOAT3{ 0.0f, 0.0f, 0.0f });

    const size_t triCount = indices.size() / 3;
    for (size_t t = 0; t < triCount; ++t) {
        const uint32_t i0 = indices[t * 3 + 0];
        const uint32_t i1 = indices[t * 3 + 1];
        const uint32_t i2 = indices[t * 3 + 2];

        const DirectX::XMFLOAT3& p0 = positions[i0];
        const DirectX::XMFLOAT3& p1 = positions[i1];
        const DirectX::XMFLOAT3& p2 = positions[i2];

        const float x1 = p1.x - p0.x;
        const float y1 = p1.y - p0.y;
        const float z1 = p1.z - p0.z;
        const float x2 = p2.x - p0.x;
        const float y2 = p2.y - p0.y;
        const float z2 = p2.z - p0.z;

        const float s1 = uv0[i1].x - uv0[i0].x;
        const float t1 = uv0[i1].y - uv0[i0].y;
        const float s2 = uv0[i2].x - uv0[i0].x;
        const float t2 = uv0[i2].y - uv0[i0].y;

        const float denom = s1 * t2 - s2 * t1;
        if (std::abs(denom) <= 1e-12f) {
            continue;
        }
        const float r = 1.0f / denom;
        const DirectX::XMFLOAT3 sdir{
            (t2 * x1 - t1 * x2) * r,
            (t2 * y1 - t1 * y2) * r,
            (t2 * z1 - t1 * z2) * r,
        };
        const DirectX::XMFLOAT3 tdir{
            (s1 * x2 - s2 * x1) * r,
            (s1 * y2 - s2 * y1) * r,
            (s1 * z2 - s2 * z1) * r,
        };

        for (uint32_t vi : { i0, i1, i2 }) {
            tan1[vi].x += sdir.x;
            tan1[vi].y += sdir.y;
            tan1[vi].z += sdir.z;
            tan2[vi].x += tdir.x;
            tan2[vi].y += tdir.y;
            tan2[vi].z += tdir.z;
        }
    }

    for (size_t i = 0; i < vertCount; ++i) {
        const DirectX::XMVECTOR n = DirectX::XMLoadFloat3(&normals[i]);
        const DirectX::XMVECTOR t = DirectX::XMLoadFloat3(&tan1[i]);
        const DirectX::XMVECTOR b = DirectX::XMLoadFloat3(&tan2[i]);
        const float detSign = DirectX::XMVectorGetX(DirectX::XMVector3Dot(DirectX::XMVector3Cross(n, t), b));
        outTangents[i] = OrthogonalizeTangent(normals[i], t, (detSign < 0.0f) ? -1.0f : 1.0f);
    }
}

MaterialData MakeDefaultMaterial(const TextureManager& texMgr, const SamplerManager& samplerMgr) noexcept {
    const uint32_t defaultSampler = samplerMgr.GetDefaultAnisoWrapIndex();
    return MaterialData{
        .baseColorFactor = DirectX::XMFLOAT4{ 1.0f, 1.0f, 1.0f, 1.0f },
        .specularColorAndFactor = DirectX::XMFLOAT4{ 1.0f, 1.0f, 1.0f, 1.0f },
        .emissiveFactor = DirectX::XMFLOAT3{ 0.0f, 0.0f, 0.0f },
        .alphaCutoff = 0.0f,
        .normalScale = 1.0f,
        .metallicFactor = 0.0f,
        .roughnessFactor = 0.5f,
        .dielectricBaseF0 = 0.04f,
        .albedoTexIdx = texMgr.GetDefaultWhiteSrgbIndex(),
        .albedoSamplerIdx = defaultSampler,
        .normalTexIdx = texMgr.GetDefaultFlatNormalIndex(),
        .normalSamplerIdx = defaultSampler,
        .roughnessMetalTexIdx = texMgr.GetDefaultWhiteLinearIndex(),
        .roughnessMetalSamplerIdx = defaultSampler,
        .emissiveTexIdx = texMgr.GetDefaultBlackSrgbIndex(),
        .emissiveSamplerIdx = defaultSampler,
        .specularTexIdx = texMgr.GetDefaultWhiteLinearIndex(),
        .specularSamplerIdx = defaultSampler,
        .specularColorTexIdx = texMgr.GetDefaultWhiteSrgbIndex(),
        .specularColorSamplerIdx = defaultSampler,
        .flags = kMaterialFlagNone,
        .pad = {},
    };
}

uint32_t ResolveGltfSampler(
    Dx12Context& dx12,
    const fastgltf::Asset& asset,
    size_t textureIndex) {
    SamplerManager& samplerMgr = dx12.GetSamplerManager();
    if (textureIndex >= asset.textures.size()) {
        return samplerMgr.GetDefaultAnisoWrapIndex();
    }
    const fastgltf::Texture& tex = asset.textures[textureIndex];
    if (!tex.samplerIndex.has_value() || *tex.samplerIndex >= asset.samplers.size()) {
        return samplerMgr.GetDefaultAnisoWrapIndex();
    }
    return samplerMgr.GetOrCreateGltfSampler(asset.samplers[*tex.samplerIndex]);
}

std::span<const std::byte> GetBufferSpan(const fastgltf::DataSource& source) noexcept {
    return std::visit(
        [](const auto& arg) -> std::span<const std::byte> {
            using T = std::decay_t<decltype(arg)>;
            if constexpr (std::is_same_v<T, fastgltf::sources::Array>) {
                return std::span<const std::byte>(arg.bytes.data(), arg.bytes.size_bytes());
            } else if constexpr (std::is_same_v<T, fastgltf::sources::Vector>) {
                return std::span<const std::byte>(arg.bytes.data(), arg.bytes.size());
            } else if constexpr (std::is_same_v<T, fastgltf::sources::ByteView>) {
                return arg.bytes;
            } else {
                return {};
            }
        },
        source);
}

uint32_t ResolveGltfTexture(
    Dx12Context& dx12,
    const fastgltf::Asset& asset,
    const std::filesystem::path& sceneDir,
    std::string_view sceneKey,
    size_t textureIndex,
    TextureUsage usage,
    uint32_t fallbackIdx) {
    TextureManager& texMgr = dx12.GetTextureManager();

    if (textureIndex >= asset.textures.size()) {
        return fallbackIdx;
    }

    const fastgltf::Texture& tex = asset.textures[textureIndex];
    const std::optional<size_t> imgOpt = tex.ddsImageIndex.has_value() ? tex.ddsImageIndex : tex.imageIndex;
    if (!imgOpt.has_value() || *imgOpt >= asset.images.size()) {
        return fallbackIdx;
    }

    const size_t imageIndex = *imgOpt;
    const fastgltf::Image& image = asset.images[imageIndex];
    std::string memCacheKey(sceneKey);
    memCacheKey.append("#img_");
    memCacheKey.append(std::to_string(imageIndex));

    return std::visit(
        [&](const auto& src) -> uint32_t {
            using T = std::decay_t<decltype(src)>;
            if constexpr (std::is_same_v<T, fastgltf::sources::URI>) {
                if (!src.uri->valid() || !src.uri->isLocalPath()) {
                    return fallbackIdx;
                }
                const std::filesystem::path resolved = sceneDir / src.uri->fspath();
                return texMgr.LoadFromFile(dx12, resolved, usage, fallbackIdx);
            } else if constexpr (std::is_same_v<T, fastgltf::sources::BufferView>) {
                if (src.bufferViewIndex >= asset.bufferViews.size()) {
                    return fallbackIdx;
                }
                const fastgltf::BufferView& bv = asset.bufferViews[src.bufferViewIndex];
                if (bv.bufferIndex >= asset.buffers.size()) {
                    return fallbackIdx;
                }
                const std::span<const std::byte> bufferBytes = GetBufferSpan(asset.buffers[bv.bufferIndex].data);
                if (bv.byteOffset > bufferBytes.size() || bv.byteLength > (bufferBytes.size() - bv.byteOffset)) {
                    return fallbackIdx;
                }
                return texMgr.LoadFromMemory(
                    dx12,
                    bufferBytes.subspan(bv.byteOffset, bv.byteLength),
                    memCacheKey,
                    usage,
                    fallbackIdx);
            } else if constexpr (std::is_same_v<T, fastgltf::sources::Array>) {
                return texMgr.LoadFromMemory(
                    dx12,
                    std::span<const std::byte>(src.bytes.data(), src.bytes.size_bytes()),
                    memCacheKey,
                    usage,
                    fallbackIdx);
            } else if constexpr (std::is_same_v<T, fastgltf::sources::Vector>) {
                return texMgr.LoadFromMemory(
                    dx12,
                    std::span<const std::byte>(src.bytes.data(), src.bytes.size()),
                    memCacheKey,
                    usage,
                    fallbackIdx);
            } else if constexpr (std::is_same_v<T, fastgltf::sources::ByteView>) {
                return texMgr.LoadFromMemory(dx12, src.bytes, memCacheKey, usage, fallbackIdx);
            } else {
                return fallbackIdx;
            }
        },
        image.data);
}

void ApplyGltfTextureInfo(
    Dx12Context& dx12,
    const fastgltf::Asset& asset,
    const std::filesystem::path& sceneDir,
    std::string_view sceneKey,
    const fastgltf::TextureInfo& texInfo,
    TextureUsage usage,
    uint32_t fallbackIdx,
    uint32_t hasMapFlag,
    uint32_t uv1Flag,
    uint32_t& outTexIdx,
    uint32_t& outSamplerIdx,
    uint32_t& inOutFlags) {
    outTexIdx = ResolveGltfTexture(
        dx12, asset, sceneDir, sceneKey, texInfo.textureIndex, usage, fallbackIdx);
    outSamplerIdx = ResolveGltfSampler(dx12, asset, texInfo.textureIndex);
    if (outTexIdx != fallbackIdx) {
        inOutFlags |= hasMapFlag;
    }
    if (texInfo.texCoordIndex == 1u) {
        inOutFlags |= uv1Flag;
    }
}

struct ConvertedMaterialSample {
    DirectX::XMFLOAT3 baseColor;
    float metallic;
    float roughness;
    DirectX::XMFLOAT3 specularColor;
    float specularWeight;
};

ConvertedMaterialSample ConvertSpecGlossSample(
    const DirectX::XMFLOAT3& diffRgb,
    const DirectX::XMFLOAT3& specRgb,
    float glossiness) noexcept {
    constexpr float kDielectricF0 = 0.04f;
    const float roughness = std::clamp(1.0f - glossiness, 0.0f, 1.0f);
    const float sr = std::max(0.0f, specRgb.x);
    const float sg = std::max(0.0f, specRgb.y);
    const float sb = std::max(0.0f, specRgb.z);
    const float sMax = std::max({ sr, sg, sb });

    if (sMax <= kDielectricF0) {
        const float specWeight = std::clamp(sMax / kDielectricF0, 0.0f, 1.0f);
        const DirectX::XMFLOAT3 specColor = (sMax > 1e-6f)
            ? DirectX::XMFLOAT3{ sr / sMax, sg / sMax, sb / sMax }
            : DirectX::XMFLOAT3{ 1.0f, 1.0f, 1.0f };
        return ConvertedMaterialSample{
            .baseColor = DirectX::XMFLOAT3{
                std::clamp(diffRgb.x, 0.0f, 1.0f),
                std::clamp(diffRgb.y, 0.0f, 1.0f),
                std::clamp(diffRgb.z, 0.0f, 1.0f),
            },
            .metallic = 0.0f,
            .roughness = roughness,
            .specularColor = specColor,
            .specularWeight = specWeight,
        };
    }

    const float dr = std::max(0.0f, diffRgb.x);
    const float dg = std::max(0.0f, diffRgb.y);
    const float db = std::max(0.0f, diffRgb.z);
    const float d = std::sqrt(0.299f * dr * dr + 0.587f * dg * dg + 0.114f * db * db);
    const float s = std::sqrt(0.299f * sr * sr + 0.587f * sg * sg + 0.114f * sb * sb);

    if (d < 1e-6f) {
        return ConvertedMaterialSample{
            .baseColor = DirectX::XMFLOAT3{
                std::clamp(sr, 0.0f, 1.0f),
                std::clamp(sg, 0.0f, 1.0f),
                std::clamp(sb, 0.0f, 1.0f),
            },
            .metallic = 1.0f,
            .roughness = roughness,
            .specularColor = DirectX::XMFLOAT3{ 1.0f, 1.0f, 1.0f },
            .specularWeight = 1.0f,
        };
    }

    if (s <= kDielectricF0) {
        return ConvertedMaterialSample{
            .baseColor = DirectX::XMFLOAT3{
                std::clamp(dr, 0.0f, 1.0f),
                std::clamp(dg, 0.0f, 1.0f),
                std::clamp(db, 0.0f, 1.0f),
            },
            .metallic = 0.0f,
            .roughness = roughness,
            .specularColor = DirectX::XMFLOAT3{
                std::clamp(sr / kDielectricF0, 0.0f, 1.0f),
                std::clamp(sg / kDielectricF0, 0.0f, 1.0f),
                std::clamp(sb / kDielectricF0, 0.0f, 1.0f),
            },
            .specularWeight = 1.0f,
        };
    }

    const float oneMinusSpec = 1.0f - std::min(sMax, 1.0f);
    const float a = kDielectricF0;
    const float b = d * (oneMinusSpec / (1.0f - kDielectricF0)) + s - 2.0f * kDielectricF0;
    const float c = kDielectricF0 - s;
    const float disc = std::max(0.0f, b * b - 4.0f * a * c);
    const float metallic = std::clamp((-b + std::sqrt(disc)) / (2.0f * a), 0.0f, 1.0f);

    DirectX::XMFLOAT3 baseColor{};
    if (metallic >= 1.0f - 1e-5f) {
        baseColor = DirectX::XMFLOAT3{ sr, sg, sb };
    } else if (metallic <= 1e-5f) {
        const float scale = oneMinusSpec / (1.0f - kDielectricF0);
        baseColor = DirectX::XMFLOAT3{ dr * scale, dg * scale, db * scale };
    } else {
        const float scaleD = oneMinusSpec / ((1.0f - kDielectricF0) * (1.0f - metallic));
        const float invM = 1.0f / metallic;
        const float bdr = dr * scaleD;
        const float bdg = dg * scaleD;
        const float bdb = db * scaleD;
        const float bsr = (sr - kDielectricF0 * (1.0f - metallic)) * invM;
        const float bsg = (sg - kDielectricF0 * (1.0f - metallic)) * invM;
        const float bsb = (sb - kDielectricF0 * (1.0f - metallic)) * invM;
        const float t = metallic * metallic;
        baseColor = DirectX::XMFLOAT3{
            bdr + (bsr - bdr) * t,
            bdg + (bsg - bdg) * t,
            bdb + (bsb - bdb) * t,
        };
    }

    baseColor.x = std::clamp(baseColor.x, 0.0f, 1.0f);
    baseColor.y = std::clamp(baseColor.y, 0.0f, 1.0f);
    baseColor.z = std::clamp(baseColor.z, 0.0f, 1.0f);

    return ConvertedMaterialSample{
        .baseColor = baseColor,
        .metallic = metallic,
        .roughness = roughness,
        .specularColor = DirectX::XMFLOAT3{ 1.0f, 1.0f, 1.0f },
        .specularWeight = 1.0f,
    };
}

const std::array<float, 256>& GetSrgbToLinearTable() noexcept {
    static const std::array<float, 256> kTable = []() {
        std::array<float, 256> t{};
        for (size_t i = 0; i < 256; ++i) {
            const float c = static_cast<float>(i) / 255.0f;
            t[i] = (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
        }
        return t;
    }();
    return kTable;
}

const std::array<uint8_t, 4096>& GetLinearToSrgbTable() noexcept {
    static const std::array<uint8_t, 4096> kTable = []() {
        std::array<uint8_t, 4096> t{};
        for (size_t i = 0; i < 4096; ++i) {
            const float c = static_cast<float>(i) / 4095.0f;
            const float s = (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
            t[i] = static_cast<uint8_t>(std::clamp(s * 255.0f + 0.5f, 0.0f, 255.0f));
        }
        return t;
    }();
    return kTable;
}

uint8_t LinearToSrgbByte(float v) noexcept {
    const float c = std::clamp(v, 0.0f, 1.0f);
    if (c <= 0.0031308f) {
        return static_cast<uint8_t>(c * (12.92f * 255.0f) + 0.5f);
    }
    const auto& table = GetLinearToSrgbTable();
    const size_t idx = static_cast<size_t>(c * 4095.0f + 0.5f);
    return table[std::min<size_t>(idx, 4095)];
}

uint8_t LinearToUnormByte(float v) noexcept {
    return static_cast<uint8_t>(std::clamp(v * 255.0f + 0.5f, 0.0f, 255.0f));
}

std::optional<size_t> GetGltfImageIndexForCpuDecode(const fastgltf::Asset& asset, size_t textureIndex) noexcept {
    if (textureIndex >= asset.textures.size()) {
        return std::nullopt;
    }
    const fastgltf::Texture& tex = asset.textures[textureIndex];
    // Prefer lossless/WIC source (imageIndex) over block-compressed DDS when CPU-decoding for conversion.
    const std::optional<size_t> imgOpt = tex.imageIndex.has_value() ? tex.imageIndex : tex.ddsImageIndex;
    if (!imgOpt.has_value() || *imgOpt >= asset.images.size()) {
        return std::nullopt;
    }
    return imgOpt;
}

bool DecodeGltfImageToRgba8Mip0(
    const fastgltf::Asset& asset,
    const std::filesystem::path& sceneDir,
    size_t imageIndex,
    DirectX::ScratchImage& outDecoded) {
    if (imageIndex >= asset.images.size()) {
        return false;
    }
    const fastgltf::Image& image = asset.images[imageIndex];
    return std::visit(
        [&](const auto& src) -> bool {
            using T = std::decay_t<decltype(src)>;
            if constexpr (std::is_same_v<T, fastgltf::sources::URI>) {
                if (!src.uri->valid() || !src.uri->isLocalPath()) {
                    return false;
                }
                return TextureManager::LoadRgba8Mip0FromFile(sceneDir / src.uri->fspath(), outDecoded);
            } else if constexpr (std::is_same_v<T, fastgltf::sources::BufferView>) {
                if (src.bufferViewIndex >= asset.bufferViews.size()) {
                    return false;
                }
                const fastgltf::BufferView& bv = asset.bufferViews[src.bufferViewIndex];
                if (bv.bufferIndex >= asset.buffers.size()) {
                    return false;
                }
                const std::span<const std::byte> bufferBytes = GetBufferSpan(asset.buffers[bv.bufferIndex].data);
                if (bv.byteOffset > bufferBytes.size() || bv.byteLength > (bufferBytes.size() - bv.byteOffset)) {
                    return false;
                }
                return TextureManager::LoadRgba8Mip0FromMemory(
                    bufferBytes.subspan(bv.byteOffset, bv.byteLength), outDecoded);
            } else if constexpr (std::is_same_v<T, fastgltf::sources::Array>) {
                return TextureManager::LoadRgba8Mip0FromMemory(
                    std::span<const std::byte>(src.bytes.data(), src.bytes.size_bytes()), outDecoded);
            } else if constexpr (std::is_same_v<T, fastgltf::sources::Vector>) {
                return TextureManager::LoadRgba8Mip0FromMemory(
                    std::span<const std::byte>(src.bytes.data(), src.bytes.size()), outDecoded);
            } else if constexpr (std::is_same_v<T, fastgltf::sources::ByteView>) {
                return TextureManager::LoadRgba8Mip0FromMemory(src.bytes, outDecoded);
            } else {
                return false;
            }
        },
        image.data);
}

struct SpecGlossConversionCacheEntry {
    uint32_t albedoTexIdx = UINT32_MAX;
    uint32_t roughMetalTexIdx = UINT32_MAX;
    uint32_t specularTexIdx = UINT32_MAX;
    bool reusedOriginalAlbedo = false;
};

struct SpecGlossJob {
    std::string cacheKey;
    size_t diffImgIdx = SIZE_MAX;
    size_t sgImgIdx = SIZE_MAX;
    std::optional<size_t> diffTexIdx;
    DirectX::XMFLOAT4 diffFactor{ 1.0f, 1.0f, 1.0f, 1.0f };
    DirectX::XMFLOAT3 specFactor{ 1.0f, 1.0f, 1.0f };
    float glossFactor = 1.0f;
};

struct SpecGlossPreparedImages {
    DirectX::ScratchImage baseColorPrepared;
    DirectX::ScratchImage roughMetalPrepared;
    DirectX::ScratchImage specularPrepared;
    bool allMetallicZero = true;
    bool ok = false;
};

std::string MakeSpecGlossConversionKey(
    size_t diffImgIdx,
    size_t sgImgIdx,
    const fastgltf::MaterialSpecularGlossiness& sg) {
    char buf[256];
    std::snprintf(
        buf,
        sizeof(buf),
        "sg:%zu:%zu:%.5f,%.5f,%.5f,%.5f:%.5f,%.5f,%.5f:%.5f",
        diffImgIdx,
        sgImgIdx,
        sg.diffuseFactor[0],
        sg.diffuseFactor[1],
        sg.diffuseFactor[2],
        sg.diffuseFactor[3],
        sg.specularFactor[0],
        sg.specularFactor[1],
        sg.specularFactor[2],
        sg.glossinessFactor);
    return std::string(buf);
}

void RunParallel(size_t itemCount, const std::function<void(size_t)>& fn) {
    if (itemCount == 0) {
        return;
    }
    const uint32_t hw = std::thread::hardware_concurrency();
    const size_t threadCount = std::min(itemCount, static_cast<size_t>(std::clamp(hw == 0 ? 4u : hw, 2u, 12u)));
    if (threadCount <= 1) {
        for (size_t i = 0; i < itemCount; ++i) {
            fn(i);
        }
        return;
    }

    std::atomic<size_t> nextIndex{ 0 };
    std::vector<std::thread> workers;
    workers.reserve(threadCount);
    for (size_t t = 0; t < threadCount; ++t) {
        workers.emplace_back([&]() {
            const HRESULT comHr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
            const bool comInit = (comHr == S_OK || comHr == S_FALSE);
            for (;;) {
                const size_t idx = nextIndex.fetch_add(1, std::memory_order_relaxed);
                if (idx >= itemCount) {
                    break;
                }
                fn(idx);
            }
            if (comInit) {
                CoUninitialize();
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }
}

SpecGlossPreparedImages BuildSpecGlossConvertedImages(
    const SpecGlossJob& job,
    const DirectX::ScratchImage* diffScratch,
    const DirectX::ScratchImage* sgScratch) {
    SpecGlossPreparedImages out{};
    const DirectX::Image* diffImg = diffScratch ? diffScratch->GetImage(0, 0, 0) : nullptr;
    const DirectX::Image* sgImg = sgScratch ? sgScratch->GetImage(0, 0, 0) : nullptr;
    if (!diffImg && !sgImg) {
        return out;
    }

    const size_t outWidth = std::max(diffImg ? diffImg->width : 1, sgImg ? sgImg->width : 1);
    const size_t outHeight = std::max(diffImg ? diffImg->height : 1, sgImg ? sgImg->height : 1);

    DirectX::ScratchImage baseColorScratch;
    DirectX::ScratchImage roughMetalScratch;
    DirectX::ScratchImage specularScratch;
    if (FAILED(baseColorScratch.Initialize2D(DXGI_FORMAT_R8G8B8A8_UNORM, outWidth, outHeight, 1, 1)) ||
        FAILED(roughMetalScratch.Initialize2D(DXGI_FORMAT_R8G8B8A8_UNORM, outWidth, outHeight, 1, 1)) ||
        FAILED(specularScratch.Initialize2D(DXGI_FORMAT_R8G8B8A8_UNORM, outWidth, outHeight, 1, 1))) {
        return out;
    }

    const DirectX::Image* dstBase = baseColorScratch.GetImage(0, 0, 0);
    const DirectX::Image* dstRm = roughMetalScratch.GetImage(0, 0, 0);
    const DirectX::Image* dstSpec = specularScratch.GetImage(0, 0, 0);
    const auto& srgbLut = GetSrgbToLinearTable();

    const bool sameDiffDims = diffImg && diffImg->width == outWidth && diffImg->height == outHeight;
    const bool sameSgDims = sgImg && sgImg->width == outWidth && sgImg->height == outHeight;

    bool allMetallicZero = true;
    bool baseHasAlpha = false;
    bool specHasWeightAlpha = false;

    for (size_t y = 0; y < outHeight; ++y) {
        const size_t diffY = diffImg ? (sameDiffDims ? y : (y * diffImg->height) / outHeight) : 0;
        const size_t sgY = sgImg ? (sameSgDims ? y : (y * sgImg->height) / outHeight) : 0;
        const uint8_t* diffRow = diffImg ? (diffImg->pixels + diffY * diffImg->rowPitch) : nullptr;
        const uint8_t* sgRow = sgImg ? (sgImg->pixels + sgY * sgImg->rowPitch) : nullptr;

        uint8_t* outBaseRow = dstBase->pixels + y * dstBase->rowPitch;
        uint8_t* outRmRow = dstRm->pixels + y * dstRm->rowPitch;
        uint8_t* outSpecRow = dstSpec->pixels + y * dstSpec->rowPitch;

        for (size_t x = 0; x < outWidth; ++x) {
            DirectX::XMFLOAT3 diffRgb{ job.diffFactor.x, job.diffFactor.y, job.diffFactor.z };
            float alpha = job.diffFactor.w;
            if (diffRow) {
                const size_t dx = sameDiffDims ? x : (x * diffImg->width) / outWidth;
                const uint8_t* p = diffRow + dx * 4;
                diffRgb.x *= srgbLut[p[0]];
                diffRgb.y *= srgbLut[p[1]];
                diffRgb.z *= srgbLut[p[2]];
                alpha *= static_cast<float>(p[3]) * (1.0f / 255.0f);
            }

            DirectX::XMFLOAT3 sgRgb{ job.specFactor.x, job.specFactor.y, job.specFactor.z };
            float gloss = job.glossFactor;
            if (sgRow) {
                const size_t sx = sameSgDims ? x : (x * sgImg->width) / outWidth;
                const uint8_t* p = sgRow + sx * 4;
                sgRgb.x *= srgbLut[p[0]];
                sgRgb.y *= srgbLut[p[1]];
                sgRgb.z *= srgbLut[p[2]];
                gloss *= static_cast<float>(p[3]) * (1.0f / 255.0f);
            }

            const ConvertedMaterialSample sample = ConvertSpecGlossSample(diffRgb, sgRgb, gloss);
            if (sample.metallic > 1e-4f) {
                allMetallicZero = false;
            }

            const uint8_t aByte = LinearToUnormByte(alpha);
            if (aByte < 255) {
                baseHasAlpha = true;
            }
            outBaseRow[x * 4 + 0] = LinearToSrgbByte(sample.baseColor.x);
            outBaseRow[x * 4 + 1] = LinearToSrgbByte(sample.baseColor.y);
            outBaseRow[x * 4 + 2] = LinearToSrgbByte(sample.baseColor.z);
            outBaseRow[x * 4 + 3] = aByte;

            outRmRow[x * 4 + 0] = 0;
            outRmRow[x * 4 + 1] = LinearToUnormByte(sample.roughness);
            outRmRow[x * 4 + 2] = LinearToUnormByte(sample.metallic);
            outRmRow[x * 4 + 3] = 255;

            const uint8_t wByte = LinearToUnormByte(sample.specularWeight);
            if (wByte < 255) {
                specHasWeightAlpha = true;
            }
            outSpecRow[x * 4 + 0] = LinearToSrgbByte(sample.specularColor.x);
            outSpecRow[x * 4 + 1] = LinearToSrgbByte(sample.specularColor.y);
            outSpecRow[x * 4 + 2] = LinearToSrgbByte(sample.specularColor.z);
            outSpecRow[x * 4 + 3] = wByte;
        }
    }

    const bool needConvertedBase = !(allMetallicZero && job.diffTexIdx.has_value());
    if (needConvertedBase) {
        if (!TextureManager::PrepareConvertedImage(
                baseColorScratch, TextureUsage::Color, true, baseHasAlpha, out.baseColorPrepared)) {
            return out;
        }
    }
    if (!TextureManager::PrepareConvertedImage(
            roughMetalScratch, TextureUsage::LinearData, true, false, out.roughMetalPrepared) ||
        !TextureManager::PrepareConvertedImage(
            specularScratch, TextureUsage::Color, true, specHasWeightAlpha, out.specularPrepared)) {
        return out;
    }

    out.allMetallicZero = allMetallicZero;
    out.ok = true;
    return out;
}

void PreconvertSpecGlossTextures(
    Dx12Context& dx12,
    const fastgltf::Asset& asset,
    const std::filesystem::path& sceneDir,
    std::string_view sceneKey,
    std::unordered_map<std::string, SpecGlossConversionCacheEntry>& outCache) {
    static_cast<void>(GetSrgbToLinearTable());
    static_cast<void>(GetLinearToSrgbTable());

    std::vector<SpecGlossJob> jobs;
    std::unordered_map<std::string, size_t> seenJobKeys;
    std::vector<uint32_t> imgRefCounts(asset.images.size(), 0);

    for (const fastgltf::Material& gltfMat : asset.materials) {
        if (!gltfMat.specularGlossiness.has_value()) {
            continue;
        }
        const auto& sg = *gltfMat.specularGlossiness;
        const float specMax = std::max({ sg.specularFactor[0], sg.specularFactor[1], sg.specularFactor[2] });
        if (!sg.specularGlossinessTexture.has_value() && (specMax <= 0.04f || !sg.diffuseTexture.has_value())) {
            continue;
        }

        const size_t diffImgIdx = sg.diffuseTexture.has_value()
            ? GetGltfImageIndexForCpuDecode(asset, sg.diffuseTexture->textureIndex).value_or(SIZE_MAX)
            : SIZE_MAX;
        const size_t sgImgIdx = sg.specularGlossinessTexture.has_value()
            ? GetGltfImageIndexForCpuDecode(asset, sg.specularGlossinessTexture->textureIndex).value_or(SIZE_MAX)
            : SIZE_MAX;
        if (diffImgIdx == SIZE_MAX && sgImgIdx == SIZE_MAX) {
            continue;
        }

        const std::string key = MakeSpecGlossConversionKey(diffImgIdx, sgImgIdx, sg);
        if (seenJobKeys.contains(key)) {
            continue;
        }
        seenJobKeys.emplace(key, jobs.size());
        if (diffImgIdx != SIZE_MAX) {
            ++imgRefCounts[diffImgIdx];
        }
        if (sgImgIdx != SIZE_MAX) {
            ++imgRefCounts[sgImgIdx];
        }

        jobs.push_back(SpecGlossJob{
            .cacheKey = key,
            .diffImgIdx = diffImgIdx,
            .sgImgIdx = sgImgIdx,
            .diffTexIdx = sg.diffuseTexture.has_value()
                ? std::optional<size_t>(sg.diffuseTexture->textureIndex)
                : std::nullopt,
            .diffFactor = DirectX::XMFLOAT4{ sg.diffuseFactor[0], sg.diffuseFactor[1], sg.diffuseFactor[2], sg.diffuseFactor[3] },
            .specFactor = DirectX::XMFLOAT3{ sg.specularFactor[0], sg.specularFactor[1], sg.specularFactor[2] },
            .glossFactor = sg.glossinessFactor,
        });
    }

    if (jobs.empty()) {
        return;
    }

    std::unordered_map<size_t, DirectX::ScratchImage> decodedImages;
    TextureManager& texMgr = dx12.GetTextureManager();
    constexpr size_t kBatchSize = 8;

    for (size_t batchStart = 0; batchStart < jobs.size(); batchStart += kBatchSize) {
        const size_t batchEnd = std::min(batchStart + kBatchSize, jobs.size());

        std::vector<size_t> imgsToDecode;
        for (size_t j = batchStart; j < batchEnd; ++j) {
            const auto& job = jobs[j];
            if (job.diffImgIdx != SIZE_MAX && !decodedImages.contains(job.diffImgIdx)) {
                imgsToDecode.push_back(job.diffImgIdx);
            }
            if (job.sgImgIdx != SIZE_MAX && !decodedImages.contains(job.sgImgIdx)) {
                imgsToDecode.push_back(job.sgImgIdx);
            }
        }
        std::sort(imgsToDecode.begin(), imgsToDecode.end());
        imgsToDecode.erase(std::unique(imgsToDecode.begin(), imgsToDecode.end()), imgsToDecode.end());

        std::vector<DirectX::ScratchImage> newlyDecoded(imgsToDecode.size());
        std::vector<bool> decodeOk(imgsToDecode.size(), false);
        RunParallel(imgsToDecode.size(), [&](size_t idx) {
            decodeOk[idx] = DecodeGltfImageToRgba8Mip0(asset, sceneDir, imgsToDecode[idx], newlyDecoded[idx]);
        });
        for (size_t i = 0; i < imgsToDecode.size(); ++i) {
            if (decodeOk[i]) {
                decodedImages.emplace(imgsToDecode[i], std::move(newlyDecoded[i]));
            }
        }

        const size_t batchCount = batchEnd - batchStart;
        std::vector<SpecGlossPreparedImages> prepared(batchCount);
        RunParallel(batchCount, [&](size_t localIdx) {
            const SpecGlossJob& job = jobs[batchStart + localIdx];
            const auto diffIt = (job.diffImgIdx != SIZE_MAX) ? decodedImages.find(job.diffImgIdx) : decodedImages.end();
            const auto sgIt = (job.sgImgIdx != SIZE_MAX) ? decodedImages.find(job.sgImgIdx) : decodedImages.end();
            const DirectX::ScratchImage* diffPtr = (diffIt != decodedImages.end()) ? &diffIt->second : nullptr;
            const DirectX::ScratchImage* sgPtr = (sgIt != decodedImages.end()) ? &sgIt->second : nullptr;
            prepared[localIdx] = BuildSpecGlossConvertedImages(job, diffPtr, sgPtr);
        });

        for (size_t localIdx = 0; localIdx < batchCount; ++localIdx) {
            const SpecGlossJob& job = jobs[batchStart + localIdx];
            const SpecGlossPreparedImages& prep = prepared[localIdx];
            if (prep.ok) {
                SpecGlossConversionCacheEntry entry{};
                if (prep.allMetallicZero && job.diffTexIdx.has_value()) {
                    entry.reusedOriginalAlbedo = true;
                    entry.albedoTexIdx = ResolveGltfTexture(
                        dx12,
                        asset,
                        sceneDir,
                        sceneKey,
                        *job.diffTexIdx,
                        TextureUsage::Color,
                        texMgr.GetDefaultWhiteSrgbIndex());
                } else if (prep.baseColorPrepared.GetImageCount() > 0) {
                    entry.reusedOriginalAlbedo = false;
                    const std::string baseKey = std::string(sceneKey) + "#" + job.cacheKey + "#bc";
                    entry.albedoTexIdx = texMgr.RegisterPreparedImage(
                        dx12,
                        prep.baseColorPrepared,
                        TextureUsage::Color,
                        baseKey,
                        L"SpecGlossConvertedBaseColor",
                        texMgr.GetDefaultWhiteSrgbIndex());
                }

                const std::string rmKey = std::string(sceneKey) + "#" + job.cacheKey + "#rm";
                entry.roughMetalTexIdx = texMgr.RegisterPreparedImage(
                    dx12,
                    prep.roughMetalPrepared,
                    TextureUsage::LinearData,
                    rmKey,
                    L"SpecGlossConvertedRoughMetal",
                    texMgr.GetDefaultWhiteLinearIndex());

                const std::string specKey = std::string(sceneKey) + "#" + job.cacheKey + "#spec";
                entry.specularTexIdx = texMgr.RegisterPreparedImage(
                    dx12,
                    prep.specularPrepared,
                    TextureUsage::Color,
                    specKey,
                    L"SpecGlossConvertedSpecular",
                    texMgr.GetDefaultWhiteSrgbIndex());

                outCache.emplace(job.cacheKey, entry);
            }

            if (job.diffImgIdx != SIZE_MAX && imgRefCounts[job.diffImgIdx] > 0 && --imgRefCounts[job.diffImgIdx] == 0) {
                decodedImages.erase(job.diffImgIdx);
            }
            if (job.sgImgIdx != SIZE_MAX && imgRefCounts[job.sgImgIdx] > 0 && --imgRefCounts[job.sgImgIdx] == 0) {
                decodedImages.erase(job.sgImgIdx);
            }
        }
    }
}

void ConvertSpecGlossMaterial(
    Dx12Context& dx12,
    const fastgltf::Asset& asset,
    const std::filesystem::path& sceneDir,
    std::string_view sceneKey,
    const fastgltf::MaterialSpecularGlossiness& sg,
    const std::unordered_map<std::string, SpecGlossConversionCacheEntry>& conversionCache,
    MaterialData& mat) {
    TextureManager& texMgr = dx12.GetTextureManager();
    const DirectX::XMFLOAT4 diffFactor{
        sg.diffuseFactor[0],
        sg.diffuseFactor[1],
        sg.diffuseFactor[2],
        sg.diffuseFactor[3],
    };
    const DirectX::XMFLOAT3 specFactor{
        sg.specularFactor[0],
        sg.specularFactor[1],
        sg.specularFactor[2],
    };

    const size_t diffImgIdx = sg.diffuseTexture.has_value()
        ? GetGltfImageIndexForCpuDecode(asset, sg.diffuseTexture->textureIndex).value_or(SIZE_MAX)
        : SIZE_MAX;
    const size_t sgImgIdx = sg.specularGlossinessTexture.has_value()
        ? GetGltfImageIndexForCpuDecode(asset, sg.specularGlossinessTexture->textureIndex).value_or(SIZE_MAX)
        : SIZE_MAX;

    if (sg.specularGlossinessTexture.has_value() ||
        (std::max({ specFactor.x, specFactor.y, specFactor.z }) > 0.04f && sg.diffuseTexture.has_value())) {
        const std::string cacheKey = MakeSpecGlossConversionKey(diffImgIdx, sgImgIdx, sg);
        if (const auto it = conversionCache.find(cacheKey); it != conversionCache.end()) {
            const SpecGlossConversionCacheEntry& cached = it->second;
            if (cached.reusedOriginalAlbedo && sg.diffuseTexture.has_value()) {
                mat.baseColorFactor = diffFactor;
                mat.albedoTexIdx = cached.albedoTexIdx;
                mat.albedoSamplerIdx = ResolveGltfSampler(dx12, asset, sg.diffuseTexture->textureIndex);
                if (mat.albedoTexIdx != texMgr.GetDefaultWhiteSrgbIndex()) {
                    mat.flags |= kMaterialFlagHasAlbedoMap;
                }
                if (sg.diffuseTexture->texCoordIndex == 1u) {
                    mat.flags |= kMaterialFlagAlbedoUv1;
                }
            } else if (cached.albedoTexIdx != UINT32_MAX) {
                mat.baseColorFactor = DirectX::XMFLOAT4{ 1.0f, 1.0f, 1.0f, 1.0f };
                mat.albedoTexIdx = cached.albedoTexIdx;
                if (sg.diffuseTexture.has_value()) {
                    mat.albedoSamplerIdx = ResolveGltfSampler(dx12, asset, sg.diffuseTexture->textureIndex);
                    if (sg.diffuseTexture->texCoordIndex == 1u) {
                        mat.flags |= kMaterialFlagAlbedoUv1;
                    }
                }
                if (cached.albedoTexIdx != texMgr.GetDefaultWhiteSrgbIndex()) {
                    mat.flags |= kMaterialFlagHasAlbedoMap;
                }
            } else {
                mat.baseColorFactor = DirectX::XMFLOAT4{ 1.0f, 1.0f, 1.0f, diffFactor.w };
            }

            const uint32_t sgSampler = sg.specularGlossinessTexture.has_value()
                ? ResolveGltfSampler(dx12, asset, sg.specularGlossinessTexture->textureIndex)
                : dx12.GetSamplerManager().GetDefaultAnisoWrapIndex();
            const bool sgUv1 = sg.specularGlossinessTexture.has_value() && sg.specularGlossinessTexture->texCoordIndex == 1u;

            mat.roughnessMetalTexIdx = cached.roughMetalTexIdx;
            mat.roughnessMetalSamplerIdx = sgSampler;
            if (mat.roughnessMetalTexIdx != texMgr.GetDefaultWhiteLinearIndex()) {
                mat.flags |= kMaterialFlagHasRoughMetalMap;
            }
            if (sgUv1) {
                mat.flags |= kMaterialFlagRoughMetalUv1;
            }

            mat.specularTexIdx = cached.specularTexIdx;
            mat.specularColorTexIdx = cached.specularTexIdx;
            mat.specularSamplerIdx = sgSampler;
            mat.specularColorSamplerIdx = sgSampler;
            if (mat.specularTexIdx != texMgr.GetDefaultWhiteSrgbIndex()) {
                mat.flags |= kMaterialFlagHasSpecularMap | kMaterialFlagHasSpecColorMap;
            }
            if (sgUv1) {
                mat.flags |= kMaterialFlagSpecularUv1 | kMaterialFlagSpecColorUv1;
            }

            mat.metallicFactor = 1.0f;
            mat.roughnessFactor = 1.0f;
            mat.specularColorAndFactor = DirectX::XMFLOAT4{ 1.0f, 1.0f, 1.0f, 1.0f };
            return;
        }
    }

    const ConvertedMaterialSample sample = ConvertSpecGlossSample(
        DirectX::XMFLOAT3{ diffFactor.x, diffFactor.y, diffFactor.z },
        specFactor,
        sg.glossinessFactor);

    if (sg.diffuseTexture.has_value()) {
        mat.baseColorFactor = diffFactor;
        ApplyGltfTextureInfo(
            dx12, asset, sceneDir, sceneKey,
            *sg.diffuseTexture,
            TextureUsage::Color,
            texMgr.GetDefaultWhiteSrgbIndex(),
            kMaterialFlagHasAlbedoMap,
            kMaterialFlagAlbedoUv1,
            mat.albedoTexIdx,
            mat.albedoSamplerIdx,
            mat.flags);
    } else {
        mat.baseColorFactor = DirectX::XMFLOAT4{
            sample.baseColor.x,
            sample.baseColor.y,
            sample.baseColor.z,
            diffFactor.w,
        };
    }

    mat.metallicFactor = sample.metallic;
    mat.roughnessFactor = sample.roughness;
    mat.specularColorAndFactor = DirectX::XMFLOAT4{
        sample.specularColor.x,
        sample.specularColor.y,
        sample.specularColor.z,
        sample.specularWeight,
    };
}

bool CreateMeshletPipelineState(
    Dx12Context& dx12,
    const std::vector<uint8_t>& asBytecode,
    const std::vector<uint8_t>& msBytecode,
    const std::vector<uint8_t>& psBytecode,
    bool alphaBlend,
    const wchar_t* debugName,
    Microsoft::WRL::ComPtr<ID3D12PipelineState>& outPso) {
    CD3DX12_DEPTH_STENCIL_DESC depthStencilDesc(CD3DX12_DEFAULT{});
    depthStencilDesc.DepthEnable = TRUE;
    depthStencilDesc.DepthWriteMask = alphaBlend ? D3D12_DEPTH_WRITE_MASK_ZERO : D3D12_DEPTH_WRITE_MASK_ALL;
    depthStencilDesc.DepthFunc = D3D12_COMPARISON_FUNC_GREATER_EQUAL;
    depthStencilDesc.StencilEnable = FALSE;

    CD3DX12_BLEND_DESC blendDesc(CD3DX12_DEFAULT{});
    if (alphaBlend) {
        blendDesc.RenderTarget[0].BlendEnable = TRUE;
        blendDesc.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
        blendDesc.RenderTarget[0].DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        blendDesc.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
        blendDesc.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
        blendDesc.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
        blendDesc.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
    }

    // Per-primitive backface culling for single-sided instances is handled in MSMain via SV_CullPrimitive.
    CD3DX12_RASTERIZER_DESC rasterizerDesc(CD3DX12_DEFAULT{});
    rasterizerDesc.CullMode = D3D12_CULL_MODE_NONE;

    D3D12_RT_FORMAT_ARRAY rtFormats{};
    rtFormats.NumRenderTargets = 1;
    rtFormats.RTFormats[0] = HdrPipeline::kHdrFormat;

    struct alignas(void*) MeshletPipelineStateStream {
        CD3DX12_PIPELINE_STATE_STREAM_ROOT_SIGNATURE pRootSignature;
        CD3DX12_PIPELINE_STATE_STREAM_AS AS;
        CD3DX12_PIPELINE_STATE_STREAM_MS MS;
        CD3DX12_PIPELINE_STATE_STREAM_PS PS;
        CD3DX12_PIPELINE_STATE_STREAM_BLEND_DESC BlendState;
        CD3DX12_PIPELINE_STATE_STREAM_DEPTH_STENCIL DepthStencilState;
        CD3DX12_PIPELINE_STATE_STREAM_DEPTH_STENCIL_FORMAT DSVFormat;
        CD3DX12_PIPELINE_STATE_STREAM_RASTERIZER RasterizerState;
        CD3DX12_PIPELINE_STATE_STREAM_RENDER_TARGET_FORMATS RTVFormats;
        CD3DX12_PIPELINE_STATE_STREAM_SAMPLE_DESC SampleDesc;
        CD3DX12_PIPELINE_STATE_STREAM_SAMPLE_MASK SampleMask;
    } psoStream{
        .pRootSignature = dx12.GetUniversalRootSignature(),
        .AS = D3D12_SHADER_BYTECODE{ asBytecode.data(), asBytecode.size() },
        .MS = D3D12_SHADER_BYTECODE{ msBytecode.data(), msBytecode.size() },
        .PS = D3D12_SHADER_BYTECODE{ psBytecode.data(), psBytecode.size() },
        .BlendState = blendDesc,
        .DepthStencilState = CD3DX12_DEPTH_STENCIL_DESC(depthStencilDesc),
        .DSVFormat = DepthBuffer::kFormat,
        .RasterizerState = CD3DX12_RASTERIZER_DESC(rasterizerDesc),
        .RTVFormats = rtFormats,
        .SampleDesc = DXGI_SAMPLE_DESC{ 1, 0 },
        .SampleMask = UINT_MAX,
    };

    const D3D12_PIPELINE_STATE_STREAM_DESC streamDesc{
        .SizeInBytes = sizeof(psoStream),
        .pPipelineStateSubobjectStream = &psoStream,
    };

    const HRESULT hr = dx12.GetDevice()->CreatePipelineState(&streamDesc, IID_PPV_ARGS(&outPso));
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreatePipelineState failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        return false;
    }
    outPso->SetName(debugName);
    return true;
}

} // namespace

MeshletScene::~MeshletScene() {
    m_opaquePipelineState.Reset();
    m_alphaMaskPipelineState.Reset();
    m_alphaBlendPipelineState.Reset();
    m_verticesBuffer.allocation.Reset();
    m_meshletsBuffer.allocation.Reset();
    m_meshletBoundsBuffer.allocation.Reset();
    m_meshletVerticesBuffer.allocation.Reset();
    m_meshletTrianglesBuffer.allocation.Reset();
    m_materialsBuffer.allocation.Reset();
    m_instancesBuffer.allocation.Reset();
    m_meshletInstancesBuffer.allocation.Reset();
}

bool MeshletScene::Initialize(
    Dx12Context& dx12,
    const std::filesystem::path& scenePath,
    uint32_t proceduralSubdivisions,
    uint32_t stressGridSize,
    const LoadingProgressFn& onProgress) {
    static_cast<void>(dx12.WaitForGpu());
    static_cast<void>(dx12.GetGpuUploader().Flush());
    Shutdown(dx12);
    dx12.GetTextureManager().ClearSceneTextures(dx12);

    auto cleanupOnFailure = [&]() {
        static_cast<void>(dx12.WaitForGpu());
        static_cast<void>(dx12.GetGpuUploader().Flush());
        Shutdown(dx12);
        dx12.GetTextureManager().ClearSceneTextures(dx12);
    };

    CpuSceneData cpuScene{};
    if (!scenePath.empty()) {
        if (onProgress) {
            onProgress(0.15f, "Loading glTF scene & decoding textures...");
        }
        if (!LoadGltfScene(dx12, scenePath, cpuScene)) {
            cleanupOnFailure();
            return false;
        }
        std::fprintf(
            stderr,
            "[SCENE] Loaded glTF '%s': %zu material(s), %zu unique primitive(s), %zu instance(s).\n",
            scenePath.string().c_str(),
            cpuScene.materials.size(),
            cpuScene.primitives.size(),
            cpuScene.instances.size());
        std::fflush(stderr);
    } else {
        const uint32_t subdiv = std::clamp(proceduralSubdivisions, 1u, 8u);
        cpuScene = BuildProceduralIcosphere(dx12, subdiv);
        std::fprintf(
            stderr,
            "[SCENE] Generated procedural icosphere (subdiv %u): %zu vertices, %zu triangles.\n",
            subdiv,
            cpuScene.primitives[0].positions.size(),
            cpuScene.primitives[0].indices.size() / 3);
        std::fflush(stderr);
    }

    const uint32_t gridN = std::max(1u, stressGridSize);
    if (gridN > 1u && !cpuScene.instances.empty()) {
        DirectX::XMFLOAT3 minWorld{
            std::numeric_limits<float>::max(),
            std::numeric_limits<float>::max(),
            std::numeric_limits<float>::max()
        };
        DirectX::XMFLOAT3 maxWorld{
            std::numeric_limits<float>::lowest(),
            std::numeric_limits<float>::lowest(),
            std::numeric_limits<float>::lowest()
        };
        for (const CpuInstance& ci : cpuScene.instances) {
            if (ci.primitiveIndex >= cpuScene.primitives.size()) {
                continue;
            }
            const CpuPrimitiveMesh& prim = cpuScene.primitives[ci.primitiveIndex];
            const DirectX::XMMATRIX worldMat = DirectX::XMLoadFloat4x4(&ci.worldMatrix);
            for (uint32_t corner = 0; corner < 8u; ++corner) {
                const DirectX::XMFLOAT3 lc{
                    prim.posOffset.x + ((corner & 1u) ? prim.posScale.x : 0.0f),
                    prim.posOffset.y + ((corner & 2u) ? prim.posScale.y : 0.0f),
                    prim.posOffset.z + ((corner & 4u) ? prim.posScale.z : 0.0f),
                };
                const DirectX::XMVECTOR wcv = DirectX::XMVector3TransformCoord(DirectX::XMLoadFloat3(&lc), worldMat);
                DirectX::XMFLOAT3 wcf{};
                DirectX::XMStoreFloat3(&wcf, wcv);
                minWorld.x = std::min(minWorld.x, wcf.x);
                minWorld.y = std::min(minWorld.y, wcf.y);
                minWorld.z = std::min(minWorld.z, wcf.z);
                maxWorld.x = std::max(maxWorld.x, wcf.x);
                maxWorld.y = std::max(maxWorld.y, wcf.y);
                maxWorld.z = std::max(maxWorld.z, wcf.z);
            }
        }
        const float spanX = std::max(maxWorld.x - minWorld.x, 1.0f) * 1.15f;
        const float spanZ = std::max(maxWorld.z - minWorld.z, 1.0f) * 1.15f;
        const std::vector<CpuInstance> baseInstances = std::move(cpuScene.instances);
        cpuScene.instances.reserve(baseInstances.size() * gridN * gridN);
        for (uint32_t gz = 0; gz < gridN; ++gz) {
            for (uint32_t gx = 0; gx < gridN; ++gx) {
                const float ox = (static_cast<float>(gx) - 0.5f * static_cast<float>(gridN - 1)) * spanX;
                const float oz = (static_cast<float>(gz) - 0.5f * static_cast<float>(gridN - 1)) * spanZ;
                const DirectX::XMMATRIX offsetMat = DirectX::XMMatrixTranslation(ox, 0.0f, oz);
                for (const CpuInstance& base : baseInstances) {
                    CpuInstance inst = base;
                    const DirectX::XMMATRIX w = DirectX::XMMatrixMultiply(
                        DirectX::XMLoadFloat4x4(&base.worldMatrix),
                        offsetMat);
                    DirectX::XMStoreFloat4x4(&inst.worldMatrix, w);
                    cpuScene.instances.push_back(inst);
                }
            }
        }
    }

    if (onProgress) {
        onProgress(0.50f, "Building LOD 0 meshlets...");
    }
    const BuiltMeshletData built = BuildMeshlets(cpuScene);
    if (built.vertices.empty() || built.meshlets.empty() || built.materials.empty() || built.meshletInstances.empty()) {
        std::fprintf(stderr, "[SCENE ERROR] Scene has no renderable meshlet geometry.\n");
        cleanupOnFailure();
        return false;
    }

    m_boundsCenter = built.boundsCenter;
    m_boundsRadius = built.boundsRadius;
    m_opaqueMeshletCount = built.opaqueMeshletCount;
    m_alphaMaskMeshletCount = built.alphaMaskMeshletCount;
    m_alphaBlendMeshletCount = built.alphaBlendMeshletCount;
    m_instanceCount = static_cast<uint32_t>(built.instances.size());
    m_uniqueMeshletCount = static_cast<uint32_t>(built.meshlets.size());
    m_totalTriangleCount = built.totalTriangleCount;

    std::fprintf(
        stderr,
        "[SCENE] Built %zu unique meshlet(s), %u instance-meshlet(s) (%u opaque, %u alpha-mask, %u alpha-blend; max %zu verts, %zu tris).\n",
        built.meshlets.size(),
        GetMeshletCount(),
        m_opaqueMeshletCount,
        m_alphaMaskMeshletCount,
        m_alphaBlendMeshletCount,
        kMaxMeshletVertices,
        kMaxMeshletTriangles);
    std::fflush(stderr);

    if (onProgress) {
        onProgress(0.75f, "Uploading LOD 0 meshlet buffers...");
    }
    if (!UploadBuffers(dx12, built)) {
        cleanupOnFailure();
        return false;
    }

    if (onProgress) {
        onProgress(0.88f, "Submitting GPU copy commands...");
    }
    if (!dx12.GetGpuUploader().Submit()) {
        cleanupOnFailure();
        return false;
    }

    if (onProgress) {
        onProgress(0.94f, "Creating LOD 0 meshlet pipelines...");
    }
    if (!CreatePipelines(dx12)) {
        cleanupOnFailure();
        return false;
    }

    return true;
}

void MeshletScene::Shutdown(Dx12Context& dx12) {
    m_opaquePipelineState.Reset();
    m_alphaMaskPipelineState.Reset();
    m_alphaBlendPipelineState.Reset();

    auto releaseBuffer = [&dx12](GpuBuffer& buf) {
        if (buf.srvIndex != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(buf.srvIndex);
            buf.srvIndex = Dx12Context::kInvalidDescriptorIndex;
        }
        buf.allocation.Reset();
    };

    releaseBuffer(m_verticesBuffer);
    releaseBuffer(m_meshletsBuffer);
    releaseBuffer(m_meshletBoundsBuffer);
    releaseBuffer(m_meshletVerticesBuffer);
    releaseBuffer(m_meshletTrianglesBuffer);
    releaseBuffer(m_materialsBuffer);
    releaseBuffer(m_instancesBuffer);
    releaseBuffer(m_meshletInstancesBuffer);
    m_opaqueMeshletCount = 0;
    m_alphaMaskMeshletCount = 0;
    m_alphaBlendMeshletCount = 0;
    m_instanceCount = 0;
    m_uniqueMeshletCount = 0;
    m_totalTriangleCount = 0;
}

void MeshletScene::DispatchPass(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12PipelineState* pso,
    uint32_t offset,
    uint32_t count,
    uint32_t sceneCbvIndex,
    uint32_t viewMode,
    bool cullingEnabled) const {
    if (!pso || count == 0) {
        return;
    }

    commandList->SetPipelineState(pso);

    constexpr uint32_t kMaxMeshletsPerDispatch = 65535u * 64u;
    uint32_t remaining = count;
    uint32_t currentOffset = offset;
    while (remaining > 0) {
        const uint32_t chunk = std::min(remaining, kMaxMeshletsPerDispatch);
        const MeshletRootConstants rootConstants{
            .sceneCbvIndex = sceneCbvIndex,
            .verticesSrvIndex = m_verticesBuffer.srvIndex,
            .meshletsSrvIndex = m_meshletsBuffer.srvIndex,
            .meshletBoundsSrvIndex = m_meshletBoundsBuffer.srvIndex,
            .meshletVerticesSrvIndex = m_meshletVerticesBuffer.srvIndex,
            .meshletTrianglesSrvIndex = m_meshletTrianglesBuffer.srvIndex,
            .meshletCount = chunk,
            .viewMode = viewMode,
            .materialsSrvIndex = m_materialsBuffer.srvIndex,
            .meshletOffset = currentOffset,
            .cullingEnabled = cullingEnabled ? 1u : 0u,
            .instancesSrvIndex = m_instancesBuffer.srvIndex,
            .meshletInstancesSrvIndex = m_meshletInstancesBuffer.srvIndex,
            .reserved = {},
        };

        commandList->SetGraphicsRoot32BitConstants(0, 16, &rootConstants, 0);
        const uint32_t dispatchGroups = (chunk + 63u) / 64u;
        commandList->DispatchMesh(dispatchGroups, 1, 1);

        currentOffset += chunk;
        remaining -= chunk;
    }
}

void MeshletScene::RenderOpaqueAndAlphaMask(
    ID3D12GraphicsCommandList10* commandList,
    uint32_t sceneCbvIndex,
    uint32_t viewMode,
    bool cullingEnabled) const {
    if (!m_opaquePipelineState && !m_alphaMaskPipelineState) {
        return;
    }

    uint32_t offset = 0u;
    DispatchPass(commandList, m_opaquePipelineState.Get(), offset, m_opaqueMeshletCount, sceneCbvIndex, viewMode, cullingEnabled);
    offset += m_opaqueMeshletCount;
    DispatchPass(commandList, m_alphaMaskPipelineState.Get(), offset, m_alphaMaskMeshletCount, sceneCbvIndex, viewMode, cullingEnabled);
}

void MeshletScene::RenderAlphaBlend(
    ID3D12GraphicsCommandList10* commandList,
    uint32_t sceneCbvIndex,
    uint32_t viewMode,
    bool cullingEnabled) const {
    if (!m_alphaBlendPipelineState) {
        return;
    }

    const uint32_t offset = m_opaqueMeshletCount + m_alphaMaskMeshletCount;
    DispatchPass(commandList, m_alphaBlendPipelineState.Get(), offset, m_alphaBlendMeshletCount, sceneCbvIndex, viewMode, cullingEnabled);
}

void MeshletScene::Render(
    ID3D12GraphicsCommandList10* commandList,
    uint32_t sceneCbvIndex,
    uint32_t viewMode,
    bool cullingEnabled) const {
    RenderOpaqueAndAlphaMask(commandList, sceneCbvIndex, viewMode, cullingEnabled);
    RenderAlphaBlend(commandList, sceneCbvIndex, viewMode, cullingEnabled);
}

bool MeshletScene::LoadGltfScene(
    Dx12Context& dx12,
    const std::filesystem::path& scenePath,
    CpuSceneData& outScene) {
    if (!std::filesystem::exists(scenePath)) {
        std::fprintf(stderr, "[SCENE ERROR] File not found: %s\n", scenePath.string().c_str());
        return false;
    }

    constexpr auto extensions =
        fastgltf::Extensions::MSFT_texture_dds |
        fastgltf::Extensions::KHR_lights_punctual |
        fastgltf::Extensions::KHR_materials_emissive_strength |
        fastgltf::Extensions::KHR_materials_ior |
        fastgltf::Extensions::KHR_materials_pbrSpecularGlossiness |
        fastgltf::Extensions::KHR_materials_specular |
        fastgltf::Extensions::KHR_materials_transmission |
        fastgltf::Extensions::KHR_materials_unlit;

    fastgltf::Parser parser(extensions);
    fastgltf::GltfFileStream dataStream(scenePath);
    if (!dataStream.isOpen()) {
        std::fprintf(stderr, "[SCENE ERROR] Failed to open glTF file: %s\n", scenePath.string().c_str());
        return false;
    }

    constexpr auto options =
        fastgltf::Options::LoadExternalBuffers |
        fastgltf::Options::GenerateMeshIndices;

    const std::filesystem::path sceneDir = scenePath.parent_path();
    auto assetResult = parser.loadGltf(dataStream, sceneDir, options);
    if (assetResult.error() != fastgltf::Error::None) {
        std::fprintf(
            stderr,
            "[SCENE ERROR] fastgltf failed to parse '%s': %s\n",
            scenePath.string().c_str(),
            fastgltf::getErrorMessage(assetResult.error()).data());
        return false;
    }

    const fastgltf::Asset& asset = assetResult.get();
    if (asset.scenes.empty()) {
        std::fprintf(stderr, "[SCENE ERROR] glTF asset contains no scenes.\n");
        return false;
    }

    const size_t sceneIndex = asset.defaultScene.value_or(0);
    if (sceneIndex >= asset.scenes.size()) {
        std::fprintf(stderr, "[SCENE ERROR] Invalid defaultScene index.\n");
        return false;
    }

    TextureManager& texMgr = dx12.GetTextureManager();
    const SamplerManager& samplerMgr = dx12.GetSamplerManager();
    const std::u8string sceneU8 = scenePath.u8string();
    const std::string sceneKey(reinterpret_cast<const char*>(sceneU8.data()), sceneU8.size());
    outScene.materials.clear();
    outScene.materials.reserve(asset.materials.size() + 1);

    std::unordered_map<std::string, SpecGlossConversionCacheEntry> specGlossCache;
    PreconvertSpecGlossTextures(dx12, asset, sceneDir, sceneKey, specGlossCache);

    for (const fastgltf::Material& gltfMat : asset.materials) {
        MaterialData mat = MakeDefaultMaterial(texMgr, samplerMgr);
        mat.emissiveFactor = DirectX::XMFLOAT3{
            gltfMat.emissiveFactor[0] * gltfMat.emissiveStrength,
            gltfMat.emissiveFactor[1] * gltfMat.emissiveStrength,
            gltfMat.emissiveFactor[2] * gltfMat.emissiveStrength,
        };

        if (gltfMat.alphaMode == fastgltf::AlphaMode::Mask) {
            mat.flags |= kMaterialFlagAlphaMask;
            mat.alphaCutoff = gltfMat.alphaCutoff;
        } else if (gltfMat.alphaMode == fastgltf::AlphaMode::Blend) {
            mat.flags |= kMaterialFlagAlphaBlend;
        }
        if (gltfMat.doubleSided) {
            mat.flags |= kMaterialFlagDoubleSided;
        }
        if (gltfMat.unlit) {
            mat.flags |= kMaterialFlagUnlit;
        }

        if (gltfMat.specularGlossiness.has_value()) {
            ConvertSpecGlossMaterial(
                dx12,
                asset,
                sceneDir,
                sceneKey,
                *gltfMat.specularGlossiness,
                specGlossCache,
                mat);
        } else {
            mat.baseColorFactor = DirectX::XMFLOAT4{
                gltfMat.pbrData.baseColorFactor[0],
                gltfMat.pbrData.baseColorFactor[1],
                gltfMat.pbrData.baseColorFactor[2],
                gltfMat.pbrData.baseColorFactor[3],
            };
            mat.metallicFactor = gltfMat.pbrData.metallicFactor;
            mat.roughnessFactor = gltfMat.pbrData.roughnessFactor;

            if (gltfMat.ior != 1.5f) {
                const float r = (gltfMat.ior - 1.0f) / std::max(gltfMat.ior + 1.0f, 1e-4f);
                mat.dielectricBaseF0 = r * r;
            }

            if (gltfMat.pbrData.baseColorTexture.has_value()) {
                ApplyGltfTextureInfo(
                    dx12, asset, sceneDir, sceneKey,
                    *gltfMat.pbrData.baseColorTexture,
                    TextureUsage::Color,
                    texMgr.GetDefaultWhiteSrgbIndex(),
                    kMaterialFlagHasAlbedoMap,
                    kMaterialFlagAlbedoUv1,
                    mat.albedoTexIdx,
                    mat.albedoSamplerIdx,
                    mat.flags);
            }
            if (gltfMat.pbrData.metallicRoughnessTexture.has_value()) {
                ApplyGltfTextureInfo(
                    dx12, asset, sceneDir, sceneKey,
                    *gltfMat.pbrData.metallicRoughnessTexture,
                    TextureUsage::LinearData,
                    texMgr.GetDefaultWhiteLinearIndex(),
                    kMaterialFlagHasRoughMetalMap,
                    kMaterialFlagRoughMetalUv1,
                    mat.roughnessMetalTexIdx,
                    mat.roughnessMetalSamplerIdx,
                    mat.flags);
            }
            if (gltfMat.specular.has_value()) {
                const auto& spec = *gltfMat.specular;
                mat.specularColorAndFactor = DirectX::XMFLOAT4{
                    spec.specularColorFactor[0],
                    spec.specularColorFactor[1],
                    spec.specularColorFactor[2],
                    spec.specularFactor,
                };
                if (spec.specularTexture.has_value()) {
                    ApplyGltfTextureInfo(
                        dx12, asset, sceneDir, sceneKey,
                        *spec.specularTexture,
                        TextureUsage::LinearData,
                        texMgr.GetDefaultWhiteLinearIndex(),
                        kMaterialFlagHasSpecularMap,
                        kMaterialFlagSpecularUv1,
                        mat.specularTexIdx,
                        mat.specularSamplerIdx,
                        mat.flags);
                }
                if (spec.specularColorTexture.has_value()) {
                    ApplyGltfTextureInfo(
                        dx12, asset, sceneDir, sceneKey,
                        *spec.specularColorTexture,
                        TextureUsage::Color,
                        texMgr.GetDefaultWhiteSrgbIndex(),
                        kMaterialFlagHasSpecColorMap,
                        kMaterialFlagSpecColorUv1,
                        mat.specularColorTexIdx,
                        mat.specularColorSamplerIdx,
                        mat.flags);
                }
            }
        }

        if (gltfMat.transmission.has_value() &&
            gltfMat.transmission->transmissionFactor > 0.0f &&
            gltfMat.alphaMode == fastgltf::AlphaMode::Opaque) {
            mat.flags |= kMaterialFlagAlphaBlend;
            mat.baseColorFactor.w *= (1.0f - std::clamp(gltfMat.transmission->transmissionFactor, 0.0f, 0.85f));
        }

        if (gltfMat.normalTexture.has_value()) {
            ApplyGltfTextureInfo(
                dx12, asset, sceneDir, sceneKey,
                *gltfMat.normalTexture,
                TextureUsage::NormalMap,
                texMgr.GetDefaultFlatNormalIndex(),
                kMaterialFlagHasNormalMap,
                kMaterialFlagNormalUv1,
                mat.normalTexIdx,
                mat.normalSamplerIdx,
                mat.flags);
            if ((mat.flags & kMaterialFlagHasNormalMap) != 0u && texMgr.IsSnormTexture(mat.normalTexIdx)) {
                mat.flags |= kMaterialFlagNormalSnorm;
            }
            mat.normalScale = gltfMat.normalTexture->scale;
        }
        if (gltfMat.emissiveTexture.has_value()) {
            ApplyGltfTextureInfo(
                dx12, asset, sceneDir, sceneKey,
                *gltfMat.emissiveTexture,
                TextureUsage::Color,
                texMgr.GetDefaultBlackSrgbIndex(),
                kMaterialFlagHasEmissiveMap,
                kMaterialFlagEmissiveUv1,
                mat.emissiveTexIdx,
                mat.emissiveSamplerIdx,
                mat.flags);
            if ((mat.flags & kMaterialFlagHasEmissiveMap) == 0u) {
                mat.emissiveFactor = DirectX::XMFLOAT3{ 0.0f, 0.0f, 0.0f };
            }
        }

        outScene.materials.push_back(mat);
    }

    const uint32_t defaultMaterialIndex = static_cast<uint32_t>(outScene.materials.size());
    outScene.materials.push_back(MakeDefaultMaterial(texMgr, samplerMgr));

    // Build only local-space primitive meshes referenced by scene nodes (RH -> LH), decoupled from world transforms.
    std::vector<bool> meshReferenced(asset.meshes.size(), false);
    fastgltf::iterateSceneNodes(
        asset,
        sceneIndex,
        fastgltf::math::fmat4x4(),
        [&](const fastgltf::Node& node, const fastgltf::math::fmat4x4&) {
            if (node.meshIndex.has_value() && *node.meshIndex < meshReferenced.size()) {
                meshReferenced[*node.meshIndex] = true;
            }
        });

    std::vector<std::vector<uint32_t>> meshPrimitiveIndices(asset.meshes.size());

    for (size_t meshIdx = 0; meshIdx < asset.meshes.size(); ++meshIdx) {
        if (!meshReferenced[meshIdx]) {
            continue;
        }
        const fastgltf::Mesh& mesh = asset.meshes[meshIdx];
        for (const fastgltf::Primitive& prim : mesh.primitives) {
            if (prim.type != fastgltf::PrimitiveType::Triangles) {
                continue;
            }
            const auto posAttr = prim.findAttribute("POSITION");
            if (posAttr == prim.attributes.end()) {
                continue;
            }
            const fastgltf::Accessor& posAccessor = asset.accessors[posAttr->accessorIndex];
            if (posAccessor.count == 0) {
                continue;
            }

            CpuPrimitiveMesh cpuPrim{};
            cpuPrim.defaultMaterialIndex = (prim.materialIndex.has_value() && *prim.materialIndex < defaultMaterialIndex)
                ? static_cast<uint32_t>(*prim.materialIndex)
                : defaultMaterialIndex;

            cpuPrim.positions.resize(posAccessor.count);
            cpuPrim.normals.assign(posAccessor.count, DirectX::XMFLOAT3{ 0.0f, 0.0f, 0.0f });
            cpuPrim.uv0.assign(posAccessor.count, DirectX::XMFLOAT2{ 0.0f, 0.0f });
            cpuPrim.uv1.assign(posAccessor.count, DirectX::XMFLOAT2{ 0.0f, 0.0f });

            fastgltf::iterateAccessorWithIndex<DirectX::XMFLOAT3>(
                asset,
                posAccessor,
                [&](DirectX::XMFLOAT3 pos, size_t idx) {
                    pos.z = -pos.z; // RH -> LH
                    cpuPrim.positions[idx] = pos;
                });

            MeshletScene::ComputeLocalAabb(cpuPrim.positions, cpuPrim.posOffset, cpuPrim.posScale);

            bool hasNormals = false;
            if (const auto normAttr = prim.findAttribute("NORMAL"); normAttr != prim.attributes.end()) {
                const fastgltf::Accessor& normAccessor = asset.accessors[normAttr->accessorIndex];
                if (normAccessor.count == posAccessor.count) {
                    hasNormals = true;
                    fastgltf::iterateAccessorWithIndex<DirectX::XMFLOAT3>(
                        asset,
                        normAccessor,
                        [&](DirectX::XMFLOAT3 n, size_t idx) {
                            n.z = -n.z; // RH -> LH
                            const float lenSq = n.x * n.x + n.y * n.y + n.z * n.z;
                            if (lenSq > 1e-12f) {
                                const float invLen = 1.0f / std::sqrt(lenSq);
                                n.x *= invLen;
                                n.y *= invLen;
                                n.z *= invLen;
                            } else {
                                n = DirectX::XMFLOAT3{ 0.0f, 1.0f, 0.0f };
                            }
                            cpuPrim.normals[idx] = n;
                        });
                }
            }

            if (const auto uvAttr = prim.findAttribute("TEXCOORD_0"); uvAttr != prim.attributes.end()) {
                const fastgltf::Accessor& uvAccessor = asset.accessors[uvAttr->accessorIndex];
                if (uvAccessor.count == posAccessor.count) {
                    fastgltf::iterateAccessorWithIndex<DirectX::XMFLOAT2>(
                        asset,
                        uvAccessor,
                        [&](DirectX::XMFLOAT2 uv, size_t idx) {
                            cpuPrim.uv0[idx] = uv;
                            cpuPrim.uv1[idx] = uv;
                        });
                }
            }

            if (const auto uv1Attr = prim.findAttribute("TEXCOORD_1"); uv1Attr != prim.attributes.end()) {
                const fastgltf::Accessor& uv1Accessor = asset.accessors[uv1Attr->accessorIndex];
                if (uv1Accessor.count == posAccessor.count) {
                    fastgltf::iterateAccessorWithIndex<DirectX::XMFLOAT2>(
                        asset,
                        uv1Accessor,
                        [&](DirectX::XMFLOAT2 uv1, size_t idx) {
                            cpuPrim.uv1[idx] = uv1;
                        });
                }
            }

            std::vector<uint32_t> rawIndices;
            if (prim.indicesAccessor.has_value()) {
                const fastgltf::Accessor& idxAccessor = asset.accessors[*prim.indicesAccessor];
                rawIndices.reserve(idxAccessor.count);
                fastgltf::iterateAccessor<uint32_t>(asset, idxAccessor, [&](uint32_t index) {
                    rawIndices.push_back(index);
                });
            } else {
                rawIndices.resize(posAccessor.count);
                for (uint32_t i = 0; i < posAccessor.count; ++i) {
                    rawIndices[i] = i;
                }
            }

            const size_t triCount = rawIndices.size() / 3;
            cpuPrim.indices.reserve(triCount * 3);
            for (size_t t = 0; t < triCount; ++t) {
                const uint32_t i0 = rawIndices[t * 3 + 0];
                const uint32_t i1 = rawIndices[t * 3 + 2]; // RH -> LH winding flip
                const uint32_t i2 = rawIndices[t * 3 + 1];

                if (i0 >= cpuPrim.positions.size() || i1 >= cpuPrim.positions.size() || i2 >= cpuPrim.positions.size()) {
                    std::fprintf(
                        stderr,
                        "[SCENE ERROR] glTF primitive index out of bounds (%u, %u, %u >= %zu).\n",
                        i0, i1, i2, cpuPrim.positions.size());
                    return false;
                }

                if (!hasNormals) {
                    const DirectX::XMVECTOR p0 = DirectX::XMLoadFloat3(&cpuPrim.positions[i0]);
                    const DirectX::XMVECTOR p1 = DirectX::XMLoadFloat3(&cpuPrim.positions[i1]);
                    const DirectX::XMVECTOR p2 = DirectX::XMLoadFloat3(&cpuPrim.positions[i2]);
                    const DirectX::XMVECTOR fn = DirectX::XMVector3Cross(
                        DirectX::XMVectorSubtract(p1, p0),
                        DirectX::XMVectorSubtract(p2, p0));
                    for (uint32_t vi : { i0, i1, i2 }) {
                        const DirectX::XMVECTOR acc = DirectX::XMVectorAdd(
                            DirectX::XMLoadFloat3(&cpuPrim.normals[vi]), fn);
                        DirectX::XMStoreFloat3(&cpuPrim.normals[vi], acc);
                    }
                }

                cpuPrim.indices.push_back(i0);
                cpuPrim.indices.push_back(i1);
                cpuPrim.indices.push_back(i2);
            }

            if (!hasNormals) {
                for (auto& n : cpuPrim.normals) {
                    const DirectX::XMVECTOR nv = DirectX::XMLoadFloat3(&n);
                    if (DirectX::XMVectorGetX(DirectX::XMVector3LengthSq(nv)) > 1e-12f) {
                        DirectX::XMStoreFloat3(&n, DirectX::XMVector3Normalize(nv));
                    } else {
                        n = DirectX::XMFLOAT3{ 0.0f, 1.0f, 0.0f };
                    }
                }
            }

            bool hasTangents = false;
            if (const auto tanAttr = prim.findAttribute("TANGENT"); tanAttr != prim.attributes.end()) {
                const fastgltf::Accessor& tanAccessor = asset.accessors[tanAttr->accessorIndex];
                if (tanAccessor.count == posAccessor.count) {
                    hasTangents = true;
                    cpuPrim.tangents.resize(posAccessor.count);
                    fastgltf::iterateAccessorWithIndex<DirectX::XMFLOAT4>(
                        asset,
                        tanAccessor,
                        [&](DirectX::XMFLOAT4 tan, size_t idx) {
                            const DirectX::XMVECTOR rawTan = DirectX::XMVectorSet(tan.x, tan.y, -tan.z, 0.0f);
                            const float wSign = (tan.w < 0.0f) ? -1.0f : 1.0f;
                            cpuPrim.tangents[idx] = OrthogonalizeTangent(cpuPrim.normals[idx], rawTan, -wSign);
                        });
                }
            }
            if (!hasTangents) {
                GeneratePrimitiveTangents(cpuPrim.positions, cpuPrim.normals, cpuPrim.uv0, cpuPrim.indices, cpuPrim.tangents);
            }

            const uint32_t globalPrimIdx = static_cast<uint32_t>(outScene.primitives.size());
            outScene.primitives.push_back(std::move(cpuPrim));
            meshPrimitiveIndices[meshIdx].push_back(globalPrimIdx);
        }
    }

    // Collect scene node instances and punctual lights without baking world transforms into vertex buffers.
    const DirectX::XMMATRIX zFlip = DirectX::XMMatrixScaling(1.0f, 1.0f, -1.0f);
    std::vector<std::string> nodeNamesForInstances;
    std::vector<DirectX::XMFLOAT3> lightPositions;
    uint64_t nextStableLightId = 1;
    fastgltf::iterateSceneNodes(
        asset,
        sceneIndex,
        fastgltf::math::fmat4x4(),
        [&](const fastgltf::Node& node, const fastgltf::math::fmat4x4& worldMatrix) {
            const DirectX::XMMATRIX rhWorld(
                worldMatrix[0][0], worldMatrix[0][1], worldMatrix[0][2], worldMatrix[0][3],
                worldMatrix[1][0], worldMatrix[1][1], worldMatrix[1][2], worldMatrix[1][3],
                worldMatrix[2][0], worldMatrix[2][1], worldMatrix[2][2], worldMatrix[2][3],
                worldMatrix[3][0], worldMatrix[3][1], worldMatrix[3][2], worldMatrix[3][3]);
            const DirectX::XMMATRIX lhWorld = DirectX::XMMatrixMultiply(DirectX::XMMatrixMultiply(zFlip, rhWorld), zFlip);

            DirectX::XMFLOAT4X4 worldOut{};
            DirectX::XMStoreFloat4x4(&worldOut, lhWorld);

            if (node.lightIndex.has_value() && *node.lightIndex < asset.lights.size()) {
                const fastgltf::Light& gl = asset.lights[*node.lightIndex];
                if (gl.type == fastgltf::LightType::Point || gl.type == fastgltf::LightType::Spot) {
                    const DirectX::XMFLOAT3 pos{ worldOut._41, worldOut._42, worldOut._43 };
                    // RH light forward is -Z; zFlip*rh*zFlip maps local -Z to row 2 (+Z)
                    const DirectX::XMFLOAT3 dir = LocalLightSystem::Normalize3(
                        DirectX::XMFLOAT3{ worldOut._31, worldOut._32, worldOut._33 },
                        DirectX::XMFLOAT3{ 0.0f, -1.0f, 0.0f });
                    DirectX::XMFLOAT3 right{}, up{};
                    LocalLightSystem::BuildOrthonormalBasis(dir, DirectX::XMFLOAT3{ 0.0f, 1.0f, 0.0f }, right, up);
                    const float rawIntensity = std::max(0.0f, static_cast<float>(gl.intensity));
                    const float intensity = rawIntensity * 120.0f;
                    const float defaultRange = std::clamp(std::sqrt(std::max(rawIntensity, 1.0f) / 0.05f), 2.5f, 45.0f);
                    const float rawRange = gl.range.has_value()
                        ? std::max(0.5f, static_cast<float>(*gl.range))
                        : defaultRange;
                    const float range = std::clamp(rawRange * 1.15f, 3.0f, 12.0f);
                    CpuLocalLight cl{};
                    cl.stableId = nextStableLightId++;
                    cl.type = (gl.type == fastgltf::LightType::Spot) ? LocalLightType::Spot : LocalLightType::Point;
                    cl.position = pos;
                    cl.direction = dir;
                    cl.right = right;
                    cl.color = DirectX::XMFLOAT3{
                        std::max(0.0f, static_cast<float>(gl.color[0])),
                        std::max(0.0f, static_cast<float>(gl.color[1])),
                        std::max(0.0f, static_cast<float>(gl.color[2])),
                    };
                    cl.intensity = intensity;
                    cl.range = range;
                    cl.sourceRadius = 0.08f;
                    cl.innerConeAngle = gl.innerConeAngle.has_value() ? static_cast<float>(*gl.innerConeAngle) : 0.35f;
                    cl.outerConeAngle = gl.outerConeAngle.has_value() ? static_cast<float>(*gl.outerConeAngle) : 0.785398f;
                    cl.castShadows = true;
                    outScene.lights.push_back(cl);
                    lightPositions.push_back(pos);
                }
            }

            if (!node.meshIndex.has_value() || *node.meshIndex >= meshPrimitiveIndices.size()) {
                return;
            }

            DirectX::XMMATRIX linearPart = lhWorld;
            linearPart.r[3] = DirectX::XMVectorSet(0.0f, 0.0f, 0.0f, 1.0f);
            DirectX::XMVECTOR detVec{};
            const DirectX::XMMATRIX invLinear = DirectX::XMMatrixInverse(&detVec, linearPart);
            const float det = DirectX::XMVectorGetX(detVec);
            const DirectX::XMMATRIX normalMat = (std::abs(det) > 1e-8f)
                ? DirectX::XMMatrixTranspose(invLinear)
                : DirectX::XMMatrixIdentity();
            const bool flipWinding = (det < 0.0f);

            DirectX::XMFLOAT4X4 normalOut{};
            DirectX::XMStoreFloat4x4(&normalOut, normalMat);

            for (uint32_t primIdx : meshPrimitiveIndices[*node.meshIndex]) {
                outScene.instances.push_back(CpuInstance{
                    .primitiveIndex = primIdx,
                    .materialIndex = outScene.primitives[primIdx].defaultMaterialIndex,
                    .worldMatrix = worldOut,
                    .normalMatrix = normalOut,
                    .flipWinding = flipWinding,
                });
                nodeNamesForInstances.emplace_back(node.name);
            }
        });

    // Augment emissive ceiling/spotlight/interior-sconce fixture meshes (upgrading nearby punctual lights in-place).
    auto findNearestLight = [&](const DirectX::XMFLOAT3& p, float maxDistSq) -> size_t {
        size_t bestIdx = std::numeric_limits<size_t>::max();
        float bestDistSq = maxDistSq;
        for (size_t li = 0; li < lightPositions.size(); ++li) {
            const DirectX::XMFLOAT3& lp = lightPositions[li];
            const float dx = p.x - lp.x;
            const float dy = p.y - lp.y;
            const float dz = p.z - lp.z;
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 <= bestDistSq) {
                bestDistSq = d2;
                bestIdx = li;
            }
        }
        return bestIdx;
    };
    auto containsCaseInsensitive = [](std::string_view hay, std::string_view needle) -> bool {
        if (needle.size() > hay.size()) {
            return false;
        }
        for (size_t i = 0; i + needle.size() <= hay.size(); ++i) {
            bool match = true;
            for (size_t j = 0; j < needle.size(); ++j) {
                const char a = hay[i + j];
                const char b = needle[j];
                const char la = (a >= 'A' && a <= 'Z') ? static_cast<char>(a + ('a' - 'A')) : a;
                const char lb = (b >= 'A' && b <= 'Z') ? static_cast<char>(b + ('a' - 'A')) : b;
                if (la != lb) {
                    match = false;
                    break;
                }
            }
            if (match) {
                return true;
            }
        }
        return false;
    };

    for (size_t ii = 0; ii < outScene.instances.size(); ++ii) {
        const CpuInstance& ci = outScene.instances[ii];
        if (ci.materialIndex >= asset.materials.size()) {
            continue;
        }
        const MaterialData& mat = outScene.materials[ci.materialIndex];
        const float maxEmissive = std::max({ mat.emissiveFactor.x, mat.emissiveFactor.y, mat.emissiveFactor.z });
        if (maxEmissive < 1.0f) {
            continue;
        }
        const std::string_view matName = asset.materials[ci.materialIndex].name;
        const std::string_view nodeName = nodeNamesForInstances[ii];
        const bool isAreaFixture =
            containsCaseInsensitive(matName, "Ceiling_Lamp") ||
            containsCaseInsensitive(matName, "AreaLight") ||
            containsCaseInsensitive(matName, "LightPanel");
        const bool isSpotFixture =
            containsCaseInsensitive(matName, "00000e2_emissive") ||
            containsCaseInsensitive(matName, "spotlight") ||
            containsCaseInsensitive(nodeName, "spotlight");
        const bool isWallSconce =
            containsCaseInsensitive(matName, "Wall_Light_Interior") ||
            containsCaseInsensitive(matName, "Wall_Bulb_Light");
        if (!isAreaFixture && !isSpotFixture && !isWallSconce) {
            continue;
        }

        // Compute world-space AABB of the fixture instance.
        const CpuPrimitiveMesh& prim = outScene.primitives[ci.primitiveIndex];
        const DirectX::XMMATRIX w = DirectX::XMLoadFloat4x4(&ci.worldMatrix);
        DirectX::XMFLOAT3 bMin{
            std::numeric_limits<float>::max(),
            std::numeric_limits<float>::max(),
            std::numeric_limits<float>::max(),
        };
        DirectX::XMFLOAT3 bMax{
            std::numeric_limits<float>::lowest(),
            std::numeric_limits<float>::lowest(),
            std::numeric_limits<float>::lowest(),
        };
        for (int c = 0; c < 8; ++c) {
            const float lx = prim.posOffset.x + ((c & 1) ? prim.posScale.x : 0.0f);
            const float ly = prim.posOffset.y + ((c & 2) ? prim.posScale.y : 0.0f);
            const float lz = prim.posOffset.z + ((c & 4) ? prim.posScale.z : 0.0f);
            DirectX::XMFLOAT3 wp{};
            DirectX::XMStoreFloat3(&wp, DirectX::XMVector3TransformCoord(DirectX::XMVectorSet(lx, ly, lz, 1.0f), w));
            bMin.x = std::min(bMin.x, wp.x);
            bMin.y = std::min(bMin.y, wp.y);
            bMin.z = std::min(bMin.z, wp.z);
            bMax.x = std::max(bMax.x, wp.x);
            bMax.y = std::max(bMax.y, wp.y);
            bMax.z = std::max(bMax.z, wp.z);
        }
        const DirectX::XMFLOAT3 center{
            0.5f * (bMin.x + bMax.x),
            0.5f * (bMin.y + bMax.y),
            0.5f * (bMin.z + bMax.z),
        };
        const size_t nearestIdx = findNearestLight(center, 0.85f * 0.85f);

        const float invEm = 1.0f / std::max(maxEmissive, 1e-4f);
        const DirectX::XMFLOAT3 tint{
            std::clamp(mat.emissiveFactor.x * invEm, 0.2f, 1.0f),
            std::clamp(mat.emissiveFactor.y * invEm, 0.2f, 1.0f),
            std::clamp(mat.emissiveFactor.z * invEm, 0.2f, 1.0f),
        };

        if (isAreaFixture) {
            CpuLocalLight fl{};
            fl.stableId = (nearestIdx != std::numeric_limits<size_t>::max()) ? outScene.lights[nearestIdx].stableId : nextStableLightId++;
            fl.color = tint;
            fl.direction = DirectX::XMFLOAT3{ 0.0f, -1.0f, 0.0f };
            fl.right = DirectX::XMFLOAT3{ 1.0f, 0.0f, 0.0f };
            fl.castShadows = true;
            fl.type = LocalLightType::Area;
            fl.position = DirectX::XMFLOAT3{ center.x, bMin.y - 0.08f, center.z };
            fl.halfWidth = std::clamp(0.5f * (bMax.x - bMin.x), 0.35f, 1.25f);
            fl.halfHeight = std::clamp(0.5f * (bMax.z - bMin.z), 0.35f, 1.25f);
            fl.intensity = 35000.0f;
            fl.range = 10.0f;
            fl.sourceRadius = std::max(fl.halfWidth, fl.halfHeight);
            if (nearestIdx != std::numeric_limits<size_t>::max()) {
                outScene.lights[nearestIdx] = fl;
                lightPositions[nearestIdx] = fl.position;
            } else {
                outScene.lights.push_back(fl);
                lightPositions.push_back(fl.position);
            }
        } else if (isSpotFixture) {
            CpuLocalLight fl{};
            fl.stableId = (nearestIdx != std::numeric_limits<size_t>::max()) ? outScene.lights[nearestIdx].stableId : nextStableLightId++;
            fl.color = tint;
            fl.direction = DirectX::XMFLOAT3{ 0.0f, -1.0f, 0.0f };
            fl.right = DirectX::XMFLOAT3{ 1.0f, 0.0f, 0.0f };
            fl.castShadows = true;
            fl.type = LocalLightType::Spot;
            fl.position = DirectX::XMFLOAT3{ center.x, bMin.y - 0.10f, center.z };
            fl.innerConeAngle = DirectX::XMConvertToRadians(22.0f);
            fl.outerConeAngle = DirectX::XMConvertToRadians(48.0f);
            fl.intensity = 65000.0f;
            fl.range = 12.0f;
            fl.sourceRadius = 0.08f;
            if (nearestIdx != std::numeric_limits<size_t>::max()) {
                outScene.lights[nearestIdx] = fl;
                lightPositions[nearestIdx] = fl.position;
            } else {
                outScene.lights.push_back(fl);
                lightPositions.push_back(fl.position);
            }
        } else if (nearestIdx == std::numeric_limits<size_t>::max()) {
            CpuLocalLight fl{};
            fl.stableId = nextStableLightId++;
            fl.color = tint;
            fl.direction = DirectX::XMFLOAT3{ 0.0f, -1.0f, 0.0f };
            fl.right = DirectX::XMFLOAT3{ 1.0f, 0.0f, 0.0f };
            fl.castShadows = true;
            fl.type = LocalLightType::Point;
            fl.position = DirectX::XMFLOAT3{ center.x, center.y - 0.05f, center.z };
            fl.intensity = 45000.0f;
            fl.range = 9.0f;
            fl.sourceRadius = 0.08f;
            outScene.lights.push_back(fl);
            lightPositions.push_back(fl.position);
        }
    }

    return !outScene.primitives.empty() && !outScene.instances.empty();
}

MeshletScene::CpuSceneData MeshletScene::BuildProceduralIcosphere(Dx12Context& dx12, uint32_t subdivisions) {
    const float t = (1.0f + std::sqrt(5.0f)) * 0.5f;

    std::vector<DirectX::XMFLOAT3> positions = {
        {-1,  t,  0}, { 1,  t,  0}, {-1, -t,  0}, { 1, -t,  0},
        { 0, -1,  t}, { 0,  1,  t}, { 0, -1, -t}, { 0,  1, -t},
        { t,  0, -1}, { t,  0,  1}, {-t,  0, -1}, {-t,  0,  1},
    };
    for (auto& p : positions) {
        const float invLen = 1.0f / std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
        p.x *= invLen;
        p.y *= invLen;
        p.z *= invLen;
    }

    std::vector<uint32_t> indices = {
        0, 11, 5,   0, 5, 1,    0, 1, 7,    0, 7, 10,   0, 10, 11,
        1, 5, 9,    5, 11, 4,   11, 10, 2,  10, 7, 6,   7, 1, 8,
        3, 9, 4,    3, 4, 2,    3, 2, 6,    3, 6, 8,    3, 8, 9,
        4, 9, 5,    2, 4, 11,   6, 2, 10,   8, 6, 7,    9, 8, 1,
    };

    for (size_t i = 0; i < indices.size(); i += 3) {
        const DirectX::XMVECTOR p0 = DirectX::XMLoadFloat3(&positions[indices[i + 0]]);
        const DirectX::XMVECTOR p1 = DirectX::XMLoadFloat3(&positions[indices[i + 1]]);
        const DirectX::XMVECTOR p2 = DirectX::XMLoadFloat3(&positions[indices[i + 2]]);
        const DirectX::XMVECTOR n = DirectX::XMVector3Cross(
            DirectX::XMVectorSubtract(p1, p0),
            DirectX::XMVectorSubtract(p2, p0));
        if (DirectX::XMVectorGetX(DirectX::XMVector3Dot(n, p0)) < 0.0f) {
            std::swap(indices[i + 1], indices[i + 2]);
        }
    }

    for (uint32_t s = 0; s < subdivisions; ++s) {
        std::unordered_map<uint64_t, uint32_t> midpointCache;
        midpointCache.reserve(indices.size());

        auto getMidpoint = [&](uint32_t a, uint32_t b) -> uint32_t {
            const uint32_t lo = std::min(a, b);
            const uint32_t hi = std::max(a, b);
            const uint64_t key = (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
            if (const auto it = midpointCache.find(key); it != midpointCache.end()) {
                return it->second;
            }
            const DirectX::XMFLOAT3& pa = positions[a];
            const DirectX::XMFLOAT3& pb = positions[b];
            DirectX::XMFLOAT3 mid{
                0.5f * (pa.x + pb.x),
                0.5f * (pa.y + pb.y),
                0.5f * (pa.z + pb.z),
            };
            const float invLen = 1.0f / std::sqrt(mid.x * mid.x + mid.y * mid.y + mid.z * mid.z);
            mid.x *= invLen;
            mid.y *= invLen;
            mid.z *= invLen;

            const uint32_t newIdx = static_cast<uint32_t>(positions.size());
            positions.push_back(mid);
            midpointCache.emplace(key, newIdx);
            return newIdx;
        };

        std::vector<uint32_t> nextIndices;
        nextIndices.reserve(indices.size() * 4);
        for (size_t i = 0; i < indices.size(); i += 3) {
            const uint32_t v0 = indices[i + 0];
            const uint32_t v1 = indices[i + 1];
            const uint32_t v2 = indices[i + 2];

            const uint32_t m01 = getMidpoint(v0, v1);
            const uint32_t m12 = getMidpoint(v1, v2);
            const uint32_t m20 = getMidpoint(v2, v0);

            nextIndices.insert(nextIndices.end(), { v0, m01, m20 });
            nextIndices.insert(nextIndices.end(), { v1, m12, m01 });
            nextIndices.insert(nextIndices.end(), { v2, m20, m12 });
            nextIndices.insert(nextIndices.end(), { m01, m12, m20 });
        }
        indices = std::move(nextIndices);
    }

    constexpr float kTwoPi = 6.28318530718f;
    constexpr float kPi = 3.14159265359f;

    CpuSceneData scene{};
    MaterialData defaultMat = MakeDefaultMaterial(dx12.GetTextureManager(), dx12.GetSamplerManager());
    defaultMat.baseColorFactor = DirectX::XMFLOAT4{ 0.78f, 0.82f, 0.88f, 1.0f };
    scene.materials.push_back(defaultMat);

    CpuPrimitiveMesh prim{};
    prim.positions = std::move(positions);
    prim.normals = prim.positions;
    prim.uv0.resize(prim.positions.size());
    for (size_t i = 0; i < prim.positions.size(); ++i) {
        const DirectX::XMFLOAT3& p = prim.positions[i];
        prim.uv0[i] = DirectX::XMFLOAT2{
            0.5f + std::atan2(p.z, p.x) / kTwoPi,
            0.5f - std::asin(std::clamp(p.y, -1.0f, 1.0f)) / kPi,
        };
    }
    prim.uv1 = prim.uv0;
    prim.indices = std::move(indices);
    prim.defaultMaterialIndex = 0;
    MeshletScene::ComputeLocalAabb(prim.positions, prim.posOffset, prim.posScale);
    GeneratePrimitiveTangents(prim.positions, prim.normals, prim.uv0, prim.indices, prim.tangents);

    scene.primitives.push_back(std::move(prim));

    DirectX::XMFLOAT4X4 identity{};
    DirectX::XMStoreFloat4x4(&identity, DirectX::XMMatrixIdentity());
    scene.instances.push_back(CpuInstance{
        .primitiveIndex = 0,
        .materialIndex = 0,
        .worldMatrix = identity,
        .normalMatrix = identity,
        .flipWinding = false,
    });

    // 3-light studio rig exercising Point, Spot, and Rectangular Area lights + shadows.
    {
        CpuLocalLight pt{};
        pt.stableId = 1001;
        pt.type = LocalLightType::Point;
        pt.position = DirectX::XMFLOAT3{ 2.6f, 1.6f, -1.8f };
        pt.color = DirectX::XMFLOAT3{ 1.0f, 0.72f, 0.42f };
        pt.intensity = 60000.0f;
        pt.range = 12.0f;
        pt.sourceRadius = 0.12f;
        pt.castShadows = true;
        scene.lights.push_back(pt);

        CpuLocalLight sp{};
        sp.stableId = 1002;
        sp.type = LocalLightType::Spot;
        sp.position = DirectX::XMFLOAT3{ -2.4f, 2.2f, -2.0f };
        sp.direction = LocalLightSystem::Normalize3(DirectX::XMFLOAT3{ 2.4f, -2.2f, 2.0f }, DirectX::XMFLOAT3{ 0.0f, -1.0f, 0.0f });
        DirectX::XMFLOAT3 spUp{};
        LocalLightSystem::BuildOrthonormalBasis(sp.direction, DirectX::XMFLOAT3{ 0.0f, 1.0f, 0.0f }, sp.right, spUp);
        sp.color = DirectX::XMFLOAT3{ 0.45f, 0.75f, 1.0f };
        sp.intensity = 90000.0f;
        sp.range = 14.0f;
        sp.sourceRadius = 0.10f;
        sp.innerConeAngle = DirectX::XMConvertToRadians(18.0f);
        sp.outerConeAngle = DirectX::XMConvertToRadians(36.0f);
        sp.castShadows = true;
        scene.lights.push_back(sp);

        CpuLocalLight ar{};
        ar.stableId = 1003;
        ar.type = LocalLightType::Area;
        ar.position = DirectX::XMFLOAT3{ 0.0f, 2.6f, 1.8f };
        ar.direction = LocalLightSystem::Normalize3(DirectX::XMFLOAT3{ 0.0f, -2.6f, -1.8f }, DirectX::XMFLOAT3{ 0.0f, -1.0f, 0.0f });
        ar.right = DirectX::XMFLOAT3{ 1.0f, 0.0f, 0.0f };
        ar.color = DirectX::XMFLOAT3{ 1.0f, 0.94f, 0.86f };
        ar.intensity = 80000.0f;
        ar.range = 14.0f;
        ar.halfWidth = 0.85f;
        ar.halfHeight = 0.55f;
        ar.sourceRadius = 0.85f;
        ar.castShadows = true;
        scene.lights.push_back(ar);
    }
    return scene;
}

MeshletScene::BuiltMeshletData MeshletScene::BuildMeshlets(const CpuSceneData& cpuScene) {
    BuiltMeshletData result{};
    result.materials = cpuScene.materials;

    struct PrimMeshletRange {
        uint32_t offset = 0;
        uint32_t count = 0;
    };
    std::vector<PrimMeshletRange> primRanges(cpuScene.primitives.size());

    // 1. Build meshlets once per unique local-space primitive.
    for (size_t primIdx = 0; primIdx < cpuScene.primitives.size(); ++primIdx) {
        const CpuPrimitiveMesh& prim = cpuScene.primitives[primIdx];
        if (prim.positions.empty() || prim.indices.empty()) {
            continue;
        }

        std::vector<MeshletVertex> packedVerts(prim.positions.size());
        for (size_t v = 0; v < prim.positions.size(); ++v) {
            packedVerts[v] = MeshletScene::PackVertex(
                prim.positions[v],
                prim.posOffset,
                prim.posScale,
                prim.normals[v],
                prim.tangents[v],
                prim.uv0[v],
                prim.uv1[v]);
        }

        std::vector<uint32_t> remap(packedVerts.size());
        const size_t uniqueVertices = meshopt_generateVertexRemap(
            remap.data(),
            prim.indices.data(),
            prim.indices.size(),
            packedVerts.data(),
            packedVerts.size(),
            sizeof(MeshletVertex));

        std::vector<uint32_t> remappedIndices(prim.indices.size());
        meshopt_remapIndexBuffer(
            remappedIndices.data(),
            prim.indices.data(),
            prim.indices.size(),
            remap.data());

        std::vector<MeshletVertex> remappedPacked(uniqueVertices);
        meshopt_remapVertexBuffer(
            remappedPacked.data(),
            packedVerts.data(),
            packedVerts.size(),
            sizeof(MeshletVertex),
            remap.data());

        std::vector<DirectX::XMFLOAT3> remappedPositions(uniqueVertices);
        meshopt_remapVertexBuffer(
            remappedPositions.data(),
            prim.positions.data(),
            prim.positions.size(),
            sizeof(DirectX::XMFLOAT3),
            remap.data());

        meshopt_optimizeVertexCache(
            remappedIndices.data(),
            remappedIndices.data(),
            remappedIndices.size(),
            uniqueVertices);
        meshopt_optimizeVertexFetchRemap(
            remap.data(),
            remappedIndices.data(),
            remappedIndices.size(),
            uniqueVertices);
        meshopt_remapIndexBuffer(
            remappedIndices.data(),
            remappedIndices.data(),
            remappedIndices.size(),
            remap.data());
        meshopt_remapVertexBuffer(
            remappedPacked.data(),
            remappedPacked.data(),
            uniqueVertices,
            sizeof(MeshletVertex),
            remap.data());
        meshopt_remapVertexBuffer(
            remappedPositions.data(),
            remappedPositions.data(),
            uniqueVertices,
            sizeof(DirectX::XMFLOAT3),
            remap.data());

        const uint32_t baseGlobalVertex = static_cast<uint32_t>(result.vertices.size());
        result.vertices.insert(result.vertices.end(), remappedPacked.begin(), remappedPacked.end());

        const size_t maxMeshlets = meshopt_buildMeshletsBound(
            remappedIndices.size(),
            kMaxMeshletVertices,
            kMaxMeshletTriangles);

        std::vector<meshopt_Meshlet> meshlets(maxMeshlets);
        std::vector<unsigned int> meshletVertices(maxMeshlets * kMaxMeshletVertices);
        std::vector<unsigned char> meshletTriangles(maxMeshlets * kMaxMeshletTriangles * 3);

        constexpr float kConeWeight = 0.5f;
        const size_t meshletCount = meshopt_buildMeshlets(
            meshlets.data(),
            meshletVertices.data(),
            meshletTriangles.data(),
            remappedIndices.data(),
            remappedIndices.size(),
            &remappedPositions[0].x,
            remappedPositions.size(),
            sizeof(DirectX::XMFLOAT3),
            kMaxMeshletVertices,
            kMaxMeshletTriangles,
            kConeWeight);

        meshlets.resize(meshletCount);
        const uint32_t primMeshletOffset = static_cast<uint32_t>(result.meshlets.size());
        result.meshlets.reserve(result.meshlets.size() + meshletCount);
        result.bounds.reserve(result.bounds.size() + meshletCount);

        for (size_t i = 0; i < meshletCount; ++i) {
            const meshopt_Meshlet& m = meshlets[i];

            meshopt_optimizeMeshlet(
                &meshletVertices[m.vertex_offset],
                &meshletTriangles[m.triangle_offset],
                m.triangle_count,
                m.vertex_count);

            const meshopt_Bounds b = meshopt_computeMeshletBounds(
                &meshletVertices[m.vertex_offset],
                &meshletTriangles[m.triangle_offset],
                m.triangle_count,
                &remappedPositions[0].x,
                remappedPositions.size(),
                sizeof(DirectX::XMFLOAT3));

            const uint32_t gpuVertOffset = static_cast<uint32_t>(result.meshletVertices.size());
            const uint32_t gpuTriOffset = static_cast<uint32_t>(result.meshletTriangles.size());

            for (uint32_t v = 0; v < m.vertex_count; ++v) {
                result.meshletVertices.push_back(baseGlobalVertex + meshletVertices[m.vertex_offset + v]);
            }

            for (uint32_t t = 0; t < m.triangle_count; ++t) {
                const uint32_t i0 = meshletTriangles[m.triangle_offset + t * 3 + 0];
                const uint32_t i1 = meshletTriangles[m.triangle_offset + t * 3 + 1];
                const uint32_t i2 = meshletTriangles[m.triangle_offset + t * 3 + 2];
                result.meshletTriangles.push_back(i0 | (i1 << 8u) | (i2 << 16u));
            }

            result.meshlets.push_back(GpuMeshlet{
                .vertexOffset = gpuVertOffset,
                .triangleOffset = gpuTriOffset,
                .vertexCount = m.vertex_count,
                .triangleCount = m.triangle_count,
                .materialIndex = prim.defaultMaterialIndex,
            });

            result.bounds.push_back(GpuMeshletBounds{
                .center = DirectX::XMFLOAT3{ b.center[0], b.center[1], b.center[2] },
                .radius = b.radius,
                .coneApex = DirectX::XMFLOAT3{ b.cone_apex[0], b.cone_apex[1], b.cone_apex[2] },
                .coneCutoff = b.cone_cutoff,
                .coneAxis = DirectX::XMFLOAT3{ b.cone_axis[0], b.cone_axis[1], b.cone_axis[2] },
                .pad = 0.0f,
            });
        }

        primRanges[primIdx] = PrimMeshletRange{
            .offset = primMeshletOffset,
            .count = static_cast<uint32_t>(meshletCount),
        };
    }

    // 2. Build InstanceData and partition MeshletInstances into 3 contiguous PSO passes (Opaque, AlphaMask, AlphaBlend).
    std::vector<MeshletInstance> opaqueList;
    std::vector<MeshletInstance> alphaMaskList;
    std::vector<MeshletInstance> alphaBlendList;

    DirectX::XMFLOAT3 minWorld{
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max()
    };
    DirectX::XMFLOAT3 maxWorld{
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest(),
        std::numeric_limits<float>::lowest()
    };

    result.instances.reserve(cpuScene.instances.size());
    for (const CpuInstance& cpuInst : cpuScene.instances) {
        const PrimMeshletRange range = primRanges[cpuInst.primitiveIndex];
        if (range.count == 0) {
            continue;
        }

        const CpuPrimitiveMesh& prim = cpuScene.primitives[cpuInst.primitiveIndex];
        const uint32_t matFlags = cpuScene.materials[cpuInst.materialIndex].flags;
        uint32_t instFlags = kInstanceFlagNone;
        if (cpuInst.flipWinding) {
            instFlags |= kInstanceFlagFlipWinding;
        }
        if ((matFlags & kMaterialFlagDoubleSided) != 0u) {
            instFlags |= kInstanceFlagDoubleSided;
        }
        {
            const auto& m = cpuInst.worldMatrix.m;
            const float sxSq = m[0][0] * m[0][0] + m[0][1] * m[0][1] + m[0][2] * m[0][2];
            const float sySq = m[1][0] * m[1][0] + m[1][1] * m[1][1] + m[1][2] * m[1][2];
            const float szSq = m[2][0] * m[2][0] + m[2][1] * m[2][1] + m[2][2] * m[2][2];
            const float r0r1 = m[0][0] * m[1][0] + m[0][1] * m[1][1] + m[0][2] * m[1][2];
            const float r0r2 = m[0][0] * m[2][0] + m[0][1] * m[2][1] + m[0][2] * m[2][2];
            const float r1r2 = m[1][0] * m[2][0] + m[1][1] * m[2][1] + m[1][2] * m[2][2];
            const float minScale = std::sqrt(std::max(std::min({ sxSq, sySq, szSq }), 0.0f));
            const float maxScaleSq = std::max({ sxSq, sySq, szSq });
            const float maxScale = std::sqrt(maxScaleSq);
            const float shearEps = maxScaleSq * 1e-3f + 1e-6f;
            const bool isOrthogonal =
                std::abs(r0r1) <= shearEps &&
                std::abs(r0r2) <= shearEps &&
                std::abs(r1r2) <= shearEps;
            if (isOrthogonal && (maxScale <= minScale * 1.01f)) {
                instFlags |= kInstanceFlagUniformScale;
            }
        }

        const uint32_t gpuInstIdx = static_cast<uint32_t>(result.instances.size());
        result.instances.push_back(InstanceData{
            .worldMatrix = cpuInst.worldMatrix,
            .normalMatrix = cpuInst.normalMatrix,
            .posOffset = prim.posOffset,
            .materialIndex = cpuInst.materialIndex,
            .posScale = prim.posScale,
            .flags = instFlags,
        });

        // Transform primitive AABB corners to compute world-space scene bounds.
        const DirectX::XMMATRIX worldMat = DirectX::XMLoadFloat4x4(&cpuInst.worldMatrix);
        for (uint32_t corner = 0; corner < 8u; ++corner) {
            const DirectX::XMFLOAT3 localCorner{
                prim.posOffset.x + ((corner & 1u) ? prim.posScale.x : 0.0f),
                prim.posOffset.y + ((corner & 2u) ? prim.posScale.y : 0.0f),
                prim.posOffset.z + ((corner & 4u) ? prim.posScale.z : 0.0f),
            };
            const DirectX::XMVECTOR wc = DirectX::XMVector3TransformCoord(
                DirectX::XMLoadFloat3(&localCorner), worldMat);
            DirectX::XMFLOAT3 wcf{};
            DirectX::XMStoreFloat3(&wcf, wc);
            minWorld.x = std::min(minWorld.x, wcf.x);
            minWorld.y = std::min(minWorld.y, wcf.y);
            minWorld.z = std::min(minWorld.z, wcf.z);
            maxWorld.x = std::max(maxWorld.x, wcf.x);
            maxWorld.y = std::max(maxWorld.y, wcf.y);
            maxWorld.z = std::max(maxWorld.z, wcf.z);
        }

        std::vector<MeshletInstance>* targetList = &opaqueList;
        if ((matFlags & kMaterialFlagAlphaBlend) != 0u) {
            targetList = &alphaBlendList;
        } else if ((matFlags & kMaterialFlagAlphaMask) != 0u) {
            targetList = &alphaMaskList;
        }

        for (uint32_t m = 0; m < range.count; ++m) {
            targetList->push_back(MeshletInstance{
                .meshletIndex = range.offset + m,
                .instanceIndex = gpuInstIdx,
            });
            result.totalTriangleCount += result.meshlets[range.offset + m].triangleCount;
        }
    }

    result.opaqueMeshletCount = static_cast<uint32_t>(opaqueList.size());
    result.alphaMaskMeshletCount = static_cast<uint32_t>(alphaMaskList.size());
    result.alphaBlendMeshletCount = static_cast<uint32_t>(alphaBlendList.size());

    result.meshletInstances.reserve(opaqueList.size() + alphaMaskList.size() + alphaBlendList.size());
    result.meshletInstances.insert(result.meshletInstances.end(), opaqueList.begin(), opaqueList.end());
    result.meshletInstances.insert(result.meshletInstances.end(), alphaMaskList.begin(), alphaMaskList.end());
    result.meshletInstances.insert(result.meshletInstances.end(), alphaBlendList.begin(), alphaBlendList.end());

    if (!result.instances.empty()) {
        result.boundsCenter = DirectX::XMFLOAT3{
            0.5f * (minWorld.x + maxWorld.x),
            0.5f * (minWorld.y + maxWorld.y),
            0.5f * (minWorld.z + maxWorld.z),
        };
        const float dx = 0.5f * (maxWorld.x - minWorld.x);
        const float dy = 0.5f * (maxWorld.y - minWorld.y);
        const float dz = 0.5f * (maxWorld.z - minWorld.z);
        result.boundsRadius = std::max(std::sqrt(dx * dx + dy * dy + dz * dz), 0.01f);
    }

    return result;
}

bool MeshletScene::UploadBuffers(Dx12Context& dx12, const BuiltMeshletData& data) {
    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();
    if (!device || !allocator) {
        return false;
    }

    struct BufferUploadDesc {
        GpuBuffer* target;
        const void* srcData;
        uint32_t elementCount;
        uint32_t elementStride;
        const wchar_t* debugName;
    };

    const std::array<BufferUploadDesc, 8> uploads = { {
        { &m_verticesBuffer,         data.vertices.data(),         static_cast<uint32_t>(data.vertices.size()),         sizeof(MeshletVertex),    L"MeshletVerticesData" },
        { &m_meshletsBuffer,         data.meshlets.data(),         static_cast<uint32_t>(data.meshlets.size()),         sizeof(GpuMeshlet),       L"MeshletsBuffer" },
        { &m_meshletBoundsBuffer,    data.bounds.data(),           static_cast<uint32_t>(data.bounds.size()),           sizeof(GpuMeshletBounds), L"MeshletBoundsBuffer" },
        { &m_meshletVerticesBuffer,  data.meshletVertices.data(),  static_cast<uint32_t>(data.meshletVertices.size()),  sizeof(uint32_t),         L"MeshletVertexIndices" },
        { &m_meshletTrianglesBuffer, data.meshletTriangles.data(), static_cast<uint32_t>(data.meshletTriangles.size()), sizeof(uint32_t),         L"MeshletTriangleIndices" },
        { &m_materialsBuffer,        data.materials.data(),        static_cast<uint32_t>(data.materials.size()),        sizeof(MaterialData),     L"SceneMaterialsBuffer" },
        { &m_instancesBuffer,        data.instances.data(),        static_cast<uint32_t>(data.instances.size()),        sizeof(InstanceData),     L"SceneInstancesBuffer" },
        { &m_meshletInstancesBuffer, data.meshletInstances.data(), static_cast<uint32_t>(data.meshletInstances.size()), sizeof(MeshletInstance),  L"MeshletInstancesBuffer" },
    } };

    GpuUploader& uploader = dx12.GetGpuUploader();
    const bool useGpuUploadHeap = allocator->IsGPUUploadHeapSupported();

    const D3D12MA::ALLOCATION_DESC gpuUploadAllocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_GPU_UPLOAD,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    const D3D12MA::ALLOCATION_DESC defaultAllocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_DEFAULT,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };

    for (const auto& u : uploads) {
        const uint64_t byteSize = static_cast<uint64_t>(u.elementCount) * static_cast<uint64_t>(u.elementStride);
        if (byteSize == 0 || u.srcData == nullptr) {
            std::fprintf(stderr, "[DX12 ERROR] Cannot upload empty meshlet/material buffer.\n");
            return false;
        }

        const D3D12_RESOURCE_DESC1 bufDesc{
            .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
            .Alignment = 0,
            .Width = byteSize,
            .Height = 1,
            .DepthOrArraySize = 1,
            .MipLevels = 1,
            .Format = DXGI_FORMAT_UNKNOWN,
            .SampleDesc = { 1, 0 },
            .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            .Flags = D3D12_RESOURCE_FLAG_NONE,
            .SamplerFeedbackMipRegion = { 0, 0, 0 },
        };

        const uint32_t slot = dx12.AllocateBindlessSlot();
        if (slot == Dx12Context::kInvalidDescriptorIndex) {
            std::fprintf(stderr, "[DX12 ERROR] Bindless descriptor heap exhausted for meshlet/material SRV.\n");
            return false;
        }

        bool uploadedViaGpuUpload = false;
        if (useGpuUploadHeap) {
            const HRESULT hr = allocator->CreateResource3(
                &gpuUploadAllocDesc,
                &bufDesc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                nullptr,
                0,
                nullptr,
                &u.target->allocation,
                IID_NULL,
                nullptr);
            if (SUCCEEDED(hr)) {
                void* mapped = nullptr;
                const D3D12_RANGE readRange{ 0, 0 };
                if (SUCCEEDED(u.target->allocation->GetResource()->Map(0, &readRange, &mapped)) && mapped) {
                    std::memcpy(mapped, u.srcData, static_cast<size_t>(byteSize));
                    u.target->allocation->GetResource()->Unmap(0, nullptr);
                    uploadedViaGpuUpload = true;
                } else {
                    u.target->allocation.Reset();
                }
            }
        }
        if (!uploadedViaGpuUpload) {
            const HRESULT hr = allocator->CreateResource3(
                &defaultAllocDesc,
                &bufDesc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                nullptr,
                0,
                nullptr,
                &u.target->allocation,
                IID_NULL,
                nullptr);
            if (FAILED(hr)) {
                std::fprintf(stderr, "[DX12 ERROR] CreateResource3(meshlet buffer) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
                dx12.FreeBindlessSlot(slot);
                return false;
            }
            if (!uploader.UploadBuffer(u.target->allocation->GetResource(), u.srcData, byteSize)) {
                dx12.FreeBindlessSlot(slot);
                return false;
            }
        }
        u.target->allocation->SetName(u.debugName);
        u.target->allocation->GetResource()->SetName(u.debugName);

        u.target->srvIndex = slot;

        const D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{
            .Format = DXGI_FORMAT_UNKNOWN,
            .ViewDimension = D3D12_SRV_DIMENSION_BUFFER,
            .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            .Buffer = {
                .FirstElement = 0,
                .NumElements = u.elementCount,
                .StructureByteStride = u.elementStride,
                .Flags = D3D12_BUFFER_SRV_FLAG_NONE,
            },
        };
        device->CreateShaderResourceView(
            u.target->allocation->GetResource(),
            &srvDesc,
            dx12.GetBindlessCpuHandle(slot));
    }

    return true;
}

bool MeshletScene::CreatePipelines(Dx12Context& dx12) {
    const std::filesystem::path exeDir = GetExecutableDir();
    if (exeDir.empty()) {
        std::fprintf(stderr, "[DX12 ERROR] Failed to determine executable directory.\n");
        return false;
    }

    const std::filesystem::path shaderDir = exeDir / L"shaders";
    std::vector<uint8_t> asBytecode;
    std::vector<uint8_t> msBytecode;
    std::vector<uint8_t> psOpaqueBytecode;
    std::vector<uint8_t> psAlphaMaskBytecode;
    std::vector<uint8_t> psAlphaBlendBytecode;
    if (!ReadShaderBytecode(shaderDir / L"meshlet.as.dxil", asBytecode) ||
        !ReadShaderBytecode(shaderDir / L"meshlet.ms.dxil", msBytecode) ||
        !ReadShaderBytecode(shaderDir / L"meshlet.ps.dxil", psOpaqueBytecode) ||
        !ReadShaderBytecode(shaderDir / L"meshlet.alphamask.ps.dxil", psAlphaMaskBytecode) ||
        !ReadShaderBytecode(shaderDir / L"meshlet.alphablend.ps.dxil", psAlphaBlendBytecode)) {
        return false;
    }

    if (!CreateMeshletPipelineState(
            dx12,
            asBytecode,
            msBytecode,
            psOpaqueBytecode,
            false,
            L"MeshletOpaquePSO",
            m_opaquePipelineState)) {
        return false;
    }

    if (!CreateMeshletPipelineState(
            dx12,
            asBytecode,
            msBytecode,
            psAlphaMaskBytecode,
            false,
            L"MeshletAlphaMaskPSO",
            m_alphaMaskPipelineState)) {
        return false;
    }

    if (!CreateMeshletPipelineState(
            dx12,
            asBytecode,
            msBytecode,
            psAlphaBlendBytecode,
            true,
            L"MeshletAlphaBlendPSO",
            m_alphaBlendPipelineState)) {
        return false;
    }

    return true;
}
