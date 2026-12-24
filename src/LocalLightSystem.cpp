#include "LocalLightSystem.hpp"

#include "Camera.hpp"
#include "Dx12Context.hpp"

#include <d3dx12.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

struct alignas(16) LocalLightCullConstants {
    DirectX::XMFLOAT4X4 view;
    DirectX::XMFLOAT4X4 proj;
    uint32_t screenWidth;
    uint32_t screenHeight;
    uint32_t tileCountX;
    uint32_t tileCountY;
    float zNear;
    float proj00;
    float proj11;
    uint32_t localLightCount;
    uint32_t localLightsSrvIndex;
    uint32_t sliceCount;
    float clusterZMin;
    float clusterInvLogZRange;
    uint32_t hzbMipSrvIndex;
    uint32_t hzbMipWidth;
    uint32_t hzbMipHeight;
    uint32_t hzbMipShift;
};
static_assert((sizeof(LocalLightCullConstants) % 16) == 0);

constexpr uint32_t kAlignedCullCbSize =
    (sizeof(LocalLightCullConstants) + D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT - 1u) &
    ~(D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT - 1u);

struct LocalLightCullRootConstants {
    uint32_t cullCbvIndex;
    uint32_t clusterMasksUavIndex;
    uint32_t reserved[14];
};
static_assert(sizeof(LocalLightCullRootConstants) == 16 * sizeof(uint32_t));

struct alignas(16) LocalShadowAssignConstants {
    std::array<DirectX::XMFLOAT4, 6> frustumPlanes{};
    DirectX::XMFLOAT3 camPos{};
    float deltaSeconds = 0.0f;
    DirectX::XMFLOAT3 camFwd{};
    uint32_t localLightCount = 0u;
    uint32_t enableShadows = 0u;
    uint32_t invalidateAll = 0u;
    uint32_t maxShadowViews = 0u;
    uint32_t max1024Views = 0u;
    uint32_t max512Views = 0u;
    uint32_t max256Views = 0u;
    float maxShadowDistance = 0.0f;
    float fadeStartRatio = 0.0f;
    float tier1024Dist = 0.0f;
    float tier512Dist = 0.0f;
    float tier256Dist = 0.0f;
    uint32_t frameIndex = 0u;
    uint32_t lruCooldownFrames = 30u;
    float frustumPadScale = 1.45f;
    float frustumPadAdd = 5.0f;
    uint32_t pad0 = 0u;
};
static_assert((sizeof(LocalShadowAssignConstants) % 16) == 0);

constexpr uint32_t kAlignedAssignCbSize =
    (sizeof(LocalShadowAssignConstants) + D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT - 1u) &
    ~(D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT - 1u);

struct GpuShadowCacheEntry {
    uint32_t viewOffset = UINT32_MAX;
    uint32_t viewCount = 0u;
    uint32_t pageTableOffset = UINT32_MAX;
    uint32_t pageTableCount = 0u;
    uint32_t virtualSize = 0u;
    float shadowWeight = 0.0f;
    uint32_t lastSeenFrame = 0u;
    uint32_t flags = 0u;
    DirectX::XMFLOAT3 prevPos{};
    float prevRange = 0.0f;
    DirectX::XMFLOAT3 prevDir{};
    uint32_t pad0 = 0u;
};
static_assert(sizeof(GpuShadowCacheEntry) == 64);

constexpr uint32_t kAssignStatsUintCount = 8u;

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
        std::fprintf(stderr, "[LOCAL LIGHTS ERROR] Failed to open shader: %s\n", filePath.string().c_str());
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size <= 0) {
        return false;
    }
    outBytes.resize(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    return static_cast<bool>(file.read(reinterpret_cast<char*>(outBytes.data()), size));
}

bool IsSphereInCameraFrustum(
    const std::array<DirectX::XMFLOAT4, 6>& planes,
    const DirectX::XMFLOAT3& center,
    float radius) noexcept {
    for (const DirectX::XMFLOAT4& p : planes) {
        const float dist = p.x * center.x + p.y * center.y + p.z * center.z + p.w;
        if (dist < -radius) {
            return false;
        }
    }
    return true;
}

float ComputeLightFluxApprox(const CpuLocalLight& light) noexcept {
    const float maxCol = std::max({ light.color.x, light.color.y, light.color.z, 0.0f });
    const float c = std::max(0.1f, (light.color.x + light.color.y + light.color.z) * (1.0f / 3.0f) * 0.5f + maxCol * 0.5f);
    switch (light.type) {
    case LocalLightType::Point:
        return light.intensity * c * 4.0f * DirectX::XM_PI;
    case LocalLightType::Spot:
        return light.intensity * c * 2.0f * DirectX::XM_PI * (1.0f - std::cos(std::clamp(light.outerConeAngle, 0.05f, 1.5f)));
    case LocalLightType::Area:
        return light.intensity * c * (4.0f * light.halfWidth * light.halfHeight) * DirectX::XM_PI;
    }
    return 0.0f;
}

bool LightMovedOrChanged(
    const CpuLocalLight& light,
    float prevRange,
    const DirectX::XMFLOAT3& prevPos,
    const DirectX::XMFLOAT3& prevDir,
    uint32_t prevVirtualSize,
    uint32_t newVirtualSize) noexcept {
    if (prevVirtualSize != newVirtualSize) {
        return true;
    }
    const float dx = light.position.x - prevPos.x;
    const float dy = light.position.y - prevPos.y;
    const float dz = light.position.z - prevPos.z;
    if (dx * dx + dy * dy + dz * dz > 1e-6f) {
        return true;
    }
    if (std::abs(light.range - prevRange) > 1e-3f) {
        return true;
    }
    if (light.type != LocalLightType::Point) {
        if (LocalLightSystem::Dot3(light.direction, prevDir) < 0.99999f) {
            return true;
        }
    }
    return false;
}

uint32_t ComputePageTableCountForLight(LocalLightType type, uint32_t virtualSize) noexcept {
    const uint32_t clamped = std::clamp(virtualSize, 128u, 1024u);
    const uint32_t pagesPerAxis = std::max(1u, clamped / 128u);
    const uint32_t pagesPerFace = pagesPerAxis * pagesPerAxis;
    return (type == LocalLightType::Point) ? (6u * pagesPerFace) : pagesPerFace;
}

} // namespace

LocalLightSystem::~LocalLightSystem() {
    for (uint32_t i = 0; i < kFrameCount; ++i) {
        if (m_lightsAlloc[i] && m_lightsMapped[i]) {
            m_lightsAlloc[i]->GetResource()->Unmap(0, nullptr);
            m_lightsMapped[i] = nullptr;
        }
        if (m_lightBoundsAlloc[i] && m_lightBoundsMapped[i]) {
            m_lightBoundsAlloc[i]->GetResource()->Unmap(0, nullptr);
            m_lightBoundsMapped[i] = nullptr;
        }
        if (m_shadowViewsAlloc[i] && m_shadowViewsMapped[i]) {
            m_shadowViewsAlloc[i]->GetResource()->Unmap(0, nullptr);
            m_shadowViewsMapped[i] = nullptr;
        }
        if (m_cullCbAlloc[i] && m_cullCbMapped[i]) {
            m_cullCbAlloc[i]->GetResource()->Unmap(0, nullptr);
            m_cullCbMapped[i] = nullptr;
        }
        m_lightsAlloc[i].Reset();
        m_lightBoundsAlloc[i].Reset();
        m_shadowViewsAlloc[i].Reset();
        m_cullCbAlloc[i].Reset();
    }
}

bool LocalLightSystem::Initialize(Dx12Context& dx12, uint32_t screenWidth, uint32_t screenHeight) {
    if (m_initialized) {
        return true;
    }
    m_lightsGpuSrvIndex = Dx12Context::kInvalidDescriptorIndex;
    m_lightBoundsGpuSrvIndex = Dx12Context::kInvalidDescriptorIndex;
    m_shadowViewsGpuSrvIndex = Dx12Context::kInvalidDescriptorIndex;
    m_cullCbvIndices.fill(Dx12Context::kInvalidDescriptorIndex);
    m_slotUsed.assign(kMaxLocalShadowViews, 0u);
    m_pageTableUsed.assign(kLocalVirtualPages, 0u);

    if (!CreateStaticResources(dx12) ||
        !CreateClusterBuffers(dx12, screenWidth, screenHeight) ||
        !CreatePipeline(dx12)) {
        Shutdown(dx12);
        return false;
    }

    m_initialized = true;
    std::fprintf(
        stderr,
        "[LOCAL LIGHTS] Initialized 3D clustered grid (max %u lights, max %u shadow views, %u compact PT slots, %ux%ux%u clusters of %ux%u px, 256-bit masks).\n",
        kMaxLocalLights, kMaxLocalShadowViews, kLocalVirtualPages, m_tileCountX, m_tileCountY, kClusterSlices, kTileSize, kTileSize);
    return true;
}

bool LocalLightSystem::Resize(Dx12Context& dx12, uint32_t screenWidth, uint32_t screenHeight) {
    if (!m_initialized) {
        return false;
    }
    return CreateClusterBuffers(dx12, screenWidth, screenHeight);
}

void LocalLightSystem::Shutdown(Dx12Context& dx12) {
    ReleaseClusterBuffers(dx12);

    if (m_lightsGpuSrvIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_lightsGpuSrvIndex);
        m_lightsGpuSrvIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    if (m_lightsGpuUavIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_lightsGpuUavIndex);
        m_lightsGpuUavIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    m_lightsGpuAlloc.Reset();
    m_lightsGpuSync = D3D12_BARRIER_SYNC_NONE;
    m_lightsGpuAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;

    if (m_lightBoundsGpuSrvIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_lightBoundsGpuSrvIndex);
        m_lightBoundsGpuSrvIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    m_lightBoundsGpuAlloc.Reset();
    m_lightBoundsGpuSync = D3D12_BARRIER_SYNC_NONE;
    m_lightBoundsGpuAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;

    if (m_shadowViewsGpuSrvIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_shadowViewsGpuSrvIndex);
        m_shadowViewsGpuSrvIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    if (m_shadowViewsGpuUavIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_shadowViewsGpuUavIndex);
        m_shadowViewsGpuUavIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    m_shadowViewsGpuAlloc.Reset();
    m_shadowViewsGpuSync = D3D12_BARRIER_SYNC_NONE;
    m_shadowViewsGpuAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;

    if (m_shadowCacheGpuUavIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_shadowCacheGpuUavIndex);
        m_shadowCacheGpuUavIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    m_shadowCacheGpuAlloc.Reset();
    m_shadowCacheGpuSync = D3D12_BARRIER_SYNC_NONE;
    m_shadowCacheGpuAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;

    if (m_assignStatsGpuUavIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_assignStatsGpuUavIndex);
        m_assignStatsGpuUavIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    m_assignStatsGpuAlloc.Reset();
    m_assignStatsGpuSync = D3D12_BARRIER_SYNC_NONE;
    m_assignStatsGpuAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;

    if (m_assignStatsReadbackAlloc && m_assignStatsReadbackMapped) {
        const D3D12_RANGE zeroRange{ 0, 0 };
        m_assignStatsReadbackAlloc->GetResource()->Unmap(0, &zeroRange);
        m_assignStatsReadbackMapped = nullptr;
    }
    m_assignStatsReadbackAlloc.Reset();
    m_assignStatsValid.fill(false);

    for (uint32_t i = 0; i < kFrameCount; ++i) {
        if (m_assignCbvIndices[i] != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(m_assignCbvIndices[i]);
            m_assignCbvIndices[i] = Dx12Context::kInvalidDescriptorIndex;
        }
        if (m_assignCbAlloc[i] && m_assignCbMapped[i]) {
            m_assignCbAlloc[i]->GetResource()->Unmap(0, nullptr);
            m_assignCbMapped[i] = nullptr;
        }
        m_assignCbAlloc[i].Reset();
        if (m_lightsAlloc[i] && m_lightsMapped[i]) {
            m_lightsAlloc[i]->GetResource()->Unmap(0, nullptr);
            m_lightsMapped[i] = nullptr;
        }
        m_lightsAlloc[i].Reset();

        if (m_lightBoundsAlloc[i] && m_lightBoundsMapped[i]) {
            m_lightBoundsAlloc[i]->GetResource()->Unmap(0, nullptr);
            m_lightBoundsMapped[i] = nullptr;
        }
        m_lightBoundsAlloc[i].Reset();

        if (m_shadowViewsAlloc[i] && m_shadowViewsMapped[i]) {
            m_shadowViewsAlloc[i]->GetResource()->Unmap(0, nullptr);
            m_shadowViewsMapped[i] = nullptr;
        }
        m_shadowViewsAlloc[i].Reset();

        if (m_cullCbvIndices[i] != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(m_cullCbvIndices[i]);
            m_cullCbvIndices[i] = Dx12Context::kInvalidDescriptorIndex;
        }
        if (m_cullCbAlloc[i] && m_cullCbMapped[i]) {
            m_cullCbAlloc[i]->GetResource()->Unmap(0, nullptr);
            m_cullCbMapped[i] = nullptr;
        }
        m_cullCbAlloc[i].Reset();
    }

    m_clusterCullPso.Reset();
    m_shadowAssignPso.Reset();
    m_cachedSlots.clear();
    m_slotUsed.clear();
    m_pageTableUsed.clear();
    m_frameCounter = 0;
    m_activeLightCount = 0;
    m_activeViewCount = 0;
    m_hasPrevQuality = false;
    m_prevShadowQuality = ShadowQuality::Off;
    m_stats = {};
    m_initialized = false;
}

bool LocalLightSystem::CreateStaticResources(Dx12Context& dx12) {
    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();

    const D3D12_HEAP_TYPE uploadHeap = allocator->IsGPUUploadHeapSupported()
        ? D3D12_HEAP_TYPE_GPU_UPLOAD
        : D3D12_HEAP_TYPE_UPLOAD;
    const D3D12MA::ALLOCATION_DESC allocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = uploadHeap,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };

    const D3D12_RESOURCE_DESC1 lightsDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = static_cast<uint64_t>(kMaxLocalLights) * sizeof(GpuLocalLight),
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    const D3D12_RESOURCE_DESC1 viewsDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = static_cast<uint64_t>(kMaxLocalShadowViews) * sizeof(EternaLocalShadowView),
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    const D3D12_RESOURCE_DESC1 cbDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = kAlignedCullCbSize,
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    const D3D12MA::ALLOCATION_DESC defaultAllocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_DEFAULT,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    D3D12_RESOURCE_DESC1 lightsGpuDesc = lightsDesc;
    lightsGpuDesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (FAILED(allocator->CreateResource3(
            &defaultAllocDesc, &lightsGpuDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
            &m_lightsGpuAlloc, IID_NULL, nullptr))) {
        return false;
    }
    m_lightsGpuAlloc->SetName(L"LocalLightsGpuBuffer");
    m_lightsGpuAlloc->GetResource()->SetName(L"LocalLightsGpuBuffer");
    m_lightsGpuSrvIndex = dx12.AllocateBindlessSlot();
    m_lightsGpuUavIndex = dx12.AllocateBindlessSlot();
    if (m_lightsGpuSrvIndex == Dx12Context::kInvalidDescriptorIndex ||
        m_lightsGpuUavIndex == Dx12Context::kInvalidDescriptorIndex) {
        return false;
    }
    const D3D12_SHADER_RESOURCE_VIEW_DESC lGpuSrv{
        .Format = DXGI_FORMAT_UNKNOWN,
        .ViewDimension = D3D12_SRV_DIMENSION_BUFFER,
        .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        .Buffer = { .FirstElement = 0, .NumElements = kMaxLocalLights, .StructureByteStride = sizeof(GpuLocalLight), .Flags = D3D12_BUFFER_SRV_FLAG_NONE },
    };
    const D3D12_UNORDERED_ACCESS_VIEW_DESC lGpuUav{
        .Format = DXGI_FORMAT_UNKNOWN,
        .ViewDimension = D3D12_UAV_DIMENSION_BUFFER,
        .Buffer = { .FirstElement = 0, .NumElements = kMaxLocalLights, .StructureByteStride = sizeof(GpuLocalLight), .CounterOffsetInBytes = 0, .Flags = D3D12_BUFFER_UAV_FLAG_NONE },
    };
    device->CreateShaderResourceView(m_lightsGpuAlloc->GetResource(), &lGpuSrv, dx12.GetBindlessCpuHandle(m_lightsGpuSrvIndex));
    device->CreateUnorderedAccessView(m_lightsGpuAlloc->GetResource(), nullptr, &lGpuUav, dx12.GetBindlessCpuHandle(m_lightsGpuUavIndex));
    m_lightsGpuSync = D3D12_BARRIER_SYNC_NONE;
    m_lightsGpuAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;

    const D3D12_RESOURCE_DESC1 boundsDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = static_cast<uint64_t>(kMaxLocalLights) * sizeof(DirectX::XMFLOAT4),
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };
    if (FAILED(allocator->CreateResource3(
            &defaultAllocDesc, &boundsDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
            &m_lightBoundsGpuAlloc, IID_NULL, nullptr))) {
        return false;
    }
    m_lightBoundsGpuAlloc->SetName(L"LocalLightBoundsGpuBuffer");
    m_lightBoundsGpuAlloc->GetResource()->SetName(L"LocalLightBoundsGpuBuffer");
    m_lightBoundsGpuSrvIndex = dx12.AllocateBindlessSlot();
    if (m_lightBoundsGpuSrvIndex == Dx12Context::kInvalidDescriptorIndex) {
        return false;
    }
    const D3D12_SHADER_RESOURCE_VIEW_DESC bGpuSrv{
        .Format = DXGI_FORMAT_UNKNOWN,
        .ViewDimension = D3D12_SRV_DIMENSION_BUFFER,
        .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        .Buffer = { .FirstElement = 0, .NumElements = kMaxLocalLights, .StructureByteStride = sizeof(DirectX::XMFLOAT4), .Flags = D3D12_BUFFER_SRV_FLAG_NONE },
    };
    device->CreateShaderResourceView(m_lightBoundsGpuAlloc->GetResource(), &bGpuSrv, dx12.GetBindlessCpuHandle(m_lightBoundsGpuSrvIndex));
    m_lightBoundsGpuSync = D3D12_BARRIER_SYNC_NONE;
    m_lightBoundsGpuAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;

    D3D12_RESOURCE_DESC1 viewsGpuDesc = viewsDesc;
    viewsGpuDesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (FAILED(allocator->CreateResource3(
            &defaultAllocDesc, &viewsGpuDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
            &m_shadowViewsGpuAlloc, IID_NULL, nullptr))) {
        return false;
    }
    m_shadowViewsGpuAlloc->SetName(L"LocalShadowViewsGpuBuffer");
    m_shadowViewsGpuAlloc->GetResource()->SetName(L"LocalShadowViewsGpuBuffer");
    m_shadowViewsGpuSrvIndex = dx12.AllocateBindlessSlot();
    m_shadowViewsGpuUavIndex = dx12.AllocateBindlessSlot();
    if (m_shadowViewsGpuSrvIndex == Dx12Context::kInvalidDescriptorIndex ||
        m_shadowViewsGpuUavIndex == Dx12Context::kInvalidDescriptorIndex) {
        return false;
    }
    const D3D12_SHADER_RESOURCE_VIEW_DESC vGpuSrv{
        .Format = DXGI_FORMAT_UNKNOWN,
        .ViewDimension = D3D12_SRV_DIMENSION_BUFFER,
        .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        .Buffer = { .FirstElement = 0, .NumElements = kMaxLocalShadowViews, .StructureByteStride = sizeof(EternaLocalShadowView), .Flags = D3D12_BUFFER_SRV_FLAG_NONE },
    };
    const D3D12_UNORDERED_ACCESS_VIEW_DESC vGpuUav{
        .Format = DXGI_FORMAT_UNKNOWN,
        .ViewDimension = D3D12_UAV_DIMENSION_BUFFER,
        .Buffer = { .FirstElement = 0, .NumElements = kMaxLocalShadowViews, .StructureByteStride = sizeof(EternaLocalShadowView), .CounterOffsetInBytes = 0, .Flags = D3D12_BUFFER_UAV_FLAG_NONE },
    };
    device->CreateShaderResourceView(m_shadowViewsGpuAlloc->GetResource(), &vGpuSrv, dx12.GetBindlessCpuHandle(m_shadowViewsGpuSrvIndex));
    device->CreateUnorderedAccessView(m_shadowViewsGpuAlloc->GetResource(), nullptr, &vGpuUav, dx12.GetBindlessCpuHandle(m_shadowViewsGpuUavIndex));
    m_shadowViewsGpuSync = D3D12_BARRIER_SYNC_NONE;
    m_shadowViewsGpuAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;

    // Persistent GPU shadow cache (1 entry per local light, 64 bytes each).
    const D3D12_RESOURCE_DESC1 cacheDesc = CD3DX12_RESOURCE_DESC1::Buffer(
        static_cast<uint64_t>(kMaxLocalLights) * sizeof(GpuShadowCacheEntry),
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (FAILED(allocator->CreateResource3(
            &defaultAllocDesc, &cacheDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
            &m_shadowCacheGpuAlloc, IID_NULL, nullptr))) {
        return false;
    }
    m_shadowCacheGpuAlloc->SetName(L"LocalShadowCacheGpuBuffer");
    m_shadowCacheGpuAlloc->GetResource()->SetName(L"LocalShadowCacheGpuBuffer");
    m_shadowCacheGpuUavIndex = dx12.AllocateBindlessSlot();
    if (m_shadowCacheGpuUavIndex == Dx12Context::kInvalidDescriptorIndex) {
        return false;
    }
    const D3D12_UNORDERED_ACCESS_VIEW_DESC cacheUav{
        .Format = DXGI_FORMAT_UNKNOWN,
        .ViewDimension = D3D12_UAV_DIMENSION_BUFFER,
        .Buffer = { .FirstElement = 0, .NumElements = kMaxLocalLights, .StructureByteStride = sizeof(GpuShadowCacheEntry), .CounterOffsetInBytes = 0, .Flags = D3D12_BUFFER_UAV_FLAG_NONE },
    };
    device->CreateUnorderedAccessView(m_shadowCacheGpuAlloc->GetResource(), nullptr, &cacheUav, dx12.GetBindlessCpuHandle(m_shadowCacheGpuUavIndex));
    m_shadowCacheGpuSync = D3D12_BARRIER_SYNC_NONE;
    m_shadowCacheGpuAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;

    // GPU assign stats + 1-frame-delayed READBACK buffer for overlay telemetry.
    const D3D12_RESOURCE_DESC1 statsGpuDesc = CD3DX12_RESOURCE_DESC1::Buffer(
        kAssignStatsUintCount * sizeof(uint32_t),
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    if (FAILED(allocator->CreateResource3(
            &defaultAllocDesc, &statsGpuDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
            &m_assignStatsGpuAlloc, IID_NULL, nullptr))) {
        return false;
    }
    m_assignStatsGpuAlloc->SetName(L"LocalShadowAssignStatsGpu");
    m_assignStatsGpuAlloc->GetResource()->SetName(L"LocalShadowAssignStatsGpu");
    m_assignStatsGpuUavIndex = dx12.AllocateBindlessSlot();
    if (m_assignStatsGpuUavIndex == Dx12Context::kInvalidDescriptorIndex) {
        return false;
    }
    const D3D12_UNORDERED_ACCESS_VIEW_DESC statsUav{
        .Format = DXGI_FORMAT_UNKNOWN,
        .ViewDimension = D3D12_UAV_DIMENSION_BUFFER,
        .Buffer = { .FirstElement = 0, .NumElements = kAssignStatsUintCount, .StructureByteStride = sizeof(uint32_t), .CounterOffsetInBytes = 0, .Flags = D3D12_BUFFER_UAV_FLAG_NONE },
    };
    device->CreateUnorderedAccessView(m_assignStatsGpuAlloc->GetResource(), nullptr, &statsUav, dx12.GetBindlessCpuHandle(m_assignStatsGpuUavIndex));
    m_assignStatsGpuSync = D3D12_BARRIER_SYNC_NONE;
    m_assignStatsGpuAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;

    const D3D12MA::ALLOCATION_DESC rbAllocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_READBACK,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    const uint64_t statsRbBytes = kFrameCount * kAssignStatsUintCount * sizeof(uint32_t);
    const D3D12_RESOURCE_DESC1 statsRbDesc = CD3DX12_RESOURCE_DESC1::Buffer(statsRbBytes);
    if (FAILED(allocator->CreateResource3(
            &rbAllocDesc, &statsRbDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
            &m_assignStatsReadbackAlloc, IID_NULL, nullptr))) {
        return false;
    }
    m_assignStatsReadbackAlloc->SetName(L"LocalShadowAssignStatsReadback");
    m_assignStatsReadbackAlloc->GetResource()->SetName(L"LocalShadowAssignStatsReadback");
    const D3D12_RANGE rbRange{ 0, static_cast<SIZE_T>(statsRbBytes) };
    if (FAILED(m_assignStatsReadbackAlloc->GetResource()->Map(0, &rbRange, reinterpret_cast<void**>(&m_assignStatsReadbackMapped))) ||
        !m_assignStatsReadbackMapped) {
        return false;
    }
    m_assignStatsValid.fill(false);

    const D3D12_RESOURCE_DESC1 assignCbDesc = CD3DX12_RESOURCE_DESC1::Buffer(kAlignedAssignCbSize);
    for (uint32_t i = 0; i < kFrameCount; ++i) {
        if (FAILED(allocator->CreateResource3(
                &allocDesc, &assignCbDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
                &m_assignCbAlloc[i], IID_NULL, nullptr))) {
            return false;
        }
        wchar_t aName[64];
        swprintf_s(aName, L"LocalShadowAssignCB_%u", i);
        m_assignCbAlloc[i]->GetResource()->SetName(aName);
        const D3D12_RANGE nr{ 0, 0 };
        if (FAILED(m_assignCbAlloc[i]->GetResource()->Map(0, &nr, reinterpret_cast<void**>(&m_assignCbMapped[i]))) ||
            !m_assignCbMapped[i]) {
            return false;
        }
        m_assignCbvIndices[i] = dx12.AllocateBindlessSlot();
        if (m_assignCbvIndices[i] == Dx12Context::kInvalidDescriptorIndex) {
            return false;
        }
        const D3D12_CONSTANT_BUFFER_VIEW_DESC cbvDesc{
            .BufferLocation = m_assignCbAlloc[i]->GetResource()->GetGPUVirtualAddress(),
            .SizeInBytes = kAlignedAssignCbSize,
        };
        device->CreateConstantBufferView(&cbvDesc, dx12.GetBindlessCpuHandle(m_assignCbvIndices[i]));
    }

    const D3D12_RANGE noRead{ 0, 0 };

    for (uint32_t i = 0; i < kFrameCount; ++i) {
        if (FAILED(allocator->CreateResource3(
                &allocDesc, &lightsDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
                &m_lightsAlloc[i], IID_NULL, nullptr))) {
            return false;
        }
        wchar_t name[64];
        swprintf_s(name, L"LocalLightsStaging_%u", i);
        m_lightsAlloc[i]->SetName(name);
        m_lightsAlloc[i]->GetResource()->SetName(name);
        if (FAILED(m_lightsAlloc[i]->GetResource()->Map(0, &noRead, reinterpret_cast<void**>(&m_lightsMapped[i])))) {
            return false;
        }

        if (FAILED(allocator->CreateResource3(
                &allocDesc, &boundsDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
                &m_lightBoundsAlloc[i], IID_NULL, nullptr))) {
            return false;
        }
        swprintf_s(name, L"LocalLightBoundsStaging_%u", i);
        m_lightBoundsAlloc[i]->SetName(name);
        m_lightBoundsAlloc[i]->GetResource()->SetName(name);
        if (FAILED(m_lightBoundsAlloc[i]->GetResource()->Map(0, &noRead, reinterpret_cast<void**>(&m_lightBoundsMapped[i])))) {
            return false;
        }

        if (FAILED(allocator->CreateResource3(
                &allocDesc, &viewsDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
                &m_shadowViewsAlloc[i], IID_NULL, nullptr))) {
            return false;
        }
        swprintf_s(name, L"LocalShadowViewsStaging_%u", i);
        m_shadowViewsAlloc[i]->SetName(name);
        m_shadowViewsAlloc[i]->GetResource()->SetName(name);
        if (FAILED(m_shadowViewsAlloc[i]->GetResource()->Map(0, &noRead, reinterpret_cast<void**>(&m_shadowViewsMapped[i])))) {
            return false;
        }

        if (FAILED(allocator->CreateResource3(
                &allocDesc, &cbDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
                &m_cullCbAlloc[i], IID_NULL, nullptr))) {
            return false;
        }
        swprintf_s(name, L"LocalLightCullCB_%u", i);
        m_cullCbAlloc[i]->SetName(name);
        m_cullCbAlloc[i]->GetResource()->SetName(name);
        if (FAILED(m_cullCbAlloc[i]->GetResource()->Map(0, &noRead, reinterpret_cast<void**>(&m_cullCbMapped[i])))) {
            return false;
        }
        m_cullCbvIndices[i] = dx12.AllocateBindlessSlot();
        if (m_cullCbvIndices[i] == Dx12Context::kInvalidDescriptorIndex) {
            return false;
        }
        const D3D12_CONSTANT_BUFFER_VIEW_DESC cbvDesc{
            .BufferLocation = m_cullCbAlloc[i]->GetResource()->GetGPUVirtualAddress(),
            .SizeInBytes = kAlignedCullCbSize,
        };
        device->CreateConstantBufferView(&cbvDesc, dx12.GetBindlessCpuHandle(m_cullCbvIndices[i]));
    }
    return true;
}

bool LocalLightSystem::CreateClusterBuffers(Dx12Context& dx12, uint32_t screenWidth, uint32_t screenHeight) {
    ReleaseClusterBuffers(dx12);

    m_screenWidth = std::max(1u, screenWidth);
    m_screenHeight = std::max(1u, screenHeight);
    m_tileCountX = (m_screenWidth + kTileSize - 1u) / kTileSize;
    m_tileCountY = (m_screenHeight + kTileSize - 1u) / kTileSize;
    const uint64_t totalClusters = static_cast<uint64_t>(m_tileCountX) * m_tileCountY * kClusterSlices;
    const uint64_t totalMaskWords = totalClusters * kMaskWordsPerCluster;

    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();
    const D3D12MA::ALLOCATION_DESC allocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_DEFAULT,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };

    const D3D12_RESOURCE_DESC1 masksDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = totalMaskWords * sizeof(uint32_t),
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };
    if (FAILED(allocator->CreateResource3(
            &allocDesc, &masksDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
            &m_clusterMasksAlloc, IID_NULL, nullptr))) {
        return false;
    }
    m_clusterMasksAlloc->SetName(L"LocalLightClusterMasks");
    m_clusterMasksAlloc->GetResource()->SetName(L"LocalLightClusterMasks");
    m_clusterMasksSrvIndex = dx12.AllocateBindlessSlot();
    m_clusterMasksUavIndex = dx12.AllocateBindlessSlot();
    if (m_clusterMasksSrvIndex == Dx12Context::kInvalidDescriptorIndex ||
        m_clusterMasksUavIndex == Dx12Context::kInvalidDescriptorIndex) {
        return false;
    }

    // Read as StructuredBuffer<uint4> (2 uint4 = 256 bits per cluster); write as RWStructuredBuffer<uint> in cull CS.
    const D3D12_SHADER_RESOURCE_VIEW_DESC cSrv{
        .Format = DXGI_FORMAT_UNKNOWN,
        .ViewDimension = D3D12_SRV_DIMENSION_BUFFER,
        .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        .Buffer = {
            .FirstElement = 0,
            .NumElements = static_cast<UINT>(totalMaskWords / 4u),
            .StructureByteStride = sizeof(uint32_t) * 4u,
            .Flags = D3D12_BUFFER_SRV_FLAG_NONE,
        },
    };
    const D3D12_UNORDERED_ACCESS_VIEW_DESC cUav{
        .Format = DXGI_FORMAT_UNKNOWN,
        .ViewDimension = D3D12_UAV_DIMENSION_BUFFER,
        .Buffer = {
            .FirstElement = 0,
            .NumElements = static_cast<UINT>(totalMaskWords),
            .StructureByteStride = sizeof(uint32_t),
            .CounterOffsetInBytes = 0,
            .Flags = D3D12_BUFFER_UAV_FLAG_NONE,
        },
    };
    device->CreateShaderResourceView(m_clusterMasksAlloc->GetResource(), &cSrv, dx12.GetBindlessCpuHandle(m_clusterMasksSrvIndex));
    device->CreateUnorderedAccessView(m_clusterMasksAlloc->GetResource(), nullptr, &cUav, dx12.GetBindlessCpuHandle(m_clusterMasksUavIndex));
    m_clusterMasksSync = D3D12_BARRIER_SYNC_NONE;
    m_clusterMasksAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;
    return true;
}

void LocalLightSystem::ReleaseClusterBuffers(Dx12Context& dx12) {
    if (m_clusterMasksSrvIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_clusterMasksSrvIndex);
        m_clusterMasksSrvIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    if (m_clusterMasksUavIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_clusterMasksUavIndex);
        m_clusterMasksUavIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    m_clusterMasksAlloc.Reset();
}

bool LocalLightSystem::CreatePipeline(Dx12Context& dx12) {
    auto createCsPso = [&](const std::filesystem::path& path, const wchar_t* name, Microsoft::WRL::ComPtr<ID3D12PipelineState>& outPso) -> bool {
        std::vector<uint8_t> bytecode;
        if (!ReadShaderBytecode(path, bytecode)) {
            return false;
        }
        struct alignas(void*) Stream {
            CD3DX12_PIPELINE_STATE_STREAM_ROOT_SIGNATURE pRootSignature;
            CD3DX12_PIPELINE_STATE_STREAM_CS CS;
        } stream{
            .pRootSignature = dx12.GetUniversalRootSignature(),
            .CS = D3D12_SHADER_BYTECODE{ bytecode.data(), bytecode.size() },
        };
        const D3D12_PIPELINE_STATE_STREAM_DESC desc{
            .SizeInBytes = sizeof(stream),
            .pPipelineStateSubobjectStream = &stream,
        };
        if (FAILED(dx12.GetDevice()->CreatePipelineState(&desc, IID_PPV_ARGS(&outPso)))) {
            std::fprintf(stderr, "[LOCAL LIGHTS ERROR] CreatePipelineState(%ls) failed.\n", name);
            return false;
        }
        outPso->SetName(name);
        return true;
    };

    const std::filesystem::path shaderDir = GetExecutableDir() / L"shaders";
    return createCsPso(shaderDir / L"local_light_cull.cs.dxil", L"LocalLightClusterCullPSO", m_clusterCullPso) &&
        createCsPso(shaderDir / L"local_shadow_assign.cs.dxil", L"LocalShadowAssignPSO", m_shadowAssignPso);
}

uint32_t LocalLightSystem::AllocateContiguousViewSlots(uint32_t count, uint32_t maxViews) {
    const uint32_t limit = std::min(maxViews, kMaxLocalShadowViews);
    if (count == 0u || count > limit || m_slotUsed.size() < kMaxLocalShadowViews) {
        return UINT32_MAX;
    }
    for (uint32_t start = 0; start + count <= limit; ++start) {
        bool allFree = true;
        for (uint32_t j = 0; j < count; ++j) {
            if (m_slotUsed[start + j]) {
                allFree = false;
                start += j;
                break;
            }
        }
        if (allFree) {
            for (uint32_t j = 0; j < count; ++j) {
                m_slotUsed[start + j] = 1u;
            }
            return start;
        }
    }
    return UINT32_MAX;
}

void LocalLightSystem::FreeViewSlots(uint32_t offset, uint32_t count) {
    for (uint32_t j = 0; j < count && (offset + j) < m_slotUsed.size(); ++j) {
        m_slotUsed[offset + j] = 0u;
    }
}

uint32_t LocalLightSystem::AllocateContiguousPageTableSlots(uint32_t count) {
    if (count == 0u || count > kLocalVirtualPages || m_pageTableUsed.size() < kLocalVirtualPages) {
        return UINT32_MAX;
    }
    for (uint32_t start = 0; start + count <= kLocalVirtualPages; ++start) {
        bool allFree = true;
        for (uint32_t j = 0; j < count; ++j) {
            if (m_pageTableUsed[start + j]) {
                allFree = false;
                start += j;
                break;
            }
        }
        if (allFree) {
            for (uint32_t j = 0; j < count; ++j) {
                m_pageTableUsed[start + j] = 1u;
            }
            return start;
        }
    }
    return UINT32_MAX;
}

void LocalLightSystem::FreePageTableSlots(uint32_t offset, uint32_t count) {
    for (uint32_t j = 0; j < count && (offset + j) < m_pageTableUsed.size(); ++j) {
        m_pageTableUsed[offset + j] = 0u;
    }
}

LocalLightsSceneBindings LocalLightSystem::BeginFrame(
    uint32_t backBufferIndex,
    const Camera& camera,
    const std::vector<CpuLocalLight>& sceneLights,
    bool enableLocalLights,
    ShadowQuality localShadowQuality,
    bool enableFlashlight,
    float deltaSeconds,
    uint32_t& outLocalShadowViewsSrvIndex,
    uint32_t& outActiveLocalViewCount,
    bool& outInvalidateAllLocal) {
    outLocalShadowViewsSrvIndex = Dx12Context::kInvalidDescriptorIndex;
    outActiveLocalViewCount = 0u;
    outInvalidateAllLocal = false;
    m_stats = {};
    m_activeLightCount = 0u;
    m_activeViewCount = 0u;

    if (!m_initialized || !enableLocalLights) {
        if (!m_cachedSlots.empty()) {
            m_cachedSlots.clear();
            std::fill(m_slotUsed.begin(), m_slotUsed.end(), 0u);
            std::fill(m_pageTableUsed.begin(), m_pageTableUsed.end(), 0u);
            outInvalidateAllLocal = true;
        }
        return LocalLightsSceneBindings{};
    }

    const LocalShadowTierConfig localTier = GetLocalShadowTierConfig(localShadowQuality);
    const bool enableShadows = (localShadowQuality != ShadowQuality::Off && localTier.maxShadowViews > 0u);
    const bool qualityChanged = m_hasPrevQuality && (m_prevShadowQuality != localShadowQuality);
    if (!m_hasPrevQuality || qualityChanged) {
        m_cachedSlots.clear();
        std::fill(m_slotUsed.begin(), m_slotUsed.end(), 0u);
        std::fill(m_pageTableUsed.begin(), m_pageTableUsed.end(), 0u);
        outInvalidateAllLocal = true;
    }
    const bool isInitialShadowFrame = (!m_hasPrevQuality || qualityChanged);
    m_prevShadowQuality = localShadowQuality;
    m_hasPrevQuality = true;

    // Read 1-frame-delayed GPU shadow assign stats for overlay telemetry (zero CPU stalls).
    const uint32_t slot = backBufferIndex % kFrameCount;
    if (m_assignStatsValid[slot] && m_assignStatsReadbackMapped) {
        const uint32_t* statsPtr = reinterpret_cast<const uint32_t*>(
            m_assignStatsReadbackMapped + static_cast<size_t>(slot) * kAssignStatsUintCount * sizeof(uint32_t));
        m_stats.activeShadowLights = statsPtr[0];
        m_stats.activeShadowViews = statsPtr[1];
        m_stats.views1024 = statsPtr[2];
        m_stats.views512 = statsPtr[3];
        m_stats.views256 = statsPtr[4];
        m_stats.views128 = statsPtr[5];
        m_assignStatsValid[slot] = false;
    }

    m_currentFrameSlot = slot;
    ++m_frameCounter;

    const DirectX::XMFLOAT3 camPos = camera.GetPosition();
    const DirectX::XMFLOAT3 camFwd = Normalize3(camera.GetForward(), DirectX::XMFLOAT3{ 0.0f, 0.0f, 1.0f });
    DirectX::XMFLOAT3 camRight{}, camUp{};
    BuildOrthonormalBasis(camFwd, DirectX::XMFLOAT3{ 0.0f, 1.0f, 0.0f }, camRight, camUp);

    std::vector<CpuLocalLight> frameLights;
    frameLights.reserve(std::min<size_t>(sceneLights.size() + 1u, kMaxLocalLights));
    for (const CpuLocalLight& l : sceneLights) {
        if (frameLights.size() >= kMaxLocalLights) {
            break;
        }
        frameLights.push_back(l);
    }

    if (enableFlashlight && frameLights.size() < kMaxLocalLights) {
        CpuLocalLight flash{};
        flash.stableId = 0xFFFFFFFF00000001ull;
        flash.type = LocalLightType::Spot;
        flash.position = DirectX::XMFLOAT3{
            camPos.x + camRight.x * 0.15f - camUp.x * 0.12f,
            camPos.y + camRight.y * 0.15f - camUp.y * 0.12f,
            camPos.z + camRight.z * 0.15f - camUp.z * 0.12f,
        };
        flash.direction = camFwd;
        flash.right = camRight;
        flash.color = DirectX::XMFLOAT3{ 1.0f, 0.96f, 0.88f };
        flash.intensity = 150000.0f;
        flash.range = 30.0f;
        flash.sourceRadius = 0.05f;
        flash.innerConeAngle = DirectX::XMConvertToRadians(14.0f);
        flash.outerConeAngle = DirectX::XMConvertToRadians(28.0f);
        flash.castShadows = true;
        flash.dynamic = true;
        frameLights.push_back(flash);
    }

    m_activeLightCount = static_cast<uint32_t>(frameLights.size());
    std::array<GpuLocalLight, kMaxLocalLights> gpuLights{};
    std::array<DirectX::XMFLOAT4, kMaxLocalLights> gpuLightBounds{};
    std::array<EternaLocalShadowView, kMaxLocalShadowViews> gpuViews{};

    for (uint32_t i = 0; i < m_activeLightCount; ++i) {
        const CpuLocalLight& l = frameLights[i];
        DirectX::XMFLOAT3 r{}, u{};
        if (l.type == LocalLightType::Area) {
            BuildOrthonormalBasis(l.direction, Cross3(l.direction, l.right), r, u);
            r = Normalize3(l.right, r);
            u = Normalize3(Cross3(l.direction, r), u);
        } else {
            BuildOrthonormalBasis(l.direction, DirectX::XMFLOAT3{ 0.0f, 1.0f, 0.0f }, r, u);
        }
        float cosOuter = -1.0f;
        float invDeltaCos = 1.0f;
        if (l.type == LocalLightType::Spot) {
            ComputeSpotAngleParams(l.innerConeAngle, l.outerConeAngle, cosOuter, invDeltaCos);
        }
        uint32_t flags = static_cast<uint32_t>(l.type) & kLightTypeMask;
        if (l.castShadows && l.intensity > 0.0f) {
            flags |= kLightFlagCastShadows;
        }
        if (l.twoSided) {
            flags |= kLightFlagTwoSided;
        }
        if (l.dynamic) {
            flags |= kLightFlagDynamic;
        }
        const float hw = (l.type == LocalLightType::Area) ? std::max(0.05f, l.halfWidth) : 0.0f;
        const float hh = (l.type == LocalLightType::Area) ? std::max(0.05f, l.halfHeight) : 0.0f;
        const float safeRange = std::max(0.25f, l.range);
        const float maxCullDist = (l.type == LocalLightType::Area)
            ? (safeRange + std::sqrt(hw * hw + hh * hh))
            : safeRange;
        gpuLightBounds[i] = DirectX::XMFLOAT4{
            l.position.x,
            l.position.y,
            l.position.z,
            maxCullDist * maxCullDist,
        };
        gpuLights[i] = GpuLocalLight{
            .position = l.position,
            .range = safeRange,
            .color = l.color,
            .intensity = std::max(0.0f, l.intensity),
            .direction = Normalize3(l.direction, DirectX::XMFLOAT3{ 0.0f, -1.0f, 0.0f }),
            .sourceRadius = std::max(0.03f, l.sourceRadius),
            .right = r,
            .spotCosOuter = cosOuter,
            .up = u,
            .spotInvDeltaCos = invDeltaCos,
            .typeAndFlags = flags,
            .shadowViewOffset = UINT32_MAX,
            .shadowStrength = 0.0f,
            .halfDimsPacked = PackHalfDims(hw, hh),
        };

        if (l.type == LocalLightType::Point) ++m_stats.pointLights;
        else if (l.type == LocalLightType::Spot) ++m_stats.spotLights;
        else ++m_stats.areaLights;
    }
    m_stats.totalLights = m_activeLightCount;

    // 100% GPU-driven shadow view selection, priority sort, look-ahead frustum padding,
    // LRU cooldown caching, and EternaLocalShadowView construction run in LocalShadowAssignCS.
    const uint32_t maxViews = enableShadows ? std::min(localTier.maxShadowViews, kMaxLocalShadowViews) : 0u;
    m_activeViewCount = maxViews;

    std::array<DirectX::XMFLOAT4, 6> camPlanes{};
    camera.ExtractFrustumPlanes(camPlanes);

    LocalShadowAssignConstants assignCb{};
    assignCb.frustumPlanes = camPlanes;
    assignCb.camPos = camPos;
    assignCb.deltaSeconds = deltaSeconds;
    assignCb.camFwd = camFwd;
    assignCb.localLightCount = m_activeLightCount;
    assignCb.enableShadows = (enableShadows && m_activeLightCount > 0u && maxViews > 0u) ? 1u : 0u;
    assignCb.invalidateAll = (isInitialShadowFrame || outInvalidateAllLocal) ? 1u : 0u;
    assignCb.maxShadowViews = maxViews;
    assignCb.max1024Views = localTier.max1024Views;
    assignCb.max512Views = localTier.max512Views;
    assignCb.max256Views = localTier.max256Views;
    assignCb.maxShadowDistance = localTier.maxShadowDistance;
    assignCb.fadeStartRatio = localTier.fadeStartRatio;
    assignCb.tier1024Dist = localTier.tier1024Dist;
    assignCb.tier512Dist = localTier.tier512Dist;
    assignCb.tier256Dist = localTier.tier256Dist;
    assignCb.frameIndex = static_cast<uint32_t>(m_frameCounter);
    assignCb.lruCooldownFrames = 180u;
    assignCb.frustumPadScale = 1.45f;
    assignCb.frustumPadAdd = 5.0f;
    std::memcpy(m_assignCbMapped[slot], &assignCb, sizeof(assignCb));

    std::memcpy(m_lightsMapped[slot], gpuLights.data(), sizeof(GpuLocalLight) * std::max(1u, m_activeLightCount));
    std::memcpy(m_lightBoundsMapped[slot], gpuLightBounds.data(), sizeof(DirectX::XMFLOAT4) * std::max(1u, m_activeLightCount));

    DirectX::XMFLOAT4X4 viewMat{}, projMat{};
    DirectX::XMStoreFloat4x4(&viewMat, camera.GetViewMatrix());
    DirectX::XMStoreFloat4x4(&projMat, camera.GetProjectionMatrix());
    const float invLogZRange = ComputeClusterInvLogZRange();

    LocalLightCullConstants cb{};
    cb.view = viewMat;
    cb.proj = projMat;
    cb.screenWidth = m_screenWidth;
    cb.screenHeight = m_screenHeight;
    cb.tileCountX = m_tileCountX;
    cb.tileCountY = m_tileCountY;
    cb.zNear = camera.GetNearZ();
    cb.proj00 = projMat._11;
    cb.proj11 = projMat._22;
    cb.localLightCount = m_activeLightCount;
    cb.localLightsSrvIndex = m_lightsGpuSrvIndex;
    cb.sliceCount = kClusterSlices;
    cb.clusterZMin = kClusterZMin;
    cb.clusterInvLogZRange = invLogZRange;
    cb.hzbMipSrvIndex = UINT32_MAX;
    cb.hzbMipWidth = 0u;
    cb.hzbMipHeight = 0u;
    cb.hzbMipShift = 4u;
    std::memcpy(m_cullCbMapped[slot], &cb, sizeof(cb));

    outLocalShadowViewsSrvIndex = m_shadowViewsGpuSrvIndex;
    outActiveLocalViewCount = m_activeViewCount;

    uint32_t sceneFlags = kSceneFlagEnabled;
    if (enableShadows && m_activeViewCount > 0u) {
        sceneFlags |= kSceneFlagShadowsEnabled;
    }
    return LocalLightsSceneBindings{
        .localLightsSrvIndex = m_lightsGpuSrvIndex,
        .clusterLightMasksSrvIndex = m_clusterMasksSrvIndex,
        .localShadowViewsSrvIndex = m_shadowViewsGpuSrvIndex,
        .localLightBoundsSrvIndex = m_lightBoundsGpuSrvIndex,
        .localLightCount = m_activeLightCount,
        .tileCountX = m_tileCountX,
        .tileCountY = m_tileCountY,
        .clusterSliceCount = kClusterSlices,
        .flags = sceneFlags,
        .clusterZMin = kClusterZMin,
        .clusterZMax = kClusterZMax,
        .clusterInvLogZRange = invLogZRange,
    };
}

void LocalLightSystem::ExecuteClusterCull(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    uint32_t hzbMipSrvIndex,
    uint32_t hzbMipWidth,
    uint32_t hzbMipHeight,
    uint32_t hzbMipShift) {
    if (!m_initialized || m_tileCountX == 0u || m_tileCountY == 0u) {
        return;
    }

    // Patch HZB mip bindings into current frame's cull CB (still safe before ExecuteClusterCull dispatch).
    if (m_cullCbMapped[m_currentFrameSlot]) {
        auto* cb = reinterpret_cast<LocalLightCullConstants*>(m_cullCbMapped[m_currentFrameSlot]);
        cb->hzbMipSrvIndex = hzbMipSrvIndex;
        cb->hzbMipWidth = hzbMipWidth;
        cb->hzbMipHeight = hzbMipHeight;
        cb->hzbMipShift = hzbMipShift;
    }

    // Copy per-frame UPLOAD staging buffers into DEFAULT-heap VRAM buffers (zero PCIe reads on non-ReBAR GPUs!).
    const D3D12_BUFFER_BARRIER preCopyBarriers[3]{
        {
            .SyncBefore = m_lightsGpuSync,
            .SyncAfter = D3D12_BARRIER_SYNC_COPY,
            .AccessBefore = m_lightsGpuAccess,
            .AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST,
            .pResource = m_lightsGpuAlloc->GetResource(),
            .Offset = 0,
            .Size = UINT64_MAX,
        },
        {
            .SyncBefore = m_lightBoundsGpuSync,
            .SyncAfter = D3D12_BARRIER_SYNC_COPY,
            .AccessBefore = m_lightBoundsGpuAccess,
            .AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST,
            .pResource = m_lightBoundsGpuAlloc->GetResource(),
            .Offset = 0,
            .Size = UINT64_MAX,
        },
        {
            .SyncBefore = m_clusterMasksSync,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = m_clusterMasksAccess,
            .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .pResource = m_clusterMasksAlloc->GetResource(),
            .Offset = 0,
            .Size = UINT64_MAX,
        },
    };
    const D3D12_BARRIER_GROUP preCopyGroup{
        .Type = D3D12_BARRIER_TYPE_BUFFER,
        .NumBarriers = 3,
        .pBufferBarriers = preCopyBarriers,
    };
    commandList->Barrier(1, &preCopyGroup);

    if (m_activeLightCount > 0u) {
        commandList->CopyBufferRegion(
            m_lightsGpuAlloc->GetResource(), 0,
            m_lightsAlloc[m_currentFrameSlot]->GetResource(), 0,
            static_cast<UINT64>(m_activeLightCount) * sizeof(GpuLocalLight));
        commandList->CopyBufferRegion(
            m_lightBoundsGpuAlloc->GetResource(), 0,
            m_lightBoundsAlloc[m_currentFrameSlot]->GetResource(), 0,
            static_cast<UINT64>(m_activeLightCount) * sizeof(DirectX::XMFLOAT4));
    }

    // 100% GPU-driven local shadow slot/page-table assignment + EternaLocalShadowView generation.
    const D3D12_BUFFER_BARRIER preAssignBarriers[5]{
        {
            .SyncBefore = D3D12_BARRIER_SYNC_COPY,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST,
            .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .pResource = m_lightsGpuAlloc->GetResource(),
            .Offset = 0,
            .Size = UINT64_MAX,
        },
        {
            .SyncBefore = m_shadowViewsGpuSync,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = m_shadowViewsGpuAccess,
            .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .pResource = m_shadowViewsGpuAlloc->GetResource(),
            .Offset = 0,
            .Size = UINT64_MAX,
        },
        {
            .SyncBefore = m_shadowCacheGpuSync,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = m_shadowCacheGpuAccess,
            .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .pResource = m_shadowCacheGpuAlloc->GetResource(),
            .Offset = 0,
            .Size = UINT64_MAX,
        },
        {
            .SyncBefore = m_assignStatsGpuSync,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = m_assignStatsGpuAccess,
            .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .pResource = m_assignStatsGpuAlloc->GetResource(),
            .Offset = 0,
            .Size = UINT64_MAX,
        },
        {
            .SyncBefore = D3D12_BARRIER_SYNC_COPY,
            .SyncAfter = D3D12_BARRIER_SYNC_ALL_SHADING,
            .AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST,
            .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            .pResource = m_lightBoundsGpuAlloc->GetResource(),
            .Offset = 0,
            .Size = UINT64_MAX,
        },
    };
    const D3D12_BARRIER_GROUP preAssignGroup{
        .Type = D3D12_BARRIER_TYPE_BUFFER,
        .NumBarriers = 5,
        .pBufferBarriers = preAssignBarriers,
    };
    commandList->Barrier(1, &preAssignGroup);
    m_shadowCacheGpuSync = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
    m_shadowCacheGpuAccess = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;

    const uint32_t assignRc[16]{
        m_assignCbvIndices[m_currentFrameSlot],
        m_lightsGpuUavIndex,
        m_shadowViewsGpuUavIndex,
        m_shadowCacheGpuUavIndex,
        m_assignStatsGpuUavIndex,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    };
    commandList->SetComputeRootSignature(rootSignature);
    commandList->SetPipelineState(m_shadowAssignPso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, assignRc, 0);
    commandList->Dispatch(1, 1, 1);

    const D3D12_BUFFER_BARRIER postAssignBarriers[3]{
        {
            .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .SyncAfter = D3D12_BARRIER_SYNC_ALL_SHADING,
            .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            .pResource = m_lightsGpuAlloc->GetResource(),
            .Offset = 0,
            .Size = UINT64_MAX,
        },
        {
            .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .SyncAfter = D3D12_BARRIER_SYNC_ALL_SHADING,
            .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            .pResource = m_shadowViewsGpuAlloc->GetResource(),
            .Offset = 0,
            .Size = UINT64_MAX,
        },
        {
            .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .SyncAfter = D3D12_BARRIER_SYNC_COPY,
            .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .AccessAfter = D3D12_BARRIER_ACCESS_COPY_SOURCE,
            .pResource = m_assignStatsGpuAlloc->GetResource(),
            .Offset = 0,
            .Size = UINT64_MAX,
        },
    };
    const D3D12_BARRIER_GROUP postAssignGroup{
        .Type = D3D12_BARRIER_TYPE_BUFFER,
        .NumBarriers = 3,
        .pBufferBarriers = postAssignBarriers,
    };
    commandList->Barrier(1, &postAssignGroup);

    commandList->CopyBufferRegion(
        m_assignStatsReadbackAlloc->GetResource(),
        static_cast<UINT64>(m_currentFrameSlot) * kAssignStatsUintCount * sizeof(uint32_t),
        m_assignStatsGpuAlloc->GetResource(),
        0,
        kAssignStatsUintCount * sizeof(uint32_t));
    m_assignStatsValid[m_currentFrameSlot] = true;

    m_lightsGpuSync = D3D12_BARRIER_SYNC_ALL_SHADING;
    m_lightsGpuAccess = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
    m_lightBoundsGpuSync = D3D12_BARRIER_SYNC_ALL_SHADING;
    m_lightBoundsGpuAccess = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
    m_shadowViewsGpuSync = D3D12_BARRIER_SYNC_ALL_SHADING;
    m_shadowViewsGpuAccess = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
    m_assignStatsGpuSync = D3D12_BARRIER_SYNC_COPY;
    m_assignStatsGpuAccess = D3D12_BARRIER_ACCESS_COPY_SOURCE;

    const LocalLightCullRootConstants rc{
        .cullCbvIndex = m_cullCbvIndices[m_currentFrameSlot],
        .clusterMasksUavIndex = m_clusterMasksUavIndex,
        .reserved = {},
    };
    commandList->SetComputeRootSignature(rootSignature);
    commandList->SetPipelineState(m_clusterCullPso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &rc, 0);
    commandList->Dispatch(m_tileCountX, m_tileCountY, 1);

    const D3D12_BUFFER_BARRIER toSrv{
        .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_PIXEL_SHADING,
        .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        .pResource = m_clusterMasksAlloc->GetResource(),
        .Offset = 0,
        .Size = UINT64_MAX,
    };
    const D3D12_BARRIER_GROUP toSrvGroup{
        .Type = D3D12_BARRIER_TYPE_BUFFER,
        .NumBarriers = 1,
        .pBufferBarriers = &toSrv,
    };
    commandList->Barrier(1, &toSrvGroup);

    m_clusterMasksSync = D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_PIXEL_SHADING;
    m_clusterMasksAccess = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
}
