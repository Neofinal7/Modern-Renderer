#include "SceneConstants.hpp"

#include "Camera.hpp"
#include "Dx12Context.hpp"

#include <cstdio>
#include <cstring>

namespace {

constexpr UINT64 kAlignedConstantBufferSize =
    (sizeof(SceneConstantsData) + D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT - 1) &
    ~(static_cast<UINT64>(D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT) - 1);

} // namespace

SceneConstants::~SceneConstants() {
    for (auto& buf : m_buffers) {
        if (buf.allocation && buf.mapped) {
            buf.allocation->GetResource()->Unmap(0, nullptr);
            buf.mapped = nullptr;
        }
        buf.allocation.Reset();
    }
}

bool SceneConstants::Initialize(Dx12Context& dx12) {
    if (m_initialized) {
        return true;
    }

    m_cbvIndices.fill(Dx12Context::kInvalidDescriptorIndex);

    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();
    if (!device || !allocator) {
        return false;
    }

    const D3D12_HEAP_TYPE heapType = allocator->IsGPUUploadHeapSupported()
        ? D3D12_HEAP_TYPE_GPU_UPLOAD
        : D3D12_HEAP_TYPE_UPLOAD;

    const D3D12_RESOURCE_DESC1 bufferDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = kAlignedConstantBufferSize,
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    const D3D12MA::ALLOCATION_DESC allocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = heapType,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };

    for (uint32_t i = 0; i < kBufferCount; ++i) {
        const HRESULT hr = allocator->CreateResource3(
            &allocDesc,
            &bufferDesc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            nullptr,
            0,
            nullptr,
            &m_buffers[i].allocation,
            IID_NULL,
            nullptr);
        if (FAILED(hr)) {
            std::fprintf(stderr, "[DX12 ERROR] CreateResource3(SceneConstants_%u) failed (0x%08lX)\n", i, static_cast<unsigned long>(hr));
            Shutdown(dx12);
            return false;
        }

        wchar_t name[64];
        swprintf_s(name, L"SceneConstantsBuffer_%u", i);
        m_buffers[i].allocation->SetName(name);
        m_buffers[i].allocation->GetResource()->SetName(name);

        const D3D12_RANGE readRange{ 0, 0 };
        const HRESULT mapHr = m_buffers[i].allocation->GetResource()->Map(0, &readRange, &m_buffers[i].mapped);
        if (FAILED(mapHr)) {
            std::fprintf(stderr, "[DX12 ERROR] Map(SceneConstants_%u) failed (0x%08lX)\n", i, static_cast<unsigned long>(mapHr));
            Shutdown(dx12);
            return false;
        }

        const uint32_t slot = dx12.AllocateBindlessSlot();
        if (slot == Dx12Context::kInvalidDescriptorIndex) {
            std::fprintf(stderr, "[DX12 ERROR] Bindless descriptor heap exhausted for SceneConstants CBV.\n");
            Shutdown(dx12);
            return false;
        }
        m_cbvIndices[i] = slot;

        const D3D12_CONSTANT_BUFFER_VIEW_DESC cbvDesc{
            .BufferLocation = m_buffers[i].allocation->GetResource()->GetGPUVirtualAddress(),
            .SizeInBytes = static_cast<UINT>(kAlignedConstantBufferSize),
        };
        device->CreateConstantBufferView(&cbvDesc, dx12.GetBindlessCpuHandle(slot));
    }

    m_initialized = true;
    return true;
}

void SceneConstants::Shutdown(Dx12Context& dx12) {
    for (uint32_t i = 0; i < kBufferCount; ++i) {
        if (m_cbvIndices[i] != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(m_cbvIndices[i]);
            m_cbvIndices[i] = Dx12Context::kInvalidDescriptorIndex;
        }
        if (m_buffers[i].allocation && m_buffers[i].mapped) {
            m_buffers[i].allocation->GetResource()->Unmap(0, nullptr);
            m_buffers[i].mapped = nullptr;
        }
        m_buffers[i].allocation.Reset();
    }
    m_initialized = false;
}

void SceneConstants::Update(
    uint32_t bufferIndex,
    const Camera& camera,
    const SunLightSettings& sunSettings,
    const PhysicalCameraExposure& cameraExposure,
    uint32_t transmittanceLutSrvIndex,
    uint32_t linearClampSamplerIndex,
    const DirectX::XMFLOAT3& atmosphereScales,
    const EternaShadowSceneBindings& eternaShadowBindings,
    const LocalLightsSceneBindings& localLightBindings,
    const DirectX::XMMATRIX* viewProjOverride) noexcept {
    const uint32_t idx = bufferIndex % kBufferCount;
    if (!m_buffers[idx].mapped) {
        return;
    }

    SceneConstantsData data{};
    const DirectX::XMMATRIX viewProjMat = viewProjOverride ? *viewProjOverride : camera.GetViewProjectionMatrix();
    DirectX::XMStoreFloat4x4(&data.viewProj, viewProjMat);

    DirectX::XMVECTOR det{};
    const DirectX::XMMATRIX invViewProjMat = DirectX::XMMatrixInverse(&det, viewProjMat);
    DirectX::XMStoreFloat4x4(&data.invViewProj, invViewProjMat);

    const DirectX::XMFLOAT3 pos = camera.GetPosition();
    data.cameraPos = DirectX::XMFLOAT4{ pos.x, pos.y, pos.z, 1.0f };
    camera.ExtractFrustumPlanes(data.frustumPlanes);

    data.sun = DirectionalLightData{
        .sunDirection = sunSettings.ComputeDirection(),
        .sunIlluminanceLux = std::max(0.0f, sunSettings.illuminanceLux),
        .sunColor = DirectX::XMFLOAT3{
            std::max(0.0f, sunSettings.color.x),
            std::max(0.0f, sunSettings.color.y),
            std::max(0.0f, sunSettings.color.z),
        },
        .sunAngularRadius = std::clamp(sunSettings.angularRadius, 1e-4f, 0.25f),
    };

    const float ev100 = cameraExposure.GetEv100();
    data.ev100 = ev100;
    data.preExposure = PhysicalCameraExposure::ComputePreExposure(ev100);
    data.transmittanceLutSrvIndex = transmittanceLutSrvIndex;
    data.linearClampSamplerIndex = linearClampSamplerIndex;
    data.atmosphereScales = DirectX::XMFLOAT4{
        std::max(0.0f, atmosphereScales.x),
        std::max(0.0f, atmosphereScales.y),
        std::max(0.0f, atmosphereScales.z),
        0.0f,
    };
    data.eternaShadowCbvIndex = eternaShadowBindings.cbvIndex;
    data.eternaShadowPageTableSrvIndex = eternaShadowBindings.pageTableSrvIndex;
    data.eternaShadowPhysicalPoolSrvIndex = eternaShadowBindings.physicalPoolSrvIndex;
    data.eternaShadowFlags = eternaShadowBindings.flags;
    data.localLightsSrvIndex = localLightBindings.localLightsSrvIndex;
    data.clusterLightMasksSrvIndex = localLightBindings.clusterLightMasksSrvIndex;
    data.localShadowViewsSrvIndex = localLightBindings.localShadowViewsSrvIndex;
    data.localLightCount = localLightBindings.localLightCount;
    data.lightTileCountX = localLightBindings.tileCountX;
    data.lightTileCountY = localLightBindings.tileCountY;
    data.lightClusterSliceCount = localLightBindings.clusterSliceCount;
    data.localLightFlags = localLightBindings.flags;
    data.clusterZMin = localLightBindings.clusterZMin;
    data.clusterZMax = localLightBindings.clusterZMax;
    data.clusterInvLogZRange = localLightBindings.clusterInvLogZRange;
    data.localLightBoundsSrvIndex = localLightBindings.localLightBoundsSrvIndex;

    std::memcpy(m_buffers[idx].mapped, &data, sizeof(data));
}
