#include "SunAtmosphere.hpp"

#include "DepthBuffer.hpp"
#include "Dx12Context.hpp"
#include "HdrPipeline.hpp"
#include "SceneConstants.hpp"

#include <d3dx12.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>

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

} // namespace

SunAtmosphere::~SunAtmosphere() {
    m_transmittanceLutPso.Reset();
    m_skyViewLutPso.Reset();
    m_skySunPso.Reset();
    m_lutAllocation.Reset();
    m_skyViewLutAllocation.Reset();
}

bool SunAtmosphere::Initialize(Dx12Context& dx12) {
    if (m_initialized) {
        return true;
    }
    if (!dx12.GetDevice() || !dx12.GetAllocator()) {
        return false;
    }

    m_transmittanceUavIndex = Dx12Context::kInvalidDescriptorIndex;
    m_transmittanceSrvIndex = Dx12Context::kInvalidDescriptorIndex;
    m_lutLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    m_lutDirty = true;

    m_skyViewLutUavIndex = Dx12Context::kInvalidDescriptorIndex;
    m_skyViewLutSrvIndex = Dx12Context::kInvalidDescriptorIndex;
    m_skyViewLutLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    m_skyViewLutDirty = true;

    if (!CreateLutResource(dx12) || !CreatePipelines(dx12)) {
        Shutdown(dx12);
        return false;
    }

    m_initialized = true;
    return true;
}

void SunAtmosphere::Shutdown(Dx12Context& dx12) {
    if (m_transmittanceUavIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_transmittanceUavIndex);
        m_transmittanceUavIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    if (m_transmittanceSrvIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_transmittanceSrvIndex);
        m_transmittanceSrvIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    if (m_skyViewLutUavIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_skyViewLutUavIndex);
        m_skyViewLutUavIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    if (m_skyViewLutSrvIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_skyViewLutSrvIndex);
        m_skyViewLutSrvIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    m_lutAllocation.Reset();
    m_skyViewLutAllocation.Reset();
    m_transmittanceLutPso.Reset();
    m_skyViewLutPso.Reset();
    m_skySunPso.Reset();
    m_lutLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    m_skyViewLutLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    m_lutDirty = true;
    m_skyViewLutDirty = true;
    m_initialized = false;
}

void SunAtmosphere::SetAtmosphereScales(float rayleighScale, float mieScale, float ozoneScale) noexcept {
    const float safeRayleigh = std::max(0.0f, rayleighScale);
    const float safeMie = std::max(0.0f, mieScale);
    const float safeOzone = std::max(0.0f, ozoneScale);
    if (safeRayleigh != m_rayleighScale || safeMie != m_mieScale || safeOzone != m_ozoneScale) {
        m_rayleighScale = safeRayleigh;
        m_mieScale = safeMie;
        m_ozoneScale = safeOzone;
        m_lutDirty = true;
        m_skyViewLutDirty = true;
    }
}

bool SunAtmosphere::CreateLutResource(Dx12Context& dx12) {
    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();

    const D3D12_RESOURCE_DESC1 lutDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        .Alignment = 0,
        .Width = kTransmittanceLutWidth,
        .Height = kTransmittanceLutHeight,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = kTransmittanceLutFormat,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN,
        .Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    const D3D12MA::ALLOCATION_DESC allocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_DEFAULT,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };

    const HRESULT hr = allocator->CreateResource3(
        &allocDesc,
        &lutDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &m_lutAllocation,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreateResource3(TransmittanceLUT) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        return false;
    }
    m_lutAllocation->SetName(L"AtmosphereTransmittanceLUT");
    m_lutAllocation->GetResource()->SetName(L"AtmosphereTransmittanceLUT");

    m_transmittanceUavIndex = dx12.AllocateBindlessSlot();
    if (m_transmittanceUavIndex == Dx12Context::kInvalidDescriptorIndex) {
        std::fprintf(stderr, "[DX12 ERROR] Bindless descriptor heap exhausted for Transmittance LUT UAV.\n");
        return false;
    }
    const D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{
        .Format = kTransmittanceLutFormat,
        .ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D,
        .Texture2D = { .MipSlice = 0, .PlaneSlice = 0 },
    };
    device->CreateUnorderedAccessView(
        m_lutAllocation->GetResource(),
        nullptr,
        &uavDesc,
        dx12.GetBindlessCpuHandle(m_transmittanceUavIndex));

    m_transmittanceSrvIndex = dx12.AllocateBindlessSlot();
    if (m_transmittanceSrvIndex == Dx12Context::kInvalidDescriptorIndex) {
        std::fprintf(stderr, "[DX12 ERROR] Bindless descriptor heap exhausted for Transmittance LUT SRV.\n");
        return false;
    }
    const D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{
        .Format = kTransmittanceLutFormat,
        .ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D,
        .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        .Texture2D = {
            .MostDetailedMip = 0,
            .MipLevels = 1,
            .PlaneSlice = 0,
            .ResourceMinLODClamp = 0.0f,
        },
    };
    device->CreateShaderResourceView(
        m_lutAllocation->GetResource(),
        &srvDesc,
        dx12.GetBindlessCpuHandle(m_transmittanceSrvIndex));

    const D3D12_RESOURCE_DESC1 skyViewDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        .Alignment = 0,
        .Width = kSkyViewLutWidth,
        .Height = kSkyViewLutHeight,
        .DepthOrArraySize = 2,
        .MipLevels = 1,
        .Format = kSkyViewLutFormat,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN,
        .Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };
    const HRESULT skyHr = allocator->CreateResource3(
        &allocDesc,
        &skyViewDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &m_skyViewLutAllocation,
        IID_NULL,
        nullptr);
    if (FAILED(skyHr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreateResource3(SkyViewLUT) failed (0x%08lX)\n", static_cast<unsigned long>(skyHr));
        return false;
    }
    m_skyViewLutAllocation->SetName(L"AtmosphereSkyViewLUT");
    m_skyViewLutAllocation->GetResource()->SetName(L"AtmosphereSkyViewLUT");

    m_skyViewLutUavIndex = dx12.AllocateBindlessSlot();
    if (m_skyViewLutUavIndex == Dx12Context::kInvalidDescriptorIndex) {
        std::fprintf(stderr, "[DX12 ERROR] Bindless descriptor heap exhausted for Sky-View LUT UAV.\n");
        return false;
    }
    const D3D12_UNORDERED_ACCESS_VIEW_DESC skyUavDesc{
        .Format = kSkyViewLutFormat,
        .ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
        .Texture2DArray = {
            .MipSlice = 0,
            .FirstArraySlice = 0,
            .ArraySize = 2,
            .PlaneSlice = 0,
        },
    };
    device->CreateUnorderedAccessView(
        m_skyViewLutAllocation->GetResource(),
        nullptr,
        &skyUavDesc,
        dx12.GetBindlessCpuHandle(m_skyViewLutUavIndex));

    m_skyViewLutSrvIndex = dx12.AllocateBindlessSlot();
    if (m_skyViewLutSrvIndex == Dx12Context::kInvalidDescriptorIndex) {
        std::fprintf(stderr, "[DX12 ERROR] Bindless descriptor heap exhausted for Sky-View LUT SRV.\n");
        return false;
    }
    const D3D12_SHADER_RESOURCE_VIEW_DESC skySrvDesc{
        .Format = kSkyViewLutFormat,
        .ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        .Texture2DArray = {
            .MostDetailedMip = 0,
            .MipLevels = 1,
            .FirstArraySlice = 0,
            .ArraySize = 2,
            .PlaneSlice = 0,
            .ResourceMinLODClamp = 0.0f,
        },
    };
    device->CreateShaderResourceView(
        m_skyViewLutAllocation->GetResource(),
        &skySrvDesc,
        dx12.GetBindlessCpuHandle(m_skyViewLutSrvIndex));

    return true;
}

bool SunAtmosphere::CreatePipelines(Dx12Context& dx12) {
    const std::filesystem::path exeDir = GetExecutableDir();
    if (exeDir.empty()) {
        std::fprintf(stderr, "[DX12 ERROR] Failed to determine executable directory for SunAtmosphere shaders.\n");
        return false;
    }

    const std::filesystem::path shaderDir = exeDir / L"shaders";
    std::vector<uint8_t> lutCsBytecode;
    std::vector<uint8_t> skyViewCsBytecode;
    std::vector<uint8_t> skyMsBytecode;
    std::vector<uint8_t> skyPsBytecode;
    if (!ReadShaderBytecode(shaderDir / L"transmittance_lut.cs.dxil", lutCsBytecode) ||
        !ReadShaderBytecode(shaderDir / L"sky_view_lut.cs.dxil", skyViewCsBytecode) ||
        !ReadShaderBytecode(shaderDir / L"sky_sun.ms.dxil", skyMsBytecode) ||
        !ReadShaderBytecode(shaderDir / L"sky_sun.ps.dxil", skyPsBytecode)) {
        return false;
    }

    ID3D12Device16* device = dx12.GetDevice();
    ID3D12RootSignature* rootSignature = dx12.GetUniversalRootSignature();

    {
        struct alignas(void*) ComputePipelineStateStream {
            CD3DX12_PIPELINE_STATE_STREAM_ROOT_SIGNATURE pRootSignature;
            CD3DX12_PIPELINE_STATE_STREAM_CS CS;
        } psoStream{
            .pRootSignature = rootSignature,
            .CS = D3D12_SHADER_BYTECODE{ lutCsBytecode.data(), lutCsBytecode.size() },
        };

        const D3D12_PIPELINE_STATE_STREAM_DESC streamDesc{
            .SizeInBytes = sizeof(psoStream),
            .pPipelineStateSubobjectStream = &psoStream,
        };

        const HRESULT hr = device->CreatePipelineState(&streamDesc, IID_PPV_ARGS(&m_transmittanceLutPso));
        if (FAILED(hr)) {
            std::fprintf(stderr, "[DX12 ERROR] CreatePipelineState(TransmittanceLutComputePSO) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
            return false;
        }
        m_transmittanceLutPso->SetName(L"TransmittanceLutComputePSO");
    }

    {
        struct alignas(void*) ComputePipelineStateStream {
            CD3DX12_PIPELINE_STATE_STREAM_ROOT_SIGNATURE pRootSignature;
            CD3DX12_PIPELINE_STATE_STREAM_CS CS;
        } psoStream{
            .pRootSignature = rootSignature,
            .CS = D3D12_SHADER_BYTECODE{ skyViewCsBytecode.data(), skyViewCsBytecode.size() },
        };

        const D3D12_PIPELINE_STATE_STREAM_DESC streamDesc{
            .SizeInBytes = sizeof(psoStream),
            .pPipelineStateSubobjectStream = &psoStream,
        };

        const HRESULT hr = device->CreatePipelineState(&streamDesc, IID_PPV_ARGS(&m_skyViewLutPso));
        if (FAILED(hr)) {
            std::fprintf(stderr, "[DX12 ERROR] CreatePipelineState(SkyViewLutComputePSO) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
            return false;
        }
        m_skyViewLutPso->SetName(L"SkyViewLutComputePSO");
    }

    {
        CD3DX12_DEPTH_STENCIL_DESC depthStencilDesc(CD3DX12_DEFAULT{});
        depthStencilDesc.DepthEnable = TRUE;
        depthStencilDesc.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        depthStencilDesc.DepthFunc = D3D12_COMPARISON_FUNC_EQUAL;
        depthStencilDesc.StencilEnable = FALSE;

        CD3DX12_BLEND_DESC blendDesc(CD3DX12_DEFAULT{});
        CD3DX12_RASTERIZER_DESC rasterizerDesc(CD3DX12_DEFAULT{});
        rasterizerDesc.CullMode = D3D12_CULL_MODE_NONE;

        D3D12_RT_FORMAT_ARRAY rtFormats{};
        rtFormats.NumRenderTargets = 1;
        rtFormats.RTFormats[0] = HdrPipeline::kHdrFormat;

        struct alignas(void*) SkySunPipelineStateStream {
            CD3DX12_PIPELINE_STATE_STREAM_ROOT_SIGNATURE pRootSignature;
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
            .pRootSignature = rootSignature,
            .MS = D3D12_SHADER_BYTECODE{ skyMsBytecode.data(), skyMsBytecode.size() },
            .PS = D3D12_SHADER_BYTECODE{ skyPsBytecode.data(), skyPsBytecode.size() },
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

        const HRESULT hr = device->CreatePipelineState(&streamDesc, IID_PPV_ARGS(&m_skySunPso));
        if (FAILED(hr)) {
            std::fprintf(stderr, "[DX12 ERROR] CreatePipelineState(SkySunMeshPSO) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
            return false;
        }
        m_skySunPso->SetName(L"SkySunMeshPSO");
    }

    return true;
}

void SunAtmosphere::EnsureTransmittanceLut(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature) {
    if (!m_initialized || !m_lutDirty || !m_lutAllocation || !m_transmittanceLutPso) {
        return;
    }

    const bool fromUndefined = (m_lutLayout == D3D12_BARRIER_LAYOUT_UNDEFINED);
    const D3D12_TEXTURE_BARRIER toUavBarrier{
        .SyncBefore = fromUndefined ? D3D12_BARRIER_SYNC_NONE : D3D12_BARRIER_SYNC_PIXEL_SHADING,
        .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        .AccessBefore = fromUndefined ? D3D12_BARRIER_ACCESS_NO_ACCESS : D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        .LayoutBefore = m_lutLayout,
        .LayoutAfter = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        .pResource = m_lutAllocation->GetResource(),
        .Subresources = {
            .IndexOrFirstMipLevel = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            .NumMipLevels = 0,
            .FirstArraySlice = 0,
            .NumArraySlices = 0,
            .FirstPlane = 0,
            .NumPlanes = 0,
        },
        .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
    };
    const D3D12_BARRIER_GROUP toUavGroup{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 1,
        .pTextureBarriers = &toUavBarrier,
    };
    commandList->Barrier(1, &toUavGroup);
    m_lutLayout = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;

    const TransmittanceLutRootConstants rootConstants{
        .lutUavIndex = m_transmittanceUavIndex,
        .width = kTransmittanceLutWidth,
        .height = kTransmittanceLutHeight,
        .rayleighScale = m_rayleighScale,
        .mieScale = m_mieScale,
        .ozoneScale = m_ozoneScale,
        .reserved = {},
    };

    commandList->SetComputeRootSignature(rootSignature);
    commandList->SetPipelineState(m_transmittanceLutPso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &rootConstants, 0);
    commandList->Dispatch((kTransmittanceLutWidth + 7u) / 8u, (kTransmittanceLutHeight + 7u) / 8u, 1);

    const D3D12_TEXTURE_BARRIER toSrvBarrier{
        .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        .SyncAfter = D3D12_BARRIER_SYNC_PIXEL_SHADING,
        .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        .LayoutBefore = m_lutLayout,
        .LayoutAfter = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        .pResource = m_lutAllocation->GetResource(),
        .Subresources = {
            .IndexOrFirstMipLevel = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            .NumMipLevels = 0,
            .FirstArraySlice = 0,
            .NumArraySlices = 0,
            .FirstPlane = 0,
            .NumPlanes = 0,
        },
        .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
    };
    const D3D12_BARRIER_GROUP toSrvGroup{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 1,
        .pTextureBarriers = &toSrvBarrier,
    };
    commandList->Barrier(1, &toSrvGroup);
    m_lutLayout = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
    m_lutDirty = false;
    m_skyViewLutDirty = true;
}

void SunAtmosphere::EnsureSkyViewLut(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    uint32_t sceneCbvIndex,
    float cameraPosY,
    const SunLightSettings& sunSettings) {
    if (!m_initialized || !m_skyViewLutAllocation || !m_skyViewLutPso) {
        return;
    }

    const float altitudeKm = std::clamp(std::max(cameraPosY, 2.0f) * 0.001f, 0.002f, 99.0f);
    const float observerRadiusKm = 6360.0f + altitudeKm;
    const DirectX::XMFLOAT3 sunDir = sunSettings.ComputeDirection();
    const float sunLux = std::max(0.0f, sunSettings.illuminanceLux);
    const DirectX::XMFLOAT3 sunCol{
        std::max(0.0f, sunSettings.color.x),
        std::max(0.0f, sunSettings.color.y),
        std::max(0.0f, sunSettings.color.z),
    };
    const float sunRadius = std::clamp(sunSettings.angularRadius, 1e-4f, 0.25f);

    auto diff = [](float a, float b) noexcept { return std::abs(a - b) > 1e-6f; };
    const bool paramsChanged =
        m_skyViewLutDirty ||
        diff(observerRadiusKm, m_lastObserverRadiusKm) ||
        diff(sunDir.x, m_lastSunDir.x) || diff(sunDir.y, m_lastSunDir.y) || diff(sunDir.z, m_lastSunDir.z) ||
        diff(sunLux, m_lastSunIlluminance) ||
        diff(sunCol.x, m_lastSunColor.x) || diff(sunCol.y, m_lastSunColor.y) || diff(sunCol.z, m_lastSunColor.z) ||
        diff(sunRadius, m_lastSunAngularRadius) ||
        diff(m_rayleighScale, m_lastSkyRayleighScale) ||
        diff(m_mieScale, m_lastSkyMieScale) ||
        diff(m_ozoneScale, m_lastSkyOzoneScale);
    if (!paramsChanged) {
        return;
    }

    const bool fromUndefined = (m_skyViewLutLayout == D3D12_BARRIER_LAYOUT_UNDEFINED);
    const D3D12_TEXTURE_BARRIER toUavBarrier{
        .SyncBefore = fromUndefined ? D3D12_BARRIER_SYNC_NONE : D3D12_BARRIER_SYNC_PIXEL_SHADING,
        .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        .AccessBefore = fromUndefined ? D3D12_BARRIER_ACCESS_NO_ACCESS : D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        .LayoutBefore = m_skyViewLutLayout,
        .LayoutAfter = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        .pResource = m_skyViewLutAllocation->GetResource(),
        .Subresources = {
            .IndexOrFirstMipLevel = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            .NumMipLevels = 0,
            .FirstArraySlice = 0,
            .NumArraySlices = 0,
            .FirstPlane = 0,
            .NumPlanes = 0,
        },
        .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
    };
    const D3D12_BARRIER_GROUP toUavGroup{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 1,
        .pTextureBarriers = &toUavBarrier,
    };
    commandList->Barrier(1, &toUavGroup);
    m_skyViewLutLayout = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;

    const SkySunRootConstants rootConstants{
        .sceneCbvIndex = sceneCbvIndex,
        .skyViewLutIndex = m_skyViewLutUavIndex,
        .reserved = {},
    };

    commandList->SetComputeRootSignature(rootSignature);
    commandList->SetPipelineState(m_skyViewLutPso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &rootConstants, 0);
    commandList->Dispatch((kSkyViewLutWidth + 7u) / 8u, (kSkyViewLutHeight + 7u) / 8u, 1);

    const D3D12_TEXTURE_BARRIER toSrvBarrier{
        .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        .SyncAfter = D3D12_BARRIER_SYNC_PIXEL_SHADING,
        .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        .LayoutBefore = m_skyViewLutLayout,
        .LayoutAfter = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        .pResource = m_skyViewLutAllocation->GetResource(),
        .Subresources = {
            .IndexOrFirstMipLevel = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            .NumMipLevels = 0,
            .FirstArraySlice = 0,
            .NumArraySlices = 0,
            .FirstPlane = 0,
            .NumPlanes = 0,
        },
        .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
    };
    const D3D12_BARRIER_GROUP toSrvGroup{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 1,
        .pTextureBarriers = &toSrvBarrier,
    };
    commandList->Barrier(1, &toSrvGroup);
    m_skyViewLutLayout = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;

    m_lastObserverRadiusKm = observerRadiusKm;
    m_lastSunDir = sunDir;
    m_lastSunIlluminance = sunLux;
    m_lastSunColor = sunCol;
    m_lastSunAngularRadius = sunRadius;
    m_lastSkyRayleighScale = m_rayleighScale;
    m_lastSkyMieScale = m_mieScale;
    m_lastSkyOzoneScale = m_ozoneScale;
    m_skyViewLutDirty = false;
}

void SunAtmosphere::RenderSkySun(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    uint32_t sceneCbvIndex) const {
    if (!m_initialized || !m_skySunPso) {
        return;
    }

    const SkySunRootConstants rootConstants{
        .sceneCbvIndex = sceneCbvIndex,
        .skyViewLutIndex = m_skyViewLutSrvIndex,
        .reserved = {},
    };

    commandList->SetGraphicsRootSignature(rootSignature);
    commandList->SetPipelineState(m_skySunPso.Get());
    commandList->SetGraphicsRoot32BitConstants(0, 16, &rootConstants, 0);
    commandList->DispatchMesh(1, 1, 1);
}
