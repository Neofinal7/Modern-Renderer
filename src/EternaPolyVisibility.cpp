#include "EternaPolyVisibility.hpp"

#include "DepthBuffer.hpp"
#include "Dx12Context.hpp"
#include "DxrAoShadows.hpp"
#include "GpuProfiler.hpp"
#include "HdrPipeline.hpp"
#include "RestirGiReflections.hpp"
#include "ScreenSpaceAoShadows.hpp"
#include "ViewModes.hpp"
#include "EternaPolyCulling.hpp"
#include "EternaPolyScene.hpp"

#include <d3dx12.h>

#include <algorithm>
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
        std::fprintf(stderr, "[ETERNAPOLY ERROR] Failed to open shader binary: %s\n", filePath.string().c_str());
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size <= 0) {
        std::fprintf(stderr, "[ETERNAPOLY ERROR] Shader binary empty: %s\n", filePath.string().c_str());
        return false;
    }
    outBytes.resize(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(outBytes.data()), size)) {
        std::fprintf(stderr, "[ETERNAPOLY ERROR] Failed to read shader binary: %s\n", filePath.string().c_str());
        return false;
    }
    return true;
}

bool CreateComputePso(
    Dx12Context& dx12,
    const std::filesystem::path& csPath,
    const wchar_t* debugName,
    Microsoft::WRL::ComPtr<ID3D12PipelineState>& outPso) {
    std::vector<uint8_t> csBytes;
    if (!ReadShaderBytecode(csPath, csBytes)) {
        return false;
    }

    struct alignas(void*) ComputeStream {
        CD3DX12_PIPELINE_STATE_STREAM_ROOT_SIGNATURE pRootSignature;
        CD3DX12_PIPELINE_STATE_STREAM_CS CS;
    } stream{
        .pRootSignature = dx12.GetUniversalRootSignature(),
        .CS = D3D12_SHADER_BYTECODE{ csBytes.data(), csBytes.size() },
    };

    const D3D12_PIPELINE_STATE_STREAM_DESC streamDesc{
        .SizeInBytes = sizeof(stream),
        .pPipelineStateSubobjectStream = &stream,
    };
    const HRESULT hr = dx12.GetDevice()->CreatePipelineState(&streamDesc, IID_PPV_ARGS(&outPso));
    if (FAILED(hr)) {
        std::fprintf(stderr, "[ETERNAPOLY ERROR] CreatePipelineState(%ls) failed (0x%08lX)\n", debugName, static_cast<unsigned long>(hr));
        return false;
    }
    outPso->SetName(debugName);
    return true;
}

bool CreateMeshGraphicsPso(
    Dx12Context& dx12,
    const std::filesystem::path& msPath,
    const std::filesystem::path& psPath,
    const D3D12_RT_FORMAT_ARRAY& rtFormats,
    DXGI_FORMAT dsvFormat,
    bool depthWrite,
    D3D12_COMPARISON_FUNC depthFunc,
    bool alphaBlend,
    const wchar_t* debugName,
    Microsoft::WRL::ComPtr<ID3D12PipelineState>& outPso) {
    std::vector<uint8_t> msBytes;
    std::vector<uint8_t> psBytes;
    if (!ReadShaderBytecode(msPath, msBytes) || !ReadShaderBytecode(psPath, psBytes)) {
        return false;
    }

    CD3DX12_DEPTH_STENCIL_DESC depthDesc(CD3DX12_DEFAULT{});
    depthDesc.DepthEnable = TRUE;
    depthDesc.DepthWriteMask = depthWrite ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
    depthDesc.DepthFunc = depthFunc;
    depthDesc.StencilEnable = FALSE;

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

    CD3DX12_RASTERIZER_DESC rasterDesc(CD3DX12_DEFAULT{});
    rasterDesc.CullMode = D3D12_CULL_MODE_NONE; // Single-sided backface & FLIP_WINDING handled via SV_CullPrimitive

    struct alignas(void*) MeshStream {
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
    } stream{
        .pRootSignature = dx12.GetUniversalRootSignature(),
        .MS = D3D12_SHADER_BYTECODE{ msBytes.data(), msBytes.size() },
        .PS = D3D12_SHADER_BYTECODE{ psBytes.data(), psBytes.size() },
        .BlendState = blendDesc,
        .DepthStencilState = depthDesc,
        .DSVFormat = dsvFormat,
        .RasterizerState = rasterDesc,
        .RTVFormats = rtFormats,
        .SampleDesc = DXGI_SAMPLE_DESC{ 1, 0 },
        .SampleMask = UINT_MAX,
    };

    const D3D12_PIPELINE_STATE_STREAM_DESC streamDesc{
        .SizeInBytes = sizeof(stream),
        .pPipelineStateSubobjectStream = &stream,
    };
    const HRESULT hr = dx12.GetDevice()->CreatePipelineState(&streamDesc, IID_PPV_ARGS(&outPso));
    if (FAILED(hr)) {
        std::fprintf(stderr, "[ETERNAPOLY ERROR] CreatePipelineState(%ls) failed (0x%08lX)\n", debugName, static_cast<unsigned long>(hr));
        return false;
    }
    outPso->SetName(debugName);
    return true;
}

uint32_t ComputeGroups8(uint32_t pixels) noexcept {
    return (pixels + 7u) / 8u;
}

} // namespace

EternaPolyVisibility::~EternaPolyVisibility() {
    m_clearVisPso.Reset();
    m_hwVisOpaquePso.Reset();
    m_hwVisAlphaMaskPso.Reset();
    m_swRasterOpaquePso.Reset();
    m_resolveVisPso.Reset();
    m_resolveAndHzbPso.Reset();
    m_swDepthToDsvPso.Reset();
    m_visShadePso.Reset();
    m_visShadeLitPso.Reset();
    m_visShadeLitNoShadowPso.Reset();
    m_visGbufferPso.Reset();
    m_sunShadowMaskPso.Reset();
    m_deferredLightPso.Reset();
    m_deferredLightNoShadowPso.Reset();
    m_gbufA.allocation.Reset();
    m_gbufB.allocation.Reset();
    m_gbufC.allocation.Reset();
    m_sunShadowMask.allocation.Reset();
    m_alphaBlendPso.Reset();
    m_alphaBlendLitPso.Reset();
    m_hwVisRtvHeap.Reset();
    m_hwVisAllocation.Reset();
    m_swVisAllocation.Reset();
}

bool EternaPolyVisibility::Initialize(
    Dx12Context& dx12,
    const DepthBuffer& depthBuffer,
    uint32_t width,
    uint32_t height,
    bool supportsSwRaster) {
    Shutdown(dx12);

    m_supportsSwRaster = supportsSwRaster;

    const D3D12_DESCRIPTOR_HEAP_DESC rtvHeapDesc{
        .Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        .NumDescriptors = 1,
        .Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        .NodeMask = 0,
    };
    if (FAILED(dx12.GetDevice()->CreateDescriptorHeap(&rtvHeapDesc, IID_PPV_ARGS(&m_hwVisRtvHeap)))) {
        std::fprintf(stderr, "[ETERNAPOLY ERROR] Failed to create HwVisId RTV heap.\n");
        return false;
    }
    m_hwVisRtvHeap->SetName(L"EternaPolyHwVisRtvHeap");

    if (!CreateTargets(dx12, depthBuffer, width, height) || !CreatePipelines(dx12)) {
        Shutdown(dx12);
        return false;
    }

    m_initialized = true;
    return true;
}

bool EternaPolyVisibility::Resize(
    Dx12Context& dx12,
    const DepthBuffer& depthBuffer,
    uint32_t width,
    uint32_t height) {
    if (!m_initialized || width == 0 || height == 0) {
        return false;
    }
    if (width == m_width && height == m_height && m_hwVisAllocation) {
        return true;
    }

    ReleaseTargets(dx12);
    return CreateTargets(dx12, depthBuffer, width, height);
}

void EternaPolyVisibility::Shutdown(Dx12Context& dx12) {
    ReleaseTargets(dx12);

    m_clearVisPso.Reset();
    m_hwVisOpaquePso.Reset();
    m_hwVisAlphaMaskPso.Reset();
    m_swRasterOpaquePso.Reset();
    m_resolveVisPso.Reset();
    m_resolveAndHzbPso.Reset();
    m_swDepthToDsvPso.Reset();
    m_visShadePso.Reset();
    m_visShadeLitPso.Reset();
    m_visShadeLitNoShadowPso.Reset();
    m_visGbufferPso.Reset();
    m_sunShadowMaskPso.Reset();
    m_deferredLightPso.Reset();
    m_deferredLightNoShadowPso.Reset();
    m_gbufA.allocation.Reset();
    m_gbufB.allocation.Reset();
    m_gbufC.allocation.Reset();
    m_sunShadowMask.allocation.Reset();
    m_alphaBlendPso.Reset();
    m_alphaBlendLitPso.Reset();
    m_hwVisRtvHeap.Reset();

    m_supportsSwRaster = false;
    m_swClearedThisFrame = false;
    m_initialized = false;
}

void EternaPolyVisibility::ReleaseTargets(Dx12Context& dx12) {
    auto freeSlot = [&dx12](uint32_t& slot) {
        if (slot != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(slot);
            slot = Dx12Context::kInvalidDescriptorIndex;
        }
    };
    freeSlot(m_hwVisSrvIndex);
    freeSlot(m_hwVisUavIndex);
    freeSlot(m_swVisSrvIndex);
    freeSlot(m_swVisUavIndex);
    freeSlot(m_depthSrvIndex);

    auto releaseGbuf = [&](GbufferTarget& g) {
        freeSlot(g.srvIndex);
        freeSlot(g.uavIndex);
        g.allocation.Reset();
        g.layout = D3D12_BARRIER_LAYOUT_UNDEFINED;
        g.sync = D3D12_BARRIER_SYNC_NONE;
        g.access = D3D12_BARRIER_ACCESS_NO_ACCESS;
    };
    releaseGbuf(m_gbufA);
    releaseGbuf(m_gbufB);
    releaseGbuf(m_gbufC);
    releaseGbuf(m_sunShadowMask);

    m_hwVisAllocation.Reset();
    m_swVisAllocation.Reset();
    m_hwVisLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    m_hwVisSync = D3D12_BARRIER_SYNC_NONE;
    m_hwVisAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;
    m_swVisLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    m_swVisSync = D3D12_BARRIER_SYNC_NONE;
    m_swVisAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;
    m_width = 0;
    m_height = 0;
}

bool EternaPolyVisibility::CreateTargets(
    Dx12Context& dx12,
    const DepthBuffer& depthBuffer,
    uint32_t width,
    uint32_t height) {
    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();
    if (!device || !allocator) {
        return false;
    }

    const D3D12MA::ALLOCATION_DESC allocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_DEFAULT,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };

    // Hardware Visibility ID buffer (R32_UINT: RTV + UAV + SRV)
    const D3D12_RESOURCE_DESC1 hwDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        .Alignment = 0,
        .Width = width,
        .Height = height,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_R32_UINT,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN,
        .Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };
    if (FAILED(allocator->CreateResource3(
            &allocDesc, &hwDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
            &m_hwVisAllocation, IID_NULL, nullptr))) {
        std::fprintf(stderr, "[ETERNAPOLY ERROR] CreateResource3(HwVisIdTarget) failed.\n");
        return false;
    }
    m_hwVisAllocation->SetName(L"EternaPolyHwVisIdTarget");
    m_hwVisAllocation->GetResource()->SetName(L"EternaPolyHwVisIdTarget");

    const D3D12_RENDER_TARGET_VIEW_DESC rtvDesc{
        .Format = DXGI_FORMAT_R32_UINT,
        .ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D,
        .Texture2D = { .MipSlice = 0, .PlaneSlice = 0 },
    };
    device->CreateRenderTargetView(
        m_hwVisAllocation->GetResource(), &rtvDesc, m_hwVisRtvHeap->GetCPUDescriptorHandleForHeapStart());

    m_hwVisSrvIndex = dx12.AllocateBindlessSlot();
    m_hwVisUavIndex = dx12.AllocateBindlessSlot();
    m_depthSrvIndex = dx12.AllocateBindlessSlot();
    if (m_hwVisSrvIndex == Dx12Context::kInvalidDescriptorIndex ||
        m_hwVisUavIndex == Dx12Context::kInvalidDescriptorIndex ||
        m_depthSrvIndex == Dx12Context::kInvalidDescriptorIndex) {
        ReleaseTargets(dx12);
        return false;
    }

    const D3D12_SHADER_RESOURCE_VIEW_DESC hwSrvDesc{
        .Format = DXGI_FORMAT_R32_UINT,
        .ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D,
        .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        .Texture2D = { .MostDetailedMip = 0, .MipLevels = 1, .PlaneSlice = 0, .ResourceMinLODClamp = 0.0f },
    };
    device->CreateShaderResourceView(m_hwVisAllocation->GetResource(), &hwSrvDesc, dx12.GetBindlessCpuHandle(m_hwVisSrvIndex));

    const D3D12_UNORDERED_ACCESS_VIEW_DESC hwUavDesc{
        .Format = DXGI_FORMAT_R32_UINT,
        .ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D,
        .Texture2D = { .MipSlice = 0, .PlaneSlice = 0 },
    };
    device->CreateUnorderedAccessView(m_hwVisAllocation->GetResource(), nullptr, &hwUavDesc, dx12.GetBindlessCpuHandle(m_hwVisUavIndex));

    depthBuffer.CreateDepthSrv(device, dx12.GetBindlessCpuHandle(m_depthSrvIndex));

    if (m_supportsSwRaster) {
        const D3D12_RESOURCE_DESC1 swDesc{
            .Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            .Alignment = 0,
            .Width = width,
            .Height = height,
            .DepthOrArraySize = 1,
            .MipLevels = 1,
            .Format = DXGI_FORMAT_R32G32_UINT,
            .SampleDesc = { 1, 0 },
            .Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN,
            .Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            .SamplerFeedbackMipRegion = { 0, 0, 0 },
        };
        if (FAILED(allocator->CreateResource3(
                &allocDesc, &swDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
                &m_swVisAllocation, IID_NULL, nullptr))) {
            std::fprintf(stderr, "[ETERNAPOLY ERROR] CreateResource3(SwVisTarget) failed.\n");
            ReleaseTargets(dx12);
            return false;
        }
        m_swVisAllocation->SetName(L"EternaPolySwVis64Target");
        m_swVisAllocation->GetResource()->SetName(L"EternaPolySwVis64Target");

        m_swVisSrvIndex = dx12.AllocateBindlessSlot();
        m_swVisUavIndex = dx12.AllocateBindlessSlot();
        if (m_swVisSrvIndex == Dx12Context::kInvalidDescriptorIndex ||
            m_swVisUavIndex == Dx12Context::kInvalidDescriptorIndex) {
            ReleaseTargets(dx12);
            return false;
        }

        const D3D12_SHADER_RESOURCE_VIEW_DESC swSrvDesc{
            .Format = DXGI_FORMAT_R32G32_UINT,
            .ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D,
            .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            .Texture2D = { .MostDetailedMip = 0, .MipLevels = 1, .PlaneSlice = 0, .ResourceMinLODClamp = 0.0f },
        };
        device->CreateShaderResourceView(m_swVisAllocation->GetResource(), &swSrvDesc, dx12.GetBindlessCpuHandle(m_swVisSrvIndex));

        const D3D12_UNORDERED_ACCESS_VIEW_DESC swUavDesc{
            .Format = DXGI_FORMAT_R32G32_UINT,
            .ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D,
            .Texture2D = { .MipSlice = 0, .PlaneSlice = 0 },
        };
        device->CreateUnorderedAccessView(m_swVisAllocation->GetResource(), nullptr, &swUavDesc, dx12.GetBindlessCpuHandle(m_swVisUavIndex));
    }

    auto createGbuf = [&](GbufferTarget& g, DXGI_FORMAT fmt, const wchar_t* name) -> bool {
        const D3D12_RESOURCE_DESC1 desc{
            .Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            .Alignment = 0,
            .Width = width,
            .Height = height,
            .DepthOrArraySize = 1,
            .MipLevels = 1,
            .Format = fmt,
            .SampleDesc = { 1, 0 },
            .Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN,
            .Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            .SamplerFeedbackMipRegion = { 0, 0, 0 },
        };
        if (FAILED(allocator->CreateResource3(
                &allocDesc, &desc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
                &g.allocation, IID_NULL, nullptr))) {
            std::fprintf(stderr, "[ETERNAPOLY ERROR] CreateResource3(%ls) failed.\n", name);
            return false;
        }
        g.allocation->SetName(name);
        g.allocation->GetResource()->SetName(name);
        g.srvIndex = dx12.AllocateBindlessSlot();
        g.uavIndex = dx12.AllocateBindlessSlot();
        if (g.srvIndex == Dx12Context::kInvalidDescriptorIndex ||
            g.uavIndex == Dx12Context::kInvalidDescriptorIndex) {
            return false;
        }
        const D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{
            .Format = fmt,
            .ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D,
            .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            .Texture2D = { .MostDetailedMip = 0, .MipLevels = 1, .PlaneSlice = 0, .ResourceMinLODClamp = 0.0f },
        };
        const D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{
            .Format = fmt,
            .ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D,
            .Texture2D = { .MipSlice = 0, .PlaneSlice = 0 },
        };
        device->CreateShaderResourceView(g.allocation->GetResource(), &srvDesc, dx12.GetBindlessCpuHandle(g.srvIndex));
        device->CreateUnorderedAccessView(g.allocation->GetResource(), nullptr, &uavDesc, dx12.GetBindlessCpuHandle(g.uavIndex));
        g.layout = D3D12_BARRIER_LAYOUT_UNDEFINED;
        g.sync = D3D12_BARRIER_SYNC_NONE;
        g.access = D3D12_BARRIER_ACCESS_NO_ACCESS;
        return true;
    };

    if (!createGbuf(m_gbufA, DXGI_FORMAT_R8G8B8A8_UNORM, L"EternaPolyGBufferA") ||
        !createGbuf(m_gbufB, DXGI_FORMAT_R8G8B8A8_UNORM, L"EternaPolyGBufferB") ||
        !createGbuf(m_gbufC, DXGI_FORMAT_R32G32_UINT, L"EternaPolyGBufferC") ||
        !createGbuf(m_sunShadowMask, DXGI_FORMAT_R8_UNORM, L"EternaPolySunShadowMask")) {
        ReleaseTargets(dx12);
        return false;
    }

    m_hwVisLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    m_hwVisSync = D3D12_BARRIER_SYNC_NONE;
    m_hwVisAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;
    m_swVisLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    m_swVisSync = D3D12_BARRIER_SYNC_NONE;
    m_swVisAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;
    m_width = width;
    m_height = height;
    return true;
}

bool EternaPolyVisibility::CreatePipelines(Dx12Context& dx12) {
    const std::filesystem::path exeDir = GetExecutableDir();
    if (exeDir.empty()) {
        return false;
    }
    const std::filesystem::path shaderDir = exeDir / L"shaders";

    D3D12_RT_FORMAT_ARRAY visRtFormats{};
    visRtFormats.NumRenderTargets = 1;
    visRtFormats.RTFormats[0] = DXGI_FORMAT_R32_UINT;

    D3D12_RT_FORMAT_ARRAY noRtFormats{};
    noRtFormats.NumRenderTargets = 0;

    D3D12_RT_FORMAT_ARRAY hdrRtFormats{};
    hdrRtFormats.NumRenderTargets = 1;
    hdrRtFormats.RTFormats[0] = HdrPipeline::kHdrFormat;

    if (!CreateComputePso(dx12, shaderDir / L"eterna_poly_clear_vis.cs.dxil", L"EternaPolyClearVisPSO", m_clearVisPso) ||
        !CreateComputePso(dx12, shaderDir / L"eterna_poly_resolve_vis.cs.dxil", L"EternaPolyResolveVisPSO", m_resolveVisPso) ||
        !CreateComputePso(dx12, shaderDir / L"eterna_poly_resolve_and_hzb.cs.dxil", L"EternaPolyResolveAndHzbPSO", m_resolveAndHzbPso) ||
        !CreateComputePso(dx12, shaderDir / L"eterna_poly_vis_shade.cs.dxil", L"EternaPolyVisShadePSO", m_visShadePso) ||
        !CreateComputePso(dx12, shaderDir / L"eterna_poly_vis_shade_lit.cs.dxil", L"EternaPolyVisShadeLitPSO", m_visShadeLitPso) ||
        !CreateComputePso(dx12, shaderDir / L"eterna_poly_vis_shade_lit_noshadow.cs.dxil", L"EternaPolyVisShadeLitNoShadowPSO", m_visShadeLitNoShadowPso) ||
        !CreateComputePso(dx12, shaderDir / L"eterna_poly_vis_gbuffer.cs.dxil", L"EternaPolyVisGbufferPSO", m_visGbufferPso) ||
        !CreateComputePso(dx12, shaderDir / L"eterna_poly_sun_shadow_mask.cs.dxil", L"EternaPolySunShadowMaskPSO", m_sunShadowMaskPso) ||
        !CreateComputePso(dx12, shaderDir / L"eterna_poly_deferred_light.cs.dxil", L"EternaPolyDeferredLightPSO", m_deferredLightPso) ||
        !CreateComputePso(dx12, shaderDir / L"eterna_poly_deferred_light_noshadow.cs.dxil", L"EternaPolyDeferredLightNoShadowPSO", m_deferredLightNoShadowPso)) {
        return false;
    }

    if (!CreateMeshGraphicsPso(
            dx12,
            shaderDir / L"eterna_poly_hw_vis.ms.dxil",
            shaderDir / L"eterna_poly_hw_vis.ps.dxil",
            visRtFormats,
            DepthBuffer::kFormat,
            true,
            D3D12_COMPARISON_FUNC_GREATER_EQUAL,
            false,
            L"EternaPolyHwVisOpaquePSO",
            m_hwVisOpaquePso) ||
        !CreateMeshGraphicsPso(
            dx12,
            shaderDir / L"eterna_poly_hw_vis_mask.ms.dxil",
            shaderDir / L"eterna_poly_hw_vis_mask.ps.dxil",
            visRtFormats,
            DepthBuffer::kFormat,
            true,
            D3D12_COMPARISON_FUNC_GREATER_EQUAL,
            false,
            L"EternaPolyHwVisAlphaMaskPSO",
            m_hwVisAlphaMaskPso) ||
        !CreateMeshGraphicsPso(
            dx12,
            shaderDir / L"eterna_poly_alpha_blend.ms.dxil",
            shaderDir / L"eterna_poly_alpha_blend.ps.dxil",
            hdrRtFormats,
            DepthBuffer::kFormat,
            false,
            D3D12_COMPARISON_FUNC_GREATER_EQUAL,
            true,
            L"EternaPolyAlphaBlendPSO",
            m_alphaBlendPso) ||
        !CreateMeshGraphicsPso(
            dx12,
            shaderDir / L"eterna_poly_alpha_blend.ms.dxil",
            shaderDir / L"eterna_poly_alpha_blend_lit.ps.dxil",
            hdrRtFormats,
            DepthBuffer::kFormat,
            false,
            D3D12_COMPARISON_FUNC_GREATER_EQUAL,
            true,
            L"EternaPolyAlphaBlendLitPSO",
            m_alphaBlendLitPso)) {
        return false;
    }

    if (m_supportsSwRaster) {
        if (!CreateComputePso(dx12, shaderDir / L"eterna_poly_sw_raster.cs.dxil", L"EternaPolySwRasterOpaquePSO", m_swRasterOpaquePso) ||
            !CreateMeshGraphicsPso(
                dx12,
                shaderDir / L"eterna_poly_sw_dsv.ms.dxil",
                shaderDir / L"eterna_poly_sw_dsv.ps.dxil",
                noRtFormats,
                DepthBuffer::kFormat,
                true,
                D3D12_COMPARISON_FUNC_GREATER,
                false,
                L"EternaPolySwDepthToDsvPSO",
                m_swDepthToDsvPso)) {
            return false;
        }
    }

    return true;
}

void EternaPolyVisibility::TransitionHwVis(
    ID3D12GraphicsCommandList10* commandList,
    D3D12_BARRIER_LAYOUT layoutAfter,
    D3D12_BARRIER_SYNC syncAfter,
    D3D12_BARRIER_ACCESS accessAfter,
    bool forceUavBarrier) {
    if (!m_hwVisAllocation) {
        return;
    }
    if (!forceUavBarrier &&
        m_hwVisLayout == layoutAfter &&
        m_hwVisSync == syncAfter &&
        m_hwVisAccess == accessAfter) {
        return;
    }

    const D3D12_TEXTURE_BARRIER barrier{
        .SyncBefore = m_hwVisSync,
        .SyncAfter = syncAfter,
        .AccessBefore = m_hwVisAccess,
        .AccessAfter = accessAfter,
        .LayoutBefore = m_hwVisLayout,
        .LayoutAfter = layoutAfter,
        .pResource = m_hwVisAllocation->GetResource(),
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
    const D3D12_BARRIER_GROUP group{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 1,
        .pTextureBarriers = &barrier,
    };
    commandList->Barrier(1, &group);
    m_hwVisLayout = layoutAfter;
    m_hwVisSync = syncAfter;
    m_hwVisAccess = accessAfter;
}

void EternaPolyVisibility::TransitionSwVis(
    ID3D12GraphicsCommandList10* commandList,
    D3D12_BARRIER_LAYOUT layoutAfter,
    D3D12_BARRIER_SYNC syncAfter,
    D3D12_BARRIER_ACCESS accessAfter,
    bool forceUavBarrier) {
    if (!m_swVisAllocation) {
        return;
    }
    if (!forceUavBarrier &&
        m_swVisLayout == layoutAfter &&
        m_swVisSync == syncAfter &&
        m_swVisAccess == accessAfter) {
        return;
    }

    const D3D12_TEXTURE_BARRIER barrier{
        .SyncBefore = m_swVisSync,
        .SyncAfter = syncAfter,
        .AccessBefore = m_swVisAccess,
        .AccessAfter = accessAfter,
        .LayoutBefore = m_swVisLayout,
        .LayoutAfter = layoutAfter,
        .pResource = m_swVisAllocation->GetResource(),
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
    const D3D12_BARRIER_GROUP group{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 1,
        .pTextureBarriers = &barrier,
    };
    commandList->Barrier(1, &group);
    m_swVisLayout = layoutAfter;
    m_swVisSync = syncAfter;
    m_swVisAccess = accessAfter;
}

void EternaPolyVisibility::SetViewportAndScissor(ID3D12GraphicsCommandList10* commandList) const {
    const D3D12_VIEWPORT viewport{
        .TopLeftX = 0.0f,
        .TopLeftY = 0.0f,
        .Width = static_cast<float>(m_width),
        .Height = static_cast<float>(m_height),
        .MinDepth = 0.0f,
        .MaxDepth = 1.0f,
    };
    const D3D12_RECT scissor{
        .left = 0,
        .top = 0,
        .right = static_cast<LONG>(m_width),
        .bottom = static_cast<LONG>(m_height),
    };
    commandList->RSSetViewports(1, &viewport);
    commandList->RSSetScissorRects(1, &scissor);
}

void EternaPolyVisibility::BeginVisibilityFrame(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    DepthBuffer& depthBuffer,
    uint32_t eternaPolyCbvIndex,
    bool enableSwRaster) {
    if (!m_initialized) {
        return;
    }

    depthBuffer.TransitionToWriteAndClear(commandList);
    TransitionHwVis(
        commandList,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

    const bool useSw = m_supportsSwRaster && enableSwRaster;
    m_swClearedThisFrame = useSw;
    if (useSw) {
        TransitionSwVis(
            commandList,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
    }

    const EternaPolyVisRasterRootConstants rc{
        .sceneCbvIndex = UINT32_MAX,
        .eternaPolyCbvIndex = eternaPolyCbvIndex,
        .pagePoolSrvIndex = UINT32_MAX,
        .pageTableSrvIndex = UINT32_MAX,
        .clustersSrvIndex = UINT32_MAX,
        .instancesSrvIndex = UINT32_MAX,
        .visibleClustersSrvIndex = UINT32_MAX,
        .drawQueueSrvIndex = UINT32_MAX,
        .materialsSrvIndex = UINT32_MAX,
        .hwDepthSrvIndex = UINT32_MAX,
        .swVisUavIndex = useSw ? m_swVisUavIndex : UINT32_MAX,
        .hwVisUavIndex = m_hwVisUavIndex,
        .hzbMip0UavIndex = UINT32_MAX,
        .countersSrvIndex = UINT32_MAX,
        .counterIndex = 0u,
        .viewMode = 0u,
    };

    commandList->SetComputeRootSignature(rootSignature);
    commandList->SetPipelineState(m_clearVisPso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &rc, 0);
    commandList->Dispatch(ComputeGroups8(m_width), ComputeGroups8(m_height), 1);
}

void EternaPolyVisibility::RenderPhase(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    DepthBuffer& depthBuffer,
    const EternaPolyScene& scene,
    const EternaPolyCulling& culling,
    uint32_t sceneCbvIndex,
    uint32_t phaseIndex,
    bool enableSwRaster,
    uint32_t viewMode) {
    if (!m_initialized) {
        return;
    }

    depthBuffer.TransitionToDepthWrite(commandList);
    TransitionHwVis(
        commandList,
        D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        D3D12_BARRIER_SYNC_RENDER_TARGET,
        D3D12_BARRIER_ACCESS_RENDER_TARGET);

    const D3D12_CPU_DESCRIPTOR_HANDLE hwRtv = m_hwVisRtvHeap->GetCPUDescriptorHandleForHeapStart();
    const D3D12_CPU_DESCRIPTOR_HANDLE dsv = depthBuffer.GetDsvHandle();
    commandList->OMSetRenderTargets(1, &hwRtv, FALSE, &dsv);
    SetViewportAndScissor(commandList);

    commandList->SetGraphicsRootSignature(rootSignature);
    ID3D12Resource* indirectRes = culling.GetIndirectArgsResource();

    const uint32_t hwQueueSrv = (phaseIndex == 0u) ? culling.GetPhase1HwQueueSrvIndex() : culling.GetPhase2HwQueueSrvIndex();
    const uint32_t maskQueueSrv = (phaseIndex == 0u) ? culling.GetPhase1AlphaMaskQueueSrvIndex() : culling.GetPhase2AlphaMaskQueueSrvIndex();
    const uint32_t swQueueSrv = (phaseIndex == 0u) ? culling.GetPhase1SwQueueSrvIndex() : culling.GetPhase2SwQueueSrvIndex();

    const uint32_t hwCounter = (phaseIndex == 0u) ? kCounterPhase1Hw : kCounterPhase2Hw;
    const uint32_t maskCounter = (phaseIndex == 0u) ? kCounterPhase1AlphaMask : kCounterPhase2AlphaMask;
    const uint32_t swCounter = (phaseIndex == 0u) ? kCounterPhase1Sw : kCounterPhase2Sw;

    const uint64_t hwArgOffset = (phaseIndex == 0u ? kIndirectPhase1Hw : kIndirectPhase2Hw) * 16ull;
    const uint64_t maskArgOffset = (phaseIndex == 0u ? kIndirectPhase1AlphaMask : kIndirectPhase2AlphaMask) * 16ull;
    const uint64_t swArgOffset = (phaseIndex == 0u ? kIndirectPhase1Sw : kIndirectPhase2Sw) * 16ull;

    EternaPolyVisRasterRootConstants rc{
        .sceneCbvIndex = sceneCbvIndex,
        .eternaPolyCbvIndex = culling.GetEternaPolyCbvIndex(),
        .pagePoolSrvIndex = scene.GetPagePoolSrvIndex(),
        .pageTableSrvIndex = scene.GetPageTableSrvIndex(),
        .clustersSrvIndex = scene.GetClustersSrvIndex(),
        .instancesSrvIndex = scene.GetInstancesSrvIndex(),
        .visibleClustersSrvIndex = culling.GetVisibleClustersSrvIndex(),
        .drawQueueSrvIndex = hwQueueSrv,
        .materialsSrvIndex = scene.GetMaterialsSrvIndex(),
        .hwDepthSrvIndex = m_depthSrvIndex,
        .swVisUavIndex = m_swVisUavIndex,
        .hwVisUavIndex = m_hwVisUavIndex,
        .hzbMip0UavIndex = culling.GetCurrHzbMip0UavIndex(),
        .countersSrvIndex = culling.GetCountersSrvIndex(),
        .counterIndex = hwCounter,
        .viewMode = viewMode,
    };

    // 1. Hardware Mesh Shader Opaque
    commandList->SetPipelineState(m_hwVisOpaquePso.Get());
    commandList->SetGraphicsRoot32BitConstants(0, 16, &rc, 0);
    commandList->ExecuteIndirect(culling.GetDispatchMeshCommandSignature(), 1, indirectRes, hwArgOffset, nullptr, 0);

    // 2. Hardware Mesh Shader AlphaMask
    rc.drawQueueSrvIndex = maskQueueSrv;
    rc.counterIndex = maskCounter;
    commandList->SetPipelineState(m_hwVisAlphaMaskPso.Get());
    commandList->SetGraphicsRoot32BitConstants(0, 16, &rc, 0);
    commandList->ExecuteIndirect(culling.GetDispatchMeshCommandSignature(), 1, indirectRes, maskArgOffset, nullptr, 0);

    // 3. Compute Software Rasterizer for small/sub-pixel opaque clusters
    if (m_supportsSwRaster && enableSwRaster) {
        depthBuffer.TransitionToShaderRead(commandList);
        TransitionSwVis(
            commandList,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            true); // UAV barrier after ClearVisCS or prior write

        rc.drawQueueSrvIndex = swQueueSrv;
        rc.counterIndex = swCounter;
        commandList->SetComputeRootSignature(rootSignature);
        commandList->SetPipelineState(m_swRasterOpaquePso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &rc, 0);
        commandList->ExecuteIndirect(culling.GetDispatchCommandSignature(), 1, indirectRes, swArgOffset, nullptr, 0);
    }
}

uint32_t EternaPolyVisibility::ResolveToHzbMip0(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    DepthBuffer& depthBuffer,
    EternaPolyCulling& culling,
    bool enableSwRaster,
    bool mergeFinalVisId) {
    if (!m_initialized) {
        return 0u;
    }

    const bool useSw = m_supportsSwRaster && enableSwRaster && m_swClearedThisFrame;
    depthBuffer.TransitionToShaderRead(commandList);

    if (useSw) {
        TransitionSwVis(
            commandList,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_PIXEL_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
    }
    if (mergeFinalVisId && useSw) {
        TransitionHwVis(
            commandList,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
    }

    if (culling.GetHzbMipCount() > 1u && m_resolveAndHzbPso) {
        const uint32_t dstMipCount = culling.PrepareCurrHzbMipsForFusedResolve(commandList);
        const uint32_t dstW1 = std::max(1u, m_width >> 1u);
        const uint32_t dstH1 = std::max(1u, m_height >> 1u);

        const uint32_t rc[16] = {
            m_depthSrvIndex,
            useSw ? m_swVisSrvIndex : UINT32_MAX,
            (mergeFinalVisId && useSw) ? m_hwVisUavIndex : UINT32_MAX,
            culling.GetCurrHzbMipUavIndex(0u),
            culling.GetCurrHzbMipUavIndex(1u),
            (dstMipCount >= 2u) ? culling.GetCurrHzbMipUavIndex(2u) : 0u,
            (dstMipCount >= 3u) ? culling.GetCurrHzbMipUavIndex(3u) : 0u,
            (dstMipCount >= 4u) ? culling.GetCurrHzbMipUavIndex(4u) : 0u,
            m_width,
            m_height,
            dstMipCount,
            mergeFinalVisId ? 1u : 0u,
            dstW1,
            dstH1,
            0u,
            0u,
        };

        commandList->SetComputeRootSignature(rootSignature);
        commandList->SetPipelineState(m_resolveAndHzbPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, rc, 0);
        commandList->Dispatch((dstW1 + 15u) / 16u, (dstH1 + 15u) / 16u, 1);

        culling.FinalizeCurrHzbMipsAfterFusedResolve(commandList, dstMipCount);
        return dstMipCount;
    }

    culling.PrepareCurrHzbMip0ForWrite(commandList);

    const EternaPolyVisRasterRootConstants rc{
        .sceneCbvIndex = UINT32_MAX,
        .eternaPolyCbvIndex = culling.GetEternaPolyCbvIndex(),
        .pagePoolSrvIndex = UINT32_MAX,
        .pageTableSrvIndex = UINT32_MAX,
        .clustersSrvIndex = UINT32_MAX,
        .instancesSrvIndex = UINT32_MAX,
        .visibleClustersSrvIndex = UINT32_MAX,
        .drawQueueSrvIndex = useSw ? m_swVisSrvIndex : UINT32_MAX,
        .materialsSrvIndex = UINT32_MAX,
        .hwDepthSrvIndex = m_depthSrvIndex,
        .swVisUavIndex = UINT32_MAX,
        .hwVisUavIndex = (mergeFinalVisId && useSw) ? m_hwVisUavIndex : UINT32_MAX,
        .hzbMip0UavIndex = culling.GetCurrHzbMip0UavIndex(),
        .countersSrvIndex = UINT32_MAX,
        .counterIndex = mergeFinalVisId ? 1u : 0u,
        .viewMode = 0u,
    };

    commandList->SetComputeRootSignature(rootSignature);
    commandList->SetPipelineState(m_resolveVisPso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &rc, 0);
    commandList->Dispatch(ComputeGroups8(m_width), ComputeGroups8(m_height), 1);
    return 0u;
}

void EternaPolyVisibility::SyncSwDepthToDsv(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    DepthBuffer& depthBuffer,
    uint32_t eternaPolyCbvIndex,
    bool enableSwRaster) {
    if (!m_initialized) {
        return;
    }

    depthBuffer.TransitionToDepthWrite(commandList);

    const bool useSw = m_supportsSwRaster && enableSwRaster && m_swClearedThisFrame;
    if (!useSw) {
        return;
    }

    TransitionSwVis(
        commandList,
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        D3D12_BARRIER_SYNC_PIXEL_SHADING,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE);

    const D3D12_CPU_DESCRIPTOR_HANDLE dsv = depthBuffer.GetDsvHandle();
    commandList->OMSetRenderTargets(0, nullptr, FALSE, &dsv);
    SetViewportAndScissor(commandList);

    const EternaPolyVisRasterRootConstants rc{
        .sceneCbvIndex = UINT32_MAX,
        .eternaPolyCbvIndex = eternaPolyCbvIndex,
        .pagePoolSrvIndex = UINT32_MAX,
        .pageTableSrvIndex = UINT32_MAX,
        .clustersSrvIndex = UINT32_MAX,
        .instancesSrvIndex = UINT32_MAX,
        .visibleClustersSrvIndex = UINT32_MAX,
        .drawQueueSrvIndex = m_swVisSrvIndex,
        .materialsSrvIndex = UINT32_MAX,
        .hwDepthSrvIndex = UINT32_MAX,
        .swVisUavIndex = UINT32_MAX,
        .hwVisUavIndex = UINT32_MAX,
        .hzbMip0UavIndex = UINT32_MAX,
        .countersSrvIndex = UINT32_MAX,
        .counterIndex = 0u,
        .viewMode = 0u,
    };

    commandList->SetGraphicsRootSignature(rootSignature);
    commandList->SetPipelineState(m_swDepthToDsvPso.Get());
    commandList->SetGraphicsRoot32BitConstants(0, 16, &rc, 0);
    commandList->DispatchMesh(1, 1, 1);
}

void EternaPolyVisibility::TransitionGbuffer(
    ID3D12GraphicsCommandList10* commandList,
    D3D12_BARRIER_LAYOUT layoutAfter,
    D3D12_BARRIER_SYNC syncAfter,
    D3D12_BARRIER_ACCESS accessAfter) {
    GbufferTarget* targets[3] = { &m_gbufA, &m_gbufB, &m_gbufC };
    D3D12_TEXTURE_BARRIER barriers[3]{};
    UINT count = 0;
    for (GbufferTarget* g : targets) {
        if (!g->allocation) {
            continue;
        }
        if (g->layout == layoutAfter && g->sync == syncAfter && g->access == accessAfter) {
            continue;
        }
        barriers[count++] = D3D12_TEXTURE_BARRIER{
            .SyncBefore = g->sync,
            .SyncAfter = syncAfter,
            .AccessBefore = g->access,
            .AccessAfter = accessAfter,
            .LayoutBefore = g->layout,
            .LayoutAfter = layoutAfter,
            .pResource = g->allocation->GetResource(),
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
        g->layout = layoutAfter;
        g->sync = syncAfter;
        g->access = accessAfter;
    }
    if (count > 0) {
        const D3D12_BARRIER_GROUP group{
            .Type = D3D12_BARRIER_TYPE_TEXTURE,
            .NumBarriers = count,
            .pTextureBarriers = barriers,
        };
        commandList->Barrier(1, &group);
    }
}

void EternaPolyVisibility::ShadeVisibilityBuffer(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    HdrPipeline& hdrPipeline,
    const EternaPolyScene& scene,
    const EternaPolyCulling& culling,
    uint32_t sceneCbvIndex,
    bool enableSwRaster,
    uint32_t viewMode,
    bool localShadowsEnabled,
    GpuProfiler* profiler,
    const EternaPolyAoShadowContext* aoShadowCtx) {
    if (!m_initialized) {
        return;
    }

    TransitionHwVis(
        commandList,
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
    hdrPipeline.TransitionHdrToUav(commandList);

    commandList->SetComputeRootSignature(rootSignature);

    const bool isAoOrContactView =
        viewMode == static_cast<uint32_t>(ViewMode::AmbientOcclusion) ||
        viewMode == static_cast<uint32_t>(ViewMode::AmbientOcclusionRaw) ||
        viewMode == static_cast<uint32_t>(ViewMode::ContactShadows) ||
        viewMode == static_cast<uint32_t>(ViewMode::RestirGi) ||
        viewMode == static_cast<uint32_t>(ViewMode::RestirReflections);

    if ((viewMode == 0u || isAoOrContactView) && m_visGbufferPso && m_sunShadowMaskPso && m_deferredLightPso) {
        if (viewMode == 0u || isAoOrContactView) {
            TransitionGbuffer(
                commandList,
                D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        }

        const EternaPolyVisShadeRootConstants gbRc{
            .sceneCbvIndex = sceneCbvIndex,
            .eternaPolyCbvIndex = culling.GetEternaPolyCbvIndex(),
            .pagePoolSrvIndex = scene.GetPagePoolSrvIndex(),
            .pageTableSrvIndex = scene.GetPageTableSrvIndex(),
            .clustersSrvIndex = scene.GetClustersSrvIndex(),
            .groupsSrvIndex = scene.GetGroupsSrvIndex(),
            .instancesSrvIndex = scene.GetInstancesSrvIndex(),
            .visibleClustersSrvIndex = culling.GetVisibleClustersSrvIndex(),
            .materialsSrvIndex = scene.GetMaterialsSrvIndex(),
            .visIdSrvIndex = m_hwVisSrvIndex,
            .depthSrvIndex = culling.GetCurrHzbMip0SrvIndex(),
            .hdrUavIndex = hdrPipeline.GetHdrUavIndex(),
            .swVisSrvIndex = m_gbufA.uavIndex,
            .hwVisSrvIndex = m_gbufB.uavIndex,
            .viewMode = m_gbufC.uavIndex,
            .pageResidencySrvIndex = 0u,
        };
        commandList->SetPipelineState(m_visGbufferPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &gbRc, 0);
        commandList->Dispatch(ComputeGroups8(m_width), ComputeGroups8(m_height), 1);
        if (profiler) {
            profiler->Timestamp(commandList, GpuProfiler::SlotAfterVisGbuffer);
        }

        TransitionGbuffer(
            commandList,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
        // Transition SunShadowMask back to UAV for the isolated sun shadow mask pass.
        const D3D12_TEXTURE_BARRIER maskToUav{
            .SyncBefore = m_sunShadowMask.sync,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = m_sunShadowMask.access,
            .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .LayoutBefore = m_sunShadowMask.layout,
            .LayoutAfter = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            .pResource = m_sunShadowMask.allocation->GetResource(),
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
        const D3D12_BARRIER_GROUP maskUavGroup{
            .Type = D3D12_BARRIER_TYPE_TEXTURE,
            .NumBarriers = 1,
            .pTextureBarriers = &maskToUav,
        };
        commandList->Barrier(1, &maskUavGroup);
        m_sunShadowMask.layout = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
        m_sunShadowMask.sync = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        m_sunShadowMask.access = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;

        const uint32_t sunMaskRc[16]{
            sceneCbvIndex,
            culling.GetEternaPolyCbvIndex(),
            culling.GetCurrHzbMip0SrvIndex(),
            m_gbufA.srvIndex,
            m_gbufC.srvIndex,
            m_sunShadowMask.uavIndex,
            0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        };
        commandList->SetPipelineState(m_sunShadowMaskPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, sunMaskRc, 0);
        commandList->Dispatch(ComputeGroups8(m_width), ComputeGroups8(m_height), 1);
        if (profiler) {
            profiler->Timestamp(commandList, GpuProfiler::SlotAfterSunShadowMask);
        }

        const D3D12_TEXTURE_BARRIER postMaskBarriers[2]{
            {
                .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                .LayoutBefore = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                .LayoutAfter = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                .pResource = m_sunShadowMask.allocation->GetResource(),
                .Subresources = {
                    .IndexOrFirstMipLevel = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    .NumMipLevels = 0,
                    .FirstArraySlice = 0,
                    .NumArraySlices = 0,
                    .FirstPlane = 0,
                    .NumPlanes = 0,
                },
                .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
            },
            {
                .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                .LayoutBefore = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                .LayoutAfter = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                .pResource = hdrPipeline.GetHdrResource(),
                .Subresources = {
                    .IndexOrFirstMipLevel = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    .NumMipLevels = 0,
                    .FirstArraySlice = 0,
                    .NumArraySlices = 0,
                    .FirstPlane = 0,
                    .NumPlanes = 0,
                },
                .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
            },
        };
        const D3D12_BARRIER_GROUP postMaskGroup{
            .Type = D3D12_BARRIER_TYPE_TEXTURE,
            .NumBarriers = 2,
            .pTextureBarriers = postMaskBarriers,
        };
        commandList->Barrier(1, &postMaskGroup);
        m_sunShadowMask.layout = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
        m_sunShadowMask.sync = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        m_sunShadowMask.access = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;

        uint32_t aoSrvIndex = UINT32_MAX;
        uint32_t contactShadowSrvIndex = UINT32_MAX;
        bool aoTimestampsEmitted = false;
        if (aoShadowCtx && aoShadowCtx->camera) {
            const bool useDxr = aoShadowCtx->dxr && aoShadowCtx->dxr->IsAvailable();
            if (useDxr) {
                DxrContactShadowParams csParams{};
                csParams.sceneCbvIndex = sceneCbvIndex;
                csParams.eternaPolyCbvIndex = culling.GetEternaPolyCbvIndex();
                csParams.depthSrvIndex = culling.GetCurrHzbMip0SrvIndex();
                csParams.gbufCSrvIndex = m_gbufC.srvIndex;
                csParams.sunShadowMaskSrvIndex = m_sunShadowMask.srvIndex;
                csParams.rayMaxDistance = aoShadowCtx->contactShadowDistance;
                if (aoShadowCtx->enableContactShadows) {
                    aoShadowCtx->dxr->RecordContactShadows(commandList, csParams);
                }

                DxrRtaoParams rtaoParams{};
                rtaoParams.sceneCbvIndex = sceneCbvIndex;
                rtaoParams.eternaPolyCbvIndex = culling.GetEternaPolyCbvIndex();
                rtaoParams.depthSrvIndex = culling.GetCurrHzbMip0SrvIndex();
                rtaoParams.gbufCSrvIndex = m_gbufC.srvIndex;
                rtaoParams.frameIndex = aoShadowCtx->frameIndex;
                rtaoParams.radius = aoShadowCtx->aoRadius;
                if (aoShadowCtx->enableAo) {
                    aoShadowCtx->dxr->RecordRtao(commandList, rtaoParams);
                }

                if (aoShadowCtx->enableAo) {
                    aoSrvIndex = (viewMode == static_cast<uint32_t>(ViewMode::AmbientOcclusionRaw))
                        ? aoShadowCtx->dxr->GetRawAoSrvIndex()
                        : aoShadowCtx->dxr->GetAoSrvIndex();
                }
                if (aoShadowCtx->enableContactShadows) {
                    contactShadowSrvIndex = aoShadowCtx->dxr->GetContactShadowSrvIndex();
                }
            } else if (aoShadowCtx->screenSpace && aoShadowCtx->screenSpace->IsInitialized()) {
                ScreenSpaceAoShadowParams ssParams{};
                ssParams.enableAo = aoShadowCtx->enableAo;
                ssParams.aoResShift = aoShadowCtx->aoResShift;
                ssParams.aoRadius = aoShadowCtx->aoRadius;
                ssParams.aoIntensity = aoShadowCtx->aoIntensity;
                ssParams.aoThickness = aoShadowCtx->aoThickness;
                ssParams.enableContactShadows = aoShadowCtx->enableContactShadows;
                ssParams.contactShadowMaxDistance = aoShadowCtx->contactShadowDistance;
                ssParams.contactShadowMaxThickness = aoShadowCtx->contactShadowThickness;
                ssParams.hzbMipCount = 1u; // Full-res depth only; EternaPoly HZB is min-depth for culling.
                ssParams.frameIndex = aoShadowCtx->frameIndex;
                ssParams.sunDirection = DirectX::XMFLOAT3(
                    aoShadowCtx->sunDirX,
                    aoShadowCtx->sunDirY,
                    aoShadowCtx->sunDirZ);
                aoShadowCtx->screenSpace->Render(
                    commandList,
                    rootSignature,
                    *aoShadowCtx->camera,
                    aoShadowCtx->backBufferIndex,
                    culling.GetCurrHzbMip0SrvIndex(),
                    (culling.GetHzbMipCount() > 0u) ? culling.GetCurrHzbMip0SrvIndex() : UINT32_MAX,
                    m_gbufC.srvIndex,
                    aoShadowCtx->pointClampSamplerIndex,
                    aoShadowCtx->linearClampSamplerIndex,
                    ssParams,
                    profiler);
                aoTimestampsEmitted = true;

                if (aoShadowCtx->enableAo) {
                    aoSrvIndex = (viewMode == static_cast<uint32_t>(ViewMode::AmbientOcclusionRaw))
                        ? aoShadowCtx->screenSpace->GetRawAoSrvIndex()
                        : aoShadowCtx->screenSpace->GetAoSrvIndex();
                }
                if (aoShadowCtx->enableContactShadows) {
                    contactShadowSrvIndex = aoShadowCtx->screenSpace->GetContactShadowSrvIndex();
                }
            }
        }
        if (!aoTimestampsEmitted && profiler) {
            profiler->Timestamp(commandList, GpuProfiler::SlotAfterVbaoMain);
            profiler->Timestamp(commandList, GpuProfiler::SlotAfterVbaoDenoise);
            profiler->Timestamp(commandList, GpuProfiler::SlotAfterContactShadows);
        }

        uint32_t restirGiSrvIndex = UINT32_MAX;
        uint32_t restirReflSrvIndex = UINT32_MAX;
        uint32_t restirTraceDnSrvIndex = UINT32_MAX;
        uint32_t restirFlags = 0u;
        bool restirTimestampsEmitted = false;
        if (aoShadowCtx && aoShadowCtx->camera && aoShadowCtx->restir && aoShadowCtx->restir->IsInitialized()) {
            const bool wantGi = aoShadowCtx->enableRestirGi ||
                (viewMode == static_cast<uint32_t>(ViewMode::RestirGi));
            const bool wantRefl = aoShadowCtx->enableRestirReflections ||
                (viewMode == static_cast<uint32_t>(ViewMode::RestirReflections));
            if (wantGi || wantRefl) {
                RestirGiReflectionsParams restirParams{};
                restirParams.enableGi = wantGi;
                restirParams.enableReflections = wantRefl;
                restirParams.preservePrevRadiance =
                    (viewMode == static_cast<uint32_t>(ViewMode::RestirGi)) ||
                    (viewMode == static_cast<uint32_t>(ViewMode::RestirReflections));
                restirParams.resShift = aoShadowCtx->restir->GetResShift();
                restirParams.giIntensity = aoShadowCtx->restirGiIntensity;
                restirParams.reflIntensity = aoShadowCtx->restirReflIntensity;
                restirParams.preExposure = aoShadowCtx->preExposure;
                restirParams.frameIndex = aoShadowCtx->frameIndex;
                restirParams.sunDirection = DirectX::XMFLOAT3(
                    aoShadowCtx->sunDirX,
                    aoShadowCtx->sunDirY,
                    aoShadowCtx->sunDirZ);
                restirParams.jitterPixels = DirectX::XMFLOAT2(
                    aoShadowCtx->jitterPixelsX,
                    aoShadowCtx->jitterPixelsY);
                aoShadowCtx->restir->Render(
                    commandList,
                    rootSignature,
                    *aoShadowCtx->camera,
                    aoShadowCtx->backBufferIndex,
                    sceneCbvIndex,
                    aoShadowCtx->skyViewLutSrvIndex,
                    culling.GetCurrHzbMip0SrvIndex(),
                    culling.GetPrevHzbMip0SrvIndex(),
                    m_gbufA.srvIndex,
                    m_gbufB.srvIndex,
                    m_gbufC.srvIndex,
                    m_sunShadowMask.srvIndex,
                    scene.GetMaterialsSrvIndex(),
                    aoShadowCtx->pointClampSamplerIndex,
                    aoShadowCtx->linearClampSamplerIndex,
                    aoShadowCtx->dxr,
                    restirParams,
                    profiler);
                restirTimestampsEmitted = true;

                if (wantGi) {
                    restirGiSrvIndex = aoShadowCtx->restir->GetGiSrvIndex();
                }
                if (wantRefl) {
                    restirReflSrvIndex = aoShadowCtx->restir->GetReflSrvIndex();
                }
                restirTraceDnSrvIndex = aoShadowCtx->restir->GetTraceDepthNormalSrvIndex();
                restirFlags = aoShadowCtx->restir->GetResShift() & 3u;
            }
        }
        if (!restirTimestampsEmitted && profiler) {
            profiler->Timestamp(commandList, GpuProfiler::SlotAfterRestirGi);
            profiler->Timestamp(commandList, GpuProfiler::SlotAfterRestirRefl);
        }

        const uint32_t lightRc[16]{
            sceneCbvIndex,
            culling.GetEternaPolyCbvIndex(),
            culling.GetCurrHzbMip0SrvIndex(),
            hdrPipeline.GetHdrUavIndex(),
            m_gbufA.srvIndex,
            m_gbufB.srvIndex,
            m_gbufC.srvIndex,
            m_sunShadowMask.srvIndex,
            aoSrvIndex,
            contactShadowSrvIndex,
            viewMode,
            restirGiSrvIndex,
            restirReflSrvIndex,
            restirTraceDnSrvIndex,
            restirFlags,
            0u,
        };
        ID3D12PipelineState* lightPso = (!localShadowsEnabled && m_deferredLightNoShadowPso)
            ? m_deferredLightNoShadowPso.Get()
            : m_deferredLightPso.Get();
        commandList->SetComputeRootSignature(rootSignature);
        commandList->SetPipelineState(lightPso);
        commandList->SetComputeRoot32BitConstants(0, 16, lightRc, 0);
        commandList->Dispatch(ComputeGroups8(m_width), ComputeGroups8(m_height), 1);
        return;
    }

    const EternaPolyVisShadeRootConstants rc{
        .sceneCbvIndex = sceneCbvIndex,
        .eternaPolyCbvIndex = culling.GetEternaPolyCbvIndex(),
        .pagePoolSrvIndex = scene.GetPagePoolSrvIndex(),
        .pageTableSrvIndex = scene.GetPageTableSrvIndex(),
        .clustersSrvIndex = scene.GetClustersSrvIndex(),
        .groupsSrvIndex = scene.GetGroupsSrvIndex(),
        .instancesSrvIndex = scene.GetInstancesSrvIndex(),
        .visibleClustersSrvIndex = culling.GetVisibleClustersSrvIndex(),
        .materialsSrvIndex = scene.GetMaterialsSrvIndex(),
        .visIdSrvIndex = m_hwVisSrvIndex,
        .depthSrvIndex = culling.GetCurrHzbMip0SrvIndex(),
        .hdrUavIndex = hdrPipeline.GetHdrUavIndex(),
        .swVisSrvIndex = (m_supportsSwRaster && enableSwRaster) ? m_swVisSrvIndex : UINT32_MAX,
        .hwVisSrvIndex = m_hwVisSrvIndex,
        .viewMode = viewMode,
        .pageResidencySrvIndex = scene.GetGroupResidencySrvIndex(),
    };

    ID3D12PipelineState* shadePso = m_visShadePso.Get();
    if (viewMode == 0u) {
        if (!localShadowsEnabled && m_visShadeLitNoShadowPso) {
            shadePso = m_visShadeLitNoShadowPso.Get();
        } else if (m_visShadeLitPso) {
            shadePso = m_visShadeLitPso.Get();
        }
    }
    commandList->SetPipelineState(shadePso);
    commandList->SetComputeRoot32BitConstants(0, 16, &rc, 0);
    commandList->Dispatch(ComputeGroups8(m_width), ComputeGroups8(m_height), 1);
}

void EternaPolyVisibility::RenderAlphaBlend(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    DepthBuffer& depthBuffer,
    HdrPipeline& hdrPipeline,
    const EternaPolyScene& scene,
    const EternaPolyCulling& culling,
    uint32_t sceneCbvIndex,
    uint32_t viewMode) {
    if (!m_initialized) {
        return;
    }

    hdrPipeline.BindHdrRtv(commandList, depthBuffer.GetDsvHandle(), false);
    SetViewportAndScissor(commandList);

    const EternaPolyVisRasterRootConstants rc{
        .sceneCbvIndex = sceneCbvIndex,
        .eternaPolyCbvIndex = culling.GetEternaPolyCbvIndex(),
        .pagePoolSrvIndex = scene.GetPagePoolSrvIndex(),
        .pageTableSrvIndex = scene.GetPageTableSrvIndex(),
        .clustersSrvIndex = scene.GetClustersSrvIndex(),
        .instancesSrvIndex = scene.GetInstancesSrvIndex(),
        .visibleClustersSrvIndex = culling.GetVisibleClustersSrvIndex(),
        .drawQueueSrvIndex = culling.GetAlphaBlendQueueSrvIndex(),
        .materialsSrvIndex = scene.GetMaterialsSrvIndex(),
        .hwDepthSrvIndex = UINT32_MAX,
        .swVisUavIndex = UINT32_MAX,
        .hwVisUavIndex = UINT32_MAX,
        .hzbMip0UavIndex = UINT32_MAX,
        .countersSrvIndex = culling.GetCountersSrvIndex(),
        .counterIndex = kCounterAlphaBlend,
        .viewMode = viewMode,
    };

    commandList->SetGraphicsRootSignature(rootSignature);
    commandList->SetPipelineState((viewMode == 0u && m_alphaBlendLitPso) ? m_alphaBlendLitPso.Get() : m_alphaBlendPso.Get());
    commandList->SetGraphicsRoot32BitConstants(0, 16, &rc, 0);
    commandList->ExecuteIndirect(
        culling.GetDispatchMeshCommandSignature(),
        1,
        culling.GetIndirectArgsResource(),
        kIndirectAlphaBlend * 16ull,
        nullptr,
        0);
}
