#include "HdrPipeline.hpp"

#include "Dx12Context.hpp"

#include <d3dx12.h>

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

HdrPipeline::~HdrPipeline() {
    m_tonemapPipelineState.Reset();
    m_hdrAllocation.Reset();
    m_ldrAllocation.Reset();
    m_hdrRtvHeap.Reset();
}

bool HdrPipeline::Initialize(Dx12Context& dx12, uint32_t width, uint32_t height) {
    if (m_initialized) {
        return true;
    }
    ID3D12Device16* device = dx12.GetDevice();
    if (!device || !dx12.GetAllocator() || width == 0 || height == 0) {
        return false;
    }

    const D3D12_DESCRIPTOR_HEAP_DESC rtvHeapDesc{
        .Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
        .NumDescriptors = 1,
        .Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        .NodeMask = 0,
    };
    const HRESULT hr = device->CreateDescriptorHeap(&rtvHeapDesc, IID_PPV_ARGS(&m_hdrRtvHeap));
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreateDescriptorHeap(HDR RTV) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        Shutdown(dx12);
        return false;
    }
    m_hdrRtvHeap->SetName(L"HdrTargetRtvHeap");

    if (!CreatePipeline(dx12) || !CreateTargets(dx12, width, height)) {
        Shutdown(dx12);
        return false;
    }

    m_initialized = true;
    return true;
}

bool HdrPipeline::Resize(Dx12Context& dx12, uint32_t width, uint32_t height) {
    if (!m_initialized || width == 0 || height == 0) {
        return true;
    }
    if (width == m_width && height == m_height && m_hdrAllocation && m_ldrAllocation) {
        return true;
    }

    ReleaseTargets(dx12);
    return CreateTargets(dx12, width, height);
}

void HdrPipeline::Shutdown(Dx12Context& dx12) {
    ReleaseTargets(dx12);
    m_tonemapPipelineState.Reset();
    m_hdrRtvHeap.Reset();
    m_initialized = false;
}

void HdrPipeline::ReleaseTargets(Dx12Context& dx12) {
    if (m_hdrSrvIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_hdrSrvIndex);
        m_hdrSrvIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    if (m_hdrUavIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_hdrUavIndex);
        m_hdrUavIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    if (m_ldrUavIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_ldrUavIndex);
        m_ldrUavIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    m_hdrAllocation.Reset();
    m_ldrAllocation.Reset();
    m_hdrLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    m_hdrSync = D3D12_BARRIER_SYNC_NONE;
    m_hdrAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;
    m_ldrLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    m_width = 0;
    m_height = 0;
}

bool HdrPipeline::CreateTargets(Dx12Context& dx12, uint32_t width, uint32_t height) {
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

    const D3D12_RESOURCE_DESC1 hdrDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        .Alignment = 0,
        .Width = width,
        .Height = height,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = kHdrFormat,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN,
        .Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    const D3D12_CLEAR_VALUE hdrClear{
        .Format = kHdrFormat,
        .Color = { kClearColor[0], kClearColor[1], kClearColor[2], kClearColor[3] },
    };

    HRESULT hr = allocator->CreateResource3(
        &allocDesc,
        &hdrDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        &hdrClear,
        0,
        nullptr,
        &m_hdrAllocation,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreateResource3(HdrTarget) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        return false;
    }
    m_hdrAllocation->SetName(L"HdrColorTarget");
    m_hdrAllocation->GetResource()->SetName(L"HdrColorTarget");

    const D3D12_RENDER_TARGET_VIEW_DESC rtvDesc{
        .Format = kHdrFormat,
        .ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D,
        .Texture2D = { .MipSlice = 0, .PlaneSlice = 0 },
    };
    device->CreateRenderTargetView(
        m_hdrAllocation->GetResource(),
        &rtvDesc,
        m_hdrRtvHeap->GetCPUDescriptorHandleForHeapStart());

    m_hdrSrvIndex = dx12.AllocateBindlessSlot();
    if (m_hdrSrvIndex == Dx12Context::kInvalidDescriptorIndex) {
        std::fprintf(stderr, "[DX12 ERROR] Bindless descriptor heap exhausted for HdrTarget SRV.\n");
        ReleaseTargets(dx12);
        return false;
    }
    const D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{
        .Format = kHdrFormat,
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
        m_hdrAllocation->GetResource(),
        &srvDesc,
        dx12.GetBindlessCpuHandle(m_hdrSrvIndex));

    m_hdrUavIndex = dx12.AllocateBindlessSlot();
    if (m_hdrUavIndex == Dx12Context::kInvalidDescriptorIndex) {
        std::fprintf(stderr, "[DX12 ERROR] Bindless descriptor heap exhausted for HdrTarget UAV.\n");
        ReleaseTargets(dx12);
        return false;
    }
    const D3D12_UNORDERED_ACCESS_VIEW_DESC hdrUavDesc{
        .Format = kHdrFormat,
        .ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D,
        .Texture2D = { .MipSlice = 0, .PlaneSlice = 0 },
    };
    device->CreateUnorderedAccessView(
        m_hdrAllocation->GetResource(),
        nullptr,
        &hdrUavDesc,
        dx12.GetBindlessCpuHandle(m_hdrUavIndex));

    const D3D12_RESOURCE_DESC1 ldrDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        .Alignment = 0,
        .Width = width,
        .Height = height,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = kLdrFormat,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN,
        .Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    hr = allocator->CreateResource3(
        &allocDesc,
        &ldrDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &m_ldrAllocation,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreateResource3(LdrTarget) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        ReleaseTargets(dx12);
        return false;
    }
    m_ldrAllocation->SetName(L"LdrTonemappedTarget");
    m_ldrAllocation->GetResource()->SetName(L"LdrTonemappedTarget");

    m_ldrUavIndex = dx12.AllocateBindlessSlot();
    if (m_ldrUavIndex == Dx12Context::kInvalidDescriptorIndex) {
        std::fprintf(stderr, "[DX12 ERROR] Bindless descriptor heap exhausted for LdrTarget UAV.\n");
        ReleaseTargets(dx12);
        return false;
    }
    const D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{
        .Format = kLdrFormat,
        .ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D,
        .Texture2D = { .MipSlice = 0, .PlaneSlice = 0 },
    };
    device->CreateUnorderedAccessView(
        m_ldrAllocation->GetResource(),
        nullptr,
        &uavDesc,
        dx12.GetBindlessCpuHandle(m_ldrUavIndex));

    m_hdrLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    m_hdrSync = D3D12_BARRIER_SYNC_NONE;
    m_hdrAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;
    m_ldrLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    m_width = width;
    m_height = height;
    return true;
}

bool HdrPipeline::CreatePipeline(Dx12Context& dx12) {
    const std::filesystem::path exeDir = GetExecutableDir();
    if (exeDir.empty()) {
        std::fprintf(stderr, "[DX12 ERROR] Failed to determine executable directory for tonemap shader.\n");
        return false;
    }

    std::vector<uint8_t> csBytecode;
    if (!ReadShaderBytecode(exeDir / L"shaders" / L"tonemap.cs.dxil", csBytecode)) {
        return false;
    }

    struct alignas(void*) ComputePipelineStateStream {
        CD3DX12_PIPELINE_STATE_STREAM_ROOT_SIGNATURE pRootSignature;
        CD3DX12_PIPELINE_STATE_STREAM_CS CS;
    } psoStream{
        .pRootSignature = dx12.GetUniversalRootSignature(),
        .CS = D3D12_SHADER_BYTECODE{ csBytecode.data(), csBytecode.size() },
    };

    const D3D12_PIPELINE_STATE_STREAM_DESC streamDesc{
        .SizeInBytes = sizeof(psoStream),
        .pPipelineStateSubobjectStream = &psoStream,
    };

    const HRESULT hr = dx12.GetDevice()->CreatePipelineState(&streamDesc, IID_PPV_ARGS(&m_tonemapPipelineState));
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreatePipelineState(TonemapComputePSO) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        return false;
    }
    m_tonemapPipelineState->SetName(L"TonemapComputePSO");
    return true;
}

void HdrPipeline::BeginScenePass(
    ID3D12GraphicsCommandList10* commandList,
    D3D12_CPU_DESCRIPTOR_HANDLE dsvHandle) {
    BindHdrRtv(commandList, dsvHandle, true);
}

void HdrPipeline::TransitionHdrToUav(ID3D12GraphicsCommandList10* commandList) {
    if (!m_hdrAllocation) {
        return;
    }
    if (m_hdrLayout != D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS ||
        m_hdrSync != D3D12_BARRIER_SYNC_COMPUTE_SHADING ||
        m_hdrAccess != D3D12_BARRIER_ACCESS_UNORDERED_ACCESS) {
        const D3D12_TEXTURE_BARRIER toHdrUavBarrier{
            .SyncBefore = m_hdrSync,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = m_hdrAccess,
            .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .LayoutBefore = m_hdrLayout,
            .LayoutAfter = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            .pResource = m_hdrAllocation->GetResource(),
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
        const D3D12_BARRIER_GROUP barrierGroup{
            .Type = D3D12_BARRIER_TYPE_TEXTURE,
            .NumBarriers = 1,
            .pTextureBarriers = &toHdrUavBarrier,
        };
        commandList->Barrier(1, &barrierGroup);
        m_hdrLayout = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
        m_hdrSync = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        m_hdrAccess = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
    }
}

void HdrPipeline::BindHdrRtv(
    ID3D12GraphicsCommandList10* commandList,
    D3D12_CPU_DESCRIPTOR_HANDLE dsvHandle,
    bool clear) {
    if (m_hdrLayout != D3D12_BARRIER_LAYOUT_RENDER_TARGET ||
        m_hdrSync != D3D12_BARRIER_SYNC_RENDER_TARGET ||
        m_hdrAccess != D3D12_BARRIER_ACCESS_RENDER_TARGET) {
        const D3D12_TEXTURE_BARRIER toHdrRtvBarrier{
            .SyncBefore = m_hdrSync,
            .SyncAfter = D3D12_BARRIER_SYNC_RENDER_TARGET,
            .AccessBefore = m_hdrAccess,
            .AccessAfter = D3D12_BARRIER_ACCESS_RENDER_TARGET,
            .LayoutBefore = m_hdrLayout,
            .LayoutAfter = D3D12_BARRIER_LAYOUT_RENDER_TARGET,
            .pResource = m_hdrAllocation->GetResource(),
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
        const D3D12_BARRIER_GROUP barrierGroup{
            .Type = D3D12_BARRIER_TYPE_TEXTURE,
            .NumBarriers = 1,
            .pTextureBarriers = &toHdrRtvBarrier,
        };
        commandList->Barrier(1, &barrierGroup);
        m_hdrLayout = D3D12_BARRIER_LAYOUT_RENDER_TARGET;
        m_hdrSync = D3D12_BARRIER_SYNC_RENDER_TARGET;
        m_hdrAccess = D3D12_BARRIER_ACCESS_RENDER_TARGET;
    }

    const D3D12_CPU_DESCRIPTOR_HANDLE hdrRtv = m_hdrRtvHeap->GetCPUDescriptorHandleForHeapStart();
    if (clear) {
        commandList->ClearRenderTargetView(hdrRtv, kClearColor, 0, nullptr);
    }
    commandList->OMSetRenderTargets(1, &hdrRtv, FALSE, (dsvHandle.ptr != 0) ? &dsvHandle : nullptr);
}

void HdrPipeline::ExecuteTonemap(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    bool bypassTonemap,
    float exposure) {
    const bool ldrFromUndefined = (m_ldrLayout == D3D12_BARRIER_LAYOUT_UNDEFINED);
    const D3D12_TEXTURE_BARRIER preComputeBarriers[2] = {
        {
            .SyncBefore = m_hdrSync,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = m_hdrAccess,
            .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            .LayoutBefore = m_hdrLayout,
            .LayoutAfter = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            .pResource = m_hdrAllocation->GetResource(),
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
            .SyncBefore = ldrFromUndefined ? D3D12_BARRIER_SYNC_NONE : D3D12_BARRIER_SYNC_COPY,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = ldrFromUndefined ? D3D12_BARRIER_ACCESS_NO_ACCESS : D3D12_BARRIER_ACCESS_COPY_SOURCE,
            .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .LayoutBefore = m_ldrLayout,
            .LayoutAfter = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            .pResource = m_ldrAllocation->GetResource(),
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
    const D3D12_BARRIER_GROUP preComputeGroup{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 2,
        .pTextureBarriers = preComputeBarriers,
    };
    commandList->Barrier(1, &preComputeGroup);
    m_hdrLayout = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
    m_hdrSync = D3D12_BARRIER_SYNC_COMPUTE_SHADING;
    m_hdrAccess = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
    m_ldrLayout = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;

    const TonemapRootConstants rootConstants{
        .hdrSrvIndex = m_hdrSrvIndex,
        .ldrUavIndex = m_ldrUavIndex,
        .width = m_width,
        .height = m_height,
        .exposure = exposure,
        .bypassTonemap = bypassTonemap ? 1u : 0u,
        .reserved = {},
    };

    commandList->SetComputeRootSignature(rootSignature);
    commandList->SetPipelineState(m_tonemapPipelineState.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &rootConstants, 0);
    commandList->Dispatch(ComputeThreadGroups(m_width), ComputeThreadGroups(m_height), 1);
}

void HdrPipeline::CopyLdrToBackBuffer(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12Resource* backBuffer) {
    const D3D12_TEXTURE_BARRIER preCopyBarriers[2] = {
        {
            .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .SyncAfter = D3D12_BARRIER_SYNC_COPY,
            .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .AccessAfter = D3D12_BARRIER_ACCESS_COPY_SOURCE,
            .LayoutBefore = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            .LayoutAfter = D3D12_BARRIER_LAYOUT_COPY_SOURCE,
            .pResource = m_ldrAllocation->GetResource(),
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
            .SyncBefore = D3D12_BARRIER_SYNC_NONE,
            .SyncAfter = D3D12_BARRIER_SYNC_COPY,
            .AccessBefore = D3D12_BARRIER_ACCESS_NO_ACCESS,
            .AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST,
            .LayoutBefore = D3D12_BARRIER_LAYOUT_PRESENT,
            .LayoutAfter = D3D12_BARRIER_LAYOUT_COPY_DEST,
            .pResource = backBuffer,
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
    const D3D12_BARRIER_GROUP preCopyGroup{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 2,
        .pTextureBarriers = preCopyBarriers,
    };
    commandList->Barrier(1, &preCopyGroup);
    m_ldrLayout = D3D12_BARRIER_LAYOUT_COPY_SOURCE;

    commandList->CopyResource(backBuffer, m_ldrAllocation->GetResource());

    const D3D12_TEXTURE_BARRIER toPresentBarrier{
        .SyncBefore = D3D12_BARRIER_SYNC_COPY,
        .SyncAfter = D3D12_BARRIER_SYNC_NONE,
        .AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST,
        .AccessAfter = D3D12_BARRIER_ACCESS_NO_ACCESS,
        .LayoutBefore = D3D12_BARRIER_LAYOUT_COPY_DEST,
        .LayoutAfter = D3D12_BARRIER_LAYOUT_PRESENT,
        .pResource = backBuffer,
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
    const D3D12_BARRIER_GROUP toPresentGroup{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 1,
        .pTextureBarriers = &toPresentBarrier,
    };
    commandList->Barrier(1, &toPresentGroup);
}
