#include "DepthBuffer.hpp"

#include <cstdio>

DepthBuffer::~DepthBuffer() {
    Shutdown();
}

bool DepthBuffer::Initialize(
    ID3D12Device16* device,
    D3D12MA::Allocator* allocator,
    uint32_t width,
    uint32_t height) {
    if (!device || !allocator || width == 0 || height == 0) {
        return false;
    }

    if (!m_dsvHeap) {
        const D3D12_DESCRIPTOR_HEAP_DESC dsvHeapDesc{
            .Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
            .NumDescriptors = 1,
            .Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            .NodeMask = 0,
        };
        const HRESULT hr = device->CreateDescriptorHeap(&dsvHeapDesc, IID_PPV_ARGS(&m_dsvHeap));
        if (FAILED(hr)) {
            std::fprintf(stderr, "[DX12 ERROR] CreateDescriptorHeap(DSV) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
            return false;
        }
        m_dsvHeap->SetName(L"MainDepthDsvHeap");
    }

    return CreateTexture(device, allocator, width, height);
}

bool DepthBuffer::Resize(
    ID3D12Device16* device,
    D3D12MA::Allocator* allocator,
    uint32_t width,
    uint32_t height) {
    if (!device || !allocator || width == 0 || height == 0) {
        return false;
    }
    if (width == m_width && height == m_height && m_allocation) {
        return true;
    }

    m_allocation.Reset();
    m_currentLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    m_currentSync = D3D12_BARRIER_SYNC_NONE;
    m_currentAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;
    return CreateTexture(device, allocator, width, height);
}

void DepthBuffer::Shutdown() {
    m_allocation.Reset();
    m_dsvHeap.Reset();
    m_currentLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    m_currentSync = D3D12_BARRIER_SYNC_NONE;
    m_currentAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;
    m_width = 0;
    m_height = 0;
}

bool DepthBuffer::CreateTexture(
    ID3D12Device16* device,
    D3D12MA::Allocator* allocator,
    uint32_t width,
    uint32_t height) {
    const D3D12_RESOURCE_DESC1 depthDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        .Alignment = 0,
        .Width = width,
        .Height = height,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = kResourceFormat,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN,
        .Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    const D3D12_CLEAR_VALUE clearValue{
        .Format = kFormat,
        .DepthStencil = { .Depth = kClearDepth, .Stencil = 0 },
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
        &depthDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        &clearValue,
        0,
        nullptr,
        &m_allocation,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreateResource3(DepthBuffer) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        return false;
    }

    m_allocation->SetName(L"MainDepthBuffer");
    m_allocation->GetResource()->SetName(L"MainDepthBuffer");

    const D3D12_DEPTH_STENCIL_VIEW_DESC dsvDesc{
        .Format = kFormat,
        .ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D,
        .Flags = D3D12_DSV_FLAG_NONE,
        .Texture2D = { .MipSlice = 0 },
    };
    device->CreateDepthStencilView(m_allocation->GetResource(), &dsvDesc, m_dsvHeap->GetCPUDescriptorHandleForHeapStart());

    m_currentLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    m_currentSync = D3D12_BARRIER_SYNC_NONE;
    m_currentAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;
    m_width = width;
    m_height = height;
    return true;
}

void DepthBuffer::CreateDepthSrv(
    ID3D12Device16* device,
    D3D12_CPU_DESCRIPTOR_HANDLE cpuHandle) const {
    if (!device || !m_allocation) {
        return;
    }
    const D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{
        .Format = kSrvFormat,
        .ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D,
        .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        .Texture2D = {
            .MostDetailedMip = 0,
            .MipLevels = 1,
            .PlaneSlice = 0,
            .ResourceMinLODClamp = 0.0f,
        },
    };
    device->CreateShaderResourceView(m_allocation->GetResource(), &srvDesc, cpuHandle);
}

void DepthBuffer::Transition(
    ID3D12GraphicsCommandList10* commandList,
    D3D12_BARRIER_LAYOUT layoutAfter,
    D3D12_BARRIER_SYNC syncAfter,
    D3D12_BARRIER_ACCESS accessAfter) {
    if (!m_allocation) {
        return;
    }
    if (m_currentLayout == layoutAfter &&
        m_currentSync == syncAfter &&
        m_currentAccess == accessAfter) {
        return;
    }

    const D3D12_TEXTURE_BARRIER depthBarrier{
        .SyncBefore = m_currentSync,
        .SyncAfter = syncAfter,
        .AccessBefore = m_currentAccess,
        .AccessAfter = accessAfter,
        .LayoutBefore = m_currentLayout,
        .LayoutAfter = layoutAfter,
        .pResource = m_allocation->GetResource(),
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
        .pTextureBarriers = &depthBarrier,
    };
    commandList->Barrier(1, &barrierGroup);
    m_currentLayout = layoutAfter;
    m_currentSync = syncAfter;
    m_currentAccess = accessAfter;
}

void DepthBuffer::TransitionToWriteAndClear(ID3D12GraphicsCommandList10* commandList) {
    TransitionToDepthWrite(commandList);
    commandList->ClearDepthStencilView(GetDsvHandle(), D3D12_CLEAR_FLAG_DEPTH, kClearDepth, 0, 0, nullptr);
}

void DepthBuffer::TransitionToDepthWrite(ID3D12GraphicsCommandList10* commandList) {
    Transition(
        commandList,
        D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE,
        D3D12_BARRIER_SYNC_DEPTH_STENCIL,
        D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE);
}

void DepthBuffer::TransitionToShaderRead(ID3D12GraphicsCommandList10* commandList) {
    Transition(
        commandList,
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING | D3D12_BARRIER_SYNC_PIXEL_SHADING,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
}

D3D12_CPU_DESCRIPTOR_HANDLE DepthBuffer::GetDsvHandle() const noexcept {
    return m_dsvHeap->GetCPUDescriptorHandleForHeapStart();
}
