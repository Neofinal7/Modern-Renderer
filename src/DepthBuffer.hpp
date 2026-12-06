#pragma once

#include <d3d12.h>
#include <D3D12MemAlloc.h>
#include <wrl/client.h>

#include <cstdint>

class DepthBuffer final {
public:
    static constexpr DXGI_FORMAT kResourceFormat = DXGI_FORMAT_R32_TYPELESS;
    static constexpr DXGI_FORMAT kFormat = DXGI_FORMAT_D32_FLOAT;
    static constexpr DXGI_FORMAT kSrvFormat = DXGI_FORMAT_R32_FLOAT;
    static constexpr float kClearDepth = 0.0f; // Infinite Reverse-Z clear value

    DepthBuffer() = default;
    ~DepthBuffer();

    DepthBuffer(const DepthBuffer&) = delete;
    DepthBuffer& operator=(const DepthBuffer&) = delete;
    DepthBuffer(DepthBuffer&&) = delete;
    DepthBuffer& operator=(DepthBuffer&&) = delete;

    [[nodiscard]] bool Initialize(
        ID3D12Device16* device,
        D3D12MA::Allocator* allocator,
        uint32_t width,
        uint32_t height);

    [[nodiscard]] bool Resize(
        ID3D12Device16* device,
        D3D12MA::Allocator* allocator,
        uint32_t width,
        uint32_t height);

    void Shutdown();

    void Transition(
        ID3D12GraphicsCommandList10* commandList,
        D3D12_BARRIER_LAYOUT layoutAfter,
        D3D12_BARRIER_SYNC syncAfter,
        D3D12_BARRIER_ACCESS accessAfter);
    void TransitionToWriteAndClear(ID3D12GraphicsCommandList10* commandList);
    void TransitionToDepthWrite(ID3D12GraphicsCommandList10* commandList);
    void TransitionToShaderRead(ID3D12GraphicsCommandList10* commandList);

    void CreateDepthSrv(
        ID3D12Device16* device,
        D3D12_CPU_DESCRIPTOR_HANDLE cpuHandle) const;

    [[nodiscard]] D3D12_CPU_DESCRIPTOR_HANDLE GetDsvHandle() const noexcept;
    [[nodiscard]] ID3D12Resource* GetResource() const noexcept {
        return m_allocation ? m_allocation->GetResource() : nullptr;
    }

private:
    bool CreateTexture(
        ID3D12Device16* device,
        D3D12MA::Allocator* allocator,
        uint32_t width,
        uint32_t height);

    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> m_dsvHeap;
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_allocation;
    D3D12_BARRIER_LAYOUT m_currentLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    D3D12_BARRIER_SYNC m_currentSync = D3D12_BARRIER_SYNC_NONE;
    D3D12_BARRIER_ACCESS m_currentAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;
    uint32_t m_width = 0;
    uint32_t m_height = 0;
};
