#pragma once

#include <D3D12MemAlloc.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <Windows.h>

#include <cstdint>
#include <string>

class Dx12Context;

struct DebugOverlayRootConstants {
    uint32_t ldrUavIndex;
    uint32_t overlaySrvIndex;
    uint32_t screenWidth;
    uint32_t screenHeight;
    uint32_t overlayWidth;
    uint32_t overlayHeight;
    int32_t originX;
    int32_t originY;
    uint32_t panelWidth;
    uint32_t panelHeight;
    uint32_t panelAlpha;
    uint32_t reserved[5];
};
static_assert(sizeof(DebugOverlayRootConstants) == 16 * sizeof(uint32_t),
    "DebugOverlayRootConstants must match 16 DWORDs.");

// Renders a small stats/debug text overlay into an R8G8B8A8 texture on the CPU
// (GDI) and blends it over the LDR target with a compute pass.
class DebugOverlay final {
public:
    static constexpr uint32_t kWidth = 768;
    static constexpr uint32_t kHeight = 384;
    static constexpr uint32_t kBytesPerPixel = 4;
    static constexpr uint32_t kRowPitch = (kWidth * kBytesPerPixel + 255u) & ~255u;
    static constexpr uint32_t kUploadBufferCount = 3; // must match Dx12Context::kBackBufferCount
    static constexpr int32_t kOriginX = 16;
    static constexpr int32_t kOriginY = 16;

    DebugOverlay() = default;
    ~DebugOverlay();

    DebugOverlay(const DebugOverlay&) = delete;
    DebugOverlay& operator=(const DebugOverlay&) = delete;
    DebugOverlay(DebugOverlay&&) = delete;
    DebugOverlay& operator=(DebugOverlay&&) = delete;

    [[nodiscard]] bool Initialize(Dx12Context& dx12);
    void Shutdown(Dx12Context& dx12);

    void SetEnabled(bool enabled) noexcept { m_enabled = enabled; }
    [[nodiscard]] bool IsEnabled() const noexcept { return m_enabled; }

    void Render(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        ID3D12Resource* ldrResource,
        uint32_t ldrUavIndex,
        uint32_t screenWidth,
        uint32_t screenHeight,
        uint32_t backBufferIndex,
        const std::string& text);

private:
    [[nodiscard]] bool CreateResources(Dx12Context& dx12);
    [[nodiscard]] bool CreatePipeline(Dx12Context& dx12);
    void DrawTextToDib(const std::string& text);

    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_pipelineState;
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_textureAllocation;
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_uploadAllocations[kUploadBufferCount];
    uint8_t* m_uploadMapped[kUploadBufferCount]{};
    uint32_t m_srvIndex = UINT32_MAX;
    D3D12_BARRIER_LAYOUT m_layout = D3D12_BARRIER_LAYOUT_UNDEFINED;

    HDC m_dc = nullptr;
    HBITMAP m_dib = nullptr;
    HGDIOBJ m_oldDib = nullptr;
    HFONT m_font = nullptr;
    HGDIOBJ m_oldFont = nullptr;
    void* m_dibBits = nullptr;
    int m_lineHeight = 16;
    uint32_t m_panelWidth = 0;
    uint32_t m_panelHeight = 0;

    bool m_enabled = true;
    bool m_initialized = false;
};