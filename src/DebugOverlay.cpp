#include "DebugOverlay.hpp"

#include "Dx12Context.hpp"

#include <d3dx12.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <vector>

namespace {

constexpr DXGI_FORMAT kOverlayFormat = DXGI_FORMAT_B8G8R8A8_UNORM;
constexpr int kPanelPadding = 8;
constexpr uint8_t kPanelAlpha = 140;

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

std::wstring Utf8ToWide(std::string_view input) {
    if (input.empty()) {
        return {};
    }
    const int required = MultiByteToWideChar(
        CP_UTF8, 0, input.data(), static_cast<int>(input.size()), nullptr, 0);
    if (required <= 0) {
        return std::wstring(input.begin(), input.end());
    }
    std::wstring result(static_cast<size_t>(required), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, input.data(), static_cast<int>(input.size()), result.data(), required);
    return result;
}

} // namespace

DebugOverlay::~DebugOverlay() {
    if (m_dc) {
        if (m_oldFont) {
            SelectObject(m_dc, m_oldFont);
        }
        if (m_oldDib) {
            SelectObject(m_dc, m_oldDib);
        }
        DeleteDC(m_dc);
        m_dc = nullptr;
    }
    if (m_dib) {
        DeleteObject(m_dib);
        m_dib = nullptr;
    }
    if (m_font) {
        DeleteObject(m_font);
        m_font = nullptr;
    }
}

bool DebugOverlay::Initialize(Dx12Context& dx12) {
    static_assert(kUploadBufferCount == Dx12Context::kBackBufferCount,
        "DebugOverlay upload buffers must match swapchain back buffer count.");

    if (m_initialized) {
        return true;
    }
    if (!dx12.GetDevice() || !dx12.GetAllocator()) {
        return false;
    }

    m_dc = CreateCompatibleDC(nullptr);
    if (!m_dc) {
        std::fprintf(stderr, "[DX12 ERROR] CreateCompatibleDC(DebugOverlay) failed.\n");
        return false;
    }

    BITMAPINFO bmi{};
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = static_cast<LONG>(kWidth);
    bmi.bmiHeader.biHeight = -static_cast<LONG>(kHeight); // top-down
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;
    m_dib = CreateDIBSection(m_dc, &bmi, DIB_RGB_COLORS, &m_dibBits, nullptr, 0);
    if (!m_dib || !m_dibBits) {
        std::fprintf(stderr, "[DX12 ERROR] CreateDIBSection(DebugOverlay) failed.\n");
        Shutdown(dx12);
        return false;
    }
    m_oldDib = SelectObject(m_dc, m_dib);

    m_font = CreateFontW(
        -16, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        ANTIALIASED_QUALITY, FIXED_PITCH | FF_MODERN, L"Consolas");
    if (!m_font) {
        m_font = static_cast<HFONT>(GetStockObject(ANSI_FIXED_FONT));
    }
    if (!m_font) {
        std::fprintf(stderr, "[DX12 ERROR] Failed to create DebugOverlay font.\n");
        Shutdown(dx12);
        return false;
    }
    m_oldFont = SelectObject(m_dc, m_font);
    SetBkMode(m_dc, TRANSPARENT);
    SetTextColor(m_dc, RGB(255, 255, 255));

    TEXTMETRICW textMetrics{};
    if (GetTextMetricsW(m_dc, &textMetrics)) {
        m_lineHeight = std::max(1, static_cast<int>(textMetrics.tmHeight + textMetrics.tmExternalLeading));
    }

    if (!CreateResources(dx12) || !CreatePipeline(dx12)) {
        Shutdown(dx12);
        return false;
    }

    m_initialized = true;
    return true;
}

void DebugOverlay::Shutdown(Dx12Context& dx12) {
    if (m_srvIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(m_srvIndex);
        m_srvIndex = Dx12Context::kInvalidDescriptorIndex;
    }
    for (uint32_t i = 0; i < kUploadBufferCount; ++i) {
        if (m_uploadAllocations[i] && m_uploadMapped[i]) {
            m_uploadAllocations[i]->GetResource()->Unmap(0, nullptr);
            m_uploadMapped[i] = nullptr;
        }
        m_uploadAllocations[i].Reset();
    }
    m_textureAllocation.Reset();
    m_pipelineState.Reset();
    m_layout = D3D12_BARRIER_LAYOUT_UNDEFINED;

    if (m_dc) {
        if (m_oldFont) {
            SelectObject(m_dc, m_oldFont);
            m_oldFont = nullptr;
        }
        if (m_oldDib) {
            SelectObject(m_dc, m_oldDib);
            m_oldDib = nullptr;
        }
        DeleteDC(m_dc);
        m_dc = nullptr;
    }
    if (m_dib) {
        DeleteObject(m_dib);
        m_dib = nullptr;
        m_dibBits = nullptr;
    }
    if (m_font) {
        DeleteObject(m_font);
        m_font = nullptr;
    }
    m_initialized = false;
}

bool DebugOverlay::CreateResources(Dx12Context& dx12) {
    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();

    const D3D12_RESOURCE_DESC1 textureDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        .Alignment = 0,
        .Width = kWidth,
        .Height = kHeight,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = kOverlayFormat,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN,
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
    HRESULT hr = allocator->CreateResource3(
        &defaultAllocDesc,
        &textureDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &m_textureAllocation,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreateResource3(DebugOverlayTexture) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        return false;
    }
    m_textureAllocation->SetName(L"DebugOverlayTexture");
    m_textureAllocation->GetResource()->SetName(L"DebugOverlayTexture");

    m_srvIndex = dx12.AllocateBindlessSlot();
    if (m_srvIndex == Dx12Context::kInvalidDescriptorIndex) {
        std::fprintf(stderr, "[DX12 ERROR] Bindless descriptor heap exhausted for DebugOverlay SRV.\n");
        return false;
    }
    const D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{
        .Format = kOverlayFormat,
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
        m_textureAllocation->GetResource(),
        &srvDesc,
        dx12.GetBindlessCpuHandle(m_srvIndex));

    const D3D12_RESOURCE_DESC1 uploadDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = static_cast<uint64_t>(kRowPitch) * kHeight,
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };
    const D3D12MA::ALLOCATION_DESC uploadAllocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_UPLOAD,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    for (uint32_t i = 0; i < kUploadBufferCount; ++i) {
        hr = allocator->CreateResource3(
            &uploadAllocDesc,
            &uploadDesc,
            D3D12_BARRIER_LAYOUT_UNDEFINED,
            nullptr,
            0,
            nullptr,
            &m_uploadAllocations[i],
            IID_NULL,
            nullptr);
        if (FAILED(hr)) {
            std::fprintf(stderr, "[DX12 ERROR] CreateResource3(DebugOverlayUpload_%u) failed (0x%08lX)\n", i, static_cast<unsigned long>(hr));
            return false;
        }
        wchar_t name[64];
        swprintf_s(name, L"DebugOverlayUpload_%u", i);
        m_uploadAllocations[i]->SetName(name);
        m_uploadAllocations[i]->GetResource()->SetName(name);

        const D3D12_RANGE readRange{ 0, 0 };
        hr = m_uploadAllocations[i]->GetResource()->Map(0, &readRange, reinterpret_cast<void**>(&m_uploadMapped[i]));
        if (FAILED(hr)) {
            std::fprintf(stderr, "[DX12 ERROR] Map(DebugOverlayUpload_%u) failed (0x%08lX)\n", i, static_cast<unsigned long>(hr));
            return false;
        }
    }

    m_layout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    return true;
}

bool DebugOverlay::CreatePipeline(Dx12Context& dx12) {
    const std::filesystem::path exeDir = GetExecutableDir();
    if (exeDir.empty()) {
        std::fprintf(stderr, "[DX12 ERROR] Failed to determine executable directory for DebugOverlay shader.\n");
        return false;
    }

    std::vector<uint8_t> csBytecode;
    if (!ReadShaderBytecode(exeDir / L"shaders" / L"debug_overlay.cs.dxil", csBytecode)) {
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

    const HRESULT hr = dx12.GetDevice()->CreatePipelineState(&streamDesc, IID_PPV_ARGS(&m_pipelineState));
    if (FAILED(hr)) {
        std::fprintf(stderr, "[DX12 ERROR] CreatePipelineState(DebugOverlayComputePSO) failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        return false;
    }
    m_pipelineState->SetName(L"DebugOverlayComputePSO");
    return true;
}

void DebugOverlay::DrawTextToDib(const std::string& text) {
    if (!m_dc || !m_dibBits) {
        return;
    }

    std::memset(m_dibBits, 0, static_cast<size_t>(kRowPitch) * kHeight);
    m_panelWidth = 0;
    m_panelHeight = 0;
    if (text.empty()) {
        return;
    }

    std::vector<std::wstring> lines;
    size_t start = 0;
    for (;;) {
        const size_t newline = text.find('\n', start);
        const size_t end = (newline == std::string::npos) ? text.size() : newline;
        lines.push_back(Utf8ToWide(std::string_view(text).substr(start, end - start)));
        if (newline == std::string::npos) {
            break;
        }
        start = newline + 1;
    }

    int maxLineWidth = 0;
    for (const std::wstring& line : lines) {
        if (line.empty()) {
            continue;
        }
        SIZE extent{};
        if (GetTextExtentPoint32W(m_dc, line.c_str(), static_cast<int>(line.size()), &extent)) {
            maxLineWidth = std::max(maxLineWidth, static_cast<int>(extent.cx));
        }
    }

    const int lineCount = static_cast<int>(lines.size());
    const int panelWidth = std::min(static_cast<int>(kWidth), maxLineWidth + kPanelPadding * 2);
    const int panelHeight = std::min(
        static_cast<int>(kHeight),
        lineCount * m_lineHeight + kPanelPadding * 2);
    m_panelWidth = static_cast<uint32_t>(std::max(panelWidth, 0));
    m_panelHeight = static_cast<uint32_t>(std::max(panelHeight, 0));

    for (int i = 0; i < lineCount; ++i) {
        const std::wstring& line = lines[static_cast<size_t>(i)];
        if (line.empty()) {
            continue;
        }
        const int y = kPanelPadding + i * m_lineHeight;
        if (y + m_lineHeight > static_cast<int>(kHeight)) {
            break;
        }
        TextOutW(m_dc, kPanelPadding, y, line.c_str(), static_cast<int>(line.size()));
    }

    // The DIB now holds white text coverage in RGB (GDI leaves the cleared
    // alpha untouched). The overlay compute shader derives panel alpha from
    // the panel rect and combines it with text coverage: A_out = P + T - P*T.
}

void DebugOverlay::Render(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    ID3D12Resource* ldrResource,
    uint32_t ldrUavIndex,
    uint32_t screenWidth,
    uint32_t screenHeight,
    uint32_t backBufferIndex,
    const std::string& text) {
    if (!m_initialized || !m_enabled || !m_pipelineState || !m_textureAllocation ||
        backBufferIndex >= kUploadBufferCount || !ldrResource) {
        return;
    }

    DrawTextToDib(text);

    const uint8_t* srcRows = static_cast<const uint8_t*>(m_dibBits);
    uint8_t* dstRows = m_uploadMapped[backBufferIndex];
    for (uint32_t y = 0; y < kHeight; ++y) {
        std::memcpy(
            dstRows + static_cast<size_t>(y) * kRowPitch,
            srcRows + static_cast<size_t>(y) * kRowPitch,
            static_cast<size_t>(kWidth) * kBytesPerPixel);
    }

    const bool fromUndefined = (m_layout == D3D12_BARRIER_LAYOUT_UNDEFINED);
    const D3D12_TEXTURE_BARRIER toCopyBarrier{
        .SyncBefore = fromUndefined ? D3D12_BARRIER_SYNC_NONE : D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        .SyncAfter = D3D12_BARRIER_SYNC_COPY,
        .AccessBefore = fromUndefined ? D3D12_BARRIER_ACCESS_NO_ACCESS : D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        .AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST,
        .LayoutBefore = m_layout,
        .LayoutAfter = D3D12_BARRIER_LAYOUT_COPY_DEST,
        .pResource = m_textureAllocation->GetResource(),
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
    const D3D12_BARRIER_GROUP toCopyGroup{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 1,
        .pTextureBarriers = &toCopyBarrier,
    };
    commandList->Barrier(1, &toCopyGroup);

    const D3D12_PLACED_SUBRESOURCE_FOOTPRINT srcFootprint{
        .Offset = 0,
        .Footprint = {
            .Format = kOverlayFormat,
            .Width = kWidth,
            .Height = kHeight,
            .Depth = 1,
            .RowPitch = kRowPitch,
        },
    };
    const D3D12_TEXTURE_COPY_LOCATION srcLocation{
        .pResource = m_uploadAllocations[backBufferIndex]->GetResource(),
        .Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        .PlacedFootprint = srcFootprint,
    };
    const D3D12_TEXTURE_COPY_LOCATION dstLocation{
        .pResource = m_textureAllocation->GetResource(),
        .Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        .SubresourceIndex = 0,
    };
    commandList->CopyTextureRegion(&dstLocation, 0, 0, 0, &srcLocation, nullptr);

    const D3D12_TEXTURE_BARRIER toSrvBarrier{
        .SyncBefore = D3D12_BARRIER_SYNC_COPY,
        .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        .AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST,
        .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        .LayoutBefore = D3D12_BARRIER_LAYOUT_COPY_DEST,
        .LayoutAfter = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        .pResource = m_textureAllocation->GetResource(),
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
    m_layout = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;

    const D3D12_TEXTURE_BARRIER ldrUavBarrier{
        .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        .LayoutBefore = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        .LayoutAfter = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        .pResource = ldrResource,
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
    const D3D12_BARRIER_GROUP ldrUavGroup{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 1,
        .pTextureBarriers = &ldrUavBarrier,
    };
    commandList->Barrier(1, &ldrUavGroup);

    const DebugOverlayRootConstants rootConstants{
        .ldrUavIndex = ldrUavIndex,
        .overlaySrvIndex = m_srvIndex,
        .screenWidth = screenWidth,
        .screenHeight = screenHeight,
        .overlayWidth = kWidth,
        .overlayHeight = kHeight,
        .originX = kOriginX,
        .originY = kOriginY,
        .panelWidth = m_panelWidth,
        .panelHeight = m_panelHeight,
        .panelAlpha = kPanelAlpha,
        .reserved = {},
    };

    commandList->SetComputeRootSignature(rootSignature);
    commandList->SetPipelineState(m_pipelineState.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &rootConstants, 0);
    commandList->Dispatch((screenWidth + 7u) / 8u, (screenHeight + 7u) / 8u, 1);
}