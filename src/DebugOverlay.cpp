#include "DebugOverlay.hpp"

#include "Dx12Context.hpp"
#include "SceneConstants.hpp"

#include <d3dx12.h>

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <vector>

namespace {

constexpr DXGI_FORMAT kOverlayFormat = DXGI_FORMAT_B8G8R8A8_UNORM;
constexpr uint8_t kPanelAlpha = 155;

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
    if (m_boldFont) {
        DeleteObject(m_boldFont);
        m_boldFont = nullptr;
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
        -15, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        ANTIALIASED_QUALITY, FIXED_PITCH | FF_MODERN, L"Consolas");
    m_boldFont = CreateFontW(
        -15, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE,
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
    if (m_boldFont) {
        DeleteObject(m_boldFont);
        m_boldFont = nullptr;
    }
    m_buttons.clear();
    m_hoveredButton = OverlayButtonId::None;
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

OverlayButtonId DebugOverlay::HitTest(int32_t clientX, int32_t clientY) const noexcept {
    if (!m_enabled || !m_initialized) {
        return OverlayButtonId::None;
    }
    const int32_t lx = clientX - kOriginX;
    const int32_t ly = clientY - kOriginY;
    for (const ButtonRect& btn : m_buttons) {
        if (lx >= btn.x && lx < btn.x + btn.w && ly >= btn.y && ly < btn.y + btn.h) {
            return btn.id;
        }
    }
    return OverlayButtonId::None;
}

void DebugOverlay::DrawUiToDib(const OverlayUiData& data) {
    if (!m_dc || !m_dibBits) {
        return;
    }

    std::memset(m_dibBits, 0, static_cast<size_t>(kRowPitch) * kHeight);
    m_buttons.clear();

    constexpr int32_t kPadX = 14;
    constexpr int32_t kPadY = 12;
    constexpr int32_t kMinPanelW = 736;
    constexpr COLORREF kColHeader = RGB(110, 231, 255);
    constexpr COLORREF kColLabel = RGB(168, 182, 200);
    constexpr COLORREF kColValue = RGB(248, 250, 252);
    constexpr COLORREF kColMuted = RGB(140, 154, 172);
    constexpr COLORREF kColRule = RGB(72, 88, 110);

    int32_t panelW = kMinPanelW;

    auto measureTextWidth = [&](bool bold, const char* text) -> int32_t {
        const std::wstring wide = Utf8ToWide(text);
        if (bold && m_boldFont) {
            SelectObject(m_dc, m_boldFont);
        } else {
            SelectObject(m_dc, m_font);
        }
        SIZE sz{};
        GetTextExtentPoint32W(m_dc, wide.c_str(), static_cast<int>(wide.size()), &sz);
        return static_cast<int32_t>(sz.cx);
    };

    auto drawTextAt = [&](int32_t x, int32_t y, COLORREF color, bool bold, const char* fmt, ...) {
        char buf[512];
        va_list args;
        va_start(args, fmt);
        std::vsnprintf(buf, sizeof(buf), fmt, args);
        va_end(args);

        const std::wstring wide = Utf8ToWide(buf);
        if (bold && m_boldFont) {
            SelectObject(m_dc, m_boldFont);
        } else {
            SelectObject(m_dc, m_font);
        }
        SetTextColor(m_dc, color);
        TextOutW(m_dc, x, y, wide.c_str(), static_cast<int>(wide.size()));
    };

    auto drawRule = [&](int32_t y) {
        RECT r{ kPadX, y, panelW - kPadX, y + 1 };
        HBRUSH b = CreateSolidBrush(kColRule);
        FillRect(m_dc, &r, b);
        DeleteObject(b);
    };

    auto drawButton = [&](OverlayButtonId id, int32_t x, int32_t y, int32_t minW, int32_t h,
                          COLORREF fillCol, COLORREF borderCol, COLORREF textCol, const char* label) -> int32_t {
        const int32_t textW = measureTextWidth(true, label);
        const int32_t w = std::max(minW, textW + 18);
        const bool hovered = (m_hoveredButton == id && id != OverlayButtonId::None);
        const RECT r{ x, y, x + w, y + h };
        HBRUSH fillBrush = CreateSolidBrush(hovered ? RGB(68, 88, 118) : fillCol);
        FillRect(m_dc, &r, fillBrush);
        DeleteObject(fillBrush);

        HBRUSH borderBrush = CreateSolidBrush(hovered ? RGB(190, 230, 255) : borderCol);
        FrameRect(m_dc, &r, borderBrush);
        DeleteObject(borderBrush);

        const std::wstring wide = Utf8ToWide(label);
        SelectObject(m_dc, m_boldFont ? m_boldFont : m_font);
        SetTextColor(m_dc, textCol);
        SIZE sz{};
        GetTextExtentPoint32W(m_dc, wide.c_str(), static_cast<int>(wide.size()), &sz);
        const int32_t tx = x + std::max(0, (w - static_cast<int32_t>(sz.cx)) / 2);
        const int32_t ty = y + std::max(0, (h - static_cast<int32_t>(sz.cy)) / 2);
        TextOutW(m_dc, tx, ty, wide.c_str(), static_cast<int>(wide.size()));

        if (id != OverlayButtonId::None) {
            m_buttons.push_back(ButtonRect{ id, x, y, w, h });
        }
        return w;
    };

    // Pre-compute required panel width so no button or header text ever clips.
    const char* vsyncText = data.vsyncEnabled ? "VSync: ON" : "VSync: OFF";
    const char* cullText = data.cullingEnabled ? "Cull: ON" : "Cull: OFF";
    const char* hzbText = data.hzbEnabled ? "HZB: ON" : "HZB: OFF";
    const bool swOn = data.swRasterEnabled && data.swRasterSupported;
    const char* swText = swOn ? "SW: ON" : "SW: OFF";
    char viewBuf[64];
    std::snprintf(viewBuf, sizeof(viewBuf), "View: %s", data.viewModeName.c_str());
    char errBuf[32];
    std::snprintf(errBuf, sizeof(errBuf), "Err:%.2fpx", data.errorThresholdPx);

    char tmBuf[48];
    std::snprintf(tmBuf, sizeof(tmBuf), "TM: %s", data.tonemapOperatorName.c_str());
    const char* autoExpText = data.autoExposureEnabled ? "AutoExp: ON" : "AutoExp: OFF";
    const char* bloomText = data.bloomEnabled ? "Bloom: ON" : "Bloom: OFF";
    char evBuf[32];
    std::snprintf(evBuf, sizeof(evBuf), "EV:%+.2f", data.exposureCompensationEv);
    char adapBuf[64]{};
    if (data.exposureTelemetryValid) {
        std::snprintf(adapBuf, sizeof(adapBuf), "Adap: %.2fx (EV%.1f)", data.exposureMultiplier, data.effectiveEv100);
    }

    char apBuf[32];
    if (data.cameraAperture >= 4.0f && std::abs(data.cameraAperture - std::round(data.cameraAperture)) < 0.05f) {
        std::snprintf(apBuf, sizeof(apBuf), "f/%.0f", data.cameraAperture);
    } else {
        std::snprintf(apBuf, sizeof(apBuf), "f/%.1f", data.cameraAperture);
    }
    char shBuf[32];
    PhysicalCameraExposure::FormatShutterSpeed(data.cameraShutterSpeed, shBuf, sizeof(shBuf));
    char isoBuf[32];
    std::snprintf(isoBuf, sizeof(isoBuf), "ISO %.0f", data.cameraIso);
    char camEvBuf[48];
    std::snprintf(
        camEvBuf, sizeof(camEvBuf),
        "%s EV%.1f",
        data.autoExposureEnabled ? "Base" : "Manual",
        data.cameraBaseEv100);
    char minEvBuf[32];
    std::snprintf(minEvBuf, sizeof(minEvBuf), "MinEV:%.1f", data.autoExpMinEv100);
    char maxEvBuf[32];
    std::snprintf(maxEvBuf, sizeof(maxEvBuf), "MaxEV:%.1f", data.autoExpMaxEv100);
    char sunShBuf[40];
    std::snprintf(sunShBuf, sizeof(sunShBuf), "SunSh: %s", data.sunShadowQualityName.empty() ? "Off" : data.sunShadowQualityName.c_str());
    char locShBuf[40];
    std::snprintf(locShBuf, sizeof(locShBuf), "LocSh: %s", data.localShadowQualityName.empty() ? "Off" : data.localShadowQualityName.c_str());
    const char* lightsText = data.localLightsEnabled ? "Lights: ON" : "Lights: OFF";
    const char* flashText = data.flashlightEnabled ? "Flash: ON" : "Flash: OFF";
    const char* pcssText = data.pcssEnabled ? "PCSS: ON" : "PCSS: OFF";

    constexpr int32_t kBtnH = 26;
    constexpr int32_t kGap = 6;
    int32_t rowW = kPadX;
    rowW += std::max(88, measureTextWidth(true, vsyncText) + 18) + kGap;
    rowW += std::max(80, measureTextWidth(true, cullText) + 18) + kGap;
    if (data.isEternaPoly) {
        rowW += std::max(74, measureTextWidth(true, hzbText) + 18) + kGap;
        rowW += std::max(68, measureTextWidth(true, swText) + 18) + kGap;
    }
    rowW += std::max(120, measureTextWidth(true, viewBuf) + 18);
    if (data.isEternaPoly) {
        rowW += kGap + 26 + 6 + measureTextWidth(false, errBuf) + 6 + 26;
    }
    rowW += kPadX;

    int32_t row2W = kPadX;
    row2W += std::max(108, measureTextWidth(true, tmBuf) + 18) + kGap;
    row2W += std::max(104, measureTextWidth(true, autoExpText) + 18) + kGap;
    row2W += std::max(88, measureTextWidth(true, bloomText) + 18) + kGap;
    row2W += 26 + 6 + measureTextWidth(false, evBuf) + 6 + 26;
    if (data.exposureTelemetryValid) {
        row2W += 12 + measureTextWidth(false, adapBuf);
    }
    row2W += kPadX;

    int32_t row3W = kPadX;
    row3W += 26 + 6 + measureTextWidth(false, apBuf) + 6 + 26 + 10;
    row3W += 26 + 6 + measureTextWidth(false, shBuf) + 6 + 26 + 10;
    row3W += 26 + 6 + measureTextWidth(false, isoBuf) + 6 + 26 + 10;
    row3W += std::max(60, measureTextWidth(true, "Reset") + 18) + 12;
    row3W += measureTextWidth(false, camEvBuf);
    row3W += kPadX;

    int32_t row4W = kPadX;
    row4W += 26 + 6 + measureTextWidth(false, minEvBuf) + 6 + 26 + 10;
    row4W += 26 + 6 + measureTextWidth(false, maxEvBuf) + 6 + 26 + 12;
    row4W += std::max(106, measureTextWidth(true, sunShBuf) + 18) + kGap;
    row4W += std::max(106, measureTextWidth(true, locShBuf) + 18) + kGap;
    row4W += std::max(96, measureTextWidth(true, lightsText) + 18) + kGap;
    row4W += std::max(88, measureTextWidth(true, flashText) + 18) + kGap;
    row4W += std::max(82, measureTextWidth(true, pcssText) + 18) + 10;
    row4W += kPadX;

    panelW = std::clamp(std::max({ rowW, row2W, row3W, row4W }), kMinPanelW, static_cast<int32_t>(kWidth));

    int32_t y = kPadY;

    // 1. Header
    drawTextAt(
        kPadX, y, kColHeader, true, "%s",
        data.isEternaPoly ? "ETERNAPOLY VIRTUAL GEOMETRY" : "LOD 0 MESHLET PIPELINE");
    drawTextAt(
        kPadX + 224, y, kColLabel, false, "|  %s  |  %ux%u",
        data.adapterName.c_str(), data.width, data.height);
    y += 22;
    drawRule(y);
    y += 8;

    // 2. Interactive Controls Bar
    int32_t bx = kPadX;

    const COLORREF onFill = RGB(22, 68, 56);
    const COLORREF onBorder = RGB(74, 222, 128);
    const COLORREF onText = RGB(187, 247, 208);
    const COLORREF offFill = RGB(68, 30, 36);
    const COLORREF offBorder = RGB(248, 113, 113);
    const COLORREF offText = RGB(254, 202, 202);
    const COLORREF neuFill = RGB(36, 48, 68);
    const COLORREF neuBorder = RGB(100, 124, 158);

    bx += drawButton(
        OverlayButtonId::ToggleVSync, bx, y, 88, kBtnH,
        data.vsyncEnabled ? RGB(28, 56, 92) : onFill,
        data.vsyncEnabled ? RGB(96, 165, 250) : onBorder,
        data.vsyncEnabled ? RGB(191, 219, 254) : onText,
        vsyncText) + kGap;

    bx += drawButton(
        OverlayButtonId::ToggleCulling, bx, y, 80, kBtnH,
        data.cullingEnabled ? onFill : offFill,
        data.cullingEnabled ? onBorder : offBorder,
        data.cullingEnabled ? onText : offText,
        cullText) + kGap;

    if (data.isEternaPoly) {
        bx += drawButton(
            OverlayButtonId::ToggleHzb, bx, y, 74, kBtnH,
            data.hzbEnabled ? onFill : offFill,
            data.hzbEnabled ? onBorder : offBorder,
            data.hzbEnabled ? onText : offText,
            hzbText) + kGap;

        bx += drawButton(
            OverlayButtonId::ToggleSwRaster, bx, y, 68, kBtnH,
            swOn ? onFill : offFill,
            swOn ? onBorder : offBorder,
            swOn ? onText : offText,
            swText) + kGap;
    }

    bx += drawButton(
        OverlayButtonId::CycleViewMode, bx, y, 120, kBtnH,
        neuFill, neuBorder, kColValue, viewBuf) + kGap;

    if (data.isEternaPoly) {
        bx += drawButton(OverlayButtonId::ErrorMinus, bx, y, 26, kBtnH, neuFill, neuBorder, kColValue, "-") + 6;
        drawTextAt(bx, y + 5, kColValue, false, "%s", errBuf);
        bx += measureTextWidth(false, errBuf) + 6;
        drawButton(OverlayButtonId::ErrorPlus, bx, y, 26, kBtnH, neuFill, neuBorder, kColValue, "+");
    }

    y += kBtnH + 6;

    // 2b. HDR Post-Processing Controls Bar
    int32_t hbx = kPadX;
    hbx += drawButton(
        OverlayButtonId::CycleTonemapper, hbx, y, 108, kBtnH,
        neuFill, neuBorder, kColValue, tmBuf) + kGap;

    hbx += drawButton(
        OverlayButtonId::ToggleAutoExposure, hbx, y, 104, kBtnH,
        data.autoExposureEnabled ? onFill : offFill,
        data.autoExposureEnabled ? onBorder : offBorder,
        data.autoExposureEnabled ? onText : offText,
        autoExpText) + kGap;

    hbx += drawButton(
        OverlayButtonId::ToggleBloom, hbx, y, 88, kBtnH,
        data.bloomEnabled ? onFill : offFill,
        data.bloomEnabled ? onBorder : offBorder,
        data.bloomEnabled ? onText : offText,
        bloomText) + kGap;

    hbx += drawButton(OverlayButtonId::ExposureMinus, hbx, y, 26, kBtnH, neuFill, neuBorder, kColValue, "-") + 6;
    drawTextAt(hbx, y + 5, kColValue, false, "%s", evBuf);
    hbx += measureTextWidth(false, evBuf) + 6;
    hbx += drawButton(OverlayButtonId::ExposurePlus, hbx, y, 26, kBtnH, neuFill, neuBorder, kColValue, "+");
    if (data.exposureTelemetryValid) {
        drawTextAt(hbx + 12, y + 5, kColLabel, false, "%s", adapBuf);
    }

    y += kBtnH + 6;

    // 2c. Physical Camera Exposure Controls Bar
    int32_t cbx = kPadX;
    cbx += drawButton(OverlayButtonId::ApertureMinus, cbx, y, 26, kBtnH, neuFill, neuBorder, kColValue, "-") + 6;
    drawTextAt(cbx, y + 5, kColValue, false, "%s", apBuf);
    cbx += measureTextWidth(false, apBuf) + 6;
    cbx += drawButton(OverlayButtonId::AperturePlus, cbx, y, 26, kBtnH, neuFill, neuBorder, kColValue, "+") + 10;

    cbx += drawButton(OverlayButtonId::ShutterMinus, cbx, y, 26, kBtnH, neuFill, neuBorder, kColValue, "-") + 6;
    drawTextAt(cbx, y + 5, kColValue, false, "%s", shBuf);
    cbx += measureTextWidth(false, shBuf) + 6;
    cbx += drawButton(OverlayButtonId::ShutterPlus, cbx, y, 26, kBtnH, neuFill, neuBorder, kColValue, "+") + 10;

    cbx += drawButton(OverlayButtonId::IsoMinus, cbx, y, 26, kBtnH, neuFill, neuBorder, kColValue, "-") + 6;
    drawTextAt(cbx, y + 5, kColValue, false, "%s", isoBuf);
    cbx += measureTextWidth(false, isoBuf) + 6;
    cbx += drawButton(OverlayButtonId::IsoPlus, cbx, y, 26, kBtnH, neuFill, neuBorder, kColValue, "+") + 10;

    cbx += drawButton(OverlayButtonId::ResetExposure, cbx, y, 60, kBtnH, neuFill, neuBorder, kColValue, "Reset");
    drawTextAt(cbx + 12, y + 5, data.autoExposureEnabled ? kColLabel : kColValue, false, "%s", camEvBuf);

    y += kBtnH + 6;

    // 2d. Auto-Exposure EV100 Clamp Controls Bar (Min/Max EV100)
    int32_t ebx = kPadX;
    ebx += drawButton(OverlayButtonId::AutoExpMinEvMinus, ebx, y, 26, kBtnH, neuFill, neuBorder, kColValue, "-") + 6;
    drawTextAt(ebx, y + 5, kColValue, false, "%s", minEvBuf);
    ebx += measureTextWidth(false, minEvBuf) + 6;
    ebx += drawButton(OverlayButtonId::AutoExpMinEvPlus, ebx, y, 26, kBtnH, neuFill, neuBorder, kColValue, "+") + 10;

    ebx += drawButton(OverlayButtonId::AutoExpMaxEvMinus, ebx, y, 26, kBtnH, neuFill, neuBorder, kColValue, "-") + 6;
    drawTextAt(ebx, y + 5, kColValue, false, "%s", maxEvBuf);
    ebx += measureTextWidth(false, maxEvBuf) + 6;
    ebx += drawButton(OverlayButtonId::AutoExpMaxEvPlus, ebx, y, 26, kBtnH, neuFill, neuBorder, kColValue, "+") + 12;
    if (data.isEternaPoly) {
        ebx += drawButton(
            OverlayButtonId::CycleSunShadowQuality, ebx, y, 106, kBtnH,
            data.sunShadowsOn ? onFill : offFill,
            data.sunShadowsOn ? onBorder : offBorder,
            data.sunShadowsOn ? onText : offText,
            sunShBuf) + kGap;
        ebx += drawButton(
            OverlayButtonId::CycleLocalShadowQuality, ebx, y, 106, kBtnH,
            data.localShadowsOn ? onFill : offFill,
            data.localShadowsOn ? onBorder : offBorder,
            data.localShadowsOn ? onText : offText,
            locShBuf) + kGap;
        ebx += drawButton(
            OverlayButtonId::ToggleLocalLights, ebx, y, 96, kBtnH,
            data.localLightsEnabled ? onFill : offFill,
            data.localLightsEnabled ? onBorder : offBorder,
            data.localLightsEnabled ? onText : offText,
            lightsText) + kGap;
        ebx += drawButton(
            OverlayButtonId::ToggleFlashlight, ebx, y, 88, kBtnH,
            data.flashlightEnabled ? onFill : offFill,
            data.flashlightEnabled ? onBorder : offBorder,
            data.flashlightEnabled ? onText : offText,
            flashText) + kGap;
        drawButton(
            OverlayButtonId::TogglePcss, ebx, y, 82, kBtnH,
            data.pcssEnabled ? onFill : offFill,
            data.pcssEnabled ? onBorder : offBorder,
            data.pcssEnabled ? onText : offText,
            pcssText);
    }

    y += kBtnH + 8;
    drawRule(y);
    y += 8;

    // 3. Performance Summary & Pass Breakdown
    if (data.gpuTimingsValid) {
        drawTextAt(
            kPadX, y, kColValue, true,
            "FPS: %.1f   |   CPU: %.2f ms   |   GPU: %.2f ms   |   Cam Speed: %.1f m/s",
            data.fps, data.cpuFrameMs, data.gpuFrameMs, data.cameraMoveSpeed);
        y += 22;

        const int32_t col2X = kPadX + 344;
        if (data.isEternaPoly) {
            drawTextAt(kPadX, y, kColLabel, false, "Cull (2-Phase):  ");
            drawTextAt(kPadX + 168, y, kColValue, false, "%5.2f ms", data.cullMs);
            drawTextAt(col2X, y, kColLabel, false, "VisShade (CS):   ");
            drawTextAt(col2X + 168, y, kColValue, false, "%5.2f ms", data.visShadeMs);
            y += 18;

            drawTextAt(kPadX, y, kColLabel, false, "VisRaster (HW+SW):");
            drawTextAt(kPadX + 168, y, kColValue, false, "%5.2f ms", data.visRasterMs);
            drawTextAt(col2X, y, kColLabel, false, "Sky + Blend:     ");
            drawTextAt(col2X + 168, y, kColValue, false, "%5.2f ms", data.skyMs + data.alphaBlendMs);
            y += 18;

            drawTextAt(kPadX, y, kColLabel, false, "HZB Build:       ");
            drawTextAt(kPadX + 168, y, kColValue, false, "%5.2f ms", data.hzbMs);
            drawTextAt(col2X, y, kColLabel, false, "ES / TM + UI:    ");
            drawTextAt(col2X + 168, y, kColValue, false, "%4.2f / %.2f ms", data.eternaShadowMs, data.postProcessMs + data.overlayMs);
            y += 20;
        } else {
            drawTextAt(kPadX, y, kColLabel, false, "LOD0 Opaque+Mask:");
            drawTextAt(kPadX + 168, y, kColValue, false, "%5.2f ms", data.visShadeMs);
            drawTextAt(col2X, y, kColLabel, false, "Sky + Blend:     ");
            drawTextAt(col2X + 168, y, kColValue, false, "%5.2f ms", data.skyMs + data.alphaBlendMs);
            y += 18;

            drawTextAt(kPadX, y, kColLabel, false, "Tonemap + UI:    ");
            drawTextAt(kPadX + 168, y, kColValue, false, "%5.2f ms", data.postProcessMs + data.overlayMs);
            y += 20;
        }
    } else {
        drawTextAt(
            kPadX, y, kColValue, true,
            "FPS: %.1f   |   CPU: %.2f ms   |   GPU: collecting...   |   Cam Speed: %.1f m/s",
            data.fps, data.cpuFrameMs, data.cameraMoveSpeed);
        y += 24;
    }

    drawRule(y);
    y += 8;

    // 4. Scene & Cut Stats
    if (data.isEternaPoly) {
        drawTextAt(
            kPadX, y, kColLabel, false,
            "Scene: %llu src tris (%u inst, %u groups)  |  Pages: %u/%u (%.1f/%.1f MB)",
            static_cast<unsigned long long>(data.sourceTriangles),
            data.instanceCount,
            data.groupOrMeshletCount,
            data.residentPages,
            data.totalPages,
            data.residentMb,
            data.poolCapacityMb);
        y += 18;

        if (data.cullStatsValid) {
            drawTextAt(
                kPadX, y, kColLabel, false,
                "Cut:   %llu tris | %u cl (HW:%u SW:%u Mask:%u Blend:%u) | Cull(F:%u HZB:%u)",
                static_cast<unsigned long long>(data.visibleTriangles),
                data.visibleClusters,
                data.hwClusters,
                data.swClusters,
                data.maskClusters,
                data.blendClusters,
                data.culledFrustumCone,
                data.culledHzb);
            y += 18;
        }
        if (data.eternaShadowStatsValid) {
            drawTextAt(
                kPadX, y, kColLabel, false,
                "ES: sun %u/%u (d:%u) | loc %u/%u (d:%u f:%u) %u/%uL %uV [1k:%u 512:%u 256:%u 128:%u]",
                data.eternaShadowCachedHits, data.eternaShadowReqPages, data.eternaShadowDirtyPages,
                data.localShadowCachedHits, data.localShadowReqPages, data.localShadowDirtyPages, data.localShadowAllocFails,
                data.localShadowLights, data.localLightCount, data.localShadowViews,
                data.localViews1024, data.localViews512, data.localViews256, data.localViews128);
            y += 20;
        }
    } else {
        drawTextAt(
            kPadX, y, kColLabel, false,
            "Scene: %llu tris  |  %u inst  |  %u meshlets (HW:%u Mask:%u Blend:%u)",
            static_cast<unsigned long long>(data.sourceTriangles),
            data.instanceCount,
            data.groupOrMeshletCount,
            data.hwClusters,
            data.maskClusters,
            data.blendClusters);
        y += 20;
    }

    // 5. Footer Hint
    drawTextAt(
        kPadX, y, kColMuted, false,
        "[Ctrl+L] Sun [G/Shift+G] Sh [L] Lights [F] Flash [T] TM [X] Auto [M] View [V] Hide");
    y += 20;

    m_panelWidth = static_cast<uint32_t>(panelW);
    m_panelHeight = static_cast<uint32_t>(std::min<int32_t>(static_cast<int32_t>(kHeight), y + kPadY - 4));
}

void DebugOverlay::Render(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    ID3D12Resource* ldrResource,
    uint32_t ldrUavIndex,
    uint32_t screenWidth,
    uint32_t screenHeight,
    uint32_t backBufferIndex,
    const OverlayUiData& data) {
    if (!m_initialized || !m_enabled || !m_pipelineState || !m_textureAllocation ||
        backBufferIndex >= kUploadBufferCount || !ldrResource) {
        return;
    }

    DrawUiToDib(data);

    const uint32_t copyHeight = std::clamp(m_panelHeight, 1u, kHeight);
    const uint8_t* srcRows = static_cast<const uint8_t*>(m_dibBits);
    uint8_t* dstRows = m_uploadMapped[backBufferIndex];
    for (uint32_t y = 0; y < copyHeight; ++y) {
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
    const D3D12_BOX copyBox{
        .left = 0,
        .top = 0,
        .front = 0,
        .right = kWidth,
        .bottom = copyHeight,
        .back = 1,
    };
    commandList->CopyTextureRegion(&dstLocation, 0, 0, 0, &srcLocation, &copyBox);

    const D3D12_TEXTURE_BARRIER postCopyBarriers[2] = {
        {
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
        },
        {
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
        },
    };
    const D3D12_BARRIER_GROUP postCopyGroup{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 2,
        .pTextureBarriers = postCopyBarriers,
    };
    commandList->Barrier(1, &postCopyGroup);
    m_layout = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;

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
    commandList->Dispatch((kWidth + 7u) / 8u, (copyHeight + 7u) / 8u, 1);
}