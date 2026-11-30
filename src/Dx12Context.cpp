#include "Dx12Context.hpp"

#include <d3d12sdklayers.h>
#include <d3dx12.h>
#include <dxgidebug.h>

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using Microsoft::WRL::ComPtr;

void LogMessage(const char* prefix, const char* message) {
    char buffer[2048];
    std::snprintf(buffer, sizeof(buffer), "[%s] %s\n", prefix, message);
    OutputDebugStringA(buffer);
    std::fprintf(stderr, "%s", buffer);
}

void LogHrError(const char* operation, HRESULT hr) {
    char buffer[512];
    std::snprintf(buffer, sizeof(buffer), "%s failed (HRESULT = 0x%08lX)", operation, static_cast<unsigned long>(hr));
    LogMessage("DX12 ERROR", buffer);
}

const char* ShaderModelToString(D3D_SHADER_MODEL sm) noexcept {
    switch (sm) {
    case D3D_SHADER_MODEL_6_10: return "6.10";
    case D3D_SHADER_MODEL_6_9:  return "6.9";
    case D3D_SHADER_MODEL_6_8:  return "6.8";
    case D3D_SHADER_MODEL_6_7:  return "6.7";
    case D3D_SHADER_MODEL_6_6:  return "6.6";
    case D3D_SHADER_MODEL_6_5:  return "6.5";
    case D3D_SHADER_MODEL_6_4:  return "6.4";
    case D3D_SHADER_MODEL_6_3:  return "6.3";
    case D3D_SHADER_MODEL_6_2:  return "6.2";
    case D3D_SHADER_MODEL_6_1:  return "6.1";
    case D3D_SHADER_MODEL_6_0:  return "6.0";
    case D3D_SHADER_MODEL_5_1:  return "5.1";
    default:                    return "Unknown";
    }
}

void ReportLiveDxgiObjects() {
    using PfnDxgiGetDebugInterface1 = HRESULT(WINAPI*)(UINT, REFIID, void**);
    HMODULE dxgiModule = GetModuleHandleW(L"dxgi.dll");
    if (!dxgiModule) {
        return;
    }

    auto getDebugInterface1 = reinterpret_cast<PfnDxgiGetDebugInterface1>(
        GetProcAddress(dxgiModule, "DXGIGetDebugInterface1"));
    if (!getDebugInterface1) {
        return;
    }

    ComPtr<IDXGIDebug1> dxgiDebug;
    if (SUCCEEDED(getDebugInterface1(0, IID_PPV_ARGS(&dxgiDebug)))) {
        dxgiDebug->ReportLiveObjects(
            DXGI_DEBUG_ALL,
            static_cast<DXGI_DEBUG_RLO_FLAGS>(DXGI_DEBUG_RLO_DETAIL | DXGI_DEBUG_RLO_IGNORE_INTERNAL));
    }
}

bool SupportsEnhancedBarriers(ID3D12Device16* device) {
    D3D12_FEATURE_DATA_D3D12_OPTIONS12 options12{};
    const HRESULT hr = device->CheckFeatureSupport1(
        D3D12_FEATURE_D3D12_OPTIONS12,
        &options12,
        sizeof(options12),
        D3D12_SDK_VERSION);
    return SUCCEEDED(hr) && options12.EnhancedBarriersSupported == TRUE;
}

bool QueryHighestShaderModel(
    ID3D12Device16* device,
    D3D_SHADER_MODEL& outHighestShaderModel,
    HRESULT* outHr = nullptr) {
    D3D12_FEATURE_DATA_SHADER_MODEL shaderModel{ D3D_HIGHEST_SHADER_MODEL };
    const HRESULT hr = device->CheckFeatureSupport1(
        D3D12_FEATURE_SHADER_MODEL,
        &shaderModel,
        sizeof(shaderModel),
        D3D12_SDK_VERSION);
    if (outHr) {
        *outHr = hr;
    }
    if (FAILED(hr)) {
        return false;
    }
    outHighestShaderModel = shaderModel.HighestShaderModel;
    return true;
}

bool QueryMeshShaderTier(
    ID3D12Device16* device,
    D3D12_MESH_SHADER_TIER& outMeshShaderTier,
    HRESULT* outHr = nullptr) {
    D3D12_FEATURE_DATA_D3D12_OPTIONS7 options7{};
    const HRESULT hr = device->CheckFeatureSupport1(
        D3D12_FEATURE_D3D12_OPTIONS7,
        &options7,
        sizeof(options7),
        D3D12_SDK_VERSION);
    if (outHr) {
        *outHr = hr;
    }
    if (FAILED(hr)) {
        return false;
    }
    outMeshShaderTier = options7.MeshShaderTier;
    return true;
}

const char* MeshShaderTierToString(D3D12_MESH_SHADER_TIER tier) noexcept {
    switch (tier) {
    case D3D12_MESH_SHADER_TIER_1:             return "Tier 1";
    case D3D12_MESH_SHADER_TIER_NOT_SUPPORTED: return "Not Supported";
    default:                                   return "Unknown";
    }
}

std::filesystem::path GetExecutableDirectory() {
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

bool ReadBinaryFile(const std::filesystem::path& filePath, std::vector<uint8_t>& outBytes) {
    std::ifstream file(filePath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        const std::string utf8Path = filePath.string();
        char buffer[1024];
        std::snprintf(buffer, sizeof(buffer), "Failed to open shader binary: %s", utf8Path.c_str());
        LogMessage("DX12 ERROR", buffer);
        return false;
    }

    const std::streamoff size = file.tellg();
    if (size <= 0) {
        const std::string utf8Path = filePath.string();
        char buffer[1024];
        std::snprintf(buffer, sizeof(buffer), "Shader binary is empty or unreadable: %s", utf8Path.c_str());
        LogMessage("DX12 ERROR", buffer);
        return false;
    }

    outBytes.resize(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(outBytes.data()), size)) {
        const std::string utf8Path = filePath.string();
        char buffer[1024];
        std::snprintf(buffer, sizeof(buffer), "Failed to read shader binary: %s", utf8Path.c_str());
        LogMessage("DX12 ERROR", buffer);
        return false;
    }

    return true;
}

ComPtr<ID3D12Device16> TryCreateDevice(IDXGIAdapter1* adapter) {
    static constexpr D3D_FEATURE_LEVEL kFeatureLevels[] = {
        D3D_FEATURE_LEVEL_12_2,
        D3D_FEATURE_LEVEL_12_1,
        D3D_FEATURE_LEVEL_12_0,
    };
    for (const D3D_FEATURE_LEVEL level : kFeatureLevels) {
        ComPtr<ID3D12Device16> device;
        if (SUCCEEDED(D3D12CreateDevice(adapter, level, IID_PPV_ARGS(&device)))) {
            return device;
        }
    }
    return nullptr;
}

} // namespace

Dx12Context::~Dx12Context() {
    Shutdown();
}

bool Dx12Context::Initialize(HWND hwnd, uint32_t width, uint32_t height, bool enableDebugLayer) {
    if (m_initialized) {
        return true;
    }
    if (!hwnd || width == 0 || height == 0) {
        LogMessage("DX12 ERROR", "Invalid window handle or initial dimensions.");
        return false;
    }

    m_width = width;
    m_height = height;
    m_debugLayerRequested = enableDebugLayer;
    m_debugLayerActive = false;
    m_debugMessageErrorCount.store(0, std::memory_order_relaxed);
    m_debugMessageWarningCount.store(0, std::memory_order_relaxed);

    if (!CreateDeviceAndQueue()) {
        Shutdown();
        return false;
    }
    if (!VerifyModernFeatures()) {
        Shutdown();
        return false;
    }
    if (!CreateAllocator()) {
        Shutdown();
        return false;
    }
    if (!CreateBindlessDescriptorHeap()) {
        Shutdown();
        return false;
    }
    if (!CreateSwapChain(hwnd, width, height)) {
        Shutdown();
        return false;
    }
    if (!CreateRtvHeapAndBackBuffers()) {
        Shutdown();
        return false;
    }
    if (!CreateFrameResources()) {
        Shutdown();
        return false;
    }
    if (!CreateTriangleVertexBuffer()) {
        Shutdown();
        return false;
    }
    if (!CreateTrianglePipeline()) {
        Shutdown();
        return false;
    }

    m_initialized = true;
    LogMessage("DX12", "Initialized DX12 Agility SDK 1.620.1 (SDKVersion 620) with Enhanced Barriers & flip-model swapchain.");
    return true;
}

void Dx12Context::Shutdown() {
    if (m_commandQueue && m_fence && m_fenceEvent) {
        static_cast<void>(WaitForGpu());
    }

    if (m_fenceEvent) {
        CloseHandle(m_fenceEvent);
        m_fenceEvent = nullptr;
    }
    m_fence.Reset();

    m_trianglePipelineState.Reset();
    m_triangleRootSignature.Reset();
    if (m_triangleVertexSrvIndex != kInvalidDescriptorIndex) {
        FreeBindlessSlot(m_triangleVertexSrvIndex);
        m_triangleVertexSrvIndex = kInvalidDescriptorIndex;
    }
    m_triangleVertexBuffer.Reset();
    m_commandList.Reset();
    for (auto& frame : m_frames) {
        frame.commandAllocator.Reset();
        frame.fenceValue = 0;
    }

    for (auto& backBuffer : m_backBuffers) {
        backBuffer.Reset();
    }
    m_backBufferFenceValues.fill(0);
    m_rtvHeap.Reset();
    m_rtvDescriptorSize = 0;

    m_bindlessHeap.Reset();
    m_bindlessDescriptorSize = 0;
    m_bindlessNextSlot = 0;
    m_bindlessFreeSlots.clear();
    m_bindlessSlotInUse.reset();

    if (m_allocator) {
        D3D12MA::TotalStatistics stats{};
        m_allocator->CalculateStatistics(&stats);
        if (stats.Total.Stats.AllocationCount > 0) {
            char msg[256];
            std::snprintf(
                msg,
                sizeof(msg),
                "D3D12MA shutdown leak detected: %u unfreed allocation(s), %llu byte(s).",
                stats.Total.Stats.AllocationCount,
                static_cast<unsigned long long>(stats.Total.Stats.AllocationBytes));
            LogMessage("DX12 ERROR", msg);
        } else {
            LogMessage("DX12", "D3D12MA shutdown: 0 unfreed allocations.");
        }
        m_allocator.Reset();
    }

    ComPtr<ID3D12DebugDevice> debugDevice;
    if (m_debugLayerActive && m_device) {
        m_device.As(&debugDevice);
    }

    if (m_swapChainWaitableObject) {
        CloseHandle(m_swapChainWaitableObject);
        m_swapChainWaitableObject = nullptr;
    }
    m_swapChain.Reset();
    m_commandQueue.Reset();
    m_adapter.Reset();
    if (m_infoQueue && m_infoQueueCookie != 0) {
        m_infoQueue->UnregisterMessageCallback(m_infoQueueCookie);
        m_infoQueueCookie = 0;
    }
    m_infoQueue.Reset();
    m_device.Reset();
    m_factory.Reset();

    if (debugDevice) {
        debugDevice->ReportLiveDeviceObjects(
            static_cast<D3D12_RLDO_FLAGS>(D3D12_RLDO_DETAIL | D3D12_RLDO_IGNORE_INTERNAL));
        debugDevice.Reset();
    }

    const bool reportLiveDxgi = m_debugLayerActive;
    m_nextFenceValue = 0;
    m_currentFrameIndex = 0;
    m_width = 0;
    m_height = 0;
    m_swapChainFlags = 0;
    m_highestShaderModel = D3D_SHADER_MODEL_NONE;
    m_meshShaderTier = D3D12_MESH_SHADER_TIER_NOT_SUPPORTED;
    m_initialized = false;
    m_minimized = false;
    m_tearingSupported = false;
    m_vsyncEnabled = true;
    m_debugLayerRequested = false;
    m_debugLayerActive = false;
    if (reportLiveDxgi) {
        ReportLiveDxgiObjects();
    }
}

bool Dx12Context::CreateDeviceAndQueue() {
    UINT dxgiFactoryFlags = 0;
    if (m_debugLayerRequested) {
        // Enable the D3D12 Debug Layer via Agility SDK (d3d12SDKLayers.dll) or Graphics Tools.
        ComPtr<ID3D12Debug> debugController;
        const HRESULT debugHr = D3D12GetDebugInterface(IID_PPV_ARGS(&debugController));
        if (SUCCEEDED(debugHr)) {
            debugController->EnableDebugLayer();
            if (ComPtr<ID3D12Debug1> debugController1; SUCCEEDED(debugController.As(&debugController1))) {
                debugController1->SetEnableSynchronizedCommandQueueValidation(TRUE);
            }
            m_debugLayerActive = true;
            dxgiFactoryFlags = DXGI_CREATE_FACTORY_DEBUG;
            LogMessage("DX12", "D3D12 Debug Layer enabled.");
        } else {
            char msg[256];
            std::snprintf(
                msg,
                sizeof(msg),
                "D3D12 debug layer requested, but D3D12GetDebugInterface failed (HRESULT = 0x%08lX); continuing without debug layer.",
                static_cast<unsigned long>(debugHr));
            LogMessage("DX12 WARN", msg);
        }
    }

    // Create DXGI Factory (prefer debug factory when the debug layer is enabled).
    HRESULT hr = CreateDXGIFactory2(dxgiFactoryFlags, IID_PPV_ARGS(&m_factory));
    if (dxgiFactoryFlags != 0 && hr == DXGI_ERROR_SDK_COMPONENT_MISSING) {
        LogMessage("DX12 WARN", "dxgidebug.dll not installed; creating DXGI factory without DXGI_CREATE_FACTORY_DEBUG.");
        hr = CreateDXGIFactory2(0, IID_PPV_ARGS(&m_factory));
    }
    if (FAILED(hr)) {
        LogHrError("CreateDXGIFactory2", hr);
        return false;
    }

    // Check tearing support for variable refresh rate / flip-model swapchain capabilities.
    BOOL allowTearing = FALSE;
    if (SUCCEEDED(m_factory->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &allowTearing, sizeof(allowTearing)))) {
        m_tearingSupported = (allowTearing == TRUE);
    }

    // Select a high-performance hardware adapter supporting D3D12, Enhanced Barriers, and Shader Model 6.9.
    for (UINT adapterIdx = 0; ; ++adapterIdx) {
        ComPtr<IDXGIAdapter1> candidate;
        if (m_factory->EnumAdapterByGpuPreference(
                adapterIdx,
                DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                IID_PPV_ARGS(&candidate)) == DXGI_ERROR_NOT_FOUND) {
            break;
        }

        DXGI_ADAPTER_DESC1 desc{};
        if (FAILED(candidate->GetDesc1(&desc))) {
            continue;
        }
        if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0) {
            continue;
        }

        ComPtr<ID3D12Device16> testDevice = TryCreateDevice(candidate.Get());
        if (testDevice) {
            D3D_SHADER_MODEL highestShaderModel = D3D_SHADER_MODEL_NONE;
            D3D12_MESH_SHADER_TIER meshShaderTier = D3D12_MESH_SHADER_TIER_NOT_SUPPORTED;
            if (SupportsEnhancedBarriers(testDevice.Get()) &&
                QueryHighestShaderModel(testDevice.Get(), highestShaderModel) &&
                highestShaderModel >= D3D_SHADER_MODEL_6_9 &&
                QueryMeshShaderTier(testDevice.Get(), meshShaderTier) &&
                meshShaderTier >= D3D12_MESH_SHADER_TIER_1) {
                m_adapter = std::move(candidate);
                m_device = std::move(testDevice);

                char adapterName[256]{};
                WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, adapterName, sizeof(adapterName), nullptr, nullptr);
                LogMessage("DX12", adapterName);
                break;
            }
        }
    }

    if (!m_device) {
        // Fallback to WARP software adapter if no hardware adapter succeeded.
        ComPtr<IDXGIAdapter1> warpAdapter;
        hr = m_factory->EnumWarpAdapter(IID_PPV_ARGS(&warpAdapter));
        if (SUCCEEDED(hr)) {
            m_device = TryCreateDevice(warpAdapter.Get());
            if (m_device) {
                m_adapter = std::move(warpAdapter);
                LogMessage("DX12 WARN", "Using WARP software adapter.");
            }
        }
        if (!m_device) {
            LogMessage("DX12 ERROR", "Failed to create ID3D12Device16 with Enhanced Barriers, Shader Model 6.9, and Mesh Shader Tier 1 support.");
            return false;
        }
    }

    if (m_debugLayerActive) {
        // Hook up InfoQueue1 callback & debugger breaks for errors/corruption.
        if (SUCCEEDED(m_device.As(&m_infoQueue))) {
            if (IsDebuggerPresent()) {
                m_infoQueue->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_CORRUPTION, TRUE);
                m_infoQueue->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_ERROR, TRUE);
            }
            hr = m_infoQueue->RegisterMessageCallback(
                &Dx12Context::OnD3d12DebugMessage,
                D3D12_MESSAGE_CALLBACK_FLAG_NONE,
                this,
                &m_infoQueueCookie);
            if (FAILED(hr)) {
                LogHrError("ID3D12InfoQueue1::RegisterMessageCallback", hr);
            }
        } else if (ComPtr<ID3D12InfoQueue> infoQueue; SUCCEEDED(m_device.As(&infoQueue))) {
            if (IsDebuggerPresent()) {
                infoQueue->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_CORRUPTION, TRUE);
                infoQueue->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_ERROR, TRUE);
            }
        }
    }

    // Create direct command queue.
    const D3D12_COMMAND_QUEUE_DESC queueDesc{
        .Type = D3D12_COMMAND_LIST_TYPE_DIRECT,
        .Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL,
        .Flags = D3D12_COMMAND_QUEUE_FLAG_NONE,
        .NodeMask = 0,
    };
    hr = m_device->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&m_commandQueue));
    if (FAILED(hr)) {
        LogHrError("CreateCommandQueue", hr);
        return false;
    }
    m_commandQueue->SetName(L"MainDirectQueue");

    return true;
}

bool Dx12Context::VerifyModernFeatures() {
    // 1. Verify Enhanced Barriers are supported (mandatory for this renderer).
    if (!SupportsEnhancedBarriers(m_device.Get())) {
        LogMessage("DX12 ERROR", "Enhanced Barriers are not supported on the selected adapter.");
        return false;
    }

    // 2. Target Shader Model 6.9.
    HRESULT hr = S_OK;
    if (!QueryHighestShaderModel(m_device.Get(), m_highestShaderModel, &hr)) {
        LogHrError("CheckFeatureSupport1(D3D12_FEATURE_SHADER_MODEL)", hr);
        return false;
    }

    // 3. Verify Mesh Shader Tier 1 support (mandatory for mesh shader pipeline).
    if (!QueryMeshShaderTier(m_device.Get(), m_meshShaderTier, &hr)) {
        LogHrError("CheckFeatureSupport1(D3D12_FEATURE_D3D12_OPTIONS7)", hr);
        return false;
    }

    char msg[256];
    std::snprintf(
        msg,
        sizeof(msg),
        "Highest Shader Model: %s (target: 6.9), EnhancedBarriers: TRUE, MeshShaderTier: %s",
        ShaderModelToString(m_highestShaderModel),
        MeshShaderTierToString(m_meshShaderTier));
    LogMessage("DX12", msg);

    if (m_highestShaderModel < D3D_SHADER_MODEL_6_9) {
        LogMessage("DX12 ERROR", "Adapter/driver does not support Shader Model 6.9.");
        return false;
    }
    if (m_meshShaderTier < D3D12_MESH_SHADER_TIER_1) {
        LogMessage("DX12 ERROR", "Adapter/driver does not support D3D12_MESH_SHADER_TIER_1 (Mesh Shaders are required).");
        return false;
    }

    return true;
}

bool Dx12Context::CreateAllocator() {
    if (!m_device || !m_adapter) {
        LogMessage("DX12 ERROR", "CreateAllocator called without valid device or adapter.");
        return false;
    }

    const D3D12MA::ALLOCATOR_DESC allocatorDesc{
        .Flags = D3D12MA_RECOMMENDED_ALLOCATOR_FLAGS,
        .pDevice = m_device.Get(),
        .PreferredBlockSize = 0,
        .pAllocationCallbacks = nullptr,
        .pAdapter = m_adapter.Get(),
    };

    const HRESULT hr = D3D12MA::CreateAllocator(&allocatorDesc, &m_allocator);
    if (FAILED(hr)) {
        LogHrError("D3D12MA::CreateAllocator", hr);
        return false;
    }

    char msg[256];
    std::snprintf(
        msg,
        sizeof(msg),
        "D3D12MA v3.3.0 initialized: TightAlignmentSupported=%s, GPUUploadHeapSupported=%s",
        m_allocator->IsTightAlignmentSupported() ? "TRUE" : "FALSE",
        m_allocator->IsGPUUploadHeapSupported() ? "TRUE" : "FALSE");
    LogMessage("DX12", msg);
    return true;
}

bool Dx12Context::CreateBindlessDescriptorHeap() {
    const D3D12_DESCRIPTOR_HEAP_DESC heapDesc{
        .Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        .NumDescriptors = kBindlessDescriptorCapacity,
        .Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        .NodeMask = 0,
    };

    const HRESULT hr = m_device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&m_bindlessHeap));
    if (FAILED(hr)) {
        LogHrError("CreateDescriptorHeap(Bindless CBV_SRV_UAV)", hr);
        return false;
    }
    m_bindlessHeap->SetName(L"BindlessResourceDescriptorHeap");
    m_bindlessDescriptorSize = m_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    m_bindlessNextSlot = 0;
    m_bindlessFreeSlots.clear();
    m_bindlessSlotInUse.reset();

    char msg[128];
    std::snprintf(msg, sizeof(msg), "Created bindless CBV_SRV_UAV heap (%u slots).", kBindlessDescriptorCapacity);
    LogMessage("DX12", msg);
    return true;
}

bool Dx12Context::CreateSwapChain(HWND hwnd, uint32_t width, uint32_t height) {
    m_swapChainFlags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
    if (m_tearingSupported) {
        m_swapChainFlags |= DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
    }

    const DXGI_SWAP_CHAIN_DESC1 swapChainDesc{
        .Width = width,
        .Height = height,
        .Format = m_swapChainFormat,
        .Stereo = FALSE,
        .SampleDesc = { 1, 0 },
        .BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT,
        .BufferCount = kBackBufferCount,
        .Scaling = DXGI_SCALING_STRETCH,
        .SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD,
        .AlphaMode = DXGI_ALPHA_MODE_IGNORE,
        .Flags = m_swapChainFlags,
    };

    ComPtr<IDXGISwapChain1> swapChain1;
    HRESULT hr = m_factory->CreateSwapChainForHwnd(
        m_commandQueue.Get(),
        hwnd,
        &swapChainDesc,
        nullptr,
        nullptr,
        &swapChain1);
    if (FAILED(hr)) {
        LogHrError("CreateSwapChainForHwnd", hr);
        return false;
    }

    // Disable legacy Alt+Enter fullscreen toggle for modern flip-model presentation.
    hr = m_factory->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    if (FAILED(hr)) {
        LogHrError("MakeWindowAssociation(DXGI_MWA_NO_ALT_ENTER)", hr);
        return false;
    }

    hr = swapChain1.As(&m_swapChain);
    if (FAILED(hr)) {
        LogHrError("QueryInterface(IDXGISwapChain4)", hr);
        return false;
    }

    hr = m_swapChain->SetMaximumFrameLatency(kMaxFramesInFlight);
    if (FAILED(hr)) {
        LogHrError("IDXGISwapChain4::SetMaximumFrameLatency", hr);
        return false;
    }

    m_swapChainWaitableObject = m_swapChain->GetFrameLatencyWaitableObject();
    if (!m_swapChainWaitableObject) {
        LogMessage("DX12 ERROR", "GetFrameLatencyWaitableObject returned null.");
        return false;
    }

    return true;
}

bool Dx12Context::CreateRtvHeapAndBackBuffers() {
    if (!m_rtvHeap) {
        const D3D12_DESCRIPTOR_HEAP_DESC rtvHeapDesc{
            .Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
            .NumDescriptors = kBackBufferCount,
            .Flags = D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            .NodeMask = 0,
        };
        const HRESULT hr = m_device->CreateDescriptorHeap(&rtvHeapDesc, IID_PPV_ARGS(&m_rtvHeap));
        if (FAILED(hr)) {
            LogHrError("CreateDescriptorHeap(RTV)", hr);
            return false;
        }
        m_rtvHeap->SetName(L"SwapChainRtvHeap");
        m_rtvDescriptorSize = m_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    }

    const D3D12_RENDER_TARGET_VIEW_DESC rtvDesc{
        .Format = m_rtvFormat,
        .ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D,
        .Texture2D = { .MipSlice = 0, .PlaneSlice = 0 },
    };

    for (uint32_t i = 0; i < kBackBufferCount; ++i) {
        const HRESULT hr = m_swapChain->GetBuffer(i, IID_PPV_ARGS(&m_backBuffers[i]));
        if (FAILED(hr)) {
            LogHrError("IDXGISwapChain4::GetBuffer", hr);
            return false;
        }

        wchar_t name[64];
        swprintf_s(name, L"SwapChainBackBuffer_%u", i);
        m_backBuffers[i]->SetName(name);

        m_device->CreateRenderTargetView(m_backBuffers[i].Get(), &rtvDesc, GetRtvHandle(i));
    }

    return true;
}

bool Dx12Context::CreateFrameResources() {
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        const HRESULT hr = m_device->CreateCommandAllocator(
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            IID_PPV_ARGS(&m_frames[i].commandAllocator));
        if (FAILED(hr)) {
            LogHrError("CreateCommandAllocator", hr);
            return false;
        }

        wchar_t name[64];
        swprintf_s(name, L"FrameCommandAllocator_%u", i);
        m_frames[i].commandAllocator->SetName(name);
    }

    HRESULT hr = m_device->CreateCommandList(
        0,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        m_frames[0].commandAllocator.Get(),
        nullptr,
        IID_PPV_ARGS(&m_commandList));
    if (FAILED(hr)) {
        LogHrError("CreateCommandList", hr);
        return false;
    }
    m_commandList->SetName(L"MainGraphicsCommandList");

    // Command lists are created in the recording state; close before the first frame Reset().
    hr = m_commandList->Close();
    if (FAILED(hr)) {
        LogHrError("ID3D12GraphicsCommandList10::Close (initial)", hr);
        return false;
    }

    hr = m_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m_fence));
    if (FAILED(hr)) {
        LogHrError("CreateFence", hr);
        return false;
    }
    m_fence->SetName(L"FrameFence");

    m_fenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!m_fenceEvent) {
        LogMessage("DX12 ERROR", "CreateEventW failed for frame fence event.");
        return false;
    }

    return true;
}

bool Dx12Context::CreateTriangleVertexBuffer() {
    struct TriangleVertex {
        float position[3];
        float color[3];
    };
    static_assert(sizeof(TriangleVertex) == 24, "TriangleVertex must stay tightly packed (6 floats).");

    constexpr std::array<TriangleVertex, 3> kTriangleVertices{ {
        { {  0.0f,  0.5f, 0.0f }, { 1.0f, 0.0f, 0.0f } },
        { {  0.5f, -0.5f, 0.0f }, { 0.0f, 1.0f, 0.0f } },
        { { -0.5f, -0.5f, 0.0f }, { 0.0f, 0.0f, 1.0f } },
    } };
    constexpr UINT64 kVertexBufferSize = sizeof(kTriangleVertices);

    const D3D12_RESOURCE_DESC1 bufferDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = kVertexBufferSize,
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

    HRESULT hr = m_allocator->CreateResource3(
        &defaultAllocDesc,
        &bufferDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &m_triangleVertexBuffer,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        LogHrError("D3D12MA::Allocator::CreateResource3(TriangleVertexBuffer)", hr);
        return false;
    }
    m_triangleVertexBuffer->SetName(L"TriangleVertexBuffer");
    m_triangleVertexBuffer->GetResource()->SetName(L"TriangleVertexBuffer");

    const D3D12MA::ALLOCATION_DESC uploadAllocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_UPLOAD,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };

    ComPtr<D3D12MA::Allocation> uploadBuffer;
    hr = m_allocator->CreateResource3(
        &uploadAllocDesc,
        &bufferDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &uploadBuffer,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        LogHrError("D3D12MA::Allocator::CreateResource3(TriangleUploadBuffer)", hr);
        return false;
    }
    uploadBuffer->SetName(L"TriangleVertexUploadBuffer");
    uploadBuffer->GetResource()->SetName(L"TriangleVertexUploadBuffer");

    void* mappedData = nullptr;
    const D3D12_RANGE readRange{ 0, 0 };
    hr = uploadBuffer->GetResource()->Map(0, &readRange, &mappedData);
    if (FAILED(hr)) {
        LogHrError("UploadBuffer::Map", hr);
        return false;
    }
    std::memcpy(mappedData, kTriangleVertices.data(), static_cast<size_t>(kVertexBufferSize));
    uploadBuffer->GetResource()->Unmap(0, nullptr);

    hr = m_frames[0].commandAllocator->Reset();
    if (FAILED(hr)) {
        LogHrError("CommandAllocator::Reset (vertex upload)", hr);
        return false;
    }
    hr = m_commandList->Reset(m_frames[0].commandAllocator.Get(), nullptr);
    if (FAILED(hr)) {
        LogHrError("CommandList::Reset (vertex upload)", hr);
        return false;
    }

    ID3D12Resource* const vbResource = m_triangleVertexBuffer->GetResource();
    ID3D12Resource* const uploadResource = uploadBuffer->GetResource();

    m_commandList->CopyBufferRegion(vbResource, 0, uploadResource, 0, kVertexBufferSize);

    // Enhanced Barrier: COPY_DEST -> SHADER_RESOURCE (NON_PIXEL_SHADING for Mesh Shader read)
    const D3D12_BUFFER_BARRIER vbToSrvBarrier{
        .SyncBefore = D3D12_BARRIER_SYNC_COPY,
        .SyncAfter = D3D12_BARRIER_SYNC_NON_PIXEL_SHADING,
        .AccessBefore = D3D12_BARRIER_ACCESS_COPY_DEST,
        .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        .pResource = vbResource,
        .Offset = 0,
        .Size = UINT64_MAX,
    };
    const D3D12_BARRIER_GROUP vbBarrierGroup{
        .Type = D3D12_BARRIER_TYPE_BUFFER,
        .NumBarriers = 1,
        .pBufferBarriers = &vbToSrvBarrier,
    };
    m_commandList->Barrier(1, &vbBarrierGroup);

    hr = m_commandList->Close();
    if (FAILED(hr)) {
        LogHrError("CommandList::Close (vertex upload)", hr);
        return false;
    }

    ID3D12CommandList* const commandLists[] = { m_commandList.Get() };
    m_commandQueue->ExecuteCommandLists(1, commandLists);

    if (!WaitForGpu()) {
        return false;
    }

    m_triangleVertexSrvIndex = AllocateBindlessSlot();
    if (m_triangleVertexSrvIndex == kInvalidDescriptorIndex) {
        LogMessage("DX12 ERROR", "Bindless descriptor heap exhausted while allocating triangle vertex SRV slot.");
        return false;
    }

    const D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{
        .Format = DXGI_FORMAT_UNKNOWN,
        .ViewDimension = D3D12_SRV_DIMENSION_BUFFER,
        .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        .Buffer = {
            .FirstElement = 0,
            .NumElements = static_cast<UINT>(kTriangleVertices.size()),
            .StructureByteStride = sizeof(TriangleVertex),
            .Flags = D3D12_BUFFER_SRV_FLAG_NONE,
        },
    };
    m_device->CreateShaderResourceView(
        vbResource,
        &srvDesc,
        GetBindlessCpuHandle(m_triangleVertexSrvIndex));

    return true;
}

bool Dx12Context::CreateTrianglePipeline() {
    const std::filesystem::path exeDir = GetExecutableDirectory();
    if (exeDir.empty()) {
        LogMessage("DX12 ERROR", "Failed to determine executable directory for loading shaders.");
        return false;
    }

    const std::filesystem::path shaderDir = exeDir / L"shaders";
    std::vector<uint8_t> msBytecode;
    std::vector<uint8_t> psBytecode;
    if (!ReadBinaryFile(shaderDir / L"triangle.ms.dxil", msBytecode) ||
        !ReadBinaryFile(shaderDir / L"triangle.ps.dxil", psBytecode)) {
        return false;
    }

    // Bindless root signature: 1 root constant (vertexBufferIndex at b0) + directly indexed CBV_SRV_UAV heap.
    const D3D12_ROOT_PARAMETER1 rootParameter{
        .ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        .Constants = {
            .ShaderRegister = 0,
            .RegisterSpace = 0,
            .Num32BitValues = 1,
        },
        .ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL,
    };
    const D3D12_ROOT_SIGNATURE_DESC1 rootSigDesc{
        .NumParameters = 1,
        .pParameters = &rootParameter,
        .NumStaticSamplers = 0,
        .pStaticSamplers = nullptr,
        .Flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
    };
    const D3D12_VERSIONED_ROOT_SIGNATURE_DESC versionedRootSigDesc{
        .Version = D3D_ROOT_SIGNATURE_VERSION_1_1,
        .Desc_1_1 = rootSigDesc,
    };

    ComPtr<ID3DBlob> serializedRootSig;
    ComPtr<ID3DBlob> errorBlob;
    HRESULT hr = D3D12SerializeVersionedRootSignature(&versionedRootSigDesc, &serializedRootSig, &errorBlob);
    if (FAILED(hr)) {
        if (errorBlob && errorBlob->GetBufferPointer()) {
            LogMessage("DX12 ERROR", static_cast<const char*>(errorBlob->GetBufferPointer()));
        }
        LogHrError("D3D12SerializeVersionedRootSignature", hr);
        return false;
    }

    hr = m_device->CreateRootSignature(
        0,
        serializedRootSig->GetBufferPointer(),
        serializedRootSig->GetBufferSize(),
        IID_PPV_ARGS(&m_triangleRootSignature));
    if (FAILED(hr)) {
        LogHrError("CreateRootSignature", hr);
        return false;
    }
    m_triangleRootSignature->SetName(L"TriangleBindlessRootSignature");

    // Disable depth/stencil testing explicitly because no depth buffer is bound.
    CD3DX12_DEPTH_STENCIL_DESC depthStencilDesc(CD3DX12_DEFAULT{});
    depthStencilDesc.DepthEnable = FALSE;
    depthStencilDesc.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
    depthStencilDesc.StencilEnable = FALSE;

    D3D12_RT_FORMAT_ARRAY rtFormats{};
    rtFormats.NumRenderTargets = 1;
    rtFormats.RTFormats[0] = m_rtvFormat;

    struct alignas(void*) MeshPipelineStateStream {
        CD3DX12_PIPELINE_STATE_STREAM_ROOT_SIGNATURE pRootSignature;
        CD3DX12_PIPELINE_STATE_STREAM_MS MS;
        CD3DX12_PIPELINE_STATE_STREAM_PS PS;
        CD3DX12_PIPELINE_STATE_STREAM_BLEND_DESC BlendState;
        CD3DX12_PIPELINE_STATE_STREAM_DEPTH_STENCIL DepthStencilState;
        CD3DX12_PIPELINE_STATE_STREAM_RASTERIZER RasterizerState;
        CD3DX12_PIPELINE_STATE_STREAM_RENDER_TARGET_FORMATS RTVFormats;
        CD3DX12_PIPELINE_STATE_STREAM_SAMPLE_DESC SampleDesc;
        CD3DX12_PIPELINE_STATE_STREAM_SAMPLE_MASK SampleMask;
    } psoStream{
        .pRootSignature = m_triangleRootSignature.Get(),
        .MS = D3D12_SHADER_BYTECODE{ msBytecode.data(), msBytecode.size() },
        .PS = D3D12_SHADER_BYTECODE{ psBytecode.data(), psBytecode.size() },
        .BlendState = CD3DX12_BLEND_DESC(CD3DX12_DEFAULT{}),
        .DepthStencilState = CD3DX12_DEPTH_STENCIL_DESC(depthStencilDesc),
        .RasterizerState = CD3DX12_RASTERIZER_DESC(CD3DX12_DEFAULT{}),
        .RTVFormats = rtFormats,
        .SampleDesc = DXGI_SAMPLE_DESC{ 1, 0 },
        .SampleMask = UINT_MAX,
    };

    const D3D12_PIPELINE_STATE_STREAM_DESC streamDesc{
        .SizeInBytes = sizeof(psoStream),
        .pPipelineStateSubobjectStream = &psoStream,
    };

    hr = m_device->CreatePipelineState(&streamDesc, IID_PPV_ARGS(&m_trianglePipelineState));
    if (FAILED(hr)) {
        LogHrError("CreatePipelineState(MeshShaderPSO)", hr);
        return false;
    }
    m_trianglePipelineState->SetName(L"TriangleMeshPipelineState");

    return true;
}

bool Dx12Context::Resize(uint32_t width, uint32_t height) {
    if (!m_initialized) {
        return true;
    }

    if (width == 0 || height == 0) {
        m_minimized = true;
        return true;
    }

    m_minimized = false;
    if (width == m_width && height == m_height) {
        return true;
    }

    if (!WaitForGpu()) {
        m_initialized = false;
        return false;
    }

    for (auto& backBuffer : m_backBuffers) {
        backBuffer.Reset();
    }
    m_backBufferFenceValues.fill(0);

    const HRESULT hr = m_swapChain->ResizeBuffers(
        kBackBufferCount,
        width,
        height,
        m_swapChainFormat,
        m_swapChainFlags);
    if (FAILED(hr)) {
        LogHrError("IDXGISwapChain4::ResizeBuffers", hr);
        m_initialized = false;
        return false;
    }

    m_width = width;
    m_height = height;

    if (!CreateRtvHeapAndBackBuffers()) {
        m_initialized = false;
        return false;
    }

    return true;
}

bool Dx12Context::RenderFrame(bool* outRendered) {
    if (outRendered) {
        *outRendered = false;
    }
    if (!m_initialized || m_minimized) {
        return true;
    }

    // Pace CPU against swapchain frame latency queue.
    const DWORD waitResult = WaitForSingleObject(m_swapChainWaitableObject, INFINITE);
    if (waitResult != WAIT_OBJECT_0) {
        LogMessage("DX12 ERROR", "WaitForSingleObject on swapchain waitable object failed.");
        return false;
    }

    FrameContext& frame = m_frames[m_currentFrameIndex];
    if (!WaitForFenceValue(frame.fenceValue)) {
        return false;
    }

    const uint32_t backBufferIndex = m_swapChain->GetCurrentBackBufferIndex();
    if (!WaitForFenceValue(m_backBufferFenceValues[backBufferIndex])) {
        return false;
    }

    HRESULT hr = frame.commandAllocator->Reset();
    if (FAILED(hr)) {
        LogHrError("CommandAllocator::Reset", hr);
        return false;
    }

    hr = m_commandList->Reset(frame.commandAllocator.Get(), nullptr);
    if (FAILED(hr)) {
        LogHrError("CommandList::Reset", hr);
        return false;
    }

    // Enhanced Barrier: PRESENT -> RENDER_TARGET
    const D3D12_TEXTURE_BARRIER toRenderTargetBarrier{
        .SyncBefore = D3D12_BARRIER_SYNC_NONE,
        .SyncAfter = D3D12_BARRIER_SYNC_RENDER_TARGET,
        .AccessBefore = D3D12_BARRIER_ACCESS_NO_ACCESS,
        .AccessAfter = D3D12_BARRIER_ACCESS_RENDER_TARGET,
        .LayoutBefore = D3D12_BARRIER_LAYOUT_PRESENT,
        .LayoutAfter = D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        .pResource = m_backBuffers[backBufferIndex].Get(),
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
    const D3D12_BARRIER_GROUP toRenderTargetGroup{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 1,
        .pTextureBarriers = &toRenderTargetBarrier,
    };
    m_commandList->Barrier(1, &toRenderTargetGroup);

    // Clear the swapchain backbuffer to a solid color.
    constexpr float kClearColor[4] = { 0.04f, 0.09f, 0.16f, 1.0f };
    const D3D12_CPU_DESCRIPTOR_HANDLE rtvHandle = GetRtvHandle(backBufferIndex);
    m_commandList->ClearRenderTargetView(rtvHandle, kClearColor, 0, nullptr);

    // Draw the colored triangle using the Mesh Shader + Pixel Shader PSO.
    const D3D12_VIEWPORT viewport{
        .TopLeftX = 0.0f,
        .TopLeftY = 0.0f,
        .Width = static_cast<float>(m_width),
        .Height = static_cast<float>(m_height),
        .MinDepth = 0.0f,
        .MaxDepth = 1.0f,
    };
    const D3D12_RECT scissorRect{
        .left = 0,
        .top = 0,
        .right = static_cast<LONG>(m_width),
        .bottom = static_cast<LONG>(m_height),
    };

    ID3D12DescriptorHeap* const descriptorHeaps[] = { m_bindlessHeap.Get() };
    m_commandList->SetDescriptorHeaps(1, descriptorHeaps);
    m_commandList->OMSetRenderTargets(1, &rtvHandle, FALSE, nullptr);
    m_commandList->RSSetViewports(1, &viewport);
    m_commandList->RSSetScissorRects(1, &scissorRect);
    m_commandList->SetGraphicsRootSignature(m_triangleRootSignature.Get());
    m_commandList->SetGraphicsRoot32BitConstant(0, m_triangleVertexSrvIndex, 0);
    m_commandList->SetPipelineState(m_trianglePipelineState.Get());
    m_commandList->DispatchMesh(1, 1, 1);

    // Enhanced Barrier: RENDER_TARGET -> PRESENT
    const D3D12_TEXTURE_BARRIER toPresentBarrier{
        .SyncBefore = D3D12_BARRIER_SYNC_RENDER_TARGET,
        .SyncAfter = D3D12_BARRIER_SYNC_NONE,
        .AccessBefore = D3D12_BARRIER_ACCESS_RENDER_TARGET,
        .AccessAfter = D3D12_BARRIER_ACCESS_NO_ACCESS,
        .LayoutBefore = D3D12_BARRIER_LAYOUT_RENDER_TARGET,
        .LayoutAfter = D3D12_BARRIER_LAYOUT_PRESENT,
        .pResource = m_backBuffers[backBufferIndex].Get(),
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
    m_commandList->Barrier(1, &toPresentGroup);

    hr = m_commandList->Close();
    if (FAILED(hr)) {
        LogHrError("CommandList::Close", hr);
        return false;
    }

    ID3D12CommandList* const commandLists[] = { m_commandList.Get() };
    m_commandQueue->ExecuteCommandLists(1, commandLists);

    const UINT syncInterval = m_vsyncEnabled ? 1u : 0u;
    const UINT presentFlags = (!m_vsyncEnabled && m_tearingSupported) ? DXGI_PRESENT_ALLOW_TEARING : 0u;
    hr = m_swapChain->Present(syncInterval, presentFlags);
    if (hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET) {
        const HRESULT reason = m_device->GetDeviceRemovedReason();
        LogHrError("Present (device lost)", reason);
        return false;
    }
    if (FAILED(hr)) {
        LogHrError("IDXGISwapChain4::Present", hr);
        return false;
    }

    const uint64_t signaledFence = ++m_nextFenceValue;
    hr = m_commandQueue->Signal(m_fence.Get(), signaledFence);
    if (FAILED(hr)) {
        LogHrError("CommandQueue::Signal", hr);
        return false;
    }

    frame.fenceValue = signaledFence;
    m_backBufferFenceValues[backBufferIndex] = signaledFence;
    m_currentFrameIndex = (m_currentFrameIndex + 1) % kMaxFramesInFlight;

    if (outRendered) {
        *outRendered = true;
    }
    return true;
}

bool Dx12Context::WaitForGpu() {
    if (!m_commandQueue || !m_fence || !m_fenceEvent) {
        LogMessage("DX12 ERROR", "WaitForGpu called without initialized command queue, fence, or event.");
        return false;
    }

    const uint64_t fenceToWait = ++m_nextFenceValue;
    const HRESULT hr = m_commandQueue->Signal(m_fence.Get(), fenceToWait);
    if (FAILED(hr)) {
        LogHrError("ID3D12CommandQueue::Signal (WaitForGpu)", hr);
        return false;
    }

    if (!WaitForFenceValue(fenceToWait)) {
        return false;
    }

    for (auto& frame : m_frames) {
        frame.fenceValue = std::max(frame.fenceValue, fenceToWait);
    }
    for (auto& value : m_backBufferFenceValues) {
        value = std::max(value, fenceToWait);
    }
    return true;
}

bool Dx12Context::WaitForFenceValue(uint64_t fenceValue) {
    if (fenceValue == 0) {
        return true;
    }
    if (!m_fence || !m_fenceEvent) {
        LogMessage("DX12 ERROR", "WaitForFenceValue called without initialized fence or event.");
        return false;
    }

    const uint64_t completedValue = m_fence->GetCompletedValue();
    if (completedValue == UINT64_MAX) {
        const HRESULT reason = m_device ? m_device->GetDeviceRemovedReason() : DXGI_ERROR_DEVICE_REMOVED;
        LogHrError("ID3D12Fence::GetCompletedValue (device removed)", reason);
        return false;
    }

    if (completedValue < fenceValue) {
        const HRESULT hr = m_fence->SetEventOnCompletion(fenceValue, m_fenceEvent);
        if (FAILED(hr)) {
            LogHrError("ID3D12Fence::SetEventOnCompletion", hr);
            return false;
        }
        const DWORD waitResult = WaitForSingleObject(m_fenceEvent, INFINITE);
        if (waitResult != WAIT_OBJECT_0) {
            LogHrError("WaitForSingleObject(fenceEvent)", HRESULT_FROM_WIN32(GetLastError()));
            return false;
        }
    }
    return true;
}

uint32_t Dx12Context::AllocateBindlessSlot() {
    uint32_t slot = kInvalidDescriptorIndex;
    if (!m_bindlessFreeSlots.empty()) {
        slot = m_bindlessFreeSlots.back();
        m_bindlessFreeSlots.pop_back();
    } else if (m_bindlessNextSlot < kBindlessDescriptorCapacity) {
        slot = m_bindlessNextSlot++;
    } else {
        return kInvalidDescriptorIndex;
    }

    assert(!m_bindlessSlotInUse.test(slot));
    m_bindlessSlotInUse.set(slot);
    return slot;
}

void Dx12Context::FreeBindlessSlot(uint32_t index) {
    if (index >= m_bindlessNextSlot || !m_bindlessSlotInUse.test(index)) {
        assert(false && "Attempted to free an invalid or already-freed bindless descriptor slot.");
        return;
    }
    m_bindlessSlotInUse.reset(index);
    m_bindlessFreeSlots.push_back(index);
}

D3D12_CPU_DESCRIPTOR_HANDLE Dx12Context::GetBindlessCpuHandle(uint32_t index) const noexcept {
    assert(m_bindlessHeap != nullptr);
    assert(index < kBindlessDescriptorCapacity);
    assert(index < m_bindlessNextSlot && m_bindlessSlotInUse.test(index));
    D3D12_CPU_DESCRIPTOR_HANDLE handle = m_bindlessHeap->GetCPUDescriptorHandleForHeapStart();
    handle.ptr += static_cast<SIZE_T>(index) * static_cast<SIZE_T>(m_bindlessDescriptorSize);
    return handle;
}

D3D12_CPU_DESCRIPTOR_HANDLE Dx12Context::GetRtvHandle(uint32_t backBufferIndex) const noexcept {
    D3D12_CPU_DESCRIPTOR_HANDLE handle = m_rtvHeap->GetCPUDescriptorHandleForHeapStart();
    handle.ptr += static_cast<SIZE_T>(backBufferIndex) * static_cast<SIZE_T>(m_rtvDescriptorSize);
    return handle;
}

void __stdcall Dx12Context::OnD3d12DebugMessage(
    D3D12_MESSAGE_CATEGORY /*category*/,
    D3D12_MESSAGE_SEVERITY severity,
    D3D12_MESSAGE_ID id,
    LPCSTR description,
    void* context) {
    auto* self = static_cast<Dx12Context*>(context);

    const char* severityLabel = "INFO";
    if (severity == D3D12_MESSAGE_SEVERITY_CORRUPTION || severity == D3D12_MESSAGE_SEVERITY_ERROR) {
        severityLabel = (severity == D3D12_MESSAGE_SEVERITY_CORRUPTION) ? "CORRUPTION" : "ERROR";
        if (self) {
            self->m_debugMessageErrorCount.fetch_add(1, std::memory_order_relaxed);
        }
    } else if (severity == D3D12_MESSAGE_SEVERITY_WARNING) {
        severityLabel = "WARNING";
        if (self) {
            self->m_debugMessageWarningCount.fetch_add(1, std::memory_order_relaxed);
        }
    } else if (severity == D3D12_MESSAGE_SEVERITY_MESSAGE) {
        return;
    }

    char buffer[2048];
    std::snprintf(
        buffer,
        sizeof(buffer),
        "[D3D12 %s #%d] %s\n",
        severityLabel,
        static_cast<int>(id),
        description ? description : "(null)");
    OutputDebugStringA(buffer);
    std::fprintf(stderr, "%s", buffer);
}
