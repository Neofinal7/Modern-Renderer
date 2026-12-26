#include "Dx12Context.hpp"

#include "Camera.hpp"

#include <d3d12sdklayers.h>
#include <d3dx12.h>
#include <dxgidebug.h>

#include <algorithm>
#include <cassert>
#include <cstdarg>
#include <cstdio>
#include <cstring>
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

void AppendFormat(std::string& out, const char* format, ...) {
    char buffer[512];
    va_list args;
    va_start(args, format);
    const int written = std::vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);
    if (written > 0) {
        out.append(buffer, std::min(static_cast<size_t>(written), sizeof(buffer) - 1));
    }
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

bool Dx12Context::Initialize(
    HWND hwnd,
    uint32_t width,
    uint32_t height,
    bool enableDebugLayer,
    const std::filesystem::path& scenePath,
    const EternaPolySceneBuildOptions& eternaPolyBuildOptions,
    RenderPath renderPath,
    const LoadingProgressFn& onProgress) {
    if (m_initialized) {
        return true;
    }
    if (!hwnd || width == 0 || height == 0) {
        LogMessage("DX12 ERROR", "Invalid window handle or initial dimensions.");
        return false;
    }

    m_width = width;
    m_height = height;
    m_renderPath = renderPath;
    m_debugLayerRequested = enableDebugLayer;
    m_debugLayerActive = false;
    m_debugMessageErrorCount.store(0, std::memory_order_relaxed);
    m_debugMessageWarningCount.store(0, std::memory_order_relaxed);

    if (onProgress) {
        onProgress(0.03f, "Creating DirectX 12 device & command queue...");
    }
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
    if (!m_gpuProfiler.Initialize(*this)) {
        Shutdown();
        return false;
    }
    if (!CreateBindlessDescriptorHeap()) {
        Shutdown();
        return false;
    }
    if (!m_samplerManager.Initialize(m_device.Get())) {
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
    if (!CreateUniversalRootSignature()) {
        Shutdown();
        return false;
    }
    if (!m_debugOverlay.Initialize(*this)) {
        Shutdown();
        return false;
    }
    if (!m_depthBuffer.Initialize(m_device.Get(), m_allocator.Get(), width, height)) {
        Shutdown();
        return false;
    }
    if (!m_hdrPipeline.Initialize(*this, width, height)) {
        Shutdown();
        return false;
    }
    if (!m_temporalAA.Initialize(*this, width, height)) {
        Shutdown();
        return false;
    }
    if (!m_gpuUploader.Initialize(m_device.Get(), m_allocator.Get())) {
        Shutdown();
        return false;
    }
    if (!m_textureManager.Initialize(*this)) {
        Shutdown();
        return false;
    }
    if (!m_sceneConstants.Initialize(*this)) {
        Shutdown();
        return false;
    }
    if (onProgress) {
        onProgress(0.10f, "Initializing HDR, depth, and atmosphere pipelines...");
    }
    if (!m_sunAtmosphere.Initialize(*this)) {
        Shutdown();
        return false;
    }
    if (m_renderPath == RenderPath::EternaPoly) {
        if (!m_eternaPolyPipeline.Initialize(*this, m_depthBuffer, width, height, scenePath, eternaPolyBuildOptions, onProgress)) {
            Shutdown();
            return false;
        }
    } else {
        if (!m_meshletScene.Initialize(
                *this,
                scenePath,
                eternaPolyBuildOptions.proceduralSubdivisions,
                eternaPolyBuildOptions.stressGridSize,
                onProgress)) {
            Shutdown();
            return false;
        }
    }

    if (onProgress) {
        onProgress(1.0f, "Ready!");
    }

    m_initialized = true;
    LogMessage("DX12", "Initialized DX12 Agility SDK 1.620.1 (SDKVersion 620) with Enhanced Barriers & flip-model swapchain.");
    return true;
}

void Dx12Context::Shutdown() {
    if (m_commandQueue && m_fence && m_fenceEvent) {
        static_cast<void>(WaitForGpu());
    }
    m_gpuUploader.Shutdown();

    if (m_fenceEvent) {
        CloseHandle(m_fenceEvent);
        m_fenceEvent = nullptr;
    }
    m_fence.Reset();

    m_meshletScene.Shutdown(*this);
    m_eternaPolyPipeline.Shutdown(*this);
    m_sunAtmosphere.Shutdown(*this);
    m_sceneConstants.Shutdown(*this);
    m_textureManager.Shutdown(*this);
    m_temporalAA.Shutdown(*this);
    m_hdrPipeline.Shutdown(*this);
    m_debugOverlay.Shutdown(*this);
    m_gpuProfiler.Shutdown(*this);
    m_depthBuffer.Shutdown();
    m_universalRootSignature.Reset();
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
    m_samplerManager.Shutdown();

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
                m_adapterName = adapterName;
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
                m_adapterName = "WARP (software adapter)";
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

    D3D12_FEATURE_DATA_D3D12_OPTIONS9 options9{};
    m_supportsAtomicInt64Typed = SUCCEEDED(m_device->CheckFeatureSupport1(
        D3D12_FEATURE_D3D12_OPTIONS9,
        &options9,
        sizeof(options9),
        D3D12_SDK_VERSION)) && (options9.AtomicInt64OnTypedResourceSupported != FALSE);

    char msg[256];
    std::snprintf(
        msg,
        sizeof(msg),
        "Highest Shader Model: %s (target: 6.9), EnhancedBarriers: TRUE, MeshShaderTier: %s, AtomicInt64Typed: %s",
        ShaderModelToString(m_highestShaderModel),
        MeshShaderTierToString(m_meshShaderTier),
        m_supportsAtomicInt64Typed ? "TRUE" : "FALSE");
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

bool Dx12Context::CreateUniversalRootSignature() {
    // Universal bindless root signature: 16x 32-bit constants at b0 + directly indexed CBV_SRV_UAV and SAMPLER heaps.
    const D3D12_ROOT_PARAMETER1 rootParameter{
        .ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        .Constants = {
            .ShaderRegister = 0,
            .RegisterSpace = 0,
            .Num32BitValues = 16,
        },
        .ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL,
    };

    const D3D12_ROOT_SIGNATURE_DESC1 rootSigDesc{
        .NumParameters = 1,
        .pParameters = &rootParameter,
        .NumStaticSamplers = 0,
        .pStaticSamplers = nullptr,
        .Flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED |
                 D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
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
        IID_PPV_ARGS(&m_universalRootSignature));
    if (FAILED(hr)) {
        LogHrError("CreateRootSignature", hr);
        return false;
    }
    m_universalRootSignature->SetName(L"UniversalBindlessRootSignature");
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

    if (!m_depthBuffer.Resize(m_device.Get(), m_allocator.Get(), width, height)) {
        m_initialized = false;
        return false;
    }
    if (!m_hdrPipeline.Resize(*this, width, height)) {
        m_initialized = false;
        return false;
    }
    if (!m_temporalAA.Resize(*this, width, height)) {
        m_initialized = false;
        return false;
    }
    if (m_renderPath == RenderPath::EternaPoly && !m_eternaPolyPipeline.Resize(*this, m_depthBuffer, width, height)) {
        m_initialized = false;
        return false;
    }

    return true;
}

static_assert(
    SceneConstants::kBufferCount == Dx12Context::kBackBufferCount,
    "SceneConstants::kBufferCount must match Dx12Context::kBackBufferCount.");

bool Dx12Context::RenderFrame(
    const Camera& camera,
    bool* outRendered,
    const FrameDebugOptions& debugOptions,
    const SunLightSettings& sunSettings,
    const PhysicalCameraExposure& cameraExposure) {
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

    static_cast<void>(m_gpuProfiler.ReadTimings(backBufferIndex));
    static_cast<void>(m_hdrPipeline.ReadExposureTelemetry(backBufferIndex));

    const bool isEternaPoly = (m_renderPath == RenderPath::EternaPoly);
    const auto activeViewMode = static_cast<ViewMode>(debugOptions.viewMode);
    uint32_t taaDebugMode = 0u;
    if (activeViewMode == ViewMode::TaaVelocity) {
        taaDebugMode = 1u;
    } else if (activeViewMode == ViewMode::TaaHistoryClip) {
        taaDebugMode = 2u;
    } else if (activeViewMode == ViewMode::TaaBlendAlpha) {
        taaDebugMode = 3u;
    }
    const bool useTaa = isEternaPoly && debugOptions.taaEnabled && (debugOptions.viewMode == 0u || taaDebugMode != 0u);
    const uint32_t sceneViewMode = (taaDebugMode != 0u) ? 0u : debugOptions.viewMode;
    const DirectX::XMFLOAT2 jitterPixels = useTaa
        ? m_temporalAA.ComputeJitterPixels(m_temporalAA.GetJitterPhaseIndex())
        : DirectX::XMFLOAT2{ 0.0f, 0.0f };

    const EternaPolyRenderOptions eternaPolyOptions{
        .errorThresholdPx = debugOptions.errorThresholdPx,
        .swMaxExtentPx = 12.0f,
        .enableFrustumCull = debugOptions.cullingEnabled,
        .enableConeCull = debugOptions.cullingEnabled,
        .enableHzbCull = debugOptions.cullingEnabled && debugOptions.enableHzbCull,
        .enableSwRaster = debugOptions.enableSwRaster && m_eternaPolyPipeline.SupportsSwRaster(),
        .sunShadowQuality = debugOptions.sunShadowQuality,
        .localShadowQuality = debugOptions.localShadowQuality,
        .enableLocalLights = debugOptions.enableLocalLights,
        .enableFlashlight = debugOptions.enableFlashlight,
        .viewMode = sceneViewMode,
        .jitterPixels = jitterPixels,
        .hasJitter = useTaa,
    };

    OverlayUiData uiData{};
    if (debugOptions.showStatsOverlay) {
        const GpuFrameTimings& timings = m_gpuProfiler.GetLastTimings();
        uiData.isEternaPoly = isEternaPoly;
        uiData.adapterName = m_adapterName;
        uiData.width = m_width;
        uiData.height = m_height;
        uiData.vsyncEnabled = m_vsyncEnabled;
        uiData.cullingEnabled = debugOptions.cullingEnabled;
        uiData.hzbEnabled = eternaPolyOptions.enableHzbCull;
        uiData.swRasterEnabled = eternaPolyOptions.enableSwRaster;
        uiData.sunShadowQualityName = GetShadowQualityName(eternaPolyOptions.sunShadowQuality);
        uiData.localShadowQualityName = GetShadowQualityName(eternaPolyOptions.localShadowQuality);
        uiData.sunShadowsOn = (eternaPolyOptions.sunShadowQuality != ShadowQuality::Off);
        uiData.localShadowsOn = (eternaPolyOptions.localShadowQuality != ShadowQuality::Off);
        uiData.localLightsEnabled = eternaPolyOptions.enableLocalLights;
        uiData.flashlightEnabled = eternaPolyOptions.enableFlashlight;
        uiData.swRasterSupported = isEternaPoly && m_eternaPolyPipeline.SupportsSwRaster();
        uiData.errorThresholdPx = eternaPolyOptions.errorThresholdPx;
        uiData.viewModeName = GetViewModeName(debugOptions.viewMode);
        uiData.tonemapOperatorName = GetTonemapOperatorName(debugOptions.hdrSettings.tonemapOperator);
        uiData.autoExposureEnabled = debugOptions.hdrSettings.autoExposureEnabled;
        uiData.bloomEnabled = debugOptions.hdrSettings.bloomEnabled;
        uiData.exposureCompensationEv = debugOptions.hdrSettings.exposureCompensationEv;
        uiData.taaEnabled = debugOptions.taaEnabled;
        uiData.taaSharpen = debugOptions.taaSharpen;
        uiData.taaFeedbackMin = debugOptions.taaFeedbackMin;
        uiData.taaFeedbackMax = debugOptions.taaFeedbackMax;
        uiData.taaVarianceGamma = debugOptions.taaVarianceGamma;
        uiData.enableAo = debugOptions.enableAo;
        uiData.aoResShift = debugOptions.aoResShift;
        uiData.aoRadius = debugOptions.aoRadius;
        uiData.aoIntensity = debugOptions.aoIntensity;
        uiData.aoThickness = debugOptions.aoThickness;
        uiData.enableContactShadows = debugOptions.enableContactShadows;
        uiData.contactShadowDistance = debugOptions.contactShadowDistance;
        uiData.contactShadowThickness = debugOptions.contactShadowThickness;
        uiData.enableRestirGi = debugOptions.enableRestirGi;
        uiData.enableRestirReflections = debugOptions.enableRestirReflections;
        uiData.restirResShift = debugOptions.restirResShift;
        uiData.restirGiIntensity = debugOptions.restirGiIntensity;
        uiData.restirReflIntensity = debugOptions.restirReflIntensity;
        uiData.dxrPathActive = isEternaPoly && m_eternaPolyPipeline.IsDxrActive();
        uiData.cameraAperture = cameraExposure.aperture;
        uiData.cameraShutterSpeed = cameraExposure.shutterSpeed;
        uiData.cameraIso = cameraExposure.iso;
        uiData.cameraBaseEv100 = cameraExposure.GetEv100();
        uiData.autoExpMinEv100 = debugOptions.hdrSettings.autoExposureMinEv100;
        uiData.autoExpMaxEv100 = debugOptions.hdrSettings.autoExposureMaxEv100;
        {
            const HdrExposureTelemetry& expTel = m_hdrPipeline.GetExposureTelemetry();
            uiData.exposureTelemetryValid = expTel.valid;
            if (expTel.valid) {
                uiData.exposureMultiplier = expTel.exposureMultiplier;
                uiData.effectiveEv100 = expTel.effectiveEv100;
            }
        }
        uiData.fps = debugOptions.fps;
        uiData.cpuFrameMs = debugOptions.cpuFrameMs;
        uiData.cameraMoveSpeed = debugOptions.cameraMoveSpeed;
        uiData.gpuTimingsValid = timings.valid;
        if (timings.valid) {
            uiData.gpuFrameMs = timings.frameMs;
            uiData.clearVisMs = timings.clearVisMs;
            uiData.cullMs = timings.cullMs;
            uiData.radixSortMs = timings.radixSortMs;
            uiData.visRasterMs = timings.visRasterMs;
            uiData.hzbMs = timings.hzbMs;
            uiData.swDsvMs = timings.swDsvMs;
            uiData.localLightCullMs = timings.localLightCullMs;
            uiData.eternaShadowOnlyMs = timings.eternaShadowOnlyMs;
            uiData.eternaShadowMs = timings.eternaShadowMs;
            uiData.visGbufferMs = timings.visGbufferMs;
            uiData.sunShadowMaskMs = timings.sunShadowMaskMs;
            uiData.vbaoMainMs = timings.vbaoMainMs;
            uiData.vbaoDenoiseMs = timings.vbaoDenoiseMs;
            uiData.contactShadowsMs = timings.contactShadowsMs;
            uiData.restirGiMs = timings.restirGiMs;
            uiData.restirReflMs = timings.restirReflMs;
            uiData.deferredLightMs = timings.deferredLightMs;
            uiData.visShadeMs = timings.visShadeMs;
            uiData.skyMs = timings.skyMs;
            uiData.alphaBlendMs = timings.alphaBlendMs;
            uiData.taaMs = timings.taaMs;
            uiData.autoExposureMs = timings.autoExposureMs;
            uiData.bloomMs = timings.bloomMs;
            uiData.tonemapMs = timings.tonemapMs;
            uiData.postProcessMs = timings.postProcessMs;
            uiData.overlayMs = timings.overlayMs;
        }
        if (isEternaPoly) {
            const EternaPolyScene& eternaPolyScene = m_eternaPolyPipeline.GetScene();
            const EternaPolyCullingStats& cullStats = m_eternaPolyPipeline.GetCulling().GetLastStats();
            const EternaPolyStreamingStats& streamStats = eternaPolyScene.GetStreamingStats();
            uiData.sourceTriangles = eternaPolyScene.GetTotalInstancedTriangles();
            uiData.instanceCount = eternaPolyScene.GetInstanceCount();
            uiData.groupOrMeshletCount = eternaPolyScene.GetGroupCount();
            uiData.residentPages = streamStats.residentPages;
            uiData.totalPages = streamStats.totalPages;
            uiData.residentMb = static_cast<double>(streamStats.residentBytes) / (1024.0 * 1024.0);
            uiData.poolCapacityMb = static_cast<double>(streamStats.poolCapacityBytes) / (1024.0 * 1024.0);
            uiData.cullStatsValid = cullStats.valid;
            if (cullStats.valid) {
                uiData.visibleTriangles = cullStats.visibleTriangles;
                uiData.visibleClusters = cullStats.visibleClusters;
                uiData.hwClusters = cullStats.phase1HwClusters + cullStats.phase2HwClusters;
                uiData.swClusters = cullStats.phase1SwClusters + cullStats.phase2SwClusters;
                uiData.maskClusters = cullStats.phase1AlphaMaskClusters + cullStats.phase2AlphaMaskClusters;
                uiData.blendClusters = cullStats.alphaBlendClusters;
                uiData.culledFrustumCone = cullStats.culledFrustumCone;
                uiData.culledHzb = cullStats.culledHzb;
            }
            const EternaShadowStats& eternaShadowStats = m_eternaPolyPipeline.GetEternaShadowMap().GetLastStats();
            uiData.eternaShadowStatsValid = eternaShadowStats.valid;
            if (eternaShadowStats.valid) {
                uiData.eternaShadowReqPages = eternaShadowStats.requestedPages;
                uiData.eternaShadowCachedHits = eternaShadowStats.cachedHits;
                uiData.eternaShadowDirtyPages = eternaShadowStats.sunDirtyPages;
                uiData.localShadowReqPages = eternaShadowStats.localRequestedPages;
                uiData.localShadowCachedHits = eternaShadowStats.localCachedHits;
                uiData.localShadowDirtyPages = eternaShadowStats.localDirtyPages;
                uiData.localShadowAllocFails = eternaShadowStats.localAllocFails;
            }
            const LocalLightStats& llStats = m_eternaPolyPipeline.GetLocalLightSystem().GetStats();
            uiData.localLightCount = llStats.totalLights;
            uiData.localShadowLights = llStats.activeShadowLights;
            uiData.localShadowViews = llStats.activeShadowViews;
            uiData.localViews1024 = llStats.views1024;
            uiData.localViews512 = llStats.views512;
            uiData.localViews256 = llStats.views256;
            uiData.localViews128 = llStats.views128;
        } else {
            uiData.sourceTriangles = m_meshletScene.GetTotalTriangleCount();
            uiData.instanceCount = m_meshletScene.GetInstanceCount();
            uiData.groupOrMeshletCount = m_meshletScene.GetMeshletCount();
            uiData.hwClusters = m_meshletScene.GetOpaqueMeshletCount();
            uiData.maskClusters = m_meshletScene.GetAlphaMaskMeshletCount();
            uiData.blendClusters = m_meshletScene.GetAlphaBlendMeshletCount();
        }
    }

    const EternaPolyPipeline::LightingAndShadowBindings lightingBindings = isEternaPoly
        ? m_eternaPolyPipeline.BeginLightingAndShadowFrame(
              backBufferIndex, camera, sunSettings, m_width, m_height,
              debugOptions.sunShadowQuality, debugOptions.localShadowQuality,
              debugOptions.enableLocalLights, debugOptions.enableFlashlight, debugOptions.deltaSeconds)
        : EternaPolyPipeline::LightingAndShadowBindings{};

    const DirectX::XMMATRIX unjitteredViewProj = camera.GetViewProjectionMatrix();
    const DirectX::XMMATRIX jitteredViewProj = useTaa
        ? camera.GetJitteredViewProjectionMatrix(jitterPixels.x, jitterPixels.y, m_width, m_height)
        : unjitteredViewProj;

    m_sceneConstants.Update(
        backBufferIndex,
        camera,
        sunSettings,
        cameraExposure,
        m_sunAtmosphere.GetTransmittanceLutSrvIndex(),
        m_samplerManager.GetDefaultLinearClampIndex(),
        m_sunAtmosphere.GetAtmosphereScales(),
        lightingBindings.eternaShadow,
        lightingBindings.localLights,
        useTaa ? &jitteredViewProj : nullptr);

    if (isEternaPoly) {
        if (!m_eternaPolyPipeline.SetRestirResolutionShift(*this, debugOptions.restirResShift)) {
            return false;
        }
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

    if (!m_gpuUploader.SyncToQueue(m_commandQueue.Get(), m_commandList.Get())) {
        return false;
    }

    ID3D12DescriptorHeap* const descriptorHeaps[] = {
        m_bindlessHeap.Get(),
        m_samplerManager.GetHeap(),
    };
    m_commandList->SetDescriptorHeaps(2, descriptorHeaps);

    if (isEternaPoly) {
        m_eternaPolyPipeline.PrepareFrame(m_commandList.Get(), backBufferIndex, camera, eternaPolyOptions);
    }

    m_gpuProfiler.BeginFrame(m_commandList.Get(), backBufferIndex);

    // Ensure atmospheric transmittance & sky-view LUTs are generated before scene and sky rendering.
    const uint32_t sceneCbvIndex = m_sceneConstants.GetBindlessCbvIndex(backBufferIndex);
    m_sunAtmosphere.EnsureTransmittanceLut(m_commandList.Get(), m_universalRootSignature.Get());
    m_sunAtmosphere.EnsureSkyViewLut(
        m_commandList.Get(),
        m_universalRootSignature.Get(),
        sceneCbvIndex,
        camera.GetPosition().y,
        sunSettings);
    m_gpuProfiler.Timestamp(m_commandList.Get(), GpuProfiler::SlotAfterLut);

    const bool skyVisible = IsSkyVisibleInViewMode(sceneViewMode);
    const D3D12_CPU_DESCRIPTOR_HANDLE dsvHandle = m_depthBuffer.GetDsvHandle();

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

    if (isEternaPoly) {
        // EternaPoly 2-phase HZB CLOD culling + hybrid HW/SW Visibility raster + wave-scalarized PBR shading.
        static uint32_t s_aoFrameIndex = 0u;
        const EternaPolyAoShadowContext aoSettings{
            .skyViewLutSrvIndex = m_sunAtmosphere.GetSkyViewLutSrvIndex(),
            .preExposure = cameraExposure.GetPreExposure(),
            .enableAo = debugOptions.enableAo,
            .aoResShift = debugOptions.aoResShift,
            .aoRadius = debugOptions.aoRadius,
            .aoIntensity = debugOptions.aoIntensity,
            .aoThickness = debugOptions.aoThickness,
            .enableContactShadows = debugOptions.enableContactShadows,
            .contactShadowDistance = debugOptions.contactShadowDistance,
            .contactShadowThickness = debugOptions.contactShadowThickness,
            .enableRestirGi = debugOptions.enableRestirGi,
            .enableRestirReflections = debugOptions.enableRestirReflections,
            .restirResShift = debugOptions.restirResShift,
            .restirGiIntensity = debugOptions.restirGiIntensity,
            .restirReflIntensity = debugOptions.restirReflIntensity,
            .jitterPixelsX = useTaa ? jitterPixels.x : 0.0f,
            .jitterPixelsY = useTaa ? jitterPixels.y : 0.0f,
        };
        m_eternaPolyPipeline.RenderVisibilityAndShade(
            m_commandList.Get(),
            m_universalRootSignature.Get(),
            m_depthBuffer,
            m_hdrPipeline,
            m_gpuProfiler,
            sceneCbvIndex,
            eternaPolyOptions,
            &camera,
            backBufferIndex,
            s_aoFrameIndex++,
            m_samplerManager.GetDefaultPointClampIndex(),
            m_samplerManager.GetDefaultLinearClampIndex(),
            (sunSettings.illuminanceLux > 0.0f)
                ? sunSettings.ComputeDirection()
                : DirectX::XMFLOAT3{ 0.0f, 0.0f, 0.0f },
            &aoSettings);

        m_hdrPipeline.BindHdrRtv(m_commandList.Get(), dsvHandle, false);
        m_commandList->RSSetViewports(1, &viewport);
        m_commandList->RSSetScissorRects(1, &scissorRect);
        m_commandList->SetGraphicsRootSignature(m_universalRootSignature.Get());
    } else {
        m_depthBuffer.TransitionToWriteAndClear(m_commandList.Get());
        m_hdrPipeline.BindHdrRtv(m_commandList.Get(), dsvHandle, true);
        m_commandList->RSSetViewports(1, &viewport);
        m_commandList->RSSetScissorRects(1, &scissorRect);
        m_commandList->SetGraphicsRootSignature(m_universalRootSignature.Get());

        m_gpuProfiler.Timestamp(m_commandList.Get(), GpuProfiler::SlotAfterClearVis);
        m_gpuProfiler.Timestamp(m_commandList.Get(), GpuProfiler::SlotAfterCull1);
        m_gpuProfiler.Timestamp(m_commandList.Get(), GpuProfiler::SlotAfterRaster1);
        m_gpuProfiler.Timestamp(m_commandList.Get(), GpuProfiler::SlotAfterHzb1);
        m_gpuProfiler.Timestamp(m_commandList.Get(), GpuProfiler::SlotAfterCull2);
        m_gpuProfiler.Timestamp(m_commandList.Get(), GpuProfiler::SlotAfterRadixSort);
        m_gpuProfiler.Timestamp(m_commandList.Get(), GpuProfiler::SlotAfterRaster2);
        m_gpuProfiler.Timestamp(m_commandList.Get(), GpuProfiler::SlotAfterHzbFinal);
        m_gpuProfiler.Timestamp(m_commandList.Get(), GpuProfiler::SlotAfterSwDsv);
        m_gpuProfiler.Timestamp(m_commandList.Get(), GpuProfiler::SlotAfterEternaShadow);

        m_meshletScene.RenderOpaqueAndAlphaMask(
            m_commandList.Get(),
            sceneCbvIndex,
            debugOptions.viewMode,
            debugOptions.cullingEnabled);
        m_gpuProfiler.Timestamp(m_commandList.Get(), GpuProfiler::SlotAfterOpaque);
    }

    if (skyVisible) {
        m_sunAtmosphere.RenderSkySun(m_commandList.Get(), m_universalRootSignature.Get(), sceneCbvIndex);
    }
    m_gpuProfiler.Timestamp(m_commandList.Get(), GpuProfiler::SlotAfterSky);

    if (isEternaPoly) {
        const bool isDeferredOnlyDebugView =
            sceneViewMode == static_cast<uint32_t>(ViewMode::AmbientOcclusion) ||
            sceneViewMode == static_cast<uint32_t>(ViewMode::AmbientOcclusionRaw) ||
            sceneViewMode == static_cast<uint32_t>(ViewMode::ContactShadows) ||
            sceneViewMode == static_cast<uint32_t>(ViewMode::RestirGi) ||
            sceneViewMode == static_cast<uint32_t>(ViewMode::RestirReflections);
        if (!isDeferredOnlyDebugView) {
            m_eternaPolyPipeline.RenderAlphaBlend(
                m_commandList.Get(),
                m_universalRootSignature.Get(),
                m_depthBuffer,
                m_hdrPipeline,
                sceneCbvIndex,
                eternaPolyOptions);
        }
        if (sceneViewMode == 0u && (debugOptions.enableRestirGi || debugOptions.enableRestirReflections)) {
            m_eternaPolyPipeline.CapturePrevFrameRadiance(
                m_commandList.Get(),
                m_universalRootSignature.Get(),
                m_hdrPipeline,
                useTaa ? jitteredViewProj : unjitteredViewProj,
                cameraExposure.GetPreExposure());
        }
    } else {
        m_meshletScene.RenderAlphaBlend(
            m_commandList.Get(),
            sceneCbvIndex,
            debugOptions.viewMode,
            debugOptions.cullingEnabled);
    }
    m_gpuProfiler.Timestamp(m_commandList.Get(), GpuProfiler::SlotAfterAlphaBlend);

    static bool s_prevEnableAo = true;
    static uint32_t s_prevAoResShift = 0u;
    static bool s_prevEnableCs = true;
    static bool s_prevEnableGi = true;
    static bool s_prevEnableRefl = true;
    static uint32_t s_prevRestirResShift = 1u;
    if (debugOptions.enableAo != s_prevEnableAo ||
        debugOptions.aoResShift != s_prevAoResShift ||
        debugOptions.enableContactShadows != s_prevEnableCs ||
        debugOptions.enableRestirGi != s_prevEnableGi ||
        debugOptions.enableRestirReflections != s_prevEnableRefl ||
        debugOptions.restirResShift != s_prevRestirResShift) {
        m_temporalAA.ResetHistory();
        s_prevEnableAo = debugOptions.enableAo;
        s_prevAoResShift = debugOptions.aoResShift;
        s_prevEnableCs = debugOptions.enableContactShadows;
        s_prevEnableGi = debugOptions.enableRestirGi;
        s_prevEnableRefl = debugOptions.enableRestirReflections;
        s_prevRestirResShift = debugOptions.restirResShift;
    }

    if (useTaa) {
        const TaaSettings taaSettings{
            .enabled = true,
            .sharpenEnabled = debugOptions.taaSharpen > 1e-4f,
            .sharpenStrength = debugOptions.taaSharpen,
            .feedbackMin = debugOptions.taaFeedbackMin,
            .feedbackMax = debugOptions.taaFeedbackMax,
            .varianceGamma = debugOptions.taaVarianceGamma,
            .debugViewMode = taaDebugMode,
        };
        m_temporalAA.Execute(
            m_commandList.Get(),
            m_universalRootSignature.Get(),
            m_hdrPipeline,
            m_eternaPolyPipeline.GetCulling().GetCurrHzbMip0SrvIndex(),
            m_eternaPolyPipeline.GetCulling().GetPrevHzbMip0SrvIndex(),
            m_samplerManager.GetDefaultLinearClampIndex(),
            m_samplerManager.GetDefaultPointClampIndex(),
            backBufferIndex,
            unjitteredViewProj,
            jitterPixels,
            cameraExposure.GetPreExposure(),
            std::exp2(debugOptions.hdrSettings.exposureCompensationEv),
            taaSettings);
        m_temporalAA.AdvanceJitterPhase();
    } else {
        m_temporalAA.ResetHistory();
    }
    m_gpuProfiler.Timestamp(m_commandList.Get(), GpuProfiler::SlotAfterTaa);

    // Tonemap HDR target via cs_6_9 compute (auto-exposure + bloom + tonemap),
    // optionally blend the stats overlay, then copy to the swapchain backbuffer.
    m_hdrPipeline.ExecuteTonemap(
        m_commandList.Get(),
        m_universalRootSignature.Get(),
        !IsHdrViewMode(debugOptions.viewMode),
        debugOptions.hdrSettings,
        m_samplerManager.GetDefaultLinearClampIndex(),
        cameraExposure.GetEv100(),
        backBufferIndex,
        &m_gpuProfiler);
    m_gpuProfiler.Timestamp(m_commandList.Get(), GpuProfiler::SlotAfterTonemap);

    if (debugOptions.showStatsOverlay) {
        m_debugOverlay.Render(
            m_commandList.Get(),
            m_universalRootSignature.Get(),
            m_hdrPipeline.GetLdrResource(),
            m_hdrPipeline.GetLdrUavIndex(),
            m_width,
            m_height,
            backBufferIndex,
            uiData);
    }
    m_gpuProfiler.Timestamp(m_commandList.Get(), GpuProfiler::SlotAfterOverlay);

    m_hdrPipeline.CopyLdrToBackBuffer(m_commandList.Get(), m_backBuffers[backBufferIndex].Get());
    if (isEternaPoly) {
        m_eternaPolyPipeline.EndFrame(m_commandList.Get(), backBufferIndex, camera);
    }
    m_gpuProfiler.EndFrameAndResolve(m_commandList.Get(), backBufferIndex);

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
