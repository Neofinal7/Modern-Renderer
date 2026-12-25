#pragma once

#include <D3D12MemAlloc.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <array>
#include <cstdint>

class Dx12Context;
class GpuProfiler;

enum class TonemapOperator : uint32_t {
    AgX = 0,
    AgXPunchy = 1,
    KhronosPbrNeutral = 2,
    AcesFitted = 3,
    Count
};

[[nodiscard]] inline const char* GetTonemapOperatorName(TonemapOperator op) noexcept {
    switch (op) {
    case TonemapOperator::AgX:               return "AgX";
    case TonemapOperator::AgXPunchy:         return "AgX Punchy";
    case TonemapOperator::KhronosPbrNeutral: return "PBR Neutral";
    case TonemapOperator::AcesFitted:        return "ACES";
    default:                                 return "Unknown";
    }
}

struct HdrPostProcessSettings {
    TonemapOperator tonemapOperator = TonemapOperator::AgX;
    bool autoExposureEnabled = true;
    bool bloomEnabled = true;
    float exposureCompensationEv = 0.0f;
    float autoExposureMinEv100 = 11.0f;
    float autoExposureMaxEv100 = 18.0f;
    float bloomIntensity = 0.04f;
    float bloomScatter = 0.65f;
    float adaptSpeedUp = 3.0f;
    float adaptSpeedDown = 1.2f;
    float deltaSeconds = 1.0f / 60.0f;
};

struct alignas(16) GpuExposureState {
    float adaptedLuminance;
    float exposureMultiplier;
    float targetLuminance;
    uint32_t initialized;
    float effectiveEv100;
    uint32_t validPixelWeight;
    uint32_t reserved0;
    uint32_t reserved1;
};
static_assert(sizeof(GpuExposureState) == 32, "GpuExposureState must be 32 bytes.");
static_assert(alignof(GpuExposureState) == 16, "GpuExposureState must be 16-byte aligned.");

struct HdrExposureTelemetry {
    float adaptedLuminance = 0.18f;
    float exposureMultiplier = 1.0f;
    float targetLuminance = 0.18f;
    float effectiveEv100 = 14.64f;
    uint32_t validPixelWeight = 0;
    bool valid = false;
};

struct HdrAutoExposureRootConstants {
    uint32_t hdrSrvIndex;
    uint32_t histogramUavIndex;
    uint32_t exposureUavIndex;
    uint32_t width;
    uint32_t height;
    float minLogLum;
    float invLogLumRange;
    float minEv100;
    float maxEv100;
    float deltaSeconds;
    float adaptSpeedUp;
    float adaptSpeedDown;
    float exposureCompensationEv;
    float baseEv100;
    uint32_t flags;
    float keyValue;
};
static_assert(sizeof(HdrAutoExposureRootConstants) == 16 * sizeof(uint32_t),
    "HdrAutoExposureRootConstants must match 16 DWORDs.");

struct HdrBloomRootConstants {
    uint32_t srcSrvIndex;
    uint32_t srcHighSrvIndex;
    uint32_t dstUavIndex;
    uint32_t exposureSrvIndex;
    uint32_t linearClampSamplerIndex;
    uint32_t srcWidth;
    uint32_t srcHeight;
    uint32_t dstWidth;
    uint32_t dstHeight;
    uint32_t isFirstMip;
    float filterRadius;
    float scatter;
    float fireflyMax;
    uint32_t reserved0[3];
};
static_assert(sizeof(HdrBloomRootConstants) == 16 * sizeof(uint32_t),
    "HdrBloomRootConstants must match 16 DWORDs.");

struct TonemapRootConstants {
    uint32_t hdrSrvIndex;
    uint32_t ldrUavIndex;
    uint32_t bloomSrvIndex;
    uint32_t exposureSrvIndex;
    uint32_t linearClampSamplerIndex;
    uint32_t width;
    uint32_t height;
    uint32_t tonemapOperator;
    uint32_t flags;
    float bloomIntensity;
    float manualExposure;
    uint32_t reserved0;
    uint32_t reserved1[4];
};
static_assert(sizeof(TonemapRootConstants) == 16 * sizeof(uint32_t),
    "TonemapRootConstants must match 16 DWORDs.");

class HdrPipeline final {
public:
    static constexpr DXGI_FORMAT kHdrFormat = DXGI_FORMAT_R16G16B16A16_FLOAT;
    static constexpr DXGI_FORMAT kLdrFormat = DXGI_FORMAT_R8G8B8A8_UNORM;
    static constexpr uint32_t kMaxBloomMips = 6;
    static constexpr uint32_t kExposureReadbackSlots = 3; // must match Dx12Context::kBackBufferCount
    static constexpr uint32_t kHistogramBinCount = 256;
    static constexpr float kMinLogLum = -10.0f;
    static constexpr float kMaxLogLum = 6.0f;
    static constexpr float kKeyValue = 0.18f;
    static constexpr float kDefaultMinEv100 = 11.0f;
    static constexpr float kDefaultMaxEv100 = 18.0f;
    static constexpr float kMinEv100Limit = -4.0f;
    static constexpr float kMaxEv100Limit = 20.0f;
    static constexpr float kFireflyMax = 16.0f;
    // Optimized clear color. The sky covers the full background in Lit mode;
    // debug views use this same black clear so ClearRenderTargetView never
    // mismatches the resource's optimized clear value (D3D12 warning #820).
    static constexpr float kClearColor[4] = { 0.0f, 0.0f, 0.0f, 1.0f };

    HdrPipeline() = default;
    ~HdrPipeline();

    HdrPipeline(const HdrPipeline&) = delete;
    HdrPipeline& operator=(const HdrPipeline&) = delete;
    HdrPipeline(HdrPipeline&&) = delete;
    HdrPipeline& operator=(HdrPipeline&&) = delete;

    [[nodiscard]] bool Initialize(Dx12Context& dx12, uint32_t width, uint32_t height);
    [[nodiscard]] bool Resize(Dx12Context& dx12, uint32_t width, uint32_t height);
    void Shutdown(Dx12Context& dx12);

    void BeginScenePass(
        ID3D12GraphicsCommandList10* commandList,
        D3D12_CPU_DESCRIPTOR_HANDLE dsvHandle);

    void TransitionHdrToUav(ID3D12GraphicsCommandList10* commandList);
    void TransitionHdrToSrv(ID3D12GraphicsCommandList10* commandList);
    void BindHdrRtv(
        ID3D12GraphicsCommandList10* commandList,
        D3D12_CPU_DESCRIPTOR_HANDLE dsvHandle,
        bool clear = false);

    // Call after the fence for `frameSlot` has completed.
    [[nodiscard]] bool ReadExposureTelemetry(uint32_t frameSlot) noexcept;
    [[nodiscard]] const HdrExposureTelemetry& GetExposureTelemetry() const noexcept { return m_lastExposureTelemetry; }

    // Transitions the persistent GpuExposureState buffer to COMPUTE_SHADING / SHADER_RESOURCE
    // if initialized from a prior HDR frame, and returns its bindless SRV index (or UINT32_MAX if not yet valid).
    [[nodiscard]] uint32_t PrepareExposureForComputeRead(ID3D12GraphicsCommandList10* commandList);

    // Runs histogram auto-exposure, optional multi-mip compute bloom, and tone mapping -> LDR (compute).
    // Leaves LDR in UNORDERED_ACCESS layout.
    void ExecuteTonemap(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        bool bypassTonemap,
        const HdrPostProcessSettings& settings,
        uint32_t linearClampSamplerIndex,
        float baseEv100,
        uint32_t frameSlot,
        GpuProfiler* profiler = nullptr);

    // Copy LDR -> swapchain back buffer. Expects LDR in UNORDERED_ACCESS layout.
    void CopyLdrToBackBuffer(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12Resource* backBuffer);

    [[nodiscard]] uint32_t GetHdrSrvIndex() const noexcept { return m_hdrSrvIndex; }
    [[nodiscard]] uint32_t GetHdrUavIndex() const noexcept { return m_hdrUavIndex; }
    [[nodiscard]] uint32_t GetLdrUavIndex() const noexcept { return m_ldrUavIndex; }
    [[nodiscard]] ID3D12Resource* GetHdrResource() const noexcept {
        return m_hdrAllocation ? m_hdrAllocation->GetResource() : nullptr;
    }
    [[nodiscard]] ID3D12Resource* GetLdrResource() const noexcept {
        return m_ldrAllocation ? m_ldrAllocation->GetResource() : nullptr;
    }
    [[nodiscard]] uint32_t GetBloomMipCount() const noexcept { return m_bloomMipCount; }

    [[nodiscard]] static constexpr uint32_t ComputeThreadGroups(uint32_t dimension) noexcept {
        return (dimension + 7u) / 8u;
    }

    [[nodiscard]] static constexpr uint32_t ComputeBloomMipCount(uint32_t width, uint32_t height) noexcept {
        if (width == 0u || height == 0u) {
            return 0u;
        }
        uint32_t w = (width > 1u) ? (width / 2u) : 1u;
        uint32_t h = (height > 1u) ? (height / 2u) : 1u;
        uint32_t count = 1u;
        while (count < kMaxBloomMips && w > 2u && h > 2u) {
            w /= 2u;
            h /= 2u;
            ++count;
        }
        return count;
    }

private:
    [[nodiscard]] bool CreateAutoExposureResources(Dx12Context& dx12);
    void ReleaseAutoExposureResources(Dx12Context& dx12);
    [[nodiscard]] bool CreateTargets(Dx12Context& dx12, uint32_t width, uint32_t height);
    [[nodiscard]] bool CreateBloomTargets(Dx12Context& dx12, uint32_t width, uint32_t height);
    void ReleaseTargets(Dx12Context& dx12);
    [[nodiscard]] bool CreatePipeline(Dx12Context& dx12);
    [[nodiscard]] bool CreateComputePso(
        Dx12Context& dx12,
        const wchar_t* shaderFilename,
        const wchar_t* debugName,
        Microsoft::WRL::ComPtr<ID3D12PipelineState>& outPso);

    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> m_hdrRtvHeap;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_histogramClearPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_exposureHistogramPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_exposureAdaptPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_bloomDownsamplePso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_bloomUpsamplePso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_tonemapPipelineState;

    // Persistent auto-exposure resources
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_histogramAllocation;
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_exposureAllocation;
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_exposureReadbackAllocation;
    uint8_t* m_exposureReadbackMapped = nullptr;
    uint32_t m_histogramUavIndex = UINT32_MAX;
    uint32_t m_exposureUavIndex = UINT32_MAX;
    uint32_t m_exposureSrvIndex = UINT32_MAX;
    D3D12_BARRIER_SYNC m_histogramSync = D3D12_BARRIER_SYNC_NONE;
    D3D12_BARRIER_ACCESS m_histogramAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;
    D3D12_BARRIER_SYNC m_exposureSync = D3D12_BARRIER_SYNC_NONE;
    D3D12_BARRIER_ACCESS m_exposureAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;
    bool m_exposureReadbackHasCopied = false;
    bool m_exposureResetPending = true;
    bool m_histogramClearedOnce = false;
    uint32_t m_pendingExposureCopySlot = UINT32_MAX;
    std::array<bool, kExposureReadbackSlots> m_exposureReadbackValid{};
    HdrExposureTelemetry m_lastExposureTelemetry{};

    // Resizeable HDR/LDR & bloom mip chain resources
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_hdrAllocation;
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_ldrAllocation;
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_bloomDownAllocation;
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_bloomUpAllocation;
    uint32_t m_hdrSrvIndex = UINT32_MAX;
    uint32_t m_hdrUavIndex = UINT32_MAX;
    uint32_t m_ldrUavIndex = UINT32_MAX;
    uint32_t m_bloomMipCount = 0;
    std::array<uint32_t, kMaxBloomMips> m_bloomDownSrvIndices{};
    std::array<uint32_t, kMaxBloomMips> m_bloomDownUavIndices{};
    std::array<uint32_t, kMaxBloomMips> m_bloomUpSrvIndices{};
    std::array<uint32_t, kMaxBloomMips> m_bloomUpUavIndices{};
    std::array<D3D12_BARRIER_LAYOUT, kMaxBloomMips> m_bloomDownLayouts{};
    std::array<D3D12_BARRIER_LAYOUT, kMaxBloomMips> m_bloomUpLayouts{};
    std::array<uint32_t, kMaxBloomMips> m_bloomMipWidths{};
    std::array<uint32_t, kMaxBloomMips> m_bloomMipHeights{};

    D3D12_BARRIER_LAYOUT m_hdrLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    D3D12_BARRIER_SYNC m_hdrSync = D3D12_BARRIER_SYNC_NONE;
    D3D12_BARRIER_ACCESS m_hdrAccess = D3D12_BARRIER_ACCESS_NO_ACCESS;
    D3D12_BARRIER_LAYOUT m_ldrLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    uint32_t m_width = 0;
    uint32_t m_height = 0;
    bool m_initialized = false;
};
