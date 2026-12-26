#pragma once

#include <D3D12MemAlloc.h>
#include <DirectXMath.h>
#include <d3d12.h>
#include <wrl/client.h>

#include <cstdint>

class Dx12Context;
struct SunLightSettings;

struct TransmittanceLutRootConstants {
    uint32_t lutUavIndex;
    uint32_t width;
    uint32_t height;
    float rayleighScale;
    float mieScale;
    float ozoneScale;
    uint32_t reserved[10];
};
static_assert(sizeof(TransmittanceLutRootConstants) == 16 * sizeof(uint32_t), "TransmittanceLutRootConstants must match 16 DWORDs.");

struct SkySunRootConstants {
    uint32_t sceneCbvIndex;
    uint32_t skyViewLutIndex;
    uint32_t reserved[14];
};
static_assert(sizeof(SkySunRootConstants) == 16 * sizeof(uint32_t), "SkySunRootConstants must match 16 DWORDs.");

class SunAtmosphere final {
public:
    static constexpr uint32_t kTransmittanceLutWidth = 256;
    static constexpr uint32_t kTransmittanceLutHeight = 64;
    static constexpr DXGI_FORMAT kTransmittanceLutFormat = DXGI_FORMAT_R16G16B16A16_FLOAT;

    static constexpr uint32_t kSkyViewLutWidth = 256;
    static constexpr uint32_t kSkyViewLutHeight = 128;
    static constexpr DXGI_FORMAT kSkyViewLutFormat = DXGI_FORMAT_R16G16B16A16_FLOAT;

    SunAtmosphere() = default;
    ~SunAtmosphere();

    SunAtmosphere(const SunAtmosphere&) = delete;
    SunAtmosphere& operator=(const SunAtmosphere&) = delete;
    SunAtmosphere(SunAtmosphere&&) = delete;
    SunAtmosphere& operator=(SunAtmosphere&&) = delete;

    [[nodiscard]] bool Initialize(Dx12Context& dx12);
    void Shutdown(Dx12Context& dx12);

    void SetAtmosphereScales(float rayleighScale, float mieScale, float ozoneScale) noexcept;

    // Generates the 2D Transmittance LUT on init or whenever atmosphere parameters change.
    void EnsureTransmittanceLut(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature);

    // Generates the 2D Sky-View LUT (2 slices: base Rayleigh+MS+ground, Mie/phaseM) when sun/altitude/atmosphere changes.
    void EnsureSkyViewLut(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        uint32_t sceneCbvIndex,
        float cameraPosY,
        const SunLightSettings& sunSettings);

    // Draws the physical sun disc & sky background where Reverse-Z depth == 0.0f.
    void RenderSkySun(
        ID3D12GraphicsCommandList10* commandList,
        ID3D12RootSignature* rootSignature,
        uint32_t sceneCbvIndex) const;

    [[nodiscard]] uint32_t GetTransmittanceLutSrvIndex() const noexcept { return m_transmittanceSrvIndex; }
    [[nodiscard]] uint32_t GetSkyViewLutSrvIndex() const noexcept { return m_skyViewLutSrvIndex; }
    [[nodiscard]] DirectX::XMFLOAT3 GetAtmosphereScales() const noexcept {
        return DirectX::XMFLOAT3{ m_rayleighScale, m_mieScale, m_ozoneScale };
    }
    [[nodiscard]] ID3D12Resource* GetTransmittanceLutResource() const noexcept {
        return m_lutAllocation ? m_lutAllocation->GetResource() : nullptr;
    }

private:
    [[nodiscard]] bool CreateLutResource(Dx12Context& dx12);
    [[nodiscard]] bool CreatePipelines(Dx12Context& dx12);

    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_transmittanceLutPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_skyViewLutPso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> m_skySunPso;
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_lutAllocation;
    Microsoft::WRL::ComPtr<D3D12MA::Allocation> m_skyViewLutAllocation;

    uint32_t m_transmittanceUavIndex = UINT32_MAX;
    uint32_t m_transmittanceSrvIndex = UINT32_MAX;
    D3D12_BARRIER_LAYOUT m_lutLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;

    uint32_t m_skyViewLutUavIndex = UINT32_MAX;
    uint32_t m_skyViewLutSrvIndex = UINT32_MAX;
    D3D12_BARRIER_LAYOUT m_skyViewLutLayout = D3D12_BARRIER_LAYOUT_UNDEFINED;

    float m_rayleighScale = 1.0f;
    float m_mieScale = 1.0f;
    float m_ozoneScale = 1.0f;
    bool m_lutDirty = true;

    float m_lastObserverRadiusKm = -1.0f;
    DirectX::XMFLOAT3 m_lastSunDir{ 0.0f, 0.0f, 0.0f };
    float m_lastSunIlluminance = -1.0f;
    DirectX::XMFLOAT3 m_lastSunColor{ 0.0f, 0.0f, 0.0f };
    float m_lastSunAngularRadius = -1.0f;
    float m_lastSkyRayleighScale = -1.0f;
    float m_lastSkyMieScale = -1.0f;
    float m_lastSkyOzoneScale = -1.0f;
    bool m_skyViewLutDirty = true;
    bool m_initialized = false;
};
