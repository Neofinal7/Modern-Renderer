#include "ScreenSpaceAoShadows.hpp"

#include "Camera.hpp"
#include "Dx12Context.hpp"
#include "GpuProfiler.hpp"

#include <d3dx12.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

constexpr UINT64 kAlignedAoCbSize =
    (sizeof(ScreenSpaceAoConstantsData) + D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT - 1) &
    ~(static_cast<UINT64>(D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT) - 1);

constexpr UINT64 kAlignedCsCbSize =
    (sizeof(ContactShadowConstantsData) + D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT - 1) &
    ~(static_cast<UINT64>(D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT) - 1);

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
        std::fprintf(stderr, "[SSAO ERROR] Failed to open shader binary: %s\n", filePath.string().c_str());
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size <= 0) {
        std::fprintf(stderr, "[SSAO ERROR] Shader binary is empty or unreadable: %s\n", filePath.string().c_str());
        return false;
    }
    outBytes.resize(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(outBytes.data()), size)) {
        std::fprintf(stderr, "[SSAO ERROR] Failed to read shader binary: %s\n", filePath.string().c_str());
        return false;
    }
    return true;
}

bool CreateComputePso(
    Dx12Context& dx12,
    const wchar_t* filename,
    const wchar_t* debugName,
    Microsoft::WRL::ComPtr<ID3D12PipelineState>& outPso) {
    const std::filesystem::path exeDir = GetExecutableDir();
    if (exeDir.empty()) {
        return false;
    }

    std::vector<uint8_t> bytecode;
    if (!ReadShaderBytecode(exeDir / L"shaders" / filename, bytecode)) {
        return false;
    }

    struct alignas(void*) ComputeStream {
        CD3DX12_PIPELINE_STATE_STREAM_ROOT_SIGNATURE pRootSignature;
        CD3DX12_PIPELINE_STATE_STREAM_CS CS;
    } stream{
        .pRootSignature = dx12.GetUniversalRootSignature(),
        .CS = D3D12_SHADER_BYTECODE{ bytecode.data(), bytecode.size() },
    };

    const D3D12_PIPELINE_STATE_STREAM_DESC desc{
        .SizeInBytes = sizeof(stream),
        .pPipelineStateSubobjectStream = &stream,
    };

    const HRESULT hr = dx12.GetDevice()->CreatePipelineState(&desc, IID_PPV_ARGS(&outPso));
    if (FAILED(hr)) {
        std::fprintf(stderr, "[SSAO ERROR] CreatePipelineState(%ls) failed (0x%08lX)\n", debugName, static_cast<unsigned long>(hr));
        return false;
    }
    outPso->SetName(debugName);
    return true;
}

bool CreateConstantBuffer(
    Dx12Context& dx12,
    UINT64 alignedSize,
    const wchar_t* debugName,
    Microsoft::WRL::ComPtr<D3D12MA::Allocation>& outAlloc,
    uint8_t*& outMapped,
    uint32_t& outCbvIndex) {
    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();
    if (!device || !allocator) {
        return false;
    }

    const D3D12_HEAP_TYPE heapType = allocator->IsGPUUploadHeapSupported()
        ? D3D12_HEAP_TYPE_GPU_UPLOAD
        : D3D12_HEAP_TYPE_UPLOAD;

    const D3D12_RESOURCE_DESC1 bufDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = alignedSize,
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    const D3D12MA::ALLOCATION_DESC allocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = heapType,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };

    const HRESULT hr = allocator->CreateResource3(
        &allocDesc,
        &bufDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &outAlloc,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[SSAO ERROR] CreateResource3(%ls) failed (0x%08lX)\n", debugName, static_cast<unsigned long>(hr));
        return false;
    }
    outAlloc->SetName(debugName);
    outAlloc->GetResource()->SetName(debugName);

    const D3D12_RANGE readRange{ 0, 0 };
    if (FAILED(outAlloc->GetResource()->Map(0, &readRange, reinterpret_cast<void**>(&outMapped)))) {
        std::fprintf(stderr, "[SSAO ERROR] Map(%ls) failed.\n", debugName);
        return false;
    }

    const uint32_t slot = dx12.AllocateBindlessSlot();
    if (slot == Dx12Context::kInvalidDescriptorIndex) {
        std::fprintf(stderr, "[SSAO ERROR] Bindless descriptor heap exhausted for %ls.\n", debugName);
        return false;
    }
    outCbvIndex = slot;

    const D3D12_CONSTANT_BUFFER_VIEW_DESC cbvDesc{
        .BufferLocation = outAlloc->GetResource()->GetGPUVirtualAddress(),
        .SizeInBytes = static_cast<UINT>(alignedSize),
    };
    device->CreateConstantBufferView(&cbvDesc, dx12.GetBindlessCpuHandle(slot));
    return true;
}

uint32_t ComputeGroups8(uint32_t dim) noexcept {
    return (dim + 7u) / 8u;
}

} // namespace

ScreenSpaceAoShadows::~ScreenSpaceAoShadows() {
    for (uint32_t i = 0; i < kFrameCount; ++i) {
        if (m_aoCbAlloc[i] && m_aoCbMapped[i]) {
            m_aoCbAlloc[i]->GetResource()->Unmap(0, nullptr);
            m_aoCbMapped[i] = nullptr;
        }
        m_aoCbAlloc[i].Reset();

        if (m_csCbAlloc[i] && m_csCbMapped[i]) {
            m_csCbAlloc[i]->GetResource()->Unmap(0, nullptr);
            m_csCbMapped[i] = nullptr;
        }
        m_csCbAlloc[i].Reset();
    }
    m_aoRaw.allocation.Reset();
    for (auto& h : m_aoHistory) {
        h.allocation.Reset();
    }
    m_contactShadow.allocation.Reset();
    m_vbaoMainPso.Reset();
    m_vbaoDenoisePso.Reset();
    m_contactShadowPso.Reset();
}

bool ScreenSpaceAoShadows::Initialize(Dx12Context& dx12, uint32_t width, uint32_t height) {
    if (m_initialized) {
        return true;
    }
    m_aoCbvIndices.fill(Dx12Context::kInvalidDescriptorIndex);
    m_csCbvIndices.fill(Dx12Context::kInvalidDescriptorIndex);
    m_aoCbMapped.fill(nullptr);
    m_csCbMapped.fill(nullptr);

    if (!CreatePipelines(dx12) || !CreateConstantBuffers(dx12) || !CreateTargets(dx12, width, height)) {
        Shutdown(dx12);
        return false;
    }

    DirectX::XMStoreFloat4x4(&m_prevViewProj, DirectX::XMMatrixIdentity());
    m_currHistoryIndex = 0u;
    m_lastWrittenHistoryIndex = 0u;
    m_historyValid = false;
    m_initialized = true;
    return true;
}

bool ScreenSpaceAoShadows::Resize(Dx12Context& dx12, uint32_t width, uint32_t height) {
    if (!m_initialized || width == 0u || height == 0u) {
        return true;
    }
    if (width == m_width && height == m_height) {
        return true;
    }

    ReleaseTargets(dx12);
    if (!CreateTargets(dx12, width, height)) {
        return false;
    }
    m_historyValid = false;
    return true;
}

void ScreenSpaceAoShadows::Shutdown(Dx12Context& dx12) {
    ReleaseTargets(dx12);
    ReleaseConstantBuffers(dx12);
    m_vbaoMainPso.Reset();
    m_vbaoDenoisePso.Reset();
    m_contactShadowPso.Reset();
    m_historyValid = false;
    m_initialized = false;
}

bool ScreenSpaceAoShadows::CreatePipelines(Dx12Context& dx12) {
    return CreateComputePso(dx12, L"ss_vbao_main.cs.dxil", L"VbaoMainPSO", m_vbaoMainPso) &&
           CreateComputePso(dx12, L"ss_vbao_denoise.cs.dxil", L"VbaoDenoisePSO", m_vbaoDenoisePso) &&
           CreateComputePso(dx12, L"ss_contact_shadows.cs.dxil", L"ContactShadowPSO", m_contactShadowPso);
}

bool ScreenSpaceAoShadows::CreateConstantBuffers(Dx12Context& dx12) {
    for (uint32_t i = 0; i < kFrameCount; ++i) {
        wchar_t aoName[64];
        swprintf_s(aoName, L"ScreenSpaceAoConstants_%u", i);
        if (!CreateConstantBuffer(dx12, kAlignedAoCbSize, aoName, m_aoCbAlloc[i], m_aoCbMapped[i], m_aoCbvIndices[i])) {
            return false;
        }

        wchar_t csName[64];
        swprintf_s(csName, L"ContactShadowConstants_%u", i);
        if (!CreateConstantBuffer(dx12, kAlignedCsCbSize, csName, m_csCbAlloc[i], m_csCbMapped[i], m_csCbvIndices[i])) {
            return false;
        }
    }
    return true;
}

void ScreenSpaceAoShadows::ReleaseConstantBuffers(Dx12Context& dx12) {
    for (uint32_t i = 0; i < kFrameCount; ++i) {
        if (m_aoCbvIndices[i] != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(m_aoCbvIndices[i]);
            m_aoCbvIndices[i] = Dx12Context::kInvalidDescriptorIndex;
        }
        if (m_aoCbAlloc[i] && m_aoCbMapped[i]) {
            m_aoCbAlloc[i]->GetResource()->Unmap(0, nullptr);
            m_aoCbMapped[i] = nullptr;
        }
        m_aoCbAlloc[i].Reset();

        if (m_csCbvIndices[i] != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(m_csCbvIndices[i]);
            m_csCbvIndices[i] = Dx12Context::kInvalidDescriptorIndex;
        }
        if (m_csCbAlloc[i] && m_csCbMapped[i]) {
            m_csCbAlloc[i]->GetResource()->Unmap(0, nullptr);
            m_csCbMapped[i] = nullptr;
        }
        m_csCbAlloc[i].Reset();
    }
}

bool ScreenSpaceAoShadows::CreateSingleTarget(
    Dx12Context& dx12,
    TextureTarget& outTarget,
    uint32_t width,
    uint32_t height,
    const wchar_t* debugName) {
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

    const D3D12_RESOURCE_DESC1 texDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        .Alignment = 0,
        .Width = width,
        .Height = height,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = kOutputFormat,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN,
        .Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    const HRESULT hr = allocator->CreateResource3(
        &allocDesc,
        &texDesc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &outTarget.allocation,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        std::fprintf(stderr, "[SSAO ERROR] CreateResource3(%ls) failed (0x%08lX)\n", debugName, static_cast<unsigned long>(hr));
        return false;
    }
    outTarget.allocation->SetName(debugName);
    outTarget.allocation->GetResource()->SetName(debugName);

    outTarget.srvIndex = dx12.AllocateBindlessSlot();
    outTarget.uavIndex = dx12.AllocateBindlessSlot();
    if (outTarget.srvIndex == Dx12Context::kInvalidDescriptorIndex ||
        outTarget.uavIndex == Dx12Context::kInvalidDescriptorIndex) {
        std::fprintf(stderr, "[SSAO ERROR] Bindless descriptor heap exhausted for %ls.\n", debugName);
        ReleaseSingleTarget(dx12, outTarget);
        return false;
    }

    const D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{
        .Format = kOutputFormat,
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
        outTarget.allocation->GetResource(),
        &srvDesc,
        dx12.GetBindlessCpuHandle(outTarget.srvIndex));

    const D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{
        .Format = kOutputFormat,
        .ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D,
        .Texture2D = { .MipSlice = 0, .PlaneSlice = 0 },
    };
    device->CreateUnorderedAccessView(
        outTarget.allocation->GetResource(),
        nullptr,
        &uavDesc,
        dx12.GetBindlessCpuHandle(outTarget.uavIndex));

    outTarget.layout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    outTarget.sync = D3D12_BARRIER_SYNC_NONE;
    outTarget.access = D3D12_BARRIER_ACCESS_NO_ACCESS;
    return true;
}

void ScreenSpaceAoShadows::ReleaseSingleTarget(Dx12Context& dx12, TextureTarget& target) {
    if (target.srvIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(target.srvIndex);
        target.srvIndex = UINT32_MAX;
    }
    if (target.uavIndex != Dx12Context::kInvalidDescriptorIndex) {
        dx12.FreeBindlessSlot(target.uavIndex);
        target.uavIndex = UINT32_MAX;
    }
    target.allocation.Reset();
    target.layout = D3D12_BARRIER_LAYOUT_UNDEFINED;
    target.sync = D3D12_BARRIER_SYNC_NONE;
    target.access = D3D12_BARRIER_ACCESS_NO_ACCESS;
}

bool ScreenSpaceAoShadows::CreateTargets(Dx12Context& dx12, uint32_t width, uint32_t height) {
    if (width == 0u || height == 0u) {
        return false;
    }
    if (!CreateSingleTarget(dx12, m_aoRaw, width, height, L"ScreenSpaceAoRaw") ||
        !CreateSingleTarget(dx12, m_aoHistory[0], width, height, L"ScreenSpaceAoHistory_0") ||
        !CreateSingleTarget(dx12, m_aoHistory[1], width, height, L"ScreenSpaceAoHistory_1") ||
        !CreateSingleTarget(dx12, m_contactShadow, width, height, L"ScreenSpaceContactShadows")) {
        ReleaseTargets(dx12);
        return false;
    }
    m_width = width;
    m_height = height;
    return true;
}

void ScreenSpaceAoShadows::ReleaseTargets(Dx12Context& dx12) {
    ReleaseSingleTarget(dx12, m_aoRaw);
    ReleaseSingleTarget(dx12, m_aoHistory[0]);
    ReleaseSingleTarget(dx12, m_aoHistory[1]);
    ReleaseSingleTarget(dx12, m_contactShadow);
    m_width = 0u;
    m_height = 0u;
}

void ScreenSpaceAoShadows::TransitionTarget(
    ID3D12GraphicsCommandList10* commandList,
    TextureTarget& target,
    D3D12_BARRIER_LAYOUT layoutAfter,
    D3D12_BARRIER_SYNC syncAfter,
    D3D12_BARRIER_ACCESS accessAfter) noexcept {
    if (!target.allocation) {
        return;
    }
    if (target.layout == layoutAfter && target.sync == syncAfter && target.access == accessAfter) {
        return;
    }
    const D3D12_TEXTURE_BARRIER barrier{
        .SyncBefore = target.sync,
        .SyncAfter = syncAfter,
        .AccessBefore = target.access,
        .AccessAfter = accessAfter,
        .LayoutBefore = target.layout,
        .LayoutAfter = layoutAfter,
        .pResource = target.allocation->GetResource(),
        .Subresources = {
            .IndexOrFirstMipLevel = 0,
            .NumMipLevels = 1,
            .FirstArraySlice = 0,
            .NumArraySlices = 1,
            .FirstPlane = 0,
            .NumPlanes = 1,
        },
        .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
    };
    const D3D12_BARRIER_GROUP group{
        .Type = D3D12_BARRIER_TYPE_TEXTURE,
        .NumBarriers = 1,
        .pTextureBarriers = &barrier,
    };
    commandList->Barrier(1, &group);
    target.layout = layoutAfter;
    target.sync = syncAfter;
    target.access = accessAfter;
}

void ScreenSpaceAoShadows::Render(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    const Camera& camera,
    uint32_t backBufferIndex,
    uint32_t depthSrvIndex,
    uint32_t hzbSrvIndex,
    uint32_t gbufCSrvIndex,
    uint32_t pointClampSamplerIndex,
    uint32_t linearClampSamplerIndex,
    const ScreenSpaceAoShadowParams& params,
    GpuProfiler* profiler) {
    if (!m_initialized || !commandList || !rootSignature ||
        m_width == 0u || m_height == 0u || depthSrvIndex == UINT32_MAX) {
        if (profiler && commandList) {
            profiler->Timestamp(commandList, GpuProfiler::SlotAfterVbaoMain);
            profiler->Timestamp(commandList, GpuProfiler::SlotAfterVbaoDenoise);
            profiler->Timestamp(commandList, GpuProfiler::SlotAfterContactShadows);
        }
        return;
    }

    const uint32_t slot = backBufferIndex % kFrameCount;
    if (!m_aoCbMapped[slot] || !m_csCbMapped[slot]) {
        if (profiler) {
            profiler->Timestamp(commandList, GpuProfiler::SlotAfterVbaoMain);
            profiler->Timestamp(commandList, GpuProfiler::SlotAfterVbaoDenoise);
            profiler->Timestamp(commandList, GpuProfiler::SlotAfterContactShadows);
        }
        return;
    }

    const uint32_t resShift = std::min(params.aoResShift, 2u);
    if (params.resetHistory || resShift != m_lastAoResShift || !params.enableAo) {
        m_historyValid = false;
    }
    m_lastAoResShift = resShift;

    const DirectX::XMMATRIX view = camera.GetViewMatrix();
    const DirectX::XMMATRIX proj = camera.GetProjectionMatrix();
    const DirectX::XMMATRIX viewProj = DirectX::XMMatrixMultiply(view, proj);
    DirectX::XMVECTOR det{};
    const DirectX::XMMATRIX invViewProj = DirectX::XMMatrixInverse(&det, viewProj);

    const DirectX::XMFLOAT3 camPosF = camera.GetPosition();
    const DirectX::XMFLOAT3 camFwdRaw = camera.GetForward();
    const DirectX::XMVECTOR camForwardV = DirectX::XMVector3Normalize(DirectX::XMLoadFloat3(&camFwdRaw));
    const DirectX::XMFLOAT3 worldUp{ 0.0f, 1.0f, 0.0f };
    DirectX::XMVECTOR camRightV = DirectX::XMVector3Cross(DirectX::XMLoadFloat3(&worldUp), camForwardV);
    if (DirectX::XMVectorGetX(DirectX::XMVector3LengthSq(camRightV)) < 1e-6f) {
        camRightV = DirectX::XMVectorSet(1.0f, 0.0f, 0.0f, 0.0f);
    } else {
        camRightV = DirectX::XMVector3Normalize(camRightV);
    }
    const DirectX::XMVECTOR camUpV = DirectX::XMVector3Normalize(DirectX::XMVector3Cross(camForwardV, camRightV));

    DirectX::XMFLOAT3 camRightF{};
    DirectX::XMFLOAT3 camUpF{};
    DirectX::XMFLOAT3 camForwardF{};
    DirectX::XMStoreFloat3(&camRightF, camRightV);
    DirectX::XMStoreFloat3(&camUpF, camUpV);
    DirectX::XMStoreFloat3(&camForwardF, camForwardV);

    const float proj00 = DirectX::XMVectorGetX(proj.r[0]);
    const float proj11 = DirectX::XMVectorGetY(proj.r[1]);
    const float tanHalfFovX = (std::fabs(proj00) > 1e-6f) ? (1.0f / std::fabs(proj00)) : 1.0f;
    const float tanHalfFovY = (std::fabs(proj11) > 1e-6f) ? (1.0f / std::fabs(proj11)) : 1.0f;
    const float nearPlane = std::max(DirectX::XMVectorGetZ(proj.r[3]), 1e-3f);
    const float invAspect = static_cast<float>(m_height) / static_cast<float>(m_width);

    commandList->SetComputeRootSignature(rootSignature);

    // -------------------------------------------------------------------------
    // Pass 1 & 2: HZB-Guided Morton-Ordered VBAO + Spatial/Temporal Filter
    // -------------------------------------------------------------------------
    if (params.enableAo && gbufCSrvIndex != UINT32_MAX &&
        pointClampSamplerIndex != UINT32_MAX && linearClampSamplerIndex != UINT32_MAX) {
        ScreenSpaceAoConstantsData aoCb{};
        DirectX::XMStoreFloat4x4(&aoCb.viewProj, viewProj);
        DirectX::XMStoreFloat4x4(&aoCb.invViewProj, invViewProj);
        aoCb.prevViewProj = m_historyValid ? m_prevViewProj : aoCb.viewProj;
        aoCb.cameraPos = DirectX::XMFLOAT4{ camPosF.x, camPosF.y, camPosF.z, invAspect };
        aoCb.camRight = DirectX::XMFLOAT4{ camRightF.x, camRightF.y, camRightF.z, tanHalfFovX };
        aoCb.camUp = DirectX::XMFLOAT4{ camUpF.x, camUpF.y, camUpF.z, tanHalfFovY };
        aoCb.camForward = DirectX::XMFLOAT4{ camForwardF.x, camForwardF.y, camForwardF.z, nearPlane };
        aoCb.resolution = DirectX::XMFLOAT2{ static_cast<float>(m_width), static_cast<float>(m_height) };
        aoCb.invResolution = DirectX::XMFLOAT2{ 1.0f / aoCb.resolution.x, 1.0f / aoCb.resolution.y };
        aoCb.radius = std::max(params.aoRadius, 0.05f);
        aoCb.intensity = std::max(params.aoIntensity, 0.1f);
        aoCb.thickness = std::max(params.aoThickness, 0.02f);
        aoCb.falloffStart = std::clamp(params.aoFalloffStart, 0.0f, 0.99f);
        aoCb.hzbMipCount = std::max(params.hzbMipCount, 1u);
        aoCb.frameIndex = params.frameIndex;
        aoCb.sliceCount = std::clamp(params.aoSliceCount, 1u, 16u);
        aoCb.stepsPerSide = std::clamp(params.aoStepsPerSide, 1u, 16u);
        aoCb.temporalBlend = std::clamp(params.aoTemporalBlend, 0.02f, 1.0f);
        aoCb.historyValid = m_historyValid ? 1u : 0u;
        aoCb.normalBias = std::max(params.aoNormalBias, 0.0f);
        aoCb.pad0 = 0.0f;
        std::memcpy(m_aoCbMapped[slot], &aoCb, sizeof(aoCb));

        TextureTarget& prevHistory = m_aoHistory[1u - m_currHistoryIndex];
        TextureTarget& currHistory = m_aoHistory[m_currHistoryIndex];

        auto appendBarrier = [](
            D3D12_TEXTURE_BARRIER* out,
            UINT& count,
            TextureTarget& target,
            D3D12_BARRIER_LAYOUT layoutAfter,
            D3D12_BARRIER_SYNC syncAfter,
            D3D12_BARRIER_ACCESS accessAfter) noexcept {
            if (!target.allocation ||
                (target.layout == layoutAfter && target.sync == syncAfter && target.access == accessAfter)) {
                return;
            }
            out[count++] = D3D12_TEXTURE_BARRIER{
                .SyncBefore = target.sync,
                .SyncAfter = syncAfter,
                .AccessBefore = target.access,
                .AccessAfter = accessAfter,
                .LayoutBefore = target.layout,
                .LayoutAfter = layoutAfter,
                .pResource = target.allocation->GetResource(),
                .Subresources = {
                    .IndexOrFirstMipLevel = 0,
                    .NumMipLevels = 1,
                    .FirstArraySlice = 0,
                    .NumArraySlices = 1,
                    .FirstPlane = 0,
                    .NumPlanes = 1,
                },
                .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
            };
            target.layout = layoutAfter;
            target.sync = syncAfter;
            target.access = accessAfter;
        };

        // Batched pre-pass barrier: prepare both m_aoRaw and m_contactShadow as UAVs
        // so VbaoDenoiseCS and ContactShadowCS have no artificial barrier between them.
        D3D12_TEXTURE_BARRIER preBarriers[2]{};
        UINT preCount = 0u;
        appendBarrier(preBarriers, preCount, m_aoRaw,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        appendBarrier(preBarriers, preCount, m_contactShadow,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        if (preCount > 0u) {
            const D3D12_BARRIER_GROUP preGroup{
                .Type = D3D12_BARRIER_TYPE_TEXTURE,
                .NumBarriers = preCount,
                .pTextureBarriers = preBarriers,
            };
            commandList->Barrier(1, &preGroup);
        }

        const uint32_t resMask = (1u << resShift) - 1u;
        const uint32_t aoW = std::max(1u, (m_width + resMask) >> resShift);
        const uint32_t aoH = std::max(1u, (m_height + resMask) >> resShift);
        const uint32_t halfResFlag = resShift;

        const ScreenSpaceAoRootConstants mainRc{
            .aoCbvIndex = m_aoCbvIndices[slot],
            .depthSrvIndex = depthSrvIndex,
            .hzbSrvIndex = hzbSrvIndex,
            .gbufCSrvIndex = gbufCSrvIndex,
            .aoTargetIndex = m_aoRaw.uavIndex,
            .aoHistorySrvIndex = UINT32_MAX,
            .aoOutUavIndex = UINT32_MAX,
            .pointClampSamplerIndex = pointClampSamplerIndex,
            .linearClampSamplerIndex = linearClampSamplerIndex,
            .screenWidth = m_width,
            .screenHeight = m_height,
            .reserved = { halfResFlag, 0u, 0u, 0u, 0u },
        };
        commandList->SetPipelineState(m_vbaoMainPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &mainRc, 0);
        commandList->Dispatch(ComputeGroups8(aoW), ComputeGroups8(aoH), 1u);
        if (profiler) {
            profiler->Timestamp(commandList, GpuProfiler::SlotAfterVbaoMain);
        }

        // Batched mid-pass barrier: m_aoRaw (+ prevHistory) -> SRV, currHistory -> UAV.
        D3D12_TEXTURE_BARRIER midBarriers[3]{};
        UINT midCount = 0u;
        appendBarrier(midBarriers, midCount, m_aoRaw,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
        if (m_historyValid) {
            appendBarrier(midBarriers, midCount, prevHistory,
                D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
        }
        appendBarrier(midBarriers, midCount, currHistory,
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_SYNC_COMPUTE_SHADING, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        if (midCount > 0u) {
            const D3D12_BARRIER_GROUP midGroup{
                .Type = D3D12_BARRIER_TYPE_TEXTURE,
                .NumBarriers = midCount,
                .pTextureBarriers = midBarriers,
            };
            commandList->Barrier(1, &midGroup);
        }

        const ScreenSpaceAoRootConstants denoiseRc{
            .aoCbvIndex = m_aoCbvIndices[slot],
            .depthSrvIndex = depthSrvIndex,
            .hzbSrvIndex = hzbSrvIndex,
            .gbufCSrvIndex = gbufCSrvIndex,
            .aoTargetIndex = m_aoRaw.srvIndex,
            .aoHistorySrvIndex = m_historyValid ? prevHistory.srvIndex : UINT32_MAX,
            .aoOutUavIndex = currHistory.uavIndex,
            .pointClampSamplerIndex = pointClampSamplerIndex,
            .linearClampSamplerIndex = linearClampSamplerIndex,
            .screenWidth = m_width,
            .screenHeight = m_height,
            .reserved = { halfResFlag, 0u, 0u, 0u, 0u },
        };
        commandList->SetPipelineState(m_vbaoDenoisePso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &denoiseRc, 0);
        commandList->Dispatch(ComputeGroups8(m_width), ComputeGroups8(m_height), 1u);
        if (profiler) {
            profiler->Timestamp(commandList, GpuProfiler::SlotAfterVbaoDenoise);
        }

        TransitionTarget(
            commandList,
            currHistory,
            D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE);

        DirectX::XMStoreFloat4x4(&m_prevViewProj, viewProj);
        m_lastWrittenHistoryIndex = m_currHistoryIndex;
        m_currHistoryIndex = 1u - m_currHistoryIndex;
        m_historyValid = true;
    } else if (profiler) {
        profiler->Timestamp(commandList, GpuProfiler::SlotAfterVbaoMain);
        profiler->Timestamp(commandList, GpuProfiler::SlotAfterVbaoDenoise);
    }

    // -------------------------------------------------------------------------
    // Pass 3: Bend-Style Wave-Aligned Epipolar Screen-Space Contact Shadows
    // -------------------------------------------------------------------------
    const DirectX::XMVECTOR sunDirRaw = DirectX::XMLoadFloat3(&params.sunDirection);
    const float sunLenSq = DirectX::XMVectorGetX(DirectX::XMVector3LengthSq(sunDirRaw));
    const DirectX::XMVECTOR sunDirV = (sunLenSq > 1e-6f)
        ? DirectX::XMVector3Normalize(sunDirRaw)
        : DirectX::XMVectorSet(0.0f, 1.0f, 0.0f, 0.0f);
    DirectX::XMFLOAT3 sunDirF{};
    DirectX::XMStoreFloat3(&sunDirF, sunDirV);

    // Determine screen-space epipolar direction from the sun direction vector transformed into view space.
    const DirectX::XMVECTOR sunViewV = DirectX::XMVector3TransformNormal(sunDirV, view);
    const float sunViewZ = DirectX::XMVectorGetZ(sunViewV);
    const float absSunViewZ = std::fabs(sunViewZ);

    // Compute projected 2D direction on screen (vanishing point direction from screen center).
    const float projX = DirectX::XMVectorGetX(sunViewV) * proj00;
    const float projY = -DirectX::XMVectorGetY(sunViewV) * proj11; // +Y down in pixel space
    const float dirX = projX * static_cast<float>(m_width);
    const float dirY = projY * static_cast<float>(m_height);
    const float dirLenSq = dirX * dirX + dirY * dirY;

    const bool isDegenerate = !params.enableContactShadows ||
                              (sunLenSq <= 1e-6f) ||
                              (sunDirF.y <= -0.05f) ||
                              (absSunViewZ > 0.995f) ||
                              (dirLenSq < 1e-6f);

    uint32_t majorIsX = 1u;
    int32_t majorSign = 1;
    int32_t minorSign = 1;
    float slope = 0.0f;
    int32_t lineBaseOffset = 0;
    uint32_t dispatchGroupsX = (m_width + kContactShadowWaveSize - 1u) / kContactShadowWaveSize;
    uint32_t dispatchGroupsY = m_height;

    if (!isDegenerate) {
        const float absX = std::fabs(dirX);
        const float absY = std::fabs(dirY);
        majorIsX = (absX >= absY) ? 1u : 0u;
        const float majorVal = (majorIsX != 0u) ? dirX : dirY;
        const float minorVal = (majorIsX != 0u) ? dirY : dirX;
        majorSign = (majorVal >= 0.0f) ? 1 : -1;
        minorSign = (minorVal >= 0.0f) ? 1 : -1;
        slope = std::clamp(std::fabs(minorVal) / std::max(std::fabs(majorVal), 1e-5f), 0.0f, 1.0f);

        const uint32_t majorDim = (majorIsX != 0u) ? m_width : m_height;
        const uint32_t minorDim = (majorIsX != 0u) ? m_height : m_width;
        const int32_t extraSpan = static_cast<int32_t>(std::ceil(static_cast<float>(majorDim) * slope)) + 1;

        // Ensure epipolar lines tile the entire screen regardless of sign of minorSign.
        lineBaseOffset = (minorSign > 0) ? -extraSpan : 0;
        dispatchGroupsX = (majorDim + kContactShadowWaveSize - 1u) / kContactShadowWaveSize;
        dispatchGroupsY = minorDim + static_cast<uint32_t>(extraSpan);
    }

    ContactShadowConstantsData csCb{};
    DirectX::XMStoreFloat4x4(&csCb.viewProj, viewProj);
    DirectX::XMStoreFloat4x4(&csCb.invViewProj, invViewProj);
    csCb.cameraPos = DirectX::XMFLOAT4{ camPosF.x, camPosF.y, camPosF.z, nearPlane };
    csCb.sunDirection = DirectX::XMFLOAT4{ sunDirF.x, sunDirF.y, sunDirF.z, isDegenerate ? 1.0f : 0.0f };
    csCb.resolution = DirectX::XMFLOAT2{ static_cast<float>(m_width), static_cast<float>(m_height) };
    csCb.invResolution = DirectX::XMFLOAT2{ 1.0f / csCb.resolution.x, 1.0f / csCb.resolution.y };
    csCb.stepDirPx = DirectX::XMFLOAT2{
        static_cast<float>(majorIsX != 0u ? majorSign : minorSign),
        static_cast<float>(majorIsX != 0u ? minorSign : majorSign),
    };
    csCb.slope = slope;
    csCb.majorIsX = majorIsX;
    csCb.majorSign = majorSign;
    csCb.minorSign = minorSign;
    csCb.lineBaseOffset = lineBaseOffset;
    csCb.maxSteps = std::clamp(params.contactShadowMaxSteps, 1u, 64u);
    csCb.maxRayDistance = std::max(params.contactShadowMaxDistance, 0.1f);
    csCb.maxThickness = std::max(params.contactShadowMaxThickness, 0.02f);
    csCb.depthBias = std::max(params.contactShadowDepthBias, 0.002f);
    csCb.fadeStartRatio = std::clamp(params.contactShadowFadeStartRatio, 0.0f, 1.0f);
    std::memcpy(m_csCbMapped[slot], &csCb, sizeof(csCb));

    TransitionTarget(
        commandList,
        m_contactShadow,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);

    const ContactShadowRootConstants csRc{
        .shadowCbvIndex = m_csCbvIndices[slot],
        .depthSrvIndex = depthSrvIndex,
        .shadowOutUavIndex = m_contactShadow.uavIndex,
        .screenWidth = m_width,
        .screenHeight = m_height,
        .reserved = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u },
    };
    commandList->SetPipelineState(m_contactShadowPso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &csRc, 0);
    commandList->Dispatch(dispatchGroupsX, dispatchGroupsY, 1u);
    if (profiler) {
        profiler->Timestamp(commandList, GpuProfiler::SlotAfterContactShadows);
    }

    TransitionTarget(
        commandList,
        m_contactShadow,
        D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
        D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
}
