#include "EternaPolyCulling.hpp"

#include "Camera.hpp"
#include "Dx12Context.hpp"
#include "GpuProfiler.hpp"
#include "EternaPolyScene.hpp"

#include <d3dx12.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace {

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

bool CreateComputePso(
    Dx12Context& dx12,
    const std::filesystem::path& shaderPath,
    const wchar_t* debugName,
    Microsoft::WRL::ComPtr<ID3D12PipelineState>& outPso) {
    std::vector<uint8_t> bytecode;
    if (!ReadShaderBytecode(shaderPath, bytecode)) {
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
        std::fprintf(stderr, "[ETERNAPOLY ERROR] CreatePipelineState(%ls) failed (0x%08lX)\n", debugName, static_cast<unsigned long>(hr));
        return false;
    }
    outPso->SetName(debugName);
    return true;
}

bool CreateRwBuffer(
    Dx12Context& dx12,
    uint64_t byteSize,
    uint32_t elementCount,
    uint32_t elementStride,
    bool rawViews,
    const wchar_t* debugName,
    Microsoft::WRL::ComPtr<D3D12MA::Allocation>& outAlloc,
    uint32_t& outSrvIndex,
    uint32_t& outUavIndex) {
    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();
    if (!device || !allocator || byteSize == 0) {
        return false;
    }

    const D3D12MA::ALLOCATION_DESC allocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_DEFAULT,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    const D3D12_RESOURCE_DESC1 bufDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = byteSize,
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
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
        std::fprintf(stderr, "[ETERNAPOLY ERROR] CreateResource3(%ls) failed (0x%08lX)\n", debugName, static_cast<unsigned long>(hr));
        return false;
    }
    outAlloc->SetName(debugName);
    outAlloc->GetResource()->SetName(debugName);

    outSrvIndex = dx12.AllocateBindlessSlot();
    outUavIndex = dx12.AllocateBindlessSlot();
    if (outSrvIndex == Dx12Context::kInvalidDescriptorIndex ||
        outUavIndex == Dx12Context::kInvalidDescriptorIndex) {
        std::fprintf(stderr, "[ETERNAPOLY ERROR] Bindless descriptor heap exhausted for %ls.\n", debugName);
        return false;
    }

    D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{};
    srvDesc.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srvDesc.Format = rawViews ? DXGI_FORMAT_R32_TYPELESS : DXGI_FORMAT_UNKNOWN;
    srvDesc.Buffer.FirstElement = 0;
    srvDesc.Buffer.NumElements = rawViews ? static_cast<UINT>(byteSize / 4u) : elementCount;
    srvDesc.Buffer.StructureByteStride = rawViews ? 0 : elementStride;
    srvDesc.Buffer.Flags = rawViews ? D3D12_BUFFER_SRV_FLAG_RAW : D3D12_BUFFER_SRV_FLAG_NONE;
    device->CreateShaderResourceView(outAlloc->GetResource(), &srvDesc, dx12.GetBindlessCpuHandle(outSrvIndex));

    D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
    uavDesc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
    uavDesc.Format = rawViews ? DXGI_FORMAT_R32_TYPELESS : DXGI_FORMAT_UNKNOWN;
    uavDesc.Buffer.FirstElement = 0;
    uavDesc.Buffer.NumElements = rawViews ? static_cast<UINT>(byteSize / 4u) : elementCount;
    uavDesc.Buffer.StructureByteStride = rawViews ? 0 : elementStride;
    uavDesc.Buffer.CounterOffsetInBytes = 0;
    uavDesc.Buffer.Flags = rawViews ? D3D12_BUFFER_UAV_FLAG_RAW : D3D12_BUFFER_UAV_FLAG_NONE;
    device->CreateUnorderedAccessView(outAlloc->GetResource(), nullptr, &uavDesc, dx12.GetBindlessCpuHandle(outUavIndex));

    return true;
}

void EmitUavBufferBarriers(ID3D12GraphicsCommandList10* cmd, std::initializer_list<ID3D12Resource*> resources) {
    D3D12_BUFFER_BARRIER barriers[16]{};
    uint32_t count = 0;
    for (ID3D12Resource* res : resources) {
        if (res && count < 16u) {
            barriers[count++] = D3D12_BUFFER_BARRIER{
                .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                .pResource = res,
                .Offset = 0,
                .Size = UINT64_MAX,
            };
        }
    }
    if (count > 0) {
        const D3D12_BARRIER_GROUP group{
            .Type = D3D12_BARRIER_TYPE_BUFFER,
            .NumBarriers = count,
            .pBufferBarriers = barriers,
        };
        cmd->Barrier(1, &group);
    }
}

} // namespace

EternaPolyCulling::EternaPolyCulling() {
    m_frameConstantsCbvIndices.fill(UINT32_MAX);
    m_queueTableCbvIndices.fill(UINT32_MAX);
}

EternaPolyCulling::~EternaPolyCulling() {
    for (uint32_t i = 0; i < kFrameCount; ++i) {
        if (m_frameConstantsAlloc[i] && m_frameConstantsMapped[i]) {
            m_frameConstantsAlloc[i]->GetResource()->Unmap(0, nullptr);
            m_frameConstantsMapped[i] = nullptr;
        }
        m_frameConstantsAlloc[i].Reset();
        if (m_statsReadbackAlloc[i] && m_statsReadbackMapped[i]) {
            const D3D12_RANGE writtenRange{ 0, 0 };
            m_statsReadbackAlloc[i]->GetResource()->Unmap(0, &writtenRange);
            m_statsReadbackMapped[i] = nullptr;
        }
        m_statsReadbackAlloc[i].Reset();
    }
    m_queueTablesAlloc.Reset();
}

bool EternaPolyCulling::Initialize(
    Dx12Context& dx12,
    const EternaPolyScene& scene,
    uint32_t width,
    uint32_t height,
    bool supportsSwRaster) {
    if (m_initialized) {
        return true;
    }

    m_supportsSwRaster = supportsSwRaster;
    m_width = width;
    m_height = height;
    m_pointClampSamplerIndex = dx12.GetSamplerManager().GetDefaultPointClampIndex();
    m_currHzbIdx = 0;
    m_hasValidPrevHzb = false;
    m_indirectInArgState = false;
    m_visibleClustersInSrv = false;
    m_countersInSrv = false;
    m_lastStats = {};

    if (!CreateBuffers(dx12, std::max(scene.GetInstanceCount(), 64u)) ||
        !CreateHzbPyramids(dx12, width, height) ||
        !CreatePipelinesAndSignatures(dx12)) {
        Shutdown(dx12);
        return false;
    }

    m_initialized = true;
    return true;
}

bool EternaPolyCulling::Resize(Dx12Context& dx12, uint32_t width, uint32_t height) {
    if (!m_initialized || width == 0 || height == 0) {
        return true;
    }
    if (width == m_width && height == m_height) {
        return true;
    }

    ReleaseHzbPyramids(dx12);
    if (!CreateHzbPyramids(dx12, width, height)) {
        return false;
    }
    m_width = width;
    m_height = height;
    m_hasValidPrevHzb = false;
    return true;
}

bool EternaPolyCulling::CreateBuffers(Dx12Context& dx12, uint32_t instanceCount) {
    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();
    if (!device || !allocator) {
        return false;
    }

    if (!CreateRwBuffer(dx12, static_cast<uint64_t>(kMaxBvhQueueCapacity) * sizeof(EternaPolyCandidateItem), kMaxBvhQueueCapacity, sizeof(EternaPolyCandidateItem), false, L"EternaPolyBvhQueueA", m_bvhQueueA.allocation, m_bvhQueueA.srvIndex, m_bvhQueueA.uavIndex) ||
        !CreateRwBuffer(dx12, static_cast<uint64_t>(kMaxBvhQueueCapacity) * sizeof(EternaPolyCandidateItem), kMaxBvhQueueCapacity, sizeof(EternaPolyCandidateItem), false, L"EternaPolyBvhQueueB", m_bvhQueueB.allocation, m_bvhQueueB.srvIndex, m_bvhQueueB.uavIndex) ||
        !CreateRwBuffer(dx12, static_cast<uint64_t>(kMaxBvhQueueCapacity) * sizeof(EternaPolyCandidateItem), kMaxBvhQueueCapacity, sizeof(EternaPolyCandidateItem), false, L"EternaPolyPhase2BvhQueue", m_phase2BvhQueue.allocation, m_phase2BvhQueue.srvIndex, m_phase2BvhQueue.uavIndex) ||
        !CreateRwBuffer(dx12, static_cast<uint64_t>(kMaxCandidateGroupCapacity) * sizeof(EternaPolyCandidateItem), kMaxCandidateGroupCapacity, sizeof(EternaPolyCandidateItem), false, L"EternaPolyCandidateGroups", m_candidateGroups.allocation, m_candidateGroups.srvIndex, m_candidateGroups.uavIndex) ||
        !CreateRwBuffer(dx12, static_cast<uint64_t>(instanceCount) * sizeof(uint32_t), instanceCount, sizeof(uint32_t), false, L"EternaPolyPhase2Instances", m_phase2Instances.allocation, m_phase2Instances.srvIndex, m_phase2Instances.uavIndex) ||
        !CreateRwBuffer(dx12, static_cast<uint64_t>(kMaxPhase2ClusterCapacity) * sizeof(EternaPolyCandidateItem), kMaxPhase2ClusterCapacity, sizeof(EternaPolyCandidateItem), false, L"EternaPolyPhase2Clusters", m_phase2Clusters.allocation, m_phase2Clusters.srvIndex, m_phase2Clusters.uavIndex) ||
        !CreateRwBuffer(dx12, static_cast<uint64_t>(kMaxVisibleClusterCapacity) * sizeof(EternaPolyVisibleCluster), kMaxVisibleClusterCapacity, sizeof(EternaPolyVisibleCluster), false, L"EternaPolyVisibleClusters", m_visibleClustersBuffer.allocation, m_visibleClustersBuffer.srvIndex, m_visibleClustersBuffer.uavIndex) ||
        !CreateRwBuffer(dx12, static_cast<uint64_t>(kMaxDrawQueueCapacity) * sizeof(uint32_t), kMaxDrawQueueCapacity, sizeof(uint32_t), false, L"EternaPolyPhase1HwQueue", m_phase1HwQueue.allocation, m_phase1HwQueue.srvIndex, m_phase1HwQueue.uavIndex) ||
        !CreateRwBuffer(dx12, static_cast<uint64_t>(kMaxDrawQueueCapacity) * sizeof(uint32_t), kMaxDrawQueueCapacity, sizeof(uint32_t), false, L"EternaPolyPhase1SwQueue", m_phase1SwQueue.allocation, m_phase1SwQueue.srvIndex, m_phase1SwQueue.uavIndex) ||
        !CreateRwBuffer(dx12, static_cast<uint64_t>(kMaxDrawQueueCapacity) * sizeof(uint32_t), kMaxDrawQueueCapacity, sizeof(uint32_t), false, L"EternaPolyPhase1AlphaMaskQueue", m_phase1AlphaMaskQueue.allocation, m_phase1AlphaMaskQueue.srvIndex, m_phase1AlphaMaskQueue.uavIndex) ||
        !CreateRwBuffer(dx12, static_cast<uint64_t>(kMaxDrawQueueCapacity) * sizeof(uint32_t), kMaxDrawQueueCapacity, sizeof(uint32_t), false, L"EternaPolyPhase2HwQueue", m_phase2HwQueue.allocation, m_phase2HwQueue.srvIndex, m_phase2HwQueue.uavIndex) ||
        !CreateRwBuffer(dx12, static_cast<uint64_t>(kMaxDrawQueueCapacity) * sizeof(uint32_t), kMaxDrawQueueCapacity, sizeof(uint32_t), false, L"EternaPolyPhase2SwQueue", m_phase2SwQueue.allocation, m_phase2SwQueue.srvIndex, m_phase2SwQueue.uavIndex) ||
        !CreateRwBuffer(dx12, static_cast<uint64_t>(kMaxDrawQueueCapacity) * sizeof(uint32_t), kMaxDrawQueueCapacity, sizeof(uint32_t), false, L"EternaPolyPhase2AlphaMaskQueue", m_phase2AlphaMaskQueue.allocation, m_phase2AlphaMaskQueue.srvIndex, m_phase2AlphaMaskQueue.uavIndex) ||
        !CreateRwBuffer(dx12, static_cast<uint64_t>(kMaxDrawQueueCapacity) * sizeof(uint32_t), kMaxDrawQueueCapacity, sizeof(uint32_t), false, L"EternaPolyAlphaBlendQueue", m_alphaBlendQueue.allocation, m_alphaBlendQueue.srvIndex, m_alphaBlendQueue.uavIndex) ||
        !CreateRwBuffer(dx12, static_cast<uint64_t>(kCounterSlotCount) * sizeof(uint32_t), kCounterSlotCount, sizeof(uint32_t), false, L"EternaPolyCounters", m_countersBuffer.allocation, m_countersBuffer.srvIndex, m_countersBuffer.uavIndex) ||
        !CreateRwBuffer(dx12, static_cast<uint64_t>(kIndirectSlotCount) * 16ull, kIndirectSlotCount * 4u, 4u, true, L"EternaPolyIndirectArgs", m_indirectArgsBuffer.allocation, m_indirectArgsBuffer.srvIndex, m_indirectArgsBuffer.uavIndex)) {
        return false;
    }

    // Frame constants CBVs (triple buffered)
    constexpr UINT64 kAlignedCbSize =
        (sizeof(EternaPolyFrameConstantsData) + D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT - 1) &
        ~(static_cast<UINT64>(D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT) - 1);
    const D3D12_HEAP_TYPE uploadHeap = allocator->IsGPUUploadHeapSupported()
        ? D3D12_HEAP_TYPE_GPU_UPLOAD
        : D3D12_HEAP_TYPE_UPLOAD;
    const D3D12MA::ALLOCATION_DESC uploadAllocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = uploadHeap,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    const D3D12_RESOURCE_DESC1 cbDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = kAlignedCbSize,
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    for (uint32_t i = 0; i < kFrameCount; ++i) {
        const HRESULT hr = allocator->CreateResource3(
            &uploadAllocDesc, &cbDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
            &m_frameConstantsAlloc[i], IID_NULL, nullptr);
        if (FAILED(hr)) {
            return false;
        }
        wchar_t name[64];
        swprintf_s(name, L"EternaPolyFrameConstants_%u", i);
        m_frameConstantsAlloc[i]->SetName(name);
        m_frameConstantsAlloc[i]->GetResource()->SetName(name);

        const D3D12_RANGE rr{ 0, 0 };
        if (FAILED(m_frameConstantsAlloc[i]->GetResource()->Map(0, &rr, reinterpret_cast<void**>(&m_frameConstantsMapped[i])))) {
            return false;
        }

        m_frameConstantsCbvIndices[i] = dx12.AllocateBindlessSlot();
        if (m_frameConstantsCbvIndices[i] == Dx12Context::kInvalidDescriptorIndex) {
            return false;
        }
        const D3D12_CONSTANT_BUFFER_VIEW_DESC cbvDesc{
            .BufferLocation = m_frameConstantsAlloc[i]->GetResource()->GetGPUVirtualAddress(),
            .SizeInBytes = static_cast<UINT>(kAlignedCbSize),
        };
        device->CreateConstantBufferView(&cbvDesc, dx12.GetBindlessCpuHandle(m_frameConstantsCbvIndices[i]));
    }

    // QueueTable CBVs (static upload buffer, 256-byte aligned per variant)
    constexpr UINT64 kQueueTableStride = 256ull;
    const D3D12_RESOURCE_DESC1 qtDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = kQueueTableStride * kTableVariantCount,
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };
    if (FAILED(allocator->CreateResource3(
            &uploadAllocDesc, &qtDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
            &m_queueTablesAlloc, IID_NULL, nullptr))) {
        return false;
    }
    m_queueTablesAlloc->SetName(L"EternaPolyQueueTables");
    m_queueTablesAlloc->GetResource()->SetName(L"EternaPolyQueueTables");

    uint8_t* qtMapped = nullptr;
    const D3D12_RANGE qtRead{ 0, 0 };
    if (FAILED(m_queueTablesAlloc->GetResource()->Map(0, &qtRead, reinterpret_cast<void**>(&qtMapped)))) {
        return false;
    }

    auto makeTable = [&](uint32_t phase, uint32_t activeQueueIsB, uint32_t indirectSlot) -> EternaPolyQueueTable {
        return EternaPolyQueueTable{
            .visibleClustersUavIndex = m_visibleClustersBuffer.uavIndex,
            .hwQueueUavIndex = (phase == 0u) ? m_phase1HwQueue.uavIndex : m_phase2HwQueue.uavIndex,
            .swQueueUavIndex = (phase == 0u) ? m_phase1SwQueue.uavIndex : m_phase2SwQueue.uavIndex,
            .alphaMaskQueueUavIndex = (phase == 0u) ? m_phase1AlphaMaskQueue.uavIndex : m_phase2AlphaMaskQueue.uavIndex,
            .alphaBlendQueueUavIndex = m_alphaBlendQueue.uavIndex,
            .phase2ClustersUavIndex = m_phase2Clusters.uavIndex,
            .phase2BvhQueueUavIndex = m_phase2BvhQueue.uavIndex,
            .phase2InstancesUavIndex = m_phase2Instances.uavIndex,
            .indirectArgsUavIndex = m_indirectArgsBuffer.uavIndex,
            .phaseIndex = phase,
            .activeQueueIsB = activeQueueIsB,
            .indirectSlot = indirectSlot,
        };
    };

    const EternaPolyQueueTable tables[kTableVariantCount] = {
        makeTable(0u, 0u, UINT32_MAX),            // kTablePhase1BvhA2B
        makeTable(0u, 1u, UINT32_MAX),            // kTablePhase1BvhB2A
        makeTable(0u, 0u, UINT32_MAX),            // kTablePhase1GroupCut
        makeTable(1u, 2u, UINT32_MAX),            // kTablePhase2BvhInit
        makeTable(1u, 0u, UINT32_MAX),            // kTablePhase2BvhA2B
        makeTable(1u, 1u, UINT32_MAX),            // kTablePhase2BvhB2A
        makeTable(1u, 1u, UINT32_MAX),            // kTablePhase2GroupCut
        makeTable(0u, 0u, kCounterBvhQueueA),     // kTableResetBvhACounter
        makeTable(0u, 0u, kCounterBvhQueueB),     // kTableResetBvhBCounter
        makeTable(0u, 0u, UINT32_MAX),            // kTableNoReset
    };

    const D3D12_GPU_VIRTUAL_ADDRESS qtGpuBase = m_queueTablesAlloc->GetResource()->GetGPUVirtualAddress();
    for (uint32_t i = 0; i < kTableVariantCount; ++i) {
        std::memcpy(qtMapped + i * kQueueTableStride, &tables[i], sizeof(EternaPolyQueueTable));
        m_queueTableCbvIndices[i] = dx12.AllocateBindlessSlot();
        if (m_queueTableCbvIndices[i] == Dx12Context::kInvalidDescriptorIndex) {
            m_queueTablesAlloc->GetResource()->Unmap(0, nullptr);
            return false;
        }
        const D3D12_CONSTANT_BUFFER_VIEW_DESC cbvDesc{
            .BufferLocation = qtGpuBase + i * kQueueTableStride,
            .SizeInBytes = static_cast<UINT>(kQueueTableStride),
        };
        device->CreateConstantBufferView(&cbvDesc, dx12.GetBindlessCpuHandle(m_queueTableCbvIndices[i]));
    }
    m_queueTablesAlloc->GetResource()->Unmap(0, nullptr);

    // Stats READBACK buffers
    const uint64_t statsBytes = static_cast<uint64_t>(kCounterSlotCount) * sizeof(uint32_t);
    const D3D12MA::ALLOCATION_DESC rbAllocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_READBACK,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    const D3D12_RESOURCE_DESC1 rbDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
        .Alignment = 0,
        .Width = statsBytes,
        .Height = 1,
        .DepthOrArraySize = 1,
        .MipLevels = 1,
        .Format = DXGI_FORMAT_UNKNOWN,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        .Flags = D3D12_RESOURCE_FLAG_NONE,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };
    for (uint32_t i = 0; i < kFrameCount; ++i) {
        if (FAILED(allocator->CreateResource3(
                &rbAllocDesc, &rbDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
                &m_statsReadbackAlloc[i], IID_NULL, nullptr))) {
            return false;
        }
        wchar_t rbName[64];
        swprintf_s(rbName, L"EternaPolyStatsReadback_%u", i);
        m_statsReadbackAlloc[i]->SetName(rbName);
        m_statsReadbackAlloc[i]->GetResource()->SetName(rbName);

        const D3D12_RANGE rr{ 0, static_cast<SIZE_T>(statsBytes) };
        if (FAILED(m_statsReadbackAlloc[i]->GetResource()->Map(0, &rr, reinterpret_cast<void**>(&m_statsReadbackMapped[i])))) {
            return false;
        }
        m_statsReadbackValid[i] = false;
        m_statsReadbackUsedOnce[i] = false;
    }

    return true;
}

bool EternaPolyCulling::CreateHzbPyramids(Dx12Context& dx12, uint32_t width, uint32_t height) {
    ID3D12Device16* device = dx12.GetDevice();
    D3D12MA::Allocator* allocator = dx12.GetAllocator();
    if (!device || !allocator || width == 0 || height == 0) {
        return false;
    }

    const uint32_t maxDim = std::max(width, height);
    uint32_t mipCount = 1u;
    for (uint32_t d = maxDim; d > 1u; d >>= 1u) {
        ++mipCount;
    }

    const D3D12MA::ALLOCATION_DESC allocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_DEFAULT,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    const D3D12_RESOURCE_DESC1 hzbDesc{
        .Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        .Alignment = 0,
        .Width = width,
        .Height = height,
        .DepthOrArraySize = 1,
        .MipLevels = static_cast<UINT16>(mipCount),
        .Format = DXGI_FORMAT_R32_FLOAT,
        .SampleDesc = { 1, 0 },
        .Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN,
        .Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        .SamplerFeedbackMipRegion = { 0, 0, 0 },
    };

    for (uint32_t p = 0; p < 2u; ++p) {
        HzbPyramid& hzb = m_hzbPyramids[p];
        hzb.width = width;
        hzb.height = height;
        hzb.mipCount = mipCount;
        hzb.mipLayouts.assign(mipCount, D3D12_BARRIER_LAYOUT_UNDEFINED);
        hzb.mipSrvIndices.assign(mipCount, Dx12Context::kInvalidDescriptorIndex);
        hzb.mipUavIndices.assign(mipCount, Dx12Context::kInvalidDescriptorIndex);

        if (FAILED(allocator->CreateResource3(
                &allocDesc, &hzbDesc, D3D12_BARRIER_LAYOUT_UNDEFINED, nullptr, 0, nullptr,
                &hzb.allocation, IID_NULL, nullptr))) {
            return false;
        }
        wchar_t name[64];
        swprintf_s(name, L"EternaPolyHzbPyramid_%u", p);
        hzb.allocation->SetName(name);
        hzb.allocation->GetResource()->SetName(name);

        hzb.fullSrvIndex = dx12.AllocateBindlessSlot();
        if (hzb.fullSrvIndex == Dx12Context::kInvalidDescriptorIndex) {
            return false;
        }
        const D3D12_SHADER_RESOURCE_VIEW_DESC fullSrvDesc{
            .Format = DXGI_FORMAT_R32_FLOAT,
            .ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D,
            .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            .Texture2D = {
                .MostDetailedMip = 0,
                .MipLevels = mipCount,
                .PlaneSlice = 0,
                .ResourceMinLODClamp = 0.0f,
            },
        };
        device->CreateShaderResourceView(hzb.allocation->GetResource(), &fullSrvDesc, dx12.GetBindlessCpuHandle(hzb.fullSrvIndex));

        for (uint32_t m = 0; m < mipCount; ++m) {
            hzb.mipSrvIndices[m] = dx12.AllocateBindlessSlot();
            hzb.mipUavIndices[m] = dx12.AllocateBindlessSlot();
            if (hzb.mipSrvIndices[m] == Dx12Context::kInvalidDescriptorIndex ||
                hzb.mipUavIndices[m] == Dx12Context::kInvalidDescriptorIndex) {
                return false;
            }
            const D3D12_SHADER_RESOURCE_VIEW_DESC mipSrv{
                .Format = DXGI_FORMAT_R32_FLOAT,
                .ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D,
                .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                .Texture2D = {
                    .MostDetailedMip = m,
                    .MipLevels = 1,
                    .PlaneSlice = 0,
                    .ResourceMinLODClamp = 0.0f,
                },
            };
            device->CreateShaderResourceView(hzb.allocation->GetResource(), &mipSrv, dx12.GetBindlessCpuHandle(hzb.mipSrvIndices[m]));

            const D3D12_UNORDERED_ACCESS_VIEW_DESC mipUav{
                .Format = DXGI_FORMAT_R32_FLOAT,
                .ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D,
                .Texture2D = { .MipSlice = m, .PlaneSlice = 0 },
            };
            device->CreateUnorderedAccessView(hzb.allocation->GetResource(), nullptr, &mipUav, dx12.GetBindlessCpuHandle(hzb.mipUavIndices[m]));
        }
    }

    return true;
}

void EternaPolyCulling::ReleaseHzbPyramids(Dx12Context& dx12) {
    for (HzbPyramid& hzb : m_hzbPyramids) {
        if (hzb.fullSrvIndex != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(hzb.fullSrvIndex);
            hzb.fullSrvIndex = Dx12Context::kInvalidDescriptorIndex;
        }
        for (uint32_t idx : hzb.mipSrvIndices) {
            if (idx != Dx12Context::kInvalidDescriptorIndex) {
                dx12.FreeBindlessSlot(idx);
            }
        }
        for (uint32_t idx : hzb.mipUavIndices) {
            if (idx != Dx12Context::kInvalidDescriptorIndex) {
                dx12.FreeBindlessSlot(idx);
            }
        }
        hzb.mipSrvIndices.clear();
        hzb.mipUavIndices.clear();
        hzb.mipLayouts.clear();
        hzb.allocation.Reset();
        hzb.width = 0;
        hzb.height = 0;
        hzb.mipCount = 0;
    }
}

bool EternaPolyCulling::CreatePipelinesAndSignatures(Dx12Context& dx12) {
    const std::filesystem::path exeDir = GetExecutableDir();
    if (exeDir.empty()) {
        return false;
    }
    const std::filesystem::path shaderDir = exeDir / L"shaders";

    if (!CreateComputePso(dx12, shaderDir / L"eterna_poly_clear_frame.cs.dxil", L"EternaPolyClearFramePSO", m_clearFramePso) ||
        !CreateComputePso(dx12, shaderDir / L"eterna_poly_reset_phase2.cs.dxil", L"EternaPolyResetPhase2PSO", m_resetPhase2QueuesPso) ||
        !CreateComputePso(dx12, shaderDir / L"eterna_poly_instance_cull.cs.dxil", L"EternaPolyInstanceCullPSO", m_instanceCullPso) ||
        !CreateComputePso(dx12, shaderDir / L"eterna_poly_phase2_instance_cull.cs.dxil", L"EternaPolyPhase2InstanceCullPSO", m_phase2InstanceCullPso) ||
        !CreateComputePso(dx12, shaderDir / L"eterna_poly_bvh_traverse.cs.dxil", L"EternaPolyBvhTraversePSO", m_bvhTraversePso) ||
        !CreateComputePso(dx12, shaderDir / L"eterna_poly_group_cut.cs.dxil", L"EternaPolyGroupCutPSO", m_groupCutPso) ||
        !CreateComputePso(dx12, shaderDir / L"eterna_poly_phase2_cluster_cull.cs.dxil", L"EternaPolyPhase2ClusterCullPSO", m_phase2ClusterCullPso) ||
        !CreateComputePso(dx12, shaderDir / L"eterna_poly_build_indirect.cs.dxil", L"EternaPolyBuildIndirectArgsPSO", m_buildIndirectArgsPso) ||
        !CreateComputePso(dx12, shaderDir / L"eterna_poly_build_phase2_bvh_arg.cs.dxil", L"EternaPolyBuildPhase2BvhArgPSO", m_buildPhase2BvhArgPso) ||
        !CreateComputePso(dx12, shaderDir / L"eterna_poly_hzb_downsample.cs.dxil", L"EternaPolyHzbDownsamplePSO", m_hzbDownsamplePso)) {
        return false;
    }

    if (!m_radixSort.Initialize(dx12, kMaxDrawQueueCapacity)) {
        return false;
    }

    ID3D12Device16* device = dx12.GetDevice();
    {
        const D3D12_INDIRECT_ARGUMENT_DESC argDesc{ .Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH };
        const D3D12_COMMAND_SIGNATURE_DESC sigDesc{
            .ByteStride = 16u,
            .NumArgumentDescs = 1u,
            .pArgumentDescs = &argDesc,
            .NodeMask = 0u,
        };
        if (FAILED(device->CreateCommandSignature(&sigDesc, nullptr, IID_PPV_ARGS(&m_dispatchCmdSig)))) {
            return false;
        }
        m_dispatchCmdSig->SetName(L"EternaPolyIndirectDispatchSig");
    }
    {
        const D3D12_INDIRECT_ARGUMENT_DESC argDesc{ .Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH };
        const D3D12_COMMAND_SIGNATURE_DESC sigDesc{
            .ByteStride = 16u,
            .NumArgumentDescs = 1u,
            .pArgumentDescs = &argDesc,
            .NodeMask = 0u,
        };
        if (FAILED(device->CreateCommandSignature(&sigDesc, nullptr, IID_PPV_ARGS(&m_dispatchMeshCmdSig)))) {
            return false;
        }
        m_dispatchMeshCmdSig->SetName(L"EternaPolyIndirectDispatchMeshSig");
    }

    return true;
}

void EternaPolyCulling::BeginFrame(
    uint32_t backBufferIndex,
    const Camera& camera,
    const EternaPolyScene& scene,
    const EternaPolyRenderOptions& options) {
    const uint32_t slot = backBufferIndex % kFrameCount;
    if (m_statsReadbackValid[slot] && m_statsReadbackMapped[slot]) {
        const uint32_t* cnt = reinterpret_cast<const uint32_t*>(m_statsReadbackMapped[slot]);
        m_lastStats = EternaPolyCullingStats{
            .visibleClusters = cnt[kCounterVisibleClusters],
            .phase1HwClusters = cnt[kCounterPhase1Hw],
            .phase1SwClusters = cnt[kCounterPhase1Sw],
            .phase1AlphaMaskClusters = cnt[kCounterPhase1AlphaMask],
            .phase2HwClusters = cnt[kCounterPhase2Hw],
            .phase2SwClusters = cnt[kCounterPhase2Sw],
            .phase2AlphaMaskClusters = cnt[kCounterPhase2AlphaMask],
            .alphaBlendClusters = cnt[kCounterAlphaBlend],
            .culledFrustumCone = cnt[kCounterCulledFrustumCone],
            .culledHzb = cnt[kCounterCulledHzb],
            .visibleTriangles = cnt[kCounterVisibleTriangles],
            .valid = true,
        };
        m_statsReadbackValid[slot] = false;
    }

    m_currentCbvIndex = m_frameConstantsCbvIndices[slot];
    if (!m_frameConstantsMapped[slot]) {
        return;
    }

    const DirectX::XMMATRIX viewMat = camera.GetViewMatrix();
    const DirectX::XMMATRIX projMat = options.hasJitter
        ? camera.GetJitteredProjectionMatrix(options.jitterPixels.x, options.jitterPixels.y, m_width, m_height)
        : camera.GetProjectionMatrix();
    const DirectX::XMMATRIX vpMat = DirectX::XMMatrixMultiply(viewMat, projMat);

    DirectX::XMFLOAT4X4 projFloat{};
    DirectX::XMStoreFloat4x4(&projFloat, projMat);

    EternaPolyFrameConstantsData fc{};
    DirectX::XMStoreFloat4x4(&fc.viewProj, vpMat);
    DirectX::XMStoreFloat4x4(&fc.view, viewMat);
    fc.prevViewProj = m_hasValidPrevHzb ? m_prevViewProj : fc.viewProj;
    fc.prevView = m_hasValidPrevHzb ? m_prevView : fc.view;

    std::array<DirectX::XMFLOAT4, 6> planes{};
    camera.ExtractFrustumPlanes(planes);
    for (size_t i = 0; i < 6; ++i) {
        fc.frustumPlanes[i] = planes[i];
    }

    const DirectX::XMFLOAT3 camPos = camera.GetPosition();
    fc.cameraPos = DirectX::XMFLOAT4{ camPos.x, camPos.y, camPos.z, 1.0f };
    fc.screenWidth = m_width;
    fc.screenHeight = m_height;
    fc.proj00 = projFloat.m[0][0];
    fc.proj11 = projFloat.m[1][1];
    fc.zNear = projFloat.m[3][2];
    fc.prevProj00 = m_hasValidPrevHzb ? m_prevProj00 : fc.proj00;
    fc.prevProj11 = m_hasValidPrevHzb ? m_prevProj11 : fc.proj11;
    fc.prevZNear = m_hasValidPrevHzb ? m_prevZNear : fc.zNear;
    fc.errorThresholdPx = std::max(0.1f, options.errorThresholdPx);
    fc.hzbMipCount = m_hzbPyramids[m_currHzbIdx].mipCount;
    fc.enableFrustumCull = options.enableFrustumCull ? 1u : 0u;
    fc.enableConeCull = options.enableConeCull ? 1u : 0u;
    fc.enableHzbCull = options.enableHzbCull ? 1u : 0u;
    fc.enableSwRaster = (m_supportsSwRaster && options.enableSwRaster) ? 1u : 0u;
    fc.swMaxExtentPx = options.swMaxExtentPx;
    fc.maxBvhQueueCapacity = kMaxBvhQueueCapacity;
    fc.maxCandidateGroupCapacity = kMaxCandidateGroupCapacity;
    fc.maxPhase2ClusterCapacity = kMaxPhase2ClusterCapacity;
    fc.maxVisibleClusterCapacity = kMaxVisibleClusterCapacity;
    fc.maxDrawQueueCapacity = kMaxDrawQueueCapacity;
    fc.instanceCount = scene.GetInstanceCount();
    fc.pageSizeBytes = kEternaPolyPageSizeBytes;
    fc.hasValidPrevHzb = m_hasValidPrevHzb ? 1u : 0u;
    fc.viewMode = options.viewMode;

    std::memcpy(m_frameConstantsMapped[slot], &fc, sizeof(fc));
}

void EternaPolyCulling::SetCullRootConstants(
    ID3D12GraphicsCommandList10* commandList,
    const EternaPolyScene& scene,
    uint32_t auxCbvOrValue,
    uint32_t phase2ItemsUav,
    uint32_t hzbSrv) const {
    const EternaPolyCullRootConstants rc{
        .eternaPolyCbvIndex = m_currentCbvIndex,
        .instancesSrvIndex = scene.GetInstancesSrvIndex(),
        .primInfoSrvIndex = scene.GetPrimInfoSrvIndex(),
        .bvhNodesSrvIndex = scene.GetBvhNodesSrvIndex(),
        .groupsSrvIndex = scene.GetGroupsSrvIndex(),
        .clustersSrvIndex = scene.GetClustersSrvIndex(),
        .pageTableSrvIndex = scene.GetPageTableSrvIndex(),
        .groupResidencySrvIndex = scene.GetGroupResidencySrvIndex(),
        .pageRequestsUavIndex = scene.GetPageRequestsUavIndex(),
        .countersUavIndex = m_countersBuffer.uavIndex,
        .queueAUavIndex = m_bvhQueueA.uavIndex,
        .queueBUavIndex = m_bvhQueueB.uavIndex,
        .candidateGroupsUavIndex = m_candidateGroups.uavIndex,
        .phase2ItemsUavIndex = phase2ItemsUav,
        .auxUavIndex = auxCbvOrValue,
        .hzbSrvIndex = hzbSrv,
    };
    commandList->SetComputeRoot32BitConstants(0, 16, &rc, 0);
}

void EternaPolyCulling::TransitionIndirectArgs(ID3D12GraphicsCommandList10* commandList, bool toIndirectArg) {
    if (m_indirectInArgState == toIndirectArg) {
        return;
    }
    const D3D12_BUFFER_BARRIER barrier{
        .SyncBefore = toIndirectArg ? D3D12_BARRIER_SYNC_COMPUTE_SHADING : D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
        .SyncAfter = toIndirectArg ? D3D12_BARRIER_SYNC_EXECUTE_INDIRECT : D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        .AccessBefore = toIndirectArg ? D3D12_BARRIER_ACCESS_UNORDERED_ACCESS : D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
        .AccessAfter = toIndirectArg ? D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT : D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        .pResource = m_indirectArgsBuffer.allocation->GetResource(),
        .Offset = 0,
        .Size = UINT64_MAX,
    };
    const D3D12_BARRIER_GROUP group{
        .Type = D3D12_BARRIER_TYPE_BUFFER,
        .NumBarriers = 1,
        .pBufferBarriers = &barrier,
    };
    commandList->Barrier(1, &group);
    m_indirectInArgState = toIndirectArg;
}

void EternaPolyCulling::TransitionAllDrawQueuesToUav(ID3D12GraphicsCommandList10* commandList) {
    D3D12_BUFFER_BARRIER barriers[9]{};
    UINT32 count = 0;
    auto addBuf = [&](const GpuBuffer& buf) {
        barriers[count++] = D3D12_BUFFER_BARRIER{
            .SyncBefore = D3D12_BARRIER_SYNC_ALL_SHADING,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .pResource = buf.allocation->GetResource(),
            .Offset = 0,
            .Size = UINT64_MAX,
        };
    };

    if (m_visibleClustersInSrv) {
        addBuf(m_visibleClustersBuffer);
        m_visibleClustersInSrv = false;
    }
    if (m_countersInSrv) {
        addBuf(m_countersBuffer);
        m_countersInSrv = false;
    }
    addBuf(m_phase1HwQueue);
    addBuf(m_phase1SwQueue);
    addBuf(m_phase1AlphaMaskQueue);
    addBuf(m_phase2HwQueue);
    addBuf(m_phase2SwQueue);
    addBuf(m_phase2AlphaMaskQueue);
    addBuf(m_alphaBlendQueue);

    const D3D12_BARRIER_GROUP group{
        .Type = D3D12_BARRIER_TYPE_BUFFER,
        .NumBarriers = count,
        .pBufferBarriers = barriers,
    };
    commandList->Barrier(1, &group);
}

void EternaPolyCulling::TransitionDrawQueuesForPhase(
    ID3D12GraphicsCommandList10* commandList,
    uint32_t phaseIndex,
    bool toShaderResource) {
    D3D12_BUFFER_BARRIER barriers[6]{};
    UINT32 count = 0;
    auto addBuf = [&](const GpuBuffer& buf, bool toSrv) {
        barriers[count++] = D3D12_BUFFER_BARRIER{
            .SyncBefore = toSrv ? D3D12_BARRIER_SYNC_COMPUTE_SHADING : D3D12_BARRIER_SYNC_ALL_SHADING,
            .SyncAfter = toSrv ? D3D12_BARRIER_SYNC_ALL_SHADING : D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = toSrv ? D3D12_BARRIER_ACCESS_UNORDERED_ACCESS : D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            .AccessAfter = toSrv ? D3D12_BARRIER_ACCESS_SHADER_RESOURCE : D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .pResource = buf.allocation->GetResource(),
            .Offset = 0,
            .Size = UINT64_MAX,
        };
    };

    if (toShaderResource) {
        if (!m_visibleClustersInSrv) {
            addBuf(m_visibleClustersBuffer, true);
            m_visibleClustersInSrv = true;
        }
        if (!m_countersInSrv) {
            addBuf(m_countersBuffer, true);
            m_countersInSrv = true;
        }
        if (phaseIndex == 0u) {
            addBuf(m_phase1HwQueue, true);
            addBuf(m_phase1SwQueue, true);
            addBuf(m_phase1AlphaMaskQueue, true);
        } else {
            // Keep m_alphaBlendQueue in UAV through RadixSort; transitioned once to SRV right after Sort().
            addBuf(m_phase2HwQueue, true);
            addBuf(m_phase2SwQueue, true);
            addBuf(m_phase2AlphaMaskQueue, true);
        }
    } else {
        if (m_visibleClustersInSrv) {
            addBuf(m_visibleClustersBuffer, false);
            m_visibleClustersInSrv = false;
        }
        if (m_countersInSrv) {
            addBuf(m_countersBuffer, false);
            m_countersInSrv = false;
        }
        if (phaseIndex == 0u) {
            addBuf(m_phase1HwQueue, false);
            addBuf(m_phase1SwQueue, false);
            addBuf(m_phase1AlphaMaskQueue, false);
        } else {
            addBuf(m_phase2HwQueue, false);
            addBuf(m_phase2SwQueue, false);
            addBuf(m_phase2AlphaMaskQueue, false);
            addBuf(m_alphaBlendQueue, false);
        }
    }

    if (count > 0) {
        const D3D12_BARRIER_GROUP group{
            .Type = D3D12_BARRIER_TYPE_BUFFER,
            .NumBarriers = count,
            .pBufferBarriers = barriers,
        };
        commandList->Barrier(1, &group);
    }
}

void EternaPolyCulling::TransitionHzbMipsToSrv(ID3D12GraphicsCommandList10* commandList, HzbPyramid& hzb) {
    std::vector<D3D12_TEXTURE_BARRIER> barriers;
    for (uint32_t m = 0; m < hzb.mipCount; ++m) {
        if (hzb.mipLayouts[m] == D3D12_BARRIER_LAYOUT_SHADER_RESOURCE) {
            continue;
        }
        const bool fromUndefined = (hzb.mipLayouts[m] == D3D12_BARRIER_LAYOUT_UNDEFINED);
        barriers.push_back(D3D12_TEXTURE_BARRIER{
            .SyncBefore = fromUndefined ? D3D12_BARRIER_SYNC_NONE : D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = fromUndefined ? D3D12_BARRIER_ACCESS_NO_ACCESS : D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            .LayoutBefore = hzb.mipLayouts[m],
            .LayoutAfter = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            .pResource = hzb.allocation->GetResource(),
            .Subresources = {
                .IndexOrFirstMipLevel = m,
                .NumMipLevels = 1,
                .FirstArraySlice = 0,
                .NumArraySlices = 1,
                .FirstPlane = 0,
                .NumPlanes = 1,
            },
            .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
        });
        hzb.mipLayouts[m] = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
    }
    if (!barriers.empty()) {
        const D3D12_BARRIER_GROUP group{
            .Type = D3D12_BARRIER_TYPE_TEXTURE,
            .NumBarriers = static_cast<UINT32>(barriers.size()),
            .pTextureBarriers = barriers.data(),
        };
        commandList->Barrier(1, &group);
    }
}

void EternaPolyCulling::ExecutePhase1Cull(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    const EternaPolyScene& scene) {
    if (!m_initialized) {
        return;
    }

    HzbPyramid& prevHzb = m_hzbPyramids[1u - m_currHzbIdx];
    TransitionHzbMipsToSrv(commandList, prevHzb);

    // Ensure Draw Queues from previous frame are back in UAV access for Phase 1 & Phase 2 writes (single batched Barrier)
    if (m_visibleClustersInSrv) {
        TransitionAllDrawQueuesToUav(commandList);
    }
    TransitionIndirectArgs(commandList, false);

    commandList->SetComputeRootSignature(rootSignature);

    // 1. Clear frame counters and page requests
    commandList->SetPipelineState(m_clearFramePso.Get());
    SetCullRootConstants(commandList, scene, scene.GetTotalPages(), m_phase2Instances.uavIndex, prevHzb.fullSrvIndex);
    const uint32_t clearCount = std::max(scene.GetTotalPages(), static_cast<uint32_t>(kCounterSlotCount));
    commandList->Dispatch((clearCount + 63u) / 64u, 1, 1);
    EmitUavBufferBarriers(commandList, {
        m_countersBuffer.allocation->GetResource(),
        scene.GetPageRequestsResource(),
    });

    // 2. Instance culling -> BvhQueueA or Phase2Instances
    commandList->SetPipelineState(m_instanceCullPso.Get());
    SetCullRootConstants(commandList, scene, m_queueTableCbvIndices[kTableNoReset], m_phase2Instances.uavIndex, prevHzb.fullSrvIndex);
    const uint32_t instGroups = (scene.GetInstanceCount() + 63u) / 64u;
    if (instGroups > 0u) {
        commandList->Dispatch(instGroups, 1, 1);
    }
    EmitUavBufferBarriers(commandList, {
        m_countersBuffer.allocation->GetResource(),
        m_bvhQueueA.allocation->GetResource(),
        m_phase2Instances.allocation->GetResource(),
    });

    // Build indirect dispatch args for BvhQueueA
    commandList->SetPipelineState(m_buildIndirectArgsPso.Get());
    SetCullRootConstants(commandList, scene, m_queueTableCbvIndices[kTableNoReset], m_phase2Instances.uavIndex, prevHzb.fullSrvIndex);
    commandList->Dispatch(1, 1, 1);
    TransitionIndirectArgs(commandList, true);

    // 3. Ping-pong breadth-first BVH traversal
    const uint32_t bfsSteps = std::max(1u, scene.GetMaxBvhTreeDepth());
    ID3D12Resource* indirectRes = m_indirectArgsBuffer.allocation->GetResource();

    for (uint32_t step = 0; step < bfsSteps; ++step) {
        const bool isB = (step & 1u) != 0u;
        const QueueTableVariant bvhVariant = isB ? kTablePhase1BvhB2A : kTablePhase1BvhA2B;
        const QueueTableVariant resetVariant = isB ? kTableResetBvhBCounter : kTableResetBvhACounter;
        const uint64_t argOffset = (isB ? kIndirectBvhB : kIndirectBvhA) * 16ull;

        commandList->SetPipelineState(m_bvhTraversePso.Get());
        SetCullRootConstants(commandList, scene, m_queueTableCbvIndices[bvhVariant], m_phase2Instances.uavIndex, prevHzb.fullSrvIndex);
        commandList->ExecuteIndirect(m_dispatchCmdSig.Get(), 1, indirectRes, argOffset, nullptr, 0);

        {
            D3D12_BUFFER_BARRIER barriers[6]{};
            uint32_t count = 0;
            auto addUav = [&](ID3D12Resource* res) {
                if (res) {
                    barriers[count++] = D3D12_BUFFER_BARRIER{
                        .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        .pResource = res,
                        .Offset = 0,
                        .Size = UINT64_MAX,
                    };
                }
            };
            addUav(m_countersBuffer.allocation->GetResource());
            addUav(isB ? m_bvhQueueA.allocation->GetResource() : m_bvhQueueB.allocation->GetResource());
            addUav(m_candidateGroups.allocation->GetResource());
            addUav(m_phase2BvhQueue.allocation->GetResource());
            if (m_indirectInArgState) {
                barriers[count++] = D3D12_BUFFER_BARRIER{
                    .SyncBefore = D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                    .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    .AccessBefore = D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
                    .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    .pResource = m_indirectArgsBuffer.allocation->GetResource(),
                    .Offset = 0,
                    .Size = UINT64_MAX,
                };
                m_indirectInArgState = false;
            }
            const D3D12_BARRIER_GROUP group{
                .Type = D3D12_BARRIER_TYPE_BUFFER,
                .NumBarriers = count,
                .pBufferBarriers = barriers,
            };
            commandList->Barrier(1, &group);
        }
        commandList->SetPipelineState(m_buildIndirectArgsPso.Get());
        SetCullRootConstants(commandList, scene, m_queueTableCbvIndices[resetVariant], m_phase2Instances.uavIndex, prevHzb.fullSrvIndex);
        commandList->Dispatch(1, 1, 1);
        TransitionIndirectArgs(commandList, true);
    }

    // 4. Group cut + cluster frustum/cone/HZB/SW-HW classify
    commandList->SetPipelineState(m_groupCutPso.Get());
    SetCullRootConstants(commandList, scene, m_queueTableCbvIndices[kTablePhase1GroupCut], m_phase2Clusters.uavIndex, prevHzb.fullSrvIndex);
    commandList->ExecuteIndirect(m_dispatchCmdSig.Get(), 1, indirectRes, kIndirectGroupCut * 16ull, nullptr, 0);

    EmitUavBufferBarriers(commandList, {
        m_countersBuffer.allocation->GetResource(),
        m_visibleClustersBuffer.allocation->GetResource(),
        m_phase1HwQueue.allocation->GetResource(),
        m_phase1SwQueue.allocation->GetResource(),
        m_phase1AlphaMaskQueue.allocation->GetResource(),
        m_phase2Clusters.allocation->GetResource(),
        m_alphaBlendQueue.allocation->GetResource(),
    });

    TransitionIndirectArgs(commandList, false);
    commandList->SetPipelineState(m_buildIndirectArgsPso.Get());
    SetCullRootConstants(commandList, scene, m_queueTableCbvIndices[kTableNoReset], m_phase2Clusters.uavIndex, prevHzb.fullSrvIndex);
    commandList->Dispatch(1, 1, 1);
    TransitionIndirectArgs(commandList, true);

    TransitionDrawQueuesForPhase(commandList, 0u, true);
}

void EternaPolyCulling::PrepareCurrHzbMip0ForWrite(ID3D12GraphicsCommandList10* commandList) {
    HzbPyramid& currHzb = m_hzbPyramids[m_currHzbIdx];
    if (currHzb.mipLayouts.empty() || currHzb.mipLayouts[0] == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS) {
        return;
    }
    const bool fromUndefined = (currHzb.mipLayouts[0] == D3D12_BARRIER_LAYOUT_UNDEFINED);
    const D3D12_TEXTURE_BARRIER barrier{
        .SyncBefore = fromUndefined ? D3D12_BARRIER_SYNC_NONE : D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        .AccessBefore = fromUndefined ? D3D12_BARRIER_ACCESS_NO_ACCESS : D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        .LayoutBefore = currHzb.mipLayouts[0],
        .LayoutAfter = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        .pResource = currHzb.allocation->GetResource(),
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
    currHzb.mipLayouts[0] = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
}

uint32_t EternaPolyCulling::PrepareCurrHzbMipsForFusedResolve(ID3D12GraphicsCommandList10* commandList) {
    HzbPyramid& currHzb = m_hzbPyramids[m_currHzbIdx];
    if (currHzb.mipCount <= 1u) {
        PrepareCurrHzbMip0ForWrite(commandList);
        return 0u;
    }

    std::vector<uint32_t> mipWidths(currHzb.mipCount, 1u);
    std::vector<uint32_t> mipHeights(currHzb.mipCount, 1u);
    mipWidths[0] = currHzb.width;
    mipHeights[0] = currHzb.height;
    for (uint32_t m = 1; m < currHzb.mipCount; ++m) {
        mipWidths[m] = std::max(1u, mipWidths[m - 1u] >> 1u);
        mipHeights[m] = std::max(1u, mipHeights[m - 1u] >> 1u);
    }

    uint32_t dstMipCount = 1u;
    for (uint32_t k = 1u; k < 4u && (1u + k) < currHzb.mipCount; ++k) {
        const uint32_t prevW = mipWidths[k];
        const uint32_t prevH = mipHeights[k];
        const uint32_t tileSize = 16u >> (k - 1u); // 16, 8, 4
        const bool oddCrossX = (prevW > 1u) && ((prevW & 1u) != 0u) && ((prevW % tileSize) == 1u);
        const bool oddCrossY = (prevH > 1u) && ((prevH & 1u) != 0u) && ((prevH % tileSize) == 1u);
        if (oddCrossX || oddCrossY) {
            break;
        }
        ++dstMipCount;
    }

    D3D12_TEXTURE_BARRIER barriers[5]{};
    UINT32 count = 0;
    const uint32_t totalMips = 1u + dstMipCount;
    for (uint32_t m = 0; m < totalMips; ++m) {
        if (currHzb.mipLayouts[m] == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS) {
            continue;
        }
        const bool fromUndefined = (currHzb.mipLayouts[m] == D3D12_BARRIER_LAYOUT_UNDEFINED);
        barriers[count++] = D3D12_TEXTURE_BARRIER{
            .SyncBefore = fromUndefined ? D3D12_BARRIER_SYNC_NONE : D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = fromUndefined ? D3D12_BARRIER_ACCESS_NO_ACCESS : D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .LayoutBefore = currHzb.mipLayouts[m],
            .LayoutAfter = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            .pResource = currHzb.allocation->GetResource(),
            .Subresources = {
                .IndexOrFirstMipLevel = m,
                .NumMipLevels = 1,
                .FirstArraySlice = 0,
                .NumArraySlices = 1,
                .FirstPlane = 0,
                .NumPlanes = 1,
            },
            .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
        };
        currHzb.mipLayouts[m] = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    }
    if (count > 0) {
        const D3D12_BARRIER_GROUP group{
            .Type = D3D12_BARRIER_TYPE_TEXTURE,
            .NumBarriers = count,
            .pTextureBarriers = barriers,
        };
        commandList->Barrier(1, &group);
    }
    return dstMipCount;
}

void EternaPolyCulling::FinalizeCurrHzbMipsAfterFusedResolve(ID3D12GraphicsCommandList10* commandList, uint32_t dstMipCount) {
    HzbPyramid& currHzb = m_hzbPyramids[m_currHzbIdx];
    const uint32_t totalMips = std::min(currHzb.mipCount, 1u + dstMipCount);
    D3D12_TEXTURE_BARRIER barriers[5]{};
    UINT32 count = 0;
    for (uint32_t m = 0; m < totalMips; ++m) {
        if (currHzb.mipLayouts[m] == D3D12_BARRIER_LAYOUT_SHADER_RESOURCE) {
            continue;
        }
        barriers[count++] = D3D12_TEXTURE_BARRIER{
            .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
            .LayoutBefore = currHzb.mipLayouts[m],
            .LayoutAfter = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
            .pResource = currHzb.allocation->GetResource(),
            .Subresources = {
                .IndexOrFirstMipLevel = m,
                .NumMipLevels = 1,
                .FirstArraySlice = 0,
                .NumArraySlices = 1,
                .FirstPlane = 0,
                .NumPlanes = 1,
            },
            .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
        };
        currHzb.mipLayouts[m] = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
    }
    if (count > 0) {
        const D3D12_BARRIER_GROUP group{
            .Type = D3D12_BARRIER_TYPE_TEXTURE,
            .NumBarriers = count,
            .pTextureBarriers = barriers,
        };
        commandList->Barrier(1, &group);
    }
}

void EternaPolyCulling::BuildCurrHzbPyramid(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    uint32_t startBaseMip) {
    HzbPyramid& currHzb = m_hzbPyramids[m_currHzbIdx];
    if (currHzb.mipCount == 0 || startBaseMip + 1u >= currHzb.mipCount) {
        return;
    }

    // Batch srcMip -> SRV (if needed) and mips (startBaseMip+1)..mipCount-1 -> UAV in a single Barrier() call.
    {
        std::vector<D3D12_TEXTURE_BARRIER> barriers;
        barriers.reserve(currHzb.mipCount);

        if (currHzb.mipLayouts[startBaseMip] != D3D12_BARRIER_LAYOUT_SHADER_RESOURCE) {
            barriers.push_back(D3D12_TEXTURE_BARRIER{
                .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                .LayoutBefore = currHzb.mipLayouts[startBaseMip],
                .LayoutAfter = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                .pResource = currHzb.allocation->GetResource(),
                .Subresources = {
                    .IndexOrFirstMipLevel = startBaseMip,
                    .NumMipLevels = 1,
                    .FirstArraySlice = 0,
                    .NumArraySlices = 1,
                    .FirstPlane = 0,
                    .NumPlanes = 1,
                },
                .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
            });
            currHzb.mipLayouts[startBaseMip] = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
        }

        for (uint32_t m = startBaseMip + 1u; m < currHzb.mipCount; ++m) {
            if (currHzb.mipLayouts[m] == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS) {
                continue;
            }
            const bool fromUndefined = (currHzb.mipLayouts[m] == D3D12_BARRIER_LAYOUT_UNDEFINED);
            barriers.push_back(D3D12_TEXTURE_BARRIER{
                .SyncBefore = fromUndefined ? D3D12_BARRIER_SYNC_NONE : D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                .AccessBefore = fromUndefined ? D3D12_BARRIER_ACCESS_NO_ACCESS : D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                .LayoutBefore = currHzb.mipLayouts[m],
                .LayoutAfter = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                .pResource = currHzb.allocation->GetResource(),
                .Subresources = {
                    .IndexOrFirstMipLevel = m,
                    .NumMipLevels = 1,
                    .FirstArraySlice = 0,
                    .NumArraySlices = 1,
                    .FirstPlane = 0,
                    .NumPlanes = 1,
                },
                .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
            });
            currHzb.mipLayouts[m] = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
        }

        if (!barriers.empty()) {
            const D3D12_BARRIER_GROUP group{
                .Type = D3D12_BARRIER_TYPE_TEXTURE,
                .NumBarriers = static_cast<UINT32>(barriers.size()),
                .pTextureBarriers = barriers.data(),
            };
            commandList->Barrier(1, &group);
        }
    }

    // Precompute exact mip dimensions.
    std::vector<uint32_t> mipWidths(currHzb.mipCount, 1u);
    std::vector<uint32_t> mipHeights(currHzb.mipCount, 1u);
    mipWidths[0] = currHzb.width;
    mipHeights[0] = currHzb.height;
    for (uint32_t m = 1; m < currHzb.mipCount; ++m) {
        mipWidths[m] = std::max(1u, mipWidths[m - 1u] >> 1u);
        mipHeights[m] = std::max(1u, mipHeights[m - 1u] >> 1u);
    }

    commandList->SetComputeRootSignature(rootSignature);
    commandList->SetPipelineState(m_hzbDownsamplePso.Get());

    uint32_t baseMip = startBaseMip;
    while (baseMip + 1u < currHzb.mipCount) {
        uint32_t batchCount = 1u;
        for (uint32_t k = 1u; k < 4u && (baseMip + 1u + k) < currHzb.mipCount; ++k) {
            const uint32_t prevW = mipWidths[baseMip + k];
            const uint32_t prevH = mipHeights[baseMip + k];
            const uint32_t tileSize = 16u >> (k - 1u); // 16, 8, 4
            const bool oddCrossX = (prevW > 1u) && ((prevW & 1u) != 0u) && ((prevW % tileSize) == 1u);
            const bool oddCrossY = (prevH > 1u) && ((prevH & 1u) != 0u) && ((prevH % tileSize) == 1u);
            if (oddCrossX || oddCrossY) {
                break;
            }
            ++batchCount;
        }

        const uint32_t m0 = baseMip + 1u;
        const uint32_t m1 = (batchCount >= 2u) ? (baseMip + 2u) : 0u;
        const uint32_t m2 = (batchCount >= 3u) ? (baseMip + 3u) : 0u;
        const uint32_t m3 = (batchCount >= 4u) ? (baseMip + 4u) : 0u;

        const EternaPolyHzbRootConstants rc{
            .srcSrvIndex = currHzb.mipSrvIndices[baseMip],
            .dstUav0 = currHzb.mipUavIndices[m0],
            .dstUav1 = (batchCount >= 2u) ? currHzb.mipUavIndices[m1] : 0u,
            .dstUav2 = (batchCount >= 3u) ? currHzb.mipUavIndices[m2] : 0u,
            .dstUav3 = (batchCount >= 4u) ? currHzb.mipUavIndices[m3] : 0u,
            .srcWidth = mipWidths[baseMip],
            .srcHeight = mipHeights[baseMip],
            .mipCountInBatch = batchCount,
            .dstW0 = mipWidths[m0],
            .dstH0 = mipHeights[m0],
            .dstW1 = (batchCount >= 2u) ? mipWidths[m1] : 0u,
            .dstH1 = (batchCount >= 2u) ? mipHeights[m1] : 0u,
            .dstW2 = (batchCount >= 3u) ? mipWidths[m2] : 0u,
            .dstH2 = (batchCount >= 3u) ? mipHeights[m2] : 0u,
            .dstW3 = (batchCount >= 4u) ? mipWidths[m3] : 0u,
            .dstH3 = m_pointClampSamplerIndex,
        };
        commandList->SetComputeRoot32BitConstants(0, 16, &rc, 0);
        commandList->Dispatch((mipWidths[m0] + 15u) / 16u, (mipHeights[m0] + 15u) / 16u, 1);

        // Transition this batch's output mips from UAV -> SRV in one batched Barrier call.
        D3D12_TEXTURE_BARRIER toSrvBarriers[4]{};
        for (uint32_t k = 0; k < batchCount; ++k) {
            const uint32_t dstMip = baseMip + 1u + k;
            toSrvBarriers[k] = D3D12_TEXTURE_BARRIER{
                .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                .LayoutBefore = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
                .LayoutAfter = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE,
                .pResource = currHzb.allocation->GetResource(),
                .Subresources = {
                    .IndexOrFirstMipLevel = dstMip,
                    .NumMipLevels = 1,
                    .FirstArraySlice = 0,
                    .NumArraySlices = 1,
                    .FirstPlane = 0,
                    .NumPlanes = 1,
                },
                .Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE,
            };
            currHzb.mipLayouts[dstMip] = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
        }
        const D3D12_BARRIER_GROUP toSrvGroup{
            .Type = D3D12_BARRIER_TYPE_TEXTURE,
            .NumBarriers = batchCount,
            .pTextureBarriers = toSrvBarriers,
        };
        commandList->Barrier(1, &toSrvGroup);

        baseMip += batchCount;
    }
}

void EternaPolyCulling::ExecutePhase2Cull(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12RootSignature* rootSignature,
    const EternaPolyScene& scene,
    GpuProfiler* profiler) {
    if (!m_initialized) {
        return;
    }

    HzbPyramid& currHzb = m_hzbPyramids[m_currHzbIdx];
    TransitionHzbMipsToSrv(commandList, currHzb);

    // Transition VisibleClusters and Counters back to UAV for Phase 2 writes
    if (m_visibleClustersInSrv || m_countersInSrv) {
        D3D12_BUFFER_BARRIER toUav[2]{};
        UINT32 countBarriers = 0;
        if (m_visibleClustersInSrv) {
            toUav[countBarriers++] = D3D12_BUFFER_BARRIER{
                .SyncBefore = D3D12_BARRIER_SYNC_ALL_SHADING,
                .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                .AccessBefore = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                .pResource = m_visibleClustersBuffer.allocation->GetResource(),
                .Offset = 0,
                .Size = UINT64_MAX,
            };
            m_visibleClustersInSrv = false;
        }
        if (m_countersInSrv) {
            toUav[countBarriers++] = D3D12_BUFFER_BARRIER{
                .SyncBefore = D3D12_BARRIER_SYNC_ALL_SHADING,
                .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                .AccessBefore = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
                .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                .pResource = m_countersBuffer.allocation->GetResource(),
                .Offset = 0,
                .Size = UINT64_MAX,
            };
            m_countersInSrv = false;
        }
        const D3D12_BARRIER_GROUP group{
            .Type = D3D12_BARRIER_TYPE_BUFFER,
            .NumBarriers = countBarriers,
            .pBufferBarriers = toUav,
        };
        commandList->Barrier(1, &group);
    }
    TransitionIndirectArgs(commandList, false);

    commandList->SetComputeRootSignature(rootSignature);
    ID3D12Resource* indirectRes = m_indirectArgsBuffer.allocation->GetResource();

    // 1. Reset BVH/CandidateGroup counters AND write indirect args for Phase2Instances & Phase2Clusters in one dispatch.
    commandList->SetPipelineState(m_resetPhase2QueuesPso.Get());
    SetCullRootConstants(commandList, scene, m_queueTableCbvIndices[kTableNoReset], m_phase2Instances.uavIndex, currHzb.fullSrvIndex);
    commandList->Dispatch(1, 1, 1);
    TransitionIndirectArgs(commandList, true);

    // 2. Test Phase 1 HZB-occluded clusters against Phase 1 HZB -> Phase 2 draw queues
    commandList->SetPipelineState(m_phase2ClusterCullPso.Get());
    SetCullRootConstants(commandList, scene, m_queueTableCbvIndices[kTablePhase2GroupCut], m_phase2Clusters.uavIndex, currHzb.fullSrvIndex);
    commandList->ExecuteIndirect(m_dispatchCmdSig.Get(), 1, indirectRes, kIndirectPhase2Clusters * 16ull, nullptr, 0);

    // 3. Test Phase 1 HZB-occluded instances -> appends root BVH nodes to Phase2BvhQueue
    commandList->SetPipelineState(m_phase2InstanceCullPso.Get());
    {
        const EternaPolyCullRootConstants p2InstRc{
            .eternaPolyCbvIndex = m_currentCbvIndex,
            .instancesSrvIndex = scene.GetInstancesSrvIndex(),
            .primInfoSrvIndex = scene.GetPrimInfoSrvIndex(),
            .bvhNodesSrvIndex = scene.GetBvhNodesSrvIndex(),
            .groupsSrvIndex = scene.GetGroupsSrvIndex(),
            .clustersSrvIndex = scene.GetClustersSrvIndex(),
            .pageTableSrvIndex = scene.GetPageTableSrvIndex(),
            .groupResidencySrvIndex = scene.GetGroupResidencySrvIndex(),
            .pageRequestsUavIndex = scene.GetPageRequestsUavIndex(),
            .countersUavIndex = m_countersBuffer.uavIndex,
            .queueAUavIndex = m_phase2BvhQueue.uavIndex,
            .queueBUavIndex = m_bvhQueueB.uavIndex,
            .candidateGroupsUavIndex = m_candidateGroups.uavIndex,
            .phase2ItemsUavIndex = m_phase2Instances.uavIndex,
            .auxUavIndex = m_queueTableCbvIndices[kTableNoReset],
            .hzbSrvIndex = currHzb.fullSrvIndex,
        };
        commandList->SetComputeRoot32BitConstants(0, 16, &p2InstRc, 0);
    }
    commandList->ExecuteIndirect(m_dispatchCmdSig.Get(), 1, indirectRes, kIndirectPhase2Instances * 16ull, nullptr, 0);

    EmitUavBufferBarriers(commandList, {
        m_countersBuffer.allocation->GetResource(),
        m_phase2BvhQueue.allocation->GetResource(),
    });

    // 4. Build indirect arg for Phase2BvhQueue -> INDIRECT_BVH_A
    TransitionIndirectArgs(commandList, false);
    commandList->SetPipelineState(m_buildPhase2BvhArgPso.Get());
    SetCullRootConstants(commandList, scene, m_queueTableCbvIndices[kTablePhase2BvhInit], m_phase2Instances.uavIndex, currHzb.fullSrvIndex);
    commandList->Dispatch(1, 1, 1);
    TransitionIndirectArgs(commandList, true);

    // Step 0 of Phase 2 BVH: read Phase2BvhQueue -> write QueueA
    commandList->SetPipelineState(m_bvhTraversePso.Get());
    SetCullRootConstants(commandList, scene, m_queueTableCbvIndices[kTablePhase2BvhInit], m_phase2Instances.uavIndex, currHzb.fullSrvIndex);
    commandList->ExecuteIndirect(m_dispatchCmdSig.Get(), 1, indirectRes, kIndirectBvhA * 16ull, nullptr, 0);

    EmitUavBufferBarriers(commandList, {
        m_countersBuffer.allocation->GetResource(),
        m_bvhQueueA.allocation->GetResource(),
        m_candidateGroups.allocation->GetResource(),
    });
    TransitionIndirectArgs(commandList, false);
    commandList->SetPipelineState(m_buildIndirectArgsPso.Get());
    SetCullRootConstants(commandList, scene, m_queueTableCbvIndices[kTableNoReset], m_phase2Instances.uavIndex, currHzb.fullSrvIndex);
    commandList->Dispatch(1, 1, 1);
    TransitionIndirectArgs(commandList, true);

    // Remaining Phase 2 BFS steps: ping-pong QueueA <-> QueueB
    const uint32_t bfsSteps = std::max(1u, scene.GetMaxBvhTreeDepth());
    for (uint32_t step = 0; step < bfsSteps; ++step) {
        const bool isB = (step & 1u) != 0u;
        const QueueTableVariant bvhVariant = isB ? kTablePhase2BvhB2A : kTablePhase2BvhA2B;
        const QueueTableVariant resetVariant = isB ? kTableResetBvhBCounter : kTableResetBvhACounter;
        const uint64_t argOffset = (isB ? kIndirectBvhB : kIndirectBvhA) * 16ull;

        commandList->SetPipelineState(m_bvhTraversePso.Get());
        SetCullRootConstants(commandList, scene, m_queueTableCbvIndices[bvhVariant], m_phase2Instances.uavIndex, currHzb.fullSrvIndex);
        commandList->ExecuteIndirect(m_dispatchCmdSig.Get(), 1, indirectRes, argOffset, nullptr, 0);

        {
            D3D12_BUFFER_BARRIER barriers[5]{};
            uint32_t count = 0;
            auto addUav = [&](ID3D12Resource* res) {
                if (res) {
                    barriers[count++] = D3D12_BUFFER_BARRIER{
                        .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                        .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                        .pResource = res,
                        .Offset = 0,
                        .Size = UINT64_MAX,
                    };
                }
            };
            addUav(m_countersBuffer.allocation->GetResource());
            addUav(isB ? m_bvhQueueA.allocation->GetResource() : m_bvhQueueB.allocation->GetResource());
            addUav(m_candidateGroups.allocation->GetResource());
            if (m_indirectInArgState) {
                barriers[count++] = D3D12_BUFFER_BARRIER{
                    .SyncBefore = D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
                    .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
                    .AccessBefore = D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
                    .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
                    .pResource = m_indirectArgsBuffer.allocation->GetResource(),
                    .Offset = 0,
                    .Size = UINT64_MAX,
                };
                m_indirectInArgState = false;
            }
            const D3D12_BARRIER_GROUP group{
                .Type = D3D12_BARRIER_TYPE_BUFFER,
                .NumBarriers = count,
                .pBufferBarriers = barriers,
            };
            commandList->Barrier(1, &group);
        }
        commandList->SetPipelineState(m_buildIndirectArgsPso.Get());
        SetCullRootConstants(commandList, scene, m_queueTableCbvIndices[resetVariant], m_phase2Instances.uavIndex, currHzb.fullSrvIndex);
        commandList->Dispatch(1, 1, 1);
        TransitionIndirectArgs(commandList, true);
    }

    // 5. Phase 2 Group Cut
    commandList->SetPipelineState(m_groupCutPso.Get());
    SetCullRootConstants(commandList, scene, m_queueTableCbvIndices[kTablePhase2GroupCut], m_phase2Clusters.uavIndex, currHzb.fullSrvIndex);
    commandList->ExecuteIndirect(m_dispatchCmdSig.Get(), 1, indirectRes, kIndirectGroupCut * 16ull, nullptr, 0);

    EmitUavBufferBarriers(commandList, {
        m_countersBuffer.allocation->GetResource(),
        m_visibleClustersBuffer.allocation->GetResource(),
        m_phase2HwQueue.allocation->GetResource(),
        m_phase2SwQueue.allocation->GetResource(),
        m_phase2AlphaMaskQueue.allocation->GetResource(),
        m_alphaBlendQueue.allocation->GetResource(),
    });

    TransitionIndirectArgs(commandList, false);
    commandList->SetPipelineState(m_buildIndirectArgsPso.Get());
    SetCullRootConstants(commandList, scene, m_queueTableCbvIndices[kTableNoReset], m_phase2Clusters.uavIndex, currHzb.fullSrvIndex);
    commandList->Dispatch(1, 1, 1);
    TransitionIndirectArgs(commandList, true);

    TransitionDrawQueuesForPhase(commandList, 1u, true);

    ID3D12Resource* blendQueueRes = m_alphaBlendQueue.allocation->GetResource();
    if (profiler) {
        profiler->Timestamp(commandList, GpuProfiler::SlotAfterCull2);
    }

    m_radixSort.Sort(
        commandList,
        m_dispatchCmdSig.Get(),
        m_currentCbvIndex,
        m_countersBuffer.srvIndex,
        m_alphaBlendQueue.uavIndex,
        blendQueueRes,
        m_visibleClustersBuffer.srvIndex,
        scene.GetClustersSrvIndex(),
        scene.GetInstancesSrvIndex(),
        scene.GetMaxAlphaBlendClusters());

    const D3D12_BUFFER_BARRIER toDrawBarrier{
        .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        .SyncAfter = D3D12_BARRIER_SYNC_ALL_SHADING,
        .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
        .AccessAfter = D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        .pResource = blendQueueRes,
        .Offset = 0,
        .Size = UINT64_MAX,
    };
    const D3D12_BARRIER_GROUP toDrawGroup{
        .Type = D3D12_BARRIER_TYPE_BUFFER,
        .NumBarriers = 1,
        .pBufferBarriers = &toDrawBarrier,
    };
    commandList->Barrier(1, &toDrawGroup);

    if (profiler) {
        profiler->Timestamp(commandList, GpuProfiler::SlotAfterRadixSort);
    }
}

void EternaPolyCulling::EndFrame(
    ID3D12GraphicsCommandList10* commandList,
    uint32_t backBufferIndex,
    const Camera& camera) {
    const uint32_t slot = backBufferIndex % kFrameCount;
    if (m_countersBuffer.allocation && m_statsReadbackAlloc[slot]) {
        ID3D12Resource* cntRes = m_countersBuffer.allocation->GetResource();
        ID3D12Resource* rbRes = m_statsReadbackAlloc[slot]->GetResource();
        const bool usedOnce = m_statsReadbackUsedOnce[slot];

        const D3D12_BARRIER_SYNC cntSyncBefore = m_countersInSrv
            ? D3D12_BARRIER_SYNC_ALL_SHADING
            : D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        const D3D12_BARRIER_ACCESS cntAccessBefore = m_countersInSrv
            ? D3D12_BARRIER_ACCESS_SHADER_RESOURCE
            : D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;

        const D3D12_BUFFER_BARRIER pre[2] = {
            {
                .SyncBefore = cntSyncBefore,
                .SyncAfter = D3D12_BARRIER_SYNC_COPY,
                .AccessBefore = cntAccessBefore,
                .AccessAfter = D3D12_BARRIER_ACCESS_COPY_SOURCE,
                .pResource = cntRes,
                .Offset = 0,
                .Size = UINT64_MAX,
            },
            {
                .SyncBefore = usedOnce ? D3D12_BARRIER_SYNC_COPY : D3D12_BARRIER_SYNC_NONE,
                .SyncAfter = D3D12_BARRIER_SYNC_COPY,
                .AccessBefore = usedOnce ? D3D12_BARRIER_ACCESS_COPY_DEST : D3D12_BARRIER_ACCESS_NO_ACCESS,
                .AccessAfter = D3D12_BARRIER_ACCESS_COPY_DEST,
                .pResource = rbRes,
                .Offset = 0,
                .Size = UINT64_MAX,
            },
        };
        const D3D12_BARRIER_GROUP preGroup{
            .Type = D3D12_BARRIER_TYPE_BUFFER,
            .NumBarriers = 2,
            .pBufferBarriers = pre,
        };
        commandList->Barrier(1, &preGroup);

        commandList->CopyBufferRegion(rbRes, 0, cntRes, 0, static_cast<uint64_t>(kCounterSlotCount) * sizeof(uint32_t));

        const D3D12_BUFFER_BARRIER post{
            .SyncBefore = D3D12_BARRIER_SYNC_COPY,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = D3D12_BARRIER_ACCESS_COPY_SOURCE,
            .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .pResource = cntRes,
            .Offset = 0,
            .Size = UINT64_MAX,
        };
        const D3D12_BARRIER_GROUP postGroup{
            .Type = D3D12_BARRIER_TYPE_BUFFER,
            .NumBarriers = 1,
            .pBufferBarriers = &post,
        };
        commandList->Barrier(1, &postGroup);
        m_countersInSrv = false;
        m_statsReadbackValid[slot] = true;
        m_statsReadbackUsedOnce[slot] = true;
    }

    const DirectX::XMMATRIX viewMat = camera.GetViewMatrix();
    const DirectX::XMMATRIX projMat = camera.GetProjectionMatrix();
    const DirectX::XMMATRIX vpMat = DirectX::XMMatrixMultiply(viewMat, projMat);
    DirectX::XMFLOAT4X4 projFloat{};
    DirectX::XMStoreFloat4x4(&projFloat, projMat);

    DirectX::XMStoreFloat4x4(&m_prevViewProj, vpMat);
    DirectX::XMStoreFloat4x4(&m_prevView, viewMat);
    m_prevProj00 = projFloat.m[0][0];
    m_prevProj11 = projFloat.m[1][1];
    m_prevZNear = projFloat.m[3][2];
    m_hasValidPrevHzb = true;
    m_currHzbIdx = 1u - m_currHzbIdx;
}

void EternaPolyCulling::Shutdown(Dx12Context& dx12) {
    m_clearFramePso.Reset();
    m_resetPhase2QueuesPso.Reset();
    m_instanceCullPso.Reset();
    m_phase2InstanceCullPso.Reset();
    m_bvhTraversePso.Reset();
    m_groupCutPso.Reset();
    m_phase2ClusterCullPso.Reset();
    m_radixSort.Shutdown(dx12);
    m_buildIndirectArgsPso.Reset();
    m_buildPhase2BvhArgPso.Reset();
    m_hzbDownsamplePso.Reset();
    m_dispatchCmdSig.Reset();
    m_dispatchMeshCmdSig.Reset();

    auto releaseBuf = [&dx12](GpuBuffer& buf) {
        if (buf.srvIndex != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(buf.srvIndex);
            buf.srvIndex = Dx12Context::kInvalidDescriptorIndex;
        }
        if (buf.uavIndex != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(buf.uavIndex);
            buf.uavIndex = Dx12Context::kInvalidDescriptorIndex;
        }
        buf.allocation.Reset();
    };

    releaseBuf(m_bvhQueueA);
    releaseBuf(m_bvhQueueB);
    releaseBuf(m_phase2BvhQueue);
    releaseBuf(m_candidateGroups);
    releaseBuf(m_phase2Instances);
    releaseBuf(m_phase2Clusters);
    releaseBuf(m_visibleClustersBuffer);
    releaseBuf(m_phase1HwQueue);
    releaseBuf(m_phase1SwQueue);
    releaseBuf(m_phase1AlphaMaskQueue);
    releaseBuf(m_phase2HwQueue);
    releaseBuf(m_phase2SwQueue);
    releaseBuf(m_phase2AlphaMaskQueue);
    releaseBuf(m_alphaBlendQueue);
    releaseBuf(m_countersBuffer);
    releaseBuf(m_indirectArgsBuffer);

    for (uint32_t i = 0; i < kFrameCount; ++i) {
        if (m_frameConstantsCbvIndices[i] != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(m_frameConstantsCbvIndices[i]);
            m_frameConstantsCbvIndices[i] = Dx12Context::kInvalidDescriptorIndex;
        }
        if (m_frameConstantsAlloc[i] && m_frameConstantsMapped[i]) {
            m_frameConstantsAlloc[i]->GetResource()->Unmap(0, nullptr);
            m_frameConstantsMapped[i] = nullptr;
        }
        m_frameConstantsAlloc[i].Reset();

        if (m_statsReadbackAlloc[i] && m_statsReadbackMapped[i]) {
            const D3D12_RANGE writtenRange{ 0, 0 };
            m_statsReadbackAlloc[i]->GetResource()->Unmap(0, &writtenRange);
            m_statsReadbackMapped[i] = nullptr;
        }
        m_statsReadbackAlloc[i].Reset();
        m_statsReadbackValid[i] = false;
        m_statsReadbackUsedOnce[i] = false;
    }

    for (uint32_t i = 0; i < kTableVariantCount; ++i) {
        if (m_queueTableCbvIndices[i] != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(m_queueTableCbvIndices[i]);
            m_queueTableCbvIndices[i] = Dx12Context::kInvalidDescriptorIndex;
        }
    }
    m_queueTablesAlloc.Reset();

    ReleaseHzbPyramids(dx12);
    m_currHzbIdx = 0;
    m_width = 0;
    m_height = 0;
    m_hasValidPrevHzb = false;
    m_indirectInArgState = false;
    m_visibleClustersInSrv = false;
    m_countersInSrv = false;
    m_lastStats = {};
    m_initialized = false;
}
