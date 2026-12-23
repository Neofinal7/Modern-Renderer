#include "EternaPolyRadixSort.hpp"

#include "Dx12Context.hpp"

#include <d3dx12.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <vector>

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
        std::fprintf(stderr, "[RADIX SORT ERROR] Failed to open shader: %s\n", filePath.string().c_str());
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size <= 0) {
        std::fprintf(stderr, "[RADIX SORT ERROR] Shader file is empty: %s\n", filePath.string().c_str());
        return false;
    }
    outBytes.resize(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(outBytes.data()), size)) {
        std::fprintf(stderr, "[RADIX SORT ERROR] Failed to read shader: %s\n", filePath.string().c_str());
        return false;
    }
    return true;
}

bool CreateComputePso(
    Dx12Context& dx12,
    const std::filesystem::path& csPath,
    const wchar_t* debugName,
    Microsoft::WRL::ComPtr<ID3D12PipelineState>& outPso) {
    std::vector<uint8_t> csBytes;
    if (!ReadShaderBytecode(csPath, csBytes)) {
        return false;
    }

    struct alignas(void*) ComputeStream {
        CD3DX12_PIPELINE_STATE_STREAM_ROOT_SIGNATURE pRootSignature;
        CD3DX12_PIPELINE_STATE_STREAM_CS CS;
    } stream{
        .pRootSignature = dx12.GetUniversalRootSignature(),
        .CS = D3D12_SHADER_BYTECODE{ csBytes.data(), csBytes.size() },
    };

    const D3D12_PIPELINE_STATE_STREAM_DESC streamDesc{
        .SizeInBytes = sizeof(stream),
        .pPipelineStateSubobjectStream = &stream,
    };
    const HRESULT hr = dx12.GetDevice()->CreatePipelineState(&streamDesc, IID_PPV_ARGS(&outPso));
    if (FAILED(hr)) {
        std::fprintf(stderr, "[RADIX SORT ERROR] CreatePipelineState failed (0x%08lX)\n", static_cast<unsigned long>(hr));
        return false;
    }
    outPso->SetName(debugName);
    return true;
}

bool CreateRwUavBuffer(
    Dx12Context& dx12,
    uint64_t byteSize,
    uint32_t numElements,
    uint32_t stride,
    bool rawByteAddress,
    const wchar_t* debugName,
    Microsoft::WRL::ComPtr<D3D12MA::Allocation>& outAlloc,
    uint32_t& outUavIndex) {
    D3D12MA::Allocator* allocator = dx12.GetAllocator();
    ID3D12Device16* device = dx12.GetDevice();
    if (!allocator || !device) {
        return false;
    }

    const D3D12_RESOURCE_DESC1 desc{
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
    const D3D12MA::ALLOCATION_DESC allocDesc{
        .Flags = D3D12MA::ALLOCATION_FLAG_NONE,
        .HeapType = D3D12_HEAP_TYPE_DEFAULT,
        .ExtraHeapFlags = D3D12_HEAP_FLAG_NONE,
        .CustomPool = nullptr,
        .pPrivateData = nullptr,
    };
    const HRESULT hr = allocator->CreateResource3(
        &allocDesc,
        &desc,
        D3D12_BARRIER_LAYOUT_UNDEFINED,
        nullptr,
        0,
        nullptr,
        &outAlloc,
        IID_NULL,
        nullptr);
    if (FAILED(hr)) {
        return false;
    }
    outAlloc->SetName(debugName);
    outAlloc->GetResource()->SetName(debugName);

    outUavIndex = dx12.AllocateBindlessSlot();
    if (outUavIndex == Dx12Context::kInvalidDescriptorIndex) {
        return false;
    }
    const D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{
        .Format = rawByteAddress ? DXGI_FORMAT_R32_TYPELESS : DXGI_FORMAT_UNKNOWN,
        .ViewDimension = D3D12_UAV_DIMENSION_BUFFER,
        .Buffer = {
            .FirstElement = 0,
            .NumElements = rawByteAddress ? static_cast<UINT>(byteSize / 4u) : numElements,
            .StructureByteStride = rawByteAddress ? 0u : stride,
            .CounterOffsetInBytes = 0,
            .Flags = rawByteAddress ? D3D12_BUFFER_UAV_FLAG_RAW : D3D12_BUFFER_UAV_FLAG_NONE,
        },
    };
    device->CreateUnorderedAccessView(outAlloc->GetResource(), nullptr, &uavDesc, dx12.GetBindlessCpuHandle(outUavIndex));
    return true;
}

void EmitUavBarriers(ID3D12GraphicsCommandList10* commandList, std::initializer_list<ID3D12Resource*> resources) {
    std::vector<D3D12_BUFFER_BARRIER> barriers;
    barriers.reserve(resources.size());
    for (ID3D12Resource* res : resources) {
        if (!res) {
            continue;
        }
        barriers.push_back(D3D12_BUFFER_BARRIER{
            .SyncBefore = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .SyncAfter = D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .AccessAfter = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .pResource = res,
            .Offset = 0,
            .Size = UINT64_MAX,
        });
    }
    if (!barriers.empty()) {
        const D3D12_BARRIER_GROUP group{
            .Type = D3D12_BARRIER_TYPE_BUFFER,
            .NumBarriers = static_cast<UINT32>(barriers.size()),
            .pBufferBarriers = barriers.data(),
        };
        commandList->Barrier(1, &group);
    }
}

} // namespace

EternaPolyRadixSort::~EternaPolyRadixSort() = default;

bool EternaPolyRadixSort::Initialize(Dx12Context& dx12, uint32_t maxCapacity) {
    Shutdown(dx12);

    if (!CreateBuffers(dx12, maxCapacity) || !CreatePipelines(dx12)) {
        Shutdown(dx12);
        return false;
    }

    m_indirectArgsInUav = false;
    m_indirectArgsFirstUse = true;
    m_initialized = true;
    return true;
}

void EternaPolyRadixSort::Shutdown(Dx12Context& dx12) {
    auto releaseBuf = [&](GpuBuffer& buf) {
        if (buf.uavIndex != Dx12Context::kInvalidDescriptorIndex) {
            dx12.FreeBindlessSlot(buf.uavIndex);
            buf.uavIndex = Dx12Context::kInvalidDescriptorIndex;
        }
        buf.allocation.Reset();
    };

    releaseBuf(m_keysA);
    releaseBuf(m_keysB);
    releaseBuf(m_valsA);
    releaseBuf(m_valsB);
    releaseBuf(m_histograms);
    releaseBuf(m_indirectArgs);

    m_buildArgsPso.Reset();
    m_singleBlockSortPso.Reset();
    m_buildKeysPso.Reset();
    m_histogramPso.Reset();
    m_scanBucketsPso.Reset();
    m_scatterPso.Reset();
    m_writeBackPso.Reset();

    m_indirectArgsInUav = false;
    m_indirectArgsFirstUse = true;
    m_initialized = false;
}

bool EternaPolyRadixSort::CreateBuffers(Dx12Context& dx12, uint32_t maxCapacity) {
    const uint32_t maxBlocks = (maxCapacity + kBlockSize - 1u) / kBlockSize;
    const uint64_t histCount = static_cast<uint64_t>(kRadixBuckets) * maxBlocks;

    return CreateRwUavBuffer(
               dx12, static_cast<uint64_t>(maxCapacity) * 8u, maxCapacity, 8u, false,
               L"EternaPolyRadixKeysA", m_keysA.allocation, m_keysA.uavIndex) &&
           CreateRwUavBuffer(
               dx12, static_cast<uint64_t>(maxCapacity) * 8u, maxCapacity, 8u, false,
               L"EternaPolyRadixKeysB", m_keysB.allocation, m_keysB.uavIndex) &&
           CreateRwUavBuffer(
               dx12, static_cast<uint64_t>(maxCapacity) * 4u, maxCapacity, 4u, false,
               L"EternaPolyRadixValsA", m_valsA.allocation, m_valsA.uavIndex) &&
           CreateRwUavBuffer(
               dx12, static_cast<uint64_t>(maxCapacity) * 4u, maxCapacity, 4u, false,
               L"EternaPolyRadixValsB", m_valsB.allocation, m_valsB.uavIndex) &&
           CreateRwUavBuffer(
               dx12, histCount * 4u, static_cast<uint32_t>(histCount), 4u, false,
               L"EternaPolyRadixHistograms", m_histograms.allocation, m_histograms.uavIndex) &&
           CreateRwUavBuffer(
               dx12, 48u, 12u, 4u, true,
               L"EternaPolyRadixIndirectArgs", m_indirectArgs.allocation, m_indirectArgs.uavIndex);
}

bool EternaPolyRadixSort::CreatePipelines(Dx12Context& dx12) {
    const std::filesystem::path shaderDir = GetExecutableDir() / L"shaders";
    return CreateComputePso(dx12, shaderDir / L"eterna_poly_radix_build_args.cs.dxil", L"EternaPolyRadixBuildArgsPSO", m_buildArgsPso) &&
           CreateComputePso(dx12, shaderDir / L"eterna_poly_radix_single_block.cs.dxil", L"EternaPolyRadixSingleBlockSortPSO", m_singleBlockSortPso) &&
           CreateComputePso(dx12, shaderDir / L"eterna_poly_radix_build_keys.cs.dxil", L"EternaPolyRadixBuildKeysPSO", m_buildKeysPso) &&
           CreateComputePso(dx12, shaderDir / L"eterna_poly_radix_histogram.cs.dxil", L"EternaPolyRadixHistogramPSO", m_histogramPso) &&
           CreateComputePso(dx12, shaderDir / L"eterna_poly_radix_scan_buckets.cs.dxil", L"EternaPolyRadixScanBucketsPSO", m_scanBucketsPso) &&
           CreateComputePso(dx12, shaderDir / L"eterna_poly_radix_scatter.cs.dxil", L"EternaPolyRadixScatterPSO", m_scatterPso) &&
           CreateComputePso(dx12, shaderDir / L"eterna_poly_radix_write_back.cs.dxil", L"EternaPolyRadixWriteBackPSO", m_writeBackPso);
}

void EternaPolyRadixSort::Sort(
    ID3D12GraphicsCommandList10* commandList,
    ID3D12CommandSignature* dispatchCmdSig,
    uint32_t eternaPolyCbvIndex,
    uint32_t countersSrvIndex,
    uint32_t blendQueueUavIndex,
    ID3D12Resource* blendQueueResource,
    uint32_t visibleClustersSrvIndex,
    uint32_t clustersSrvIndex,
    uint32_t instancesSrvIndex,
    uint32_t maxAlphaBlendClusters) {
    if (!m_initialized || !commandList || !dispatchCmdSig || maxAlphaBlendClusters <= 1u) {
        return;
    }

    ID3D12Resource* indirectRes = m_indirectArgs.allocation->GetResource();
    auto transitionIndirect = [&](bool toIndirectArg) {
        if (!m_indirectArgsFirstUse && m_indirectArgsInUav == !toIndirectArg) {
            return;
        }
        const D3D12_BARRIER_SYNC syncBefore = m_indirectArgsFirstUse
            ? D3D12_BARRIER_SYNC_NONE
            : (toIndirectArg ? D3D12_BARRIER_SYNC_COMPUTE_SHADING : D3D12_BARRIER_SYNC_EXECUTE_INDIRECT);
        const D3D12_BARRIER_ACCESS accessBefore = m_indirectArgsFirstUse
            ? D3D12_BARRIER_ACCESS_NO_ACCESS
            : (toIndirectArg ? D3D12_BARRIER_ACCESS_UNORDERED_ACCESS : D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT);
        const D3D12_BUFFER_BARRIER b{
            .SyncBefore = syncBefore,
            .SyncAfter = toIndirectArg ? D3D12_BARRIER_SYNC_EXECUTE_INDIRECT : D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            .AccessBefore = accessBefore,
            .AccessAfter = toIndirectArg ? D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT : D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            .pResource = indirectRes,
            .Offset = 0,
            .Size = UINT64_MAX,
        };
        const D3D12_BARRIER_GROUP g{
            .Type = D3D12_BARRIER_TYPE_BUFFER,
            .NumBarriers = 1,
            .pBufferBarriers = &b,
        };
        commandList->Barrier(1, &g);
        m_indirectArgsFirstUse = false;
        m_indirectArgsInUav = !toIndirectArg;
    };

    EternaPolyRadixSortRootConstants rc{
        .eternaPolyCbvIndex = eternaPolyCbvIndex,
        .countersSrvIndex = countersSrvIndex,
        .blendQueueUavIndex = blendQueueUavIndex,
        .visibleClustersSrvIndex = visibleClustersSrvIndex,
        .clustersSrvIndex = clustersSrvIndex,
        .instancesSrvIndex = instancesSrvIndex,
        .srcKeysUavIndex = m_keysA.uavIndex,
        .srcValsUavIndex = m_valsA.uavIndex,
        .dstKeysUavIndex = m_keysB.uavIndex,
        .dstValsUavIndex = m_valsB.uavIndex,
        .histogramsUavIndex = m_histograms.uavIndex,
        .sortIndirectArgsUavIndex = m_indirectArgs.uavIndex,
        .bitShift = 0u,
        .reserved = {},
    };

    // 1. Build indirect args:
    //    offset 0  = fastSortArgs   ((count > 1 && count <= 1024) ? 1 : 0)
    //    offset 16 = multiBlockArgs ((count > 1024) ? ceil(count/256) : 0)
    //    offset 32 = multiScanArgs  ((count > 1024) ? 1 : 0)
    transitionIndirect(false);
    commandList->SetPipelineState(m_buildArgsPso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &rc, 0);
    commandList->Dispatch(1, 1, 1);
    transitionIndirect(true);

    // 2. Fast single-dispatch LDS bitonic sort for count <= 1024
    commandList->SetPipelineState(m_singleBlockSortPso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &rc, 0);
    commandList->ExecuteIndirect(dispatchCmdSig, 1, indirectRes, 0, nullptr, 0);

    if (maxAlphaBlendClusters <= kFastSortMaxCount) {
        return;
    }

    // 3. Multi-block 8-pass LSD Radix Sort for count > 1024 (all passes are 0-group GPU no-ops when count <= 1024)
    commandList->SetPipelineState(m_buildKeysPso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &rc, 0);
    commandList->ExecuteIndirect(dispatchCmdSig, 1, indirectRes, 16, nullptr, 0);
    EmitUavBarriers(commandList, {
        m_keysA.allocation->GetResource(),
        m_valsA.allocation->GetResource(),
    });

    for (uint32_t pass = 0; pass < 8u; ++pass) {
        const bool aToB = (pass % 2u) == 0u;
        rc.srcKeysUavIndex = aToB ? m_keysA.uavIndex : m_keysB.uavIndex;
        rc.srcValsUavIndex = aToB ? m_valsA.uavIndex : m_valsB.uavIndex;
        rc.dstKeysUavIndex = aToB ? m_keysB.uavIndex : m_keysA.uavIndex;
        rc.dstValsUavIndex = aToB ? m_valsB.uavIndex : m_valsA.uavIndex;
        rc.bitShift = pass * 8u;

        commandList->SetPipelineState(m_histogramPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &rc, 0);
        commandList->ExecuteIndirect(dispatchCmdSig, 1, indirectRes, 16, nullptr, 0);
        EmitUavBarriers(commandList, { m_histograms.allocation->GetResource() });

        commandList->SetPipelineState(m_scanBucketsPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &rc, 0);
        commandList->ExecuteIndirect(dispatchCmdSig, 1, indirectRes, 32, nullptr, 0);
        EmitUavBarriers(commandList, { m_histograms.allocation->GetResource() });

        commandList->SetPipelineState(m_scatterPso.Get());
        commandList->SetComputeRoot32BitConstants(0, 16, &rc, 0);
        commandList->ExecuteIndirect(dispatchCmdSig, 1, indirectRes, 16, nullptr, 0);
        EmitUavBarriers(commandList, {
            aToB ? m_keysB.allocation->GetResource() : m_keysA.allocation->GetResource(),
            aToB ? m_valsB.allocation->GetResource() : m_valsA.allocation->GetResource(),
        });
    }

    // 4. Write sorted visSlots back into blendQueue
    rc.srcValsUavIndex = m_valsA.uavIndex;
    commandList->SetPipelineState(m_writeBackPso.Get());
    commandList->SetComputeRoot32BitConstants(0, 16, &rc, 0);
    commandList->ExecuteIndirect(dispatchCmdSig, 1, indirectRes, 16, nullptr, 0);
    EmitUavBarriers(commandList, { blendQueueResource });
}
