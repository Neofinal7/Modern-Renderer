cmake_minimum_required(VERSION 3.25)

project(ModernRenderer LANGUAGES CXX)

if(NOT WIN32)
    message(FATAL_ERROR "ModernRenderer targets Windows (DirectX 12).")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ------------------------------------------------------------------------------
# Fetch DirectX 12 Agility SDK 1.620.1 (D3D12SDKVersion = 620) automatically
# ------------------------------------------------------------------------------
include(FetchContent)

set(DX12_AGILITY_SDK_VERSION "1.620.1")
set(DX12_AGILITY_SDK_URL
    "https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.d3d12/${DX12_AGILITY_SDK_VERSION}/microsoft.direct3d.d3d12.${DX12_AGILITY_SDK_VERSION}.nupkg"
)

FetchContent_Declare(
    d3d12_agility_sdk
    URL "${DX12_AGILITY_SDK_URL}"
    URL_HASH "SHA256=a8a494c3e5f687d9be0a465ec8248da70781ab689d888db8806b600422722be6"
    DOWNLOAD_NAME "microsoft.direct3d.d3d12.${DX12_AGILITY_SDK_VERSION}.zip"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(d3d12_agility_sdk)

set(DX12_AGILITY_INCLUDE_DIR "${d3d12_agility_sdk_SOURCE_DIR}/build/native/include")

if(CMAKE_SIZEOF_VOID_P EQUAL 8)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|arm64")
        set(DX12_AGILITY_BIN_DIR "${d3d12_agility_sdk_SOURCE_DIR}/build/native/bin/arm64")
    else()
        set(DX12_AGILITY_BIN_DIR "${d3d12_agility_sdk_SOURCE_DIR}/build/native/bin/x64")
    endif()
else()
    set(DX12_AGILITY_BIN_DIR "${d3d12_agility_sdk_SOURCE_DIR}/build/native/bin/win32")
endif()

if(NOT EXISTS "${DX12_AGILITY_INCLUDE_DIR}/d3d12.h")
    message(FATAL_ERROR "Agility SDK headers not found at ${DX12_AGILITY_INCLUDE_DIR}")
endif()

# ------------------------------------------------------------------------------
# Fetch DirectX Shader Compiler (DXC 1.9.2609.5, Shader Model 6.9) automatically
# ------------------------------------------------------------------------------
set(DXC_NUGET_VERSION "1.9.2609.5")
set(DXC_NUGET_URL
    "https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.dxc/${DXC_NUGET_VERSION}/microsoft.direct3d.dxc.${DXC_NUGET_VERSION}.nupkg"
)

FetchContent_Declare(
    dxc
    URL "${DXC_NUGET_URL}"
    URL_HASH "SHA256=73cfa082245918c2cc1ec6740250eb7377e83a757b3b3a3e16e0d71535bfbfc3"
    DOWNLOAD_NAME "microsoft.direct3d.dxc.${DXC_NUGET_VERSION}.zip"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(dxc)

if(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "ARM64|arm64")
    set(DXC_HOST_ARCH "arm64")
elseif(CMAKE_SIZEOF_VOID_P EQUAL 8)
    set(DXC_HOST_ARCH "x64")
else()
    set(DXC_HOST_ARCH "x86")
endif()

set(DXC_BIN_DIR "${dxc_SOURCE_DIR}/build/native/bin/${DXC_HOST_ARCH}")
set(DXC_EXECUTABLE "${DXC_BIN_DIR}/dxc.exe")
if(NOT EXISTS "${DXC_EXECUTABLE}")
    message(FATAL_ERROR "DXC executable not found at ${DXC_EXECUTABLE}")
endif()

# ------------------------------------------------------------------------------
# Fetch AMD D3D12 Memory Allocator (D3D12MA v3.3.0)
# ------------------------------------------------------------------------------
set(D3D12MA_BUILD_SAMPLE OFF CACHE BOOL "" FORCE)
set(BUILD_DOCUMENTATION OFF CACHE BOOL "" FORCE)
set(D3D12MA_AGILITY_SDK_DIRECTORY "${d3d12_agility_sdk_SOURCE_DIR}" CACHE STRING "" FORCE)

FetchContent_Declare(
    d3d12ma
    GIT_REPOSITORY "https://github.com/GPUOpen-LibrariesAndSDKs/D3D12MemoryAllocator.git"
    GIT_TAG "v3.3.0"
    GIT_SHALLOW TRUE
    SYSTEM
)
FetchContent_MakeAvailable(d3d12ma)

# ------------------------------------------------------------------------------
# Fetch meshoptimizer (v1.3) and fastgltf (v1.0.1)
# ------------------------------------------------------------------------------
set(MESHOPT_BUILD_DEMO OFF CACHE BOOL "" FORCE)
set(MESHOPT_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(MESHOPT_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    meshoptimizer
    GIT_REPOSITORY "https://github.com/zeux/meshoptimizer.git"
    GIT_TAG "v1.3"
    GIT_SHALLOW TRUE
    SYSTEM
)
FetchContent_MakeAvailable(meshoptimizer)

set(FASTGLTF_COMPILE_AS_CPP20 ON CACHE BOOL "" FORCE)
set(FASTGLTF_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(FASTGLTF_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
set(FASTGLTF_ENABLE_DOCS OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    fastgltf
    GIT_REPOSITORY "https://github.com/spnda/fastgltf.git"
    GIT_TAG "v1.0.1"
    GIT_SHALLOW TRUE
    SYSTEM
)
FetchContent_MakeAvailable(fastgltf)

# ------------------------------------------------------------------------------
# Fetch DirectXTex (tag may2026, CPU DDS/WIC/mipmap core only)
# ------------------------------------------------------------------------------
set(BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(BUILD_DX11 OFF CACHE BOOL "" FORCE)
set(BUILD_DX12 OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    directxtex
    GIT_REPOSITORY "https://github.com/microsoft/DirectXTex.git"
    GIT_TAG "may2026"
    GIT_SHALLOW TRUE
    SYSTEM
)
FetchContent_MakeAvailable(directxtex)

# ------------------------------------------------------------------------------
# Executable target
# ------------------------------------------------------------------------------
add_executable(ModernRenderer WIN32
    src/main.cpp
    src/Camera.hpp
    src/Camera.cpp
    src/DebugOverlay.hpp
    src/DebugOverlay.cpp
    src/DepthBuffer.hpp
    src/DepthBuffer.cpp
    src/Dx12Context.hpp
    src/Dx12Context.cpp
    src/GpuProfiler.hpp
    src/GpuProfiler.cpp
    src/GpuUploader.hpp
    src/GpuUploader.cpp
    src/HdrPipeline.hpp
    src/HdrPipeline.cpp
    src/LoadingScreen.hpp
    src/LoadingScreen.cpp
    src/ClusterLodImpl.cpp
    src/MeshletScene.hpp
    src/MeshletScene.cpp
    src/EternaPolyClodHelpers.hpp
    src/EternaPolyCulling.hpp
    src/EternaPolyCulling.cpp
    src/EternaPolyPipeline.hpp
    src/EternaPolyPipeline.cpp
    src/EternaPolyRadixSort.hpp
    src/EternaPolyRadixSort.cpp
    src/EternaPolyScene.hpp
    src/EternaPolyScene.cpp
    src/EternaPolyTypes.hpp
    src/EternaPolyVisibility.hpp
    src/EternaPolyVisibility.cpp
    src/PerfBenchmark.hpp
    src/PerfBenchmark.cpp
    src/SamplerManager.hpp
    src/SamplerManager.cpp
    src/SceneConstants.hpp
    src/SceneConstants.cpp
    src/TemporalAA.hpp
    src/TemporalAA.cpp
    src/SunAtmosphere.hpp
    src/SunAtmosphere.cpp
    src/TextureManager.hpp
    src/TextureManager.cpp
    src/ViewModes.hpp
    src/EternaShadowMap.hpp
    src/EternaShadowMap.cpp
    src/LocalLightSystem.hpp
    src/LocalLightSystem.cpp
    src/ScreenSpaceAoShadows.hpp
    src/ScreenSpaceAoShadows.cpp
    src/DxrAoShadows.hpp
    src/DxrAoShadows.cpp
    src/RestirGiReflections.hpp
    src/RestirGiReflections.cpp
    shaders/scene_constants.hlsli
    shaders/atmosphere_common.hlsli
    shaders/hdr_common.hlsli
    shaders/eterna_poly_common.hlsli
    shaders/eterna_poly_pbr.hlsli
    shaders/eterna_shadow_common.hlsli
    shaders/local_lights_common.hlsli
    shaders/debug_overlay.hlsl
    shaders/hdr_auto_exposure.hlsl
    shaders/hdr_bloom.hlsl
    shaders/meshlet.hlsl
    shaders/eterna_poly_cull.hlsl
    shaders/eterna_poly_hzb.hlsl
    shaders/eterna_poly_radix_sort.hlsl
    shaders/eterna_poly_vis_raster.hlsl
    shaders/eterna_poly_vis_shade.hlsl
    shaders/eterna_poly_vis_gbuffer.hlsl
    shaders/eterna_poly_sun_shadow_mask.hlsl
    shaders/eterna_poly_deferred_light.hlsl
    shaders/sky_sun.hlsl
    shaders/temporal_aa.hlsl
    shaders/tonemap.hlsl
    shaders/transmittance_lut.hlsl
    shaders/eterna_shadow_pages.hlsl
    shaders/eterna_shadow_cull.hlsl
    shaders/eterna_shadow_raster.hlsl
    shaders/local_light_cull.hlsl
    shaders/local_shadow_assign.hlsl
    shaders/ss_vbao.hlsl
    shaders/ss_contact_shadows.hlsl
    shaders/dxr_contact_shadows.hlsl
    shaders/dxr_rtao.hlsl
    shaders/restir_common.hlsli
    shaders/restir_pyramid.hlsl
    shaders/restir_gi.hlsl
    shaders/restir_reflections.hlsl
    shaders/restir_denoise.hlsl
    shaders/restir_denoise_fused.hlsl
)

target_compile_features(ModernRenderer PRIVATE cxx_std_20)

# Agility SDK headers MUST precede the Windows SDK headers.
target_include_directories(ModernRenderer BEFORE PRIVATE
    "${DX12_AGILITY_INCLUDE_DIR}"
    "${DX12_AGILITY_INCLUDE_DIR}/d3dx12"
)

target_include_directories(ModernRenderer PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${meshoptimizer_SOURCE_DIR}/demo"
)

target_compile_definitions(ModernRenderer PRIVATE
    WIN32_LEAN_AND_MEAN
    NOMINMAX
    UNICODE
    _UNICODE
)

if(MSVC)
    target_compile_options(ModernRenderer PRIVATE
        /W4
        /WX
        /permissive-
        /Zc:__cplusplus
        /EHsc
    )
endif()

target_link_libraries(ModernRenderer PRIVATE
    D3D12MemoryAllocator
    meshoptimizer
    fastgltf::fastgltf
    DirectXTex
    d3d12
    dxgi
    dxguid
    ole32
    user32
    shell32
)

# ------------------------------------------------------------------------------
# Compile HLSL shaders (Shader Model 6.9) at build time via DXC
# ------------------------------------------------------------------------------
set_source_files_properties(shaders/hdr_auto_exposure.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/hdr_bloom.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/meshlet.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/eterna_poly_cull.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/eterna_poly_hzb.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/eterna_poly_radix_sort.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/eterna_poly_vis_raster.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/eterna_poly_vis_shade.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/eterna_poly_vis_gbuffer.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/eterna_poly_sun_shadow_mask.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/eterna_poly_deferred_light.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/sky_sun.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/temporal_aa.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/tonemap.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/transmittance_lut.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/debug_overlay.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/eterna_shadow_pages.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/eterna_shadow_cull.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/eterna_shadow_raster.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/local_light_cull.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/local_shadow_assign.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/ss_vbao.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/ss_contact_shadows.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/dxr_contact_shadows.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/dxr_rtao.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/restir_pyramid.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/restir_gi.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/restir_reflections.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/restir_denoise.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/restir_denoise_fused.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")

set(SCENE_CONSTANTS_HLSLI "${CMAKE_CURRENT_SOURCE_DIR}/shaders/scene_constants.hlsli")
set(ATMOSPHERE_COMMON_HLSLI "${CMAKE_CURRENT_SOURCE_DIR}/shaders/atmosphere_common.hlsli")
set(HDR_COMMON_HLSLI "${CMAKE_CURRENT_SOURCE_DIR}/shaders/hdr_common.hlsli")
set(ETERNA_POLY_COMMON_HLSLI "${CMAKE_CURRENT_SOURCE_DIR}/shaders/eterna_poly_common.hlsli")
set(ETERNA_POLY_PBR_HLSLI "${CMAKE_CURRENT_SOURCE_DIR}/shaders/eterna_poly_pbr.hlsli")
set(ETERNA_SHADOW_COMMON_HLSLI "${CMAKE_CURRENT_SOURCE_DIR}/shaders/eterna_shadow_common.hlsli")
set(LOCAL_LIGHTS_COMMON_HLSLI "${CMAKE_CURRENT_SOURCE_DIR}/shaders/local_lights_common.hlsli")
set(HDR_AUTO_EXPOSURE_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/hdr_auto_exposure.hlsl")
set(HDR_BLOOM_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/hdr_bloom.hlsl")
set(MESHLET_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/meshlet.hlsl")
set(ETERNA_POLY_HZB_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/eterna_poly_hzb.hlsl")
set(ETERNA_POLY_CULL_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/eterna_poly_cull.hlsl")
set(ETERNA_POLY_RADIX_SORT_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/eterna_poly_radix_sort.hlsl")
set(ETERNA_POLY_VIS_RASTER_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/eterna_poly_vis_raster.hlsl")
set(ETERNA_POLY_VIS_SHADE_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/eterna_poly_vis_shade.hlsl")
set(ETERNA_POLY_VIS_GBUFFER_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/eterna_poly_vis_gbuffer.hlsl")
set(ETERNA_POLY_SUN_SHADOW_MASK_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/eterna_poly_sun_shadow_mask.hlsl")
set(ETERNA_POLY_DEFERRED_LIGHT_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/eterna_poly_deferred_light.hlsl")
set(SKY_SUN_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/sky_sun.hlsl")
set(TEMPORAL_AA_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/temporal_aa.hlsl")
set(TONEMAP_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/tonemap.hlsl")
set(TRANSMITTANCE_LUT_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/transmittance_lut.hlsl")
set(DEBUG_OVERLAY_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/debug_overlay.hlsl")
set(ETERNA_SHADOW_PAGES_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/eterna_shadow_pages.hlsl")
set(ETERNA_SHADOW_CULL_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/eterna_shadow_cull.hlsl")
set(ETERNA_SHADOW_RASTER_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/eterna_shadow_raster.hlsl")
set(LOCAL_LIGHT_CULL_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/local_light_cull.hlsl")
set(LOCAL_SHADOW_ASSIGN_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/local_shadow_assign.hlsl")
set(SHADER_STAGE_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders/$<CONFIG>")
set(MESHLET_AS_DXIL "${SHADER_STAGE_DIR}/meshlet.as.dxil")
set(MESHLET_MS_DXIL "${SHADER_STAGE_DIR}/meshlet.ms.dxil")
set(MESHLET_PS_DXIL "${SHADER_STAGE_DIR}/meshlet.ps.dxil")
set(MESHLET_PS_ALPHAMASK_DXIL "${SHADER_STAGE_DIR}/meshlet.alphamask.ps.dxil")
set(MESHLET_PS_ALPHABLEND_DXIL "${SHADER_STAGE_DIR}/meshlet.alphablend.ps.dxil")
set(ETERNA_POLY_HZB_DXIL "${SHADER_STAGE_DIR}/eterna_poly_hzb_downsample.cs.dxil")
set(ETERNA_POLY_RESOLVE_AND_HZB_DXIL "${SHADER_STAGE_DIR}/eterna_poly_resolve_and_hzb.cs.dxil")
set(ETERNA_POLY_CLEAR_FRAME_DXIL "${SHADER_STAGE_DIR}/eterna_poly_clear_frame.cs.dxil")
set(ETERNA_POLY_RESET_PHASE2_DXIL "${SHADER_STAGE_DIR}/eterna_poly_reset_phase2.cs.dxil")
set(ETERNA_POLY_INSTANCE_CULL_DXIL "${SHADER_STAGE_DIR}/eterna_poly_instance_cull.cs.dxil")
set(ETERNA_POLY_P2_INSTANCE_CULL_DXIL "${SHADER_STAGE_DIR}/eterna_poly_phase2_instance_cull.cs.dxil")
set(ETERNA_POLY_BVH_TRAVERSE_DXIL "${SHADER_STAGE_DIR}/eterna_poly_bvh_traverse.cs.dxil")
set(ETERNA_POLY_GROUP_CUT_DXIL "${SHADER_STAGE_DIR}/eterna_poly_group_cut.cs.dxil")
set(ETERNA_POLY_P2_CLUSTER_CULL_DXIL "${SHADER_STAGE_DIR}/eterna_poly_phase2_cluster_cull.cs.dxil")
set(ETERNA_POLY_BUILD_INDIRECT_DXIL "${SHADER_STAGE_DIR}/eterna_poly_build_indirect.cs.dxil")
set(ETERNA_POLY_BUILD_P2_BVH_ARG_DXIL "${SHADER_STAGE_DIR}/eterna_poly_build_phase2_bvh_arg.cs.dxil")
set(ETERNA_POLY_RADIX_BUILD_ARGS_DXIL "${SHADER_STAGE_DIR}/eterna_poly_radix_build_args.cs.dxil")
set(ETERNA_POLY_RADIX_SINGLE_BLOCK_DXIL "${SHADER_STAGE_DIR}/eterna_poly_radix_single_block.cs.dxil")
set(ETERNA_POLY_RADIX_BUILD_KEYS_DXIL "${SHADER_STAGE_DIR}/eterna_poly_radix_build_keys.cs.dxil")
set(ETERNA_POLY_RADIX_HISTOGRAM_DXIL "${SHADER_STAGE_DIR}/eterna_poly_radix_histogram.cs.dxil")
set(ETERNA_POLY_RADIX_SCAN_BUCKETS_DXIL "${SHADER_STAGE_DIR}/eterna_poly_radix_scan_buckets.cs.dxil")
set(ETERNA_POLY_RADIX_SCATTER_DXIL "${SHADER_STAGE_DIR}/eterna_poly_radix_scatter.cs.dxil")
set(ETERNA_POLY_RADIX_WRITE_BACK_DXIL "${SHADER_STAGE_DIR}/eterna_poly_radix_write_back.cs.dxil")
set(ETERNA_POLY_CLEAR_VIS_DXIL "${SHADER_STAGE_DIR}/eterna_poly_clear_vis.cs.dxil")
set(ETERNA_POLY_HW_VIS_MS_DXIL "${SHADER_STAGE_DIR}/eterna_poly_hw_vis.ms.dxil")
set(ETERNA_POLY_HW_VIS_PS_DXIL "${SHADER_STAGE_DIR}/eterna_poly_hw_vis.ps.dxil")
set(ETERNA_POLY_HW_VIS_MASK_MS_DXIL "${SHADER_STAGE_DIR}/eterna_poly_hw_vis_mask.ms.dxil")
set(ETERNA_POLY_HW_VIS_MASK_PS_DXIL "${SHADER_STAGE_DIR}/eterna_poly_hw_vis_mask.ps.dxil")
set(ETERNA_POLY_SW_RASTER_DXIL "${SHADER_STAGE_DIR}/eterna_poly_sw_raster.cs.dxil")
set(ETERNA_POLY_RESOLVE_VIS_DXIL "${SHADER_STAGE_DIR}/eterna_poly_resolve_vis.cs.dxil")
set(ETERNA_POLY_SW_DSV_MS_DXIL "${SHADER_STAGE_DIR}/eterna_poly_sw_dsv.ms.dxil")
set(ETERNA_POLY_SW_DSV_PS_DXIL "${SHADER_STAGE_DIR}/eterna_poly_sw_dsv.ps.dxil")
set(ETERNA_POLY_ALPHA_BLEND_MS_DXIL "${SHADER_STAGE_DIR}/eterna_poly_alpha_blend.ms.dxil")
set(ETERNA_POLY_ALPHA_BLEND_PS_DXIL "${SHADER_STAGE_DIR}/eterna_poly_alpha_blend.ps.dxil")
set(ETERNA_POLY_ALPHA_BLEND_LIT_PS_DXIL "${SHADER_STAGE_DIR}/eterna_poly_alpha_blend_lit.ps.dxil")
set(ETERNA_POLY_VIS_SHADE_DXIL "${SHADER_STAGE_DIR}/eterna_poly_vis_shade.cs.dxil")
set(ETERNA_POLY_VIS_SHADE_LIT_DXIL "${SHADER_STAGE_DIR}/eterna_poly_vis_shade_lit.cs.dxil")
set(ETERNA_POLY_VIS_SHADE_LIT_NOSHADOW_DXIL "${SHADER_STAGE_DIR}/eterna_poly_vis_shade_lit_noshadow.cs.dxil")
set(ETERNA_POLY_VIS_GBUFFER_DXIL "${SHADER_STAGE_DIR}/eterna_poly_vis_gbuffer.cs.dxil")
set(ETERNA_POLY_SUN_SHADOW_MASK_DXIL "${SHADER_STAGE_DIR}/eterna_poly_sun_shadow_mask.cs.dxil")
set(ETERNA_POLY_DEFERRED_LIGHT_DXIL "${SHADER_STAGE_DIR}/eterna_poly_deferred_light.cs.dxil")
set(ETERNA_POLY_DEFERRED_LIGHT_NOSHADOW_DXIL "${SHADER_STAGE_DIR}/eterna_poly_deferred_light_noshadow.cs.dxil")
set(SKY_VIEW_LUT_CS_DXIL "${SHADER_STAGE_DIR}/sky_view_lut.cs.dxil")
set(SKY_SUN_MS_DXIL "${SHADER_STAGE_DIR}/sky_sun.ms.dxil")
set(SKY_SUN_PS_DXIL "${SHADER_STAGE_DIR}/sky_sun.ps.dxil")
set(TEMPORAL_AA_RESOLVE_CS_DXIL "${SHADER_STAGE_DIR}/temporal_aa_resolve.cs.dxil")
set(TEMPORAL_AA_SHARPEN_CS_DXIL "${SHADER_STAGE_DIR}/temporal_aa_sharpen.cs.dxil")
set(TONEMAP_CS_DXIL "${SHADER_STAGE_DIR}/tonemap.cs.dxil")
set(HDR_HISTOGRAM_CLEAR_CS_DXIL "${SHADER_STAGE_DIR}/hdr_histogram_clear.cs.dxil")
set(HDR_EXPOSURE_HISTOGRAM_CS_DXIL "${SHADER_STAGE_DIR}/hdr_exposure_histogram.cs.dxil")
set(HDR_EXPOSURE_ADAPT_CS_DXIL "${SHADER_STAGE_DIR}/hdr_exposure_adapt.cs.dxil")
set(HDR_BLOOM_DOWNSAMPLE_CS_DXIL "${SHADER_STAGE_DIR}/hdr_bloom_downsample.cs.dxil")
set(HDR_BLOOM_UPSAMPLE_CS_DXIL "${SHADER_STAGE_DIR}/hdr_bloom_upsample.cs.dxil")
set(ETERNA_SHADOW_CLEAR_COUNTERS_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_clear_counters.cs.dxil")
set(ETERNA_SHADOW_CACHE_SHIFT_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_cache_shift.cs.dxil")
set(ETERNA_SHADOW_MARK_PAGES_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_mark_pages.cs.dxil")
set(ETERNA_SHADOW_BUILD_FREE_LIST_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_build_free_list.cs.dxil")
set(ETERNA_SHADOW_ASSIGN_PAGES_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_assign_pages.cs.dxil")
set(ETERNA_SHADOW_BUILD_CLEAR_IND_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_build_clear_indirect.cs.dxil")
set(ETERNA_SHADOW_CLEAR_DIRTY_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_clear_dirty_pages.cs.dxil")
set(ETERNA_SHADOW_BUILD_DIRTY_MASK_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_build_dirty_mask.cs.dxil")
set(ETERNA_SHADOW_INSTANCE_CULL_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_instance_cull.cs.dxil")
set(ETERNA_SHADOW_BVH_TRAVERSE_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_bvh_traverse.cs.dxil")
set(ETERNA_SHADOW_GROUP_CUT_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_group_cut.cs.dxil")
set(ETERNA_SHADOW_BUILD_INDIRECT_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_build_indirect.cs.dxil")
set(ETERNA_SHADOW_RASTER_MS_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_raster.ms.dxil")
set(ETERNA_SHADOW_RASTER_PS_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_raster.ps.dxil")
set(ETERNA_SHADOW_RASTER_MASK_MS_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_raster_mask.ms.dxil")
set(ETERNA_SHADOW_RASTER_MASK_PS_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_raster_mask.ps.dxil")
set(ETERNA_SHADOW_LOCAL_CACHE_SHIFT_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_local_cache_shift.cs.dxil")
set(ETERNA_SHADOW_MARK_LOCAL_PAGES_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_mark_local_pages.cs.dxil")
set(ETERNA_SHADOW_BUILD_LOCAL_DIRTY_MASK_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_build_local_dirty_mask.cs.dxil")
set(ETERNA_SHADOW_LOCAL_INSTANCE_CULL_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_local_instance_cull.cs.dxil")
set(ETERNA_SHADOW_LOCAL_BVH_TRAVERSE_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_local_bvh_traverse.cs.dxil")
set(ETERNA_SHADOW_LOCAL_GROUP_CUT_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_local_group_cut.cs.dxil")
set(ETERNA_SHADOW_LOCAL_BUILD_INDIRECT_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_local_build_indirect.cs.dxil")
set(ETERNA_SHADOW_LOCAL_RASTER_MS_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_local_raster.ms.dxil")
set(ETERNA_SHADOW_LOCAL_RASTER_PS_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_local_raster.ps.dxil")
set(ETERNA_SHADOW_LOCAL_RASTER_MASK_MS_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_local_raster_mask.ms.dxil")
set(ETERNA_SHADOW_LOCAL_RASTER_MASK_PS_DXIL "${SHADER_STAGE_DIR}/eterna_shadow_local_raster_mask.ps.dxil")
set(LOCAL_LIGHT_CULL_DXIL "${SHADER_STAGE_DIR}/local_light_cull.cs.dxil")
set(LOCAL_SHADOW_ASSIGN_DXIL "${SHADER_STAGE_DIR}/local_shadow_assign.cs.dxil")
set(TRANSMITTANCE_LUT_CS_DXIL "${SHADER_STAGE_DIR}/transmittance_lut.cs.dxil")
set(DEBUG_OVERLAY_CS_DXIL "${SHADER_STAGE_DIR}/debug_overlay.cs.dxil")

set(DXC_COMMON_FLAGS
    -WX
    -HV 2021
    -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    $<$<CONFIG:Debug>:-Zi>
    $<$<CONFIG:Debug>:-Qembed_debug>
    $<$<CONFIG:Debug>:-Od>
    $<$<NOT:$<CONFIG:Debug>>:-O3>
)

add_custom_command(
    OUTPUT "${MESHLET_AS_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T as_6_9 -E ASMain ${DXC_COMMON_FLAGS} -Fo "${MESHLET_AS_DXIL}" "${MESHLET_SHADER_SOURCE}"
    DEPENDS "${MESHLET_SHADER_SOURCE}" "${SCENE_CONSTANTS_HLSLI}" "${ATMOSPHERE_COMMON_HLSLI}"
    COMMENT "Compiling meshlet.hlsl (ASMain -> as_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${MESHLET_MS_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T ms_6_9 -E MSMain ${DXC_COMMON_FLAGS} -Fo "${MESHLET_MS_DXIL}" "${MESHLET_SHADER_SOURCE}"
    DEPENDS "${MESHLET_SHADER_SOURCE}" "${SCENE_CONSTANTS_HLSLI}" "${ATMOSPHERE_COMMON_HLSLI}"
    COMMENT "Compiling meshlet.hlsl (MSMain -> ms_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${MESHLET_PS_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T ps_6_9 -E PSMain ${DXC_COMMON_FLAGS} -Fo "${MESHLET_PS_DXIL}" "${MESHLET_SHADER_SOURCE}"
    DEPENDS "${MESHLET_SHADER_SOURCE}" "${SCENE_CONSTANTS_HLSLI}" "${ATMOSPHERE_COMMON_HLSLI}"
    COMMENT "Compiling meshlet.hlsl (PSMain -> ps_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${MESHLET_PS_ALPHAMASK_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T ps_6_9 -E PSMain -DALPHA_MASK=1 ${DXC_COMMON_FLAGS} -Fo "${MESHLET_PS_ALPHAMASK_DXIL}" "${MESHLET_SHADER_SOURCE}"
    DEPENDS "${MESHLET_SHADER_SOURCE}" "${SCENE_CONSTANTS_HLSLI}" "${ATMOSPHERE_COMMON_HLSLI}"
    COMMENT "Compiling meshlet.hlsl (PSMain ALPHA_MASK -> ps_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${MESHLET_PS_ALPHABLEND_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T ps_6_9 -E PSMain -DALPHA_BLEND=1 ${DXC_COMMON_FLAGS} -Fo "${MESHLET_PS_ALPHABLEND_DXIL}" "${MESHLET_SHADER_SOURCE}"
    DEPENDS "${MESHLET_SHADER_SOURCE}" "${SCENE_CONSTANTS_HLSLI}" "${ATMOSPHERE_COMMON_HLSLI}"
    COMMENT "Compiling meshlet.hlsl (PSMain ALPHA_BLEND -> ps_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${SKY_VIEW_LUT_CS_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T cs_6_9 -E SkyViewLutCS ${DXC_COMMON_FLAGS} -Fo "${SKY_VIEW_LUT_CS_DXIL}" "${SKY_SUN_SHADER_SOURCE}"
    DEPENDS "${SKY_SUN_SHADER_SOURCE}" "${SCENE_CONSTANTS_HLSLI}" "${ATMOSPHERE_COMMON_HLSLI}"
    COMMENT "Compiling sky_sun.hlsl (SkyViewLutCS -> cs_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${SKY_SUN_MS_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T ms_6_9 -E MSMain ${DXC_COMMON_FLAGS} -Fo "${SKY_SUN_MS_DXIL}" "${SKY_SUN_SHADER_SOURCE}"
    DEPENDS "${SKY_SUN_SHADER_SOURCE}" "${SCENE_CONSTANTS_HLSLI}" "${ATMOSPHERE_COMMON_HLSLI}"
    COMMENT "Compiling sky_sun.hlsl (MSMain -> ms_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${SKY_SUN_PS_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T ps_6_9 -E PSMain ${DXC_COMMON_FLAGS} -Fo "${SKY_SUN_PS_DXIL}" "${SKY_SUN_SHADER_SOURCE}"
    DEPENDS "${SKY_SUN_SHADER_SOURCE}" "${SCENE_CONSTANTS_HLSLI}" "${ATMOSPHERE_COMMON_HLSLI}"
    COMMENT "Compiling sky_sun.hlsl (PSMain -> ps_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${TEMPORAL_AA_RESOLVE_CS_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T cs_6_9 -E TaaResolveCS ${DXC_COMMON_FLAGS} -Fo "${TEMPORAL_AA_RESOLVE_CS_DXIL}" "${TEMPORAL_AA_SHADER_SOURCE}"
    DEPENDS "${TEMPORAL_AA_SHADER_SOURCE}" "${HDR_COMMON_HLSLI}"
    COMMENT "Compiling temporal_aa.hlsl (TaaResolveCS -> cs_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${TEMPORAL_AA_SHARPEN_CS_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T cs_6_9 -E TaaSharpenCS ${DXC_COMMON_FLAGS} -Fo "${TEMPORAL_AA_SHARPEN_CS_DXIL}" "${TEMPORAL_AA_SHADER_SOURCE}"
    DEPENDS "${TEMPORAL_AA_SHADER_SOURCE}" "${HDR_COMMON_HLSLI}"
    COMMENT "Compiling temporal_aa.hlsl (TaaSharpenCS -> cs_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${TONEMAP_CS_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T cs_6_9 -E CSMain ${DXC_COMMON_FLAGS} -Fo "${TONEMAP_CS_DXIL}" "${TONEMAP_SHADER_SOURCE}"
    DEPENDS "${TONEMAP_SHADER_SOURCE}" "${HDR_COMMON_HLSLI}"
    COMMENT "Compiling tonemap.hlsl (CSMain -> cs_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${HDR_HISTOGRAM_CLEAR_CS_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T cs_6_9 -E HistogramClearCS ${DXC_COMMON_FLAGS} -Fo "${HDR_HISTOGRAM_CLEAR_CS_DXIL}" "${HDR_AUTO_EXPOSURE_SHADER_SOURCE}"
    DEPENDS "${HDR_AUTO_EXPOSURE_SHADER_SOURCE}" "${HDR_COMMON_HLSLI}"
    COMMENT "Compiling hdr_auto_exposure.hlsl (HistogramClearCS -> cs_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${HDR_EXPOSURE_HISTOGRAM_CS_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T cs_6_9 -E ExposureHistogramCS ${DXC_COMMON_FLAGS} -Fo "${HDR_EXPOSURE_HISTOGRAM_CS_DXIL}" "${HDR_AUTO_EXPOSURE_SHADER_SOURCE}"
    DEPENDS "${HDR_AUTO_EXPOSURE_SHADER_SOURCE}" "${HDR_COMMON_HLSLI}"
    COMMENT "Compiling hdr_auto_exposure.hlsl (ExposureHistogramCS -> cs_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${HDR_EXPOSURE_ADAPT_CS_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T cs_6_9 -E ExposureAdaptCS ${DXC_COMMON_FLAGS} -Fo "${HDR_EXPOSURE_ADAPT_CS_DXIL}" "${HDR_AUTO_EXPOSURE_SHADER_SOURCE}"
    DEPENDS "${HDR_AUTO_EXPOSURE_SHADER_SOURCE}" "${HDR_COMMON_HLSLI}"
    COMMENT "Compiling hdr_auto_exposure.hlsl (ExposureAdaptCS -> cs_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${HDR_BLOOM_DOWNSAMPLE_CS_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T cs_6_9 -E BloomDownsampleCS ${DXC_COMMON_FLAGS} -Fo "${HDR_BLOOM_DOWNSAMPLE_CS_DXIL}" "${HDR_BLOOM_SHADER_SOURCE}"
    DEPENDS "${HDR_BLOOM_SHADER_SOURCE}" "${HDR_COMMON_HLSLI}"
    COMMENT "Compiling hdr_bloom.hlsl (BloomDownsampleCS -> cs_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${HDR_BLOOM_UPSAMPLE_CS_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T cs_6_9 -E BloomUpsampleCS ${DXC_COMMON_FLAGS} -Fo "${HDR_BLOOM_UPSAMPLE_CS_DXIL}" "${HDR_BLOOM_SHADER_SOURCE}"
    DEPENDS "${HDR_BLOOM_SHADER_SOURCE}" "${HDR_COMMON_HLSLI}"
    COMMENT "Compiling hdr_bloom.hlsl (BloomUpsampleCS -> cs_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${DEBUG_OVERLAY_CS_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T cs_6_9 -E CSMain ${DXC_COMMON_FLAGS} -Fo "${DEBUG_OVERLAY_CS_DXIL}" "${DEBUG_OVERLAY_SHADER_SOURCE}"
    DEPENDS "${DEBUG_OVERLAY_SHADER_SOURCE}"
    COMMENT "Compiling debug_overlay.hlsl (CSMain -> cs_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${TRANSMITTANCE_LUT_CS_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T cs_6_9 -E CSMain ${DXC_COMMON_FLAGS} -Fo "${TRANSMITTANCE_LUT_CS_DXIL}" "${TRANSMITTANCE_LUT_SHADER_SOURCE}"
    DEPENDS "${TRANSMITTANCE_LUT_SHADER_SOURCE}" "${SCENE_CONSTANTS_HLSLI}" "${ATMOSPHERE_COMMON_HLSLI}"
    COMMENT "Compiling transmittance_lut.hlsl (CSMain -> cs_6_9) with DXC"
    VERBATIM
)

function(add_eterna_poly_shader OUT_VAR TARGET ENTRY SOURCE)
    set(EXTRA_FLAGS ${ARGN})
    add_custom_command(
        OUTPUT "${${OUT_VAR}}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
        COMMAND "${DXC_EXECUTABLE}" -T ${TARGET} -E ${ENTRY} ${EXTRA_FLAGS} ${DXC_COMMON_FLAGS} -Fo "${${OUT_VAR}}" "${SOURCE}"
        DEPENDS "${SOURCE}" "${SCENE_CONSTANTS_HLSLI}" "${ATMOSPHERE_COMMON_HLSLI}" "${ETERNA_POLY_COMMON_HLSLI}" "${ETERNA_POLY_PBR_HLSLI}" "${ETERNA_SHADOW_COMMON_HLSLI}" "${LOCAL_LIGHTS_COMMON_HLSLI}"
        COMMENT "Compiling ${ENTRY} (${TARGET}) with DXC"
        VERBATIM
    )
endfunction()

add_eterna_poly_shader(ETERNA_POLY_HZB_DXIL              cs_6_9 HzbDownsampleCS       "${ETERNA_POLY_HZB_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_RESOLVE_AND_HZB_DXIL  cs_6_9 ResolveAndHzbCS       "${ETERNA_POLY_HZB_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_CLEAR_FRAME_DXIL      cs_6_9 ClearFrameCS          "${ETERNA_POLY_CULL_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_RESET_PHASE2_DXIL     cs_6_9 ResetPhase2QueuesCS   "${ETERNA_POLY_CULL_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_INSTANCE_CULL_DXIL    cs_6_9 InstanceCullCS        "${ETERNA_POLY_CULL_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_P2_INSTANCE_CULL_DXIL cs_6_9 Phase2InstanceCullCS  "${ETERNA_POLY_CULL_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_BVH_TRAVERSE_DXIL     cs_6_9 BvhTraverseCS         "${ETERNA_POLY_CULL_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_GROUP_CUT_DXIL        cs_6_9 GroupCutAndClassifyCS "${ETERNA_POLY_CULL_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_P2_CLUSTER_CULL_DXIL  cs_6_9 Phase2ClusterCullCS   "${ETERNA_POLY_CULL_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_BUILD_INDIRECT_DXIL   cs_6_9 BuildIndirectArgsCS   "${ETERNA_POLY_CULL_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_BUILD_P2_BVH_ARG_DXIL cs_6_9 BuildPhase2BvhArgCS   "${ETERNA_POLY_CULL_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_RADIX_BUILD_ARGS_DXIL   cs_6_9 RadixBuildArgsCS      "${ETERNA_POLY_RADIX_SORT_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_RADIX_SINGLE_BLOCK_DXIL cs_6_9 RadixSingleBlockSortCS "${ETERNA_POLY_RADIX_SORT_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_RADIX_BUILD_KEYS_DXIL   cs_6_9 RadixBuildKeysCS      "${ETERNA_POLY_RADIX_SORT_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_RADIX_HISTOGRAM_DXIL    cs_6_9 RadixHistogramCS      "${ETERNA_POLY_RADIX_SORT_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_RADIX_SCAN_BUCKETS_DXIL cs_6_9 RadixScanBucketsCS    "${ETERNA_POLY_RADIX_SORT_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_RADIX_SCATTER_DXIL      cs_6_9 RadixScatterCS        "${ETERNA_POLY_RADIX_SORT_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_RADIX_WRITE_BACK_DXIL   cs_6_9 RadixWriteBackCS      "${ETERNA_POLY_RADIX_SORT_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_CLEAR_VIS_DXIL        cs_6_9 ClearVisCS            "${ETERNA_POLY_VIS_RASTER_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_HW_VIS_MS_DXIL        ms_6_9 HwVisMS               "${ETERNA_POLY_VIS_RASTER_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_HW_VIS_PS_DXIL        ps_6_9 HwVisPS               "${ETERNA_POLY_VIS_RASTER_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_HW_VIS_MASK_MS_DXIL   ms_6_9 HwVisMS               "${ETERNA_POLY_VIS_RASTER_SHADER_SOURCE}" -DALPHA_MASK=1)
add_eterna_poly_shader(ETERNA_POLY_HW_VIS_MASK_PS_DXIL   ps_6_9 HwVisPS               "${ETERNA_POLY_VIS_RASTER_SHADER_SOURCE}" -DALPHA_MASK=1)
add_eterna_poly_shader(ETERNA_POLY_SW_RASTER_DXIL        cs_6_9 SwRasterOpaqueCS      "${ETERNA_POLY_VIS_RASTER_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_RESOLVE_VIS_DXIL      cs_6_9 ResolveVisAndDepthCS  "${ETERNA_POLY_VIS_RASTER_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_SW_DSV_MS_DXIL        ms_6_9 SwDepthToDsvMS        "${ETERNA_POLY_VIS_RASTER_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_SW_DSV_PS_DXIL        ps_6_9 SwDepthToDsvPS        "${ETERNA_POLY_VIS_RASTER_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_ALPHA_BLEND_MS_DXIL   ms_6_9 AlphaBlendMS          "${ETERNA_POLY_VIS_RASTER_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_ALPHA_BLEND_PS_DXIL     ps_6_9 AlphaBlendPS          "${ETERNA_POLY_VIS_RASTER_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_ALPHA_BLEND_LIT_PS_DXIL ps_6_9 AlphaBlendPS          "${ETERNA_POLY_VIS_RASTER_SHADER_SOURCE}" -DALPHA_BLEND_LIT_ONLY=1)
add_eterna_poly_shader(ETERNA_POLY_VIS_SHADE_DXIL          cs_6_9 VisShadeCS            "${ETERNA_POLY_VIS_SHADE_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_VIS_SHADE_LIT_DXIL      cs_6_9 VisShadeCS            "${ETERNA_POLY_VIS_SHADE_SHADER_SOURCE}" -DVIS_SHADE_LIT_ONLY=1)
add_eterna_poly_shader(ETERNA_POLY_VIS_SHADE_LIT_NOSHADOW_DXIL cs_6_9 VisShadeCS        "${ETERNA_POLY_VIS_SHADE_SHADER_SOURCE}" -DVIS_SHADE_LIT_ONLY=1 -DLOCAL_SHADOWS_ENABLED=0)
add_eterna_poly_shader(ETERNA_POLY_VIS_GBUFFER_DXIL        cs_6_9 VisGbufferCS          "${ETERNA_POLY_VIS_GBUFFER_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_SUN_SHADOW_MASK_DXIL    cs_6_9 SunShadowMaskCS       "${ETERNA_POLY_SUN_SHADOW_MASK_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_DEFERRED_LIGHT_DXIL     cs_6_9 DeferredLightCS       "${ETERNA_POLY_DEFERRED_LIGHT_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_POLY_DEFERRED_LIGHT_NOSHADOW_DXIL cs_6_9 DeferredLightCS  "${ETERNA_POLY_DEFERRED_LIGHT_SHADER_SOURCE}" -DLOCAL_SHADOWS_ENABLED=0)
add_eterna_poly_shader(ETERNA_SHADOW_CLEAR_COUNTERS_DXIL      cs_6_9 EternaShadowClearCountersCS    "${ETERNA_SHADOW_PAGES_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_CACHE_SHIFT_DXIL         cs_6_9 EternaShadowCacheShiftCS       "${ETERNA_SHADOW_PAGES_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_MARK_PAGES_DXIL          cs_6_9 EternaShadowMarkPagesCS        "${ETERNA_SHADOW_PAGES_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_BUILD_FREE_LIST_DXIL     cs_6_9 EternaShadowBuildFreeListCS    "${ETERNA_SHADOW_PAGES_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_ASSIGN_PAGES_DXIL        cs_6_9 EternaShadowAssignPagesCS      "${ETERNA_SHADOW_PAGES_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_BUILD_CLEAR_IND_DXIL     cs_6_9 EternaShadowBuildClearIndirectCS "${ETERNA_SHADOW_PAGES_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_CLEAR_DIRTY_DXIL         cs_6_9 EternaShadowClearDirtyPagesCS  "${ETERNA_SHADOW_PAGES_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_BUILD_DIRTY_MASK_DXIL    cs_6_9 EternaShadowBuildDirtyMaskCS   "${ETERNA_SHADOW_PAGES_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_INSTANCE_CULL_DXIL       cs_6_9 EternaShadowInstanceCullCS     "${ETERNA_SHADOW_CULL_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_BVH_TRAVERSE_DXIL        cs_6_9 EternaShadowBvhTraverseCS      "${ETERNA_SHADOW_CULL_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_GROUP_CUT_DXIL           cs_6_9 EternaShadowGroupCutCS         "${ETERNA_SHADOW_CULL_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_BUILD_INDIRECT_DXIL      cs_6_9 EternaShadowBuildIndirectCS    "${ETERNA_SHADOW_CULL_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_RASTER_MS_DXIL           ms_6_9 EternaShadowRasterMS           "${ETERNA_SHADOW_RASTER_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_RASTER_PS_DXIL           ps_6_9 EternaShadowRasterPS           "${ETERNA_SHADOW_RASTER_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_RASTER_MASK_MS_DXIL      ms_6_9 EternaShadowRasterMS           "${ETERNA_SHADOW_RASTER_SHADER_SOURCE}" -DALPHA_MASK=1)
add_eterna_poly_shader(ETERNA_SHADOW_RASTER_MASK_PS_DXIL      ps_6_9 EternaShadowRasterPS           "${ETERNA_SHADOW_RASTER_SHADER_SOURCE}" -DALPHA_MASK=1)
add_eterna_poly_shader(ETERNA_SHADOW_LOCAL_CACHE_SHIFT_DXIL   cs_6_9 EternaShadowLocalCacheShiftCS  "${ETERNA_SHADOW_PAGES_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_MARK_LOCAL_PAGES_DXIL    cs_6_9 EternaShadowMarkLocalPagesCS   "${ETERNA_SHADOW_PAGES_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_BUILD_LOCAL_DIRTY_MASK_DXIL cs_6_9 EternaShadowBuildLocalDirtyMaskCS "${ETERNA_SHADOW_PAGES_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_LOCAL_INSTANCE_CULL_DXIL cs_6_9 EternaShadowLocalInstanceCullCS "${ETERNA_SHADOW_CULL_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_LOCAL_BVH_TRAVERSE_DXIL  cs_6_9 EternaShadowLocalBvhTraverseCS "${ETERNA_SHADOW_CULL_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_LOCAL_GROUP_CUT_DXIL     cs_6_9 EternaShadowLocalGroupCutCS    "${ETERNA_SHADOW_CULL_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_LOCAL_BUILD_INDIRECT_DXIL cs_6_9 EternaShadowLocalBuildIndirectCS "${ETERNA_SHADOW_CULL_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_LOCAL_RASTER_MS_DXIL     ms_6_9 EternaShadowLocalRasterMS      "${ETERNA_SHADOW_RASTER_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_LOCAL_RASTER_PS_DXIL     ps_6_9 EternaShadowLocalRasterPS      "${ETERNA_SHADOW_RASTER_SHADER_SOURCE}")
add_eterna_poly_shader(ETERNA_SHADOW_LOCAL_RASTER_MASK_MS_DXIL ms_6_9 EternaShadowLocalRasterMS     "${ETERNA_SHADOW_RASTER_SHADER_SOURCE}" -DALPHA_MASK=1)
add_eterna_poly_shader(ETERNA_SHADOW_LOCAL_RASTER_MASK_PS_DXIL ps_6_9 EternaShadowLocalRasterPS     "${ETERNA_SHADOW_RASTER_SHADER_SOURCE}" -DALPHA_MASK=1)
add_eterna_poly_shader(LOCAL_LIGHT_CULL_DXIL                  cs_6_9 LocalLightCullCS               "${LOCAL_LIGHT_CULL_SHADER_SOURCE}")
add_eterna_poly_shader(LOCAL_SHADOW_ASSIGN_DXIL               cs_6_9 LocalShadowAssignCS            "${LOCAL_SHADOW_ASSIGN_SHADER_SOURCE}")

set(SS_VBAO_SHADER_SOURCE            "${CMAKE_CURRENT_SOURCE_DIR}/shaders/ss_vbao.hlsl")
set(SS_CONTACT_SHADOWS_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/ss_contact_shadows.hlsl")
set(DXR_CONTACT_SHADOWS_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/dxr_contact_shadows.hlsl")
set(DXR_RTAO_SHADER_SOURCE           "${CMAKE_CURRENT_SOURCE_DIR}/shaders/dxr_rtao.hlsl")

set(SS_VBAO_MAIN_DXIL        "${SHADER_STAGE_DIR}/ss_vbao_main.cs.dxil")
set(SS_VBAO_DENOISE_DXIL     "${SHADER_STAGE_DIR}/ss_vbao_denoise.cs.dxil")
set(SS_CONTACT_SHADOWS_DXIL  "${SHADER_STAGE_DIR}/ss_contact_shadows.cs.dxil")
set(DXR_CONTACT_SHADOWS_DXIL "${SHADER_STAGE_DIR}/dxr_contact_shadows.dxil")
set(DXR_RTAO_TRACE_DXIL      "${SHADER_STAGE_DIR}/dxr_rtao_trace.dxil")
set(DXR_RTAO_DENOISE_DXIL    "${SHADER_STAGE_DIR}/dxr_rtao_denoise.dxil")

add_custom_command(
    OUTPUT "${SS_VBAO_MAIN_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T cs_6_9 -E VbaoMainCS ${DXC_COMMON_FLAGS} -Fo "${SS_VBAO_MAIN_DXIL}" "${SS_VBAO_SHADER_SOURCE}"
    DEPENDS "${SS_VBAO_SHADER_SOURCE}"
    COMMENT "Compiling ss_vbao.hlsl (VbaoMainCS -> cs_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${SS_VBAO_DENOISE_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T cs_6_9 -E VbaoDenoiseCS ${DXC_COMMON_FLAGS} -Fo "${SS_VBAO_DENOISE_DXIL}" "${SS_VBAO_SHADER_SOURCE}"
    DEPENDS "${SS_VBAO_SHADER_SOURCE}"
    COMMENT "Compiling ss_vbao.hlsl (VbaoDenoiseCS -> cs_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${SS_CONTACT_SHADOWS_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T cs_6_9 -E ContactShadowCS ${DXC_COMMON_FLAGS} -Fo "${SS_CONTACT_SHADOWS_DXIL}" "${SS_CONTACT_SHADOWS_SHADER_SOURCE}"
    DEPENDS "${SS_CONTACT_SHADOWS_SHADER_SOURCE}"
    COMMENT "Compiling ss_contact_shadows.hlsl (ContactShadowCS -> cs_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${DXR_CONTACT_SHADOWS_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T cs_6_9 -E DxrContactShadowCS ${DXC_COMMON_FLAGS} -Fo "${DXR_CONTACT_SHADOWS_DXIL}" "${DXR_CONTACT_SHADOWS_SHADER_SOURCE}"
    DEPENDS "${DXR_CONTACT_SHADOWS_SHADER_SOURCE}" "${SCENE_CONSTANTS_HLSLI}" "${ETERNA_POLY_COMMON_HLSLI}"
    COMMENT "Compiling dxr_contact_shadows.hlsl (DxrContactShadowCS -> cs_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${DXR_RTAO_TRACE_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T cs_6_9 -E DxrRtaoTraceCS ${DXC_COMMON_FLAGS} -Fo "${DXR_RTAO_TRACE_DXIL}" "${DXR_RTAO_SHADER_SOURCE}"
    DEPENDS "${DXR_RTAO_SHADER_SOURCE}" "${SCENE_CONSTANTS_HLSLI}" "${ETERNA_POLY_COMMON_HLSLI}"
    COMMENT "Compiling dxr_rtao.hlsl (DxrRtaoTraceCS -> cs_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${DXR_RTAO_DENOISE_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T cs_6_9 -E DxrRtaoDenoiseCS ${DXC_COMMON_FLAGS} -Fo "${DXR_RTAO_DENOISE_DXIL}" "${DXR_RTAO_SHADER_SOURCE}"
    DEPENDS "${DXR_RTAO_SHADER_SOURCE}" "${SCENE_CONSTANTS_HLSLI}" "${ETERNA_POLY_COMMON_HLSLI}"
    COMMENT "Compiling dxr_rtao.hlsl (DxrRtaoDenoiseCS -> cs_6_9) with DXC"
    VERBATIM
)

set(RESTIR_COMMON_HLSLI        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/restir_common.hlsli")
set(RESTIR_PYRAMID_SOURCE      "${CMAKE_CURRENT_SOURCE_DIR}/shaders/restir_pyramid.hlsl")
set(RESTIR_GI_SOURCE           "${CMAKE_CURRENT_SOURCE_DIR}/shaders/restir_gi.hlsl")
set(RESTIR_REFL_SOURCE         "${CMAKE_CURRENT_SOURCE_DIR}/shaders/restir_reflections.hlsl")
set(RESTIR_DENOISE_SOURCE      "${CMAKE_CURRENT_SOURCE_DIR}/shaders/restir_denoise.hlsl")
set(RESTIR_DENOISE_FUSED_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/restir_denoise_fused.hlsl")

set(RESTIR_BUILD_MAX_HZB_DXIL      "${SHADER_STAGE_DIR}/restir_build_max_hzb.cs.dxil")
set(RESTIR_BUILD_MAX_HZB_TAIL_DXIL "${SHADER_STAGE_DIR}/restir_build_max_hzb_tail.cs.dxil")
set(RESTIR_BUILD_RADIANCE_MIP_DXIL "${SHADER_STAGE_DIR}/restir_build_radiance_mip.cs.dxil")
set(RESTIR_GI_INITIAL_SS_DXIL      "${SHADER_STAGE_DIR}/restir_gi_initial_ss.cs.dxil")
set(RESTIR_GI_SPATIAL_SS_DXIL      "${SHADER_STAGE_DIR}/restir_gi_spatial_ss.cs.dxil")
set(RESTIR_REFL_INITIAL_SS_DXIL    "${SHADER_STAGE_DIR}/restir_refl_initial_ss.cs.dxil")
set(RESTIR_REFL_SPATIAL_SS_DXIL    "${SHADER_STAGE_DIR}/restir_refl_spatial_ss.cs.dxil")
set(RESTIR_GI_INITIAL_DXR_DXIL     "${SHADER_STAGE_DIR}/restir_gi_initial_dxr.cs.dxil")
set(RESTIR_GI_SPATIAL_DXR_DXIL     "${SHADER_STAGE_DIR}/restir_gi_spatial_dxr.cs.dxil")
set(RESTIR_REFL_INITIAL_DXR_DXIL   "${SHADER_STAGE_DIR}/restir_refl_initial_dxr.cs.dxil")
set(RESTIR_REFL_SPATIAL_DXR_DXIL   "${SHADER_STAGE_DIR}/restir_refl_spatial_dxr.cs.dxil")
set(RESTIR_DENOISE_GI_S1_DXIL       "${SHADER_STAGE_DIR}/restir_denoise_gi_s1.cs.dxil")
set(RESTIR_DENOISE_GI_S2_DXIL       "${SHADER_STAGE_DIR}/restir_denoise_gi_s2.cs.dxil")
set(RESTIR_DENOISE_GI_S4T_DXIL      "${SHADER_STAGE_DIR}/restir_denoise_gi_s4t.cs.dxil")
set(RESTIR_DENOISE_REFL_S1_DXIL     "${SHADER_STAGE_DIR}/restir_denoise_refl_s1.cs.dxil")
set(RESTIR_DENOISE_REFL_S2_DXIL     "${SHADER_STAGE_DIR}/restir_denoise_refl_s2.cs.dxil")
set(RESTIR_DENOISE_REFL_S4T_DXIL    "${SHADER_STAGE_DIR}/restir_denoise_refl_s4t.cs.dxil")
set(RESTIR_DENOISE_FUSED_S1_DXIL    "${SHADER_STAGE_DIR}/restir_denoise_fused_s1.cs.dxil")
set(RESTIR_DENOISE_FUSED_S2_DXIL    "${SHADER_STAGE_DIR}/restir_denoise_fused_s2.cs.dxil")
set(RESTIR_DENOISE_FUSED_S4T_DXIL   "${SHADER_STAGE_DIR}/restir_denoise_fused_s4t.cs.dxil")

function(add_restir_shader OUT_VAR ENTRY SOURCE)
    set(EXTRA_FLAGS ${ARGN})
    add_custom_command(
        OUTPUT "${${OUT_VAR}}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
        COMMAND "${DXC_EXECUTABLE}" -T cs_6_9 -E ${ENTRY} ${EXTRA_FLAGS} ${DXC_COMMON_FLAGS} -Fo "${${OUT_VAR}}" "${SOURCE}"
        DEPENDS "${SOURCE}" "${RESTIR_COMMON_HLSLI}" "${SCENE_CONSTANTS_HLSLI}" "${ATMOSPHERE_COMMON_HLSLI}" "${ETERNA_POLY_COMMON_HLSLI}" "${ETERNA_SHADOW_COMMON_HLSLI}" "${LOCAL_LIGHTS_COMMON_HLSLI}"
        COMMENT "Compiling ${ENTRY} (cs_6_9) with DXC"
        VERBATIM
    )
endfunction()

add_restir_shader(RESTIR_BUILD_MAX_HZB_DXIL      RestirBuildMaxHzbCS         "${RESTIR_PYRAMID_SOURCE}")
add_restir_shader(RESTIR_BUILD_MAX_HZB_TAIL_DXIL RestirBuildMaxHzbTailCS     "${RESTIR_PYRAMID_SOURCE}")
add_restir_shader(RESTIR_BUILD_RADIANCE_MIP_DXIL RestirBuildRadianceMipCS    "${RESTIR_PYRAMID_SOURCE}")
add_restir_shader(RESTIR_GI_INITIAL_SS_DXIL      RestirGiInitialTemporalCS   "${RESTIR_GI_SOURCE}"   -DRESTIR_DXR=0)
add_restir_shader(RESTIR_GI_SPATIAL_SS_DXIL      RestirGiSpatialCS           "${RESTIR_GI_SOURCE}"   -DRESTIR_DXR=0)
add_restir_shader(RESTIR_REFL_INITIAL_SS_DXIL    RestirReflInitialTemporalCS "${RESTIR_REFL_SOURCE}" -DRESTIR_DXR=0)
add_restir_shader(RESTIR_REFL_SPATIAL_SS_DXIL    RestirReflSpatialCS         "${RESTIR_REFL_SOURCE}" -DRESTIR_DXR=0)
add_restir_shader(RESTIR_GI_INITIAL_DXR_DXIL     RestirGiInitialTemporalCS   "${RESTIR_GI_SOURCE}"   -DRESTIR_DXR=1)
add_restir_shader(RESTIR_GI_SPATIAL_DXR_DXIL     RestirGiSpatialCS           "${RESTIR_GI_SOURCE}"   -DRESTIR_DXR=1)
add_restir_shader(RESTIR_REFL_INITIAL_DXR_DXIL   RestirReflInitialTemporalCS "${RESTIR_REFL_SOURCE}" -DRESTIR_DXR=1)
add_restir_shader(RESTIR_REFL_SPATIAL_DXR_DXIL   RestirReflSpatialCS         "${RESTIR_REFL_SOURCE}" -DRESTIR_DXR=1)
add_restir_shader(RESTIR_DENOISE_GI_S1_DXIL       RestirDenoiseCS             "${RESTIR_DENOISE_SOURCE}" -DDENOISE_REFL=0 -DDENOISE_PASS=0)
add_restir_shader(RESTIR_DENOISE_GI_S2_DXIL       RestirDenoiseCS             "${RESTIR_DENOISE_SOURCE}" -DDENOISE_REFL=0 -DDENOISE_PASS=1)
add_restir_shader(RESTIR_DENOISE_GI_S4T_DXIL      RestirDenoiseCS             "${RESTIR_DENOISE_SOURCE}" -DDENOISE_REFL=0 -DDENOISE_PASS=2)
add_restir_shader(RESTIR_DENOISE_REFL_S1_DXIL     RestirDenoiseCS             "${RESTIR_DENOISE_SOURCE}" -DDENOISE_REFL=1 -DDENOISE_PASS=0)
add_restir_shader(RESTIR_DENOISE_REFL_S2_DXIL     RestirDenoiseCS             "${RESTIR_DENOISE_SOURCE}" -DDENOISE_REFL=1 -DDENOISE_PASS=1)
add_restir_shader(RESTIR_DENOISE_REFL_S4T_DXIL    RestirDenoiseCS             "${RESTIR_DENOISE_SOURCE}" -DDENOISE_REFL=1 -DDENOISE_PASS=2)
add_restir_shader(RESTIR_DENOISE_FUSED_S1_DXIL    RestirDenoiseFusedCS        "${RESTIR_DENOISE_FUSED_SOURCE}" -DDENOISE_PASS=0)
add_restir_shader(RESTIR_DENOISE_FUSED_S2_DXIL    RestirDenoiseFusedCS        "${RESTIR_DENOISE_FUSED_SOURCE}" -DDENOISE_PASS=1)
add_restir_shader(RESTIR_DENOISE_FUSED_S4T_DXIL   RestirDenoiseFusedCS        "${RESTIR_DENOISE_FUSED_SOURCE}" -DDENOISE_PASS=2)

add_custom_target(CompileShaders ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:ModernRenderer>/shaders"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${MESHLET_AS_DXIL}"
        "${MESHLET_MS_DXIL}"
        "${MESHLET_PS_DXIL}"
        "${MESHLET_PS_ALPHAMASK_DXIL}"
        "${MESHLET_PS_ALPHABLEND_DXIL}"
        "${ETERNA_POLY_HZB_DXIL}"
        "${ETERNA_POLY_RESOLVE_AND_HZB_DXIL}"
        "${ETERNA_POLY_CLEAR_FRAME_DXIL}"
        "${ETERNA_POLY_RESET_PHASE2_DXIL}"
        "${ETERNA_POLY_INSTANCE_CULL_DXIL}"
        "${ETERNA_POLY_P2_INSTANCE_CULL_DXIL}"
        "${ETERNA_POLY_BVH_TRAVERSE_DXIL}"
        "${ETERNA_POLY_GROUP_CUT_DXIL}"
        "${ETERNA_POLY_P2_CLUSTER_CULL_DXIL}"
        "${ETERNA_POLY_BUILD_INDIRECT_DXIL}"
        "${ETERNA_POLY_BUILD_P2_BVH_ARG_DXIL}"
        "${ETERNA_POLY_RADIX_BUILD_ARGS_DXIL}"
        "${ETERNA_POLY_RADIX_SINGLE_BLOCK_DXIL}"
        "${ETERNA_POLY_RADIX_BUILD_KEYS_DXIL}"
        "${ETERNA_POLY_RADIX_HISTOGRAM_DXIL}"
        "${ETERNA_POLY_RADIX_SCAN_BUCKETS_DXIL}"
        "${ETERNA_POLY_RADIX_SCATTER_DXIL}"
        "${ETERNA_POLY_RADIX_WRITE_BACK_DXIL}"
        "${ETERNA_POLY_CLEAR_VIS_DXIL}"
        "${ETERNA_POLY_HW_VIS_MS_DXIL}"
        "${ETERNA_POLY_HW_VIS_PS_DXIL}"
        "${ETERNA_POLY_HW_VIS_MASK_MS_DXIL}"
        "${ETERNA_POLY_HW_VIS_MASK_PS_DXIL}"
        "${ETERNA_POLY_SW_RASTER_DXIL}"
        "${ETERNA_POLY_RESOLVE_VIS_DXIL}"
        "${ETERNA_POLY_SW_DSV_MS_DXIL}"
        "${ETERNA_POLY_SW_DSV_PS_DXIL}"
        "${ETERNA_POLY_ALPHA_BLEND_MS_DXIL}"
        "${ETERNA_POLY_ALPHA_BLEND_PS_DXIL}"
        "${ETERNA_POLY_ALPHA_BLEND_LIT_PS_DXIL}"
        "${ETERNA_POLY_VIS_SHADE_DXIL}"
        "${ETERNA_POLY_VIS_SHADE_LIT_DXIL}"
        "${ETERNA_POLY_VIS_SHADE_LIT_NOSHADOW_DXIL}"
        "${ETERNA_POLY_VIS_GBUFFER_DXIL}"
        "${ETERNA_POLY_SUN_SHADOW_MASK_DXIL}"
        "${ETERNA_POLY_DEFERRED_LIGHT_DXIL}"
        "${ETERNA_POLY_DEFERRED_LIGHT_NOSHADOW_DXIL}"
        "${SKY_VIEW_LUT_CS_DXIL}"
        "${SKY_SUN_MS_DXIL}"
        "${SKY_SUN_PS_DXIL}"
        "${TEMPORAL_AA_RESOLVE_CS_DXIL}"
        "${TEMPORAL_AA_SHARPEN_CS_DXIL}"
        "${TONEMAP_CS_DXIL}"
        "${HDR_HISTOGRAM_CLEAR_CS_DXIL}"
        "${HDR_EXPOSURE_HISTOGRAM_CS_DXIL}"
        "${HDR_EXPOSURE_ADAPT_CS_DXIL}"
        "${HDR_BLOOM_DOWNSAMPLE_CS_DXIL}"
        "${HDR_BLOOM_UPSAMPLE_CS_DXIL}"
        "${ETERNA_SHADOW_CLEAR_COUNTERS_DXIL}"
        "${ETERNA_SHADOW_CACHE_SHIFT_DXIL}"
        "${ETERNA_SHADOW_MARK_PAGES_DXIL}"
        "${ETERNA_SHADOW_BUILD_FREE_LIST_DXIL}"
        "${ETERNA_SHADOW_ASSIGN_PAGES_DXIL}"
        "${ETERNA_SHADOW_BUILD_CLEAR_IND_DXIL}"
        "${ETERNA_SHADOW_CLEAR_DIRTY_DXIL}"
        "${ETERNA_SHADOW_BUILD_DIRTY_MASK_DXIL}"
        "${ETERNA_SHADOW_INSTANCE_CULL_DXIL}"
        "${ETERNA_SHADOW_BVH_TRAVERSE_DXIL}"
        "${ETERNA_SHADOW_GROUP_CUT_DXIL}"
        "${ETERNA_SHADOW_BUILD_INDIRECT_DXIL}"
        "${ETERNA_SHADOW_RASTER_MS_DXIL}"
        "${ETERNA_SHADOW_RASTER_PS_DXIL}"
        "${ETERNA_SHADOW_RASTER_MASK_MS_DXIL}"
        "${ETERNA_SHADOW_RASTER_MASK_PS_DXIL}"
        "${ETERNA_SHADOW_LOCAL_CACHE_SHIFT_DXIL}"
        "${ETERNA_SHADOW_MARK_LOCAL_PAGES_DXIL}"
        "${ETERNA_SHADOW_BUILD_LOCAL_DIRTY_MASK_DXIL}"
        "${ETERNA_SHADOW_LOCAL_INSTANCE_CULL_DXIL}"
        "${ETERNA_SHADOW_LOCAL_BVH_TRAVERSE_DXIL}"
        "${ETERNA_SHADOW_LOCAL_GROUP_CUT_DXIL}"
        "${ETERNA_SHADOW_LOCAL_BUILD_INDIRECT_DXIL}"
        "${ETERNA_SHADOW_LOCAL_RASTER_MS_DXIL}"
        "${ETERNA_SHADOW_LOCAL_RASTER_PS_DXIL}"
        "${ETERNA_SHADOW_LOCAL_RASTER_MASK_MS_DXIL}"
        "${ETERNA_SHADOW_LOCAL_RASTER_MASK_PS_DXIL}"
        "${LOCAL_LIGHT_CULL_DXIL}"
        "${LOCAL_SHADOW_ASSIGN_DXIL}"
        "${SS_VBAO_MAIN_DXIL}"
        "${SS_VBAO_DENOISE_DXIL}"
        "${SS_CONTACT_SHADOWS_DXIL}"
        "${DXR_CONTACT_SHADOWS_DXIL}"
        "${DXR_RTAO_TRACE_DXIL}"
        "${DXR_RTAO_DENOISE_DXIL}"
        "${RESTIR_BUILD_MAX_HZB_DXIL}"
        "${RESTIR_BUILD_MAX_HZB_TAIL_DXIL}"
        "${RESTIR_BUILD_RADIANCE_MIP_DXIL}"
        "${RESTIR_GI_INITIAL_SS_DXIL}"
        "${RESTIR_GI_SPATIAL_SS_DXIL}"
        "${RESTIR_REFL_INITIAL_SS_DXIL}"
        "${RESTIR_REFL_SPATIAL_SS_DXIL}"
        "${RESTIR_GI_INITIAL_DXR_DXIL}"
        "${RESTIR_GI_SPATIAL_DXR_DXIL}"
        "${RESTIR_REFL_INITIAL_DXR_DXIL}"
        "${RESTIR_REFL_SPATIAL_DXR_DXIL}"
        "${RESTIR_DENOISE_GI_S1_DXIL}"
        "${RESTIR_DENOISE_GI_S2_DXIL}"
        "${RESTIR_DENOISE_GI_S4T_DXIL}"
        "${RESTIR_DENOISE_REFL_S1_DXIL}"
        "${RESTIR_DENOISE_REFL_S2_DXIL}"
        "${RESTIR_DENOISE_REFL_S4T_DXIL}"
        "${RESTIR_DENOISE_FUSED_S1_DXIL}"
        "${RESTIR_DENOISE_FUSED_S2_DXIL}"
        "${RESTIR_DENOISE_FUSED_S4T_DXIL}"
        "${TRANSMITTANCE_LUT_CS_DXIL}"
        "${DEBUG_OVERLAY_CS_DXIL}"
        "$<TARGET_FILE_DIR:ModernRenderer>/shaders/"
    DEPENDS
        "${MESHLET_AS_DXIL}" "${MESHLET_MS_DXIL}" "${MESHLET_PS_DXIL}" "${MESHLET_PS_ALPHAMASK_DXIL}" "${MESHLET_PS_ALPHABLEND_DXIL}"
        "${ETERNA_POLY_HZB_DXIL}" "${ETERNA_POLY_RESOLVE_AND_HZB_DXIL}" "${ETERNA_POLY_CLEAR_FRAME_DXIL}" "${ETERNA_POLY_RESET_PHASE2_DXIL}" "${ETERNA_POLY_INSTANCE_CULL_DXIL}"
        "${ETERNA_POLY_P2_INSTANCE_CULL_DXIL}" "${ETERNA_POLY_BVH_TRAVERSE_DXIL}" "${ETERNA_POLY_GROUP_CUT_DXIL}" "${ETERNA_POLY_P2_CLUSTER_CULL_DXIL}"
        "${ETERNA_POLY_BUILD_INDIRECT_DXIL}" "${ETERNA_POLY_BUILD_P2_BVH_ARG_DXIL}"
        "${ETERNA_POLY_RADIX_BUILD_ARGS_DXIL}" "${ETERNA_POLY_RADIX_SINGLE_BLOCK_DXIL}" "${ETERNA_POLY_RADIX_BUILD_KEYS_DXIL}" "${ETERNA_POLY_RADIX_HISTOGRAM_DXIL}"
        "${ETERNA_POLY_RADIX_SCAN_BUCKETS_DXIL}" "${ETERNA_POLY_RADIX_SCATTER_DXIL}" "${ETERNA_POLY_RADIX_WRITE_BACK_DXIL}"
        "${ETERNA_POLY_CLEAR_VIS_DXIL}" "${ETERNA_POLY_HW_VIS_MS_DXIL}" "${ETERNA_POLY_HW_VIS_PS_DXIL}" "${ETERNA_POLY_HW_VIS_MASK_MS_DXIL}" "${ETERNA_POLY_HW_VIS_MASK_PS_DXIL}"
        "${ETERNA_POLY_SW_RASTER_DXIL}" "${ETERNA_POLY_RESOLVE_VIS_DXIL}" "${ETERNA_POLY_SW_DSV_MS_DXIL}" "${ETERNA_POLY_SW_DSV_PS_DXIL}"
        "${ETERNA_POLY_ALPHA_BLEND_MS_DXIL}" "${ETERNA_POLY_ALPHA_BLEND_PS_DXIL}" "${ETERNA_POLY_ALPHA_BLEND_LIT_PS_DXIL}" "${ETERNA_POLY_VIS_SHADE_DXIL}" "${ETERNA_POLY_VIS_SHADE_LIT_DXIL}" "${ETERNA_POLY_VIS_SHADE_LIT_NOSHADOW_DXIL}" "${ETERNA_POLY_VIS_GBUFFER_DXIL}" "${ETERNA_POLY_SUN_SHADOW_MASK_DXIL}" "${ETERNA_POLY_DEFERRED_LIGHT_DXIL}" "${ETERNA_POLY_DEFERRED_LIGHT_NOSHADOW_DXIL}"
        "${SKY_VIEW_LUT_CS_DXIL}" "${SKY_SUN_MS_DXIL}" "${SKY_SUN_PS_DXIL}" "${TEMPORAL_AA_RESOLVE_CS_DXIL}" "${TEMPORAL_AA_SHARPEN_CS_DXIL}" "${TONEMAP_CS_DXIL}"
        "${HDR_HISTOGRAM_CLEAR_CS_DXIL}" "${HDR_EXPOSURE_HISTOGRAM_CS_DXIL}" "${HDR_EXPOSURE_ADAPT_CS_DXIL}"
        "${HDR_BLOOM_DOWNSAMPLE_CS_DXIL}" "${HDR_BLOOM_UPSAMPLE_CS_DXIL}"
        "${ETERNA_SHADOW_CLEAR_COUNTERS_DXIL}" "${ETERNA_SHADOW_CACHE_SHIFT_DXIL}" "${ETERNA_SHADOW_MARK_PAGES_DXIL}"
        "${ETERNA_SHADOW_BUILD_FREE_LIST_DXIL}" "${ETERNA_SHADOW_ASSIGN_PAGES_DXIL}" "${ETERNA_SHADOW_BUILD_CLEAR_IND_DXIL}"
        "${ETERNA_SHADOW_CLEAR_DIRTY_DXIL}" "${ETERNA_SHADOW_BUILD_DIRTY_MASK_DXIL}" "${ETERNA_SHADOW_INSTANCE_CULL_DXIL}"
        "${ETERNA_SHADOW_BVH_TRAVERSE_DXIL}" "${ETERNA_SHADOW_GROUP_CUT_DXIL}" "${ETERNA_SHADOW_BUILD_INDIRECT_DXIL}"
        "${ETERNA_SHADOW_RASTER_MS_DXIL}" "${ETERNA_SHADOW_RASTER_PS_DXIL}" "${ETERNA_SHADOW_RASTER_MASK_MS_DXIL}" "${ETERNA_SHADOW_RASTER_MASK_PS_DXIL}"
        "${ETERNA_SHADOW_LOCAL_CACHE_SHIFT_DXIL}" "${ETERNA_SHADOW_MARK_LOCAL_PAGES_DXIL}" "${ETERNA_SHADOW_BUILD_LOCAL_DIRTY_MASK_DXIL}"
        "${ETERNA_SHADOW_LOCAL_INSTANCE_CULL_DXIL}" "${ETERNA_SHADOW_LOCAL_BVH_TRAVERSE_DXIL}" "${ETERNA_SHADOW_LOCAL_GROUP_CUT_DXIL}"
        "${ETERNA_SHADOW_LOCAL_BUILD_INDIRECT_DXIL}" "${ETERNA_SHADOW_LOCAL_RASTER_MS_DXIL}" "${ETERNA_SHADOW_LOCAL_RASTER_PS_DXIL}"
        "${ETERNA_SHADOW_LOCAL_RASTER_MASK_MS_DXIL}" "${ETERNA_SHADOW_LOCAL_RASTER_MASK_PS_DXIL}"
        "${LOCAL_LIGHT_CULL_DXIL}"
        "${LOCAL_SHADOW_ASSIGN_DXIL}"
        "${SS_VBAO_MAIN_DXIL}"
        "${SS_VBAO_DENOISE_DXIL}"
        "${SS_CONTACT_SHADOWS_DXIL}"
        "${DXR_CONTACT_SHADOWS_DXIL}"
        "${DXR_RTAO_TRACE_DXIL}"
        "${DXR_RTAO_DENOISE_DXIL}"
        "${RESTIR_BUILD_MAX_HZB_DXIL}"
        "${RESTIR_BUILD_MAX_HZB_TAIL_DXIL}"
        "${RESTIR_BUILD_RADIANCE_MIP_DXIL}"
        "${RESTIR_GI_INITIAL_SS_DXIL}"
        "${RESTIR_GI_SPATIAL_SS_DXIL}"
        "${RESTIR_REFL_INITIAL_SS_DXIL}"
        "${RESTIR_REFL_SPATIAL_SS_DXIL}"
        "${RESTIR_GI_INITIAL_DXR_DXIL}"
        "${RESTIR_GI_SPATIAL_DXR_DXIL}"
        "${RESTIR_REFL_INITIAL_DXR_DXIL}"
        "${RESTIR_REFL_SPATIAL_DXR_DXIL}"
        "${RESTIR_DENOISE_GI_S1_DXIL}"
        "${RESTIR_DENOISE_GI_S2_DXIL}"
        "${RESTIR_DENOISE_GI_S4T_DXIL}"
        "${RESTIR_DENOISE_REFL_S1_DXIL}"
        "${RESTIR_DENOISE_REFL_S2_DXIL}"
        "${RESTIR_DENOISE_REFL_S4T_DXIL}"
        "${RESTIR_DENOISE_FUSED_S1_DXIL}"
        "${RESTIR_DENOISE_FUSED_S2_DXIL}"
        "${RESTIR_DENOISE_FUSED_S4T_DXIL}"
        "${TRANSMITTANCE_LUT_CS_DXIL}" "${DEBUG_OVERLAY_CS_DXIL}"
    COMMENT "Staging compiled SM 6.9 shaders to $<TARGET_FILE_DIR:ModernRenderer>/shaders/"
)

add_dependencies(ModernRenderer CompileShaders)

# ------------------------------------------------------------------------------
# Stage Agility SDK runtime DLLs next to the executable under D3D12/
# ------------------------------------------------------------------------------
add_custom_command(TARGET ModernRenderer POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:ModernRenderer>/D3D12"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${DX12_AGILITY_BIN_DIR}/D3D12Core.dll"
        "$<TARGET_FILE_DIR:ModernRenderer>/D3D12/"
    COMMAND ${CMAKE_COMMAND} -E $<IF:$<CONFIG:Debug>,copy_if_different,rm>
        "$<IF:$<CONFIG:Debug>,${DX12_AGILITY_BIN_DIR}/d3d12SDKLayers.dll,-f>"
        "$<IF:$<CONFIG:Debug>,$<TARGET_FILE_DIR:ModernRenderer>/D3D12/,$<TARGET_FILE_DIR:ModernRenderer>/D3D12/d3d12SDKLayers.dll>"
    COMMENT "Copying DirectX 12 Agility SDK ${DX12_AGILITY_SDK_VERSION} runtime DLLs to D3D12/"
)

# ------------------------------------------------------------------------------
# Stage Cornell Box launcher .bat files next to the executable
# ------------------------------------------------------------------------------
file(GLOB CORNELL_BOX_LAUNCHERS "${CMAKE_CURRENT_SOURCE_DIR}/cornell_box/launchers/*.bat")
if(CORNELL_BOX_LAUNCHERS)
    add_custom_command(TARGET ModernRenderer POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${CORNELL_BOX_LAUNCHERS}
            "$<TARGET_FILE_DIR:ModernRenderer>/"
        COMMENT "Copying Cornell Box launcher .bat files next to ModernRenderer.exe"
    )
endif()

# ------------------------------------------------------------------------------
# Unit tests
# ------------------------------------------------------------------------------
enable_testing()

add_executable(RendererUnitTests
    tests/RendererUnitTests.cpp
    src/ClusterLodImpl.cpp
    src/GpuUploader.hpp
    src/GpuUploader.cpp
    src/EternaPolyClodHelpers.hpp
    src/EternaPolyTypes.hpp
    src/SamplerManager.hpp
    src/SamplerManager.cpp
)

target_compile_features(RendererUnitTests PRIVATE cxx_std_20)

target_include_directories(RendererUnitTests BEFORE PRIVATE
    "${DX12_AGILITY_INCLUDE_DIR}"
    "${DX12_AGILITY_INCLUDE_DIR}/d3dx12"
)

target_include_directories(RendererUnitTests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${meshoptimizer_SOURCE_DIR}/demo"
)

target_compile_definitions(RendererUnitTests PRIVATE
    WIN32_LEAN_AND_MEAN
    NOMINMAX
    UNICODE
    _UNICODE
)

if(MSVC)
    target_compile_options(RendererUnitTests PRIVATE
        /W4
        /WX
        /permissive-
        /Zc:__cplusplus
        /EHsc
    )
endif()

target_link_libraries(RendererUnitTests PRIVATE
    D3D12MemoryAllocator
    fastgltf::fastgltf
    meshoptimizer
    d3d12
)

add_test(NAME RendererUnitTests COMMAND RendererUnitTests)
