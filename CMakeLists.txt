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
    src/MeshletScene.hpp
    src/MeshletScene.cpp
    src/SamplerManager.hpp
    src/SamplerManager.cpp
    src/SceneConstants.hpp
    src/SceneConstants.cpp
    src/SunAtmosphere.hpp
    src/SunAtmosphere.cpp
    src/TextureManager.hpp
    src/TextureManager.cpp
    src/ViewModes.hpp
    shaders/scene_constants.hlsli
    shaders/atmosphere_common.hlsli
    shaders/debug_overlay.hlsl
    shaders/meshlet.hlsl
    shaders/sky_sun.hlsl
    shaders/tonemap.hlsl
    shaders/transmittance_lut.hlsl
)

target_compile_features(ModernRenderer PRIVATE cxx_std_20)

# Agility SDK headers MUST precede the Windows SDK headers.
target_include_directories(ModernRenderer BEFORE PRIVATE
    "${DX12_AGILITY_INCLUDE_DIR}"
    "${DX12_AGILITY_INCLUDE_DIR}/d3dx12"
)

target_include_directories(ModernRenderer PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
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
set_source_files_properties(shaders/meshlet.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/sky_sun.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/tonemap.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/transmittance_lut.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")
set_source_files_properties(shaders/debug_overlay.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")

set(SCENE_CONSTANTS_HLSLI "${CMAKE_CURRENT_SOURCE_DIR}/shaders/scene_constants.hlsli")
set(ATMOSPHERE_COMMON_HLSLI "${CMAKE_CURRENT_SOURCE_DIR}/shaders/atmosphere_common.hlsli")
set(MESHLET_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/meshlet.hlsl")
set(SKY_SUN_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/sky_sun.hlsl")
set(TONEMAP_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/tonemap.hlsl")
set(TRANSMITTANCE_LUT_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/transmittance_lut.hlsl")
set(DEBUG_OVERLAY_SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/debug_overlay.hlsl")
set(SHADER_STAGE_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders/$<CONFIG>")
set(MESHLET_AS_DXIL "${SHADER_STAGE_DIR}/meshlet.as.dxil")
set(MESHLET_MS_DXIL "${SHADER_STAGE_DIR}/meshlet.ms.dxil")
set(MESHLET_PS_DXIL "${SHADER_STAGE_DIR}/meshlet.ps.dxil")
set(MESHLET_PS_ALPHAMASK_DXIL "${SHADER_STAGE_DIR}/meshlet.alphamask.ps.dxil")
set(MESHLET_PS_ALPHABLEND_DXIL "${SHADER_STAGE_DIR}/meshlet.alphablend.ps.dxil")
set(SKY_SUN_MS_DXIL "${SHADER_STAGE_DIR}/sky_sun.ms.dxil")
set(SKY_SUN_PS_DXIL "${SHADER_STAGE_DIR}/sky_sun.ps.dxil")
set(TONEMAP_CS_DXIL "${SHADER_STAGE_DIR}/tonemap.cs.dxil")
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
    OUTPUT "${TONEMAP_CS_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T cs_6_9 -E CSMain ${DXC_COMMON_FLAGS} -Fo "${TONEMAP_CS_DXIL}" "${TONEMAP_SHADER_SOURCE}"
    DEPENDS "${TONEMAP_SHADER_SOURCE}"
    COMMENT "Compiling tonemap.hlsl (CSMain -> cs_6_9) with DXC"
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

add_custom_target(CompileShaders ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:ModernRenderer>/shaders"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${MESHLET_AS_DXIL}"
        "${MESHLET_MS_DXIL}"
        "${MESHLET_PS_DXIL}"
        "${MESHLET_PS_ALPHAMASK_DXIL}"
        "${MESHLET_PS_ALPHABLEND_DXIL}"
        "${SKY_SUN_MS_DXIL}"
        "${SKY_SUN_PS_DXIL}"
        "${TONEMAP_CS_DXIL}"
        "${TRANSMITTANCE_LUT_CS_DXIL}"
        "${DEBUG_OVERLAY_CS_DXIL}"
        "$<TARGET_FILE_DIR:ModernRenderer>/shaders/"
    DEPENDS "${MESHLET_AS_DXIL}" "${MESHLET_MS_DXIL}" "${MESHLET_PS_DXIL}" "${MESHLET_PS_ALPHAMASK_DXIL}" "${MESHLET_PS_ALPHABLEND_DXIL}" "${SKY_SUN_MS_DXIL}" "${SKY_SUN_PS_DXIL}" "${TONEMAP_CS_DXIL}" "${TRANSMITTANCE_LUT_CS_DXIL}" "${DEBUG_OVERLAY_CS_DXIL}"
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
# Unit tests
# ------------------------------------------------------------------------------
enable_testing()

add_executable(RendererUnitTests
    tests/RendererUnitTests.cpp
    src/GpuUploader.hpp
    src/GpuUploader.cpp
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
    d3d12
)

add_test(NAME RendererUnitTests COMMAND RendererUnitTests)
