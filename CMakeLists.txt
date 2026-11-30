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
# Executable target
# ------------------------------------------------------------------------------
add_executable(ModernRenderer WIN32
    src/main.cpp
    src/Dx12Context.hpp
    src/Dx12Context.cpp
    shaders/triangle.hlsl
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
    d3d12
    dxgi
    dxguid
    user32
)

# ------------------------------------------------------------------------------
# Compile HLSL shaders (Shader Model 6.9) at build time via DXC
# ------------------------------------------------------------------------------
set_source_files_properties(shaders/triangle.hlsl PROPERTIES VS_TOOL_OVERRIDE "None")

set(SHADER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/triangle.hlsl")
set(SHADER_STAGE_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders/$<CONFIG>")
set(TRIANGLE_MS_DXIL "${SHADER_STAGE_DIR}/triangle.ms.dxil")
set(TRIANGLE_PS_DXIL "${SHADER_STAGE_DIR}/triangle.ps.dxil")

set(DXC_COMMON_FLAGS
    -WX
    -HV 2021
    $<$<CONFIG:Debug>:-Zi>
    $<$<CONFIG:Debug>:-Qembed_debug>
    $<$<CONFIG:Debug>:-Od>
    $<$<NOT:$<CONFIG:Debug>>:-O3>
)

add_custom_command(
    OUTPUT "${TRIANGLE_MS_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T ms_6_9 -E MSMain ${DXC_COMMON_FLAGS} -Fo "${TRIANGLE_MS_DXIL}" "${SHADER_SOURCE}"
    DEPENDS "${SHADER_SOURCE}"
    COMMENT "Compiling triangle.hlsl (MSMain -> ms_6_9) with DXC"
    VERBATIM
)

add_custom_command(
    OUTPUT "${TRIANGLE_PS_DXIL}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${SHADER_STAGE_DIR}"
    COMMAND "${DXC_EXECUTABLE}" -T ps_6_9 -E PSMain ${DXC_COMMON_FLAGS} -Fo "${TRIANGLE_PS_DXIL}" "${SHADER_SOURCE}"
    DEPENDS "${SHADER_SOURCE}"
    COMMENT "Compiling triangle.hlsl (PSMain -> ps_6_9) with DXC"
    VERBATIM
)

add_custom_target(CompileShaders ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:ModernRenderer>/shaders"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${TRIANGLE_MS_DXIL}"
        "${TRIANGLE_PS_DXIL}"
        "$<TARGET_FILE_DIR:ModernRenderer>/shaders/"
    DEPENDS "${TRIANGLE_MS_DXIL}" "${TRIANGLE_PS_DXIL}"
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
