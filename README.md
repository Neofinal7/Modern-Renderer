# ModernRenderer

> **Note:** This repository is **discontinued** and is kept as a **public archive** for reference only. No further development or updates are planned.

A modern GPU-driven DX12 renderer. Vibe-coded, and now archived with several major known bugs and untested paths.

## Features
- **100% Modern DX12:** Agility SDK 1.620.1 (`ID3D12Device16` / `ID3D12GraphicsCommandList10`), **Shader Model 6.9** (`as_6_9`, `ms_6_9`, `ps_6_9`, `cs_6_9`), **Enhanced Barriers**, `D3D_ROOT_SIGNATURE_VERSION_1_1`+, PSO subobject streams, **D3D12MA v3.3.0**, and fully bindless `ResourceDescriptorHeap` / `SamplerDescriptorHeap` indexing (zero Input Assembler or `vs_*` shaders)
- **EternaPoly Virtualized Geometry:** CLOD meshlet hierarchy, two-phase GPU culling with HZB occlusion, hybrid HW mesh-shader + SW compute rasterization, visibility buffer with split G-Buffer + deferred lighting, and mesh instancing (plus an `--lod0` comparison path)
- **Reverse-Z Depth:** Infinite Reverse-Z depth buffer with HZB mip pyramid
- **GPU-Driven Alpha Blend Sorting:** Back-to-front draw queue sorted via an 8-pass GPU LSD radix sort to eliminate transparency flickering, with zero-alpha early-out
- **EternaShadow Maps (Sun & Local Virtual Shadow Maps):**
  - Up to **12 sun clipmap levels** (up to ~16384 m total coverage) and **576 local shadow views** (variable 128–1024 virtual resolution with hysteresis)
  - Shared `8192×7168` (`R32_UINT`) physical page pool (2048 sun + 1536 local pages) with cross-frame static page caching and dirty-page bitmasks
  - GPU-driven local shadow slot assignment, UAV-only mesh shader rasterization for opaque and alpha-masked geometry, isolated `R8` sun shadow mask pass
  - **6 quality tiers** (`Off`, `Low`, `Medium`, `High`, `Ultra`, `Eterna`) with adaptive rotated Vogel-disk PCF
- **Clustered Local Lighting:** `16×16` screen tiles × `24` log-Z slices supporting up to **256 local lights** (point, spot, and analytic Baum/Arvo rectangular area lights) with GPU cluster culling and a toggleable camera flashlight
- **Dual-Path AO & Contact Shadows:**
  - **Screen-Space (Compute):** Visibility Bitmask Ambient Occlusion (**VBAO**) with Full/Half/Quarter-res support + bilateral/temporal denoise, and Bend-style epipolar contact shadows
  - **Hardware Ray Tracing (DXR 1.1+):** Inline `RayQuery` **RTAO** (trace + denoise) and ray-traced contact shadows, with automatic fallback when DXR 1.1+ isn't available
- **Temporal AA (TAA):** 16-phase Halton(2, 3) subpixel jitter, Reverse-Z motion reprojection, variance clipping, optional CAS sharpening, and dedicated velocity / history-clip / blend-alpha debug views
- **PBR Materials & Sky Atmosphere:** Specular and **BC5** normal maps, transmittance + sky-view LUT atmosphere with sun rendering
- **HDR & Tone Mapping Pipeline:** GPU luminance histogram auto-exposure with temporal eye adaptation and Min/Max EV100 clamps, physical camera exposure controls (aperture, shutter, ISO, EV bias), energy-conserving multi-mip compute bloom with Karis anti-firefly weighting, selectable **AgX**, **AgX Punchy**, **Khronos PBR Neutral**, and **ACES** operators, and triangular-PDF dithering
- **Debug HUD & GPU Profiler:** Interactive overlay with `Minimal`/`Compact`/`Full` densities, scale & opacity controls, live toggles/tuning for shadows, TAA, AO, HDR, and culling, **19 view/debug modes**, and individual per-pass GPU timestamp breakdowns
- **Interactive Loading Screen:** Animated Win32 GDI loading screen featuring a playable **Meshlet Pop** mini-game while assets and DX12 initialize on a worker thread

## Controls
- **Camera:** `WASD` move, `Q`/`E` down/up, `Shift` boost, hold `RMB` look, scroll wheel speed
- **Sun:** Hold `Ctrl+L` + mouse drag to rotate sun direction
- **View Modes:** `M` cycle all 19 modes, `1`–`9` / `0` quick-select
- **Shadows & Lighting:** `G` cycle sun shadow quality, `Shift+G` cycle local shadow quality, `L` toggle local lights, `F` toggle flashlight
- **Geometry & TAA:** `C` toggle culling, `H` toggle HZB occlusion, `R` toggle SW rasterizer, `-`/`=` adjust EternaPoly error threshold, `N` toggle TAA
- **HDR & Exposure:** `T` cycle tonemapper, `X` toggle auto-exposure, `B` toggle bloom, `,`/`.` EV bias, `U`/`I` aperture, `O`/`P` shutter, `J`/`K` ISO, `F2`/`F3` min EV100, `F4`/`F5` max EV100, `Backspace` reset
- **HUD:** `V` toggle overlay, `Tab` cycle density, `[`/`]` scale, `F1` toggle VSync

## Build
```powershell
cmake --preset vs2026-x64
cmake --build --preset vs2026-debug
cmake --build --preset vs2026-release
```
Dependencies (Agility SDK 1.620.1, DXC 1.9.2609.5, D3D12MA v3.3.0, meshoptimizer v1.3, fastgltf v1.0.1, DirectXTex) are fetched automatically via CMake `FetchContent`.

## Known Issues / Incomplete
- **ReSTIR GI & ReSTIR Reflections:** Have a shit ton of unfixed bugs.
- **Local Lights & Local Shadows:** Perform like shit.
- **DXR 1.1+ Paths:** Untested—it is unknown whether they even work.
