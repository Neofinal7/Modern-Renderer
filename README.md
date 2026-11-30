# Modern Renderer (DirectX 12)

A future-targeted DirectX 12 renderer built from scratch for modern and next-generation hardware (**RTX 3060+ / PS5+ / PS6**). No legacy barriers, no Input Assembler bottlenecks, and no per-draw descriptor-table slot juggling—modern and forward-looking DX12 only.

Currently renders a Shader Model 6.9 mesh-shader triangle fed from a bindless `StructuredBuffer<Vertex>`.

## Current Tech Stack

* **DX12 Agility SDK 1.620.1** (`ID3D12Device16`, `ID3D12GraphicsCommandList10`)
* **Shader Model 6.9** (`ms_6_9`, `ps_6_9`) compiled at build time via **DXC** (`-WX -HV 2021`)
* **100% Enhanced Barriers** (`Barrier` + `CreateResource3`)
* **Bindless & Modern Pipelines:** `ResourceDescriptorHeap` (`CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED`) with guarded slot allocation, Versioned Root Signature 1.1, and PSO subobject streams (`D3D12_PIPELINE_STATE_STREAM_DESC`)
* **AMD D3D12MA v3.3.0** (`D3D12MA_RECOMMENDED_ALLOCATOR_FLAGS`, Tight Alignment & GPU Upload Heap aware)
* **Modern Swapchain:** Triple-buffered `FLIP_DISCARD`, 2 frames in flight, waitable latency pacing, `ALLOW_TEARING`
* **Strict Validation:** `/W4 /WX`, D3D12 Debug Layer + `ID3D12InfoQueue1` active through teardown, `D3D12MA` & live-object leak checks

## Direction

Designed to scale cleanly into GPU-driven meshlet rendering (`as_6_9` / `ms_6_9`), Reverse-Z depth, offscreen HDR + compute post-processing (`cs_6_9`), Work Graphs, Modern GI, and DXR 1.2 without architectural rewrites.

## Build & Run

Requires Windows 10/11 (x64), Visual Studio 2026 (C++20), CMake 3.25+, and a GPU/driver supporting Enhanced Barriers, Mesh Shaders (Tier 1), and SM 6.9. Dependencies are fetched automatically.

```powershell
cmake --preset vs2026-x64
cmake --build --preset vs2026-debug
cmake --build --preset vs2026-release
```

Ninja presets (`ninja-debug`, `ninja-release`) are also available in `CMakePresets.json`.

Built executables are placed in `build/vs2026/Debug/ModernRenderer.exe` and `build/vs2026/Release/ModernRenderer.exe`.

**CLI Flags:** `--frames <N>` / `--frames=<N>` (automated run, suppresses startup `MessageBoxW`), `--debug-layer` (already enabled by default in Debug; enables the Debug Layer in Release), `--no-vsync`.
