# AGENTS.md

Future-targeted DirectX 12 renderer (**RTX 3060+ / PS5+ / PS6**). Zero legacy DX12 patterns, zero outdated bs generally.

## 1. Hard Rules

* **Keep `Dx12Context` lean:** Put new subsystems (Camera, DepthBuffer, MeshletScene, HdrPipeline, etc.) in their own `src/*.hpp` / `src/*.cpp` files. Touching `Dx12Context` is fine for small accessors, flags, or pass calls—just don't bloat it with subsystem logic or refactor working init/`Shutdown()` order unless asked.
* **100% Modern DX12:** Agility SDK 1.620.1 (`ID3D12Device16`, `ID3D12GraphicsCommandList10`), **Shader Model 6.9** (`ms_6_9`, `ps_6_9`, `as_6_9`, `cs_6_9`), **Enhanced Barriers**, `D3D_ROOT_SIGNATURE_VERSION_1_1`+, and PSO subobject streams (`D3D12_PIPELINE_STATE_STREAM_DESC` + `CreatePipelineState`) only. Never use legacy `ResourceBarrier`, `D3D12_RESOURCE_STATES`, `CreateCommittedResource` (even in temporary test/readback code), `CreateGraphicsPipelineState`, `CreateComputePipelineState`, or Root Signature 1.0.
* **Bindless & D3D12MA:** Allocate all GPU resources via `D3D12MA::Allocator::CreateResource3` (`D3D12_BARRIER_LAYOUT_*`). Put descriptors in global bindless heaps (`ResourceDescriptorHeap` via `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED`, and `SamplerDescriptorHeap` via `SAMPLER_HEAP_DIRECTLY_INDEXED` or static root samplers) and pass integer indices/GPU addresses—never add legacy per-draw descriptor tables, `vs_*` shaders, or Input Assembler vertex layouts (`IASetVertexBuffers`).
* **Tooling:** Always pass an explicit path to `rg` (e.g., `rg "pattern" src/`). Whenever running the app/exe, run it hidden, headless, and at `1920x991`. Remove any temporary readback hooks or test artifacts before finishing.

## 2. Verification (Compiling + `--frames 3` is ONLY the bare minimum)

1. **Clean & Incremental Builds (`/W4 /WX`):**

   ```powershell
   cmake --preset vs2026-x64 # if build/vs2026 is not configured yet
   cmake --build --preset vs2026-debug
   cmake --build --preset vs2026-release
   ```

   Both must pass with 0 errors/warnings, and a second no-op build must not recompile C++ or unchanged `.dxil` shaders.

2. **Shader Proof (on HLSL changes):** Run `dxv.exe` (`Validation succeeded.`) and `dxc.exe -dumpbin` (fetched to `build/vs2026/_deps/dxc-src/build/native/bin/x64/`) to prove `*_6_9` target, `ResourceDescriptorHeap` ops, and mesh/compute ops were emitted.
3. **GPU Output Proof (on render/compute changes):** Confirm a hardware adapter (not the WARP fallback) is logged without altering adapter selection, and verify real GPU output (e.g., via PIX/RenderDoc or a temporary `D3D12MA::Allocator::CreateResource3` `READBACK` + Enhanced `Barrier` pixel check—strictly no legacy barriers or `CreateCommittedResource`). Remove the temporary hook and rebuild before running step 4.
4. **Runtime & Leaks:** Run `ModernRenderer.exe --frames 3 --headless --width 1920 --height 991` (hidden window, e.g., via `Start-Process -WindowStyle Hidden`) in Debug (and from `%TEMP%` when paths change). Require exit code `0`, **0** D3D12 debug errors/warnings through full `Shutdown()`, **0** unfreed `D3D12MA` allocations, and **0** live D3D12/DXGI objects.
