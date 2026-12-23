# ModernRenderer

A modern GPU-driven DX12 renderer. It runs well and has no major bugs that I've hit so far. Vibe-coded, and this is the renderer I'm actually keeping and building on.

## Features
- **DX12 + Agility SDK + Shader Model 6.9**
- **Virtualized geometry** with meshlets and debug views
- **Reverse-Z depth**
- **GPU-driven alpha blend sorting** (back-to-front draw queue using an 8-pass GPU LSD radix sort to fix transparency flickering)
- **PBR materials** with specular and **BC5** normal maps
- **Mesh instancing**
- **Sky atmosphere**
- **HDR & Tone Mapping pipeline** (GPU luminance histogram auto-exposure with temporal eye adaptation and Min/Max EV100 clamps, physical camera exposure controls, energy-conserving multi-mip compute bloom with Karis anti-firefly weighting, selectable **AgX**, **AgX Punchy**, **Khronos PBR Neutral**, and **ACES** operators, and triangular-PDF dithering)
- **EternaShadow Maps** (8-level clipmap backed by a `4096×4096` physical page pool, static page caching across frames, GPU-driven EternaPoly cluster culling with dirty-page bitmasks, UAV-only Mesh Shader rasterization for opaque and alpha-masked geometry, contact-hardening Vogel-disk PCSS/PCF filtering, and an `EternaShadow Pages & Clipmaps` debug view)

## Incomplete / TODO
- Nothing major tracked yet
