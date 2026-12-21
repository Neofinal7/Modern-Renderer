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

## Incomplete / TODO
- HDR and tone mapping (tone mapping is currently rough and needs proper work)
