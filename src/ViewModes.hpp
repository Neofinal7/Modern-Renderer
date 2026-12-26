#pragma once

#include <cstdint>

// Shared renderer view/debug modes. Keep the numeric values in sync with the
// VIEW_MODE_* constants in shaders/meshlet.hlsl.
enum class ViewMode : uint32_t {
    Lit = 0,
    MeshletColors,
    WorldNormals,
    Uv0,
    MaterialId,
    LightingOnly,
    Albedo,
    Depth,
    LodLevel,
    RasterizerMode,
    GroupResidency,
    EternaShadowDebug,
    LocalLightTiles,
    TaaVelocity,
    TaaHistoryClip,
    TaaBlendAlpha,
    AmbientOcclusion,
    AmbientOcclusionRaw,
    ContactShadows,
    RestirGi,
    RestirReflections,
    Count
};

[[nodiscard]] inline const char* GetViewModeName(uint32_t mode) noexcept {
    switch (mode) {
    case static_cast<uint32_t>(ViewMode::Lit):            return "Lit (PBR)";
    case static_cast<uint32_t>(ViewMode::MeshletColors):  return "Cluster Colors";
    case static_cast<uint32_t>(ViewMode::WorldNormals):   return "World Normals";
    case static_cast<uint32_t>(ViewMode::Uv0):            return "UV0 Checker";
    case static_cast<uint32_t>(ViewMode::MaterialId):     return "Material ID";
    case static_cast<uint32_t>(ViewMode::LightingOnly):   return "Lighting Only";
    case static_cast<uint32_t>(ViewMode::Albedo):         return "Albedo";
    case static_cast<uint32_t>(ViewMode::Depth):          return "Depth (Reverse-Z)";
    case static_cast<uint32_t>(ViewMode::LodLevel):       return "CLOD Level";
    case static_cast<uint32_t>(ViewMode::RasterizerMode): return "HW vs SW vs AlphaMask";
    case static_cast<uint32_t>(ViewMode::GroupResidency): return "Group Residency";
    case static_cast<uint32_t>(ViewMode::EternaShadowDebug):       return "EternaShadow Pages & Clipmaps";
    case static_cast<uint32_t>(ViewMode::LocalLightTiles):         return "Local Lights & Shadows";
    case static_cast<uint32_t>(ViewMode::TaaVelocity):             return "TAA Velocity (Motion Vectors)";
    case static_cast<uint32_t>(ViewMode::TaaHistoryClip):          return "TAA History Clip Heatmap";
    case static_cast<uint32_t>(ViewMode::TaaBlendAlpha):           return "TAA Blend Alpha";
    case static_cast<uint32_t>(ViewMode::AmbientOcclusion):        return "AO (VBAO / RTAO)";
    case static_cast<uint32_t>(ViewMode::AmbientOcclusionRaw):     return "AO (Raw)";
    case static_cast<uint32_t>(ViewMode::ContactShadows):          return "Contact Shadows";
    case static_cast<uint32_t>(ViewMode::RestirGi):                return "ReSTIR GI";
    case static_cast<uint32_t>(ViewMode::RestirReflections):       return "ReSTIR Reflections";
    default:                                              return "Unknown";
    }
}

// HDR view modes are tonemapped; the rest are display-referred debug views.
[[nodiscard]] inline bool IsHdrViewMode(uint32_t mode) noexcept {
    return mode == static_cast<uint32_t>(ViewMode::Lit) ||
        mode == static_cast<uint32_t>(ViewMode::LightingOnly) ||
        mode == static_cast<uint32_t>(ViewMode::RestirGi) ||
        mode == static_cast<uint32_t>(ViewMode::RestirReflections);
}

[[nodiscard]] inline bool IsSkyVisibleInViewMode(uint32_t mode) noexcept {
    return mode == static_cast<uint32_t>(ViewMode::Lit);
}