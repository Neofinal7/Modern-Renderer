#pragma once

#include <Windows.h>

#include <cstdint>
#include <functional>
#include <mutex>
#include <random>
#include <string>
#include <vector>

using LoadingProgressFn = std::function<void(float progress, const char* stage)>;

// Displays an interactive, animated Win32 GDI loading screen with:
//  - scrolling perspective grid & twinkling parallax starfield
//  - rotating 3D wireframe icosphere reacting to cursor & clicks
//  - shimmering progress bar, live stage text, elapsed timer, and rotating quips
//  - playable "Meshlet Pop" mini-game using real meshoptimizer-built 3D meshlets
//    (click glowing meshlet clusters to shatter their triangles, SPACE for pulse wave)
// while DX12 and scene assets initialize on a worker thread.
class LoadingScreen final {
public:
    ~LoadingScreen();

    void Begin(HWND hwnd) noexcept;
    // Thread-safe: called from the initialization worker thread.
    void Update(float progress, const char* stage);
    // Main-thread only: handles WM_PAINT via BeginPaint/EndPaint.
    void HandlePaint();
    // Main-thread only: advances animation/game simulation and repaints (e.g. from WM_TIMER).
    void Refresh();
    // Main-thread only: interactive mouse & keyboard hooks while loading.
    void HandleMouseMove(int x, int y);
    void HandleClick(int x, int y);
    void HandleKeyDown(WPARAM key);
    void End() noexcept;

    bool IsActive() const noexcept { return m_active; }

private:
    struct Star {
        float x = 0.0f;       // normalized [0, 1]
        float y = 0.0f;       // normalized [0, 1]
        float depth = 0.5f;   // [0.2, 1.0]
        float phase = 0.0f;
        float speed = 1.0f;
    };

    enum class TargetKind : uint8_t {
        Standard = 0,
        Speedster = 1,
        Golden = 2,
    };

    struct MeshletVec3 {
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
    };

    struct MeshletObjectTri {
        uint16_t i0 = 0;
        uint16_t i1 = 0;
        uint16_t i2 = 0;
        uint32_t meshletId = 0;
        MeshletVec3 normal{};
        COLORREF color = RGB(56, 189, 248);
    };

    // Real 3D mesh partitioned by meshoptimizer into color-coded meshlet patches.
    struct MeshletObject {
        uint32_t meshletCount = 0;
        std::vector<MeshletVec3> verts;
        std::vector<MeshletObjectTri> tris;
    };

    struct Target {
        float x = 0.0f;
        float y = 0.0f;
        float vx = 0.0f;
        float vy = 0.0f;
        float radius = 26.0f;
        float angleX = 0.0f;
        float angleY = 0.0f;
        float angleZ = 0.0f;
        float spinX = 1.0f;
        float spinY = 1.2f;
        float spinZ = 0.6f;
        float life = 0.0f;
        float maxLife = 8.0f;
        size_t meshletIndex = 0;
        TargetKind kind = TargetKind::Standard;
        COLORREF color = RGB(56, 189, 248);
    };

    struct ShatteredTri {
        float x = 0.0f;
        float y = 0.0f;
        float vx = 0.0f;
        float vy = 0.0f;
        float angle = 0.0f;
        float spin = 0.0f;
        float age = 0.0f;
        float maxAge = 0.75f;
        COLORREF color = RGB(255, 255, 255);
        // Triangle vertices relative to its centroid (in screen pixels).
        float p0x = 0.0f, p0y = 0.0f;
        float p1x = 0.0f, p1y = 0.0f;
        float p2x = 0.0f, p2y = 0.0f;
    };

    struct Particle {
        float x = 0.0f;
        float y = 0.0f;
        float vx = 0.0f;
        float vy = 0.0f;
        float age = 0.0f;
        float maxAge = 0.6f;
        float size = 3.0f;
        COLORREF color = RGB(255, 255, 255);
    };

    struct Ring {
        float x = 0.0f;
        float y = 0.0f;
        float age = 0.0f;
        float maxAge = 0.45f;
        float startRadius = 8.0f;
        float endRadius = 80.0f;
        COLORREF color = RGB(56, 189, 248);
        int thickness = 2;
    };

    struct FloatingText {
        float x = 0.0f;
        float y = 0.0f;
        float vy = -48.0f;
        float age = 0.0f;
        float maxAge = 0.9f;
        COLORREF color = RGB(255, 255, 255);
        std::wstring text;
    };

    void PaintToDc(HDC targetDc, int width, int height);
    void UpdateSimulation(float dt, int width, int height);
    void SpawnTarget(int width, int height, const RECT& cardRect);
    void PopTarget(size_t index, int width, int height, bool fromPulse);
    void TriggerPulse(int width, int height);
    void SpawnBurst(float x, float y, COLORREF color, int count, float minSpeed, float maxSpeed);
    void SpawnMeshletShatter(const Target& target, float drawScale, int shakeX, int shakeY);
    void SpawnRing(float x, float y, COLORREF color, float startR, float endR, float maxAge, int thickness);
    void SpawnPopup(float x, float y, const std::wstring& text, COLORREF color);
    void InitStars();
    void InitMeshlets();
    void DrawMeshletCluster(HDC dc, const Target& target, float cx, float cy, float drawScale, float vis) const;
    void DrawBackgroundGrid(HDC dc, int w, int h, float elapsedSec) const;
    void DrawIcosphere(HDC dc, float cx, float cy, float radius, float elapsedSec, float flare) const;
    void ReleaseFonts() noexcept;
    RECT ComputeCardRect(int w, int h) const noexcept;
    float RandomFloat(float lo, float hi);

    HWND m_hwnd = nullptr;
    LARGE_INTEGER m_freq{};
    LARGE_INTEGER m_startCounter{};
    LARGE_INTEGER m_lastFrameCounter{};
    HFONT m_titleFont = nullptr;
    HFONT m_bodyFont = nullptr;
    HFONT m_smallFont = nullptr;
    HFONT m_hudFont = nullptr;
    HFONT m_popupFont = nullptr;

    mutable std::mutex m_mutex;
    float m_progress = 0.0f;
    std::string m_stage = "Starting...";

    // Animation & interactive game state (main-thread only).
    bool m_active = false;
    float m_displayProgress = 0.0f;
    float m_elapsedSec = 0.0f;
    float m_spawnTimer = 0.0f;
    float m_shakeIntensity = 0.0f;
    float m_sphereSpinBoost = 0.0f;
    float m_sphereFlare = 0.0f;
    float m_sphereAngleY = 0.0f;
    float m_sphereAngleX = 0.35f;
    float m_trailTimer = 0.0f;

    int m_lastW = 1280;
    int m_lastH = 720;
    int m_cursorX = 640;
    int m_cursorY = 360;
    bool m_hasCursor = false;

    uint32_t m_score = 0;
    uint32_t m_bestScore = 0;
    uint32_t m_combo = 0;
    float m_comboTimer = 0.0f;
    uint32_t m_poppedCount = 0;
    float m_pulseCooldown = 0.0f;

    std::mt19937 m_rng{};
    std::vector<Star> m_stars;
    std::vector<MeshletObject> m_meshletObjects;
    MeshletObject m_cardSphere;
    std::vector<Target> m_targets;
    std::vector<ShatteredTri> m_shatteredTris;
    std::vector<Particle> m_particles;
    std::vector<Ring> m_rings;
    std::vector<FloatingText> m_popups;
};
