#include "LoadingScreen.hpp"

#include <meshoptimizer.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string_view>
#include <unordered_map>

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kComboDurationSec = 2.8f;
constexpr float kPulseCooldownSec = 3.2f;
constexpr float kPulseRadiusPx = 220.0f;
constexpr size_t kMaxTargets = 9;
constexpr size_t kMaxParticles = 240;
constexpr size_t kMaxShatteredTris = 160;

constexpr const wchar_t* kQuips[] = {
    L"Crunching triangles so your GPU can flex later...",
    L"Tip: Press SPACE for a shockwave pulse when meshlets crowd up!",
    L"Packing virtual geometry pages into a shiny CLOD DAG...",
    L"Zero legacy ResourceBarriers were harmed in this boot.",
    L"Golden LOD0 meshlets are worth 5x points. Snipe 'em!",
    L"Teaching meshlets personal space with frustum & HZB culling...",
    L"Shader Model 6.9 shaders standing by on the bindless heap.",
    L"Yes, this really is faster than rasterizing every pixel in 2012.",
    L"Pro gamer move: click the spinning 3D icosphere on the card.",
    L"Stack combos by popping meshlets before the timer bar runs out!",
};
constexpr size_t kQuipCount = sizeof(kQuips) / sizeof(kQuips[0]);

struct Vec3 {
    float x;
    float y;
    float z;
};

// Unit icosahedron vertices & edges for a crisp 3D wireframe meshlet orb.
const std::array<Vec3, 12>& GetIcoVertices() {
    static const std::array<Vec3, 12> kVerts = [] {
        const float phi = (1.0f + std::sqrt(5.0f)) * 0.5f;
        const float inv = 1.0f / std::sqrt(1.0f + phi * phi);
        const float a = inv;
        const float b = phi * inv;
        return std::array<Vec3, 12>{{
            { -a,  b, 0 }, {  a,  b, 0 }, { -a, -b, 0 }, {  a, -b, 0 },
            {  0, -a, b }, {  0,  a, b }, {  0, -a,-b }, {  0,  a,-b },
            {  b,  0,-a }, {  b,  0, a }, { -b,  0,-a }, { -b,  0, a },
        }};
    }();
    return kVerts;
}

constexpr std::array<std::pair<uint8_t, uint8_t>, 30> kIcoEdges{{
    {0,1}, {0,5}, {0,7}, {0,10}, {0,11},
    {1,5}, {1,7}, {1,8}, {1,9},
    {2,3}, {2,4}, {2,6}, {2,10}, {2,11},
    {3,4}, {3,6}, {3,8}, {3,9},
    {4,5}, {4,9}, {4,11},
    {5,9}, {5,11},
    {6,7}, {6,8}, {6,10},
    {7,8}, {7,10},
    {8,9}, {10,11},
}};

COLORREF LerpColor(COLORREF a, COLORREF b, float t) noexcept {
    const float u = std::clamp(t, 0.0f, 1.0f);
    const int r = static_cast<int>(GetRValue(a) + (GetRValue(b) - GetRValue(a)) * u);
    const int g = static_cast<int>(GetGValue(a) + (GetGValue(b) - GetGValue(a)) * u);
    const int bl = static_cast<int>(GetBValue(a) + (GetBValue(b) - GetBValue(a)) * u);
    return RGB(std::clamp(r, 0, 255), std::clamp(g, 0, 255), std::clamp(bl, 0, 255));
}

// Balanced mid-high saturation rainbow per-meshlet palette (crisp and vivid without being neon/harsh).
COLORREF HashMeshletColor(uint32_t id) noexcept {
    static constexpr COLORREF kPalette[] = {
        RGB(224,  96, 178), // balanced magenta
        RGB( 72, 192, 224), // crisp cyan
        RGB(118, 212,  92), // fresh lime
        RGB(232, 208,  78), // warm yellow
        RGB(154, 112, 228), // soft-vivid violet
        RGB(232, 140,  78), // tangerine
        RGB( 88, 146, 232), // cornflower blue
        RGB( 72, 212, 170), // seafoam mint
        RGB(228, 108, 134), // coral rose
        RGB(182, 214,  84), // soft chartreuse
        RGB( 84, 198, 192), // teal
        RGB(196, 110, 226), // orchid
        RGB( 82, 196, 130), // emerald
        RGB(228, 114,  94), // salmon coral
        RGB(116, 168, 228), // azure
        RGB(228, 178,  76), // honey amber
    };
    constexpr uint32_t kCount = static_cast<uint32_t>(sizeof(kPalette) / sizeof(kPalette[0]));
    uint32_t h = id * 0x9E3779B1u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return kPalette[h % kCount];
}

COLORREF HashGoldenMeshletColor(uint32_t id) noexcept {
    static constexpr COLORREF kGoldPalette[] = {
        RGB(232, 198,  84),
        RGB(222, 174,  68),
        RGB(240, 216, 120),
        RGB(214, 158,  58),
        RGB(236, 208, 102),
        RGB(218, 168,  64),
    };
    return kGoldPalette[id % 6u];
}

std::wstring Utf8ToWide(std::string_view input) {
    if (input.empty()) {
        return {};
    }
    const int required = MultiByteToWideChar(
        CP_UTF8, 0, input.data(), static_cast<int>(input.size()), nullptr, 0);
    if (required <= 0) {
        return std::wstring(input.begin(), input.end());
    }
    std::wstring result(static_cast<size_t>(required), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, input.data(), static_cast<int>(input.size()), result.data(), required);
    return result;
}

struct RotMatrix3 {
    float m[3][3]{};
};

RotMatrix3 MakeRotationXYZ(float ax, float ay, float az) noexcept {
    const float sx = std::sin(ax), cx = std::cos(ax);
    const float sy = std::sin(ay), cy = std::cos(ay);
    const float sz = std::sin(az), cz = std::cos(az);
    RotMatrix3 r{};
    // Combined Rz * Rx * Ry
    r.m[0][0] = cz * cy - sz * sx * sy;
    r.m[0][1] = -sz * cx;
    r.m[0][2] = cz * sy + sz * sx * cy;
    r.m[1][0] = sz * cy + cz * sx * sy;
    r.m[1][1] = cz * cx;
    r.m[1][2] = sz * sy - cz * sx * cy;
    r.m[2][0] = -cx * sy;
    r.m[2][1] = sx;
    r.m[2][2] = cx * cy;
    return r;
}

Vec3 TransformVec(const RotMatrix3& r, float x, float y, float z) noexcept {
    return Vec3{
        r.m[0][0] * x + r.m[0][1] * y + r.m[0][2] * z,
        r.m[1][0] * x + r.m[1][1] * y + r.m[1][2] * z,
        r.m[2][0] * x + r.m[2][1] * y + r.m[2][2] * z,
    };
}

Vec3 NormalizeVec(Vec3 v) noexcept {
    const float lenSq = v.x * v.x + v.y * v.y + v.z * v.z;
    if (lenSq <= 1e-12f) {
        return Vec3{ 0.0f, 0.0f, 1.0f };
    }
    const float inv = 1.0f / std::sqrt(lenSq);
    return Vec3{ v.x * inv, v.y * inv, v.z * inv };
}

void AppendSubdividedIcosphere(std::vector<Vec3>& outVerts, std::vector<uint32_t>& outIndices, int subdivisions) {
    const auto& baseVerts = GetIcoVertices();
    const uint32_t baseOffset = static_cast<uint32_t>(outVerts.size());
    std::vector<Vec3> verts(baseVerts.begin(), baseVerts.end());
    std::vector<uint32_t> indices{
        0, 11, 5,  0, 5, 1,   0, 1, 7,   0, 7, 10,  0, 10, 11,
        1, 5, 9,   5, 11, 4,  11, 10, 2, 10, 7, 6,  7, 1, 8,
        3, 9, 4,   3, 4, 2,   3, 2, 6,   3, 6, 8,   3, 8, 9,
        4, 9, 5,   2, 4, 11,  6, 2, 10,  8, 6, 7,   9, 8, 1,
    };

    for (int s = 0; s < subdivisions; ++s) {
        std::unordered_map<uint64_t, uint32_t> midpointCache;
        std::vector<uint32_t> nextIndices;
        nextIndices.reserve(indices.size() * 4);

        auto getMid = [&](uint32_t a, uint32_t b) -> uint32_t {
            const uint32_t lo = std::min(a, b);
            const uint32_t hi = std::max(a, b);
            const uint64_t key = (static_cast<uint64_t>(lo) << 32) | hi;
            const auto it = midpointCache.find(key);
            if (it != midpointCache.end()) {
                return it->second;
            }
            const Vec3& va = verts[a];
            const Vec3& vb = verts[b];
            const Vec3 mid = NormalizeVec(Vec3{ (va.x + vb.x) * 0.5f, (va.y + vb.y) * 0.5f, (va.z + vb.z) * 0.5f });
            const uint32_t idx = static_cast<uint32_t>(verts.size());
            verts.push_back(mid);
            midpointCache.emplace(key, idx);
            return idx;
        };

        for (size_t i = 0; i < indices.size(); i += 3) {
            const uint32_t a = indices[i];
            const uint32_t b = indices[i + 1];
            const uint32_t c = indices[i + 2];
            const uint32_t ab = getMid(a, b);
            const uint32_t bc = getMid(b, c);
            const uint32_t ca = getMid(c, a);
            nextIndices.insert(nextIndices.end(), { a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca });
        }
        indices.swap(nextIndices);
    }

    outVerts.insert(outVerts.end(), verts.begin(), verts.end());
    outIndices.reserve(outIndices.size() + indices.size());
    for (uint32_t idx : indices) {
        outIndices.push_back(baseOffset + idx);
    }
}

void AppendTorus(std::vector<Vec3>& outVerts, std::vector<uint32_t>& outIndices, int majorSegs, int minorSegs, float majorR, float minorR) {
    const uint32_t baseOffset = static_cast<uint32_t>(outVerts.size());
    outVerts.reserve(outVerts.size() + static_cast<size_t>(majorSegs * minorSegs));
    for (int i = 0; i < majorSegs; ++i) {
        const float u = kTwoPi * (static_cast<float>(i) / static_cast<float>(majorSegs));
        const float cu = std::cos(u), su = std::sin(u);
        for (int j = 0; j < minorSegs; ++j) {
            const float v = kTwoPi * (static_cast<float>(j) / static_cast<float>(minorSegs));
            const float cv = std::cos(v), sv = std::sin(v);
            const float r = majorR + minorR * cv;
            outVerts.push_back(Vec3{ r * cu, minorR * sv, r * su });
        }
    }

    outIndices.reserve(outIndices.size() + static_cast<size_t>(majorSegs * minorSegs * 6));
    for (int i = 0; i < majorSegs; ++i) {
        const int iNext = (i + 1) % majorSegs;
        for (int j = 0; j < minorSegs; ++j) {
            const int jNext = (j + 1) % minorSegs;
            const uint32_t a = baseOffset + static_cast<uint32_t>(i * minorSegs + j);
            const uint32_t b = baseOffset + static_cast<uint32_t>(iNext * minorSegs + j);
            const uint32_t c = baseOffset + static_cast<uint32_t>(iNext * minorSegs + jNext);
            const uint32_t d = baseOffset + static_cast<uint32_t>(i * minorSegs + jNext);
            outIndices.insert(outIndices.end(), { a, b, c, a, c, d });
        }
    }
}

void AppendSubdividedCube(std::vector<Vec3>& outVerts, std::vector<uint32_t>& outIndices, int divs) {
    struct FaceDef { Vec3 origin, u, v; };
    const FaceDef faces[6] = {
        { {-1,-1, 1}, { 2, 0, 0}, { 0, 2, 0} },
        { { 1,-1,-1}, {-2, 0, 0}, { 0, 2, 0} },
        { {-1,-1,-1}, { 0, 0, 2}, { 0, 2, 0} },
        { { 1,-1, 1}, { 0, 0,-2}, { 0, 2, 0} },
        { {-1, 1, 1}, { 2, 0, 0}, { 0, 0,-2} },
        { {-1,-1,-1}, { 2, 0, 0}, { 0, 0, 2} },
    };
    const int row = divs + 1;
    for (const FaceDef& f : faces) {
        const uint32_t base = static_cast<uint32_t>(outVerts.size());
        for (int iy = 0; iy < row; ++iy) {
            const float ty = static_cast<float>(iy) / static_cast<float>(divs);
            for (int ix = 0; ix < row; ++ix) {
                const float tx = static_cast<float>(ix) / static_cast<float>(divs);
                outVerts.push_back(Vec3{
                    f.origin.x + f.u.x * tx + f.v.x * ty,
                    f.origin.y + f.u.y * tx + f.v.y * ty,
                    f.origin.z + f.u.z * tx + f.v.z * ty,
                });
            }
        }
        for (int iy = 0; iy < divs; ++iy) {
            for (int ix = 0; ix < divs; ++ix) {
                const uint32_t a = base + static_cast<uint32_t>(iy * row + ix);
                const uint32_t b = a + 1;
                const uint32_t c = a + static_cast<uint32_t>(row + 1);
                const uint32_t d = a + static_cast<uint32_t>(row);
                outIndices.insert(outIndices.end(), { a, b, c, a, c, d });
            }
        }
    }
}

void AppendCylinder(std::vector<Vec3>& outVerts, std::vector<uint32_t>& outIndices, int radialSegs, int heightSegs, float radius, float halfH) {
    const uint32_t base = static_cast<uint32_t>(outVerts.size());
    for (int iy = 0; iy <= heightSegs; ++iy) {
        const float ty = static_cast<float>(iy) / static_cast<float>(heightSegs);
        const float y = -halfH + ty * (2.0f * halfH);
        for (int ix = 0; ix < radialSegs; ++ix) {
            const float a = kTwoPi * (static_cast<float>(ix) / static_cast<float>(radialSegs));
            outVerts.push_back(Vec3{ std::cos(a) * radius, y, std::sin(a) * radius });
        }
    }
    for (int iy = 0; iy < heightSegs; ++iy) {
        for (int ix = 0; ix < radialSegs; ++ix) {
            const int nx = (ix + 1) % radialSegs;
            const uint32_t a = base + static_cast<uint32_t>(iy * radialSegs + ix);
            const uint32_t b = base + static_cast<uint32_t>(iy * radialSegs + nx);
            const uint32_t c = base + static_cast<uint32_t>((iy + 1) * radialSegs + nx);
            const uint32_t d = base + static_cast<uint32_t>((iy + 1) * radialSegs + ix);
            outIndices.insert(outIndices.end(), { a, b, c, a, c, d });
        }
    }
    const uint32_t botCenter = static_cast<uint32_t>(outVerts.size());
    outVerts.push_back(Vec3{ 0.0f, -halfH, 0.0f });
    const uint32_t topCenter = static_cast<uint32_t>(outVerts.size());
    outVerts.push_back(Vec3{ 0.0f, halfH, 0.0f });
    const uint32_t topRing = base + static_cast<uint32_t>(heightSegs * radialSegs);
    for (int ix = 0; ix < radialSegs; ++ix) {
        const int nx = (ix + 1) % radialSegs;
        outIndices.insert(outIndices.end(), { botCenter, base + static_cast<uint32_t>(nx), base + static_cast<uint32_t>(ix) });
        outIndices.insert(outIndices.end(), { topCenter, topRing + static_cast<uint32_t>(ix), topRing + static_cast<uint32_t>(nx) });
    }
}

void AppendCone(std::vector<Vec3>& outVerts, std::vector<uint32_t>& outIndices, int radialSegs, int heightSegs, float baseR, float height) {
    const float halfH = height * 0.5f;
    const uint32_t base = static_cast<uint32_t>(outVerts.size());
    for (int iy = 0; iy < heightSegs; ++iy) {
        const float ty = static_cast<float>(iy) / static_cast<float>(heightSegs);
        const float y = -halfH + ty * height;
        const float r = baseR * (1.0f - ty);
        for (int ix = 0; ix < radialSegs; ++ix) {
            const float a = kTwoPi * (static_cast<float>(ix) / static_cast<float>(radialSegs));
            outVerts.push_back(Vec3{ std::cos(a) * r, y, std::sin(a) * r });
        }
    }
    const uint32_t apex = static_cast<uint32_t>(outVerts.size());
    outVerts.push_back(Vec3{ 0.0f, halfH, 0.0f });
    const uint32_t botCenter = static_cast<uint32_t>(outVerts.size());
    outVerts.push_back(Vec3{ 0.0f, -halfH, 0.0f });

    for (int iy = 0; iy + 1 < heightSegs; ++iy) {
        for (int ix = 0; ix < radialSegs; ++ix) {
            const int nx = (ix + 1) % radialSegs;
            const uint32_t a = base + static_cast<uint32_t>(iy * radialSegs + ix);
            const uint32_t b = base + static_cast<uint32_t>(iy * radialSegs + nx);
            const uint32_t c = base + static_cast<uint32_t>((iy + 1) * radialSegs + nx);
            const uint32_t d = base + static_cast<uint32_t>((iy + 1) * radialSegs + ix);
            outIndices.insert(outIndices.end(), { a, b, c, a, c, d });
        }
    }
    const uint32_t lastRing = base + static_cast<uint32_t>((heightSegs - 1) * radialSegs);
    for (int ix = 0; ix < radialSegs; ++ix) {
        const int nx = (ix + 1) % radialSegs;
        outIndices.insert(outIndices.end(), { lastRing + static_cast<uint32_t>(ix), lastRing + static_cast<uint32_t>(nx), apex });
        outIndices.insert(outIndices.end(), { botCenter, base + static_cast<uint32_t>(nx), base + static_cast<uint32_t>(ix) });
    }
}

void AppendCapsule(std::vector<Vec3>& outVerts, std::vector<uint32_t>& outIndices, int radialSegs, int capRings, float radius, float halfBodyH) {
    const uint32_t base = static_cast<uint32_t>(outVerts.size());
    struct Ring { float y; float r; };
    std::vector<Ring> rings;
    // Bottom hemisphere rings (excluding pole)
    for (int i = 1; i <= capRings; ++i) {
        const float phi = -kPi * 0.5f + (kPi * 0.5f) * (static_cast<float>(i) / static_cast<float>(capRings));
        rings.push_back(Ring{ -halfBodyH + std::sin(phi) * radius, std::cos(phi) * radius });
    }
    // Top hemisphere rings (excluding pole)
    for (int i = 0; i < capRings; ++i) {
        const float phi = (kPi * 0.5f) * (static_cast<float>(i) / static_cast<float>(capRings));
        rings.push_back(Ring{ halfBodyH + std::sin(phi) * radius, std::cos(phi) * radius });
    }

    for (const Ring& rg : rings) {
        for (int ix = 0; ix < radialSegs; ++ix) {
            const float a = kTwoPi * (static_cast<float>(ix) / static_cast<float>(radialSegs));
            outVerts.push_back(Vec3{ std::cos(a) * rg.r, rg.y, std::sin(a) * rg.r });
        }
    }
    const int ringCount = static_cast<int>(rings.size());
    for (int iy = 0; iy + 1 < ringCount; ++iy) {
        for (int ix = 0; ix < radialSegs; ++ix) {
            const int nx = (ix + 1) % radialSegs;
            const uint32_t a = base + static_cast<uint32_t>(iy * radialSegs + ix);
            const uint32_t b = base + static_cast<uint32_t>(iy * radialSegs + nx);
            const uint32_t c = base + static_cast<uint32_t>((iy + 1) * radialSegs + nx);
            const uint32_t d = base + static_cast<uint32_t>((iy + 1) * radialSegs + ix);
            outIndices.insert(outIndices.end(), { a, b, c, a, c, d });
        }
    }
    const uint32_t botPole = static_cast<uint32_t>(outVerts.size());
    outVerts.push_back(Vec3{ 0.0f, -halfBodyH - radius, 0.0f });
    const uint32_t topPole = static_cast<uint32_t>(outVerts.size());
    outVerts.push_back(Vec3{ 0.0f, halfBodyH + radius, 0.0f });
    const uint32_t topRing = base + static_cast<uint32_t>((ringCount - 1) * radialSegs);
    for (int ix = 0; ix < radialSegs; ++ix) {
        const int nx = (ix + 1) % radialSegs;
        outIndices.insert(outIndices.end(), { botPole, base + static_cast<uint32_t>(nx), base + static_cast<uint32_t>(ix) });
        outIndices.insert(outIndices.end(), { topPole, topRing + static_cast<uint32_t>(ix), topRing + static_cast<uint32_t>(nx) });
    }
}

void AppendSubdividedPyramid(std::vector<Vec3>& outVerts, std::vector<uint32_t>& outIndices, int divs) {
    const Vec3 apex{ 0.0f, 1.0f, 0.0f };
    const Vec3 corners[4] = {
        { -1.0f, -0.75f,  1.0f },
        {  1.0f, -0.75f,  1.0f },
        {  1.0f, -0.75f, -1.0f },
        { -1.0f, -0.75f, -1.0f },
    };
    auto addSubTri = [&](const Vec3& p0, const Vec3& p1, const Vec3& p2) {
        const uint32_t base = static_cast<uint32_t>(outVerts.size());
        std::vector<uint32_t> rowStart(static_cast<size_t>(divs + 1));
        for (int i = 0; i <= divs; ++i) {
            rowStart[static_cast<size_t>(i)] = static_cast<uint32_t>(outVerts.size()) - base;
            const float ti = static_cast<float>(i) / static_cast<float>(divs);
            const int cols = divs - i;
            for (int j = 0; j <= cols; ++j) {
                const float tj = (cols > 0) ? (static_cast<float>(j) / static_cast<float>(divs)) : 0.0f;
                const float tk = 1.0f - ti - tj;
                outVerts.push_back(Vec3{
                    p0.x * tk + p1.x * tj + p2.x * ti,
                    p0.y * tk + p1.y * tj + p2.y * ti,
                    p0.z * tk + p1.z * tj + p2.z * ti,
                });
            }
        }
        for (int i = 0; i < divs; ++i) {
            const int cols = divs - i;
            const uint32_t r0 = base + rowStart[static_cast<size_t>(i)];
            const uint32_t r1 = base + rowStart[static_cast<size_t>(i + 1)];
            for (int j = 0; j < cols; ++j) {
                outIndices.insert(outIndices.end(), { r0 + static_cast<uint32_t>(j), r0 + static_cast<uint32_t>(j + 1), r1 + static_cast<uint32_t>(j) });
                if (j + 1 < cols) {
                    outIndices.insert(outIndices.end(), { r0 + static_cast<uint32_t>(j + 1), r1 + static_cast<uint32_t>(j + 1), r1 + static_cast<uint32_t>(j) });
                }
            }
        }
    };
    for (int i = 0; i < 4; ++i) {
        addSubTri(corners[i], corners[(i + 1) % 4], apex);
    }
    addSubTri(corners[0], corners[3], corners[2]);
    addSubTri(corners[0], corners[2], corners[1]);
}

void AppendTrefoilKnot(std::vector<Vec3>& outVerts, std::vector<uint32_t>& outIndices, int majorSegs, int minorSegs, float tubeR) {
    auto eval = [](float t) -> Vec3 {
        return Vec3{
            std::sin(t) + 2.0f * std::sin(2.0f * t),
            std::cos(t) - 2.0f * std::cos(2.0f * t),
            -std::sin(3.0f * t),
        };
    };
    const uint32_t base = static_cast<uint32_t>(outVerts.size());
    for (int i = 0; i < majorSegs; ++i) {
        const float t = kTwoPi * (static_cast<float>(i) / static_cast<float>(majorSegs));
        const Vec3 p = eval(t);
        const Vec3 pNext = eval(t + 0.01f);
        const Vec3 tang = NormalizeVec(Vec3{ pNext.x - p.x, pNext.y - p.y, pNext.z - p.z });
        const Vec3 up = (std::abs(tang.y) < 0.9f) ? Vec3{ 0.0f, 1.0f, 0.0f } : Vec3{ 1.0f, 0.0f, 0.0f };
        const Vec3 binorm = NormalizeVec(Vec3{
            tang.y * up.z - tang.z * up.y,
            tang.z * up.x - tang.x * up.z,
            tang.x * up.y - tang.y * up.x,
        });
        const Vec3 norm = NormalizeVec(Vec3{
            binorm.y * tang.z - binorm.z * tang.y,
            binorm.z * tang.x - binorm.x * tang.z,
            binorm.x * tang.y - binorm.y * tang.x,
        });
        for (int j = 0; j < minorSegs; ++j) {
            const float a = kTwoPi * (static_cast<float>(j) / static_cast<float>(minorSegs));
            const float ca = std::cos(a) * tubeR, sa = std::sin(a) * tubeR;
            outVerts.push_back(Vec3{
                p.x + norm.x * ca + binorm.x * sa,
                p.y + norm.y * ca + binorm.y * sa,
                p.z + norm.z * ca + binorm.z * sa,
            });
        }
    }
    for (int i = 0; i < majorSegs; ++i) {
        const int ni = (i + 1) % majorSegs;
        for (int j = 0; j < minorSegs; ++j) {
            const int nj = (j + 1) % minorSegs;
            const uint32_t a = base + static_cast<uint32_t>(i * minorSegs + j);
            const uint32_t b = base + static_cast<uint32_t>(ni * minorSegs + j);
            const uint32_t c = base + static_cast<uint32_t>(ni * minorSegs + nj);
            const uint32_t d = base + static_cast<uint32_t>(i * minorSegs + nj);
            outIndices.insert(outIndices.end(), { a, b, c, a, c, d });
        }
    }
}

bool PointInRectPad(int x, int y, const RECT& rc, int pad) noexcept {
    return x >= (rc.left - pad) && x <= (rc.right + pad) &&
           y >= (rc.top - pad) && y <= (rc.bottom + pad);
}

} // namespace

LoadingScreen::~LoadingScreen() {
    End();
}

void LoadingScreen::Begin(HWND hwnd) noexcept {
    ReleaseFonts();
    m_hwnd = hwnd;
    QueryPerformanceFrequency(&m_freq);
    QueryPerformanceCounter(&m_startCounter);
    m_lastFrameCounter = m_startCounter;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_progress = 0.0f;
        m_stage = "Initializing...";
    }

    m_displayProgress = 0.0f;
    m_elapsedSec = 0.0f;
    m_spawnTimer = 0.15f;
    m_shakeIntensity = 0.0f;
    m_sphereSpinBoost = 0.0f;
    m_sphereFlare = 0.0f;
    m_sphereAngleY = 0.0f;
    m_sphereAngleX = 0.35f;
    m_trailTimer = 0.0f;
    m_score = 0;
    m_combo = 0;
    m_comboTimer = 0.0f;
    m_poppedCount = 0;
    m_pulseCooldown = 0.0f;
    m_hasCursor = false;

    m_rng.seed(static_cast<uint32_t>(m_startCounter.LowPart ^ 0x9E3779B9u));
    m_targets.clear();
    m_shatteredTris.clear();
    m_particles.clear();
    m_rings.clear();
    m_popups.clear();
    InitStars();
    InitMeshlets();

    m_titleFont = CreateFontW(
        -24, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        CLEARTYPE_QUALITY, FF_SWISS, L"Segoe UI");
    m_bodyFont = CreateFontW(
        -15, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        CLEARTYPE_QUALITY, FF_SWISS, L"Segoe UI");
    m_smallFont = CreateFontW(
        -13, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        CLEARTYPE_QUALITY, FF_SWISS, L"Segoe UI");
    m_hudFont = CreateFontW(
        -16, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        CLEARTYPE_QUALITY, FF_SWISS, L"Segoe UI");
    m_popupFont = CreateFontW(
        -17, 0, 0, 0, FW_EXTRABOLD, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        CLEARTYPE_QUALITY, FF_SWISS, L"Segoe UI");

    m_active = (hwnd != nullptr);
    if (m_active) {
        RECT rc{};
        if (GetClientRect(hwnd, &rc)) {
            m_lastW = std::max(1, static_cast<int>(rc.right - rc.left));
            m_lastH = std::max(1, static_cast<int>(rc.bottom - rc.top));
            const RECT card = ComputeCardRect(m_lastW, m_lastH);
            for (int i = 0; i < 6; ++i) {
                SpawnTarget(m_lastW, m_lastH, card);
            }
        }
        Refresh();
    }
}

void LoadingScreen::Update(float progress, const char* stage) {
    const float clamped = std::clamp(progress, 0.0f, 1.0f);
    std::lock_guard<std::mutex> lock(m_mutex);
    m_progress = clamped;
    if (stage && stage[0] != '\0') {
        m_stage = stage;
    }
}

void LoadingScreen::HandlePaint() {
    if (!m_active || !m_hwnd || !IsWindow(m_hwnd)) {
        return;
    }

    PAINTSTRUCT ps{};
    HDC hdc = BeginPaint(m_hwnd, &ps);
    if (hdc) {
        RECT rc{};
        if (GetClientRect(m_hwnd, &rc)) {
            PaintToDc(hdc, rc.right - rc.left, rc.bottom - rc.top);
        }
    }
    EndPaint(m_hwnd, &ps);
}

void LoadingScreen::Refresh() {
    if (!m_active || !m_hwnd || !IsWindow(m_hwnd)) {
        return;
    }

    RECT rc{};
    if (!GetClientRect(m_hwnd, &rc)) {
        return;
    }
    const int w = rc.right - rc.left;
    const int h = rc.bottom - rc.top;
    if (w <= 0 || h <= 0) {
        return;
    }

    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    float dt = 0.016f;
    if (m_freq.QuadPart > 0) {
        dt = static_cast<float>(now.QuadPart - m_lastFrameCounter.QuadPart) /
             static_cast<float>(m_freq.QuadPart);
        m_elapsedSec = static_cast<float>(now.QuadPart - m_startCounter.QuadPart) /
                       static_cast<float>(m_freq.QuadPart);
    }
    m_lastFrameCounter = now;
    dt = std::clamp(dt, 0.001f, 0.05f);

    m_lastW = w;
    m_lastH = h;
    UpdateSimulation(dt, w, h);

    HDC hdc = GetDC(m_hwnd);
    if (!hdc) {
        return;
    }
    PaintToDc(hdc, w, h);
    ReleaseDC(m_hwnd, hdc);
}

void LoadingScreen::HandleMouseMove(int x, int y) {
    if (!m_active) {
        return;
    }
    m_cursorX = x;
    m_cursorY = y;
    m_hasCursor = true;
}

void LoadingScreen::HandleClick(int x, int y) {
    if (!m_active) {
        return;
    }
    m_cursorX = x;
    m_cursorY = y;
    m_hasCursor = true;

    const int w = std::max(1, m_lastW);
    const int h = std::max(1, m_lastH);

    // Check clicking the spinning 3D icosphere on the card for a fun spin boost!
    const RECT card = ComputeCardRect(w, h);
    const float sphereCx = static_cast<float>(card.right - 52);
    const float sphereCy = static_cast<float>(card.top + 48);
    const float sdx = static_cast<float>(x) - sphereCx;
    const float sdy = static_cast<float>(y) - sphereCy;
    if (sdx * sdx + sdy * sdy <= 40.0f * 40.0f) {
        m_sphereSpinBoost = std::min(12.0f, m_sphereSpinBoost + 4.5f);
        m_sphereFlare = 1.0f;
        SpawnBurst(sphereCx, sphereCy, RGB(110, 231, 255), 16, 80.0f, 240.0f);
        SpawnRing(sphereCx, sphereCy, RGB(52, 211, 153), 18.0f, 96.0f, 0.45f, 2);
        SpawnPopup(sphereCx, sphereCy - 26.0f, L"WHEEE!", RGB(110, 231, 255));
        return;
    }

    // Check targets (iterate back-to-front so topmost target pops first).
    bool hit = false;
    for (size_t i = m_targets.size(); i-- > 0;) {
        const Target& t = m_targets[i];
        const float dx = static_cast<float>(x) - t.x;
        const float dy = static_cast<float>(y) - t.y;
        const float hitR = t.radius + 18.0f;
        if (dx * dx + dy * dy <= hitR * hitR) {
            PopTarget(i, w, h, false);
            hit = true;
            break;
        }
    }

    if (!hit) {
        SpawnRing(static_cast<float>(x), static_cast<float>(y), RGB(71, 85, 105), 6.0f, 52.0f, 0.30f, 1);
        SpawnBurst(static_cast<float>(x), static_cast<float>(y), RGB(100, 116, 139), 5, 40.0f, 110.0f);
    }
}

void LoadingScreen::HandleKeyDown(WPARAM key) {
    if (!m_active) {
        return;
    }
    if (key == VK_SPACE) {
        TriggerPulse(std::max(1, m_lastW), std::max(1, m_lastH));
    }
}

void LoadingScreen::End() noexcept {
    m_active = false;
    m_hwnd = nullptr;
    m_targets.clear();
    m_shatteredTris.clear();
    m_particles.clear();
    m_rings.clear();
    m_popups.clear();
    ReleaseFonts();
}

void LoadingScreen::ReleaseFonts() noexcept {
    auto killFont = [](HFONT& f) {
        if (f) {
            DeleteObject(f);
            f = nullptr;
        }
    };
    killFont(m_titleFont);
    killFont(m_bodyFont);
    killFont(m_smallFont);
    killFont(m_hudFont);
    killFont(m_popupFont);
}

RECT LoadingScreen::ComputeCardRect(int w, int h) const noexcept {
    const int cardW = std::min(580, std::max(300, w - 64));
    const int cardH = 196;
    const int cardX = (w - cardW) / 2;
    const int cardY = (h - cardH) / 2;
    return RECT{ cardX, cardY, cardX + cardW, cardY + cardH };
}

float LoadingScreen::RandomFloat(float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    return dist(m_rng);
}

void LoadingScreen::InitStars() {
    m_stars.clear();
    m_stars.reserve(64);
    for (int i = 0; i < 64; ++i) {
        m_stars.push_back(Star{
            .x = RandomFloat(0.0f, 1.0f),
            .y = RandomFloat(0.0f, 0.78f),
            .depth = RandomFloat(0.25f, 1.0f),
            .phase = RandomFloat(0.0f, kTwoPi),
            .speed = RandomFloat(1.2f, 3.8f),
        });
    }
}

void LoadingScreen::InitMeshlets() {
    if (!m_meshletObjects.empty() && !m_cardSphere.tris.empty()) {
        return;
    }

    auto buildObject = [](const std::vector<Vec3>& meshVerts,
                          const std::vector<uint32_t>& meshIndices,
                          size_t maxV,
                          size_t maxT) -> MeshletObject {
        MeshletObject obj{};
        if (meshVerts.empty() || meshIndices.size() < 3) {
            return obj;
        }

        const size_t maxMeshlets = meshopt_buildMeshletsBound(meshIndices.size(), maxV, maxT);
        std::vector<meshopt_Meshlet> meshlets(maxMeshlets);
        std::vector<unsigned int> mVerts(maxMeshlets * maxV);
        std::vector<unsigned char> mTris(maxMeshlets * maxT * 3);

        const size_t count = meshopt_buildMeshlets(
            meshlets.data(),
            mVerts.data(),
            mTris.data(),
            meshIndices.data(),
            meshIndices.size(),
            &meshVerts[0].x,
            meshVerts.size(),
            sizeof(Vec3),
            maxV,
            maxT,
            0.25f);

        // Normalize bounding radius to 1.0 around origin.
        float maxDistSq = 0.0f;
        for (const Vec3& v : meshVerts) {
            maxDistSq = std::max(maxDistSq, v.x * v.x + v.y * v.y + v.z * v.z);
        }
        const float normScale = (maxDistSq > 1e-8f) ? (1.0f / std::sqrt(maxDistSq)) : 1.0f;

        obj.meshletCount = static_cast<uint32_t>(count);
        obj.verts.reserve(meshVerts.size());
        for (const Vec3& v : meshVerts) {
            obj.verts.push_back(MeshletVec3{ v.x * normScale, v.y * normScale, v.z * normScale });
        }

        obj.tris.reserve(meshIndices.size() / 3);
        for (size_t mi = 0; mi < count; ++mi) {
            const meshopt_Meshlet& m = meshlets[mi];
            const COLORREF col = HashMeshletColor(static_cast<uint32_t>(mi));
            for (unsigned int ti = 0; ti < m.triangle_count; ++ti) {
                const uint32_t i0 = mVerts[m.vertex_offset + mTris[m.triangle_offset + ti * 3 + 0]];
                const uint32_t i1 = mVerts[m.vertex_offset + mTris[m.triangle_offset + ti * 3 + 1]];
                const uint32_t i2 = mVerts[m.vertex_offset + mTris[m.triangle_offset + ti * 3 + 2]];
                const MeshletVec3& v0 = obj.verts[i0];
                const MeshletVec3& v1 = obj.verts[i1];
                const MeshletVec3& v2 = obj.verts[i2];
                const Vec3 e1{ v1.x - v0.x, v1.y - v0.y, v1.z - v0.z };
                const Vec3 e2{ v2.x - v0.x, v2.y - v0.y, v2.z - v0.z };
                const Vec3 n = NormalizeVec(Vec3{
                    e1.y * e2.z - e1.z * e2.y,
                    e1.z * e2.x - e1.x * e2.z,
                    e1.x * e2.y - e1.y * e2.x,
                });
                obj.tris.push_back(MeshletObjectTri{
                    static_cast<uint16_t>(i0),
                    static_cast<uint16_t>(i1),
                    static_cast<uint16_t>(i2),
                    static_cast<uint32_t>(mi),
                    MeshletVec3{ n.x, n.y, n.z },
                    col,
                });
            }
        }
        return obj;
    };

    std::vector<Vec3> verts;
    std::vector<uint32_t> indices;

    // Smooth subdivided icosphere for the spinning loading card showcase.
    AppendSubdividedIcosphere(verts, indices, 2);
    m_cardSphere = buildObject(verts, indices, 24, 20);

    // Floating multi-meshlet 3D objects (8 distinct shapes, each partitioned into color-coded meshlet patches).
    m_meshletObjects.clear();
    m_meshletObjects.reserve(8);

    auto addShape = [&](auto&& builder, size_t maxV, size_t maxT) {
        verts.clear();
        indices.clear();
        builder(verts, indices);
        m_meshletObjects.push_back(buildObject(verts, indices, maxV, maxT));
    };

    // 1. Subdivided Icosphere (ball)
    addShape([](auto& v, auto& idx) { AppendSubdividedIcosphere(v, idx, 1); }, 16, 12);
    // 2. Torus (donut)
    addShape([](auto& v, auto& idx) { AppendTorus(v, idx, 14, 8, 1.0f, 0.42f); }, 20, 16);
    // 3. Subdivided Cube
    addShape([](auto& v, auto& idx) { AppendSubdividedCube(v, idx, 3); }, 18, 14);
    // 4. Cylinder
    addShape([](auto& v, auto& idx) { AppendCylinder(v, idx, 12, 3, 0.72f, 0.95f); }, 16, 12);
    // 5. Cone
    addShape([](auto& v, auto& idx) { AppendCone(v, idx, 14, 3, 0.85f, 1.85f); }, 16, 12);
    // 6. Capsule
    addShape([](auto& v, auto& idx) { AppendCapsule(v, idx, 12, 3, 0.56f, 0.68f); }, 18, 14);
    // 7. Subdivided Pyramid
    addShape([](auto& v, auto& idx) { AppendSubdividedPyramid(v, idx, 3); }, 16, 12);
    // 8. Trefoil Knot
    addShape([](auto& v, auto& idx) { AppendTrefoilKnot(v, idx, 24, 6, 0.58f); }, 20, 16);
}

void LoadingScreen::SpawnMeshletShatter(const Target& target, float drawScale, int shakeX, int shakeY) {
    if (m_meshletObjects.empty()) {
        return;
    }
    const MeshletObject& obj = m_meshletObjects[target.meshletIndex % m_meshletObjects.size()];
    const RotMatrix3 rot = MakeRotationXYZ(target.angleX, target.angleY, target.angleZ);
    const Vec3 lightDir = NormalizeVec(Vec3{ -0.40f, -0.50f, 0.77f });

    std::array<float, 256> px{};
    std::array<float, 256> py{};
    const size_t vCount = std::min(obj.verts.size(), px.size());
    for (size_t i = 0; i < vCount; ++i) {
        const MeshletVec3& lv = obj.verts[i];
        const Vec3 rv = TransformVec(rot, lv.x, lv.y, lv.z);
        const float persp = 3.2f / (3.2f - rv.z * 0.65f);
        px[i] = target.x + static_cast<float>(shakeX) + rv.x * drawScale * persp;
        py[i] = target.y + static_cast<float>(shakeY) + rv.y * drawScale * persp;
    }

    const float originX = target.x + static_cast<float>(shakeX);
    const float originY = target.y + static_cast<float>(shakeY);
    const size_t maxShards = 36;
    size_t spawned = 0;
    const size_t stride = (obj.tris.size() > maxShards) ? (obj.tris.size() / maxShards) : 1;
    for (size_t ti = 0; ti < obj.tris.size() && spawned < maxShards; ti += stride) {
        const MeshletObjectTri& tri = obj.tris[ti];
        if (tri.i0 >= vCount || tri.i1 >= vCount || tri.i2 >= vCount) {
            continue;
        }
        const Vec3 rn = TransformVec(rot, tri.normal.x, tri.normal.y, tri.normal.z);
        if (rn.z < -0.15f) {
            continue;
        }
        if (m_shatteredTris.size() >= kMaxShatteredTris) {
            m_shatteredTris.erase(m_shatteredTris.begin());
        }
        const float cx = (px[tri.i0] + px[tri.i1] + px[tri.i2]) / 3.0f;
        const float cy = (py[tri.i0] + py[tri.i1] + py[tri.i2]) / 3.0f;
        float dx = cx - originX;
        float dy = cy - originY;
        const float dLen = std::sqrt(dx * dx + dy * dy);
        if (dLen > 0.5f) {
            dx /= dLen;
            dy /= dLen;
        } else {
            const float a = RandomFloat(0.0f, kTwoPi);
            dx = std::cos(a);
            dy = std::sin(a);
        }

        const float ndotl = std::max(0.0f, rn.x * lightDir.x + rn.y * lightDir.y + rn.z * lightDir.z);
        const COLORREF baseCol = (target.kind == TargetKind::Golden) ? HashGoldenMeshletColor(tri.meshletId) : tri.color;
        const COLORREF shade = LerpColor(RGB(36, 40, 56), baseCol, 0.55f + ndotl * 0.45f);
        const float speed = RandomFloat(95.0f, 225.0f);

        m_shatteredTris.push_back(ShatteredTri{
            .x = cx,
            .y = cy,
            .vx = dx * speed + RandomFloat(-35.0f, 35.0f),
            .vy = dy * speed - RandomFloat(40.0f, 110.0f),
            .angle = 0.0f,
            .spin = RandomFloat(-7.0f, 7.0f),
            .age = 0.0f,
            .maxAge = RandomFloat(0.55f, 1.00f),
            .color = shade,
            .p0x = px[tri.i0] - cx, .p0y = py[tri.i0] - cy,
            .p1x = px[tri.i1] - cx, .p1y = py[tri.i1] - cy,
            .p2x = px[tri.i2] - cx, .p2y = py[tri.i2] - cy,
        });
        ++spawned;
    }
}

void LoadingScreen::SpawnBurst(float x, float y, COLORREF color, int count, float minSpeed, float maxSpeed) {
    for (int i = 0; i < count; ++i) {
        if (m_particles.size() >= kMaxParticles) {
            m_particles.erase(m_particles.begin());
        }
        const float angle = RandomFloat(0.0f, kTwoPi);
        const float speed = RandomFloat(minSpeed, maxSpeed);
        m_particles.push_back(Particle{
            .x = x,
            .y = y,
            .vx = std::cos(angle) * speed,
            .vy = std::sin(angle) * speed,
            .age = 0.0f,
            .maxAge = RandomFloat(0.32f, 0.72f),
            .size = RandomFloat(2.0f, 4.5f),
            .color = LerpColor(color, RGB(255, 255, 255), RandomFloat(0.0f, 0.35f)),
        });
    }
}

void LoadingScreen::SpawnRing(float x, float y, COLORREF color, float startR, float endR, float maxAge, int thickness) {
    m_rings.push_back(Ring{
        .x = x,
        .y = y,
        .age = 0.0f,
        .maxAge = maxAge,
        .startRadius = startR,
        .endRadius = endR,
        .color = color,
        .thickness = thickness,
    });
}

void LoadingScreen::SpawnPopup(float x, float y, const std::wstring& text, COLORREF color) {
    m_popups.push_back(FloatingText{
        .x = x,
        .y = y,
        .vy = -52.0f,
        .age = 0.0f,
        .maxAge = 0.95f,
        .color = color,
        .text = text,
    });
}

void LoadingScreen::SpawnTarget(int w, int h, const RECT& cardRect) {
    const float roll = RandomFloat(0.0f, 1.0f);
    TargetKind kind = TargetKind::Standard;
    COLORREF color = RGB(56, 189, 248);
    float radius = RandomFloat(34.0f, 44.0f);
    float speed = RandomFloat(40.0f, 82.0f);
    float maxLife = RandomFloat(7.5f, 11.5f);

    if (roll > 0.88f) {
        kind = TargetKind::Golden;
        color = RGB(255, 224, 102);
        radius = 36.0f;
        speed = RandomFloat(108.0f, 155.0f);
        maxLife = 5.8f;
    } else if (roll > 0.65f) {
        kind = TargetKind::Speedster;
        color = RGB(255, 148, 198);
        radius = 33.0f;
        speed = RandomFloat(86.0f, 124.0f);
        maxLife = 6.8f;
    } else if (roll > 0.35f) {
        color = RGB(52, 211, 153);
    } else {
        color = RGB(167, 139, 250);
    }

    float x = 80.0f;
    float y = 80.0f;
    const int margin = 60;
    const int maxX = std::max(margin + 1, w - margin);
    const int maxY = std::max(margin + 1, h - margin);
    for (int attempt = 0; attempt < 20; ++attempt) {
        x = RandomFloat(static_cast<float>(margin), static_cast<float>(maxX));
        y = RandomFloat(static_cast<float>(margin + 24), static_cast<float>(maxY));
        if (!PointInRectPad(static_cast<int>(x), static_cast<int>(y), cardRect, 42)) {
            break;
        }
    }

    const size_t meshletIndex = m_meshletObjects.empty() ? 0 : (static_cast<size_t>(m_rng()) % m_meshletObjects.size());
    const float dir = RandomFloat(0.0f, kTwoPi);
    const float spinSign = (m_rng() % 2 == 0) ? 1.0f : -1.0f;
    m_targets.push_back(Target{
        .x = x,
        .y = y,
        .vx = std::cos(dir) * speed,
        .vy = std::sin(dir) * speed,
        .radius = radius,
        .angleX = RandomFloat(0.0f, kTwoPi),
        .angleY = RandomFloat(0.0f, kTwoPi),
        .angleZ = RandomFloat(0.0f, kTwoPi),
        .spinX = RandomFloat(0.6f, 1.5f) * spinSign,
        .spinY = RandomFloat(1.0f, 2.2f) * ((m_rng() % 2 == 0) ? 1.0f : -1.0f),
        .spinZ = RandomFloat(0.3f, 0.9f) * spinSign,
        .life = 0.0f,
        .maxLife = maxLife,
        .meshletIndex = meshletIndex,
        .kind = kind,
        .color = color,
    });
}

void LoadingScreen::PopTarget(size_t index, int /*w*/, int /*h*/, bool fromPulse) {
    if (index >= m_targets.size()) {
        return;
    }
    const Target t = m_targets[index];
    m_targets.erase(m_targets.begin() + static_cast<ptrdiff_t>(index));

    m_combo = std::min<uint32_t>(m_combo + 1u, 99u);
    m_comboTimer = kComboDurationSec;
    ++m_poppedCount;

    uint32_t basePts = 100u;
    int sparkCount = 12;
    if (t.kind == TargetKind::Golden) {
        basePts = 500u;
        sparkCount = 22;
        m_shakeIntensity = std::max(m_shakeIntensity, 7.0f);
    } else if (t.kind == TargetKind::Speedster) {
        basePts = 250u;
        sparkCount = 16;
        m_shakeIntensity = std::max(m_shakeIntensity, 4.5f);
    } else {
        m_shakeIntensity = std::max(m_shakeIntensity, 2.5f);
    }

    const uint32_t gained = basePts * m_combo;
    m_score += gained;
    if (m_score > m_bestScore) {
        m_bestScore = m_score;
    }

    m_sphereSpinBoost = std::min(10.0f, m_sphereSpinBoost + (fromPulse ? 0.6f : 1.2f));
    m_sphereFlare = std::max(m_sphereFlare, 0.55f);

    const float fadeIn = std::clamp(t.life / 0.25f, 0.0f, 1.0f);
    const float fadeOut = std::clamp((t.maxLife - t.life) / 0.6f, 0.0f, 1.0f);
    const float vis = std::min(fadeIn, fadeOut);
    SpawnMeshletShatter(t, t.radius * std::max(0.55f, vis), 0, 0);
    SpawnBurst(t.x, t.y, t.color, sparkCount, 65.0f, 220.0f);
    SpawnRing(t.x, t.y, t.color, t.radius * 0.45f, t.radius * 3.1f, 0.42f, 2);

    uint32_t meshletCount = 0;
    if (!m_meshletObjects.empty()) {
        meshletCount = m_meshletObjects[t.meshletIndex % m_meshletObjects.size()].meshletCount;
    }

    wchar_t buf[64]{};
    if (t.kind == TargetKind::Golden) {
        swprintf_s(buf, L"LOD0 +%u! (%uM)", gained, meshletCount);
    } else if (m_combo > 1u) {
        swprintf_s(buf, L"+%u x%u (%uM)", gained, m_combo, meshletCount);
    } else {
        swprintf_s(buf, L"+%u (%uM)", gained, meshletCount);
    }
    SpawnPopup(t.x, t.y - 12.0f, buf, t.color);
}

void LoadingScreen::TriggerPulse(int w, int h) {
    if (m_pulseCooldown > 0.0f) {
        return;
    }
    m_pulseCooldown = kPulseCooldownSec;

    const float originX = m_hasCursor ? static_cast<float>(m_cursorX) : static_cast<float>(w) * 0.5f;
    const float originY = m_hasCursor ? static_cast<float>(m_cursorY) : static_cast<float>(h) * 0.5f;
    SpawnRing(originX, originY, RGB(56, 189, 248), 16.0f, kPulseRadiusPx, 0.48f, 3);
    SpawnRing(originX, originY, RGB(52, 211, 153), 10.0f, kPulseRadiusPx * 0.72f, 0.36f, 2);
    m_shakeIntensity = std::max(m_shakeIntensity, 6.0f);
    m_sphereFlare = 0.9f;
    m_sphereSpinBoost = std::min(12.0f, m_sphereSpinBoost + 3.0f);

    int popped = 0;
    for (size_t i = m_targets.size(); i-- > 0;) {
        const float dx = m_targets[i].x - originX;
        const float dy = m_targets[i].y - originY;
        if (dx * dx + dy * dy <= kPulseRadiusPx * kPulseRadiusPx) {
            PopTarget(i, w, h, true);
            ++popped;
        }
    }
    if (popped == 0) {
        SpawnPopup(originX, originY - 16.0f, L"PULSE!", RGB(56, 189, 248));
    }
}

void LoadingScreen::UpdateSimulation(float dt, int w, int h) {
    float targetProgress = 0.0f;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        targetProgress = m_progress;
    }
    // Smooth eased bar catch-up so jumps never look choppy.
    const float diff = targetProgress - m_displayProgress;
    if (diff > 0.0f) {
        m_displayProgress += diff * std::min(1.0f, dt * 6.5f);
    } else {
        m_displayProgress = targetProgress;
    }

    // 3D sphere rotation
    m_sphereAngleY += dt * (0.85f + m_sphereSpinBoost);
    m_sphereAngleX += dt * (0.28f + m_sphereSpinBoost * 0.3f);
    m_sphereSpinBoost *= std::max(0.0f, 1.0f - dt * 2.1f);
    m_sphereFlare = std::max(0.0f, m_sphereFlare - dt * 2.4f);

    // Shake & cooldowns
    m_shakeIntensity = std::max(0.0f, m_shakeIntensity - dt * 24.0f);
    m_pulseCooldown = std::max(0.0f, m_pulseCooldown - dt);

    if (m_combo > 0u) {
        m_comboTimer -= dt;
        if (m_comboTimer <= 0.0f) {
            m_combo = 0u;
            m_comboTimer = 0.0f;
        }
    }

    // Subtle cursor sparkle trail
    if (m_hasCursor) {
        m_trailTimer -= dt;
        if (m_trailTimer <= 0.0f && m_particles.size() < kMaxParticles - 16) {
            m_trailTimer = 0.045f;
            m_particles.push_back(Particle{
                .x = static_cast<float>(m_cursorX) + RandomFloat(-4.0f, 4.0f),
                .y = static_cast<float>(m_cursorY) + RandomFloat(-4.0f, 4.0f),
                .vx = RandomFloat(-16.0f, 16.0f),
                .vy = RandomFloat(-26.0f, -6.0f),
                .age = 0.0f,
                .maxAge = RandomFloat(0.20f, 0.36f),
                .size = 2.0f,
                .color = RGB(56, 189, 248),
            });
        }
    }

    // Spawn new meshlet targets
    const RECT card = ComputeCardRect(w, h);
    m_spawnTimer -= dt;
    if (m_spawnTimer <= 0.0f && m_targets.size() < kMaxTargets) {
        SpawnTarget(w, h, card);
        m_spawnTimer = (m_targets.size() < 4) ? 0.35f : 0.85f;
    }

    // Update targets
    const float minX = 28.0f;
    const float maxX = std::max(minX + 1.0f, static_cast<float>(w) - 28.0f);
    const float minY = 58.0f;
    const float maxY = std::max(minY + 1.0f, static_cast<float>(h) - 28.0f);
    for (size_t i = m_targets.size(); i-- > 0;) {
        Target& t = m_targets[i];
        t.life += dt;
        if (t.life >= t.maxLife) {
            m_targets.erase(m_targets.begin() + static_cast<ptrdiff_t>(i));
            continue;
        }
        t.x += t.vx * dt;
        t.y += t.vy * dt;
        t.angleX += t.spinX * dt;
        t.angleY += t.spinY * dt;
        t.angleZ += t.spinZ * dt;
        if (t.x - t.radius < minX) { t.x = minX + t.radius; t.vx = std::abs(t.vx); }
        if (t.x + t.radius > maxX) { t.x = maxX - t.radius; t.vx = -std::abs(t.vx); }
        if (t.y - t.radius < minY) { t.y = minY + t.radius; t.vy = std::abs(t.vy); }
        if (t.y + t.radius > maxY) { t.y = maxY - t.radius; t.vy = -std::abs(t.vy); }
    }

    // Update shattered triangle debris from popped meshlets
    for (size_t i = m_shatteredTris.size(); i-- > 0;) {
        ShatteredTri& st = m_shatteredTris[i];
        st.age += dt;
        if (st.age >= st.maxAge) {
            m_shatteredTris.erase(m_shatteredTris.begin() + static_cast<ptrdiff_t>(i));
            continue;
        }
        st.x += st.vx * dt;
        st.y += st.vy * dt;
        st.vy += 320.0f * dt;
        st.vx *= std::max(0.0f, 1.0f - dt * 1.1f);
        st.angle += st.spin * dt;
    }

    // Update particles
    for (size_t i = m_particles.size(); i-- > 0;) {
        Particle& p = m_particles[i];
        p.age += dt;
        if (p.age >= p.maxAge) {
            m_particles.erase(m_particles.begin() + static_cast<ptrdiff_t>(i));
            continue;
        }
        p.x += p.vx * dt;
        p.y += p.vy * dt;
        p.vy += 260.0f * dt;
        p.vx *= std::max(0.0f, 1.0f - dt * 1.4f);
    }

    // Update rings
    for (size_t i = m_rings.size(); i-- > 0;) {
        Ring& r = m_rings[i];
        r.age += dt;
        if (r.age >= r.maxAge) {
            m_rings.erase(m_rings.begin() + static_cast<ptrdiff_t>(i));
        }
    }

    // Update floating text popups
    for (size_t i = m_popups.size(); i-- > 0;) {
        FloatingText& f = m_popups[i];
        f.age += dt;
        if (f.age >= f.maxAge) {
            m_popups.erase(m_popups.begin() + static_cast<ptrdiff_t>(i));
            continue;
        }
        f.y += f.vy * dt;
        f.vy *= std::max(0.0f, 1.0f - dt * 2.2f);
    }
}

void LoadingScreen::DrawBackgroundGrid(HDC dc, int w, int h, float elapsedSec) const {
    const int horizonY = static_cast<int>(static_cast<float>(h) * 0.62f);
    const int vanishX = w / 2 + (m_hasCursor ? static_cast<int>((m_cursorX - w / 2) * 0.08f) : 0);

    // Horizon glow line
    HPEN horizonPen = CreatePen(PS_SOLID, 1, RGB(34, 82, 128));
    HGDIOBJ oldPen = SelectObject(dc, horizonPen);
    MoveToEx(dc, 0, horizonY, nullptr);
    LineTo(dc, w, horizonY);
    SelectObject(dc, oldPen);
    DeleteObject(horizonPen);

    // Perspective vertical lines
    HPEN gridPen = CreatePen(PS_SOLID, 1, RGB(18, 32, 56));
    oldPen = SelectObject(dc, gridPen);
    const int numCols = 14;
    for (int i = -numCols; i <= numCols; ++i) {
        const float spread = static_cast<float>(i) / static_cast<float>(numCols);
        const int topX = vanishX + static_cast<int>(spread * w * 0.22f);
        const int botX = vanishX + static_cast<int>(spread * w * 1.45f);
        MoveToEx(dc, topX, horizonY, nullptr);
        LineTo(dc, botX, h);
    }

    // Scrolling horizontal grid lines with perspective compression
    const float scroll = std::fmod(elapsedSec * 0.55f, 1.0f);
    const int numRows = 11;
    for (int i = 0; i < numRows; ++i) {
        const float t = (static_cast<float>(i) + scroll) / static_cast<float>(numRows);
        const float persp = t * t;
        const int y = horizonY + static_cast<int>(persp * static_cast<float>(h - horizonY));
        MoveToEx(dc, 0, y, nullptr);
        LineTo(dc, w, y);
    }

    SelectObject(dc, oldPen);
    DeleteObject(gridPen);
}

void LoadingScreen::DrawMeshletCluster(HDC dc, const Target& target, float cx, float cy, float drawScale, float vis) const {
    if (m_meshletObjects.empty() || drawScale < 2.0f) {
        return;
    }
    const MeshletObject& obj = m_meshletObjects[target.meshletIndex % m_meshletObjects.size()];
    const RotMatrix3 rot = MakeRotationXYZ(target.angleX, target.angleY, target.angleZ);
    const Vec3 lightDir = NormalizeVec(Vec3{ -0.38f, -0.48f, 0.79f });

    std::array<POINT, 256> proj{};
    std::array<float, 256> depth{};
    const size_t vCount = std::min(obj.verts.size(), proj.size());
    for (size_t i = 0; i < vCount; ++i) {
        const MeshletVec3& lv = obj.verts[i];
        const Vec3 rv = TransformVec(rot, lv.x, lv.y, lv.z);
        const float persp = 3.2f / (3.2f - rv.z * 0.65f);
        proj[i].x = static_cast<LONG>(std::lround(cx + rv.x * drawScale * persp));
        proj[i].y = static_cast<LONG>(std::lround(cy + rv.y * drawScale * persp));
        depth[i] = rv.z;
    }

    struct VisibleTri {
        uint16_t i0, i1, i2;
        float avgZ;
        float lit;
        COLORREF color;
    };
    std::array<VisibleTri, 384> visible{};
    size_t visCount = 0;
    const bool isGolden = (target.kind == TargetKind::Golden);
    const bool isSphere = (target.meshletIndex % m_meshletObjects.size()) == 0;
    for (const MeshletObjectTri& tri : obj.tris) {
        if (tri.i0 >= vCount || tri.i1 >= vCount || tri.i2 >= vCount || visCount >= visible.size()) {
            continue;
        }
        const Vec3 rn = TransformVec(rot, tri.normal.x, tri.normal.y, tri.normal.z);
        if (isSphere && rn.z <= -0.04f) {
            continue; // backface cull closed sphere
        }
        const float nDot = isSphere
            ? std::max(0.0f, rn.x * lightDir.x + rn.y * lightDir.y + rn.z * lightDir.z)
            : std::abs(rn.x * lightDir.x + rn.y * lightDir.y + rn.z * lightDir.z);
        const float lit = std::clamp(0.54f + nDot * 0.46f, 0.48f, 1.0f);
        const float avgZ = (depth[tri.i0] + depth[tri.i1] + depth[tri.i2]) / 3.0f;
        const COLORREF baseCol = isGolden ? HashGoldenMeshletColor(tri.meshletId) : tri.color;
        visible[visCount++] = VisibleTri{ tri.i0, tri.i1, tri.i2, avgZ, lit, baseCol };
    }
    std::sort(visible.begin(), visible.begin() + static_cast<ptrdiff_t>(visCount),
        [](const VisibleTri& a, const VisibleTri& b) { return a.avgZ < b.avgZ; });

    const COLORREF bgCol = RGB(8, 11, 20);
    HGDIOBJ oldBr = SelectObject(dc, GetStockObject(DC_BRUSH));
    HGDIOBJ oldPen = SelectObject(dc, GetStockObject(DC_PEN));
    for (size_t i = 0; i < visCount; ++i) {
        const VisibleTri& vt = visible[i];
        const COLORREF shaded = LerpColor(RGB(34, 38, 54), vt.color, vt.lit);
        const COLORREF fillCol = (vis < 0.99f) ? LerpColor(bgCol, shaded, vis) : shaded;
        SetDCBrushColor(dc, fillCol);
        SetDCPenColor(dc, fillCol);
        const POINT triPts[3] = { proj[vt.i0], proj[vt.i1], proj[vt.i2] };
        Polygon(dc, triPts, 3);
    }

    SelectObject(dc, oldPen);
    SelectObject(dc, oldBr);
}

void LoadingScreen::DrawIcosphere(HDC dc, float cx, float cy, float radius, float elapsedSec, float flare) const {
    const float tiltX = m_hasCursor
        ? std::clamp((static_cast<float>(m_cursorY) - cy) * 0.0012f, -0.55f, 0.55f)
        : 0.0f;
    const float tiltY = m_hasCursor
        ? std::clamp((static_cast<float>(m_cursorX) - cx) * 0.0012f, -0.55f, 0.55f)
        : 0.0f;

    const RotMatrix3 rot = MakeRotationXYZ(m_sphereAngleX + tiltX, m_sphereAngleY + tiltY, 0.0f);
    const float pulse = 1.0f + 0.04f * std::sin(elapsedSec * 4.2f) + flare * 0.14f;
    const Vec3 lightDir = NormalizeVec(Vec3{ -0.38f, -0.48f, 0.79f });

    // Vivid rainbow multi-meshlet showcase sphere (zero per-triangle allocations or GDI handles).
    if (!m_cardSphere.verts.empty() && !m_cardSphere.tris.empty()) {
        std::array<POINT, 256> proj{};
        std::array<float, 256> depth{};
        const size_t vCount = std::min(m_cardSphere.verts.size(), proj.size());
        for (size_t i = 0; i < vCount; ++i) {
            const MeshletVec3& v = m_cardSphere.verts[i];
            const Vec3 rv = TransformVec(rot, v.x, v.y, v.z);
            const float persp = 3.0f / (3.0f - rv.z * 0.55f);
            proj[i].x = static_cast<LONG>(std::lround(cx + rv.x * radius * pulse * persp));
            proj[i].y = static_cast<LONG>(std::lround(cy + rv.y * radius * pulse * persp));
            depth[i] = rv.z;
        }

        struct VisibleSphereTri {
            uint16_t i0, i1, i2;
            float avgZ;
            float lit;
            COLORREF color;
        };
        std::array<VisibleSphereTri, 384> visible{};
        size_t visCount = 0;
        for (const MeshletObjectTri& tri : m_cardSphere.tris) {
            if (tri.i0 >= vCount || tri.i1 >= vCount || tri.i2 >= vCount || visCount >= visible.size()) {
                continue;
            }
            const Vec3 rn = TransformVec(rot, tri.normal.x, tri.normal.y, tri.normal.z);
            if (rn.z <= -0.02f) {
                continue; // backface cull
            }
            const float ndotl = std::max(0.0f, rn.x * lightDir.x + rn.y * lightDir.y + rn.z * lightDir.z);
            const float lit = std::clamp(0.54f + ndotl * 0.46f, 0.48f, 1.0f);
            const float avgZ = (depth[tri.i0] + depth[tri.i1] + depth[tri.i2]) / 3.0f;
            visible[visCount++] = VisibleSphereTri{ tri.i0, tri.i1, tri.i2, avgZ, lit, tri.color };
        }

        std::sort(visible.begin(), visible.begin() + static_cast<ptrdiff_t>(visCount),
            [](const VisibleSphereTri& a, const VisibleSphereTri& b) { return a.avgZ < b.avgZ; });

        HGDIOBJ oldBr = SelectObject(dc, GetStockObject(DC_BRUSH));
        HGDIOBJ oldPen = SelectObject(dc, GetStockObject(DC_PEN));
        for (size_t i = 0; i < visCount; ++i) {
            const VisibleSphereTri& vt = visible[i];
            const COLORREF shaded = LerpColor(RGB(34, 38, 54), vt.color, vt.lit);
            const COLORREF finalCol = (flare > 0.01f) ? LerpColor(shaded, RGB(255, 255, 255), flare * 0.6f) : shaded;
            SetDCBrushColor(dc, finalCol);
            SetDCPenColor(dc, finalCol);
            const POINT triPts[3] = { proj[vt.i0], proj[vt.i1], proj[vt.i2] };
            Polygon(dc, triPts, 3);
        }
        SelectObject(dc, oldPen);
        SelectObject(dc, oldBr);
        return;
    }

    // Fallback wireframe if sphere mesh wasn't initialized yet.
    const auto& verts = GetIcoVertices();
    std::array<POINT, 12> projected{};
    std::array<float, 12> depth{};
    for (size_t i = 0; i < verts.size(); ++i) {
        const Vec3& v = verts[i];
        const Vec3 rv = TransformVec(rot, v.x, v.y, v.z);
        const float persp = 2.8f / (2.8f - rv.z * 0.65f);
        projected[i].x = static_cast<LONG>(std::lround(cx + rv.x * radius * pulse * persp));
        projected[i].y = static_cast<LONG>(std::lround(cy + rv.y * radius * pulse * persp));
        depth[i] = rv.z;
    }
    const COLORREF backCol = LerpColor(RGB(28, 72, 112), RGB(255, 255, 255), flare * 0.5f);
    const COLORREF frontCol = LerpColor(RGB(56, 189, 248), RGB(255, 255, 255), flare * 0.75f);
    for (const auto& [a, b] : kIcoEdges) {
        const float avgZ = (depth[a] + depth[b]) * 0.5f;
        const float t = std::clamp((avgZ + 1.0f) * 0.5f, 0.0f, 1.0f);
        const COLORREF col = LerpColor(backCol, frontCol, t);
        HPEN pen = CreatePen(PS_SOLID, (avgZ > 0.2f) ? 2 : 1, col);
        HGDIOBJ oldPen = SelectObject(dc, pen);
        MoveToEx(dc, projected[a].x, projected[a].y, nullptr);
        LineTo(dc, projected[b].x, projected[b].y);
        SelectObject(dc, oldPen);
        DeleteObject(pen);
    }
}

void LoadingScreen::PaintToDc(HDC targetDc, int w, int h) {
    if (!targetDc || w <= 0 || h <= 0) {
        return;
    }

    float targetProgress = 0.0f;
    std::string stage;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        targetProgress = m_progress;
        stage = m_stage;
    }

    HDC memDc = CreateCompatibleDC(targetDc);
    HBITMAP bmp = CreateCompatibleBitmap(targetDc, w, h);
    if (!memDc || !bmp) {
        if (bmp) {
            DeleteObject(bmp);
        }
        if (memDc) {
            DeleteDC(memDc);
        }
        return;
    }

    HGDIOBJ oldBmp = SelectObject(memDc, bmp);
    SetBkMode(memDc, TRANSPARENT);

    // Subtle micro-screenshake offset
    const int shakeX = (m_shakeIntensity > 0.2f)
        ? static_cast<int>(RandomFloat(-m_shakeIntensity, m_shakeIntensity))
        : 0;
    const int shakeY = (m_shakeIntensity > 0.2f)
        ? static_cast<int>(RandomFloat(-m_shakeIntensity, m_shakeIntensity))
        : 0;

    // Deep space background
    const RECT rc{ 0, 0, w, h };
    HBRUSH bgBrush = CreateSolidBrush(RGB(8, 11, 20));
    FillRect(memDc, &rc, bgBrush);
    DeleteObject(bgBrush);

    // Twinkling parallax stars
    const float parallaxX = m_hasCursor ? static_cast<float>(m_cursorX - w / 2) * 0.025f : 0.0f;
    const float parallaxY = m_hasCursor ? static_cast<float>(m_cursorY - h / 2) * 0.025f : 0.0f;
    for (const Star& s : m_stars) {
        const float twinkle = 0.45f + 0.55f * std::sin(m_elapsedSec * s.speed + s.phase);
        const int sx = static_cast<int>(s.x * w - parallaxX * s.depth);
        const int sy = static_cast<int>(s.y * h - parallaxY * s.depth);
        const int sz = (s.depth > 0.78f) ? 2 : 1;
        const COLORREF col = LerpColor(RGB(30, 48, 76), RGB(186, 230, 253), twinkle * s.depth);
        HBRUSH starBrush = CreateSolidBrush(col);
        const RECT sr{ sx, sy, sx + sz, sy + sz };
        FillRect(memDc, &sr, starBrush);
        DeleteObject(starBrush);
    }

    // Scrolling perspective horizon grid
    DrawBackgroundGrid(memDc, w, h, m_elapsedSec);

    // Expanding shockwave rings
    for (const Ring& r : m_rings) {
        const float t = std::clamp(r.age / r.maxAge, 0.0f, 1.0f);
        const float rad = r.startRadius + (r.endRadius - r.startRadius) * (1.0f - (1.0f - t) * (1.0f - t));
        const COLORREF col = LerpColor(r.color, RGB(12, 18, 30), t * t);
        HPEN pen = CreatePen(PS_SOLID, r.thickness, col);
        HGDIOBJ oldPen = SelectObject(memDc, pen);
        HGDIOBJ oldBrush = SelectObject(memDc, GetStockObject(HOLLOW_BRUSH));
        Ellipse(memDc,
            static_cast<int>(r.x - rad) + shakeX,
            static_cast<int>(r.y - rad) + shakeY,
            static_cast<int>(r.x + rad) + shakeX,
            static_cast<int>(r.y + rad) + shakeY);
        SelectObject(memDc, oldBrush);
        SelectObject(memDc, oldPen);
        DeleteObject(pen);
    }

    // Playable spinning real meshoptimizer-built 3D meshlet clusters
    for (const Target& t : m_targets) {
        const float fadeIn = std::clamp(t.life / 0.25f, 0.0f, 1.0f);
        const float fadeOut = std::clamp((t.maxLife - t.life) / 0.6f, 0.0f, 1.0f);
        const float vis = std::min(fadeIn, fadeOut);
        const float pulse = 1.0f + 0.06f * std::sin(m_elapsedSec * 6.5f + t.angleY);
        const float drawScale = t.radius * vis * pulse;
        if (drawScale < 2.0f) {
            continue;
        }
        const float tx = t.x + static_cast<float>(shakeX);
        const float ty = t.y + static_cast<float>(shakeY);
        DrawMeshletCluster(memDc, t, tx, ty, drawScale, vis);
    }

    // Shattered real triangle shards from popped meshlets (DC_BRUSH / DC_PEN for zero GDI churn)
    if (!m_shatteredTris.empty()) {
        HGDIOBJ oldBr = SelectObject(memDc, GetStockObject(DC_BRUSH));
        HGDIOBJ oldPen = SelectObject(memDc, GetStockObject(DC_PEN));
        for (const ShatteredTri& st : m_shatteredTris) {
            const float t = std::clamp(st.age / st.maxAge, 0.0f, 1.0f);
            const float c = std::cos(st.angle), s = std::sin(st.angle);
            const float sx = st.x + static_cast<float>(shakeX);
            const float sy = st.y + static_cast<float>(shakeY);
            const POINT triPts[3] = {
                { static_cast<LONG>(std::lround(sx + st.p0x * c - st.p0y * s)),
                  static_cast<LONG>(std::lround(sy + st.p0x * s + st.p0y * c)) },
                { static_cast<LONG>(std::lround(sx + st.p1x * c - st.p1y * s)),
                  static_cast<LONG>(std::lround(sy + st.p1x * s + st.p1y * c)) },
                { static_cast<LONG>(std::lround(sx + st.p2x * c - st.p2y * s)),
                  static_cast<LONG>(std::lround(sy + st.p2x * s + st.p2y * c)) },
            };
            const COLORREF fillCol = LerpColor(st.color, RGB(8, 11, 20), t * t);
            SetDCBrushColor(memDc, fillCol);
            SetDCPenColor(memDc, fillCol);
            Polygon(memDc, triPts, 3);
        }
        SelectObject(memDc, oldPen);
        SelectObject(memDc, oldBr);
    }

    // Flying sparks/particles
    for (const Particle& p : m_particles) {
        const float t = std::clamp(p.age / p.maxAge, 0.0f, 1.0f);
        const COLORREF col = LerpColor(p.color, RGB(8, 11, 20), t);
        const int sz = std::max(1, static_cast<int>(p.size * (1.0f - t * 0.6f)));
        HBRUSH pb = CreateSolidBrush(col);
        const RECT pr{
            static_cast<int>(p.x) + shakeX - sz / 2,
            static_cast<int>(p.y) + shakeY - sz / 2,
            static_cast<int>(p.x) + shakeX + (sz + 1) / 2,
            static_cast<int>(p.y) + shakeY + (sz + 1) / 2,
        };
        FillRect(memDc, &pr, pb);
        DeleteObject(pb);
    }

    // Centered sleek card
    RECT card = ComputeCardRect(w, h);
    OffsetRect(&card, shakeX, shakeY);
    const int cardW = card.right - card.left;

    HBRUSH cardBrush = CreateSolidBrush(RGB(14, 20, 34));
    FillRect(memDc, &card, cardBrush);
    DeleteObject(cardBrush);

    // Glowing top accent strip
    const RECT topStrip{ card.left, card.top, card.right, card.top + 3 };
    const COLORREF accentCol = LerpColor(RGB(56, 189, 248), RGB(52, 211, 153), 0.5f + 0.5f * std::sin(m_elapsedSec * 2.2f));
    HBRUSH stripBrush = CreateSolidBrush(accentCol);
    FillRect(memDc, &topStrip, stripBrush);
    DeleteObject(stripBrush);

    HBRUSH cardBorder = CreateSolidBrush(RGB(44, 62, 92));
    FrameRect(memDc, &card, cardBorder);
    DeleteObject(cardBorder);

    // Interactive spinning 3D wireframe icosphere inside the card header
    DrawIcosphere(
        memDc,
        static_cast<float>(card.right - 54),
        static_cast<float>(card.top + 48),
        32.0f,
        m_elapsedSec,
        m_sphereFlare);

    // Title & subtitle
    HGDIOBJ oldFont = SelectObject(memDc, m_titleFont ? m_titleFont : GetStockObject(DEFAULT_GUI_FONT));
    SetTextColor(memDc, RGB(125, 211, 252));
    const wchar_t* title = L"MODERN RENDERER";
    TextOutW(memDc, card.left + 24, card.top + 20, title, static_cast<int>(wcslen(title)));

    SelectObject(memDc, m_smallFont ? m_smallFont : GetStockObject(DEFAULT_GUI_FONT));
    SetTextColor(memDc, RGB(148, 163, 184));
    const wchar_t* subtitle = L"DirectX 12 Agility SDK 1.620.1  \x00B7  Shader Model 6.9";
    TextOutW(memDc, card.left + 24, card.top + 50, subtitle, static_cast<int>(wcslen(subtitle)));

    // Stage text
    SelectObject(memDc, m_bodyFont ? m_bodyFont : GetStockObject(DEFAULT_GUI_FONT));
    SetTextColor(memDc, RGB(241, 245, 249));
    const std::wstring wideStage = Utf8ToWide(stage);
    TextOutW(memDc, card.left + 24, card.top + 88, wideStage.c_str(), static_cast<int>(wideStage.size()));

    // Animated shimmering progress bar
    const int barX = card.left + 24;
    const int barY = card.top + 118;
    const int barW = cardW - 48;
    const int barH = 20;
    const RECT barBg{ barX, barY, barX + barW, barY + barH };
    HBRUSH barBgBrush = CreateSolidBrush(RGB(22, 31, 48));
    FillRect(memDc, &barBg, barBgBrush);
    DeleteObject(barBgBrush);

    const float shownProgress = std::max(m_displayProgress, targetProgress > 0.0f ? 0.02f : 0.0f);
    const int fillW = std::clamp(static_cast<int>(static_cast<float>(barW) * shownProgress), 0, barW);
    if (fillW > 0) {
        // Segmented cyan -> mint gradient bar
        const int segW = 8;
        for (int x = 0; x < fillW; x += segW) {
            const int cw = std::min(segW, fillW - x);
            const float u = static_cast<float>(x) / static_cast<float>(std::max(1, barW));
            const COLORREF c = LerpColor(RGB(14, 165, 233), RGB(52, 211, 153), u);
            HBRUSH fb = CreateSolidBrush(c);
            const RECT seg{ barX + x, barY, barX + x + cw, barY + barH };
            FillRect(memDc, &seg, fb);
            DeleteObject(fb);
        }

        // Animated sweeping highlight sheen across the filled bar
        const float sheenCycle = std::fmod(m_elapsedSec * 0.85f, 1.4f) - 0.2f;
        const int sheenCenter = barX + static_cast<int>(sheenCycle * static_cast<float>(barW));
        const int sheenLeft = std::max(barX, sheenCenter - 26);
        const int sheenRight = std::min(barX + fillW, sheenCenter + 26);
        if (sheenRight > sheenLeft) {
            HBRUSH sheenBrush = CreateSolidBrush(RGB(186, 230, 253));
            const RECT sheenRect{ sheenLeft, barY + 2, sheenRight, barY + 5 };
            FillRect(memDc, &sheenRect, sheenBrush);
            DeleteObject(sheenBrush);
        }

        // Bright leading edge tip
        if (fillW >= 3) {
            HBRUSH tipBrush = CreateSolidBrush(RGB(255, 255, 255));
            const RECT tipRect{ barX + fillW - 3, barY, barX + fillW, barY + barH };
            FillRect(memDc, &tipRect, tipBrush);
            DeleteObject(tipBrush);
        }
    }

    // Subtle quarter tick marks
    HPEN tickPen = CreatePen(PS_SOLID, 1, RGB(14, 20, 34));
    HGDIOBJ oldTickPen = SelectObject(memDc, tickPen);
    for (int i = 1; i < 4; ++i) {
        const int tx = barX + (barW * i) / 4;
        MoveToEx(memDc, tx, barY, nullptr);
        LineTo(memDc, tx, barY + barH);
    }
    SelectObject(memDc, oldTickPen);
    DeleteObject(tickPen);

    HBRUSH barBorder = CreateSolidBrush(RGB(62, 84, 118));
    FrameRect(memDc, &barBg, barBorder);
    DeleteObject(barBorder);

    // Footer row: percentage, elapsed, popped count
    SelectObject(memDc, m_smallFont ? m_smallFont : GetStockObject(DEFAULT_GUI_FONT));
    char footerBuf[160];
    std::snprintf(
        footerBuf,
        sizeof(footerBuf),
        "%d%%   \xC2\xB7   %.2f s   \xC2\xB7   Meshlets popped: %u",
        static_cast<int>(targetProgress * 100.0f + 0.5f),
        m_elapsedSec,
        m_poppedCount);
    const std::wstring wideFooter = Utf8ToWide(footerBuf);
    SetTextColor(memDc, RGB(148, 163, 184));
    TextOutW(memDc, card.left + 24, card.top + 152, wideFooter.c_str(), static_cast<int>(wideFooter.size()));

    // Rotating witty quip below the card
    const size_t quipIdx = (static_cast<size_t>(m_elapsedSec / 4.2f)) % kQuipCount;
    const wchar_t* quip = kQuips[quipIdx];
    const int quipLen = static_cast<int>(wcslen(quip));
    SIZE quipSize{};
    GetTextExtentPoint32W(memDc, quip, quipLen, &quipSize);
    SetTextColor(memDc, RGB(100, 116, 139));
    TextOutW(memDc, (w - quipSize.cx) / 2, card.bottom + 18, quip, quipLen);

    // Top-left Mini-Game HUD (Score / Combo / Best)
    SelectObject(memDc, m_hudFont ? m_hudFont : GetStockObject(DEFAULT_GUI_FONT));
    wchar_t scoreBuf[128]{};
    swprintf_s(scoreBuf, L"SCORE %u    BEST %u", m_score, m_bestScore);
    SetTextColor(memDc, RGB(226, 232, 240));
    TextOutW(memDc, 22, 18, scoreBuf, static_cast<int>(wcslen(scoreBuf)));

    if (m_combo > 1u) {
        wchar_t comboBuf[64]{};
        swprintf_s(comboBuf, L"COMBO x%u", m_combo);
        const COLORREF comboCol = (m_combo >= 8u) ? RGB(251, 191, 36) : RGB(52, 211, 153);
        SetTextColor(memDc, comboCol);
        TextOutW(memDc, 22, 42, comboBuf, static_cast<int>(wcslen(comboBuf)));

        const float ratio = std::clamp(m_comboTimer / kComboDurationSec, 0.0f, 1.0f);
        const RECT cBg{ 22, 64, 152, 69 };
        HBRUSH cBgBrush = CreateSolidBrush(RGB(30, 41, 59));
        FillRect(memDc, &cBg, cBgBrush);
        DeleteObject(cBgBrush);
        const RECT cFill{ 22, 64, 22 + static_cast<int>(130.0f * ratio), 69 };
        HBRUSH cFillBrush = CreateSolidBrush(comboCol);
        FillRect(memDc, &cFill, cFillBrush);
        DeleteObject(cFillBrush);
    }

    // Top-right Controls + Pulse Charge Indicator
    SelectObject(memDc, m_smallFont ? m_smallFont : GetStockObject(DEFAULT_GUI_FONT));
    const wchar_t* hint = (m_pulseCooldown <= 0.0f)
        ? L"[CLICK] Pop Meshlets   \x00B7   [SPACE] Pulse READY"
        : L"[CLICK] Pop Meshlets   \x00B7   [SPACE] Recharging...";
    const int hintLen = static_cast<int>(wcslen(hint));
    SIZE hintSize{};
    GetTextExtentPoint32W(memDc, hint, hintLen, &hintSize);
    SetTextColor(memDc, (m_pulseCooldown <= 0.0f) ? RGB(56, 189, 248) : RGB(100, 116, 139));
    TextOutW(memDc, w - hintSize.cx - 22, 20, hint, hintLen);

    const float charge = 1.0f - std::clamp(m_pulseCooldown / kPulseCooldownSec, 0.0f, 1.0f);
    const int pBarW = 140;
    const int pBarX = w - pBarW - 22;
    const RECT pBg{ pBarX, 42, pBarX + pBarW, 47 };
    HBRUSH pBgBrush = CreateSolidBrush(RGB(30, 41, 59));
    FillRect(memDc, &pBg, pBgBrush);
    DeleteObject(pBgBrush);
    const RECT pFill{ pBarX, 42, pBarX + static_cast<int>(pBarW * charge), 47 };
    HBRUSH pFillBrush = CreateSolidBrush(charge >= 1.0f ? RGB(52, 211, 153) : RGB(56, 189, 248));
    FillRect(memDc, &pFill, pFillBrush);
    DeleteObject(pFillBrush);

    // Floating score popups
    SelectObject(memDc, m_popupFont ? m_popupFont : GetStockObject(DEFAULT_GUI_FONT));
    for (const FloatingText& f : m_popups) {
        const float t = std::clamp(f.age / f.maxAge, 0.0f, 1.0f);
        SetTextColor(memDc, LerpColor(f.color, RGB(12, 18, 30), t * t));
        SIZE sz{};
        GetTextExtentPoint32W(memDc, f.text.c_str(), static_cast<int>(f.text.size()), &sz);
        TextOutW(memDc,
            static_cast<int>(f.x) - sz.cx / 2 + shakeX,
            static_cast<int>(f.y) - sz.cy / 2 + shakeY,
            f.text.c_str(),
            static_cast<int>(f.text.size()));
    }

    // Subtle glowing reticle around cursor
    if (m_hasCursor) {
        HPEN rPen = CreatePen(PS_SOLID, 1, RGB(56, 189, 248));
        HGDIOBJ oldPen = SelectObject(memDc, rPen);
        HGDIOBJ oldBrush = SelectObject(memDc, GetStockObject(HOLLOW_BRUSH));
        Ellipse(memDc, m_cursorX - 10, m_cursorY - 10, m_cursorX + 10, m_cursorY + 10);
        SelectObject(memDc, oldBrush);
        SelectObject(memDc, oldPen);
        DeleteObject(rPen);
    }

    BitBlt(targetDc, 0, 0, w, h, memDc, 0, 0, SRCCOPY);

    SelectObject(memDc, oldFont);
    SelectObject(memDc, oldBmp);
    DeleteObject(bmp);
    DeleteDC(memDc);
}
