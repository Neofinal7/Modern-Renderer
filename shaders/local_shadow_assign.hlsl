#include "local_lights_common.hlsli"

cbuffer RootConstants : register(b0) {
    uint assignCbvIndex;
    uint lightsUavIndex;
    uint shadowViewsUavIndex;
    uint cacheUavIndex;
    uint statsUavIndex;
    uint reserved[11];
};

struct LocalShadowAssignConstants {
    float4 frustumPlanes[6];
    float3 camPos;
    float  deltaSeconds;
    float3 camFwd;
    uint   localLightCount;
    uint   enableShadows;
    uint   invalidateAll;
    uint   maxShadowViews;
    uint   max1024Views;
    uint   max512Views;
    uint   max256Views;
    float  maxShadowDistance;
    float  fadeStartRatio;
    float  tier1024Dist;
    float  tier512Dist;
    float  tier256Dist;
    uint   frameIndex;
    uint   lruCooldownFrames;
    float  frustumPadScale;
    float  frustumPadAdd;
    uint   pad0;
};

struct GpuShadowCacheEntry {
    uint   viewOffset;
    uint   viewCount;
    uint   pageTableOffset;
    uint   pageTableCount;
    uint   virtualSize;
    float  shadowWeight;
    uint   lastSeenFrame;
    uint   flags;       // bit 0 = valid
    float3 prevPos;
    float  prevRange;
    float3 prevDir;
    uint   pad0;
};

static const uint ASSIGN_MAX_LIGHTS = 256u;
static const uint ASSIGN_MAX_VIEWS  = ETERNA_SHADOW_MAX_LOCAL_VIEWS; // 576
static const uint ASSIGN_PT_PAGES   = 16384u;
static const uint ASSIGN_VIEW_WORDS = (ASSIGN_MAX_VIEWS + 31u) / 32u; // 18
static const uint ASSIGN_PT_WORDS   = ASSIGN_PT_PAGES / 32u;          // 512

static const uint LOCAL_VIEW_FLAG_ACTIVE        = 1u << 0u;
static const uint LOCAL_VIEW_FLAG_INVALIDATE    = 1u << 1u;
static const uint LOCAL_VIEW_FLAG_IS_POINT      = 1u << 2u;
static const uint LOCAL_VIEW_FLAG_IS_AREA       = 1u << 3u;
static const uint LOCAL_VIEW_FLAG_HIGH_PRIORITY = 1u << 4u;

groupshared float s_score[ASSIGN_MAX_LIGHTS];
groupshared float s_camDist[ASSIGN_MAX_LIGHTS];
groupshared float s_distFade[ASSIGN_MAX_LIGHTS];
groupshared uint  s_viewCount[ASSIGN_MAX_LIGHTS];
groupshared uint  s_eligible[ASSIGN_MAX_LIGHTS];  // 0=drop, 1=active, 2=cooldown/fading
groupshared uint  s_desiredSize[ASSIGN_MAX_LIGHTS];
groupshared uint  s_finalSize[ASSIGN_MAX_LIGHTS];
groupshared uint  s_finalViewOff[ASSIGN_MAX_LIGHTS];
groupshared uint  s_finalPtOff[ASSIGN_MAX_LIGHTS];
groupshared uint  s_finalPtCount[ASSIGN_MAX_LIGHTS];
groupshared float s_finalWeight[ASSIGN_MAX_LIGHTS];
groupshared uint  s_needsInvalidate[ASSIGN_MAX_LIGHTS];
groupshared uint  s_selected[ASSIGN_MAX_LIGHTS];

groupshared uint  s_viewBits[ASSIGN_VIEW_WORDS];
groupshared uint  s_ptBits[ASSIGN_PT_WORDS];
groupshared uint  s_order[ASSIGN_MAX_LIGHTS];
groupshared uint  s_candCount;
groupshared uint  s_statsOut[8];

float3 SafeNormalize3(float3 v, float3 fallback) {
    const float lenSq = dot(v, v);
    if (lenSq <= 1e-12f) {
        return fallback;
    }
    return v * rsqrt(lenSq);
}

void BuildOrthoBasis(float3 forward, float3 upHint, out float3 outRight, out float3 outUp) {
    const float3 f = SafeNormalize3(forward, float3(0.0f, 0.0f, 1.0f));
    float3 hint = upHint;
    if (abs(dot(f, hint)) > 0.99f) {
        hint = (abs(f.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    }
    outRight = SafeNormalize3(cross(hint, f), float3(1.0f, 0.0f, 0.0f));
    outUp = SafeNormalize3(cross(f, outRight), float3(0.0f, 1.0f, 0.0f));
}

float4 NormPlane(float4 p) {
    const float len = sqrt(max(dot(p.xyz, p.xyz), 1e-12f));
    return p / len;
}

bool SphereInPlanesPadded(float4 planes[6], float3 center, float radius) {
    [unroll]
    for (uint i = 0u; i < 6u; ++i) {
        if (dot(planes[i].xyz, center) + planes[i].w < -radius) {
            return false;
        }
    }
    return true;
}

float ComputeDistFade(LocalShadowAssignConstants cb, float dist) {
    if (cb.maxShadowDistance <= 0.0f || cb.maxShadowViews == 0u) {
        return 0.0f;
    }
    const float fadeStart = cb.maxShadowDistance * clamp(cb.fadeStartRatio, 0.05f, 0.98f);
    if (dist <= fadeStart) {
        return 1.0f;
    }
    if (dist >= cb.maxShadowDistance) {
        return 0.0f;
    }
    const float t = (dist - fadeStart) / max(cb.maxShadowDistance - fadeStart, 1e-4f);
    return 1.0f - (t * t * (3.0f - 2.0f * t));
}

uint SelectVirtualSize(LocalShadowAssignConstants cb, float camDist, float lightRange, uint prevSize) {
    const float rangeScale = clamp(12.0f / max(lightRange, 6.0f), 0.70f, 1.35f);
    const float effDist = camDist * rangeScale;
    const float h1024 = (prevSize == 0u) ? cb.tier1024Dist : ((prevSize >= 1024u) ? cb.tier1024Dist * 1.15f : cb.tier1024Dist * 0.85f);
    const float h512  = (prevSize == 0u) ? cb.tier512Dist  : ((prevSize >= 512u)  ? cb.tier512Dist  * 1.15f : cb.tier512Dist  * 0.85f);
    const float h256  = (prevSize == 0u) ? cb.tier256Dist  : ((prevSize >= 256u)  ? cb.tier256Dist  * 1.15f : cb.tier256Dist  * 0.85f);
    if (cb.tier1024Dist > 0.0f && effDist <= h1024) return 1024u;
    if (cb.tier512Dist  > 0.0f && effDist <= h512)  return 512u;
    if (cb.tier256Dist  > 0.0f && effDist <= h256)  return 256u;
    return 128u;
}

uint ComputePtCount(uint lType, uint virtualSize) {
    const uint clamped = clamp(virtualSize, 128u, 1024u);
    const uint ppa = max(1u, clamped / 128u);
    const uint ppf = ppa * ppa;
    return (lType == LOCAL_LIGHT_TYPE_POINT) ? (6u * ppf) : ppf;
}

bool TestBit(uint wordArr[18], uint idx) {
    return (wordArr[idx >> 5u] & (1u << (idx & 31u))) != 0u;
}

uint AllocViewBits(uint count, uint maxViews) {
    const uint limit = min(maxViews, ASSIGN_MAX_VIEWS);
    for (uint s = 0u; s + count <= limit; ++s) {
        bool ok = true;
        for (uint j = 0u; j < count; ++j) {
            if ((s_viewBits[(s + j) >> 5u] & (1u << ((s + j) & 31u))) != 0u) {
                ok = false;
                s += j;
                break;
            }
        }
        if (ok) {
            for (uint j = 0u; j < count; ++j) {
                s_viewBits[(s + j) >> 5u] |= (1u << ((s + j) & 31u));
            }
            return s;
        }
    }
    return 0xFFFFFFFFu;
}

void MarkViewBits(uint offset, uint count) {
    for (uint j = 0u; j < count; ++j) {
        const uint idx = offset + j;
        if (idx < ASSIGN_MAX_VIEWS) {
            s_viewBits[idx >> 5u] |= (1u << (idx & 31u));
        }
    }
}

bool IsPtRangeFree(uint offset, uint count) {
    if (offset + count > ASSIGN_PT_PAGES) return false;
    for (uint j = 0u; j < count; ++j) {
        if ((s_ptBits[(offset + j) >> 5u] & (1u << ((offset + j) & 31u))) != 0u) {
            return false;
        }
    }
    return true;
}

void MarkPtBits(uint offset, uint count) {
    for (uint j = 0u; j < count; ++j) {
        const uint idx = offset + j;
        if (idx < ASSIGN_PT_PAGES) {
            s_ptBits[idx >> 5u] |= (1u << (idx & 31u));
        }
    }
}

void FreePtBits(uint offset, uint count) {
    for (uint j = 0u; j < count; ++j) {
        const uint idx = offset + j;
        if (idx < ASSIGN_PT_PAGES) {
            s_ptBits[idx >> 5u] &= ~(1u << (idx & 31u));
        }
    }
}

uint AllocPtBits(uint count) {
    if (count == 0u || count > ASSIGN_PT_PAGES) return 0xFFFFFFFFu;
    for (uint s = 0u; s + count <= ASSIGN_PT_PAGES; ++s) {
        bool ok = true;
        for (uint j = 0u; j < count; ++j) {
            if ((s_ptBits[(s + j) >> 5u] & (1u << ((s + j) & 31u))) != 0u) {
                ok = false;
                s += j;
                break;
            }
        }
        if (ok) {
            MarkPtBits(s, count);
            return s;
        }
    }
    return 0xFFFFFFFFu;
}

EternaLocalShadowView BuildShadowView(
    float3 eye,
    float3 forward,
    float3 upHint,
    float fovRad,
    float zNear,
    float zFar,
    float penumbraWorldSize,
    float backOffset,
    uint flags,
    uint virtualSize,
    uint ptOffset)
{
    const float3 f = SafeNormalize3(forward, float3(0.0f, 0.0f, 1.0f));
    float3 r, u;
    BuildOrthoBasis(f, upHint, r, u);

    const float clampedFov = clamp(fovRad, 0.1f, 2.75f);
    const float safeNear = max(zNear, 0.05f);
    const float safeFar = max(zFar, safeNear + 0.5f);
    const float cotHalf = 1.0f / tan(clampedFov * 0.5f);

    const float depthA = -safeNear / (safeFar - safeNear);
    const float depthB = (safeFar * safeNear) / (safeFar - safeNear);

    const float tx = -dot(eye, r);
    const float ty = -dot(eye, u);
    const float tz = -dot(eye, f);

    const uint clampedSize = clamp(virtualSize, 128u, 1024u);
    const uint ppa = max(1u, clampedSize / 128u);

    EternaLocalShadowView v = (EternaLocalShadowView)0;
    v.viewProj = float4x4(
        r.x * cotHalf, u.x * cotHalf, f.x * depthA, f.x,
        r.y * cotHalf, u.y * cotHalf, f.y * depthA, f.y,
        r.z * cotHalf, u.z * cotHalf, f.z * depthA, f.z,
        tx * cotHalf,  ty * cotHalf,  tz * depthA + depthB, tz);

    const float4 c0 = float4(v.viewProj[0][0], v.viewProj[1][0], v.viewProj[2][0], v.viewProj[3][0]);
    const float4 c1 = float4(v.viewProj[0][1], v.viewProj[1][1], v.viewProj[2][1], v.viewProj[3][1]);
    const float4 c2 = float4(v.viewProj[0][2], v.viewProj[1][2], v.viewProj[2][2], v.viewProj[3][2]);
    const float4 c3 = float4(v.viewProj[0][3], v.viewProj[1][3], v.viewProj[2][3], v.viewProj[3][3]);

    v.frustumPlanes[0] = NormPlane(c3 + c0);
    v.frustumPlanes[1] = NormPlane(c3 - c0);
    v.frustumPlanes[2] = NormPlane(c3 + c1);
    v.frustumPlanes[3] = NormPlane(c3 - c1);
    v.frustumPlanes[4] = NormPlane(c3 - c2);
    v.frustumPlanes[5] = NormPlane(c2);

    v.lightPosAndRange = float4(eye, safeFar);
    v.lightForwardAndNear = float4(f, safeNear);
    v.lightRightAndCotHalfFov = float4(r, cotHalf);
    v.lightUpAndPenumbraScale = float4(u, max(penumbraWorldSize, 0.01f));
    v.depthA = depthA;
    v.depthB = depthB;
    v.backOffset = max(0.0f, backOffset);
    v.flags = flags;
    v.virtualSize = clampedSize;
    v.pagesPerAxisAndOffset = (ppa & 0xFFu) | (ptOffset << 8u);
    v.uvScale = float(clampedSize) * (1.0f / 1024.0f);
    v.invVirtualSize = 1.0f / float(clampedSize);
    return v;
}

[numthreads(256, 1, 1)]
void LocalShadowAssignCS(uint gidx : SV_GroupIndex) {
    ConstantBuffer<LocalShadowAssignConstants> cb = ResourceDescriptorHeap[assignCbvIndex];
    RWStructuredBuffer<LocalLight> lights = ResourceDescriptorHeap[lightsUavIndex];
    RWStructuredBuffer<EternaLocalShadowView> views = ResourceDescriptorHeap[shadowViewsUavIndex];
    RWStructuredBuffer<GpuShadowCacheEntry> cache = ResourceDescriptorHeap[cacheUavIndex];
    RWStructuredBuffer<uint> statsBuf = ResourceDescriptorHeap[statsUavIndex];

    const uint lightCount = min(cb.localLightCount, ASSIGN_MAX_LIGHTS);
    const uint maxViews = min(cb.maxShadowViews, ASSIGN_MAX_VIEWS);

    s_score[gidx] = -1.0f;
    s_camDist[gidx] = 0.0f;
    s_distFade[gidx] = 0.0f;
    s_viewCount[gidx] = 0u;
    s_eligible[gidx] = 0u;
    s_desiredSize[gidx] = 128u;
    s_finalSize[gidx] = 0u;
    s_finalViewOff[gidx] = 0xFFFFFFFFu;
    s_finalPtOff[gidx] = 0xFFFFFFFFu;
    s_finalPtCount[gidx] = 0u;
    s_finalWeight[gidx] = 0.0f;
    s_needsInvalidate[gidx] = 0u;
    s_selected[gidx] = 0u;

    if (gidx < ASSIGN_VIEW_WORDS) {
        s_viewBits[gidx] = 0u;
    }
    for (uint k = gidx; k < ASSIGN_PT_WORDS; k += 256u) {
        s_ptBits[k] = 0u;
    }
    if (gidx < 8u) {
        s_statsOut[gidx] = 0u;
    }

    // Step 1: Parallel padded look-ahead frustum test & priority scoring.
    if (cb.enableShadows != 0u && maxViews > 0u && gidx < lightCount) {
        const LocalLight l = lights[gidx];
        const GpuShadowCacheEntry ce = cache[gidx];
        const bool wasCached = (cb.invalidateAll == 0u) && ((ce.flags & 1u) != 0u) && (ce.viewOffset != 0xFFFFFFFFu);

        const uint lType = l.typeAndFlags & LOCAL_LIGHT_TYPE_MASK;
        const bool wantCast = (l.typeAndFlags & LOCAL_LIGHT_FLAG_CAST_SHADOWS) != 0u && (l.intensity > 0.0f);
        if (wantCast) {
            const float2 hd = UnpackLocalLightHalfDims(l.halfDimsPacked);
            const float cullRadius = (lType == LOCAL_LIGHT_TYPE_AREA) ? (l.range + length(hd)) : l.range;
            // Look-ahead padding keeps lights just outside the screen edge warm before fast camera turns!
            const float paddedRadius = cullRadius * cb.frustumPadScale + cb.frustumPadAdd;
            const bool inFrustum = SphereInPlanesPadded(cb.frustumPlanes, l.position, paddedRadius);

            const float3 delta = l.position - cb.camPos;
            const float distSq = dot(delta, delta);
            const float camDist = sqrt(distSq);
            const float surfaceDist = max(0.0f, camDist - cullRadius * 0.5f);
            const bool isDyn = (l.typeAndFlags & LOCAL_LIGHT_FLAG_DYNAMIC) != 0u;
            const float distFade = isDyn ? 1.0f : ComputeDistFade(cb, surfaceDist);

            const bool inCooldown = wasCached && ((cb.frameIndex - ce.lastSeenFrame) <= cb.lruCooldownFrames);
            if ((inFrustum && distFade > 0.001f) || inCooldown) {
                const float invDist = (camDist > 1e-4f) ? (1.0f / camDist) : 0.0f;
                const float align = dot(delta, cb.camFwd) * invDist;
                const float fwdW = 0.55f + 0.45f * max(0.0f, align);
                const float lum = max(0.1f, dot(l.color, float3(0.333f, 0.333f, 0.334f)) * 0.5f + max(l.color.x, max(l.color.y, l.color.z)) * 0.5f);
                float flux = l.intensity * lum * 12.56637f;
                if (lType == LOCAL_LIGHT_TYPE_SPOT) {
                    flux = l.intensity * lum * 6.283185f * (1.0f - clamp(l.spotCosOuter, -1.0f, 1.0f));
                } else if (lType == LOCAL_LIGHT_TYPE_AREA) {
                    flux = l.intensity * lum * (4.0f * hd.x * hd.y) * 12.56637f;
                }
                const float hyst = wasCached ? 1.35f : 1.0f;
                const float dynB = isDyn ? 100.0f : 1.0f;
                const float typeB = (lType != LOCAL_LIGHT_TYPE_POINT) ? 2.0f : 1.0f;
                const float offscreenPenalty = inFrustum ? 1.0f : 0.35f;
                const float effFade = inFrustum ? distFade : max(distFade, 0.2f);
                const float score = (flux * hyst * dynB * typeB * fwdW * effFade * offscreenPenalty) / max(distSq, 1.0f);

                const uint vc = (lType == LOCAL_LIGHT_TYPE_POINT) ? 6u : 1u;
                const uint prevSz = wasCached ? ce.virtualSize : 0u;
                const uint desiredSz = isDyn
                    ? ((cb.tier1024Dist > 0.0f) ? 1024u : ((cb.tier512Dist > 0.0f) ? 512u : 256u))
                    : SelectVirtualSize(cb, camDist, l.range, prevSz);

                s_score[gidx] = score;
                s_camDist[gidx] = camDist;
                s_distFade[gidx] = effFade;
                s_viewCount[gidx] = vc;
                s_eligible[gidx] = inFrustum ? 1u : 2u;
                s_desiredSize[gidx] = desiredSz;
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();

    // Step 2: Deterministic single-thread priority sort + stable slot/page-table allocation (~1 us for 96-256 lights).
    if (gidx == 0u && cb.enableShadows != 0u && maxViews > 0u) {
        uint cnt = 0u;
        for (uint i = 0u; i < lightCount; ++i) {
            if (s_eligible[i] != 0u) {
                s_order[cnt++] = i;
            }
        }
        // Simple insertion sort by descending score (fast in LDS for N <= 256).
        for (uint i = 1u; i < cnt; ++i) {
            const uint key = s_order[i];
            const float keyScore = s_score[key];
            int j = int(i) - 1;
            while (j >= 0 && s_score[s_order[j]] < keyScore) {
                s_order[j + 1] = s_order[j];
                --j;
            }
            s_order[j + 1] = key;
        }
        s_candCount = cnt;

        uint usedViews = 0u;
        for (uint k = 0u; k < cnt; ++k) {
            const uint li = s_order[k];
            const uint vc = s_viewCount[li];
            if (usedViews + vc <= maxViews) {
                s_selected[li] = 1u;
                usedViews += vc;
            }
        }

        // Reserve retained cached slots FIRST so warm VSM pages never shift or thrash!
        uint used1024 = 0u, used512 = 0u, used256 = 0u;
        for (uint k = 0u; k < cnt; ++k) {
            const uint li = s_order[k];
            if (s_selected[li] == 0u) continue;
            const GpuShadowCacheEntry ce = cache[li];
            const bool wasCached = (cb.invalidateAll == 0u) && ((ce.flags & 1u) != 0u) &&
                (ce.viewOffset != 0xFFFFFFFFu) && (ce.viewCount == s_viewCount[li]);
            if (!wasCached) continue;

            const LocalLight l = lights[li];
            const uint lType = l.typeAndFlags & LOCAL_LIGHT_TYPE_MASK;
            uint sz = s_desiredSize[li];
            const uint prevSz = ce.virtualSize;
            // Allow cached lights to both upgrade and downgrade gracefully (1024 -> 512 -> 256 -> 128)
            // based on priority, hysteresis-adjusted desired size, and per-tier budgets.
            uint targetSz = 128u;
            if (sz >= 1024u && used1024 + s_viewCount[li] <= cb.max1024Views) {
                targetSz = 1024u; used1024 += s_viewCount[li];
            } else if (sz >= 512u && used512 + s_viewCount[li] <= cb.max512Views) {
                targetSz = 512u; used512 += s_viewCount[li];
            } else if (sz >= 256u && used256 + s_viewCount[li] <= cb.max256Views) {
                targetSz = 256u; used256 += s_viewCount[li];
            }
            sz = targetSz;
            const uint ptCnt = ComputePtCount(lType, sz);
            MarkViewBits(ce.viewOffset, ce.viewCount);
            s_finalViewOff[li] = ce.viewOffset;
            if (sz == prevSz && ptCnt == ce.pageTableCount && IsPtRangeFree(ce.pageTableOffset, ptCnt)) {
                MarkPtBits(ce.pageTableOffset, ptCnt);
                s_finalPtOff[li] = ce.pageTableOffset;
                s_finalPtCount[li] = ptCnt;
                s_finalSize[li] = sz;
                const float distMoved = length(l.position - ce.prevPos);
                const bool rangeChg = abs(l.range - ce.prevRange) > 1e-4f;
                const bool dirChg = (lType != LOCAL_LIGHT_TYPE_POINT) && (dot(l.direction, ce.prevDir) < 0.999999f);
                const bool isDynLight = (l.typeAndFlags & LOCAL_LIGHT_FLAG_DYNAMIC) != 0u;
                s_needsInvalidate[li] = (isDynLight || distMoved > 1e-4f || rangeChg || dirChg) ? 1u : 0u;
            } else {
                s_finalSize[li] = sz;
                s_finalPtCount[li] = ptCnt;
                s_finalPtOff[li] = 0xFFFFFFFFu;
                s_needsInvalidate[li] = 1u;
            }
            // Keep weights stable for off-screen cooldown lights; ramp up gently for on-screen lights.
            const float ramp = (cb.deltaSeconds > 0.0f) ? clamp(cb.deltaSeconds * 4.0f, 0.02f, 1.0f) : 1.0f;
            const bool isDyn = (l.typeAndFlags & LOCAL_LIGHT_FLAG_DYNAMIC) != 0u;
            if (isDyn) {
                s_finalWeight[li] = 1.0f;
            } else if (s_eligible[li] == 1u) {
                s_finalWeight[li] = min(1.0f, ce.shadowWeight + ramp);
            } else {
                s_finalWeight[li] = ce.shadowWeight;
            }
        }

        // Now allocate newly promoted lights & any resized retained lights.
        uint activeLights = 0u, activeViews = 0u, v1024 = 0u, v512 = 0u, v256 = 0u, v128 = 0u, highView = 0u;
        for (uint k = 0u; k < cnt; ++k) {
            const uint li = s_order[k];
            if (s_selected[li] == 0u) continue;
            const LocalLight l = lights[li];
            const uint lType = l.typeAndFlags & LOCAL_LIGHT_TYPE_MASK;
            const uint vc = s_viewCount[li];
            const bool isDyn = (l.typeAndFlags & LOCAL_LIGHT_FLAG_DYNAMIC) != 0u;

            uint viewOff = s_finalViewOff[li];
            uint ptOff = s_finalPtOff[li];
            uint sz = s_finalSize[li];
            if (viewOff == 0xFFFFFFFFu) {
                viewOff = AllocViewBits(vc, maxViews);
                if (viewOff == 0xFFFFFFFFu) {
                    s_selected[li] = 0u;
                    continue;
                }
                sz = s_desiredSize[li];
                if (sz >= 1024u) {
                    if (used1024 + vc <= cb.max1024Views) used1024 += vc;
                    else sz = 512u;
                }
                if (sz == 512u) {
                    if (used512 + vc <= cb.max512Views) used512 += vc;
                    else sz = 256u;
                }
                if (sz == 256u) {
                    if (used256 + vc <= cb.max256Views) used256 += vc;
                    else sz = 128u;
                }
                s_needsInvalidate[li] = 1u;
                // Ramp newly promoted static shadows up smoothly from near-zero instead of snapping to 1.0.
                if (isDyn || cb.frameIndex <= 1u) {
                    s_finalWeight[li] = 1.0f;
                } else {
                    s_finalWeight[li] = 1.0f;
                }
            }
            if (ptOff == 0xFFFFFFFFu) {
                uint ptCnt = ComputePtCount(lType, sz);
                ptOff = AllocPtBits(ptCnt);
                if (ptOff == 0xFFFFFFFFu && sz > 128u) {
                    sz = 128u;
                    ptCnt = ComputePtCount(lType, sz);
                    ptOff = AllocPtBits(ptCnt);
                }
                // On tier-resize allocation failure, preserve the light's previous valid cache entry
                // so the shadow stays alive instead of popping straight to unshadowed!
                if (ptOff == 0xFFFFFFFFu) {
                    const GpuShadowCacheEntry ce = cache[li];
                    const bool canKeepOld = (cb.invalidateAll == 0u) && ((ce.flags & 1u) != 0u) &&
                        (ce.viewOffset == viewOff) && (ce.pageTableCount > 0u) &&
                        IsPtRangeFree(ce.pageTableOffset, ce.pageTableCount);
                    if (canKeepOld) {
                        MarkPtBits(ce.pageTableOffset, ce.pageTableCount);
                        ptOff = ce.pageTableOffset;
                        ptCnt = ce.pageTableCount;
                        sz = ce.virtualSize;
                        s_needsInvalidate[li] = 0u;
                    } else {
                        s_selected[li] = 0u;
                        continue;
                    }
                }
                s_finalPtCount[li] = ptCnt;
            }

            s_finalViewOff[li] = viewOff;
            s_finalPtOff[li] = ptOff;
            s_finalSize[li] = sz;

            ++activeLights;
            activeViews += vc;
            if (sz >= 1024u) v1024 += vc;
            else if (sz >= 512u) v512 += vc;
            else if (sz >= 256u) v256 += vc;
            else v128 += vc;
            highView = max(highView, viewOff + vc);
        }

        s_statsOut[0] = activeLights;
        s_statsOut[1] = activeViews;
        s_statsOut[2] = v1024;
        s_statsOut[3] = v512;
        s_statsOut[4] = v256;
        s_statsOut[5] = v128;
        s_statsOut[6] = highView;
    }

    GroupMemoryBarrierWithGroupSync();

    if (gidx < 8u) {
        statsBuf[gidx] = s_statsOut[gidx];
    }

    // Clear unused view slots so EternaShadow never reads stale active flags.
    for (uint v = gidx; v < ASSIGN_MAX_VIEWS; v += 256u) {
        if ((s_viewBits[v >> 5u] & (1u << (v & 31u))) == 0u) {
            views[v].flags = 0u;
        }
    }

    // Step 3: All threads write EternaLocalShadowView + light bindings + persistent cache in parallel!
    if (gidx < lightCount) {
        LocalLight l = lights[gidx];
        const uint lType = l.typeAndFlags & LOCAL_LIGHT_TYPE_MASK;
        const bool isDyn = (l.typeAndFlags & LOCAL_LIGHT_FLAG_DYNAMIC) != 0u;

        if (cb.enableShadows != 0u && s_selected[gidx] != 0u && s_finalViewOff[gidx] != 0xFFFFFFFFu) {
            const uint viewOff = s_finalViewOff[gidx];
            const uint ptOff = s_finalPtOff[gidx];
            const uint sz = s_finalSize[gidx];
            const uint ppa = max(1u, sz / 128u);
            const uint ppf = ppa * ppa;
            uint baseFlags = (s_needsInvalidate[gidx] != 0u) ? LOCAL_VIEW_FLAG_INVALIDATE : 0u;
            if (sz <= 128u || sz >= 1024u || isDyn) {
                baseFlags |= LOCAL_VIEW_FLAG_HIGH_PRIORITY;
            }

            if (lType == LOCAL_LIGHT_TYPE_POINT) {
                static const float3 kDirs[6] = {
                    float3( 1.0f,  0.0f,  0.0f), float3(-1.0f,  0.0f,  0.0f),
                    float3( 0.0f,  1.0f,  0.0f), float3( 0.0f, -1.0f,  0.0f),
                    float3( 0.0f,  0.0f,  1.0f), float3( 0.0f,  0.0f, -1.0f),
                };
                static const float3 kUps[6] = {
                    float3(0.0f, 1.0f,  0.0f), float3(0.0f, 1.0f,  0.0f),
                    float3(0.0f, 0.0f, -1.0f), float3(0.0f, 0.0f,  1.0f),
                    float3(0.0f, 1.0f,  0.0f), float3(0.0f, 1.0f,  0.0f),
                };
                const float zNear = clamp(l.sourceRadius * 0.9f, 0.072f, 0.14f);
                const float zFar = max(l.range, zNear + 1.0f);
                const float penumbra = 2.0f * max(l.sourceRadius, 0.02f);
                [unroll]
                for (uint f = 0u; f < 6u; ++f) {
                    views[viewOff + f] = BuildShadowView(
                        l.position, kDirs[f], kUps[f], 1.6406095f, zNear, zFar, penumbra, 0.0f,
                        baseFlags | LOCAL_VIEW_FLAG_ACTIVE | LOCAL_VIEW_FLAG_IS_POINT, sz, ptOff + f * ppf);
                }
            } else if (lType == LOCAL_LIGHT_TYPE_SPOT) {
                const float outerAngle = acos(clamp(l.spotCosOuter, -1.0f, 1.0f));
                const float fov = clamp(outerAngle * 2.0f + 0.0698132f, 0.15f, 2.55f);
                const float zNear = max(0.12f, l.sourceRadius * 1.75f);
                const float zFar = max(l.range, zNear + 1.0f);
                const float penumbra = 2.0f * max(l.sourceRadius, 0.02f);
                views[viewOff] = BuildShadowView(
                    l.position, l.direction, float3(0.0f, 1.0f, 0.0f), fov, zNear, zFar, penumbra, 0.0f,
                    baseFlags | LOCAL_VIEW_FLAG_ACTIVE, sz, ptOff);
            } else {
                const float3 f = SafeNormalize3(l.direction, float3(0.0f, -1.0f, 0.0f));
                const float2 hd = UnpackLocalLightHalfDims(l.halfDimsPacked);
                const float diagHalf = length(hd);
                const float kAreaFov = 2.5481807f; // 146 deg
                const float backOffset = max(0.28f, diagHalf / max(tan(kAreaFov * 0.5f), 0.5f));
                const float3 eye = l.position - f * backOffset;
                const float zNear = max(0.1f, backOffset * 0.98f);
                const float zFar = backOffset + max(l.range, 1.0f);
                const float penumbra = max(hd.x, hd.y) * 2.0f;
                views[viewOff] = BuildShadowView(
                    eye, f, float3(0.0f, 1.0f, 0.0f), kAreaFov, zNear, zFar, penumbra, backOffset,
                    baseFlags | LOCAL_VIEW_FLAG_ACTIVE | LOCAL_VIEW_FLAG_IS_AREA, sz, ptOff);
            }

            l.shadowViewOffset = viewOff;
            l.shadowStrength = clamp(s_distFade[gidx] * s_finalWeight[gidx], 0.0f, 1.0f);
            l.typeAndFlags |= LOCAL_LIGHT_FLAG_CAST_SHADOWS;
            lights[gidx] = l;

            GpuShadowCacheEntry outCe = (GpuShadowCacheEntry)0;
            outCe.viewOffset = viewOff;
            outCe.viewCount = s_viewCount[gidx];
            outCe.pageTableOffset = ptOff;
            outCe.pageTableCount = s_finalPtCount[gidx];
            outCe.virtualSize = sz;
            outCe.shadowWeight = s_finalWeight[gidx];
            outCe.lastSeenFrame = (s_eligible[gidx] == 1u) ? cb.frameIndex : cache[gidx].lastSeenFrame;
            outCe.flags = 1u;
            outCe.prevPos = l.position;
            outCe.prevRange = l.range;
            outCe.prevDir = l.direction;
            cache[gidx] = outCe;
        } else {
            l.shadowViewOffset = 0xFFFFFFFFu;
            l.shadowStrength = 0.0f;
            lights[gidx] = l;

            // Always clear cache when a light is NOT selected this frame so two lights
            // can NEVER alias the same viewOffset / pageTableOffset on future frames.
            GpuShadowCacheEntry cleared = (GpuShadowCacheEntry)0;
            cleared.viewOffset = 0xFFFFFFFFu;
            cache[gidx] = cleared;
        }
    }
}
