// ntex_train.metal: the GPU half of a training step (the network's forward and backward pass is an
// MPSGraph encoded into the same command buffer). Per step:
//   ntex_prepare_parameters -> ntex_gather -> [MPSGraph] -> ntex_scatter -> ntex_adam_latents -> ntex_adam_parameters
// Latent gradients are accumulated with float atomics, so GPU runs are not bit-reproducible; the
// CPU backend is the deterministic reference.
#include <metal_stdlib>
using namespace metal;

struct NTEXTrainStep {
    uint batch, features, outputs, mips;
    uint size, quantized, stamp, cellCount;
    uint parameterCount, pad0, pad1, pad2;
    uint2 seed;          // 64-bit seed as (lo, hi)
    uint2 stepSeed;      // 64-bit step index as (lo, hi)
    float latentRate, networkRate, corr1, corr2;
};

struct NTEXGrid { uint first, cells; };

static inline ulong splitmix(thread ulong &state) {
    state += 0x9E3779B97F4A7C15ul;
    ulong z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    return z ^ (z >> 31);
}
static inline float uniform01(thread ulong &state) { return float(splitmix(state) >> 40) * (1.0f / 16777216.0f); }
static inline uint below(thread ulong &state, uint n) { return uint(((splitmix(state) >> 32) * ulong(n)) >> 32); }

/// Effective parameters for this step: weights rounded to half during the quantization-aware phase.
kernel void ntex_prepare_parameters(constant NTEXTrainStep &k [[buffer(0)]],
                                    device const float *master [[buffer(1)]],
                                    device const uchar *isWeight [[buffer(2)]],
                                    device float *effective [[buffer(3)]],
                                    uint i [[thread_position_in_grid]]) {
    if (i >= k.parameterCount) return;
    float p = master[i];
    effective[i] = (k.quantized != 0 && isWeight[i] != 0) ? float(half(p)) : p;
}

/// Draws one texel per thread and writes its features, its target and its 8 latent corners. The grid
/// table maps (mip, kind) to a grid; with mip-pair sharing an odd mip's entries name the even mip's grids
/// (and their quantization ranges, which the CPU computes identically for both entries).
kernel void ntex_gather(constant NTEXTrainStep &k [[buffer(0)]],
                        device const float *latents [[buffer(1)]],
                        device const float *rangeLo [[buffer(2)]],
                        device const float *rangeScale [[buffer(3)]],
                        device const NTEXGrid *grids [[buffer(4)]],
                        device const float *mipCDF [[buffer(5)]],
                        device const float *texels [[buffer(6)]],
                        constant uint4 *windows [[buffer(7)]],
                        device float *features [[buffer(8)]],
                        device float *targets [[buffer(9)]],
                        device uint *cornerCells [[buffer(10)]],
                        device float *cornerWeights [[buffer(11)]],
                        device uint *sampleMips [[buffer(12)]],
                        device uint2 *sampleTexels [[buffer(13)]],
                        uint s [[thread_position_in_grid]]) {
    if (s >= k.batch) return;
    ulong seed = ulong(k.seed.x) | (ulong(k.seed.y) << 32), step = ulong(k.stepSeed.x) | (ulong(k.stepSeed.y) << 32);
    ulong state = seed * 0x9E3779B97F4A7C15ul + (step << 24) + ulong(s) * 0xD1B54A32D192ED03ul;
    float r = uniform01(state);
    uint mip = 0;
    while (mip + 1 < k.mips && r >= mipCDF[mip]) ++mip;
    sampleMips[s] = mip;
    uint extent = k.size >> mip;
    // The mip's target window (originX, originY, side, offset): the whole mip, or the current tile's
    // region of a paged mip. Unpaged, this is exactly below(extent).
    uint4 window = windows[mip];
    uint x = window.x + below(state, window.z), y = window.y + below(state, window.z);
    sampleTexels[s] = uint2(x, y);
    float u = (float(x) + 0.5f) / float(extent), v = (float(y) + 0.5f) / float(extent);
    device float *row = features + s * k.features;
    float fx = 0, fy = 0;
    for (uint kind = 0; kind < 2; ++kind) {
        uint g = mip * 2 + kind;
        NTEXGrid grid = grids[g];
        int n = int(grid.cells);
        float gx = u * float(n) - 0.5f, gy = v * float(n) - 0.5f;
        float x0 = floor(gx), y0 = floor(gy), tx = gx - x0, ty = gy - y0;
        if (kind == 0) { fx = tx; fy = ty; }
        int ix = int(x0), iy = int(y0);
        int xa = ((ix % n) + n) % n, xb = (((ix + 1) % n) + n) % n, ya = ((iy % n) + n) % n, yb = (((iy + 1) % n) + n) % n;
        uint cell[4] = {uint(ya * n + xa), uint(ya * n + xb), uint(yb * n + xa), uint(yb * n + xb)};
        float w[4] = {(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty};
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint j = 0; j < 4; ++j) {
            uint c = grid.first + cell[j];
            cornerCells[s * 8 + kind * 4 + j] = c;
            cornerWeights[s * 8 + kind * 4 + j] = w[j];
            device const float *base = latents + c * 8;
            for (uint ch = 0; ch < 8; ++ch) {
                float value = base[ch];
                if (k.quantized != 0) {
                    float lo = rangeLo[g * 8 + ch], sc = rangeScale[g * 8 + ch];
                    float code = clamp(round((value - lo) / sc * 255.0f), 0.0f, 255.0f);
                    value = code * (1.0f / 255.0f) * sc + lo;
                }
                acc[ch] += w[j] * value;
            }
        }
        for (uint ch = 0; ch < 8; ++ch) row[kind * 8 + ch] = acc[ch];
    }
    const float tau = 6.28318530717958647692f;
    row[16] = float(mip) / 16.0f;
    row[17] = sin(tau * fx); row[18] = cos(tau * fx); row[19] = sin(2 * tau * fx); row[20] = cos(2 * tau * fx);
    row[21] = sin(tau * fy); row[22] = cos(tau * fy); row[23] = sin(2 * tau * fy); row[24] = cos(2 * tau * fy);
    device const float *src = texels + window.w + ((y - window.y) * window.z + (x - window.x)) * k.outputs;
    device float *t = targets + s * k.outputs;
    for (uint o = 0; o < k.outputs; ++o) t[o] = src[o];
}

/// Accumulates each mip's unweighted error and sample count, and each output's error, between the
/// CPU's balance updates. A SIMD-group pre-sum keeps the atomics on the few mip slots cheap.
kernel void ntex_accumulate_errors(constant NTEXTrainStep &k [[buffer(0)]],
                                   device const float *sampleError [[buffer(1)]],
                                   device const uint *sampleMips [[buffer(2)]],
                                   device const float *outputError [[buffer(3)]],
                                   device atomic_float *mipError [[buffer(4)]],
                                   device atomic_uint *mipCount [[buffer(5)]],
                                   device atomic_float *outputErrorSum [[buffer(6)]],
                                   uint s [[thread_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    if (s < k.outputs) atomic_fetch_add_explicit(&outputErrorSum[s], outputError[s], memory_order_relaxed);
    bool valid = s < k.batch;
    uint mip = valid ? sampleMips[s] : 0xFFFFFFFFu;
    float e = valid ? sampleError[s] : 0.0f;
    for (uint m = 0; m < k.mips; ++m) {
        float sum = simd_sum(mip == m ? e : 0.0f);
        uint count = simd_sum(mip == m ? 1u : 0u);
        if (lane == 0 && count > 0) {
            atomic_fetch_add_explicit(&mipError[m], sum, memory_order_relaxed);
            atomic_fetch_add_explicit(&mipCount[m], count, memory_order_relaxed);
        }
    }
}

/// One thread per (sample, corner): scatter the latent part of the feature gradient into the cell.
kernel void ntex_scatter(constant NTEXTrainStep &k [[buffer(0)]],
                         device const float *featureGradient [[buffer(1)]],
                         device const uint *cornerCells [[buffer(2)]],
                         device const float *cornerWeights [[buffer(3)]],
                         device atomic_float *gradient [[buffer(4)]],
                         device atomic_uint *stamps [[buffer(5)]],
                         uint r [[thread_position_in_grid]]) {
    if (r >= k.batch * 8) return;
    uint sample = r >> 3, kind = (r & 7) >> 2, cell = cornerCells[r];
    float w = cornerWeights[r];
    device const float *g = featureGradient + sample * k.features + kind * 8;
    for (uint c = 0; c < 8; ++c) atomic_fetch_add_explicit(&gradient[cell * 8 + c], w * g[c], memory_order_relaxed);
    atomic_store_explicit(&stamps[cell], k.stamp, memory_order_relaxed);
}

/// Lazy Adam on the cells this step touched; clears their gradient.
kernel void ntex_adam_latents(constant NTEXTrainStep &k [[buffer(0)]],
                              device float *latents [[buffer(1)]],
                              device float *m [[buffer(2)]],
                              device float *v [[buffer(3)]],
                              device float *gradient [[buffer(4)]],
                              device const uint *stamps [[buffer(5)]],
                              uint cell [[thread_position_in_grid]]) {
    if (cell >= k.cellCount || stamps[cell] != k.stamp) return;
    for (uint c = 0; c < 8; ++c) {
        uint i = cell * 8 + c;
        float g = gradient[i];
        float mi = 0.9f * m[i] + 0.1f * g, vi = 0.999f * v[i] + 0.001f * g * g;
        m[i] = mi; v[i] = vi;
        latents[i] -= k.latentRate * (mi / k.corr1) / (sqrt(vi / k.corr2) + 1e-8f);
        gradient[i] = 0;
    }
}

/// Adam on the network parameters from the graph's gradient (already averaged over the batch).
kernel void ntex_adam_parameters(constant NTEXTrainStep &k [[buffer(0)]],
                                 device float *master [[buffer(1)]],
                                 device float *m [[buffer(2)]],
                                 device float *v [[buffer(3)]],
                                 device const float *gradient [[buffer(4)]],
                                 uint i [[thread_position_in_grid]]) {
    if (i >= k.parameterCount) return;
    float g = gradient[i];
    float mi = 0.9f * m[i] + 0.1f * g, vi = 0.999f * v[i] + 0.001f * g * g;
    m[i] = mi; v[i] = vi;
    master[i] -= k.networkRate * (mi / k.corr1) / (sqrt(vi / k.corr2) + 1e-8f);
}
