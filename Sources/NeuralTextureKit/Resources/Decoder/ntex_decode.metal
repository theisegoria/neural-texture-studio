// ntex_decode.metal: reference GPU decoder for .ntex neural textures (format 1.x). Apache License 2.0.
//
// Bind the .ntex file bytes unchanged as a device buffer, plus an NTEXGPUParams constant block
// (fill it with ntex_gpu_params_make() from ntex_decoder.h, or NeuralTextureKit's GPUDecoder).
//
//   ntexDecodeUV(file, params, mip, uv, out)   decode one trained mip at a UV (wrapping)
//   ntexSample(file, params, uv, lod, out)     trilinear across the two trained mips around lod
//   kernel ntex_decode_mip                     decode a whole mip into a float buffer
//
// Integration patterns:
// - Sample-time decode: call ntexSample in a material shader where a texture fetch would go. The
//   network is 25 -> H -> H -> outputs with SiLU; at H = 32 that is about 2.4k multiply-adds per sample.
// - Decode on load: run ntex_decode_mip once per mip and transcode to the engine's runtime formats,
//   so the shipped package is small while runtime sampling stays conventional.
//
// Outputs are in each channel's stored domain (see the channel table): sRGB-encoded colour,
// (n + 1) / 2 unit vectors (expand and normalize), linear scalars. Weights are read as half and
// accumulated in float, matching the CPU reference decoders to within float rounding.
// This decoder supports hidden widths up to 64 and up to 32 outputs.
#include <metal_stdlib>
using namespace metal;

#define NTEX_LATENT_CHANNELS 8
#define NTEX_FEATURES 25
#define NTEX_MAX_MIPS 16
#define NTEX_MAX_HIDDEN 64
#define NTEX_MAX_OUTPUTS 32

struct NTEXGPUParams {
    uint size, mips, hidden, outputs;
    uint weightOffset[3], biasOffset[3];
    uint pad[2];
    uint gridOffset[NTEX_MAX_MIPS][2];
};

struct NTEXGridView {
    uint cells;
    device const float *scale;
    device const float *offset;
    device const uchar *codes;
};

static inline NTEXGridView ntexGrid(device const uchar *file, constant NTEXGPUParams &p, uint mip, uint kind) {
    device const uchar *record = file + p.gridOffset[mip][kind];
    NTEXGridView g;
    g.cells = *(device const uint *)record;
    g.scale = (device const float *)(record + 4);
    g.offset = (device const float *)(record + 36);
    g.codes = record + 68;
    return g;
}

static inline float ntexSilu(float x) { return x / (1.0f + exp(-x)); }

/// The 25 network inputs of one trained mip at a UV: bilinear A and B latents, mip / 16 and the
/// sin/cos encoding of the position inside the A cell.
static inline void ntexFeatures(device const uchar *file, constant NTEXGPUParams &p, uint mip, float2 uv,
                                thread float *features) {
    float2 f = 0.0f;
    for (uint kind = 0; kind < 2; ++kind) {
        NTEXGridView g = ntexGrid(file, p, mip, kind);
        int n = int(g.cells);
        float2 grid = uv * float(n) - 0.5f;
        float2 base = floor(grid), t = grid - base;
        if (kind == 0) f = t;
        int2 i0 = int2(base);
        int xa = ((i0.x % n) + n) % n, xb = (((i0.x + 1) % n) + n) % n;
        int ya = ((i0.y % n) + n) % n, yb = (((i0.y + 1) % n) + n) % n;
        int cell[4] = {ya * n + xa, ya * n + xb, yb * n + xa, yb * n + xb};
        float w[4] = {(1 - t.x) * (1 - t.y), t.x * (1 - t.y), (1 - t.x) * t.y, t.x * t.y};
        for (uint c = 0; c < NTEX_LATENT_CHANNELS; ++c) {
            float s = 0.0f;
            for (uint j = 0; j < 4; ++j)
                s += w[j] * (float(g.codes[cell[j] * NTEX_LATENT_CHANNELS + c]) * (1.0f / 255.0f) * g.scale[c] + g.offset[c]);
            features[kind * NTEX_LATENT_CHANNELS + c] = s;
        }
    }
    const float tau = 6.28318530717958647692f;
    features[16] = float(mip) / 16.0f;
    features[17] = sin(tau * f.x); features[18] = cos(tau * f.x); features[19] = sin(2 * tau * f.x); features[20] = cos(2 * tau * f.x);
    features[21] = sin(tau * f.y); features[22] = cos(tau * f.y); features[23] = sin(2 * tau * f.y); features[24] = cos(2 * tau * f.y);
}

/// Decodes `p.outputs` values for one trained mip at a UV into `out`.
static inline void ntexDecodeUV(device const uchar *file, constant NTEXGPUParams &p, uint mip, float2 uv,
                                thread float *out) {
    float features[NTEX_FEATURES];
    ntexFeatures(file, p, mip, uv, features);
    float a[NTEX_MAX_HIDDEN], b[NTEX_MAX_HIDDEN];
    const uint H = p.hidden, O = p.outputs;
    {   // Layer 0: features -> a.
        device const half *W = (device const half *)(file + p.weightOffset[0]);
        device const float *bias = (device const float *)(file + p.biasOffset[0]);
        for (uint o = 0; o < H; ++o) a[o] = bias[o];
        for (uint k = 0; k < NTEX_FEATURES; ++k) {
            float x = features[k];
            for (uint o = 0; o < H; ++o) a[o] += x * float(W[k * H + o]);
        }
        for (uint o = 0; o < H; ++o) a[o] = ntexSilu(a[o]);
    }
    {   // Layer 1: a -> b.
        device const half *W = (device const half *)(file + p.weightOffset[1]);
        device const float *bias = (device const float *)(file + p.biasOffset[1]);
        for (uint o = 0; o < H; ++o) b[o] = bias[o];
        for (uint k = 0; k < H; ++k) {
            float x = a[k];
            for (uint o = 0; o < H; ++o) b[o] += x * float(W[k * H + o]);
        }
        for (uint o = 0; o < H; ++o) b[o] = ntexSilu(b[o]);
    }
    {   // Layer 2: b -> out.
        device const half *W = (device const half *)(file + p.weightOffset[2]);
        device const float *bias = (device const float *)(file + p.biasOffset[2]);
        for (uint o = 0; o < O; ++o) out[o] = bias[o];
        for (uint k = 0; k < H; ++k) {
            float x = b[k];
            for (uint o = 0; o < O; ++o) out[o] += x * float(W[k * O + o]);
        }
    }
}

static inline void ntexSample(device const uchar *file, constant NTEXGPUParams &p, float2 uv, float lod, thread float *out) {
    lod = clamp(lod, 0.0f, float(p.mips - 1));
    uint m0 = uint(floor(lod)), m1 = min(m0 + 1, p.mips - 1);
    float t = lod - float(m0);
    ntexDecodeUV(file, p, m0, uv, out);
    if (t > 0.0f && m1 != m0) {
        float other[NTEX_MAX_OUTPUTS];
        ntexDecodeUV(file, p, m1, uv, other);
        for (uint o = 0; o < p.outputs; ++o) out[o] = mix(out[o], other[o], t);
    }
}

/// Decodes every texel of `mip` into `result[(y * extent + x) * outputs + o]`.
kernel void ntex_decode_mip(device const uchar *file [[buffer(0)]],
                            constant NTEXGPUParams &params [[buffer(1)]],
                            constant uint &mip [[buffer(2)]],
                            device float *result [[buffer(3)]],
                            uint2 gid [[thread_position_in_grid]]) {
    uint extent = params.size >> mip;
    if (gid.x >= extent || gid.y >= extent) return;
    float out[NTEX_MAX_OUTPUTS];
    ntexDecodeUV(file, params, mip, (float2(gid) + 0.5f) / float(extent), out);
    device float *dst = result + (gid.y * extent + gid.x) * params.outputs;
    for (uint o = 0; o < params.outputs; ++o) dst[o] = out[o];
}
