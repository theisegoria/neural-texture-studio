// ntexbc_decode.metal: reference GPU decoder for .ntexbc block-latent neural textures (format 1.x).
// Apache License 2.0.
//
// The latents are ordinary mipmapped textures (MTLPixelFormatBC5_RGUnorm or RGBA8Unorm; one texture
// per two or four latent channels, grid A's then grid B's), so a material shader samples them with the
// texture unit and runs the one-hidden-layer decoder inline:
//
//   ntexbcFeaturesSampled(latents, sampler, params, uv, mip, features)   hardware bilinear (fast path)
//   ntexbcFeaturesExact(latents, params, uv, mip, features)              manual wrap-bilinear of read()s
//   ntexbcDecode(file, params, features, out)                            25 -> H -> outputs, SiLU
//   kernel ntexbc_decode_mip                                             decode a whole mip (exact path)
//   kernel ntexbc_decode_mip_sampled                                     the same through hardware sampling
//
// Bind the .ntexbc file bytes unchanged as a device buffer for the network, and an NTEXBCParams
// constant block (NeuralTextureKit's BlockLatentModel.gpuParams() fills it). Sampler for the fast path:
// linear min/mag filter, nearest mip filter, repeat addressing; pass the trained mip as an explicit level.
//
// Mip-paired files (format 1.1, codec codes 2 and 3; params.mipPairs = 1) store only the even mips'
// latent levels: odd mip 2k + 1 samples level 2k (its extent and its dequantisation entry) and keeps its
// own mip index in the feature encoding. Odd texture levels are left unused.
//
// The exact path reproduces the CPU reference (ntexbc_decoder.h) arithmetic on the texels the texture
// unit returns. For BC5 those can differ from the reference decode by up to 1.71/255 (Apple silicon
// interpolates the palette with 6-bit weights; see NTEXBC_FORMAT.md). The sampled path filters with the texture unit's own weight precision,
// which differs from the reference by up to about 1/256 of a texel step; both decode the same model.
// This decoder supports hidden widths up to 64 and up to 32 outputs.
#include <metal_stdlib>
using namespace metal;

#define NTEXBC_LATENT_CHANNELS 8
#define NTEXBC_FEATURES 25
#define NTEXBC_MAX_MIPS 16
#define NTEXBC_MAX_HIDDEN 64
#define NTEXBC_MAX_OUTPUTS 32
#define NTEXBC_MAX_TEXTURES 8

struct NTEXBCParams {
    uint size, mips, hidden, outputs;
    uint texturesPerGrid, channelsPerTexture, aDivisor, bDivisor;
    uint weightOffset[2], biasOffset[2];          // byte offsets into the file buffer
    float scale[NTEXBC_MAX_MIPS][2][NTEXBC_LATENT_CHANNELS];
    float offset[NTEXBC_MAX_MIPS][2][NTEXBC_LATENT_CHANNELS];
    uint mipPairs, pad0, pad1, pad2;              // 1 when odd mips sample the even mip's levels (format 1.1)
};

typedef array<texture2d<float, access::read>, NTEXBC_MAX_TEXTURES> NTEXBCReadTextures;
typedef array<texture2d<float, access::sample>, NTEXBC_MAX_TEXTURES> NTEXBCSampleTextures;

static inline uint ntexbcCells(uint size, uint mip, uint divisor) { return max(1u, (size >> mip) / divisor); }
/// The latent level a trained mip samples: itself, or the even mip below when the file is mip-paired.
static inline uint ntexbcLevel(constant NTEXBCParams &p, uint mip) { return p.mipPairs != 0 ? (mip & ~1u) : mip; }

static inline void ntexbcEncoding(uint mip, float fx, float fy, thread float *features) {
    const float tau = 6.28318530717958647692f;
    features[16] = float(mip) / 16.0f;
    features[17] = sin(tau * fx); features[18] = cos(tau * fx); features[19] = sin(2 * tau * fx); features[20] = cos(2 * tau * fx);
    features[21] = sin(tau * fy); features[22] = cos(tau * fy); features[23] = sin(2 * tau * fy); features[24] = cos(2 * tau * fy);
}

/// Features with a manual wrap-bilinear over read() texels: the reference arithmetic.
static inline void ntexbcFeaturesExact(NTEXBCReadTextures latents, constant NTEXBCParams &p, float2 uv, uint mip,
                                       thread float *features) {
    float fx = 0, fy = 0;
    uint level = ntexbcLevel(p, mip);
    for (uint kind = 0; kind < 2; ++kind) {
        int n = int(ntexbcCells(p.size, level, kind == 0 ? p.aDivisor : p.bDivisor));
        float gx = uv.x * float(n) - 0.5f, gy = uv.y * float(n) - 0.5f;
        float x0 = floor(gx), y0 = floor(gy), tx = gx - x0, ty = gy - y0;
        if (kind == 0) { fx = tx; fy = ty; }
        int ix = int(x0), iy = int(y0);
        int xa = ((ix % n) + n) % n, xb = (((ix + 1) % n) + n) % n, ya = ((iy % n) + n) % n, yb = (((iy + 1) % n) + n) % n;
        uint2 corner[4] = {uint2(xa, ya), uint2(xb, ya), uint2(xa, yb), uint2(xb, yb)};
        float w[4] = {(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty};
        for (uint t = 0; t < p.texturesPerGrid; ++t) {
            float4 v[4];
            for (uint j = 0; j < 4; ++j) v[j] = latents[kind * p.texturesPerGrid + t].read(corner[j], level);
            for (uint c = 0; c < p.channelsPerTexture; ++c) {
                float s = 0;
                for (uint j = 0; j < 4; ++j) s += w[j] * v[j][c];
                uint channel = t * p.channelsPerTexture + c;
                features[kind * NTEXBC_LATENT_CHANNELS + channel] = s * p.scale[level][kind][channel] + p.offset[level][kind][channel];
            }
        }
    }
    ntexbcEncoding(mip, fx, fy, features);
}

/// Features from hardware bilinear samples (one sample per latent texture).
static inline void ntexbcFeaturesSampled(NTEXBCSampleTextures latents, sampler s, constant NTEXBCParams &p, float2 uv,
                                         uint mip, thread float *features) {
    uint lod = ntexbcLevel(p, mip);
    for (uint kind = 0; kind < 2; ++kind) {
        for (uint t = 0; t < p.texturesPerGrid; ++t) {
            float4 v = latents[kind * p.texturesPerGrid + t].sample(s, uv, level(float(lod)));
            for (uint c = 0; c < p.channelsPerTexture; ++c) {
                uint channel = t * p.channelsPerTexture + c;
                features[kind * NTEXBC_LATENT_CHANNELS + channel] = v[c] * p.scale[lod][kind][channel] + p.offset[lod][kind][channel];
            }
        }
    }
    float n = float(ntexbcCells(p.size, lod, p.aDivisor));
    float2 g = uv * n - 0.5f;
    float2 f = g - floor(g);
    ntexbcEncoding(mip, f.x, f.y, features);
}

/// The one-hidden-layer decoder: out = silu(features · W0 + b0) · W1 + b1.
static inline void ntexbcDecode(device const uchar *file, constant NTEXBCParams &p, thread const float *features,
                                thread float *out) {
    device const half *w0 = (device const half *)(file + p.weightOffset[0]);
    device const float *b0 = (device const float *)(file + p.biasOffset[0]);
    device const half *w1 = (device const half *)(file + p.weightOffset[1]);
    device const float *b1 = (device const float *)(file + p.biasOffset[1]);
    float h[NTEXBC_MAX_HIDDEN];
    for (uint o = 0; o < p.hidden; ++o) h[o] = b0[o];
    for (uint k = 0; k < NTEXBC_FEATURES; ++k) {
        float xk = features[k];
        for (uint o = 0; o < p.hidden; ++o) h[o] += xk * float(w0[k * p.hidden + o]);
    }
    for (uint o = 0; o < p.hidden; ++o) h[o] = h[o] / (1.0f + exp(-h[o]));
    for (uint o = 0; o < p.outputs; ++o) out[o] = b1[o];
    for (uint k = 0; k < p.hidden; ++k) {
        float hk = h[k];
        for (uint o = 0; o < p.outputs; ++o) out[o] += hk * float(w1[k * p.outputs + o]);
    }
}

/// Decodes every texel of trained mip `mip` into `out[(y * extent + x) * outputs + o]` (exact path).
kernel void ntexbc_decode_mip(NTEXBCReadTextures latents [[texture(0)]],
                              device const uchar *file [[buffer(0)]],
                              constant NTEXBCParams &p [[buffer(1)]],
                              constant uint &mip [[buffer(2)]],
                              device float *out [[buffer(3)]],
                              uint2 gid [[thread_position_in_grid]]) {
    uint extent = p.size >> mip;
    if (gid.x >= extent || gid.y >= extent) return;
    float features[NTEXBC_FEATURES], result[NTEXBC_MAX_OUTPUTS];
    float2 uv = (float2(gid) + 0.5f) / float(extent);
    ntexbcFeaturesExact(latents, p, uv, mip, features);
    ntexbcDecode(file, p, features, result);
    device float *dst = out + (gid.y * extent + gid.x) * p.outputs;
    for (uint o = 0; o < p.outputs; ++o) dst[o] = result[o];
}

/// The same through hardware bilinear sampling (the material-shader path).
kernel void ntexbc_decode_mip_sampled(NTEXBCSampleTextures latents [[texture(0)]],
                                      device const uchar *file [[buffer(0)]],
                                      constant NTEXBCParams &p [[buffer(1)]],
                                      constant uint &mip [[buffer(2)]],
                                      device float *out [[buffer(3)]],
                                      uint2 gid [[thread_position_in_grid]]) {
    constexpr sampler bilinear(filter::linear, mip_filter::nearest, address::repeat);
    uint extent = p.size >> mip;
    if (gid.x >= extent || gid.y >= extent) return;
    float features[NTEXBC_FEATURES], result[NTEXBC_MAX_OUTPUTS];
    float2 uv = (float2(gid) + 0.5f) / float(extent);
    ntexbcFeaturesSampled(latents, bilinear, p, uv, mip, features);
    ntexbcDecode(file, p, features, result);
    device float *dst = out + (gid.y * extent + gid.x) * p.outputs;
    for (uint o = 0; o < p.outputs; ++o) dst[o] = result[o];
}
