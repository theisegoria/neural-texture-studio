/*
 * ntexbc_decoder.h: reference decoder for .ntexbc block-latent neural textures (format 1.x).
 * Apache License 2.0. Single-file C99 library: no allocation, no dependencies beyond libc.
 *
 * A .ntexbc file keeps the latents in ordinary mipmapped textures (BC5 or RGBA8) and decodes them
 * with a one-hidden-layer network, so a shader can sample the latents with the texture unit and run
 * the decoder inline (see NTEXBC_FORMAT.md and ntexbc_decode.metal). This header is the CPU reference:
 * it decodes the stored blocks itself, with the format's exact arithmetic.
 *
 * In ONE C or C++ file:
 *     #define NTEXBC_DECODER_IMPLEMENTATION
 *     #include "ntexbc_decoder.h"
 *
 * Usage:
 *     ntexbc_model model;
 *     if (ntexbc_parse(bytes, byte_count, &model) != NTEXBC_OK) { ... }   // bytes must stay alive
 *     float texel[NTEXBC_MAX_OUTPUTS];
 *     ntexbc_decode_texel(&model, mip, x, y, texel);                      // exact texel of a trained mip
 *     ntexbc_sample(&model, u, v, lod, texel);                            // any UV, trilinear across mips
 *
 * Channel roles and encodings are those of .ntex (see ntex_decoder.h and NTEX_FORMAT.md).
 *
 * Format 1.1 adds mip-paired files (codec codes 2 and 3): only the even mips' latent levels are stored,
 * and odd mip 2k + 1 samples level 2k. `model.mip_pairs` is 1 for them; levels[t][2k + 1] aliases
 * levels[t][2k], and ntexbc_latent_level() gives the level a mip samples.
 */
#ifndef NTEXBC_DECODER_H
#define NTEXBC_DECODER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NTEXBC_LATENT_CHANNELS 8
#define NTEXBC_FEATURES 25
#define NTEXBC_MAX_MIPS 16
#define NTEXBC_MAX_HIDDEN 256
#define NTEXBC_MAX_OUTPUTS 64
#define NTEXBC_MAX_CHANNELS 16
#define NTEXBC_MAX_TEXTURES 8

enum {
    NTEXBC_OK = 0,
    NTEXBC_ERROR_MAGIC = 1,
    NTEXBC_ERROR_VERSION = 2,
    NTEXBC_ERROR_TRUNCATED = 3,
    NTEXBC_ERROR_MALFORMED = 4,
    NTEXBC_ERROR_CHECKSUM = 5,
    NTEXBC_ERROR_ALIGNMENT = 6
};

/* Latent codecs: RGBA8 (4 channels per texture) and BC5 (2 channels per texture). The codec field adds
 * NTEXBC_CODEC_MIP_PAIRS (format 1.1) when odd mips share the even mip's levels. */
enum { NTEXBC_CODEC_RGBA8 = 0, NTEXBC_CODEC_BC5 = 1, NTEXBC_CODEC_MIP_PAIRS = 2 };

typedef struct ntexbc_channel {
    uint8_t role, components, first_output, encoding;
} ntexbc_channel;

typedef struct ntexbc_level {
    uint32_t extent;           /* texels per side: max(1, (size >> mip) / divisor) */
    uint32_t bytes;
    const uint8_t *data;       /* RGBA8 texels row-major, or BC5 blocks row-major (R block, then G block) */
    uint32_t data_offset;      /* byte offset of `data` in the file (for uploading straight from the file) */
} ntexbc_level;

typedef struct ntexbc_model {
    uint32_t size, mips, codec, a_divisor, b_divisor, hidden, outputs, channel_count;
    uint32_t mip_pairs;          /* 1 when odd mips sample the even mip's levels (codec field & 2) */
    uint32_t textures_per_grid, channels_per_texture;
    uint16_t version_major, version_minor;
    ntexbc_channel channels[NTEXBC_MAX_CHANNELS];
    const char *name; uint32_t name_length;   /* UTF-8, not NUL-terminated */
    uint32_t layer_inputs[2], layer_outputs[2];
    const uint16_t *weights[2];  /* IEEE half bits, [inputs][outputs] row-major */
    const float *biases[2];
    float scale[NTEXBC_MAX_MIPS][2][NTEXBC_LATENT_CHANNELS];
    float offset[NTEXBC_MAX_MIPS][2][NTEXBC_LATENT_CHANNELS];
    /* [texture][mip]; textures 0 ..< textures_per_grid hold grid A, the rest grid B. In mip-paired files
     * the odd mips' entries alias the even mip below. */
    ntexbc_level levels[NTEXBC_MAX_TEXTURES][NTEXBC_MAX_MIPS];
} ntexbc_model;

/* Parses and validates (including the CRC-32) a .ntexbc file held in memory. The buffer must be
 * 4-byte aligned and outlive the model, whose pointers refer into it. Assumes a little-endian host. */
int ntexbc_parse(const void *data, size_t bytes, ntexbc_model *model);
/* The trained mip whose latent level `mip` samples: `mip`, or `mip & ~1` in mip-paired files. */
uint32_t ntexbc_latent_level(const ntexbc_model *model, uint32_t mip);
/* The decoded unorm value of one stored latent texel: grid kind 0 (A) or 1 (B), channel 0..7. */
float ntexbc_latent_unorm(const ntexbc_model *model, int kind, uint32_t mip, uint32_t x, uint32_t y, int channel);
/* Decodes texel (x, y) of trained mip `mip` (extent size >> mip) into out[0 .. outputs). */
void ntexbc_decode_texel(const ntexbc_model *model, uint32_t mip, uint32_t x, uint32_t y, float *out);
/* Decodes at a UV in [0, 1) (wrapping) on one trained mip. */
void ntexbc_decode_uv(const ntexbc_model *model, uint32_t mip, float u, float v, float *out);
/* Trilinear: blends the two trained mips around `lod` (clamped to the trained range). */
void ntexbc_sample(const ntexbc_model *model, float u, float v, float lod, float *out);
/* One BC4 palette entry as a unorm float (BC5 is two BC4 blocks). */
float ntexbc_bc4_value(uint32_t r0, uint32_t r1, uint32_t index);

#ifdef __cplusplus
}
#endif
#endif /* NTEXBC_DECODER_H */

#ifdef NTEXBC_DECODER_IMPLEMENTATION
#ifndef NTEXBC_DECODER_IMPLEMENTED
#define NTEXBC_DECODER_IMPLEMENTED
#include <math.h>
#include <string.h>

static uint32_t ntexbc__u32(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
static uint16_t ntexbc__u16(const uint8_t *p) { return (uint16_t)(p[0] | p[1] << 8); }
static float ntexbc__f32(const uint8_t *p) { uint32_t u = ntexbc__u32(p); float f; memcpy(&f, &u, 4); return f; }
static size_t ntexbc__pad4(size_t n) { return (n + 3) & ~(size_t)3; }

static uint32_t ntexbc__crc32(const uint8_t *p, size_t n) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        crc ^= p[i];
        for (int k = 0; k < 8; ++k) crc = (crc & 1u) ? 0xEDB88320u ^ (crc >> 1) : crc >> 1;
    }
    return crc ^ 0xFFFFFFFFu;
}

static float ntexbc__half(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, exponent = (h >> 10) & 0x1Fu, mantissa = h & 0x3FFu, bits;
    if (exponent == 0) {
        if (mantissa == 0) bits = sign;
        else {
            exponent = 127 - 15 + 1;
            while (!(mantissa & 0x400u)) { mantissa <<= 1; exponent--; }
            bits = sign | exponent << 23 | (mantissa & 0x3FFu) << 13;
        }
    } else if (exponent == 31) bits = sign | 0x7F800000u | mantissa << 13;
    else bits = sign | (exponent + 127 - 15) << 23 | mantissa << 13;
    float f; memcpy(&f, &bits, 4); return f;
}

static uint32_t ntexbc__cells(uint32_t size, uint32_t mip, uint32_t divisor) {
    uint32_t n = (size >> mip) / divisor;
    return n ? n : 1;
}

static uint32_t ntexbc__level_bytes(uint32_t codec, uint32_t extent) {
    uint32_t blocks = (extent + 3) / 4;
    return codec == NTEXBC_CODEC_RGBA8 ? extent * extent * 4 : blocks * blocks * 16;
}

int ntexbc_parse(const void *data, size_t bytes, ntexbc_model *m) {
    const uint8_t *b = (const uint8_t *)data;
    if (((uintptr_t)data & 3u) != 0) return NTEXBC_ERROR_ALIGNMENT;
    if (bytes < 68) return NTEXBC_ERROR_TRUNCATED;
    if (memcmp(b, "NTBC", 4) != 0) return NTEXBC_ERROR_MAGIC;
    memset(m, 0, sizeof *m);
    m->version_major = ntexbc__u16(b + 4); m->version_minor = ntexbc__u16(b + 6);
    if (m->version_major != 1) return NTEXBC_ERROR_VERSION;
    if (ntexbc__crc32(b, bytes - 4) != ntexbc__u32(b + bytes - 4)) return NTEXBC_ERROR_CHECKSUM;
    m->size = ntexbc__u32(b + 8); m->mips = ntexbc__u32(b + 12); m->codec = ntexbc__u32(b + 16);
    m->a_divisor = ntexbc__u32(b + 20); m->b_divisor = ntexbc__u32(b + 24);
    uint32_t features = ntexbc__u32(b + 28);
    m->hidden = ntexbc__u32(b + 32); m->outputs = ntexbc__u32(b + 36);
    uint32_t layers = ntexbc__u32(b + 40);
    m->channel_count = ntexbc__u32(b + 44); m->name_length = ntexbc__u32(b + 48);
    if (features != NTEXBC_FEATURES || layers != 2 || m->codec > (NTEXBC_CODEC_BC5 | NTEXBC_CODEC_MIP_PAIRS)) return NTEXBC_ERROR_MALFORMED;
    m->mip_pairs = (m->codec & NTEXBC_CODEC_MIP_PAIRS) ? 1u : 0u;
    m->codec &= 1u;
    if (m->size < 16 || m->size > 8192 || (m->size & (m->size - 1)) || m->mips == 0 || m->mips > NTEXBC_MAX_MIPS ||
        (m->size >> (m->mips - 1)) < 16) return NTEXBC_ERROR_MALFORMED;
    if (m->hidden == 0 || m->hidden > NTEXBC_MAX_HIDDEN || m->outputs == 0 || m->outputs > NTEXBC_MAX_OUTPUTS ||
        m->channel_count > NTEXBC_MAX_CHANNELS || m->a_divisor == 0 || m->b_divisor == 0) return NTEXBC_ERROR_MALFORMED;
    m->channels_per_texture = m->codec == NTEXBC_CODEC_RGBA8 ? 4 : 2;
    m->textures_per_grid = NTEXBC_LATENT_CHANNELS / m->channels_per_texture;

    size_t at = 64, end = bytes - 4;
#define NTEXBC_NEED(n) do { if ((size_t)(n) > end - at) return NTEXBC_ERROR_TRUNCATED; } while (0)
    NTEXBC_NEED(4 * m->channel_count);
    for (uint32_t i = 0; i < m->channel_count; ++i, at += 4) {
        m->channels[i].role = b[at]; m->channels[i].components = b[at + 1];
        m->channels[i].first_output = b[at + 2]; m->channels[i].encoding = b[at + 3];
    }
    NTEXBC_NEED(m->name_length);
    m->name = (const char *)(b + at); at = ntexbc__pad4(at + m->name_length);
    uint32_t shapes[2][2] = {{NTEXBC_FEATURES, m->hidden}, {m->hidden, m->outputs}};
    for (int l = 0; l < 2; ++l) {
        uint32_t ni = shapes[l][0], no = shapes[l][1];
        m->layer_inputs[l] = ni; m->layer_outputs[l] = no;
        NTEXBC_NEED(2 * ni * no);
        m->weights[l] = (const uint16_t *)(b + at); at = ntexbc__pad4(at + 2 * (size_t)ni * no);
        NTEXBC_NEED(4 * no);
        m->biases[l] = (const float *)(b + at); at += 4 * (size_t)no;
    }
    for (uint32_t mip = 0; mip < m->mips; ++mip)
        for (int kind = 0; kind < 2; ++kind) {
            NTEXBC_NEED(64);
            for (int c = 0; c < 8; ++c) m->scale[mip][kind][c] = ntexbc__f32(b + at + 4 * c);
            for (int c = 0; c < 8; ++c) m->offset[mip][kind][c] = ntexbc__f32(b + at + 32 + 4 * c);
            at += 64;
        }
    for (uint32_t t = 0; t < 2 * m->textures_per_grid; ++t) {
        uint32_t divisor = t < m->textures_per_grid ? m->a_divisor : m->b_divisor;
        for (uint32_t mip = 0; mip < m->mips; mip += m->mip_pairs ? 2u : 1u) {
            NTEXBC_NEED(8);
            ntexbc_level *level = &m->levels[t][mip];
            level->extent = ntexbc__u32(b + at); level->bytes = ntexbc__u32(b + at + 4); at += 8;
            if (level->extent != ntexbc__cells(m->size, mip, divisor) || level->bytes != ntexbc__level_bytes(m->codec, level->extent))
                return NTEXBC_ERROR_MALFORMED;
            NTEXBC_NEED(level->bytes);
            level->data = b + at; level->data_offset = (uint32_t)at; at = ntexbc__pad4(at + level->bytes);
            if (m->mip_pairs && mip + 1 < m->mips) m->levels[t][mip + 1] = *level;
        }
    }
#undef NTEXBC_NEED
    return at == end ? NTEXBC_OK : NTEXBC_ERROR_MALFORMED;
}

float ntexbc_bc4_value(uint32_t r0, uint32_t r1, uint32_t k) {
    if (k == 0) return (float)r0 / 255.0f;
    if (k == 1) return (float)r1 / 255.0f;
    if (r0 > r1) return (float)((8 - k) * r0 + (k - 1) * r1) / (float)(7 * 255);
    if (k == 6) return 0.0f;
    if (k == 7) return 1.0f;
    return (float)((6 - k) * r0 + (k - 1) * r1) / (float)(5 * 255);
}

uint32_t ntexbc_latent_level(const ntexbc_model *m, uint32_t mip) { return m->mip_pairs ? (mip & ~1u) : mip; }

float ntexbc_latent_unorm(const ntexbc_model *m, int kind, uint32_t mip, uint32_t x, uint32_t y, int channel) {
    uint32_t t = (uint32_t)kind * m->textures_per_grid + (uint32_t)channel / m->channels_per_texture;
    uint32_t c = (uint32_t)channel % m->channels_per_texture;
    const ntexbc_level *level = &m->levels[t][mip];
    if (m->codec == NTEXBC_CODEC_RGBA8) return (float)level->data[(y * level->extent + x) * 4 + c] / 255.0f;
    uint32_t blocks = (level->extent + 3) / 4;
    const uint8_t *block = level->data + ((y / 4) * blocks + x / 4) * 16 + c * 8;
    uint32_t i = (y % 4) * 4 + x % 4;
    uint64_t bits = 0;
    for (int k = 0; k < 6; ++k) bits |= (uint64_t)block[2 + k] << (8 * k);
    return ntexbc_bc4_value(block[0], block[1], (uint32_t)(bits >> (3 * i)) & 7u);
}

static float ntexbc__silu(float x) { return x / (1.0f + expf(-x)); }

void ntexbc_decode_uv(const ntexbc_model *m, uint32_t mip, float u, float v, float *out) {
    float in[NTEXBC_FEATURES], fx = 0.0f, fy = 0.0f;
    const uint32_t level = ntexbc_latent_level(m, mip);
    for (int kind = 0; kind < 2; ++kind) {
        int n = (int)ntexbc__cells(m->size, level, kind == 0 ? m->a_divisor : m->b_divisor);
        float gx = u * (float)n - 0.5f, gy = v * (float)n - 0.5f;
        float x0 = floorf(gx), y0 = floorf(gy), tx = gx - x0, ty = gy - y0;
        if (kind == 0) { fx = tx; fy = ty; }
        int ix = (int)x0, iy = (int)y0;
        int xa = ((ix % n) + n) % n, xb = (((ix + 1) % n) + n) % n, ya = ((iy % n) + n) % n, yb = (((iy + 1) % n) + n) % n;
        const int cx[4] = {xa, xb, xa, xb}, cy[4] = {ya, ya, yb, yb};
        const float w[4] = {(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty};
        for (int c = 0; c < NTEXBC_LATENT_CHANNELS; ++c) {
            float s = 0.0f;   /* the bilinear sum of unorm texels, as a texture unit filters it */
            for (int j = 0; j < 4; ++j) s += w[j] * ntexbc_latent_unorm(m, kind, level, (uint32_t)cx[j], (uint32_t)cy[j], c);
            in[kind * NTEXBC_LATENT_CHANNELS + c] = s * m->scale[level][kind][c] + m->offset[level][kind][c];
        }
    }
    const float tau = 6.28318530717958647692f;
    in[16] = (float)mip / 16.0f;
    in[17] = sinf(tau * fx); in[18] = cosf(tau * fx); in[19] = sinf(2 * tau * fx); in[20] = cosf(2 * tau * fx);
    in[21] = sinf(tau * fy); in[22] = cosf(tau * fy); in[23] = sinf(2 * tau * fy); in[24] = cosf(2 * tau * fy);

    float h[NTEXBC_MAX_HIDDEN];
    for (uint32_t o = 0; o < m->hidden; ++o) h[o] = m->biases[0][o];
    for (uint32_t k = 0; k < NTEXBC_FEATURES; ++k) {
        const float xk = in[k];
        const uint16_t *row = m->weights[0] + (size_t)k * m->hidden;
        for (uint32_t o = 0; o < m->hidden; ++o) h[o] += xk * ntexbc__half(row[o]);
    }
    for (uint32_t o = 0; o < m->hidden; ++o) h[o] = ntexbc__silu(h[o]);
    for (uint32_t o = 0; o < m->outputs; ++o) out[o] = m->biases[1][o];
    for (uint32_t k = 0; k < m->hidden; ++k) {
        const float hk = h[k];
        const uint16_t *row = m->weights[1] + (size_t)k * m->outputs;
        for (uint32_t o = 0; o < m->outputs; ++o) out[o] += hk * ntexbc__half(row[o]);
    }
}

void ntexbc_decode_texel(const ntexbc_model *m, uint32_t mip, uint32_t x, uint32_t y, float *out) {
    float extent = (float)(m->size >> mip);
    ntexbc_decode_uv(m, mip, ((float)x + 0.5f) / extent, ((float)y + 0.5f) / extent, out);
}

void ntexbc_sample(const ntexbc_model *m, float u, float v, float lod, float *out) {
    float top = (float)(m->mips - 1);
    lod = lod < 0.0f ? 0.0f : (lod > top ? top : lod);
    uint32_t m0 = (uint32_t)floorf(lod), m1 = m0 + 1 < m->mips ? m0 + 1 : m0;
    float t = lod - (float)m0, a[NTEXBC_MAX_OUTPUTS], c[NTEXBC_MAX_OUTPUTS];
    ntexbc_decode_uv(m, m0, u, v, a);
    if (m1 == m0 || t == 0.0f) { memcpy(out, a, sizeof(float) * m->outputs); return; }
    ntexbc_decode_uv(m, m1, u, v, c);
    for (uint32_t o = 0; o < m->outputs; ++o) out[o] = a[o] + (c[o] - a[o]) * t;
}
#endif /* NTEXBC_DECODER_IMPLEMENTED */
#endif /* NTEXBC_DECODER_IMPLEMENTATION */
