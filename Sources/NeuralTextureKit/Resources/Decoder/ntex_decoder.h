/*
 * ntex_decoder.h: reference decoder for .ntex neural textures (format 1.x). Apache License 2.0.
 * Single-file C99 library: no allocation, no dependencies beyond libc.
 *
 * In ONE C or C++ file:
 *     #define NTEX_DECODER_IMPLEMENTATION
 *     #include "ntex_decoder.h"
 *
 * Usage:
 *     ntex_model model;
 *     if (ntex_parse(bytes, byte_count, &model) != NTEX_OK) { ... }     // bytes must stay alive
 *     float texel[NTEX_MAX_OUTPUTS];
 *     ntex_decode_texel(&model, mip, x, y, texel);                      // exact texel of a trained mip
 *     ntex_sample(&model, u, v, lod, texel);                            // any UV, trilinear across mips
 *     const ntex_channel *albedo = ntex_find_channel(&model, NTEX_ROLE_ALBEDO);
 *
 * Outputs are in each channel's stored domain: sRGB-encoded colour for NTEX_ENCODING_SRGB, (n + 1) / 2
 * for NTEX_ENCODING_UNIT_VECTOR (expand with 2v - 1 and normalize), as-is for NTEX_ENCODING_LINEAR.
 * ntex_gpu_params_make() fills the constant block the Metal decoder (ntex_decode.metal) reads, so a
 * GPU can decode straight from the file bytes.
 */
#ifndef NTEX_DECODER_H
#define NTEX_DECODER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NTEX_LATENT_CHANNELS 8
#define NTEX_FEATURES 25
#define NTEX_MAX_MIPS 16
#define NTEX_MAX_HIDDEN 256
#define NTEX_MAX_OUTPUTS 64
#define NTEX_MAX_CHANNELS 16

enum {
    NTEX_OK = 0,
    NTEX_ERROR_MAGIC = 1,
    NTEX_ERROR_VERSION = 2,
    NTEX_ERROR_TRUNCATED = 3,
    NTEX_ERROR_MALFORMED = 4,
    NTEX_ERROR_CHECKSUM = 5,
    NTEX_ERROR_ALIGNMENT = 6
};

enum {
    NTEX_ROLE_ALBEDO = 0, NTEX_ROLE_NORMAL = 1, NTEX_ROLE_ROUGHNESS = 2, NTEX_ROLE_AMBIENT_OCCLUSION = 3,
    NTEX_ROLE_HEIGHT = 4, NTEX_ROLE_METALLIC = 5, NTEX_ROLE_EMISSIVE = 6, NTEX_ROLE_BENT_NORMAL = 7, NTEX_ROLE_CAVITY = 8,
    NTEX_ROLE_OPACITY = 9 /* minor version 1 */
};

enum { NTEX_ENCODING_LINEAR = 0, NTEX_ENCODING_SRGB = 1, NTEX_ENCODING_UNIT_VECTOR = 2 };

typedef struct ntex_channel {
    uint8_t role, components, first_output, encoding;
} ntex_channel;

typedef struct ntex_grid {
    uint32_t cells;
    float scale[NTEX_LATENT_CHANNELS];
    float offset[NTEX_LATENT_CHANNELS];
    const uint8_t *codes;          /* cells * cells * 8, cell-major, channel-minor */
    uint32_t record_offset;        /* byte offset of this grid's record (its u32 cells) in the file */
} ntex_grid;

typedef struct ntex_model {
    uint32_t size, mips, a_divisor, b_divisor, hidden, outputs, channel_count;
    uint16_t version_major, version_minor;
    ntex_channel channels[NTEX_MAX_CHANNELS];
    const char *name; uint32_t name_length;   /* UTF-8, not NUL-terminated */
    uint32_t layer_inputs[3], layer_outputs[3];
    const uint16_t *weights[3];    /* IEEE half bits, [inputs][outputs] row-major */
    const float *biases[3];
    uint32_t weight_offset[3], bias_offset[3];
    ntex_grid grids[NTEX_MAX_MIPS][2];
} ntex_model;

/* Constant block for ntex_decode.metal (keep in sync with NTEXGPUParams there). */
typedef struct ntex_gpu_params {
    uint32_t size, mips, hidden, outputs;
    uint32_t weight_offset[3], bias_offset[3];
    uint32_t pad[2];
    uint32_t grid_offset[NTEX_MAX_MIPS][2];   /* byte offset of each grid's record */
} ntex_gpu_params;

/* Parses and validates (including the CRC-32) a .ntex file held in memory. The buffer must be
 * 4-byte aligned and outlive the model, whose pointers refer into it. Assumes a little-endian host. */
int ntex_parse(const void *data, size_t bytes, ntex_model *model);
const ntex_channel *ntex_find_channel(const ntex_model *model, int role);
/* Decodes texel (x, y) of trained mip `mip` (extent size >> mip) into out[0 .. outputs). */
void ntex_decode_texel(const ntex_model *model, uint32_t mip, uint32_t x, uint32_t y, float *out);
/* Decodes at a UV in [0, 1) (wrapping) on one trained mip. */
void ntex_decode_uv(const ntex_model *model, uint32_t mip, float u, float v, float *out);
/* Trilinear: blends the two trained mips around `lod` (clamped to the trained range). */
void ntex_sample(const ntex_model *model, float u, float v, float lod, float *out);
float ntex_half_to_float(uint16_t bits);
float ntex_srgb_to_linear(float c);
void ntex_gpu_params_make(const ntex_model *model, ntex_gpu_params *params);

#ifdef __cplusplus
}
#endif
#endif /* NTEX_DECODER_H */

#ifdef NTEX_DECODER_IMPLEMENTATION
#ifndef NTEX_DECODER_IMPLEMENTED
#define NTEX_DECODER_IMPLEMENTED
#include <math.h>
#include <string.h>

static uint32_t ntex__u32(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }
static uint16_t ntex__u16(const uint8_t *p) { return (uint16_t)(p[0] | p[1] << 8); }
static float ntex__f32(const uint8_t *p) { uint32_t u = ntex__u32(p); float f; memcpy(&f, &u, 4); return f; }
static size_t ntex__pad4(size_t n) { return (n + 3) & ~(size_t)3; }

static uint32_t ntex__crc32(const uint8_t *p, size_t n) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        crc ^= p[i];
        for (int k = 0; k < 8; ++k) crc = (crc & 1u) ? 0xEDB88320u ^ (crc >> 1) : crc >> 1;
    }
    return crc ^ 0xFFFFFFFFu;
}

float ntex_half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, exponent = (h >> 10) & 0x1Fu, mantissa = h & 0x3FFu, bits;
    if (exponent == 0) {
        if (mantissa == 0) bits = sign;
        else {   /* subnormal: renormalize */
            exponent = 127 - 15 + 1;
            while (!(mantissa & 0x400u)) { mantissa <<= 1; exponent--; }
            bits = sign | exponent << 23 | (mantissa & 0x3FFu) << 13;
        }
    } else if (exponent == 31) bits = sign | 0x7F800000u | mantissa << 13;
    else bits = sign | (exponent + 127 - 15) << 23 | mantissa << 13;
    float f; memcpy(&f, &bits, 4); return f;
}

float ntex_srgb_to_linear(float c) { return c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f); }

int ntex_parse(const void *data, size_t bytes, ntex_model *m) {
    const uint8_t *b = (const uint8_t *)data;
    if (((uintptr_t)data & 3u) != 0) return NTEX_ERROR_ALIGNMENT;
    if (bytes < 68 || memcmp(b, "NTEX", 4) != 0) return NTEX_ERROR_MAGIC;
    memset(m, 0, sizeof *m);
    m->version_major = ntex__u16(b + 4); m->version_minor = ntex__u16(b + 6);
    if (m->version_major != 1) return NTEX_ERROR_VERSION;
    if (ntex__crc32(b, bytes - 4) != ntex__u32(b + bytes - 4)) return NTEX_ERROR_CHECKSUM;
    m->size = ntex__u32(b + 8); m->mips = ntex__u32(b + 12);
    uint32_t latents = ntex__u32(b + 16);
    m->a_divisor = ntex__u32(b + 20); m->b_divisor = ntex__u32(b + 24);
    uint32_t features = ntex__u32(b + 28);
    m->hidden = ntex__u32(b + 32); m->outputs = ntex__u32(b + 36);
    uint32_t layers = ntex__u32(b + 40);
    m->channel_count = ntex__u32(b + 44); m->name_length = ntex__u32(b + 48);
    if (latents != NTEX_LATENT_CHANNELS || features != NTEX_FEATURES || layers != 3) return NTEX_ERROR_MALFORMED;
    if (m->size < 16 || (m->size & (m->size - 1)) != 0 || m->mips == 0 || m->mips > NTEX_MAX_MIPS) return NTEX_ERROR_MALFORMED;
    if (m->hidden == 0 || m->hidden > NTEX_MAX_HIDDEN || m->outputs == 0 || m->outputs > NTEX_MAX_OUTPUTS) return NTEX_ERROR_MALFORMED;
    if (m->channel_count > NTEX_MAX_CHANNELS || m->a_divisor == 0 || m->b_divisor == 0) return NTEX_ERROR_MALFORMED;
    size_t at = 64, end = bytes - 4;
    if (at + 4u * m->channel_count > end) return NTEX_ERROR_TRUNCATED;
    for (uint32_t c = 0; c < m->channel_count; ++c, at += 4) {
        ntex_channel *ch = &m->channels[c];
        ch->role = b[at]; ch->components = b[at + 1]; ch->first_output = b[at + 2]; ch->encoding = b[at + 3];
        if ((uint32_t)ch->first_output + ch->components > m->outputs) return NTEX_ERROR_MALFORMED;
    }
    if (at + m->name_length > end) return NTEX_ERROR_TRUNCATED;
    m->name = (const char *)(b + at); at = ntex__pad4(at + m->name_length);
    const uint32_t shape[3][2] = {{NTEX_FEATURES, m->hidden}, {m->hidden, m->hidden}, {m->hidden, m->outputs}};
    for (int l = 0; l < 3; ++l) {
        m->layer_inputs[l] = shape[l][0]; m->layer_outputs[l] = shape[l][1];
        size_t weight_bytes = (size_t)shape[l][0] * shape[l][1] * 2;
        if (at + ntex__pad4(weight_bytes) + 4u * shape[l][1] > end) return NTEX_ERROR_TRUNCATED;
        m->weight_offset[l] = (uint32_t)at; m->weights[l] = (const uint16_t *)(const void *)(b + at);
        at = ntex__pad4(at + weight_bytes);
        m->bias_offset[l] = (uint32_t)at; m->biases[l] = (const float *)(const void *)(b + at);
        at += 4u * shape[l][1];
    }
    for (uint32_t mip = 0; mip < m->mips; ++mip) {
        for (int kind = 0; kind < 2; ++kind) {
            ntex_grid *g = &m->grids[mip][kind];
            if (at + 68 > end) return NTEX_ERROR_TRUNCATED;
            g->record_offset = (uint32_t)at;
            g->cells = ntex__u32(b + at);
            uint32_t extent = m->size >> mip, divisor = kind ? m->b_divisor : m->a_divisor;
            uint32_t expected = extent / divisor ? extent / divisor : 1;
            if (g->cells != expected) return NTEX_ERROR_MALFORMED;
            for (int c = 0; c < NTEX_LATENT_CHANNELS; ++c) {
                g->scale[c] = ntex__f32(b + at + 4 + 4 * c);
                g->offset[c] = ntex__f32(b + at + 36 + 4 * c);
            }
            at += 68;
            size_t count = (size_t)g->cells * g->cells * NTEX_LATENT_CHANNELS;
            if (at + count > end) return NTEX_ERROR_TRUNCATED;
            g->codes = b + at;
            at = ntex__pad4(at + count);
        }
    }
    return at == end ? NTEX_OK : NTEX_ERROR_MALFORMED;
}

const ntex_channel *ntex_find_channel(const ntex_model *m, int role) {
    for (uint32_t c = 0; c < m->channel_count; ++c) if (m->channels[c].role == role) return &m->channels[c];
    return NULL;
}

static float ntex__silu(float x) { return x / (1.0f + expf(-x)); }

void ntex_decode_uv(const ntex_model *m, uint32_t mip, float u, float v, float *out) {
    float in[NTEX_FEATURES], fx = 0.0f, fy = 0.0f;
    for (int kind = 0; kind < 2; ++kind) {
        const ntex_grid *g = &m->grids[mip][kind];
        int n = (int)g->cells;
        float gx = u * (float)n - 0.5f, gy = v * (float)n - 0.5f;
        float x0 = floorf(gx), y0 = floorf(gy), tx = gx - x0, ty = gy - y0;
        if (kind == 0) { fx = tx; fy = ty; }
        int ix = (int)x0, iy = (int)y0;
        int xa = ((ix % n) + n) % n, xb = (((ix + 1) % n) + n) % n, ya = ((iy % n) + n) % n, yb = (((iy + 1) % n) + n) % n;
        const int cell[4] = {ya * n + xa, ya * n + xb, yb * n + xa, yb * n + xb};
        const float w[4] = {(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty};
        for (int c = 0; c < NTEX_LATENT_CHANNELS; ++c) {
            float s = 0.0f;
            for (int j = 0; j < 4; ++j)
                s += w[j] * ((float)g->codes[cell[j] * NTEX_LATENT_CHANNELS + c] * (1.0f / 255.0f) * g->scale[c] + g->offset[c]);
            in[kind * NTEX_LATENT_CHANNELS + c] = s;
        }
    }
    const float tau = 6.28318530717958647692f;
    in[16] = (float)mip / 16.0f;
    in[17] = sinf(tau * fx); in[18] = cosf(tau * fx); in[19] = sinf(2 * tau * fx); in[20] = cosf(2 * tau * fx);
    in[21] = sinf(tau * fy); in[22] = cosf(tau * fy); in[23] = sinf(2 * tau * fy); in[24] = cosf(2 * tau * fy);

    float a[NTEX_MAX_HIDDEN], h[NTEX_MAX_HIDDEN];
    const float *x = in;
    for (int l = 0; l < 3; ++l) {
        uint32_t ni = m->layer_inputs[l], no = m->layer_outputs[l];
        float *y = l == 2 ? out : (l == 0 ? a : h);
        for (uint32_t o = 0; o < no; ++o) y[o] = m->biases[l][o];
        for (uint32_t k = 0; k < ni; ++k) {
            const float xk = x[k];
            const uint16_t *row = m->weights[l] + (size_t)k * no;
            for (uint32_t o = 0; o < no; ++o) y[o] += xk * ntex_half_to_float(row[o]);
        }
        if (l < 2) for (uint32_t o = 0; o < no; ++o) y[o] = ntex__silu(y[o]);
        x = y;
    }
}

void ntex_decode_texel(const ntex_model *m, uint32_t mip, uint32_t x, uint32_t y, float *out) {
    float extent = (float)(m->size >> mip);
    ntex_decode_uv(m, mip, ((float)x + 0.5f) / extent, ((float)y + 0.5f) / extent, out);
}

void ntex_sample(const ntex_model *m, float u, float v, float lod, float *out) {
    float top = (float)(m->mips - 1);
    lod = lod < 0.0f ? 0.0f : (lod > top ? top : lod);
    uint32_t m0 = (uint32_t)floorf(lod), m1 = m0 + 1 < m->mips ? m0 + 1 : m0;
    float t = lod - (float)m0, other[NTEX_MAX_OUTPUTS];
    ntex_decode_uv(m, m0, u, v, out);
    if (t > 0.0f && m1 != m0) {
        ntex_decode_uv(m, m1, u, v, other);
        for (uint32_t o = 0; o < m->outputs; ++o) out[o] += (other[o] - out[o]) * t;
    }
}

void ntex_gpu_params_make(const ntex_model *m, ntex_gpu_params *p) {
    memset(p, 0, sizeof *p);
    p->size = m->size; p->mips = m->mips; p->hidden = m->hidden; p->outputs = m->outputs;
    for (int l = 0; l < 3; ++l) { p->weight_offset[l] = m->weight_offset[l]; p->bias_offset[l] = m->bias_offset[l]; }
    for (uint32_t mip = 0; mip < m->mips; ++mip)
        for (int kind = 0; kind < 2; ++kind) p->grid_offset[mip][kind] = m->grids[mip][kind].record_offset;
}

#endif /* NTEX_DECODER_IMPLEMENTED */
#endif /* NTEX_DECODER_IMPLEMENTATION */
