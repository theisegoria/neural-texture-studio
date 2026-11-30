/*
 * gen_vectors.c: writes vectors.json, reference decodes of a .ntex file made with the shipped C
 * decoder (Sources/NeuralTextureKit/Resources/Decoder/ntex_decoder.h). Apache License 2.0.
 *
 *   clang -std=c99 -O2 -I ../../Sources/NeuralTextureKit/Resources/Decoder gen_vectors.c -lm -o gen_vectors
 *   ./gen_vectors ../../Sources/NeuralTextureStudio/Resources/WornPanels.ntex WornPanels.ntex > vectors.json
 *
 * The JSON holds:
 *   texels   exact texels: {mip, x, y, out[outputs]}           (ntex_decode_texel)
 *   samples  trilinear samples: {u, v, lod, out[outputs]}      (ntex_sample)
 *   box1x1   the 1 x 1 level of the import mip chain: the mean of every texel of the last trained
 *            mip (16 x 16), in the stored domain, before any per-channel conversion.
 * All values are the raw network outputs (stored domain, not clamped).
 */
#define NTEX_DECODER_IMPLEMENTATION
#include "ntex_decoder.h"
#include <stdio.h>
#include <stdlib.h>

static uint32_t lcg_state = 12345u;
static uint32_t lcg(void) { lcg_state = lcg_state * 1664525u + 1013904223u; return lcg_state >> 8; }

static void print_out(const float *o, uint32_t n) {
    printf("[");
    for (uint32_t i = 0; i < n; ++i) printf("%s%.9g", i ? ", " : "", o[i]);
    printf("]");
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: gen_vectors file.ntex [label]\n"); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    void *bytes = malloc((size_t)n);   /* malloc is at least 4-byte aligned */
    if (fread(bytes, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "short read\n"); return 1; }
    fclose(f);
    ntex_model m;
    int err = ntex_parse(bytes, (size_t)n, &m);
    if (err != NTEX_OK) { fprintf(stderr, "ntex_parse failed: %d\n", err); return 1; }

    const uint8_t *b = (const uint8_t *)bytes;
    uint32_t crc = (uint32_t)b[n - 4] | (uint32_t)b[n - 3] << 8 | (uint32_t)b[n - 2] << 16 | (uint32_t)b[n - 1] << 24;
    printf("{\n  \"file\": \"%s\",\n  \"bytes\": %ld,\n  \"crc32\": %u,\n", argc > 2 ? argv[2] : argv[1], n, crc);
    printf("  \"size\": %u, \"mips\": %u, \"hidden\": %u, \"outputs\": %u,\n", m.size, m.mips, m.hidden, m.outputs);
    printf("  \"aDivisor\": %u, \"bDivisor\": %u,\n  \"name\": \"%.*s\",\n", m.a_divisor, m.b_divisor, (int)m.name_length, m.name);
    printf("  \"channels\": [");
    for (uint32_t c = 0; c < m.channel_count; ++c)
        printf("%s\n    {\"role\": %u, \"components\": %u, \"firstOutput\": %u, \"encoding\": %u}", c ? "," : "",
               m.channels[c].role, m.channels[c].components, m.channels[c].first_output, m.channels[c].encoding);
    printf("\n  ],\n  \"texels\": [");

    float out[NTEX_MAX_OUTPUTS];
    int first = 1;
    for (uint32_t mip = 0; mip < m.mips; ++mip) {
        uint32_t e = m.size >> mip;
        uint32_t pts[8][2] = {{0, 0}, {e - 1, 0}, {0, e - 1}, {e - 1, e - 1}, {e / 2, e / 3}, {0, 0}, {0, 0}, {0, 0}};
        for (int k = 5; k < 8; ++k) { pts[k][0] = lcg() % e; pts[k][1] = lcg() % e; }
        for (int k = 0; k < 8; ++k) {
            ntex_decode_texel(&m, mip, pts[k][0], pts[k][1], out);
            printf("%s\n    {\"mip\": %u, \"x\": %u, \"y\": %u, \"out\": ", first ? "" : ",", mip, pts[k][0], pts[k][1]);
            print_out(out, m.outputs); printf("}");
            first = 0;
        }
    }
    printf("\n  ],\n  \"samples\": [");
    const float uvl[][3] = {{0.25f, 0.75f, 0.0f}, {0.001f, 0.999f, 0.5f}, {0.6180339f, 0.1234567f, 2.25f},
                            {0.9999f, 0.0001f, 3.75f}, {0.5f, 0.5f, 99.0f}, {0.3f, 0.7f, -1.0f}};
    for (size_t k = 0; k < sizeof uvl / sizeof uvl[0]; ++k) {
        ntex_sample(&m, uvl[k][0], uvl[k][1], uvl[k][2], out);
        printf("%s\n    {\"u\": %.9g, \"v\": %.9g, \"lod\": %.9g, \"out\": ", k ? "," : "", uvl[k][0], uvl[k][1], uvl[k][2]);
        print_out(out, m.outputs); printf("}");
    }
    /* 1 x 1 level of the import chain: 2x2 box means of the last trained level, repeated. With a
       power-of-two extent this equals the plain mean (summed in double here). */
    double sum[NTEX_MAX_OUTPUTS] = {0};
    uint32_t last = m.mips - 1, e = m.size >> last;
    for (uint32_t y = 0; y < e; ++y)
        for (uint32_t x = 0; x < e; ++x) {
            ntex_decode_texel(&m, last, x, y, out);
            for (uint32_t o = 0; o < m.outputs; ++o) sum[o] += out[o];
        }
    for (uint32_t o = 0; o < m.outputs; ++o) out[o] = (float)(sum[o] / (double)(e * e));
    printf("\n  ],\n  \"box1x1\": ");
    print_out(out, m.outputs);
    printf("\n}\n");
    free(bytes);
    return 0;
}
