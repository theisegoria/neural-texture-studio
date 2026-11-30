// Compiles the shipped single-file C decoder so the Swift tests can compare it with NeuralTextureKit.
#define NTEX_DECODER_IMPLEMENTATION
#include "../../Sources/NeuralTextureKit/Resources/Decoder/ntex_decoder.h"
#include "CReferenceDecoder.h"

int ntex_test_decode_texel(const void *bytes, size_t count, uint32_t mip, uint32_t x, uint32_t y, float *out) {
    ntex_model model;
    int status = ntex_parse(bytes, count, &model);
    if (status == NTEX_OK) ntex_decode_texel(&model, mip, x, y, out);
    return status;
}

int ntex_test_sample(const void *bytes, size_t count, float u, float v, float lod, float *out) {
    ntex_model model;
    int status = ntex_parse(bytes, count, &model);
    if (status == NTEX_OK) ntex_sample(&model, u, v, lod, out);
    return status;
}

int ntex_test_gpu_params(const void *bytes, size_t count, void *out, size_t capacity) {
    ntex_model model;
    int status = ntex_parse(bytes, count, &model);
    if (status != NTEX_OK) return status;
    ntex_gpu_params params;
    ntex_gpu_params_make(&model, &params);
    memcpy(out, &params, capacity < sizeof params ? capacity : sizeof params);
    return NTEX_OK;
}

#define NTEXBC_DECODER_IMPLEMENTATION
#include "../../Sources/NeuralTextureKit/Resources/Decoder/ntexbc_decoder.h"

int ntexbc_test_decode_texel(const void *bytes, size_t count, uint32_t mip, uint32_t x, uint32_t y, float *out) {
    ntexbc_model model;
    int status = ntexbc_parse(bytes, count, &model);
    if (status == NTEXBC_OK) ntexbc_decode_texel(&model, mip, x, y, out);
    return status;
}

int ntexbc_test_sample(const void *bytes, size_t count, float u, float v, float lod, float *out) {
    ntexbc_model model;
    int status = ntexbc_parse(bytes, count, &model);
    if (status == NTEXBC_OK) ntexbc_sample(&model, u, v, lod, out);
    return status;
}
