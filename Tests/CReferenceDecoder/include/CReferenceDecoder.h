#pragma once
#include <stddef.h>
#include <stdint.h>

/// Parses `bytes` with the shipped C decoder and decodes one texel; returns the ntex_parse status.
int ntex_test_decode_texel(const void *bytes, size_t count, uint32_t mip, uint32_t x, uint32_t y, float *out);
/// Trilinear sample through the C decoder; returns the ntex_parse status.
int ntex_test_sample(const void *bytes, size_t count, float u, float v, float lod, float *out);
/// Byte offsets the GPU decoder needs, as the C decoder computes them (size of ntex_gpu_params in bytes copied to out).
int ntex_test_gpu_params(const void *bytes, size_t count, void *out, size_t capacity);
/// Parses a .ntexbc file with the shipped C decoder and decodes one texel; returns the ntexbc_parse status.
int ntexbc_test_decode_texel(const void *bytes, size_t count, uint32_t mip, uint32_t x, uint32_t y, float *out);
/// Trilinear sample of a .ntexbc file through the C decoder; returns the ntexbc_parse status.
int ntexbc_test_sample(const void *bytes, size_t count, float u, float v, float lod, float *out);
