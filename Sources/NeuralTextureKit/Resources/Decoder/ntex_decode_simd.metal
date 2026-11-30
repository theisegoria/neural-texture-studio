// ntex_decode_simd.metal: SIMD-group decoder for .ntex neural textures (format 1.x). Apache License 2.0.
// Requires Metal 4 (MSL 4.0+, macOS 26 / iOS 26 or later) and includes ntex_decode.metal.
//
// One SIMD group decodes 32 texels at once: each lane builds its texel's 25 features, then the three
// dense layers run as 32-row matrix products with Metal Performance Primitives' matmul2d (on the
// neural accelerators of GPUs that have them, otherwise as SIMD-group matrix code). Activations stay
// float, weights are the file's half values, accumulation is float, so results match the per-thread
// decoder to within float rounding. Bias and SiLU are applied in registers on the cooperative result.
//
//   kernel ntex_decode_mip_simd   decode a whole mip; dispatch threadgroups of exactly 32 threads
//
// For sample-time decoding inside your own shaders, call ntexLayersSIMD from code where every lane of
// the SIMD group participates (it is execution-scope uniform); inactive lanes pass zero features.
#include "ntex_decode.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#define NTEX_SIMD_ROWS 32

template <int N, bool SiLU, class Source, class Weights, class Destination>
static inline void ntexDense(Source source, Weights weights, device const float *bias, uint biasCount, Destination destination) {
    constexpr auto descriptor = mpp::tensor_ops::matmul2d_descriptor(NTEX_SIMD_ROWS, N, static_cast<int>(dynamic_extent));
    mpp::tensor_ops::matmul2d<descriptor, execution_simdgroups<1>> op;
    using SourceQuery = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
    using WeightQuery = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    auto accumulator = op.template get_destination_cooperative_tensor<SourceQuery, WeightQuery, float>();
    for (uint16_t i = 0; i < accumulator.get_capacity(); ++i) if (accumulator.is_valid_element(i)) accumulator[i] = 0;
    op.run(source, weights, accumulator);
    for (uint16_t i = 0; i < accumulator.get_capacity(); ++i) {
        if (!accumulator.is_valid_element(i)) continue;
        const auto index = accumulator.get_multidimensional_index(i);
        const uint n = uint(index[0]);
        float v = accumulator[i] + (n < biasCount ? bias[n] : 0.0f);
        accumulator[i] = SiLU ? v / (1.0f + exp(-v)) : v;
    }
    accumulator.store(destination);
}

/// The network over a 32-row tile: `features` is [32][25], `out` receives [32][outputs].
template <int H>
static inline void ntexLayersSIMD(device const uchar *file, constant NTEXGPUParams &p,
                                  threadgroup float *features, threadgroup float *hidden0,
                                  threadgroup float *hidden1, threadgroup float *out) {
    using Tile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
    using Weight = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    device half *w = (device half *)(file);   // matmul operands take non-const views; nothing is written
    const int O = int(p.outputs);
    auto X = Tile(features, dextents<int32_t, 2>(NTEX_FEATURES, NTEX_SIMD_ROWS));
    auto A = Tile(hidden0, dextents<int32_t, 2>(H, NTEX_SIMD_ROWS));
    auto B = Tile(hidden1, dextents<int32_t, 2>(H, NTEX_SIMD_ROWS));
    auto Y = Tile(out, dextents<int32_t, 2>(O, NTEX_SIMD_ROWS));
    auto W0 = Weight((device half *)((device uchar *)w + p.weightOffset[0]), dextents<int32_t, 2>(H, NTEX_FEATURES));
    auto W1 = Weight((device half *)((device uchar *)w + p.weightOffset[1]), dextents<int32_t, 2>(H, H));
    auto W2 = Weight((device half *)((device uchar *)w + p.weightOffset[2]), dextents<int32_t, 2>(O, H));
    ntexDense<H, true>(X, W0, (device const float *)(file + p.biasOffset[0]), uint(H), A);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    ntexDense<H, true>(A, W1, (device const float *)(file + p.biasOffset[1]), uint(H), B);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    ntexDense<32, false>(B, W2, (device const float *)(file + p.biasOffset[2]), uint(O), Y);
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

/// Decodes every texel of `mip` into `result[(y * extent + x) * outputs + o]`, 32 texels per threadgroup.
/// Supports hidden widths 32 and 64 and up to 32 outputs.
kernel void ntex_decode_mip_simd(device const uchar *file [[buffer(0)]],
                                 constant NTEXGPUParams &params [[buffer(1)]],
                                 constant uint &mip [[buffer(2)]],
                                 device float *result [[buffer(3)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float features[NTEX_SIMD_ROWS * NTEX_FEATURES];
    threadgroup float hidden0[NTEX_SIMD_ROWS * 64], hidden1[NTEX_SIMD_ROWS * 64];
    threadgroup float out[NTEX_SIMD_ROWS * 32];
    const uint extent = params.size >> mip, count = extent * extent, index = group * NTEX_SIMD_ROWS + lane;
    float f[NTEX_FEATURES];
    if (index < count) {
        ntexFeatures(file, params, mip, (float2(index % extent, index / extent) + 0.5f) / float(extent), f);
    } else {
        for (uint k = 0; k < NTEX_FEATURES; ++k) f[k] = 0.0f;
    }
    for (uint k = 0; k < NTEX_FEATURES; ++k) features[lane * NTEX_FEATURES + k] = f[k];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (params.hidden == 64) ntexLayersSIMD<64>(file, params, features, hidden0, hidden1, out);
    else ntexLayersSIMD<32>(file, params, features, hidden0, hidden1, out);
    if (index < count) {
        device float *dst = result + index * params.outputs;
        for (uint o = 0; o < params.outputs; ++o) dst[o] = out[lane * params.outputs + o];
    }
}
