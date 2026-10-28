// port_harness.cpp: runs a shader-language decoder (HLSL or Godot shader code) on the CPU.
// Reads queries on stdin ("T mip x y" or "S u v lod"), prints one line of outputs per query.
// Build with -DPORT_HLSL=<path> (NTEX.hlsl / NTEX.ush) or -DPORT_GODOT=<path> (translated include).
#include <cstdio>
#include <cstdlib>
#include <vector>
#if defined(PORT_HLSL)
#include "hlsl_cpu_shim.h"
#define NTEX_NO_UNITY_HELPERS
#define STR2(x) #x
#define STR(x) STR2(x)
#include STR(PORT_HLSL)
#elif defined(PORT_GODOT)
#include "godot_cpu_shim.h"
#define STR2(x) #x
#define STR(x) STR2(x)
#include STR(PORT_GODOT)
#endif

int main(int argc, char **argv) {
    FILE *f = std::fopen(argv[1], "rb");
    if (!f) return 1;
    std::fseek(f, 0, SEEK_END); long n = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> bytes((size_t)n + 4096);
    if (std::fread(bytes.data(), 1, (size_t)n, f) != (size_t)n) return 1;
    std::fclose(f);
#if defined(PORT_HLSL)
    ByteAddressBuffer file{bytes.data()};
    NTEXLayout layout = NTEXReadLayout(file);
    uint outputs = layout.outputs;
#else
    godot_bind_data(bytes.data(), (size_t)n);
    uint outputs = ntex_word(9);
#endif
    char kind;
    while (std::scanf(" %c", &kind) == 1) {
        float result[32] = {0};
        if (kind == 'T') {
            unsigned mip, x, y; std::scanf("%u %u %u", &mip, &x, &y);
#if defined(PORT_HLSL)
            NTEXDecodeTexel(file, layout, mip, x, y, result);
#else
            float e = float(ntex_word(2) >> mip);
            mat4 o0, o1; ntex_decode_uv(int(mip), vec2((x + 0.5f) / e, (y + 0.5f) / e), o0, o1);
            for (int i = 0; i < 32; ++i) result[i] = ntex_output(o0, o1, i);
#endif
        } else {
            float u, v, lod; std::scanf("%f %f %f", &u, &v, &lod);
#if defined(PORT_HLSL)
            float2 uv = {u, v};
            NTEXSample(file, layout, uv, lod, result);
#else
            mat4 o0, o1; ntex_sample(vec2(u, v), lod, o0, o1);
            for (int i = 0; i < 32; ++i) result[i] = ntex_output(o0, o1, i);
#endif
        }
        for (uint o = 0; o < outputs; ++o) std::printf("%s%.9g", o ? " " : "", result[o]);
        std::printf("\n");
    }
    return 0;
}
