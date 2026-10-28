// unreal_helper_check.cpp: builds the engine-independent part of the Unreal importer (the vendored
// ntex_decoder.h plus NTEXDecodeCore.h) with clang and checks it against vectors.json.
//
//   clang++ -std=c++17 -O2 -I ../Unreal/NTEX/Source/ThirdParty/ntex -I ../Unreal/NTEX/Source/NTEXEditor/Private \
//       unreal_helper_check.cpp -o unreal_helper_check
//   python3 check_ports.py vectors.json <file.ntex> ./unreal_helper_check
//
// "T" queries are answered from the importer's decoded mip chain, "S" queries with ntex_sample.
// On exit it prints (to stderr) the 1 x 1 level of the chain, to compare with box1x1, and checks the
// channel conversion of one texel.
#define NTEX_DECODER_IMPLEMENTATION
#include "ntex_decoder.h"
#include "NTEXDecodeCore.h"
#include <cstdio>
#include <thread>

int main(int, char **argv) {
    FILE *f = std::fopen(argv[1], "rb");
    if (!f) return 1;
    std::fseek(f, 0, SEEK_END); long n = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    std::vector<uint32_t> words(((size_t)n + 3) / 4);
    if (std::fread(words.data(), 1, (size_t)n, f) != (size_t)n) return 1;
    std::fclose(f);
    ntex_model m;
    if (ntex_parse(words.data(), (size_t)n, &m) != NTEX_OK) return 1;

    // Row runner: a few std::threads, standing in for Unreal's ParallelFor.
    auto runRows = [](int32_t rows, auto &&body) {
        unsigned threads = 4;
        std::vector<std::thread> pool;
        for (unsigned t = 0; t < threads; ++t)
            pool.emplace_back([&, t] { for (int32_t r = (int32_t)t; r < rows; r += (int32_t)threads) body(r); });
        for (auto &th : pool) th.join();
    };
    const auto chain = NTEXCore::DecodeChain(m, runRows);

    char kind;
    while (std::scanf(" %c", &kind) == 1) {
        float out[NTEX_MAX_OUTPUTS] = {0};
        if (kind == 'T') {
            unsigned mip, x, y; std::scanf("%u %u %u", &mip, &x, &y);
            const float *t = chain[mip].data() + ((size_t)y * (m.size >> mip) + x) * m.outputs;
            for (uint32_t o = 0; o < m.outputs; ++o) out[o] = t[o];
        } else {
            float u, v, lod; std::scanf("%f %f %f", &u, &v, &lod);
            ntex_sample(&m, u, v, lod, out);
        }
        for (uint32_t o = 0; o < m.outputs; ++o) std::printf("%s%.9g", o ? " " : "", out[o]);
        std::printf("\n");
    }

    std::fprintf(stderr, "levels %zu, 1x1:", chain.size());
    for (uint32_t o = 0; o < m.outputs; ++o) std::fprintf(stderr, " %.9g", chain.back()[o]);
    std::fprintf(stderr, "\n");

    // Conversion check on texel 0 of mip 0: BGRA order, normalization, green flip, G16 height.
    int failures = 0;
    for (uint32_t c = 0; c < m.channel_count; ++c) {
        const ntex_channel &ch = m.channels[c];
        const auto mips = NTEXCore::BuildChannel(m, chain, ch, true);
        size_t bpp = mips.Format == NTEXCore::EFormat::BGRA8 ? 4 : (mips.Format == NTEXCore::EFormat::G16 ? 2 : 1), expected = 0;
        for (size_t l = 0; l < chain.size(); ++l) expected += (size_t)(m.size >> l) * (m.size >> l) * bpp;
        if (mips.Bytes.size() != expected) { std::fprintf(stderr, "channel %u: %zu bytes, expected %zu\n", c, mips.Bytes.size(), expected); ++failures; }
        const float *t = chain[0].data() + ch.first_output;
        if (ch.encoding == NTEX_ENCODING_SRGB) {
            if (mips.Bytes[2] != NTEXCore::ToU8(t[0]) || mips.Bytes[1] != NTEXCore::ToU8(t[1]) || mips.Bytes[0] != NTEXCore::ToU8(t[2])) ++failures;
        } else if (ch.encoding == NTEX_ENCODING_UNIT_VECTOR) {
            float x = mips.Bytes[2] / 127.5f - 1, y = mips.Bytes[1] / 127.5f - 1, z = mips.Bytes[0] / 127.5f - 1;
            float len = std::sqrt(x * x + y * y + z * z);
            float sy = 2 * t[1] - 1;
            if (std::fabs(len - 1) > 0.02f || (sy * y) > 0) { std::fprintf(stderr, "channel %u: len %g, y %g vs stored %g\n", c, len, y, sy); ++failures; }
        }
    }
    std::fprintf(stderr, "conversion checks: %s\n", failures ? "FAILED" : "ok");
    return failures ? 1 : 0;
}
