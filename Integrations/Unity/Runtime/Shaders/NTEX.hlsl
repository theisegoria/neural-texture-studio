// NTEX.hlsl: sample-time decoder for .ntex neural textures (format 1.x), Apache License 2.0.
// HLSL port of ntex_decoder.h / ntex_decode.metal from Neural Texture Studio. The normative
// description is NTEX_FORMAT.md.
//
// Bind the .ntex file bytes, unchanged, as a ByteAddressBuffer (in Unity: a GraphicsBuffer with
// GraphicsBuffer.Target.Raw, filled from NTEXAsset.bytes, set with material.SetBuffer). Then:
//
//     NTEXLayout layout = NTEXReadLayout(_NTEXFile);           // header walk, ~30 integer ops
//     float o[NTEX_MAX_OUTPUTS];
//     NTEXSample(_NTEXFile, layout, uv, lod, o);                // uv: v = 0 is the TOP row
//     float3 albedoSRGB = float3(o[0], o[1], o[2]);             // see the file's channel table
//
// NTEXSample takes .ntex texture coordinates, where v = 0 is the top row of the source image.
// Unity UVs have v = 0 at the bottom, so pass float2(uv.x, 1 - uv.y) (NTEXSampleUnityUV does this).
// Outputs are in each channel's stored domain: sRGB-encoded colour, (n + 1) / 2 unit vectors
// (expand with 2v - 1 and normalize), linear scalars. Clamp before use.
//
// Cost: the network is 25 -> H -> H -> outputs with SiLU, about 2.4k multiply-adds per decode at
// H = 32, plus one buffer load per weight. Trilinear sampling between two mips doubles it. This is
// a straightforward reference port, not a tuned one. Supports H <= 64 and outputs <= 32.
//
// The code sticks to a C++-compatible subset of HLSL so the test harness in
// Integrations/test-vectors can run it on the CPU against vectors.json.
#ifndef NTEX_HLSL_INCLUDED
#define NTEX_HLSL_INCLUDED

#define NTEX_LATENT_CHANNELS 8
#define NTEX_FEATURES 25
#define NTEX_MAX_HIDDEN 64
#define NTEX_MAX_OUTPUTS 32

#ifndef NTEX_LOOP
#define NTEX_LOOP [loop]
#endif

struct NTEXLayout {
    uint size;
    uint mips;
    uint aDivisor;
    uint bDivisor;
    uint hidden;
    uint outputs;
    uint channelCount;
    uint channelTable;      // byte offset of the channel table
    uint weightOffset[3];
    uint biasOffset[3];
    uint gridBase;          // byte offset of mip 0's grid A record
};

uint NTEXLoadU32(ByteAddressBuffer file, uint address) { return file.Load(address); }   // 4-aligned
float NTEXLoadF32(ByteAddressBuffer file, uint address) { return asfloat(file.Load(address)); }
uint NTEXLoadU8(ByteAddressBuffer file, uint address) {
    return (file.Load(address & ~3u) >> ((address & 3u) * 8u)) & 0xFFu;
}
float NTEXLoadF16(ByteAddressBuffer file, uint address) {   // 2-aligned
    uint word = file.Load(address & ~3u);
    return f16tof32((address & 2u) != 0u ? (word >> 16) : (word & 0xFFFFu));
}
uint NTEXPad4(uint n) { return (n + 3u) & ~3u; }

// Reads the header and computes every section offset. The result is the same for every texel, so
// compute it once per shader invocation.
NTEXLayout NTEXReadLayout(ByteAddressBuffer file) {
    NTEXLayout l;
    l.size = NTEXLoadU32(file, 8u);
    l.mips = NTEXLoadU32(file, 12u);
    l.aDivisor = NTEXLoadU32(file, 20u);
    l.bDivisor = NTEXLoadU32(file, 24u);
    l.hidden = NTEXLoadU32(file, 32u);
    l.outputs = NTEXLoadU32(file, 36u);
    l.channelCount = NTEXLoadU32(file, 44u);
    uint nameLength = NTEXLoadU32(file, 48u);
    l.channelTable = 64u;
    uint at = NTEXPad4(64u + 4u * l.channelCount + nameLength);
    uint inputs[3];
    uint outs[3];
    inputs[0] = NTEX_FEATURES; outs[0] = l.hidden;
    inputs[1] = l.hidden;      outs[1] = l.hidden;
    inputs[2] = l.hidden;      outs[2] = l.outputs;
    for (uint i = 0u; i < 3u; ++i) {
        l.weightOffset[i] = at;
        at = NTEXPad4(at + 2u * inputs[i] * outs[i]);
        l.biasOffset[i] = at;
        at += 4u * outs[i];
    }
    l.gridBase = at;
    return l;
}

// Byte offset of the record (u32 cells, f32 scale[8], f32 offset[8], u8 codes[]) of grid `kind`
// (0 = A, 1 = B) of trained mip `mip`.
uint NTEXGridOffset(NTEXLayout l, uint mip, uint kind) {
    uint at = l.gridBase;
    NTEX_LOOP for (uint m = 0u; m <= mip; ++m) {
        uint extent = l.size >> m;
        uint cellsA = max(1u, extent / l.aDivisor);
        uint cellsB = max(1u, extent / l.bDivisor);
        if (m == mip) {
            return kind == 0u ? at : at + 68u + cellsA * cellsA * 8u;
        }
        at += 136u + 8u * (cellsA * cellsA + cellsB * cellsB);   // cells^2 * 8 is already a multiple of 4
    }
    return at;
}

int NTEXWrap(int i, int n) { return ((i % n) + n) % n; }

float NTEXSilu(float x) { return x / (1.0f + exp(-x)); }

// Decodes trained mip `mip` at (u, v) in [0, 1), wrapping, into result[0 .. outputs).
void NTEXDecodeUV(ByteAddressBuffer file, NTEXLayout l, uint mip, float u, float v, out float result[NTEX_MAX_OUTPUTS]) {
    float features[NTEX_FEATURES];
    float fx = 0.0f;
    float fy = 0.0f;
    for (uint kind = 0u; kind < 2u; ++kind) {
        uint record = NTEXGridOffset(l, mip, kind);
        int n = int(NTEXLoadU32(file, record));
        float gx = u * float(n) - 0.5f;
        float gy = v * float(n) - 0.5f;
        float x0 = floor(gx);
        float y0 = floor(gy);
        float tx = gx - x0;
        float ty = gy - y0;
        if (kind == 0u) { fx = tx; fy = ty; }
        int ix = int(x0);
        int iy = int(y0);
        int xa = NTEXWrap(ix, n);
        int xb = NTEXWrap(ix + 1, n);
        int ya = NTEXWrap(iy, n);
        int yb = NTEXWrap(iy + 1, n);
        uint cell[4];
        cell[0] = uint(ya * n + xa); cell[1] = uint(ya * n + xb);
        cell[2] = uint(yb * n + xa); cell[3] = uint(yb * n + xb);
        float w[4];
        w[0] = (1.0f - tx) * (1.0f - ty); w[1] = tx * (1.0f - ty);
        w[2] = (1.0f - tx) * ty;          w[3] = tx * ty;
        uint codes = record + 68u;
        for (uint c = 0u; c < NTEX_LATENT_CHANNELS; ++c) {
            float scale = NTEXLoadF32(file, record + 4u + 4u * c);
            float offset = NTEXLoadF32(file, record + 36u + 4u * c);
            float s = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                float code = float(NTEXLoadU8(file, codes + cell[j] * NTEX_LATENT_CHANNELS + c));
                s += w[j] * (code * (1.0f / 255.0f) * scale + offset);
            }
            features[kind * NTEX_LATENT_CHANNELS + c] = s;
        }
    }
    const float tau = 6.28318530717958647692f;
    features[16] = float(mip) / 16.0f;
    features[17] = sin(tau * fx); features[18] = cos(tau * fx);
    features[19] = sin(2.0f * tau * fx); features[20] = cos(2.0f * tau * fx);
    features[21] = sin(tau * fy); features[22] = cos(tau * fy);
    features[23] = sin(2.0f * tau * fy); features[24] = cos(2.0f * tau * fy);

    float a[NTEX_MAX_HIDDEN];
    float b[NTEX_MAX_HIDDEN];
    uint H = l.hidden;
    uint O = l.outputs;
    // Layer 0: features -> a.
    NTEX_LOOP for (uint o0 = 0u; o0 < H; ++o0) a[o0] = NTEXLoadF32(file, l.biasOffset[0] + 4u * o0);
    for (uint k0 = 0u; k0 < NTEX_FEATURES; ++k0) {
        float x = features[k0];
        uint row = l.weightOffset[0] + 2u * k0 * H;
        NTEX_LOOP for (uint o = 0u; o < H; ++o) a[o] += x * NTEXLoadF16(file, row + 2u * o);
    }
    NTEX_LOOP for (uint s0 = 0u; s0 < H; ++s0) a[s0] = NTEXSilu(a[s0]);
    // Layer 1: a -> b.
    NTEX_LOOP for (uint o1 = 0u; o1 < H; ++o1) b[o1] = NTEXLoadF32(file, l.biasOffset[1] + 4u * o1);
    NTEX_LOOP for (uint k1 = 0u; k1 < H; ++k1) {
        float x = a[k1];
        uint row = l.weightOffset[1] + 2u * k1 * H;
        NTEX_LOOP for (uint o = 0u; o < H; ++o) b[o] += x * NTEXLoadF16(file, row + 2u * o);
    }
    NTEX_LOOP for (uint s1 = 0u; s1 < H; ++s1) b[s1] = NTEXSilu(b[s1]);
    // Layer 2: b -> result (no activation).
    for (uint z = 0u; z < NTEX_MAX_OUTPUTS; ++z) result[z] = 0.0f;
    NTEX_LOOP for (uint o2 = 0u; o2 < O; ++o2) result[o2] = NTEXLoadF32(file, l.biasOffset[2] + 4u * o2);
    NTEX_LOOP for (uint k2 = 0u; k2 < H; ++k2) {
        float x = b[k2];
        uint row = l.weightOffset[2] + 2u * k2 * O;
        NTEX_LOOP for (uint o = 0u; o < O; ++o) result[o] += x * NTEXLoadF16(file, row + 2u * o);
    }
}

// Exact texel (x, y) of trained mip `mip`.
void NTEXDecodeTexel(ByteAddressBuffer file, NTEXLayout l, uint mip, uint x, uint y, out float result[NTEX_MAX_OUTPUTS]) {
    float extent = float(l.size >> mip);
    NTEXDecodeUV(file, l, mip, (float(x) + 0.5f) / extent, (float(y) + 0.5f) / extent, result);
}

// Trilinear: blends the two trained mips around `lod` (clamped to the trained range; levels below
// 16 x 16 are not stored, so the coarsest trained level stands in for them).
void NTEXSample(ByteAddressBuffer file, NTEXLayout l, float2 uv, float lod, out float result[NTEX_MAX_OUTPUTS]) {
    float top = float(l.mips - 1u);
    lod = lod < 0.0f ? 0.0f : (lod > top ? top : lod);
    uint m0 = uint(floor(lod));
    uint m1 = m0 + 1u < l.mips ? m0 + 1u : m0;
    float t = lod - float(m0);
    NTEXDecodeUV(file, l, m0, uv.x, uv.y, result);
    if (t > 0.0f && m1 != m0) {
        float other[NTEX_MAX_OUTPUTS];
        NTEXDecodeUV(file, l, m1, uv.x, uv.y, other);
        NTEX_LOOP for (uint o = 0u; o < l.outputs; ++o) result[o] += (other[o] - result[o]) * t;
    }
}

// Finds the channel with `role` (0 albedo, 1 normal, 2 roughness, 3 AO, 4 height, 5 metallic,
// 6 emissive, 7 bent normal, 8 cavity). Returns false when the file has no such channel.
bool NTEXFindChannel(ByteAddressBuffer file, NTEXLayout l, uint role, out uint firstOutput, out uint components, out uint encoding) {
    firstOutput = 0u; components = 0u; encoding = 0u;
    NTEX_LOOP for (uint c = 0u; c < l.channelCount; ++c) {
        uint entry = NTEXLoadU32(file, l.channelTable + 4u * c);   // role, components, firstOutput, encoding
        if ((entry & 0xFFu) == role) {
            components = (entry >> 8) & 0xFFu;
            firstOutput = (entry >> 16) & 0xFFu;
            encoding = (entry >> 24) & 0xFFu;
            return true;
        }
    }
    return false;
}

float NTEXSRGBToLinear(float c) { return c <= 0.04045f ? c / 12.92f : pow((c + 0.055f) / 1.055f, 2.4f); }

#ifndef NTEX_NO_UNITY_HELPERS
// Unity UV convention (v = 0 at the bottom of the image).
void NTEXSampleUnityUV(ByteAddressBuffer file, NTEXLayout l, float2 unityUV, float lod, out float result[NTEX_MAX_OUTPUTS]) {
    float2 uv;
    uv.x = unityUV.x;
    uv.y = 1.0f - unityUV.y;
    NTEXSample(file, l, uv, lod, result);
}
#endif

#endif // NTEX_HLSL_INCLUDED
