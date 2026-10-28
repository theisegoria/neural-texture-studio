// godot_cpu_shim.h: just enough of the Godot shading language for the C++ compiler to run a
// translated ntex.gdshaderinc on the CPU (see godot_translate.py). Test use only.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
typedef uint32_t uint;
struct vec2 { float x, y; vec2(float a = 0, float b = 0) : x(a), y(b) {} };
struct ivec2 { int x, y; ivec2(int a = 0, int b = 0) : x(a), y(b) {} };
struct vec4 {
    float r, g, b, a;   // also .v[i] through operator[]
    vec4(float x = 0, float y = 0, float z = 0, float w = 0) : r(x), g(y), b(z), a(w) {}
    float &operator[](int i) { return (&r)[i]; }
    float operator[](int i) const { return (&r)[i]; }
};
struct mat4 {
    vec4 c[4];
    mat4() {}
    mat4(vec4 a, vec4 b, vec4 d, vec4 e) : c{a, b, d, e} {}
    vec4 &operator[](int i) { return c[i]; }
    const vec4 &operator[](int i) const { return c[i]; }
};
inline mat4 operator-(const mat4 &a, const mat4 &b) { mat4 r; for (int i = 0; i < 16; ++i) r.c[i / 4][i % 4] = a.c[i / 4][i % 4] - b.c[i / 4][i % 4]; return r; }
inline mat4 operator+(const mat4 &a, const mat4 &b) { mat4 r; for (int i = 0; i < 16; ++i) r.c[i / 4][i % 4] = a.c[i / 4][i % 4] + b.c[i / 4][i % 4]; return r; }
inline mat4 operator*(const mat4 &a, float t) { mat4 r; for (int i = 0; i < 16; ++i) r.c[i / 4][i % 4] = a.c[i / 4][i % 4] * t; return r; }

// The RGBA8 data texture, packed exactly as the Godot importer does (width 1024 here).
struct sampler2D { int width = 1024, height = 0; std::vector<uint8_t> texels; };
static sampler2D ntex_data;
inline void godot_bind_data(const uint8_t *bytes, size_t n) {
    size_t words = (n + 3) / 4;
    ntex_data.height = (int)((words + ntex_data.width - 1) / ntex_data.width);
    ntex_data.texels.assign((size_t)ntex_data.width * ntex_data.height * 4, 0);
    std::memcpy(ntex_data.texels.data(), bytes, n);
}
inline ivec2 textureSize(const sampler2D &s, int) { return ivec2(s.width, s.height); }
inline vec4 texelFetch(const sampler2D &s, ivec2 p, int) {   // UNORM8 fetch: byte / 255
    const uint8_t *t = &s.texels[((size_t)p.y * s.width + p.x) * 4];
    return vec4(t[0] / 255.0f, t[1] / 255.0f, t[2] / 255.0f, t[3] / 255.0f);
}
inline float uintBitsToFloat(uint u) { float f; std::memcpy(&f, &u, 4); return f; }
inline vec2 unpackHalf2x16(uint h) {
    _Float16 lo, hi; uint16_t a = (uint16_t)(h & 0xFFFFu), b = (uint16_t)(h >> 16);
    std::memcpy(&lo, &a, 2); std::memcpy(&hi, &b, 2); return vec2((float)lo, (float)hi);
}
inline uint max(uint a, uint b) { return a > b ? a : b; }
inline int min(int a, int b) { return a < b ? a : b; }
inline float clamp(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
using std::floor; using std::sin; using std::cos; using std::exp; using std::round;
