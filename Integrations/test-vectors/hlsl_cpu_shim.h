// hlsl_cpu_shim.h: just enough HLSL for the C++ compiler to run NTEX.hlsl / NTEX.ush on the CPU.
// Test use only (see check_ports.py).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
typedef uint32_t uint;
struct float2 { float x, y; };
struct ByteAddressBuffer {
    const uint8_t *bytes;
    uint Load(uint address) const { uint v; std::memcpy(&v, bytes + address, 4); return v; }
};
inline float asfloat(uint u) { float f; std::memcpy(&f, &u, 4); return f; }
inline float f16tof32(uint h) {
    _Float16 v; uint16_t bits = (uint16_t)(h & 0xFFFFu); std::memcpy(&v, &bits, 2); return (float)v;
}
using std::floor; using std::sin; using std::cos; using std::exp; using std::pow;
inline uint max(uint a, uint b) { return a > b ? a : b; }
#define out
#define inout
#define NTEX_LOOP
