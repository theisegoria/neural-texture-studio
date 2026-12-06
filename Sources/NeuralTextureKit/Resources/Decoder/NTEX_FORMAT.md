# The .ntex neural texture format, version 1.0

A `.ntex` file stores one PBR material set (up to nine channel roles, every mip from the full
extent down to 16 x 16) as a random-access neural texture. The method follows Vaidyanathan et al.,
"Random-Access Neural Compression of Material Textures" (SIGGRAPH 2023): quantized latent feature
grids plus one small multilayer perceptron (MLP) shared by all channels. Any texel of any mip can be
decoded on its own, so the format suits both sample-time decoding in shaders and decode-on-load.

This document is the normative description. `ntex_decoder.h` (C99) and `ntex_decode.metal` are
reference implementations, and both are licensed under the Apache License 2.0.

## Conventions

- Little-endian throughout. `u8`, `u16`, `u32`, `u64` are unsigned integers; `f16` is IEEE 754
  binary16; `f32` is IEEE 754 binary32.
- "Padded to 4" means zero bytes are appended until the offset from the start of the file is a
  multiple of 4. Readers may rely on every section starting 4-byte aligned.
- Texel (x, y) has x to the right and y downwards; row 0 is the top row of the source image.

## Layout

| Offset | Type | Field |
|---|---|---|
| 0 | char[4] | Magic `NTEX` |
| 4 | u16 | Major version: 1. Readers reject other majors. |
| 6 | u16 | Minor version: 0, or 1 when the channel table uses role 9 (opacity). Readers accept any minor. |
| 8 | u32 | `size`: mip-0 extent (square, a power of two, 16 to 8192) |
| 12 | u32 | `mips`: log2(size) - 3 trained levels, mip m has extent size >> m (down to 16) |
| 16 | u32 | Latent channels per grid: 8 |
| 20 | u32 | `aDivisor`: texels per fine (A) latent cell along each axis |
| 24 | u32 | `bDivisor`: texels per coarse (B) latent cell along each axis |
| 28 | u32 | Feature count: 25 |
| 32 | u32 | `hidden`: width of both hidden layers |
| 36 | u32 | `outputs`: network outputs (the sum of the channels' components) |
| 40 | u32 | Layer count: 3 |
| 44 | u32 | `channelCount` |
| 48 | u32 | `nameLength`: bytes of the UTF-8 material name |
| 52 | u32 | Flags: 0 (reserved) |
| 56 | u64 | Payload bytes: the file length minus 64 (header) and 4 (CRC) |

Then, in order:

1. **Channel table**: `channelCount` entries of 4 bytes each:
   `u8 role, u8 components, u8 firstOutput, u8 encoding`. Entries are in ascending role order and
   their outputs are contiguous.
2. **Name**: `nameLength` bytes of UTF-8, padded to 4.
3. **Network**: three layers with shapes 25 -> hidden, hidden -> hidden, and hidden -> outputs.
   For each layer: the weights as `f16 W[inputs][outputs]` (row-major, so input k's weights to
   every output are contiguous), padded to 4; then the biases as `f32 b[outputs]`.
4. **Latent grids**: for each mip m = 0 ..< mips, grid A and then grid B:
   - `u32 cells`: max(1, (size >> m) / divisor)
   - `f32 scale[8]`, then `f32 offset[8]`
   - `u8 codes[cells * cells * 8]`: cell-major (row-major cells), channel-minor; padded to 4.
   A latent value is `code / 255 * scale[c] + offset[c]`.
5. **CRC-32**: a `u32` IEEE CRC-32 (polynomial 0xEDB88320, as in zlib) of every preceding byte.

## Roles and encodings

| Code | Role | Components | Encoding |
|---|---|---|---|
| 0 | albedo (base colour) | 3 | 1 sRGB |
| 1 | normal (tangent space, OpenGL +Y) | 3 | 2 unit vector |
| 2 | roughness (perceptual) | 1 | 0 linear |
| 3 | ambient occlusion | 1 | 0 linear |
| 4 | height | 1 | 0 linear |
| 5 | metallic | 1 | 0 linear |
| 6 | emissive | 3 | 1 sRGB |
| 7 | bent normal (tangent space, +Y) | 3 | 2 unit vector |
| 8 | cavity | 1 | 0 linear |
| 9 | opacity (alpha / coverage; minor version 1) | 1 | 0 linear |

Decoded values are in each map's stored domain, nominally [0, 1]; clamp them before use.

- **sRGB (1)**: sRGB-encoded colour, exactly what the source texture stored. Convert to linear with
  the sRGB transfer function if you sample it like an `_SRGB` texture format.
- **Unit vector (2)**: (n + 1) / 2. Expand with 2v - 1 and normalize. Coarser mips are box-filtered
  means of mip 0 and are deliberately not renormalized, so the vector's length below 1 encodes
  the normal variance (useful for specular anti-aliasing, as with Toksvig or LEAN mapping).
- **Linear (0)**: the stored scalar.

## Decoding a texel

To decode trained mip `m` at texture coordinates (u, v) in [0, 1), wrapping. For an exact texel
(x, y), use u = (x + 0.5) / (size >> m) and v = (y + 0.5) / (size >> m).

```
for G in (A, B) of mip m:
    gx = u * G.cells - 0.5;  gy = v * G.cells - 0.5
    x0 = floor(gx); y0 = floor(gy); tx = gx - x0; ty = gy - y0
    corners (wrapped modulo cells): (x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1)
    weights: (1-tx)(1-ty), tx(1-ty), (1-tx)ty, tx ty
    latent_G[c] = sum over corners of weight * (code / 255 * scale[c] + offset[c]),  c = 0..7
(fx, fy) = (tx, ty) of grid A

features[0..7]   = latent_A
features[8..15]  = latent_B
features[16]     = m / 16
features[17..20] = sin 2πfx, cos 2πfx, sin 4πfx, cos 4πfx
features[21..24] = sin 2πfy, cos 2πfy, sin 4πfy, cos 4πfy

h1  = silu(features · W0 + b0)       silu(x) = x / (1 + e^-x)
h2  = silu(h1 · W1 + b1)
out = h2 · W2 + b2                   out[firstOutput ..< firstOutput + components] is a channel
```

Weights are binary16. Accumulate in at least binary32. The reference decoders and the trainer use
exactly this arithmetic, so any conforming decoder agrees with them to within float rounding.

**Between mips** (trilinear filtering): decode the two trained levels around the LOD and blend
linearly. Below 16 x 16, box-filter the 16 x 16 level or clamp to it.

## Size

Latent bytes per mip are `8 * (cells_A² + cells_B²) + 136`. The network adds
`2 * (25h + h² + h·outputs) + 4 * (2h + outputs)` bytes once per material. At the Quality density
(divisors 2/4) the whole material costs about 26.7 bits per mip-0 texel for every channel together,
counting the full mip chain. On the same basis, the equivalent BC7/BC5 set for all nine roles costs
about 64 bits.

## Versioning

New minor versions only add meaning to reserved fields, to the flags or to role codes, so readers
that do not know them still decode correctly, or reject a channel whose role code they do not know.
Minor 1 added role 9 (opacity); writers emit minor 0 for files without it. Any change to the layout or the decoding arithmetic bumps the major
version.

Mip-pair grid sharing (odd mips sampling the even mip's grids) is not a `.ntex` 1.x feature: it would
change which grids are stored, and readers that accept any minor and ignore the flags would only meet
it as a malformed grid table. It is stored in `.ntexbc` 1.1 (mip-paired codecs, see
`NTEXBC_FORMAT.md`); a mip-shared model is written to `.ntex` after
`NeuralTextureModel.materializingSharedGrids()` resamples its shared grids to every mip's own extent.
