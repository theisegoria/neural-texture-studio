# The .ntexbc block-latent neural texture format, version 1.1

A `.ntexbc` file stores one PBR material set as a neural texture whose latent features live in
ordinary mipmapped textures, optionally block-compressed, and whose decoder is a network with one
hidden layer. A material shader samples the latents with the texture unit (one bilinear fetch per
latent texture) and runs the decoder inline. The approach follows the idea of Weinreich et al.,
"Real-Time Neural Materials using Block-Compressed Features" (Eurographics 2024): store the features
in a hardware block-compressed format and fit the decoder to what the texture unit returns.

`.ntexbc` is a separate format with its own magic and version. It does not change `.ntex` 1.x, which
keeps its layout and decoding arithmetic (`NTEX_FORMAT.md`). Neural Texture Studio produces a
`.ntexbc` from a trained `.ntex` model and its source material.

This document is the normative description. `ntexbc_decoder.h` (C99) and `ntexbc_decode.metal` are
reference implementations, both under the Apache License 2.0.

## Conventions

As in `.ntex`: little-endian; `u8`, `u16`, `u32`, `u64` unsigned integers; `f16` IEEE binary16;
`f32` IEEE binary32; "padded to 4" appends zero bytes until the offset from the start of the file is
a multiple of 4; texel (x, y) has x to the right and y downwards.

## Latent codecs

| Code | Codec | Latent channels per texture | Metal pixel format | Bits per texel |
|---|---|---|---|---|
| 0 | RGBA8, uncompressed | 4 | `rgba8Unorm` | 32 |
| 1 | BC5 (RGTC2): two BC4 blocks, R then G | 2 | `bc5_rgUnorm` | 8 |
| 2 | RGBA8, mip-paired (minor 1) | 4 | `rgba8Unorm` | 32 |
| 3 | BC5, mip-paired (minor 1) | 2 | `bc5_rgUnorm` | 8 |

Bit 1 of the code (value 2) marks a **mip-paired** file; bit 0 is the texel codec. In a mip-paired
file the odd mips have no latent levels of their own: mip 2k + 1 samples the levels of mip 2k (twice
its own latent density), as in the mip-pair grid sharing of Vaidyanathan et al. 2023. Neural Texture
Studio writes it for models trained with `TrainingSettings.mipPairSharing`.

Every latent grid has 8 channels, so it takes 2 RGBA8 textures or 4 BC5 textures. RGBA8 suits
engines that block-compress with their own encoder (the decoder was then fitted to 8-bit latents,
not to that encoder's output). BC5 needs no second encoder: the decoder is fitted to the reference
decode of the stored blocks. A texture unit may interpolate the palette at its own precision (see
below); on the fixture measured so far that changes the decoded material by less than 0.1 dB.

## Layout

| Offset | Type | Field |
|---|---|---|
| 0 | char[4] | Magic `NTBC` |
| 4 | u16 | Major version: 1. Readers reject other majors. |
| 6 | u16 | Minor version: 0, or 1 when the codec is mip-paired (2 or 3). Readers accept any minor. |
| 8 | u32 | `size`: mip-0 extent (square, a power of two, 16 to 8192) |
| 12 | u32 | `mips`: log2(size) - 3 trained levels, mip m has extent size >> m (down to 16) |
| 16 | u32 | `codec`: latent codec (table above) |
| 20 | u32 | `aDivisor`: texels per fine (A) latent texel along each axis |
| 24 | u32 | `bDivisor`: texels per coarse (B) latent texel along each axis |
| 28 | u32 | Feature count: 25 |
| 32 | u32 | `hidden`: width of the hidden layer |
| 36 | u32 | `outputs`: network outputs (the sum of the channels' components) |
| 40 | u32 | Layer count: 2 |
| 44 | u32 | `channelCount` |
| 48 | u32 | `nameLength`: bytes of the UTF-8 material name |
| 52 | u32 | Flags: 0 (reserved) |
| 56 | u64 | Payload bytes: the file length minus 64 (header) and 4 (CRC) |

Then, in order:

1. **Channel table**: `channelCount` entries of 4 bytes, exactly as in `.ntex`
   (`u8 role, u8 components, u8 firstOutput, u8 encoding`; the role and encoding codes are those of
   `NTEX_FORMAT.md`, including role 9, opacity).
2. **Name**: `nameLength` bytes of UTF-8, padded to 4.
3. **Network**: two layers, 25 -> hidden and hidden -> outputs. For each layer: the weights as
   `f16 W[inputs][outputs]` (row-major), padded to 4; then the biases as `f32 b[outputs]`.
4. **Dequantisation table**: for each mip m = 0 ..< mips, grid A then grid B: `f32 scale[8]`, then
   `f32 offset[8]`. In a mip-paired file an odd mip's entries repeat those of the even mip below;
   readers use the even mip's entries.
5. **Latent textures**: `T = 8 / channelsPerTexture` textures for grid A (texture t holds latent
   channels `t * channelsPerTexture ..< (t + 1) * channelsPerTexture`), then `T` for grid B. For each
   texture, for each stored mip (every m = 0 ..< mips, or only the even m = 0, 2, 4, ... when the file
   is mip-paired), one level:
   - `u32 extent`: max(1, (size >> m) / divisor), so the levels form an ordinary mip chain;
   - `u32 byteCount`: `extent² * 4` for RGBA8, `ceil(extent / 4)² * 16` for BC5;
   - the level's bytes, padded to 4. RGBA8 texels are row-major. BC5 blocks are row-major, each 16
     bytes (the R channel's BC4 block, then G's). Levels smaller than 4 x 4 occupy one block whose
     texels outside the level are ignored.
6. **CRC-32**: a `u32` IEEE CRC-32 (polynomial 0xEDB88320) of every preceding byte.

## Decoding a stored latent texel

RGBA8: `t = byte / 255`.

BC5 channel c is the BC4 block at `c * 8` in the block: endpoints `r0 = byte[0]`, `r1 = byte[1]`, and
texel `i = (y % 4) * 4 + x % 4` has the 3-bit index at bits `3i ..< 3i + 3` of the little-endian
48-bit integer in bytes 2 ..< 8. With index k:

```
k = 0: t = r0 / 255          k = 1: t = r1 / 255
r0 > r1:   k = 2..7: t = ((8 - k) r0 + (k - 1) r1) / (7 * 255)
r0 <= r1:  k = 2..5: t = ((6 - k) r0 + (k - 1) r1) / (5 * 255);  k = 6: t = 0;  k = 7: t = 1
```

Each fraction is one f32 division of exact integers, so conforming CPU decoders agree bit for bit.
GPU texture units may decode BC5 at a different internal precision. Apple silicon (measured on an M5,
every endpoint pair and index) interpolates with 6-bit weights and keeps the sum unrounded:

```
value = ((64 - w) * r0 + w * r1) / (64 * 255)
w = 9, 18, 27, 37, 46, 55   for k = 2...7 when r0 > r1
w = 13, 26, 38, 51          for k = 2...5 when r0 <= r1
```

Endpoints and the constants 0 and 1 are unchanged; interpolated entries differ from the reference by
up to 1.71/255. To check a GPU decoder, decode the reference latents with the device's own rule and
compare decoded outputs to 2e-3: NeuralTextureKit has `BC5Codec.Interpolation` (`exact`,
`sixBitWeights`), `BC5Codec.Interpolation.probe(device:)` and `BlockLatentModel.decodingBC5(with:)`
for this. On the 64² test material the BC5 export decodes to 39.03 dB with the reference rule and
39.06 dB with the 6-bit rule.

## Decoding a texel

To decode trained mip `m` at texture coordinates (u, v) in [0, 1), wrapping. For an exact texel
(x, y), use u = (x + 0.5) / (size >> m) and v = (y + 0.5) / (size >> m). Let `L = m` for an ordinary
file and `L = m & ~1` (the even mip at or below m) for a mip-paired one.

```
for G in (A, B), on level L of G's textures (extent n = max(1, (size >> L) / divisor)):
    gx = u * n - 0.5;  gy = v * n - 0.5
    x0 = floor(gx); y0 = floor(gy); tx = gx - x0; ty = gy - y0
    corners (wrapped modulo n): (x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1)
    weights: (1-tx)(1-ty), tx(1-ty), (1-tx)ty, tx ty
    s[c] = sum over the corners, in that order, of weight * t(corner, c)          c = 0..7
    latent_G[c] = s[c] * scale[L][G][c] + offset[L][G][c]
(fx, fy) = (tx, ty) of grid A

features[0..7]   = latent_A
features[8..15]  = latent_B
features[16]     = m / 16          (the trained mip itself, also when L != m)
features[17..20] = sin 2πfx, cos 2πfx, sin 4πfx, cos 4πfx
features[21..24] = sin 2πfy, cos 2πfy, sin 4πfy, cos 4πfy

h   = silu(features · W0 + b0)       silu(x) = x / (1 + e^-x)
out = h · W1 + b1                    out[firstOutput ..< firstOutput + components] is a channel
```

`s[c]` is exactly what a texture unit returns for a bilinear sample (linear min/mag filter, repeat
addressing, level L as an explicit level, no mip blending), so a shader takes one sample per
latent texture and applies the scale and offset. Hardware filtering weights have reduced precision,
so the sampled path differs from the reference by up to about 1/256 of the difference between
neighbouring texels; `ntexbc_decode.metal` provides both the exact (four `read`s) and the sampled path.

Weights are binary16; accumulate in at least binary32. Outputs are in each channel's stored domain,
as in `.ntex`. **Between mips**: decode the two trained levels around the LOD and blend linearly.

## Size

The latent textures cost, per mip, `(cells_A² + cells_B²) * 8` bytes for RGBA8 and about half that
for BC5 (whole 4 x 4 blocks); the dequantisation table adds 128 bytes per mip and the network
`2 * (25h + h·outputs) + 4 * (h + outputs)` bytes. At the Quality density (divisors 2/4) a BC5 file
costs about 14 bits per mip-0 texel for every channel together, counting the full mip chain, against
about 27 for `.ntex` and 64 for a BC7/BC5 set of all nine roles.

A mip-paired file is uploaded like an ordinary one with only the even levels filled (`ntexbc_decode.metal`
reads `mipPairs` from its parameter block and samples level L); an engine may instead keep each stored
level in its own texture.

## Versioning

New minor versions only add meaning to reserved fields, the flags, role codes or codec codes, so readers
that do not know them still decode correctly or reject what they do not know. Any other change to the
layout or the decoding arithmetic bumps the major version.

Minor 1 added the mip-paired codec codes 2 and 3. They change which levels are stored, which is why
they are new codec codes rather than a flag: a 1.0 reader checks the codec field in the header, before
it reads any table or level, and rejects codes it does not know (`ntexbc_decoder.h` 1.0 returns
`NTEXBC_ERROR_MALFORMED`, NeuralTextureKit 1.0 reports "latent codec 3"), so it refuses a mip-paired
file at once instead of misreading its levels. Readers of 1.1 read every 1.0 file unchanged, and
writers emit minor 0 for files without mip pairs.

Mip pairs are stored here and not in `.ntex`: `.ntex` 1.x readers accept any minor and ignore the flags
field, so a mip-paired `.ntex` 1.x file would only be refused deep inside its grid table, as a corrupt
file, and the `.ntex` versioning rule reserves layout changes for a new major version. `.ntex` stays
1.x; a mip-shared model written there is first materialized (`materializingSharedGrids()`).
