# NTEX for Unreal Engine

A UE5 plugin that imports `.ntex` neural textures as one `UTexture2D` per channel, plus
`NTEX.ush` for sample-time decoding in custom shaders. Written for UE 5.4+. **Not yet verified
inside the engine**: the plugin has not been compiled with Unreal Build Tool. Its engine-independent
core (`NTEXDecodeCore.h` with the vendored header) and `NTEX.ush` have been built with clang and
checked against the test vectors (see `Integrations/README.md`).

## Install

Copy `Unreal/NTEX` to your project's `Plugins/` folder, regenerate project files and build. The
plugin has three modules: `NTEXShaders` (runtime, PostConfigInit; maps `Shaders/` to `/Plugin/NTEX`),
`NTEX` (runtime; the `UNTEXAsset` class) and `NTEXEditor` (the import factory).

`Source/ThirdParty/ntex/ntex_decoder.h` is a copy of the reference decoder. It must match the header
shipped with the Neural Texture Studio version that wrote your files; copy it again when you update.

## Import

Drag a `.ntex` file into the Content Browser. `UNTEXFactory` parses it with `ntex_parse` (CRC
check included), decodes every trained mip with `ParallelFor` over rows, box-filters the levels
below 16 x 16, and creates:

- a `UNTEXAsset` named after the file, listing the channels;
- one `UTexture2D` per channel, as a sibling asset `<File>_<Role>`, with the decoded mips kept
  (`TMGS_LeaveExistingMips`) and wrap addressing:
  - albedo, emissive: BGRA8 source, sRGB, default compression;
  - normal, bent normal: BGRA8, expanded, normalized, re-encoded, `TC_Normalmap`. The format is
    OpenGL +Y; Unreal expects DirectX -Y, so the importer negates Y (console variable
    `ntex.FlipGreen`, default 1);
  - roughness, AO, metallic, cavity: G8; height: G16; both `TC_Grayscale` (uncompressed; switch to
    BC4 "Alpha" in the texture editor if memory matters).

Set `ntex.KeepFileBytes 1` before importing to keep the unchanged file in `UNTEXAsset::FileBytes`
for runtime decoding. Re-importing over existing assets reuses the sibling textures.

## Sample-time decoding

```hlsl
#include "/Plugin/NTEX/Private/NTEX.ush"
ByteAddressBuffer NTEXFile;
...
NTEXLayout layout = NTEXReadLayout(NTEXFile);
float o[NTEX_MAX_OUTPUTS];
NTEXSample(NTEXFile, layout, uv, lod, o);   // v = 0 is the top row, as in Unreal
```

Upload `FileBytes` as a byte-address buffer (for example `FRDGBufferDesc::CreateByteAddressDesc`)
and bind its SRV in a global or compute shader. Material Custom nodes cannot bind a
`ByteAddressBuffer`, so in material graphs use the imported textures. Decoded normals are +Y;
negate Y for Unreal.

## Limits

- No reimport handler: re-import by importing the file again over the existing asset.
- Import decodes on the CPU (C, all cores); expect about a second for 512 x 512.
- `NTEX.ush` supports hidden widths up to 64 and up to 32 outputs and costs about 2.4k
  multiply-adds per decode.
