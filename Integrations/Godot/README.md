# NTEX for Godot

A Godot 4 editor plugin that imports `.ntex` neural textures as ordinary textures, plus a shader
include for sample-time decoding. Written for Godot 4.3+. **Not yet verified inside the engine**:
the GDScript has not been run; the shader include has been run on the CPU against the test
vectors and compiled as GLSL (see `Integrations/README.md`).

## Install

Copy `addons/ntex` into your project's `addons/` folder, then enable "NTEX Neural Textures" in
Project > Project Settings > Plugins.

## Import

Put a `.ntex` file in the project. The importer (`ntex_import_plugin.gd`) parses it with
`ntex_decoder.gd` (a GDScript port of `ntex_decoder.h`, CRC check included), decodes every trained
mip with rows spread over `WorkerThreadPool`, box-filters the levels below 16 x 16 and saves an
`NTEXTextures` resource holding:

- `textures`: one `ImageTexture` per channel, keyed by role name (`albedo`, `normal`, `roughness`,
  `ambient_occlusion`, `height`, `metallic`, `emissive`, `bent_normal`, `cavity`), all mips:
  - colour (albedo, emissive): RGB8, sRGB-encoded. Godot decides sRGB per sampler, so use it where
    a `source_color` texture is expected (as `StandardMaterial3D` does for albedo);
  - normal, bent normal: RGB8, expanded, normalized and re-encoded; +Y tangent space, Godot's
    convention;
  - scalars: L8; height: RF (32-bit float).
- `material`: a `StandardMaterial3D` wired to albedo, normal, roughness, metallic, AO and emission
  (option `make_material`, on by default);
- `data_texture`: the packed file bytes for the shader include (option `runtime_data_texture`).

Option `compress` compresses colour, normal and scalar textures to BPTC with `Image.compress`.

## Sample-time decoding

Godot spatial shaders cannot bind raw buffers, so the importer packs the file into an RGBA8 image:
texel i holds file bytes 4i to 4i + 3 in R, G, B, A, row-major, 1024 texels wide (doubled while the
height would pass 16384), zero padded. The include converts each fetch back to bytes with
`round(v * 255)`, which is exact for 8-bit UNORM.

```glsl
shader_type spatial;
#include "res://addons/ntex/ntex.gdshaderinc"   // declares uniform sampler2D ntex_data
void fragment() {
    mat4 o0, o1;                                 // outputs 0-15 and 16-31
    ntex_sample(UV, 0.0, o0, o1);
    ALBEDO = ntex_srgb_to_linear(vec3(ntex_output(o0, o1, 0), ntex_output(o0, o1, 1), ntex_output(o0, o1, 2)));
}
```

Assign `NTEXTextures.data_texture` to `ntex_data`. Channel offsets are in `NTEXTextures.channels`
(`first_output`). Outputs are in the stored domain; clamp them. You pick the LOD.

## Limits

- GDScript is slow: expect tens of seconds of total CPU time per 512 x 512 material, spread over
  cores, and about 16 times that at 2048. A GDExtension wrapping `ntex_decoder.h` would be the
  fix for large files.
- Textures are stored as `ImageTexture` inside the `.res`, uncompressed unless `compress` is on.
- The shader include costs about 2.4k multiply-adds and a texel fetch per weight for each decode;
  it supports hidden widths up to 64 and up to 32 outputs.
