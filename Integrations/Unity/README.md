# NTEX for Unity

A UPM package that imports `.ntex` neural textures as ordinary `Texture2D` assets and provides an
HLSL sample-time decoder. Targets Unity 6. **Not yet verified inside the engine**: the C# has not
been compiled (see `Integrations/README.md` for what was checked).

## Install

Window > Package Manager > + > Add package from disk, and pick `Integrations/Unity/package.json`.
Or copy the `Unity` folder into your project's `Packages/` folder.

## Import

Drop a `.ntex` file into `Assets/`. The importer (`Editor/NTEXImporter.cs`) parses it with
`Runtime/NTEXModel.cs` (a pure C# port of `ntex_decoder.h`, CRC check included), decodes every
trained mip on all cores (`Parallel.For` over rows), box-filters the levels below 16 x 16, and adds:

- an `NTEXAsset` main object listing the channels;
- one `Texture2D` sub-asset per channel, all mips, repeat wrap:
  - albedo, emissive: RGBA32, sRGB (`linear = false`);
  - normal, bent normal: RGBA32, linear, expanded, normalized and re-encoded, alpha 1. Tangent
    space with +Y up, which is Unity's convention; `UnpackNormal` reads it correctly;
  - roughness, AO, metallic, cavity: R8 linear; height: R16 linear.
- optionally (`Keep Runtime Bytes`) the unchanged file as a `TextAsset`.

Import settings: `Compress` (BC7 for colour and normals, BC4 for scalars, through
`EditorUtility.CompressTexture`; off by default), `Keep Runtime Bytes`, filter mode, aniso level.

Unity textures store rows bottom-up, so the importer flips rows; the result displays the same way
as the source image.

## Sample-time decoding

`Runtime/Shaders/NTEX.hlsl` decodes from the file bytes bound as a `ByteAddressBuffer`:

```csharp
GraphicsBuffer buffer = ntexAsset.CreateRuntimeBuffer();   // needs Keep Runtime Bytes; Release() it later
material.SetBuffer("_NTEXFile", buffer);
```

```hlsl
#include "Packages/com.neuraltexturestudio.ntex/Runtime/Shaders/NTEX.hlsl"
ByteAddressBuffer _NTEXFile;
...
NTEXLayout layout = NTEXReadLayout(_NTEXFile);
float o[NTEX_MAX_OUTPUTS];
NTEXSampleUnityUV(_NTEXFile, layout, uv, lod, o);   // flips v: .ntex v = 0 is the top row
uint first, comps, enc;
if (NTEXFindChannel(_NTEXFile, layout, 0, first, comps, enc))   // 0 = albedo
    albedo = NTEXSRGBToLinear(saturate(o[first]));              // per component
```

Outputs are in the stored domain: sRGB colour, (n + 1) / 2 unit vectors, linear scalars. You pick
the LOD; there is no hardware filtering.

## Limits

- Import decodes on the CPU: roughly a few seconds for 512 x 512, about 16 times longer at 2048.
- Imported textures are uncompressed unless `Compress` is on, and stay CPU-readable.
- The HLSL decoder needs `ByteAddressBuffer` support (DX11+, Metal, Vulkan) and supports hidden
  widths up to 64 and up to 32 outputs. It costs about 2.4k multiply-adds per decode.
- Box filtering of the levels below 16 x 16 is done in the stored domain, as the trainer does for
  the trained levels.
