# Engine integrations for .ntex

Drop-in samples for using `.ntex` neural textures (Neural Texture Studio, format 1.x) in Unity,
Godot and Unreal. The normative format description is
`Sources/NeuralTextureKit/Resources/Decoder/NTEX_FORMAT.md`; the reference decoders are
`ntex_decoder.h` (C99) and `ntex_decode.metal` in the same folder.

Each integration offers two paths:

1. **Decode on import** (the simple path). The importer decodes every texel on the CPU and
   produces one ordinary texture per channel (albedo, normal, roughness, ...), with the full mip
   chain: the trained levels are decoded, and levels below 16 x 16 are 2 x 2 box means of the
   16 x 16 level. Colour stays sRGB-encoded, unit vectors are expanded and normalized, scalars are
   linear. Your materials then use these like any other texture. The game ships ordinary textures,
   so this path saves repository and source-asset size, not runtime memory.
2. **Decode at sample time**. A shader include decodes texels from the unchanged file bytes, so the
   shipped data stays at neural-texture size. This costs about 2.4k multiply-adds per decode at
   hidden width 32 (twice that for trilinear), which is a lot per pixel; the includes are
   straightforward reference ports, not tuned ones.

| Folder | Engine | Import | Runtime include |
|---|---|---|---|
| `Unity/` | Unity 6 | C# `ScriptedImporter` | `Runtime/Shaders/NTEX.hlsl` (ByteAddressBuffer) |
| `Godot/` | Godot 4.3+ | GDScript `EditorImportPlugin` | `addons/ntex/ntex.gdshaderinc` (bytes packed in an RGBA8 texture) |
| `Unreal/` | UE 5.4+ | C++ `UFactory` using `ntex_decoder.h` | `NTEX/Shaders/Private/NTEX.ush` (ByteAddressBuffer) |

None of the three has been run inside its engine yet. What has been checked outside the engines
is listed below and in each README.

## Test vectors and what was verified

`test-vectors/vectors.json` holds reference decodes of the bundled demo model
`Sources/NeuralTextureStudio/Resources/WornPanels.ntex` (512 x 512, 6 trained mips, hidden width 32,
17 outputs, 9 channels), made with the shipped C header: 48 exact texels (8 per mip, including all
four corners), 6 trilinear samples (including wrap and out-of-range LODs), and `box1x1`, the 1 x 1
level of the import chain.

```sh
cd Integrations/test-vectors
D=../../Sources/NeuralTextureKit/Resources/Decoder
N=../../Sources/NeuralTextureStudio/Resources/WornPanels.ntex
clang -std=c99 -O2 -I $D gen_vectors.c -lm -o gen_vectors && ./gen_vectors $N WornPanels.ntex > vectors.json

python3 ntex_reference.py check vectors.json $N                       # plain-Python port

clang++ -std=c++17 -O2 -DPORT_HLSL=../Unity/Runtime/Shaders/NTEX.hlsl port_harness.cpp -o hlsl_port
python3 check_ports.py vectors.json $N ./hlsl_port                    # Unity HLSL, run on the CPU
clang++ -std=c++17 -O2 -DPORT_HLSL=../Unreal/NTEX/Shaders/Private/NTEX.ush port_harness.cpp -o ush_port
python3 check_ports.py vectors.json $N ./ush_port                     # Unreal HLSL, run on the CPU

python3 godot_translate.py ../Godot/addons/ntex/ntex.gdshaderinc > ntex_godot.inc
clang++ -std=c++17 -O2 -DPORT_GODOT=ntex_godot.inc port_harness.cpp -o godot_port
python3 check_ports.py vectors.json $N ./godot_port                   # Godot shader, run on the CPU

clang++ -std=c++17 -O2 -I ../Unreal/NTEX/Source/ThirdParty/ntex -I ../Unreal/NTEX/Source/NTEXEditor/Private \
    unreal_helper_check.cpp -o unreal_helper_check
python3 check_ports.py vectors.json $N ./unreal_helper_check          # Unreal importer core

dxc -T cs_6_0 -E main -D NTEX_INCLUDE=../Unity/Runtime/Shaders/NTEX.hlsl dxc_compile_check.hlsl   # compile only
python3 godot_translate.py --glsl ../Godot/addons/ntex/ntex.gdshaderinc > ntex.frag && glslangValidator ntex.frag
```

The shader includes are written in a C++-compatible subset, so the harness runs the shader text
itself on the CPU through small shims (`hlsl_cpu_shim.h`, `godot_cpu_shim.h`). Results on
2026-10-28 (max absolute difference over all outputs):

| Port | Max error |
|---|---|
| Python reference (`ntex_reference.py`, 64-bit floats) | 2.5e-7 texels, 1.5e-7 samples, 3.6e-8 box1x1 |
| `NTEX.hlsl` (Unity) on the CPU | 0 |
| `NTEX.ush` (Unreal) on the CPU | 0 |
| `ntex.gdshaderinc` (Godot) on the CPU | 7.5e-9 |
| Unreal importer core (`NTEXDecodeCore.h` + vendored header) | 0 texels, 6e-8 box1x1; byte-layout checks pass |

Both HLSL files also compile with DXC 1.9 (`cs_6_0`, DXIL and `-spirv`), and the Godot include
compiles as GLSL 4.50 with glslangValidator. Not verified anywhere: the C# importer and decoder
(no .NET compiler on the build machine), the GDScript importer and decoder (no Godot), the Unreal
factory, modules and build files (no Unreal), and any of the shaders on a GPU.
