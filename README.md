<p align="center"><img src="Resources/AppIcon-256.png" width="128" alt="Neural Texture Studio icon"></p>

# Neural Texture Studio

Compress whole **PBR material sets** into one small **neural texture**, trained on your Mac. You give it a folder of
maps: albedo, normal, roughness, AO, height, metallic, emissive, bent normal and cavity. Neural Texture Studio learns
all of them, at every mip, as a set of quantized latent grids plus one tiny network. The result is about 2.4× smaller
than the same set in BC7/BC5, and any texel can be decoded on its own with a few dozen lines of shader code.

<p align="center"><img src="docs/images/02-side-by-side.png" width="900" alt="Neural Texture Studio comparing the source albedo with the neural reconstruction"></p>

- **Random-access neural compression.** It follows *Random-Access Neural Compression of Material Textures*
  (Vaidyanathan et al., SIGGRAPH 2023). Each mip has a fine and a coarse grid of 8-channel latents, and one
  25 → 32 → 32 → N MLP decodes every channel together. Because the channels are learned jointly, the network
  exploits the correlations between albedo, height, normals and masks that per-texture block compression can't see.
- **Made for small teams.** Drop a folder in, check the roles it guessed from the file names, and press Train. You
  watch the loss and PSNR live, compare side by side, with a wipe or as an amplified difference, and inspect single
  texels. Per-channel, per-mip PSNR and normal-angle error are measured on the exported, quantized model.
- **Honest baselines.** Every material is also encoded as BC7/BC5/BC4 and as ASTC 4×4 with the system's own encoders,
  and decoded back, so you see size and quality side by side before you decide.
- **Open format, drop-in decoders.** `.ntex` is a small documented container. Export the reference decoder, a Metal
  shader and a single-file C header, and decode in any engine: per sample in a material shader, or once on load.
- **Fast, and still Apple-native.** On the GPU, the whole training step (texel gather, network, latent scatter,
  Adam) is Metal compute plus a Metal Performance Shaders Graph in one command buffer, queued step after step: about
  19M texels/s on a base M5. The CPU path uses Accelerate and is bit-exact for a given seed.
- **Packed maps, opacity and presets.** ORM/ARM/RMA/MRA, Unity MetallicSmoothness and Mask Map split per channel;
  base-colour alpha becomes opacity. Quality+, Quality, Balanced and Compact presets, per-channel emphasis, and a
  size-target mode that fits a byte budget.
- **See it lit.** A 3D preview shows source and neural side by side on a sphere, cube or tiled plane.
- **Libraries, not just materials.** A batch queue, saved projects, per-channel training charts, and HTML/CSV library
  reports with a per-material verdict.
- **No dependencies.** ImageIO reads PNG, TIFF and EXR at 8, 16 or 32 bits. The app uses SwiftUI
  with Liquid Glass. It needs macOS 27 on Apple silicon.

## What's included
| Product | What it is |
|---|---|
| **Neural Texture Studio.app** | A Liquid Glass app: material import with role detection, a batch queue, live training charts, a zoomable comparison viewer with a texel inspector, quality tables, BC and ASTC comparisons, and export. |
| `neural-texture` | The CLI: `demo`, `scan`, `train`, `batch`, `inspect`, `decode`, `export-decoder`. |
| `NeuralTextureKit` | The Swift library: texture import, the trainer (GPU and CPU), the `.ntex` format, decoders, metrics and baselines. |
| `Reference Decoder/` | `ntex_decode.metal` (per thread), `ntex_decode_simd.metal` (Metal 4, SIMD-group matmul), `ntex_decoder.h` and `NTEX_FORMAT.md`, for your engine. |
| `Integrations/` (source) | Unity, Godot and Unreal import samples with runtime decoders, plus test vectors. |
| `Samples/WornPanels` | The demo material: procedural painted metal panels with all nine channels. |

The app opens with the demo material, already trained, so you can compare at once or retrain it yourself.

<p align="center"><img src="docs/images/04-training.png" width="900" alt="Training the demo material with live loss and PSNR charts and the wipe comparison"></p>
<p align="center"><img src="docs/images/05-lit-preview.png" width="900" alt="The lit preview: source and neural spheres side by side"></p>

## Download
The source tree is marked **1.2.0**. This version is prepared for release. Publication and notarization
remain pending. The [changelog](CHANGELOG.md) distinguishes the prepared build from later source changes.

Get the DMG from [Releases](https://github.com/theisegoria/neural-texture-studio/releases/latest), open it and drag
Neural Texture Studio to Applications. The `neural-texture` tool is in the DMG's *Command Line Tool* folder; copy the
tool and the bundle next to it into a folder on your `PATH`. Requires macOS 27 on Apple silicon. Release builds are
signed with a Developer ID but not notarized: the first time, right-click the app in Applications and choose
**Open**, then **Open** again.

## Preparing a material
Put one material's maps in a folder. File names are matched to roles: `BaseColor`, `Albedo` or `Diffuse`; `Normal`
or `nrm`; `Roughness`; `AO` or `Occlusion`; `Height` or `Displacement`; `Metallic` or `Metalness`; `Emissive`;
`BentNormal`; `Cavity`. You can change any role in the app or with `--role` in the CLI.

- Every channel is optional. A model holds only the roles you assign.
- Normals are tangent space, OpenGL convention (+Y). Tick *DirectX normal* (or pass `--flip-green`) for -Y maps.
- Maps are trained square, at the largest power of two that fits the largest map (16 to 8192). Other maps are
  resampled to that size.
- Packed maps (ORM, ARM, RMA, MRA, MetallicSmoothness, Mask Map) are split per channel, and smoothness is inverted
  to roughness. A base colour's alpha becomes opacity when there is no opacity map.

## Quick start (CLI)
```sh
neural-texture demo WornPanels                          # write the demo material
neural-texture train WornPanels -o WornPanels.ntex --compare --report receipt.json
neural-texture inspect WornPanels.ntex --material WornPanels
neural-texture decode WornPanels.ntex decoded/          # PNGs of every channel
neural-texture batch Materials/* -o Compressed/         # a whole library
neural-texture export-decoder MyEngine/ThirdParty/ntex
```

`--preset quality-plus|quality|balanced|compact` picks the density and network width, `--length
preview|standard|thorough` the training length, `--backend gpu|cpu` the device, `--weight role=value` the channel
emphasis, `--max-bytes 1M` / `--min-psnr 40` a size or quality target, and `--balance γ` the adaptive balance.
`batch … --report-html report.html --report-csv report.csv` writes a library report.

## Paged training

At 4096 × 4096 and above, training keeps the coarse mips resident and rotates through 1024 × 1024 tiles
of the fine mips. Each seeded round visits every tile. Choose **Steps per tile** in the Training inspector
or pass `--tile-steps 1`, `2` or `4` to `train` or `batch`. Four is the default. A shorter interval revisits
each region sooner and refills target memory more often. The setting has no effect on unpaged runs.
Use `--tile 0` for an unpaged reference, or `--tile N` to request a different tile extent.

The opt-in benchmark trains the nine-role Worn Panels demo at 4096 × 4096. Select one command and run it
by itself. The GPU run needs exclusive use of the training GPU.

```sh
NTEX_SKIP_GPU=1 NTEX_PAGING_4K=cpu swift test -c release --filter PagingQuality4KTests
NTEX_PAGING_4K=gpu swift test -c release --filter PagingQuality4KTests
```

Each run compares unpaged training and four, two and one steps per tile. All four use material seed 7,
training seed 3, Quality density, width 32, 16,640 steps and 32,768 samples per step. Lines beginning
`PAGING_4K` contain JSON with planned memory, training time, throughput, model bytes, mean PSNR at
mips 0 and 1 and per-role mip-0 PSNR. The deltas are mip-0 dB relative to unpaged training and, once
available, the four-step baseline. Positive values indicate better reconstruction. The memory plan
excludes material generation and quality measurement. Time excludes setup and evaluation. This comparison
does not change defaults or publish models.

## Latent density
| Preset | Texels per latent (fine/coarse) | Bits per texel, all channels, whole mip chain | Use for |
|---|---|---|---|
| **Quality+** | 2 / 4, width 64 | ≈ 27–28.5 (the network is a larger share on small maps) | Hero materials; +1.6 dB over Quality on the demo, 2× decode cost |
| **Quality** | 2 / 4 | ≈ 26.8 | Close-up materials: the quality operating point |
| Balanced | 4 / 8 | ≈ 6.8 | Most environment materials |
| Compact | 8 / 16 | ≈ 1.8 | Distant or low-frequency materials |

For comparison, the nine-role set as BC7/BC5 costs about 64 bits per texel on the same basis.

## Results on the demo material
`Worn Panels`, 512 × 512, nine channels (17 outputs), the Quality density and the standard schedule (5,184 steps of
8,192 texels). It trained in 85 s on the CPU of a base M5 MacBook Pro while other work was running. Mean PSNR at mip 0
in each map's stored domain:

| | Size (whole mip chain) | Mean PSNR | Albedo | Normal | Roughness | Height | Metallic |
|---|---|---|---|---|---|---|---|
| **Neural (Quality)** | **859 KB** | 43.6 dB | 47.6 dB | 41.7 dB · 0.88° | 47.6 dB | 44.6 dB | 43.7 dB |
| ASTC 4×4 | 2.0 MB | 45.2 dB | 45.1 dB | 42.6 dB · 0.74° | 40.8 dB | 41.5 dB | 40.7 dB |
| BC7 / BC5 / BC4 | 2.0 MB | 48.7 dB | 45.6 dB | 51.5 dB · 0.37° | 41.7 dB | 43.0 dB | 43.0 dB |

At 2.4× smaller, the neural texture beats ASTC 4×4 on albedo, roughness, height and metallic. It trails on normals,
AO and cavity, which carry the most high-frequency detail. Coarser mips lose a few dB more (see the app's quality
table). Reproduce the table with `neural-texture train … --compare`.

On the GPU the same material at 256² with the thorough schedule (8,000 steps of 32,768 texels) trains at 19.4M
texels/s, 13.5 s per model. With adaptive balance on (the default), cavity gains 2.5 dB and AO 0.8 dB over a run
without it, at the same mean.

## From a photo, with Material Lab
[Material Lab](https://github.com/theisegoria/material-lab-mac) derives a full PBR set from one photo. Neural Texture
Studio reads its `.pbrmaterial` bundles directly: each map's role comes from the bundle's manifest, and metalness comes
from its packed ORM. In Material Lab for Mac, choose **Material › Send to Neural Texture Studio** (⌥⌘E). On the command
line, one script runs the whole chain:

```sh
Scripts/photo-to-neural-texture.sh photo.jpg out/ --preset red-brick --bc
# out/photo.pbrmaterial  out/photo.ntex  out/photo.ntexbc  out/decoder/
```

## Using a model in an engine
Copy `ntex_decode.metal` and `ntex_decoder.h` into your engine (`neural-texture export-decoder`, or **Export Reference
Decoder…** in the app). Then:

1. Load the `.ntex` bytes into a buffer, unchanged.
2. Fill the `ntex_gpu_params` constant block with `ntex_parse` and `ntex_gpu_params_make` from the header.
3. Either call `ntexSample(file, params, uv, lod, out)` where a texture fetch would go, or run the `ntex_decode_mip`
   kernel once per mip on load and write the results to your runtime textures.

The outputs of each channel are listed in the file's channel table, in the map's stored domain. Colour is
sRGB-encoded, and normals are (n + 1) / 2 (expand, then normalize). A decode costs about 2.4k multiply-adds per
sample. The C decoder does the same arithmetic on the CPU, for tools and engines without Metal. The format is
specified in [NTEX_FORMAT.md](Sources/NeuralTextureKit/Resources/Decoder/NTEX_FORMAT.md).

## Method
- **Targets.** Each role is stored in its texture's own domain, so a decoded value can stand in for the texel the
  engine would have fetched. Mips are exact 2×2 box reductions. Normals aren't renormalized, so their length keeps the
  variance that specular anti-aliasing needs.
- **Model.** Each mip m has a fine latent grid A (size/2^m ÷ the A divisor per side) and a coarse grid B, with 8
  channels each. A texel's features are the bilinear (wrapping) A and B latents, m/16, and a sin/cos encoding of its
  position inside the A cell. Two SiLU hidden layers of width 32 (or 64) then a linear output layer decode every
  channel.
- **Training.** Each batch draws texels from a texel-count-balanced mip distribution, gathers their latents, runs the
  network forward and backward, and scatters gradients back to the touched latent cells. On the GPU every part is a
  Metal kernel or an MPSGraph in one command buffer per step; on the CPU it is Accelerate. Adam uses a cosine-decayed
  rate and updates latents lazily. Every 50 steps an adaptive balance scales each mip's draw probability and each
  channel's loss weight by (its error / the average)^0.5, clamped to [0.5, 3]. For the final 30% of steps
  the run is quantization-aware: 8-bit latents and half-precision weights, with straight-through gradients. That way
  the exported model decodes the way it trained.
- **Export.** Latents are stored as 8-bit codes with a per-grid, per-channel scale and offset. Weights are stored as
  float16 and biases as float32.

## Build from source
Open `Neural Texture Studio.xcodeproj` in Xcode 27 and run the **Neural Texture Studio** scheme. Debug and Release
builds sign to run locally, so you don't need a team. Without Xcode's IDE:

```sh
Scripts/make-app.sh                                         # SwiftPM build of the app and the CLI into ./build
swift test -c release -Xswiftc -enable-testing              # library tests (NTEX_SKIP_GPU=1 to skip the GPU ones)
Scripts/screenshots.sh                                      # the UI tour, screenshots into docs/images
Scripts/release.sh "Developer ID Application: NAME (TEAMID)" [--notary-profile PROFILE]   # signed DMG
```

The project is generated from `project.yml` with [XcodeGen](https://github.com/yonaskolb/XcodeGen). Run
`xcodegen generate` after you add files.

## Licence
Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Releases before 1 December 2026 were MIT.
