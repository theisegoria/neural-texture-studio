# Changelog

## 1.1.0 — 2026-10-28
- **GPU-resident training**: gather, network, latent scatter and both Adam updates run in one command buffer per
  step, queued back to back. 19.4M texels/s on a base M5, 6.7× the 1.0 GPU path.
- **Adaptive balance**: mip draw probabilities and channel loss weights follow each one's error (exponent 0.5),
  lifting hard channels and coarse mips (cavity +2.5 dB on the demo, mean unchanged). `--balance` to tune.
- **Quality+ preset** (2/4, width 64): +1.6 dB mean for 4% more bytes. `--preset` on the CLI.
- **Channel emphasis**: per-channel loss weights in the app (`--weight role=value` in the CLI).
- **SIMD-group Metal decoder** (`ntex_decode_simd.metal`): 32 texels per SIMD group through matmul2d; the app uses it.
- **Packed maps and opacity**: ORM, ARM, RMA, MRA, MetallicSmoothness and Mask Map split per channel; base-colour
  alpha becomes the new opacity role (format 1.1).
- **Size-target mode**: fit a byte budget (`--max-bytes`) or search for a quality floor (`--min-psnr`).
- **Lit 3D preview**: source and neural side by side on a sphere, cube or tiled plane under three lighting presets.
- **Library reports**: HTML and CSV with per-material verdicts, from the app or `batch --report-html/--report-csv`.
- **Projects**: `.ntexproject` save and open, recents, and the last session restored at launch.
- **Per-channel charts**: PSNR per channel while training, kept per material.
- **Engine samples**: Unity, Godot and Unreal importers and runtime decoders under `Integrations/` (checked against
  test vectors on the CPU; not yet run inside the engines).

## 1.0.0 — 2026-10-28
First public release.

- **Neural Texture Studio.app**: a Liquid Glass app with a welcome screen, a material import sheet with
  role detection, a material queue with batch training, a zoomable viewer (side by side, wipe, difference, source,
  neural) with a texel inspector, live loss and PSNR charts, per-channel and per-mip quality, and a size and quality
  comparison against BC and ASTC 4x4.
- **Training**: multi-resolution latent grids and a shared MLP decoder for up to nine PBR channels, on the GPU with
  MPSGraph or on the CPU with Accelerate (bit-exact for a fixed seed), with a quantization-aware final phase and
  Quality, Balanced and Compact latent densities.
- **The .ntex container**: an open, documented format, with a drop-in Metal decoder and a single-file C decoder.
- **CLI**: `demo`, `scan`, `train`, `batch`, `inspect`, `decode` and `export-decoder`.
