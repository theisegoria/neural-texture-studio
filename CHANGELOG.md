# Changelog

## Unreleased
- **Steps per tile** is selectable in the app and with `--tile-steps 1|2|4` for training and batches.
  The default remains four. The CPU and GPU use the same seeded tile order. Existing projects retain
  their schedule and the texture file formats are unchanged. The opt-in [4K comparison](README.md#paged-training)
  measures quality and throughput against both the four-step and unpaged schedules.
- **Material Lab bundles with DirectX normals**: when a bundle's recipe has `normal_y_down`, the bent normal's
  green channel is now flipped on import together with the standard normal's (Material Lab writes both with
  the same sign). Before this the bent normal was read with green inverted.
- **Mip-pair grid sharing on the GPU and in a file**: `TrainingSettings.mipPairSharing` (CLI
  `--share-mip-pairs`, app: Share mip-pair grids) now trains on both backends. Shared models are stored
  exactly in `.ntexbc` 1.1, whose new mip-paired codec codes (2 = RGBA8, 3 = BC5) keep only the even mips'
  latent levels; 1.0 readers refuse those codes in the header, 1.1 readers read every 1.0 file, and
  unpaired exports still write 1.0. Swift, C and Metal decoders and `NTEXBC_FORMAT.md` are updated.
  `.ntex` stays 1.x (its readers accept any minor and ignore the flags, so a layout change there is a new
  major); writing a shared model to `.ntex` resamples its grids per mip. On WornPanels at 256² (CPU, 1,500 steps)
  sharing lifts the odd mips by 2.8 to 3.8 dB (36.5 dB at mips 1 and 3) at 22.0 instead of 27.3 latent
  bits per texel, and the paired BC5 `.ntexbc` is 11.4 instead of 14.1 bits per texel with odd mips at
  37.4 and 36.6 dB; even mips lose 0.3 to 0.9 dB. A shared model resampled into `.ntex` loses about
  6 dB on the odd mips, so `.ntexbc` is the file for shared models.
- **4K and 8K training in 24 GB**: the trainer no longer copies the material's mip chain (the targets are
  built by streaming 2x2 reductions, bit-identical) and draws latents straight into their storage. From
  4096² up the fine mips' targets are paged by 1024² tiles (double-buffered on the GPU) while the coarse
  mips stay resident; `TrainingSettings.tiling` / `--tile` overrides it. `TrainingMemoryPlan` estimates a
  run's resident memory before it starts, shown in the app's Training section and printed by the CLI: a
  4096² nine-role GPU run plans about 2.3 GB including the material (budget 3 GiB, tested), 8192² about
  8.1 GB (budget 10 GiB). CPU training below 4096² is byte-for-byte unchanged.
- **One GPU pipeline per batch**: `GPUTrainingContext` compiles the training library and pipelines once
  and pools the network graphs and unified-memory buffers, so a batch (app queue or `neural-texture batch`)
  reuses them material after material; the app releases the pool when its queue empties.

- **Metal `.ntexbc` decoder checked on the GPU**: the exact and sampled kernels match the Swift reference
  for RGBA8 and BC5, unpaired and mip-paired files (M5). The first run failed on BC5 because the texture
  unit interpolates palettes with 6-bit weights (up to 1.71/255 from the exact fractions); the shader was
  right. `BC5Codec.Interpolation`, a device probe and `BlockLatentModel.decodingBC5(with:)` model that rule,
  `NTEXBC_FORMAT.md` documents it, and on the test material it changes decoded quality by under 0.1 dB.
- **Paged training keeps up better**: the tile changes every 4 steps, not every 16. On the 64² fixture
  with 16 tiles (800 steps) that is 32.9 dB against 29.4 dB; unpaged reaches 36.3 dB. A full 4096² run has
  not been timed with the new schedule.

## 1.2.0 — prepared 7 December 2026 (not yet released or notarized)
- **Block-compressed latent export (`.ntexbc` 1.0)**: a new, separately versioned container (the `.ntex` 1.x
  format is unchanged). The latents become ordinary mipmapped textures, BC5 (8 bits per texel) or RGBA8 for an
  engine's own BC7/ASTC encoder, sampled by the texture unit and decoded inline by a one-hidden-layer network
  fitted to the compressed latents. Reference decoders in Swift, C (`ntexbc_decoder.h`) and Metal
  (`ntexbc_decode.metal`, exact and hardware-sampled paths), with `NTEXBC_FORMAT.md`. On the WornPanels sample at
  256² a BC5 file is about half the size of the `.ntex` (14.1 against 27.3 bits per texel) at similar PSNR.
  CLI: `train --bc-latents bc5|rgba8`, `export-bc`, and `inspect` reads `.ntexbc`; app: Export Block-Compressed
  Latents (Shift-Command-E). The Metal decoder's GPU parity test was first run on 13 December (see Unreleased).
- **Faster CPU training, still bit-exact**: the scatter bucketing is a parallel counting sort and the
  network's element-wise passes run in parallel with their serial arithmetic order, about 1.5x on a base M5
  (same model bytes for the same seed).
- **Mip-pair grid sharing (prototype, opt-in)**: `TrainingSettings.mipPairSharing` on the CPU backend. Odd mips
  gain 2.6 to 3.8 dB and the latents shrink 20% on WornPanels, but `.ntex` 1.x cannot store shared grids yet.
- **Interface sounds**: cues for import, training started and finished, a finished queue (once per batch),
  exports and errors, with a Sounds settings tab; they follow the system's interface-sound setting.
- **Settings in tabs** (General, Sounds, Compute), a glassy-teal accent, design tokens, and a default window
  that fits a 1440 x 900 screen.
- **Fixes**: a packed map that name detection missed can be split directly (its scalar role moves to R),
  and grey scalar maps no longer show the packed toggle; the size budget reads MiB; the lit preview's
  opacity path is tested.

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
