# Changelog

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
