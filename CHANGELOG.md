# Changelog

All notable changes to this project will be documented in this file.

The format is inspired by Keep a Changelog, and this project uses Semantic
Versioning for release tags.

## Unreleased

## 0.2.1 - 2026-12-20

### Highlights

- Keep the default FP16 loader and original tile overlap. Existing workflows
  can keep their standard ComfyUI VAE Encode and VAE Decode nodes.
- Add optional FP16 and INT8 decoder fusions, an optimized INT8 encoder and
  SM120 CUDA/CUTLASS kernels for SwiGLU, QKV, RMSNorm, RoPE and attention.
- In a paired 672 × 672, 243-frame SM120 test, the native INT8 decoder took
  6.189 s versus 6.547 s for fused INT8 on the same GPU (5.48% less time).
  Both kept the original 4 × 4 grid and produced identical RGB on this test.
- [Compare three versions on the same input](https://github.com/fishelegs/ComfyUI-H3VAE-PyOpt/blob/v0.2.1/docs/version_benchmarks.md)
  with separate FP16, INT8, encode and decode results.

### Other changes

- Support comfy-kitchen 0.2.39 for INT8 decoding and retain 0.2.34 support.
- Add optional fast loading for compatible CUDA safetensors checkpoints.
  Invalid fast-load configurations now fail before importing Triton.
- Add a standalone multi-GPU decoder using torchrun. The ordinary ComfyUI
  loader still runs on one GPU.
- Add optional compact decoding for 256-pixel tiles. Smaller overlap can
  reduce tile count, but changes the RGB output and may affect seams.

### Compatibility and quality

- INT8 remains lossy relative to FP16. Encoder INT8 and fused decoding
  require separate configurations. Keep both off for the default path.
- Native kernels require a compatible compiler and external CUTLASS headers.
  The INT8 native path was tested on Linux SM120 with PyTorch 2.11.0,
  CUDA 13.0, Triton 3.6.0 and CUTLASS 4.5.0. Other systems may differ.
- [Setup, examples and benchmark data](https://github.com/fishelegs/ComfyUI-H3VAE-PyOpt/tree/v0.2.1)
  include the tested profiles. Model code and weights are supplied separately.

## 0.2.0 - 2026-09-22

### Added

- Independent opt-in experimental INT8 encoder and decoder modes: eight
  encoder convolutions and 72 decoder FFN linears use real INT8 arithmetic.
  Other operations and default behavior retain their existing precision.
- Four-way timing and video reconstruction-quality validation, including
  per-frame PSNR and explicit encoder/decoder trade-offs. The measured INT8
  encoder is slower; decoder acceleration does not imply encoder speedup.

### Changed

- Documented the validated FP16 floating-point path as the recommended default
  and the decoder-only INT8 mode as the practical experimental speed option,
  including focused performance and 992-frame PSNR tables.

### Fixed

- Default decoder SDPA selection to `auto`, allowing PyTorch to use Flash SDPA
  when supported and fall back to another available backend instead of raising
  `No available kernel` on unsupported Windows/GPU/input configurations.

## 0.1.0 - 2026-09-18

### Added

- ComfyUI `H3VAEPyOptLoader` integration for MiniMax H3 video VAE workflows.
- PyTorch/Triton decoder and encoder optimizations, including fused GPU kernels,
  `torch.compile`, tile batching, and staged encoder batching.
- Reproducible benchmark scripts for PyOpt, stock ComfyUI, and TensorRT
  comparison paths.
- Example ComfyUI prompt JSON and benchmark documentation.
- CPU-side regression tests for benchmark helpers and runtime tiling behavior.
- Explicit package version metadata.
- MIT licensing for repository-authored source code and third-party licensing
  boundary documentation.

### Notes

- MiniMax H3 / FL2VA model code and model weights are not included in this
  repository and remain subject to their own licenses.
- Current performance measurements are hardware-, software-, tile-, and
  workload-specific and should not be treated as universal guarantees.
- The experimental `fast_linear` path is optional and may change numerical
  results.
