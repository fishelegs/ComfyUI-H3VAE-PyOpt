# Compact single-GPU H3 decode

In the PyOpt loader, enable `compact_decode`, keep `decoder_tile_size=256`
and select `tile_batch=3` for 672 × 672. The switch defaults to false. It
works independently of INT8. See the [INT8 API example](../examples/minimal_h3vae_pyopt_int8_compact_prompt.json).
Replace its placeholder paths. The example uses an empty latent to exercise
the node. Use your own generated latent to check visual quality.

The stock H3 minimum overlap of 64 pixels requires four 256-pixel tiles per
axis for 672 pixels. Three would cover at most 640. Reducing the minimum to
48 allows three tiles starting at 0, 208 and 416. This reduces decoder work
from 224 to 126 spatial tiles over 14 clips. The tile size, position encoding
implementation and overlap blending formula stay unchanged.

**RGB changes.** Moving tile boundaries changes available context. Check seams,
motion and fine detail before using this for final output. Disable the switch
to restore the model's original overlap. No encoder settings change. Dimensions
that already fit the same grid may see no benefit. For example, 768 × 1344
still uses 4 × 7 tiles. Changing batch size alone can change rounding and
trigger recompilation.

## Single-GPU measurements, 2026-12-19

One real seed-42 H3 latent [1,24,72,42,42] decoded to 243 frames at 672 × 672.
PyOpt 0.2.0 on base `64ae195` with this change. Linux tlinux 5.4, NVIDIA
Graphics Device SM120 (73,415 MiB), driver 580.82.07, Python 3.12.15,
PyTorch 2.11.0+cu130, CUDA 13.0, Triton 3.6.0 and comfy-kitchen 0.2.39.
Each comparison used one GPU with both runtime instances resident. Other
experiments ran on separate GPUs. FP16 channels_last_3d latent, automatic
SDPA, FP32 decoder normalization, compiled decoder, FP32 RGB.

| Mode | Standard batch 4 | Compact batch 3 | Speedup | RGB PSNR | Worst frame | RGB MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Fused INT8](benchmarks/compact_int8_2026-12-19.json) | 6.556 s | 3.731 s | 1.76× | 37.45 dB | 33.66 dB | 0.00601 |
| [FP16](benchmarks/compact_fp16_2026-12-19.json) | 11.838 s | 7.024 s | 1.69× | 37.88 dB | 33.99 dB | 0.00543 |

Medians of six paired trials after one warmup per configuration. The order
alternated. Synchronized wall times cover the full VAE decode, excluding
weight loading, compilation, I/O and comparisons. The baseline uses batch
4 for both profiles. The loader default remains batch 2. Each timed output
matched its own configuration's warmup. Peak extra bytes in the raw files
measure PyTorch allocations above the resident models and retained references.

PSNR and mean absolute error compare compact to standard in the same precision
on [0,1] RGB. These are differences from the reference decoder, not errors
against ground truth. Individual differences can be large. In the INT8 run
the maximum channel difference was 0.704. The mean absolute change in
consecutive-frame RGB differences was 0.00588. One input cannot establish
quality on other content. A separate ComfyUI SDK 0.37.0 loader check with
the compact INT8 profile returned identical RGB before and after CPU offload
and CUDA reload.

## Reproduce

Configure model code and weights per the [README](../README.md).
Supply a tensor saved with torch.save. Omit `--denormalized` for normalized
ComfyUI latents. The benchmark holds two models and two reference outputs.

```bash
export MINIMAX_H3_TORCH_SDPA_BACKEND=auto
export MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM=1
CUDA_VISIBLE_DEVICES=0 python bench_compact_decode.py --latent sample.pt \
  --denormalized --runs 6 --int8-decode --decode-fusions --output int8.json
CUDA_VISIBLE_DEVICES=0 python bench_compact_decode.py --latent sample.pt \
  --denormalized --runs 6 --output fp16.json
```
