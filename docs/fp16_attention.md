# Native FP16 attention on one SM120 GPU

For repeated H3 video decoding, start with `tile_batch=8` and enable
`decode_fusions`, `cutlass_ffn` and `fp16_attention` in the PyOpt loader.
Keep FP16, `compile_decoder=true`, `decoder_tile_size=256`
and `compact_decode=false`. Turn off `fast_linear` and both INT8 options.
Batch 4 also works. The Python runtime uses its default `qk_rows=8`. This experiment defaults to off. It can be used with
[fast FP16 encoding](fast_fp16_encode.md).

Use [the native build setup](cutlass_ffn.md#setup) with PyTorch 2.11.0,
CUDA 13.0, auto SDPA and FP32 decoder normalization. The first opt-in load
compiles a separate CUDA extension. A new graph or shape also incurs
Inductor compilation and tuning costs. For infrequent use these can outweigh
the savings. Turn off `fp16_attention` to restore the existing SDPA path.

## What the switch saves

The QKV projection accumulates FP16 products in FP32. Each 128 × 256 output
tile covers four 64-channel heads within a Q, K or V plane. The kernel
adds bias, rounds to FP16 and applies Q/K RMS normalization and rotary
embeddings before writing packed QKV. This avoids reading back the
intermediate projection. It uses the original weights without conversion.

The next kernel computes unmasked attention in reverse 128-key blocks.
It handles the final five tokens separately and performs H3's
`nan_to_num(0)` on the rounded output as it writes it. Only groups of
4 or 8 tiles with 1797 tokens use these kernels. Other batch sizes,
sequence lengths and masked calls retain H3's existing attention path.
Spatial and temporal tiling stay unchanged.

## End-to-end decode measurements

### Switching from the default FP16 decoder

These two additional runs compare the default FP16 decoder at batch 2
with the recommended settings at batch 8. The combined savings include
batching, existing FFN fusions and this change. Both loaders use
`fast_load=true` and `compile_encoder=false`. Each runtime warms up once,
then runs four times in the order given in the raw data.

| Run | Default FP16 | Recommended FP16 | Time saved | RGB PSNR |
| --- | ---: | ---: | ---: | ---: |
| First | 11.580 s | 10.736 s | 7.29% | 79.73 dB |
| Repeat | 11.697 s | 10.827 s | 7.44% | 79.74 dB |

The maximum absolute RGB differences were 0.00613 and 0.00525 on a
unit scale. No changes to spatial overlap or quantization were used.

### Isolating the new kernels

Both sides have CUTLASS FFN enabled. Only the new switch changes within
a row. Each row uses one GPU and its own baseline. A repeat uses a
different card and reverses the timed order. Times are medians in seconds.

| Tile batch | Run | Existing SDPA | Native QKV + attention | Time saved | RGB PSNR |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4 | First | 11.302 | 11.123 | 1.58% | 80.25 dB |
| 4 | Repeat | 11.201 | 11.011 | 1.70% | 80.13 dB |
| 8 | First | 10.930 | 10.671 | 2.37% | 80.14 dB |
| 8 | Repeat | 11.024 | 10.765 | 2.35% | 80.14 dB |

Additional peak PyTorch allocation during warm decode was 1,981,613,568
bytes on each side. This excludes resident models, inputs, references
and cached memory. It cannot be used as the minimum GPU memory requirement.

### Why RGB differs

The fixed-batch table compares separately compiled runtimes. On the seed-42 sample,
unit-range RGB mean absolute error was at most 0.000041 and maximum
absolute error was 0.005524. These errors compare two reconstructions
of the same latent. They do not measure fidelity to an original video.
Inductor can tune reductions differently when the graph changes. During
development, one trace already differed at the input to the first QKV
projection.

A separate untimed check held the candidate graph fixed and substituted
PyTorch Linear, the existing Triton Q/K kernel and PyTorch SDPA for the
two native operators. The complete FP32 RGB tensors matched bit for bit
in all four runs. Each substitution ran 2016 times at batch 4 or 1008
times at batch 8. This is a test on one workload. Other inputs or toolchains
can produce different results.

### Additional checks

The Comfy SDK 0.37.0 loader produced identical 243-frame RGB before
and after CPU offload and GPU reload. A 512 × 512 × 39 crop used nine
spatial tiles with `tile_batch=8`. Each temporal clip used a full group
and one remaining tile. Only the full groups ran the native projection,
72 calls in total. Output was finite and repeatable. Compute Sanitizer
memcheck reported zero errors for the projection and attention tests
at batches 4 and 8.

## Reproduce

Use the original model and a raw unnormalized H3 latent saved with
`torch.save`. The [raw measurements](benchmarks/fp16_attention_2026-12-20.json)
include the timed order and quality checks. A denotes the reference and
P the native kernels. Each runtime gets one warmup followed by four
timed calls per runtime in PAAP / APPA order or its reverse. Timing uses
synchronized wall time and excludes model loading, warmup, encoding,
file I/O and output comparisons.

```bash
export MINIMAX_H3_TORCH_SDPA_BACKEND=auto
export MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM=1
H3VAE_TEST_CUTLASS=1 python -m unittest discover -s tests -p 'test_cutlass_ffn.py'
python bench_cutlass_ffn.py --latent sample.pt --fp16-attention --tile-batch 8 --output first.json
python bench_cutlass_ffn.py --latent sample.pt --fp16-attention --tile-batch 8 --reverse --output repeat.json
```

Measured on 2026-12-20 with this change on top of `6e92796`. Each job used
one SM120 GPU (NVIDIA Graphics Device, 73,415 MiB, driver 580.82.07).
Other jobs ran independently on separate GPUs. Linux 5.4, Python 3.12.15,
PyTorch 2.11.0+cu130, cuDNN 9.19.0, Triton 3.6.0 and CUTLASS 4.5.0.
The standalone runtime used `fast_load=true` and a channels-last 3D
FP16 latent of shape 1 × 24 × 72 × 42 × 42, normalized in FP32. The
output was 672 × 672 × 243 with the original 4 × 4 spatial grid.
ComfyUI and comfy-kitchen were outside the timed FP16 path.
