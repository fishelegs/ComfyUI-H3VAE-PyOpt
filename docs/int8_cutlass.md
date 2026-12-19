# SM120 INT8 attention and FFN pipeline

The [native attention and FFN tail update](int8_attention.md) covers the
current implementation and measurements. The initial results below document
the earlier build at `9c91d4b`.

## How to run it

This is a decoder-only experiment for the H3 36-block video VAE on Linux.
It preserves the original tile overlap. INT8 still has the quality trade-off
described in [experimental INT8](experimental_int8.md). The default is off.

1. Use PyTorch 2.11.0 with CUDA 13.0, Triton 3.6.0, comfy-kitchen 0.2.39 and
   an SM120 GPU. Follow the [native build instructions](cutlass_ffn.md#setup)
   for Ninja, nvcc, a C++ compiler, CUTLASS 4.5.0 and `H3_CUTLASS_INCLUDE`.
   The include directory must contain `cutlass/cutlass.h`.
2. In the PyOpt loader set `dtype=fp16`, `decoder_tile_size=256`,
   `tile_batch=4`, `compile_decoder=true`, `int8_decode=true`,
   `decode_fusions=true`, `cutlass_int8=true`. Keep `cutlass_ffn`, `fast_linear`,
   `compact_decode` and `int8_encode` off. Use automatic SDPA and FP32 norms.
3. Keep the compiler cache between sessions. The native extension builds
   when the runtime is constructed. Inductor compiles the decoder separately
   at first inference. Turn off `cutlass_int8` for the preceding fused INT8 path.

The selection happens before graph compilation. The native path handles
four tiles of 7 × 16 × 16 latent positions. Other shapes, including partial
batches, use the existing compiled INT8 decoder. Both graphs share one set
of model weights. A video with only short batches will get no acceleration.
Explicit unsupported hardware, loader settings and build errors fail early.

## What changed

- Keep the first transformer block and final normalization in the original
  compiled graph. Present the next 35 blocks as one custom operator. This
  avoids an expensive recursive traversal of the intermediate representation
  in the tested Inductor version.
- For each of those blocks use a CUTLASS INT8 GEMM with INT32 accumulation,
  FP32 scales and FP16 projection rounding. The weight iterator reads
  interleaved QKV directly. Each warp processes a 64-wide head. The epilogue
  reproduces the original four-value local sums and reduction order, applies
  Q/K RMS normalization and rotates 48 channels in registers. V only needs
  dequantization. No new weight copy or checkpoint conversion is required.
- Use specialized CUDA attention for full four-tile batches. Combine
  FP16 `nan_to_num(0)` and row quantization in a Triton kernel. Preserve the FP16 denominator and quotient rounding and use
  one FP32 reciprocal per row.
- Split the FFN's 7188 rows into 3712 and 3476. Finish the up projection,
  SwiGLU, INT8 quantization and down projection for one section at a time.
  Reuse the activation and quantization buffers, then write the second GEMM
  directly to its final output slice. The original INT8 weights, activation
  scale format and FFN projection kernels remain in use.

## Initial measurements on 2026-12-19

These measurements used PyTorch SDPA inside the native path. Check out
`9c91d4b` to reproduce them with the commands below.

Compared with the fused INT8 path from `507694d`. Both independently loaded
runtimes used the settings above and `fast_load=true`. The workload was the
same real seed-42 H3 latent with shape 1 × 24 × 72 × 42 × 42, normalized
in FP32 and supplied in FP16 channels-last 3D format. Output was 243 frames
at 672 × 672 with the original 4 × 4 spatial grid. One SM120 GPU per comparison
(driver label NVIDIA Graphics Device, 73,415 MiB, driver 580.82.07), Linux
tlinux 5.4, Python 3.12.15 and the software versions above. Concurrent jobs
used separate cards. ComfyUI SDK 0.37.0 was checked separately.

One warmup per backend, then four synchronized wall-time observations per
backend. The table reports the median for the entire VAE decode. It excludes
loading, compilation, file I/O and quality checks. The repeat used a different
card with reversed timing order. A denotes the original fused INT8 decoder
and P the candidate. The encoder and generation model were outside the timer.

| Order | Standard INT8 (s) | Native (s) | Latency reduction |
| --- | ---: | ---: | ---: |
| PAAPAPPA | 6.447 | 6.236 | 3.26% |
| APPAPAAP | 6.554 | 6.334 | 3.35% |

[Raw data](benchmarks/int8_cutlass_2026-12-19.json). The 6-second target
remains open. Both modes allocated an additional peak of 1,981,613,568 bytes
above the resident tensors during timed calls. Building the extension took
7.83 s with an empty cache and loading it in another process took 0.13 s.
Those single observations exclude PyTorch import and Inductor compilation.

## Correctness and limitations

The two warmup checks counted zero native QKV launches for each baseline
and 1960 for each candidate. The benchmark rejects any difference in FP32
RGB bits. Each accepted frame matched its INT8 reference exactly. The same
checks passed on 39-frame 512 × 512 video re-encoded with the H3 encoder and
on a synthetic 480 × 864 latent decode. Seven more synthetic cases cover
22, 39 and 124 frames, with resolutions from 256 × 256 through 672 × 672.
ComfyUI produced identical RGB across CPU offload and GPU reload. Compute
Sanitizer memcheck reported zero errors on the native QKV check. These
checks are specific to the inputs and environment tested.

In an early version the new container also compiled the partial batches.
Three cases with two tiles left over differed by up to 0.000895 in RGB.
Dispatching the original graph for partial batches fixed those cases.
Moving the middle layers outside compilation also changed RGB. We excluded
that version and all measurements where the operator count was uncertain.

A CUDA Graph replay experiment saved about 0.02 s per decode. A separate
experiment caching a second copy of reordered INT8 FFN weights cost an
extra 1.125 GiB. Neither is part of this implementation.

## Reproduction

Supply the model paths from the README, the native build environment above,
and a raw unnormalized H3 tensor saved with `torch.save`. The comparison
keeps two independent models and a reference output resident on one GPU.

```bash
H3VAE_TEST_CUTLASS=1 python -m unittest discover -s tests -p 'test_int8_cutlass.py'
python bench_cutlass_ffn.py --int8 --tile-batch 4 --latent sample.pt --output run.json
python bench_cutlass_ffn.py --int8 --tile-batch 4 --latent sample.pt --reverse --output repeat.json
```
