# CUDA/CUTLASS FP16 SwiGLU on a single SM120 GPU

The optional `cutlass_ffn` switch targets the H3 decoder with 2 or 4 spatial
tiles per batch. Its default is off. For batch 8 the existing Triton schedule
is competitive. For a one-off decode, building the extension may cost more
time than it saves. The encoder, spatial overlap, attention backend and
checkpoint stay unchanged. To add the separate native QKV and attention
kernels, see [FP16 attention](fp16_attention.md).

## Setup

Use the source tree on Linux with an SM120 GPU. Install a compatible CUDA
toolkit with nvcc, a C++ compiler, Ninja and CUTLASS headers. The tested
build used CUDA 13.0 and CUTLASS 4.5.0. Set these variables before starting
ComfyUI or the benchmark. The include directory must contain `cutlass/cutlass.h`.

```bash
export H3_CUTLASS_INCLUDE="$CUTLASS_ROOT/include"
export TORCH_CUDA_ARCH_LIST="12.0"
export MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM=1
export MINIMAX_H3_TORCH_SDPA_BACKEND=auto
```

Use `dtype=fp16`, `compile_decoder=true`, `decode_fusions=true` and
`cutlass_ffn=true` in the PyOpt loader. Disable `int8_decode`, `int8_encode`
and `fast_linear`. Keep `decoder_tile_size=256` and `compact_decode=false`
for the original grid. PyTorch builds and caches the extension at first use.
An explicit request fails on unsupported configurations or build errors.
Set the flag back to false to use Triton.

## Implementation

Both paths fuse the first FFN projection, bias and SwiGLU. The new CUDA
kernel uses CUTLASS tensor core MMA with 128 × 256 × 32 thread blocks, 64 × 64
warp tiles and three pipeline stages. The weight iterator pairs gate and up
columns as it reads the original 16384 × 2048 weight. Each lane can apply
SwiGLU in registers and store eight consecutive FP16 values at once. It
requires no extra packed weight copy. The output width is 8192. The second
linear layer remains unchanged.

The kernel accumulates in FP32, rounds the biased projection to FP16, then
computes the activation in FP32 before a final FP16 store. It expects
contiguous 16-byte aligned FP16 tensors on one GPU, a bias, and 1 to 262144
flattened input rows. The last block masks unused rows. The runtime uses
the current CUDA stream.

An early implementation showed different FP32 RGB bits when Inductor saw
two distinct custom operators. Maximum absolute differences were 0.00372
and 0.00509 at batches 4 and 8. With a fixed graph, replacing the FFN kernel
alone gave matching results. The shipped version selects the implementation
inside the existing PyTorch custom operator with a context scoped to each
runtime decode. This keeps the graph presented to Inductor the same and
avoids a separate round of autotuning for the other layers in the comparison.
Separate compiler runs, other inputs and other software stacks may still
give different results.

## Measurements on 2026-12-19

Base `17a6a6f`, [environment and input](quality_first.md). Each comparison ran
on one SM120 GPU (driver name NVIDIA Graphics Device, 73,415 MiB, driver
580.82.07). Concurrent jobs used different cards. Linux tlinux 5.4, Python
3.12.15, PyTorch 2.11.0+cu130, Triton 3.6.0, comfy-kitchen 0.2.39 installed.
ComfyUI SDK 0.37.0 offload checks ran separately.

The real seed-42 H3 latent had shape 1 × 24 × 72 × 42 × 42. Both independently
loaded runtimes used `fast_load=true`, FP32 normalization, FP16 channels-last
3D input, FP32 decoder norms, automatic SDPA and the original 4 × 4 grid.
Each 672 × 672 × 243 decode was measured using synchronized wall time.
Load, compilation, warmup, file I/O and comparisons are excluded. No encoder
timing enters these figures. The table shows median seconds and percentage
latency reduction relative to Triton within the same run.

| Tile batch | Run | Triton | CUTLASS | Reduction |
| ---: | --- | ---: | ---: | ---: |
| 2 | First | 11.472 | 11.163 | 2.69% |
| 2 | Repeat | 11.667 | 11.364 | 2.60% |
| 4 | First | 11.536 | 11.263 | 2.37% |
| 4 | Repeat | 11.308 | 10.985 | 2.86% |
| 8 | First | 11.042 | 11.010 | 0.29% |
| 8 | Repeat | 11.370 | 11.307 | 0.55% |

One warmup per backend followed by four calls per backend in PAAP / APPA
order (A Triton, P CUTLASS). The repeat used another GPU of the same type and
APPA / PAAP order. [Raw measurements](benchmarks/cutlass_ffn_2026-12-19.json).

All timed and warmup decodes matched the first Triton FP32 RGB tensor bit
for bit in each process. During the repeat the native operator ran 4032,
2016 and 1008 times per CUTLASS warmup respectively, and zero times for
Triton. The peak additional PyTorch allocation during warm decode was
1,981,613,568 bytes for both implementations at every tested batch size.
This excludes already resident tensors and cached allocator memory.

Loading the extension with an empty build cache took 7.65 seconds. A fresh
process with that cache took 0.13 seconds. These single measurements start
after importing PyTorch, include the extension loader and exclude Inductor.

Two 39-frame checks at batch 2 covered uneven final tile batches. A 512 × 512
H3 video encoded back to a latent and a synthetic 480 × 864 case each gave
bitwise-identical RGB. The ComfyUI batch 2 output also matched across CPU
offload and GPU reload. These checks cover the tested inputs and software
only. Compute Sanitizer memcheck reported zero errors for the CUDA kernel
on 1, 127, 128 and 129 input rows.

## Experiments left out

A separate INT8 FFN prototype with cached reordered weights lowered full
batch 4 decode time from 6.409 to 6.334 seconds. Its extra weight copy cost
1.125 GiB. The direct INT8 iterator did not beat the tuned Triton kernel.
Replacing the existing comfy-kitchen QKV, attention output and FFN down
projections individually also lost in isolated timing. INT8 remains unchanged.

## Reproduction

Set the model paths in the README and the environment above. Use a raw
unnormalized H3 tensor saved with `torch.save`. The benchmark holds both
models on one GPU, checks native calls during warmup, and stops on a
nonfinite reference or any difference in the FP32 output bits.

```bash
H3VAE_TEST_CUTLASS=1 python -m unittest discover -s tests -p 'test_cutlass_ffn.py'
python bench_cutlass_ffn.py --latent sample.pt --tile-batch 2 --output first.json
python bench_cutlass_ffn.py --latent sample.pt --tile-batch 2 --reverse --output repeat.json
```

Repeat for batches 4 and 8 with separate output filenames. The repository
contains the extension sources only. Supply your own model code, weights
and latent.
