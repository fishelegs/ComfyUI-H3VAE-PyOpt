# H3 VAE performance across releases

[English README](../README.md) · [中文说明](../README.zh-CN.md) · [Raw timings and output deltas](benchmarks/versions_2026-12-20.json)

## One workload, three versions

On 2026-12-20 we ran the same 672 × 672, 243-frame workload on the code from
[v0.1.0](https://github.com/fishelegs/ComfyUI-H3VAE-PyOpt/tree/v0.1.0),
[v0.2.0](https://github.com/fishelegs/ComfyUI-H3VAE-PyOpt/tree/v0.2.0)
and the [v0.2.1 runtime](https://github.com/fishelegs/ComfyUI-H3VAE-PyOpt/tree/83bc7561878cf54e368c4384a545301bfb76c892).
Only documentation, examples, publication tooling, benchmark utilities, tests
and version metadata changed after that runtime revision.

The largest gains require enabling specific modes. FP16 defaults remained
close across versions. The plain INT8 decoder also measured nearly the same
on v0.2.0 and v0.2.1. Fusions expand the number of quantized linear layers
from 72 to 144, so turning them on can change RGB.

| Version | Profile | Encoder median | Decoder median | Decode tile batch |
| --- | --- | ---: | ---: | ---: |
| v0.1.0 | FP16 | 5.026 s | 11.374 s | 2 |
| v0.2.0 | FP16 | 5.000 s | 11.475 s | 2 |
| v0.2.1 | FP16 | 4.977 s | 11.490 s | 2 |
| v0.2.1 | Fused FP16 + native FFN | — | 11.126 s | 2 |
| v0.2.0 | INT8 | 4.656 s | 8.308 s | 4 |
| v0.2.1 | INT8 | 3.421 s | 8.323 s | 4 |
| v0.2.1 | Fused INT8 | — | 6.501 s | 4 |
| v0.2.1 | Fused INT8 + native kernels | — | 6.170 s | 4 |

Encode and decode are separate tests. Adding values from a row does not
give a measured round trip. Each INT8 stage enabled only its own INT8 switch.
Fused decode requires an FP16 encoder. All runs kept the original overlap.
See [compact decode](compact_decode.md) and [distributed decode](distributed_decode.md)
for separate experiments with different tile counts or GPU counts.

## How to read the numbers

- Each stage and precision used one fixed physical SM120 GPU across versions.
  Four independent sequences ran on four cards, one card per process. The
  driver reported NVIDIA Graphics Device, 73,415 MiB each, driver 580.82.07.
  Each sequence ran in version order, using fresh processes. This captures
  version and configuration differences together. GPU clocks, library changes
  and compilation choices may affect small differences.
- The environment was Linux tlinux 5.4, Python 3.12.15, PyTorch 2.11.0+cu130,
  CUDA 13.0, Triton 3.6.0 and CUTLASS 4.5.0 for native builds. INT8 runs used
  environments with comfy-kitchen 0.2.34 on v0.2.0 and 0.2.39 on v0.2.1.
  The INT8 encoder itself uses Triton. ComfyUI was outside the timed path.
- We used the same H3 FP16 weights and FL2VA code, automatic SDPA, FP32 decoder
  norms, cuDNN benchmarking with limit 5, and compilation for the measured stage.
  Encode used tile 672 and staged batch 4. Decode used tile 256, a 4 × 4
  spatial grid and the batch sizes above.
- Input to decode was one seed-42 raw H3 latent, shape 1 × 24 × 72 × 42 × 42.
  Normalization was in FP32 before conversion to FP16 channels-last 3D.
  Every encode received a single saved reference decode of that latent,
  converted from RGB in [0,1] to FP16 in [-1,1].
- Each process ran two warmups followed by three synchronized wall-clock
  measurements of the complete VAE stage. Loading, initial compilation,
  file I/O and comparisons are excluded. Peak PyTorch allocations in the
  JSON include the model, input and retained reference output. They are
  not minimum VRAM requirements.
- The [alternating native INT8 comparison](int8_attention.md) answers a
  different question. It measures the effect of changing kernels within
  one precision profile. Its 6.100 s and 6.179 s medians came from two
  independent four-sample comparisons. This page uses the single three-sample
  rerun throughout.

## Output differences

All 39 timed outputs were finite and bitwise equal to their own second
warmup. Cross-version comparisons below use the v0.2.0 output for the
same stage and precision. Decoder PSNR uses a unit peak over all RGB
elements. It measures agreement with another decoder. For reconstruction
against source videos see [the separate quality study](decode_fusions.md#quality-and-integration).

| Candidate | Reference | Mean absolute difference | Maximum absolute difference | PSNR |
| --- | --- | ---: | ---: | ---: |
| v0.1.0 and v0.2.1 default decode | FP16 decode | 0 | 0 | Exact |
| v0.2.1 native FP16 decode | FP16 decode | 0.000040 | 0.003500 | 80.12 dB |
| v0.2.1 plain INT8 decode | INT8 decode | 0.001453 | 0.209097 | 51.14 dB |
| v0.2.1 fused INT8, with or without native kernels | INT8 decode | 0.001828 | 0.376793 | 49.12 dB |
| v0.2.1 FP16 encode | FP16 encode | 4.37e-9 | 0.001160 | — |
| v0.2.1 INT8 encode | INT8 encode | 0.000133 | 0.020370 | — |

The two v0.2.1 fused INT8 decoders returned identical RGB bits on this
input. Relative L2 error for the v0.2.1 INT8 encoder versus v0.2.0 was
0.0357%. Small average differences can coexist with larger local changes.
The sample is a regression input and cannot establish quality on other media.

## Reproduction

Set the model paths as described in the [quick start](../README.md#quick-start).
For native modes also follow the [build instructions](cutlass_ffn.md#setup).
Use a separate checkout for each tagged version. Run the current benchmark
script in a fresh process for each row with one GPU visible, using an environment
compatible with that checkout. Keep model code, weights and input tensors fixed.

Save the raw latent and the reference RGB separately with `torch.save`.
Use BCTHW layout, with RGB shape 1 × 3 × 243 × 672 × 672 and values in
[0,1]. The sample and weights are not distributed. Substitute your own
inputs to repeat the procedure.

```bash
export CUDA_VISIBLE_DEVICES=0
export MINIMAX_H3_TORCH_SDPA_BACKEND=auto
export MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM=1
export OMP_NUM_THREADS=4
export TORCHINDUCTOR_COMPILE_THREADS=6
python docs/benchmarks/bench_release.py --checkout . --version v0.2.1 \
  --stage decode --profile native-int8 --input latent.pt --output decode.json
python docs/benchmarks/bench_release.py --checkout . --version v0.2.1 \
  --stage encode --profile int8 --input reference_rgb.pt --output encode.json
```

For older releases set `--checkout` to the corresponding directory and
change the version label. Both stages support `fp16` and, from v0.2.0,
`int8`. The additional v0.2.1 decode profiles are `fusion-int8`,
`native-int8` and `native-fp16`. Add `--save-tensor output.pt` to compare
outputs locally. Use `python scripts/render_release_chart.py --check` to
verify the README charts against the recorded data without a GPU.
