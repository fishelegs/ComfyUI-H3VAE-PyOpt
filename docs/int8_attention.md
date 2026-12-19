# SM120 attention and FFN tail scheduling for H3 INT8

This update applies to the existing opt-in [CUTLASS INT8 decoder](int8_cutlass.md).
It uses the same setup and original overlap. The default FP16 decoder, encoder,
partial tile batches, model format and dependencies are unchanged. INT8 has
the [existing quality trade-off](experimental_int8.md) against FP16.

## What changed

- The first transformer block remains in the compiled graph. In the other 35
  blocks a CUDA kernel reads contiguous FP16 QKV with shape 3 × 4 × 1797 × 32 × 64.
  It uses FP16 tensor cores, FP32 accumulators and an online softmax. Each
  sequence has fourteen 128-token groups and a five-token tail. The kernel
  processes the last five keys first, masks padding and then traverses the
  full groups in reverse. One warp computes the five remaining queries
  while all four warps load the keys and values.
- Q stays in shared memory. Asynchronous copies alternate between K and V
  during the two matrix multiplications. Adjacent blocks read adjacent heads.
  Starting with the last batch improves reuse of recent projection writes.
- Score scaling uses separate rounded products. The rescaled running sum
  and the next group's first probability use a fused multiply-add. Separating
  that operation changed 267 FP16 values in a seed-47 test. That prototype
  was excluded. These details target the tested PyTorch flash backend.
- FFN-up still uses the original INT8 weights and quantizer. A three-stage
  Triton pipeline handles 3712 then 3456 full rows with 128-row tiles.
  A 32-row tile handles the final 20 rows. Down projection and per-row
  quantization still operate on two chunks of 3712 and 3476 rows.

## Single-GPU measurements on 2026-12-19

One SM120 GPU per comparison, driver label NVIDIA Graphics Device, 73,415 MiB,
driver 580.82.07, Linux tlinux 5.4, Python 3.12.15, PyTorch 2.11.0+cu130,
Triton 3.6.0, CUTLASS 4.5.0 and comfy-kitchen 0.2.39. The second comparison
used a different card and reversed the timing order. Concurrent jobs used
separate GPUs. The ComfyUI SDK 0.37.0 smoke test was separate.

The input was the same seed-42 H3 latent of shape 1 × 24 × 72 × 42 × 42,
normalized in FP32 then converted to FP16 channels-last 3D. Output was 243
frames of 672 × 672 RGB. Both paths used 256-pixel tiles, the original 4 × 4
grid, four tiles per batch, FP32 norms, automatic SDPA, fast loading and
INT8 decode fusions. Each path had one warmup and four timed runs. The table
shows median synchronized wall time for the entire VAE decode. Loading,
compilation, file I/O and output checks are excluded. Encoding was untimed.

The benchmark uses one loaded model. A restores the PyTorch SDPA call and
the four-stage, 128-row FFN-up launches from `9c91d4b`. P uses the current
implementation. The two paths called SDPA or native attention 1960 times per
decode. A also exercised the legacy FFN schedule 3920 times.

| Order | A in seconds | P in seconds | Time saved |
| --- | ---: | ---: | ---: |
| PAAPAPPA | 6.225 | 6.100 | 2.01% |
| APPAPAAP | 6.319 | 6.179 | 2.22% |

Neither median met the six-second target. Peak additional PyTorch allocation
was 1,981,613,568 bytes for both paths. This excludes the already resident
weights, latent and reference output. The [raw observations](benchmarks/int8_attention_2026-12-19.json)
also include a separate comparison against the standard fused INT8 decoder.

A separate two-model run with the same workload compared standard fused
INT8 with the complete native path. Median time went from 6.547 to
6.189 seconds, a 5.48% reduction. This includes the earlier QKV
and FFN pipeline work.

In a separate Nsight Systems 2025.3.2 capture the four largest groups
accounted for 38.0% (FFN-up and SwiGLU), 22.2% (INT8 GEMMs with
dequantization), 18.0% (native attention) and 14.1% (QKV with RoPE) of
summed GPU kernel time. The native attention kernel ran 1960 times.
A final check of 15 FFN chunk sizes retained the existing 3712-row split.
The additional activation lookup table and more aggressive loop unrolling
were slower in screening tests and were dropped.

## Correctness and scope

The benchmark checks all FP32 output bits against its first warmup.
The paired decodes, seven synthetic cases, a 39-frame H3 video re-encoded
at 512 × 512 and a 39-frame mixed-batch case at 480 × 864 all matched
their respective INT8 references. The original ComfyUI output digest
was reproduced, and CPU offload followed by GPU reload gave identical RGB.
These checks cover the tested inputs and software stack. Different attention
backends can have different rounding behavior.

Compute Sanitizer memcheck and synccheck passed on the full launch.
Racecheck covered a reduced grid of 33 blocks containing both tail and full
queries. The GPU tests compare flash SDPA at four input scales, including
uniform attention with all value signal in the last five tokens. They also
check streams, alignment, layout, dtype and the FFN remainder.

## Reproduction

Use the [build and runtime settings](int8_cutlass.md#how-to-run-it) and
provide an unnormalized latent saved with `torch.save`. Run each command
on one visible GPU. Omit `--legacy-ffn` to isolate attention while keeping
the new FFN schedule on both paths. Omit both `--attention` and
`--legacy-ffn` to compare against standard fused INT8 with two models.

```bash
H3VAE_TEST_CUDA=1 H3VAE_TEST_CUTLASS=1 python -m unittest discover -s tests -p 'test_*.py'
python bench_cutlass_ffn.py --int8 --tile-batch 4 --attention --legacy-ffn --latent sample.pt --output run.json
python bench_cutlass_ffn.py --int8 --tile-batch 4 --attention --legacy-ffn --latent sample.pt --reverse --output repeat.json
```
