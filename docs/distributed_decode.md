# H3 VAE decode on multiple GPUs

This experimental runtime API lowers latency for one video by splitting complete
spatial tile batches across resident GPU workers. Each worker holds a full model.
Normal ComfyUI workflows still use one GPU and default to FP16.

## Run a comparison

Configure the [model code and weights](../README.md) on every worker. Save a
single BCTHW latent tensor with torch.save. For a normalized Comfy latent omit
`--denormalized`. For raw decoder latents use the command below.

```bash
python -m pip install 'comfy-kitchen==0.2.39'
export MINIMAX_H3_TORCH_SDPA_BACKEND=auto
export MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM=1
torchrun --standalone --nproc-per-node=4 bench_distributed_decode.py \
  --latent sample.pt --denormalized --tile-batch 4 \
  --int8-decode --decode-fusions --runs 5 --output four.json
```

Each rank sets its own CUDA device, initializes NCCL and creates one
`H3VAEPyOptRuntime(...).eval()` on that device. All ranks must call
`runtime.decode_distributed(z, group=group)` in the same order with identical
weights, normalized latents and settings. The default group is used if omitted.
Use fixed tile batches of at least two, one video per call and local FL2VA
tiling (sequence parallel size 1). Each rank receives full FP32 RGB. The
benchmark also uses Gloo for timing coordination.

Workers process consecutive batches. NCCL gathers decoded pixels in tile order
before normal overlap blending. Padding for unequal worker loads is discarded
before blending. If there is a partial batch or too little work for all ranks,
rank 0 decodes all tiles and broadcasts the result. Other ranks compute one
batch to determine its shape and dtype. Expect no acceleration in this case.

## Measured on 2026-12-19

H3 VAE PyOpt 0.2.0 with these changes on base `5face96`. Four NVIDIA SM120
GPUs (driver label NVIDIA Graphics Device, 73,415 MiB each), driver 580.82.07,
Linux tlinux 5.4, Python 3.12.15, PyTorch 2.11.0+cu130, CUDA 13.0,
Triton 3.6.0, comfy-kitchen 0.2.39. Standalone compiled decoder, INT8 with
decode fusions, FP32 norms, tile 256, batch 4. One real H3 latent (seed 42),
[1,24,72,42,42], normalized in FP32 then converted to FP16 channels_last_3d.
Output was 243 frames at 672 × 672. Each of 14 clips had 16 spatial tiles.

| Decode | Median seconds | Peak allocated bytes per active GPU |
| --- | ---: | ---: |
| One GPU | 6.466 | 6,106,349,568 |
| Four GPUs | 1.699 | 6,115,981,824 |

[Raw timings](benchmarks/distributed_2026-12-19.json) give a **3.81×** speedup in
latency measured as the ratio of medians. After one local and one distributed
warmup, five paired trials alternated order. Each trial records the slowest
active rank's synchronized wall time including tile communication and blending.
Loading, compilation, file I/O and comparisons are excluded. PyTorch peak
allocation includes the retained reference RGB. Total memory use grows with
the number of workers. Encoding and full generation were outside this test.

Every measured FP32 RGB output matched rank 0 bit for bit (MAE and RMSE zero).
The SHA-256 also matched the original single-GPU decoder at `5face96` with
comfy-kitchen 0.2.34. This comparison uses the same INT8 profile throughout.
See [INT8 quality trade-offs](decode_fusions.md) for comparisons to FP16.

A synthetic 39-frame 480 × 864 clip (15 tiles, batch 4) revealed differences
between independently compiled workers even when each ran all tiles. The
rank 0 broadcast path passed a separate bitwise check on this shape. Compiler
choices can vary across runs. Run the benchmark on your target shapes and
hardware before deployment. It aborts on a mismatch. The runtime itself
does not run an extra reference decode.

## Single-GPU changes

For follow-up measurements with the original spatial grid see [SM120 scheduling and encoder input preparation](quality_first.md).

The ordinary unfused path multiplies into a single FP32 destination, adds
the mean and clamps in place. A compatible caller-provided output can be
reused in inference mode. On one GPU with random FP16 [1,3,243,672,672]
pixels (seed 42), six ABBA rounds of CUDA events gave the following medians.
Both variants matched the previous FP32 calculation bit for bit.

| RGB postprocessing only | Before | After | Extra allocated bytes before → after |
| --- | ---: | ---: | ---: |
| Allocate result | 9.127 ms | 6.688 ms | 3,951,034,368 → 1,317,011,456 |
| Reuse FP32 output | 11.524 ms | 6.693 ms | 3,951,034,368 → 0 |

These figures cover only RGB conversion. The fused INT8 benchmark above uses
a different finalizer. INT8 weight loading also avoids duplicate finite checks.
A separate ComfyUI SDK 0.37.0 smoke test exercised compiled INT8 encode and
decode, CPU offload and GPU reload on 17 frames at 256 × 256.
