# Faster single-GPU FP16 video encoding

In **MiniMax H3 VAE Load (PyTorch Optimized)** turn on `fast_fp16_encode`.
Use `dtype=fp16`, `compile_encoder=true`, `int8_encode=false` and an NVIDIA
SM120 GPU with cuDNN. The switch defaults to off. The decoder settings,
checkpoint, spatial overlap and tile size stay unchanged. The first use of
a new input shape can pay extra compilation and cuDNN search costs.
Single images retain the original prefix.

## Measured encoder latency

The reference and candidate used the same GPU within each row. These are
synchronized warm encoder medians, in seconds, with cuDNN 9.19.0.
The RGB input is a crop of the same generated H3 sample used for the
[release comparison](version_benchmarks.md). Latent equality compares every
FP32 bit. Results depend on input, shape and compiler choices.

| Video | Reference | Fast | Time saved | Latent comparison |
| --- | ---: | ---: | ---: | --- |
| 672 × 672 × 243 | 4.886 | 4.556 | 6.77% | Exact |
| 672 × 672 × 243, repeat on another card | 4.980 | 4.654 | 6.54% | Exact |
| 672 × 672 × 124 | 2.672 | 2.399 | 10.22% | Exact |
| 672 × 672 × 39 | 0.998 | 0.768 | 23.08% | Exact |
| 672 × 672 × 22 | 0.661 | 0.441 | 33.31% | Exact |
| 512 × 512 × 39 | 0.576 | 0.457 | 20.56% | Exact |
| 256 × 256 × 39 | 0.141 | 0.112 | 20.70% | Relative L2 error 0.070% |

At 243 frames, peak additional PyTorch allocation was 6.75 GiB in both
profiles, above resident models, input and reference tensors. Both runtimes
were resident. These figures do not predict minimum installation VRAM.

The 22-frame case uses the new support for a final batch of two clips in
both runs. Earlier versions could reject that batch in the suffix normalization
kernel. A separate CUDA test compares the paired operation against two
independent calls.

## Why shorter videos benefit more

H3 processes independent 17-frame clips. The suffix drops the last three of
the five tokens produced from the last clip. With causal convolutions and
per-frame normalization, the last retained token depends only on frames
0 through 4 of this clip. The fast path evaluates the expensive prefix on
those five frames, then restores the usual tensor depth just before the
second downsampling convolution. This keeps the suffix schedule and avoids
a change in cuDNN algorithm that affected the retained tokens in testing.
The saved work is roughly constant per spatial tile.

For 672-pixel square tiles the fast path also skips multiplication by leading
causal zeros in seven same-channel 3D convolutions per clip. The first two
outputs have shorter filters. The remaining positions use the full 3D
filter. All three write into slices of one output allocation. For 256 channels
the first two positions share a two-plane filter to keep accumulation closer
to the reference. Other spatial shapes retain the full convolution. The
first residual keeps the bias addition in FP32. No reduced-precision
accumulation mode or quantization is enabled.

## Output differences and scope

Different convolution choices and compiler fusion boundaries can change
rounding. To check differing latents we converted both to channels-last
FP16, decoded both with the same default FP16 decoder, and measured
unit-peak RGB PSNR against the reference reconstruction. The 256 × 256 × 39
case above measured 75.42 dB, with RGB mean absolute difference 0.000087.

A separate suite on the host's original cuDNN 9.15.0 included a five-frame
clip, overlapping 256-pixel tiles and uniform noise. The default library
path loaded 9.15.0 even though PyTorch was built for 9.19.0. The table uses
reruns with matching libraries. On 9.15.0 both 243-frame runs saved
6.67–6.75% with identical latent bits. Generated clips with changed outputs
measured 65.73–75.45 dB. The 320 × 448 tiled case reached 67.90 dB with a
maximum channel difference of 0.062. The 256-pixel noise stress test
measured 58.59 dB with a maximum difference of 0.212. This measures
agreement between implementations. Check your own content before relying
on numerical equivalence.

No decoder change is included. A Triton FFN down-projection candidate lost
to the compiled implementation in the full fused FP16 decoder at batch two.

## Reproduce

Use the [model paths and installation steps](../README.md#quick-start).
Supply a saved torch tensor of RGB pixels in [0,1] shaped [1,3,T,H,W].
Keep the source material local.

```bash
export MINIMAX_H3_TORCH_SDPA_BACKEND=auto
export MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM=1
python bench_fast_fp16_encode.py --rgb reference_rgb.pt --frames 243 --output results.json
python bench_fast_fp16_encode.py --rgb reference_rgb.pt --frames 39 --reverse --roundtrip --output check.json
```

[Raw timings, memory and output deltas](benchmarks/fast_fp16_encode_2026-12-20.json)
cover 22 comparisons on the v0.2.1 base plus this change. Each used one
SM120 GPU with 73,415 MiB, driver 580.82.07, Linux 5.4, Python 3.12.15,
PyTorch 2.11.0+cu130, CUDA 13.0 and Triton 3.6.0. Independent jobs ran on
separate cards. FP16 RGB in [-1,1], seed 42, encoder tile 672 unless
specified, suffix batch 4, cuDNN benchmark limit 5. ComfyUI and
comfy-kitchen were outside the timed path. A separate Comfy SDK 0.37.0
loader check covered CPU offload and CUDA reload.

A is the reference and B enables the switch. Both warm up once before
ABBA/ABBA or BAAB/BAAB. Raw records include the two warmups. Each
median uses four measurements excluding load, compilation, file I/O,
decoding and comparisons. All timed results matched their own warmup.
