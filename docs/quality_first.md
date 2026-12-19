# Single-GPU VAE with original spatial overlap

Measured 2026-12-19 against `d886239`. Keep `compact_decode=false` and
`decoder_tile_size=256`. These improvements apply automatically on SM120
in the measured paths. INT8 and decode fusions remain opt-in. FP16 remains
the default. See [compact decoding](compact_decode.md) for the separate
experiment that changes the spatial grid and RGB.

## What changed

- Fused INT8 decode with batch 4 has 4 × 1797 rows per FFN up projection.
  Process the matrix tiles in row order on this shape. Other shapes retain
  groups of eight rows of tiles. This changes work scheduling while keeping
  the inner accumulation, scales and rounding order. We screened 21 scheduling
  and quantization combinations with block 0 weights, then retained eight
  warps for quantization and changed only the group size.
- For batch-one FP16 or FP32 pixel input and FP16 encoder input on SM120,
  normalize, repeat the last frame to complete 17-frame clips and write
  channels-last storage in one pass. Use separate FP32 operations and rounded
  division. Single images and unsupported layouts use the existing path.

## Results

One SM120 GPU per A/B comparison (driver label NVIDIA Graphics Device,
73,415 MiB, driver 580.82.07). Other experiments ran on separate GPUs.
Linux tlinux 5.4, Python 3.12.15, PyTorch 2.11.0+cu130, CUDA 13.0,
Triton 3.6.0, comfy-kitchen 0.2.39. Compiled standalone runtime with FP32
decoder norms, SDPA auto. ComfyUI SDK 0.37.0 offload/reload smoke separate.

| Median seconds | Previous | Updated |
| --- | ---: | ---: |
| Fused INT8 decode | 6.5383 | 6.4292 |
| FP16 encode | 5.0004 | 4.9871 |
| INT8 encode | 3.4641 | 3.4453 |

[Raw measurements](benchmarks/quality_first_2026-12-19.json) cover one
672 × 672 video of 243 frames. Decode used a real seed-42 H3 latent in FP16
channels_last_3d layout. Encoder input was the reference INT8 decoder output
scaled to [-1,1] and converted to FP16. Encoder tile 672, staged batch 4,
cuDNN benchmark enabled with limit 5. The encoder and decoder tests used
independent configurations. Do not add their times.

After initial compilation and warmup of both alternatives, decode used four
alternating ABBA / BAAB blocks with CUDA events. Encoding used two ABBA blocks
with synchronized wall time. Each candidate matched the corresponding
reference bit for bit on this input. This is a regression check within each
profile. It does not establish equivalence of INT8 to FP16.

The primary encoder benefit was lower memory use. Peak allocated memory
during warm encoding fell by 658,409,472 bytes (about 628 MiB) in both tests.
Median input preparation over eight calls fell from 15.84 ms to 1.27 ms
with extra allocation shrinking from 3,951,034,368 to 690,923,520 bytes.
The full encoder differences are small enough to be sensitive to noise.

Run the CUDA contract checks on SM120 with the optional INT8 dependency.

```bash
H3VAE_TEST_CUDA=1 python -m unittest discover -s tests -p test_encoder_pixels.py
H3VAE_TEST_CUDA=1 python -m unittest discover -s tests -p test_int8_ffn_up_fused_gpu.py
```
