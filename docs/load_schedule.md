# Faster loading and FP16 decode on one GPU

## Using the changes

Enable `fast_load` in the PyOpt loader for the H3 CUDA runtime with an FP16
or FP32 safetensors checkpoint. This opt-in setting skips most random CPU
parameter initialization and assigns checkpoint tensors directly. It changes
CPU RNG consumption, so use explicit seeds for other stochastic steps in a
workflow. The original loader remains the default. The cache distinguishes
both modes. A cache hit avoids construction altogether.

The option scopes PyTorch's allocation override to the FL2VA constructor.
It keeps the computed RoPE frequency buffer on CPU and checks for missing
weights or unresolved meta parameters and buffers. Use the default loader for
other model implementations, file formats or dtypes.

For fused FP16 decode on SM120, set `decode_fusions=true`, `int8_decode=false`,
`tile_batch=8`, `decoder_tile_size=256`. Leave `compact_decode=false` to retain
the original grid. For the measured 8 × 1797 rows, the first FFN projection
now traverses a column of matrix tiles before moving to the next weight rows.
Accumulation and rounding are unchanged. Other shapes retain group size 8.

## Measurements on 2026-12-19

Base `4e752a6`, [environment and sample](quality_first.md). One SM120 GPU
per test, separate GPUs for concurrent trials. [Raw timing and memory](benchmarks/load_schedule_2026-12-19.json).

| Median of three fresh Linux processes per mode | Standard | Fast |
| --- | ---: | ---: |
| Runtime construction | 27.686 s | 8.709 s |
| Peak process RSS | 15.63 GiB | 6.04 GiB |

The 4.9 GiB FP16 safetensors file was locally cached. The timer started after
importing the runtime and ended after CUDA synchronization. It included the
fused INT8 decoder setup (batch 4) and excluded first inference, compiler
warmup and Python startup. RSS includes mapped checkpoint pages. This is
host memory. The two modes produced matching FP16 model parameters and buffers
(559 and 2), bitwise-identical FP16 encoder latents and matching fused INT8 RGB hashes. The ComfyUI 0.37.0 loader
returned identical RGB after CPU offload and CUDA reload.

| Fused FP16 decode, median seconds | Original | Candidate | Decision |
| --- | ---: | ---: | --- |
| Batch 2, group 4 | 11.815 | 11.722 | Keep original |
| Batch 4, group 4 | 11.607 | 11.527 | Keep original |
| Batch 8, group 128 | 11.402 | 11.112 | Adopt |
| Batch 8, repeat with fast load | 11.515 | 11.231 | Confirm |

Each comparison used the same 243-frame 672 × 672 latent, FP16
channels_last_3d after normalization, FP32 norms and automatic SDPA.
After warmup, record CUDA events around full decode in APPA / PAAP order
(A original, P candidate). The independent batch 8 repeat reversed the
order. Four samples per schedule per process. The first sweep checked numeric
equality against warmup. The repeat compared FP32 RGB bit patterns.

## Other paths screened

Nsight Systems 2025.3.2 on warmed fused INT8 batch 4 measured 36.1% kernel
time in FFN up + SwiGLU, 34.3% in CUTLASS GEMMs and 18.6% in FlashAttention.
The existing FlashAttention layout won the isolated SDPA comparison.
cuDNN and efficient attention changed FP16 outputs. Triton GEMM alternatives
lost to CUTLASS on all three projection shapes. Packed weights, TMA and
separate gate/up dot products yielded no compelling FFN improvement.

## Reproduce

Configure the model paths from the README. Run each load in a new process.
Omit the load flag for the control. To compare schedules, pass a raw
unnormalized tensor and optionally reverse the trial order.

```bash
python bench_h3_load_schedule.py --output normal.json
python bench_h3_load_schedule.py --fast-load --output fast.json
python bench_h3_load_schedule.py --latent sample.pt --output schedule.json
python bench_h3_load_schedule.py --latent sample.pt --reverse --fast-load --output repeat.json
```
