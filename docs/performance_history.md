# Optimization history

[Three releases on one workload](version_benchmarks.md) · [Raw results](benchmarks/) · [Setup](../README.md#quick-start)

Each row below is an independent experiment. Percentages apply only to
the matched comparison on that row. The December and September workloads
have different frame counts, aspect ratios and tile plans.

## December 2026 · 672 × 672, 243 frames

| Change | Earlier → updated | What was measured |
| --- | ---: | --- |
| [FFN schedule](quality_first.md) | 6.538 → 6.429 s | Fused INT8 decode, batch 4 |
| [Fast load](load_schedule.md) | 27.686 → 8.709 s | Model construction, excluding first inference |
| [FP16 schedule](load_schedule.md) | 11.402 → 11.112 s | Fused FP16 decode, batch 8 |
| [FP16 CUTLASS](cutlass_ffn.md) | 11.472 → 11.163 s | FP16 decode, batch 2 |
| [INT8 QKV, normalization and RoPE](int8_cutlass.md) | 6.447 → 6.236 s | Fused INT8 decode, batch 4 |
| [Native attention and the FFN remainder](int8_attention.md) | 6.225 → 6.100 s | Prior native INT8 vs updated, batch 4 |

The same reports include the repeat runs and output checks. Alternatives
with different constraints have their own reports for [four GPUs](distributed_decode.md)
and [reduced overlap](compact_decode.md).

## September and October 2026 · 768 × 1344, 124 frames

These historical tests used an RTX PRO 5000 72GB. The latest entries in
this section were development builds between v0.2.0 and v0.2.1.

### INT8 encoder

| Optimization | Paired encode | Reduction |
| --- | ---: | ---: |
| [Convolution tiling and dynamic quantization](encoder_int8_optimization_2026-10-02.md) | 12.545 → 10.121 s | 19.32% |
| [Four-stage convolution pipeline](int8_nsys_optimization_2026-10-02.md) | 10.120 → 9.505 s | 6.07% |
| [Normalization and absmax fusion](int8_norm_producer_2026-10-02.md) | 9.506 → 9.138 s | 3.87% |
| [Recompute and write INT8 directly](int8_norm_recompute_2026-10-02.md) | 9.140 → 8.684 s | 4.99% |
| [Skip causal padding zeros](int8_causal_zero_2026-10-02.md) | 8.683 → 8.458 s | 2.59% |

### Decoder

| Milestone | Decode | Context |
| --- | ---: | --- |
| [v0.2.0](experimental_int8.md#historical-v020-performance-four-way-comparison) | 11.477 / 8.278 s | FP16 / INT8 at batch 2 |
| [Initial fusions](decode_fusions.md) | 10.923 / 6.667 s | FP16 at batch 8 / INT8 at batch 4 |
| [FFN-up and SwiGLU](decoder_int8_ffn_2026-10-03.md) | 6.640 → 6.509 s | Paired INT8 decode |
| [Residual, normalization and quantization](decoder_norm1_optimization_2026-10-08.md) | 6.519 → 6.440 s | Paired INT8 decode |

### Earlier comparisons with ComfyUI and TensorRT

![Historical encoder timings](images/h3vae_current_encode_comparison.svg)
![Historical decoder timings](images/h3vae_current_decode_comparison.svg)

Each chart selects the fastest archived configuration per implementation
through 2026-10-08. Precision, batch size, builds and GPU load varied.
The fastest PyOpt encoder and decoder used different settings. The charts
show separate measurements and cannot establish a matched speedup or a
combined round-trip time.

[Chart data](benchmarks/current_competitor_comparison_2026-10-08.json) ·
[ComfyUI runtime](h3_spatial_encoder_followup_2026-09-17.md) ·
[ComfyUI fast](h3_latest_fast_ab_2026-09-18.md) ·
[TensorRT tile 256](h3_trt_256_same_tile_benchmark_2026-09-18.md) ·
[Earlier TensorRT engines](h3_same_tile_ab_benchmark_2026-09-16.md)

### Engineering notes and rejected experiments

- [FFN and attention](decoder_followup_2026-10-03.md), [GEMM scheduling](decoder_gemm_followup_2026-10-03.md) and [batch-dependent differences](decoder_batch_diagnosis_2026-10-03.md)
- [First norm1 prototype](decoder_norm1_quant_2026-10-03.md), [quantization contract](decoder_norm1_contract_2026-10-03.md) and [two-warp reduction](decoder_norm1_r1024_2026-10-08.md)
- [Numerical controls](decoder_norm1_causal_2026-10-08.md), [first and final blocks](decoder_norm1_block0_2026-10-08.md) and [encoder follow-up](encoder_fp16_followup_2026-10-03.md)
