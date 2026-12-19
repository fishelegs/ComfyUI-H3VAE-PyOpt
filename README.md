# ComfyUI-H3VAE-PyOpt

**English** · [简体中文](README.zh-CN.md) · [Release notes](CHANGELOG.md) · [Benchmarks](docs/version_benchmarks.md)

[![CI](https://github.com/fishelegs/ComfyUI-H3VAE-PyOpt/actions/workflows/ci.yml/badge.svg)](https://github.com/fishelegs/ComfyUI-H3VAE-PyOpt/actions/workflows/ci.yml)
[![Latest release](https://img.shields.io/github/v/release/fishelegs/ComfyUI-H3VAE-PyOpt)](https://github.com/fishelegs/ComfyUI-H3VAE-PyOpt/releases/latest)
[![MIT](https://img.shields.io/badge/license-MIT-365476.svg)](LICENSE)

Replace the VAE loader in a **MiniMax H3** workflow and keep ComfyUI’s standard **VAE Encode** and **VAE Decode** nodes. PyOpt loads the original H3 weights with PyTorch and Triton. The default FP16 path needs no TensorRT engine or checkpoint conversion.

[Install](#quick-start) · [Choose a profile](#choose-a-profile) · [API examples](#examples) · [Quality](#quality-and-limits)

## Performance by version

On the same **672 × 672, 243-frame** clip, INT8 encoding went from **4.656 s to 3.421 s**. INT8 decoding took **8.308 s** in v0.2.0 and **6.170 s** with the new optional SM120 kernels. Upgrading alone left default FP16 decode near 11.5 s.

![Three versions of H3 PyOpt on one GPU. INT8 decode took 8.308 s in v0.2.0, 8.323 s in v0.2.1 without fusions, 6.501 s with fusions and 6.170 s with native kernels.](docs/images/release_latency.svg)

Each bar is the median of three warm calls on one SM120 GPU. Each stage and precision used a fixed card across versions. All runs used the original overlap. Loading, compilation, file I/O and video generation are excluded. Encode and decode were timed independently. [Full table, output differences and raw times](docs/version_benchmarks.md)

| Version | What changed |
| --- | --- |
| [v0.1.0](https://github.com/fishelegs/ComfyUI-H3VAE-PyOpt/releases/tag/v0.1.0) | FP16 with compiled transformer blocks and batched tiles. |
| [v0.2.0](https://github.com/fishelegs/ComfyUI-H3VAE-PyOpt/releases/tag/v0.2.0) | Separate INT8 switches for encoding and decoding. |
| **v0.2.1** | Faster INT8 encoding, decoder fusions, optional native kernels, faster loading and standalone multi-GPU decode. |

## Quick start

1. Use ComfyUI’s Python environment with a working NVIDIA CUDA build of PyTorch 2.8+ and Triton. Linux is the tested platform. Install from the **ComfyUI root**.

   ```bash
   git clone https://github.com/fishelegs/ComfyUI-H3VAE-PyOpt.git custom_nodes/ComfyUI-H3VAE-PyOpt
   python -m pip install -r custom_nodes/ComfyUI-H3VAE-PyOpt/requirements.txt
   ```

2. Supply the [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) VAE code and weights separately. Set these variables in the shell that starts ComfyUI, then restart it.

   ```bash
   export H3_VAE_MODEL_CODE_DIR=/path/to/MiniMax-H3/FL2VA/video_vae
   export H3_VAE_WEIGHTS_PATH=/path/to/minimax_h3_video_vae_fp16.safetensors
   ```

   Alternatively, set `model_code_dir` in the loader and choose a checkpoint from `ComfyUI/models/vae`. Both methods require the model code directory.

3. Search for **MiniMax H3 VAE Load (PyTorch Optimized)** (`H3VAEPyOptLoader`). Connect its `VAE` output to **VAE Encode** or **VAE Decode**. Run once with the defaults. The first call compiles kernels and may take longer.

## Choose a profile

Start with defaults and change only the settings listed. Keep `dtype=fp16`, `decoder_tile_size=256`, compilation on and `fast_linear=false`. For INT8 **decode**, first install `python -m pip install 'comfy-kitchen==0.2.39'`. Version 0.2.34 is also supported.

| Goal | Loader settings |
| --- | --- |
| Default FP16 | No changes. `tile_batch=2`. |
| [Faster FP16 encoding](docs/fast_fp16_encode.md) | On SM120 set `fast_fp16_encode=true`, `compile_encoder=true`, `int8_encode=false`. Rounding can change. |
| [INT8 encode](docs/experimental_int8.md) | `int8_encode=true`. Keep `decode_fusions=false`. |
| [Fused INT8 decode](docs/decode_fusions.md) | `int8_decode=true`, `decode_fusions=true`, `tile_batch=4`. |
| [Native INT8 decode](docs/int8_attention.md) | Use the fused INT8 row and add `cutlass_int8=true`. |
| [Native FP16 decode](docs/cutlass_ffn.md) | `decode_fusions=true`, `cutlass_ffn=true`, `tile_batch=2` or `4`. |
| [Fused FP16 attention](docs/fp16_attention.md) | Set `decode_fusions=true`, `cutlass_ffn=true`, `fp16_attention=true` and `tile_batch=8` or `4`. Requires PyTorch 2.11.0 + CUDA 13.0. Rounding can change. For the full 16-tile grid, try `tile_batch=16` if VRAM allows. |

**Native builds** require SM120, nvcc, a C++ compiler, Ninja and external CUTLASS headers. Read the [build steps](docs/cutlass_ffn.md#setup) before enabling them. The native INT8 path requires PyTorch 2.11.0, CUDA 13.0, Triton 3.6.0, automatic SDPA and FP32 decoder normalization. Neither native switch is needed for ordinary fused decode.

**INT8 encoding and fused decoding require separate loader configurations.** To use both in one workflow, connect a dedicated loader to each stage. Both models may occupy memory. If VRAM is limited, use one default loader first.

## Examples

The [examples](examples) are ComfyUI **API requests**. Replace the placeholder paths. Decode examples use empty latents to check wiring.

[Default FP16](examples/minimal_h3vae_pyopt_prompt.json) · [Fused FP16](examples/minimal_h3vae_pyopt_fp16_fused_prompt.json) · [Fused INT8](examples/minimal_h3vae_pyopt_int8_fused_prompt.json) · [Native INT8](examples/minimal_h3vae_pyopt_int8_native_prompt.json) · [INT8 round trip](examples/minimal_h3vae_pyopt_int8_roundtrip_prompt.json)

From the repository root, with ComfyUI running locally, submit the default example.

```bash
curl -sS http://127.0.0.1:8188/prompt -H 'Content-Type: application/json' \
  --data-binary @examples/minimal_h3vae_pyopt_prompt.json
```

## Quality and limits

- **INT8 changes reconstruction.** A [separate 992-frame study](docs/decode_fusions.md#quality-and-integration) with an FP16 encoder measured mean per-frame PSNR of 35.110 dB for fused FP16 decode and 34.940 dB for fused INT8. Check fine detail, motion and tile boundaries on your own clips.
- **[Compact decode](docs/compact_decode.md)** changes the overlap. On a separate 672 × 672 test, reducing 16 tiles to 9 took fused INT8 from 6.556 s to 3.731 s. RGB changed. Keep `compact_decode=false` for the original grid.
- **[Multi-GPU decode](docs/distributed_decode.md)** uses a separate `torchrun` entry point. A four-GPU run took 1.699 s versus 6.466 s on one GPU. The ComfyUI loader uses one GPU.
- **[Fast loading](docs/load_schedule.md)** reduces initialization time for compatible CUDA safetensors checkpoints. It changes CPU random-number consumption. Set explicit seeds where needed.

## Benchmarking

[Reproduce the version comparison](docs/version_benchmarks.md#reproduction) · [Paired native INT8 tests](docs/int8_attention.md#reproduction) · [Optimization history](docs/performance_history.md) · [Compatibility](docs/compatibility.md) · [Testing](docs/testing.md) · [Contributing](CONTRIBUTING.md)

Repository code is [MIT licensed](LICENSE). [Third-party licenses](THIRD_PARTY_NOTICES.md) and the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) apply separately.
