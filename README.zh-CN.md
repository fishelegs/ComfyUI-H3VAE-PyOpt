# ComfyUI-H3VAE-PyOpt

[English](README.md) · **简体中文** · [版本记录](CHANGELOG.md) · [完整测试报告](docs/version_benchmarks.md)

[![CI](https://github.com/fishelegs/ComfyUI-H3VAE-PyOpt/actions/workflows/ci.yml/badge.svg)](https://github.com/fishelegs/ComfyUI-H3VAE-PyOpt/actions/workflows/ci.yml)
[![最新版本](https://img.shields.io/github/v/release/fishelegs/ComfyUI-H3VAE-PyOpt)](https://github.com/fishelegs/ComfyUI-H3VAE-PyOpt/releases/latest)
[![MIT](https://img.shields.io/badge/license-MIT-365476.svg)](LICENSE)

在 **MiniMax H3** 工作流里替换 VAE 加载节点，继续使用 ComfyUI 原生的 **VAE Encode** 和 **VAE Decode**。插件基于 PyTorch 和 Triton，直接加载 H3 权重。默认使用 FP16，无需导出 TensorRT 引擎或转换权重。

[快速安装](#快速安装) · [配置选择](#配置选择) · [工作流示例](#工作流示例) · [画质与限制](#画质与限制)

## 各版本性能进展

用同一份 **672 × 672、243 帧**样本复测，INT8 编码从 v0.2.0 的 **4.656 秒**降到 v0.2.1 的 **3.421 秒**。INT8 解码从 **8.308 秒**降到 **6.170 秒**，需要手动开启融合和 SM120 原生内核。三个版本的默认 FP16 解码都在 11.5 秒左右。

![单卡版本对比。v0.2.0 的 INT8 解码为 8.308 秒。v0.2.1 只开 INT8 为 8.323 秒，开启融合为 6.501 秒，再开 CUDA 原生内核为 6.170 秒。](docs/images/release_latency_zh.svg)

每个柱条代表单张 SM120 显卡预热后 3 次运行的中位数。同一阶段和精度的各版本固定在同一张卡上测试，均保留原始分块重叠。编码和解码分别计时，不含模型加载、首次编译、文件读写和视频生成。[查看每次计时、输出差异与复现方法](docs/version_benchmarks.md)

| 版本 | 主要变化 |
| --- | --- |
| [v0.1.0](https://github.com/fishelegs/ComfyUI-H3VAE-PyOpt/releases/tag/v0.1.0) | FP16 推理，编译 Transformer 模块，批量处理空间分块。 |
| [v0.2.0](https://github.com/fishelegs/ComfyUI-H3VAE-PyOpt/releases/tag/v0.2.0) | 编码、解码可以分别开启 INT8。 |
| **v0.2.1** | 优化 INT8 编码，新增解码算子融合、原生 CUDA 内核、快速加载和独立多卡解码。 |

## 快速安装

1. 使用 ComfyUI 自己的 Python 环境，确认 NVIDIA CUDA 版 PyTorch 2.8 以上和 Triton 可用。以下步骤在 Linux 上验证过。从 **ComfyUI 根目录**执行安装命令。

   ```bash
   git clone https://github.com/fishelegs/ComfyUI-H3VAE-PyOpt.git custom_nodes/ComfyUI-H3VAE-PyOpt
   python -m pip install -r custom_nodes/ComfyUI-H3VAE-PyOpt/requirements.txt
   ```

2. 单独准备 [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) 的 VAE 代码和权重。把以下路径换成本机路径，在启动 ComfyUI 的终端设置好变量，然后重启 ComfyUI。

   ```bash
   export H3_VAE_MODEL_CODE_DIR=/path/to/MiniMax-H3/FL2VA/video_vae
   export H3_VAE_WEIGHTS_PATH=/path/to/minimax_h3_video_vae_fp16.safetensors
   ```

   也可以直接填写节点的 `model_code_dir`，把权重放在 `ComfyUI/models/vae` 里并从下拉框选择。两种方式都需要配置模型代码目录。

3. 搜索 **MiniMax H3 VAE Load (PyTorch Optimized)**（`H3VAEPyOptLoader`），把 `VAE` 输出接到 **VAE Encode** 或 **VAE Decode**。先用默认值跑通工作流，首次调用需要编译，通常耗时更长。

## 配置选择

从默认值开始，只修改表中列出的选项。保留 `dtype=fp16`、`decoder_tile_size=256` 和 `fast_linear=false`，保持编译开启。需要 **INT8 解码**时，先执行 `python -m pip install 'comfy-kitchen==0.2.39'`。也兼容 0.2.34。

| 目标 | 加载节点设置 |
| --- | --- |
| 默认 FP16 | 无需改动，`tile_batch=2`。 |
| [加速 FP16 编码](docs/fast_fp16_encode.md) | SM120 上设置 `fast_fp16_encode=true`，保持 `compile_encoder=true` 和 `int8_encode=false`。部分尺寸会有舍入差异。 |
| [INT8 编码](docs/experimental_int8.md) | `int8_encode=true`，保留 `decode_fusions=false`。 |
| [融合 INT8 解码](docs/decode_fusions.md) | `int8_decode=true`、`decode_fusions=true`、`tile_batch=4`。 |
| [原生 INT8 解码](docs/int8_attention.md) | 在融合 INT8 解码的基础上开启 `cutlass_int8=true`。 |
| [原生 FP16 解码](docs/cutlass_ffn.md) | `decode_fusions=true`、`cutlass_ffn=true`，`tile_batch` 选 `2` 或 `4`。 |
| [融合 FP16 注意力](docs/fp16_attention.md) | 开启 `decode_fusions`、`cutlass_ffn`、`fp16_attention`，`tile_batch` 选 `8` 或 `4`。需要 PyTorch 2.11.0 和 CUDA 13.0，重新编译可能改变舍入结果。 显存充足时，16 块的网格可试 `tile_batch=16`。 |

**原生内核**需要 SM120、nvcc、C++ 编译器、Ninja 和外部 CUTLASS 头文件。启用前请看[编译步骤](docs/cutlass_ffn.md#setup)。原生 INT8 还要求 PyTorch 2.11.0、CUDA 13.0、Triton 3.6.0、自动选择 SDPA 和 FP32 解码器归一化。普通融合解码无需打开两个 CUTLASS 开关。

**INT8 编码与融合解码需要分别配置。** 如需在同一工作流中使用两者，给编码和解码各接一个加载节点。两份模型可能同时占用显存，显存紧张时先用单个默认节点。

## 工作流示例

[示例目录](examples)中是 ComfyUI 的 **API 请求文件**。使用前请替换模型路径。解码示例用空 latent 检查节点连接，评估画质请换成实际生成的 latent。

[默认 FP16](examples/minimal_h3vae_pyopt_prompt.json) · [融合 FP16](examples/minimal_h3vae_pyopt_fp16_fused_prompt.json) · [融合 INT8](examples/minimal_h3vae_pyopt_int8_fused_prompt.json) · [原生 INT8](examples/minimal_h3vae_pyopt_int8_native_prompt.json) · [INT8 编解码](examples/minimal_h3vae_pyopt_int8_roundtrip_prompt.json)

启动本地 ComfyUI 后，在插件仓库根目录提交默认示例。

```bash
curl -sS http://127.0.0.1:8188/prompt -H 'Content-Type: application/json' \
  --data-binary @examples/minimal_h3vae_pyopt_prompt.json
```

## 画质与限制

- **INT8 会引入量化误差。** 在另一组 [8 段视频、992 帧的重建测试](docs/decode_fusions.md#quality-and-integration)中，使用相同的 FP16 编码器时，融合 FP16 和融合 INT8 解码的平均逐帧 PSNR 分别为 35.110 dB 和 34.940 dB。建议用自己的素材检查纹理、运动和分块边界。
- **[紧凑分块](docs/compact_decode.md)** 会减小重叠区域。在独立的 672 × 672 测试中，空间分块数从 16 减到 9，融合 INT8 解码从 6.556 秒降至 3.731 秒，RGB 也有变化。要保留原始布局，请保持 `compact_decode=false`。
- **[多卡解码](docs/distributed_decode.md)** 需要独立的 `torchrun` 入口。单独对照中，单卡为 6.466 秒，四卡为 1.699 秒。ComfyUI 加载节点仍然使用单卡。
- **[快速加载](docs/load_schedule.md)** 适用于兼容的 CUDA safetensors 权重，可以缩短初始化时间。它会改变 CPU 随机数的消耗顺序，有复现要求时请显式设置种子。

## 测试与文档

[复现版本对比](docs/version_benchmarks.md#reproduction) · [原生 INT8 配对测试](docs/int8_attention.md#reproduction) · [优化历程](docs/performance_history.md) · [兼容性](docs/compatibility.md) · [验证范围](docs/testing.md) · [贡献指南](CONTRIBUTING.md)

本仓库代码采用 [MIT 许可证](LICENSE)。[第三方依赖](THIRD_PARTY_NOTICES.md)和 [MiniMax H3 模型](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)分别遵守各自的许可协议。
