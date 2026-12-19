"""ComfyUI node: load the MiniMax H3 video VAE with PyTorch optimizations.

Drop-in replacement for the stock ``VAE Loader`` in H3 workflows: connect the
output to the standard ``VAE Decode`` / ``VAE Encode`` nodes. Everything the
stock nodes do (tiling fallbacks, device handling, latent scaling) keeps
working because the runtime implements the same first_stage_model interface
as ``comfy.ldm.minimax.vae.MiniMaxH3VideoVAE``.
"""
from __future__ import annotations

import logging

import torch

import folder_paths
from h3vae_runtime import (DEFAULT_MODEL_CODE_DIR, DEFAULT_WEIGHTS_FALLBACK,
                           H3VAEPyOptRuntime, build_comfy_vae)

logger = logging.getLogger("ComfyUI_H3VAE_PyOpt")

# Cache built VAEs so re-queueing a workflow does not reload 5 GB of weights.
_VAE_CACHE: dict[tuple, object] = {}


def _resolve_weights(vae_name: str, weights_path: str) -> str:
    if weights_path:
        return weights_path
    if vae_name == "use default":
        if not DEFAULT_WEIGHTS_FALLBACK:
            raise ValueError("Set H3_VAE_WEIGHTS_PATH or select a VAE file")
        return DEFAULT_WEIGHTS_FALLBACK
    return folder_paths.get_full_path_or_raise("vae", vae_name)


class H3VAEPyOptLoader:
    """Load MiniMax H3 video VAE (optimized PyTorch runtime)."""

    @classmethod
    def INPUT_TYPES(cls):
        try:
            vae_files = folder_paths.get_filename_list("vae")
        except Exception:
            vae_files = []
        choices = ["use default"] + vae_files
        default = ("use default" if "use default" in choices
                   else (choices[0] if choices else "use default"))
        return {
            "required": {
                "vae_name": (choices, {"default": default,
                            "tooltip": "Same safetensors the stock VAELoader uses "
                                       "(key-compatible fp16/fp32 export). 'use default' "
                                       "requires H3_VAE_WEIGHTS_PATH."}),
                "dtype": (["fp16", "fp32"], {"default": "fp16"}),
                "decoder_tile_size": ("INT", {
                    "default": 256, "min": 128, "max": 1024, "step": 16,
                    "tooltip": "Decoder spatial tile. 256 = stock behaviour (use this "
                               "for an apples-to-apples A/B). 368 = the campaign's fast "
                               "configuration, but RoPE coords are tile-normalized so the "
                               "output shifts (~20% mean) -- verify quality."}),
                "tile_batch": ("INT", {
                    "default": 2, "min": 0, "max": 16, "step": 1,
                    "tooltip": "Decoder tiles per forward call. 0 = adaptive (up to 2, "
                               "limited by free GPU memory); 1 = serial; 2 = tested default. "
                               "Larger batches can require more GPU memory."}),
                "compile_decoder": ("BOOLEAN", {"default": True,
                    "tooltip": "Whole-decoder torch.compile + QK RMSNorm/RoPE Triton "
                               "fusion (max-autotune-no-cudagraphs)."}),
                "compile_encoder": ("BOOLEAN", {"default": True,
                    "tooltip": "Encoder GN/SiLU/padding Triton fusions + whole-graph "
                               "compile + staged clip batching."}),
                "encoder_staged_batch": ([1, 2, 4], {"default": 4,
                    "tooltip": "Encoder clips batched in the suffix stage (validated "
                               "combinations with cut=2)."}),
                "cudnn_benchmark": ("BOOLEAN", {"default": True,
                    "tooltip": "Process-wide torch.backends.cudnn.benchmark. ~4% faster "
                               "encoder steady state; first conv call per shape pays a "
                               "search spike (~2 GiB at 336px) -- warmup absorbs it."}),
                "warmup": (["none", "decode", "encode", "both"], {"default": "none",
                    "tooltip": "Run a dummy pass at load to absorb inductor compile + "
                               "cuDNN search before the first real request. Use with the "
                               "warmup shape parameters below."}),
                "warmup_frames": ("INT", {"default": 124, "min": 1, "max": 1000}),
                "warmup_width": ("INT", {"default": 1344, "min": 64, "max": 4096, "step": 16}),
                "warmup_height": ("INT", {"default": 768, "min": 64, "max": 4096, "step": 16}),
                "log_calls": ("BOOLEAN", {"default": True,
                    "tooltip": "Log per-call decode/encode latency (running mean) for "
                               "A/B comparison."}),
            },
            "optional": {
                "encoder_tile_size": ("INT", {"default": 0, "min": 0,
                    "max": 1024, "step": 16,
                    "tooltip": "0 = measured auto choice: 672 up to 672x672, else 256. "
                               "Changing tile can change overlap blending and output quality."}),
                "fast_linear": ("BOOLEAN", {"default": False,
                    "tooltip": "Experimental FP16 decoder linear kernels via comfy-kitchen "
                               ">=0.2.34. About 2-3% faster decode on the tested GPU, "
                               "but changes output; no global --fast flag required."}),
                "decode_fusions": ("BOOLEAN", {"default": False,
                    "tooltip": "Opt-in CUDA FP16 decode fusions. Recommended tile_batch: "
                               "8 for FP16; 4 with int8_decode (expands to 144 INT8 Linear "
                               "layers). Requires compile_decoder, FP32 norms, SM80+. "
                               "Not compatible with fast_linear or int8_encode. "
                               "Changes rounding; larger batches need validation on your GPU."}),
                "int8_decode": ("BOOLEAN", {"default": False,
                    "tooltip": "Experimental CUDA FP16 decoder-only INT8 FFN path via "
                               "comfy-kitchen 0.2.34 or 0.2.39. Strict opt-in: requires SM80+; "
                               "mutually exclusive with fast_linear and has no fallback."}),
                "int8_encode": ("BOOLEAN", {"default": False,
                    "tooltip": "Experimental CUDA FP16 mixed INT8 encoder path: exactly "
                               "eight 3x3x3 convolutions in prefix stages 0/1; other "
                               "encoder operations retain their original precision. Speed depends "
                               "on hardware and workload; changes output. No fallback; "
                               "independent of int8_decode."}),
                "model_code_dir": ("STRING", {"default": DEFAULT_MODEL_CODE_DIR,
                    "tooltip": "FL2VA video_vae bundle dir (klvae reference code + "
                               "source config)."}),
                "weights_path": ("STRING", {"default": "",
                    "tooltip": "Direct path override for the VAE safetensors."}),
                "compact_decode": ("BOOLEAN", {"default": False,
                    "tooltip": "Experimental. Reduces minimum overlap from 64 to 48 pixels "
                               "for 256px decoder tiles. Changes RGB and may show seams. "
                               "For 672x672 use tile_batch=3 (9 tiles instead of 16)."}),
                "fast_load": ("BOOLEAN", {"default": False,
                    "tooltip": "Skip most CPU parameter initialization for CUDA H3 "
                               "FP16/FP32 safetensors. Changes CPU RNG consumption."}),
                "cutlass_ffn": ("BOOLEAN", {"default": False,
                    "tooltip": "Experimental SM120 FP16 FFN kernel. Requires decode_fusions, "
                               "int8_decode off, H3_CUTLASS_INCLUDE, nvcc and Ninja. "
                               "First use compiles a native extension."}),
                "cutlass_int8": ("BOOLEAN", {"default": False,
                    "tooltip": "Experimental SM120 INT8 QKV/RoPE fusion for four 256px tiles. "
                               "Requires int8_decode, decode_fusions, Torch 2.11.0 + CUDA 13.0, "
                               "Triton 3.6.0, H3_CUTLASS_INCLUDE, nvcc and Ninja. "
                               "Partial batches keep standard INT8."}),
                "fast_fp16_encode": ("BOOLEAN", {"default": False,
                    "tooltip": "Experimental SM120 FP16 video encoder. Skips causal zeros "
                               "and unused final frames. Requires cuDNN, compile_encoder=true "
                               "and int8_encode=false. Rounding can change."}),
                "fp16_attention": ("BOOLEAN", {"default": False,
                    "tooltip": "Experimental SM120 native attention for 4, 8 or 16 FP16 tiles. "
                               "Requires cutlass_ffn, tile size 256, auto SDPA, "
                               "Torch 2.11.0 and CUDA 13.0. Other shapes keep SDPA. "
                               "Recompilation can change rounding."}),
            },
        }

    RETURN_TYPES = ("VAE",)
    FUNCTION = "load"
    CATEGORY = "MiniMax_H3/Acceleration"
    DESCRIPTION = (
        "Load the MiniMax H3 video VAE with the validated PyTorch optimization "
        "stack: decoder QK RMSNorm+RoPE Triton fusion + whole-decoder compile + "
        "batched tiles; encoder GN/SiLU/padding fusions + staged batching. "
        "Optional INT8 encode/decode are independent CUDA-only experimental modes; "
        "output feeds the stock VAEDecode/VAEEncode nodes."
    )

    def load(self, vae_name, dtype, decoder_tile_size, tile_batch,
             compile_decoder, compile_encoder, encoder_staged_batch,
             cudnn_benchmark, warmup, warmup_frames, warmup_width,
             warmup_height, log_calls, model_code_dir=DEFAULT_MODEL_CODE_DIR,
             weights_path="", encoder_tile_size=0, fast_linear=False,
             int8_decode=False, int8_encode=False, decode_fusions=False,
             compact_decode=False, fast_load=False, cutlass_ffn=False, cutlass_int8=False,
             fast_fp16_encode=False, fp16_attention=False):
        if bool(fast_linear) and bool(int8_decode):
            raise ValueError(
                "int8_decode and fast_linear are mutually exclusive; choose one"
            )
        key = (vae_name, weights_path, dtype, int(decoder_tile_size),
               int(encoder_tile_size), int(tile_batch), bool(compile_decoder), bool(compile_encoder),
               int(encoder_staged_batch), model_code_dir, bool(log_calls),
               bool(fast_linear), bool(int8_decode), bool(int8_encode), bool(decode_fusions),
               bool(compact_decode), bool(fast_load), bool(cutlass_ffn), bool(cutlass_int8),
               bool(fast_fp16_encode), bool(fp16_attention))
        vae = _VAE_CACHE.get(key)
        if vae is None:
            weights = _resolve_weights(vae_name, weights_path)
            torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
            torch.backends.cudnn.benchmark_limit = 5
            runtime = H3VAEPyOptRuntime(
                model_code_dir=model_code_dir,
                weights_path=weights,
                device="cuda",
                dtype=torch.float16 if dtype == "fp16" else torch.float32,
                decoder_tile_size=int(decoder_tile_size),
                encoder_tile_size=int(encoder_tile_size),
                tile_batch=int(tile_batch),
                compile_decoder=bool(compile_decoder),
                compile_encoder=bool(compile_encoder),
                encoder_staged_batch=int(encoder_staged_batch),
                fast_linear=bool(fast_linear),
                int8_decode=bool(int8_decode),
                int8_encode=bool(int8_encode),
                decode_fusions=bool(decode_fusions),
                compact_decode=bool(compact_decode),
                fast_load=bool(fast_load),
                cutlass_ffn=bool(cutlass_ffn),
                cutlass_int8=bool(cutlass_int8),
                fast_fp16_encode=bool(fast_fp16_encode),
                fp16_attention=bool(fp16_attention),
                log_calls=bool(log_calls),
            )
            vae = build_comfy_vae(runtime)
            _VAE_CACHE[key] = vae
            logger.info("[H3VAE-PyOpt] loaded %s (%s, tile=%d, batch=%d)",
                        weights, dtype, decoder_tile_size, tile_batch)

        runtime = vae.first_stage_model
        if warmup != "none" and not getattr(runtime, "_warmed_up", False):
            try:
                runtime.warmup(int(warmup_frames), int(warmup_width),
                               int(warmup_height), mode=warmup)
                runtime._warmed_up = True
            except Exception as exc:  # noqa: BLE001 - warmup is best effort
                if (
                    getattr(runtime, "int8_decode", False)
                    or getattr(runtime, "int8_encode", False)
                    or getattr(runtime, "decode_fusions", False)
                    or getattr(runtime, "fast_fp16_encode", False)
                ):
                    raise RuntimeError(
                        "explicit optimized VAE warmup/compile failed; no fallback was applied"
                    ) from exc
                logger.warning("[H3VAE-PyOpt] warmup failed (%s: %s); the first "
                               "request will pay the compile cost",
                               type(exc).__name__, exc)
        return (vae,)


NODE_CLASS_MAPPINGS = {"H3VAEPyOptLoader": H3VAEPyOptLoader}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3VAEPyOptLoader": "MiniMax H3 VAE Load (PyTorch Optimized)",
}
