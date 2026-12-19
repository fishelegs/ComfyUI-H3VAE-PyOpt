"""Lazy, opt-in CUDA build for the SM120 H3 decoder."""

import os
from pathlib import Path
from threading import Lock

import torch

_lock = Lock()
_loaded = False
_qkv_loaded = False
_fp16_attention_loaded = False


def _build(kernel, name):
    include = Path(os.getenv("H3_CUTLASS_INCLUDE", ""))
    if not include.is_absolute() or not (include / "cutlass/cutlass.h").is_file():
        raise RuntimeError(
            "Set H3_CUTLASS_INCLUDE to the absolute CUTLASS include directory"
        )
    from torch.utils.cpp_extension import load

    src = Path(__file__).resolve().parent / "csrc"
    cuda_source = "qkv" if kernel == "fp16_attention" else kernel
    sources = [str(src / f"{kernel}.cpp"), str(src / f"{cuda_source}.cu")]
    flags = ["-O3", "-arch=sm_120a"]
    if cuda_source == "qkv":
        sources.append(str(src / "attention.cu"))
    if kernel == "fp16_attention":
        flags.append("-DH3_FP16_ATTENTION")
    load(
        name=name,
        sources=sources,
        extra_include_paths=[str(include)],
        extra_cuda_cflags=flags,
        is_python_module=False,
    )


def load_cutlass():
    global _loaded
    with _lock:
        if _loaded:
            return
        _build("swiglu", "h3vae_cutlass_sm120")

        @torch.library.register_fake("h3vae_cutlass::project")
        def fake(x, weight, bias):
            return x.new_empty((*x.shape[:-1], 8192))

        _loaded = True


def load_fp16_attention():
    global _fp16_attention_loaded
    with _lock:
        if _fp16_attention_loaded:
            return
        _build("fp16_attention", "h3vae_fp16_attention_sm120")

        @torch.library.register_fake("h3vae_cutlass::fp16_qkv")
        def fake_fp16_qkv(x, weight, bias, cosine, sine):
            return x.new_empty((3, x.shape[0], 1797, 32, 64))

        @torch.library.register_fake("h3vae_cutlass::fp16_attention")
        def fake_fp16_attention(qkv):
            return qkv.new_empty(qkv.shape[1:])

        _fp16_attention_loaded = True


def load_cutlass_qkv():
    global _qkv_loaded
    with _lock:
        if _qkv_loaded:
            return
        _build("qkv", "h3vae_cutlass_qkv_sm120")

        @torch.library.register_fake("h3vae_cutlass::qkv")
        def fake(x, scales, w, gain, bias, cosine, sine):
            return bias.new_empty((3, 4, 1797, 32, 64))

        @torch.library.register_fake("h3vae_cutlass::attention")
        def fake_attention(qkv):
            return qkv.new_empty((4, 1797, 32, 64))

        _qkv_loaded = True
