"""Lazy, opt-in CUDA build for the SM120 H3 FP16 decoder."""

import os
from pathlib import Path
from threading import Lock

import torch

_lock = Lock()
_loaded = False


def load_cutlass():
    global _loaded
    with _lock:
        if _loaded:
            return
        include = Path(os.getenv("H3_CUTLASS_INCLUDE", ""))
        if not include.is_absolute() or not (include / "cutlass/cutlass.h").is_file():
            raise RuntimeError(
                "Set H3_CUTLASS_INCLUDE to the absolute CUTLASS include directory"
            )
        from torch.utils.cpp_extension import load

        src = Path(__file__).resolve().parent / "csrc"
        load(
            name="h3vae_cutlass_sm120",
            sources=[str(src / f"swiglu.{ext}") for ext in ("cpp", "cu")],
            extra_include_paths=[str(include)],
            extra_cuda_cflags=["-O3", "-arch=sm_120a"],
            is_python_module=False,
        )

        @torch.library.register_fake("h3vae_cutlass::project")
        def fake(x, weight, bias):
            return x.new_empty((*x.shape[:-1], 8192))

        _loaded = True
