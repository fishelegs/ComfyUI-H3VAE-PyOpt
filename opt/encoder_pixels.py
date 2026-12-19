"""Normalize H3 encoder pixels and repeat the last frame into NTHWC storage."""

from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def normalize(
        X,
        MEAN,
        STD,
        Y,
        TOTAL,
        T,
        H: tl.constexpr,
        W: tl.constexpr,
        SC: tl.constexpr,
        ST: tl.constexpr,
        SH: tl.constexpr,
        SW: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        c = i % 3
        p = i // 3
        t = tl.minimum(p // (H * W), T - 1)
        offset = t * ST + ((p // W) % H) * SH + (p % W) * SW + c * SC
        x = tl.load(X + offset, i < TOTAL, other=0).to(tl.float32)
        x01 = (x + 1.0) * 0.5
        y = tl.div_rn(x01 - tl.load(MEAN + c), tl.load(STD + c))
        tl.store(Y + i, y, i < TOTAL)

    return normalize


def supports_pixels(x, mean, std, clip_length, dtype):
    """Only accelerate inference with ordinary FP32 RGB constants on SM120."""
    if (
        torch.is_grad_enabled()
        or not x.is_cuda
        or torch.version.hip is not None
        or x.ndim != 5
        or x.shape[:2] != (1, 3)
        or x.shape[2] <= 1
        or not x.numel()
        or x.is_neg()
        or dtype != torch.float16
        or x.dtype not in (torch.float16, torch.float32)
        or clip_length != 17
    ):
        return False
    if any(
        v.shape != (1, 3, 1, 1, 1)
        or not v.is_contiguous()
        or v.is_neg()
        or v.device != x.device
        or v.dtype != torch.float32
        for v in (mean, std)
    ):
        return False
    # Both the final block of output indices and all input offsets must fit int32.
    _, _, t, h, w = x.shape
    count = (t + (-t) % clip_length) * h * w * 3
    last = sum((n - 1) * s for n, s in zip(x.shape, x.stride()))
    return (
        count <= 2**31 - 1024
        and last < 2**31
        and torch.cuda.get_device_capability(x.device) == (12, 0)
    )


def prepare_pixels(x, mean, std, clip_length):
    """Call after supports_pixels. The staged encoder sees whole 17-frame clips."""
    import triton

    _, _, t, h, w = x.shape
    frames = t + (-t) % clip_length
    out = torch.empty(
        (1, 3, frames, h, w),
        dtype=torch.float16,
        device=x.device,
        memory_format=torch.channels_last_3d,
    )
    _kernel()[(triton.cdiv(out.numel(), 1024),)](
        x,
        mean,
        std,
        out,
        out.numel(),
        t,
        h,
        w,
        *x.stride()[1:],
        1024,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out
