"""FP16 SDPA sanitization and rowwise INT8 quantization for the H3 decoder."""

from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _quantizer():
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def quantize(X, Q, S, WIDTH: tl.constexpr):
        row = tl.program_id(0)
        idx = row * WIDTH + tl.arange(0, WIDTH)
        value = tl.load(X + idx).to(tl.float32)
        # Preserve the external attention module's nan_to_num(0) semantics.
        if WIDTH == 2048:
            value = tl.where(
                value != value, 0.0, tl.maximum(-65504.0, tl.minimum(65504.0, value))  # noqa: PLR0124
            )
        scale = tl.maximum(tl.max(tl.abs(value), axis=0) * (1.0 / 127.0), 1.0e-30)
        denominator = scale.to(tl.float16).to(tl.float32)
        # Both operands are FP16. Round the reciprocal to FP32 once per
        # row, then preserve the FP16 rounding before integer conversion.
        reciprocal = tl.div_rn(1.0, denominator)
        rounded = (value * reciprocal).to(tl.float16).to(tl.float32)
        out = libdevice.nearbyint(rounded)
        out = tl.where(out != out, -128.0, out)  # noqa: PLR0124
        out = tl.minimum(127.0, tl.maximum(-128.0, out))
        tl.store(Q + idx, out.to(tl.int8))
        tl.store(S + row, scale)

    return quantize


def quantize_attention(y):
    if (
        not y.is_cuda
        or y.shape != (4, 1797, 32, 64)
        or y.dtype != torch.float16
        or not y.is_contiguous()
        or y.is_neg()
        or torch.is_grad_enabled()
    ):
        raise ValueError(
            "Expected contiguous CUDA FP16 [4,1797,32,64] attention in inference mode"
        )
    q = y.new_empty((7188, 2048), dtype=torch.int8)
    scales = y.new_empty((7188, 1), dtype=torch.float32)
    with torch.cuda.device(y.device):
        _quantizer()[(7188,)](y, q, scales, 2048, num_warps=4, enable_fp_fusion=False)
    return q, scales
