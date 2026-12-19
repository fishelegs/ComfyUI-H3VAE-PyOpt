"""Opt-in SM120 INT8 decoder for full batches of four H3 tiles."""

import copy

import torch
from torch import Tensor, nn

from .int8_attention_quant import _quantizer, quantize_attention
from .int8_ffn_up_fused import _kernels, validate_prequantized
from .int8_norm1_quant import _produce_norm1, _validate_residual_qkv
from .int8_norm_quant import residual_quant
from .int8_swiglu_fused import _prequantized_linear, prequantized_linear

_ROWS = 4 * 1797
_CHUNK = 3712
_PER_BLOCK = 16


def _up_tiles(size):
    """Return row offset, count, BM, BN, BK and pipeline stages for FFN-up."""
    # 7188 = 3712 + 3456 + 20. Avoid padding the final 20 rows to 128
    # for both halves of the 16384-column gate and up projection.
    full = size // 128 * 128
    if full:
        yield 0, full, 128, 64, 64, 3
    if size > full:
        yield full, size - full, 32, 128, 128, 3


def _ffn(q, scales, up, up_scales, up_bias, down, down_scales, down_bias):
    """Finish each group of rows before reusing the same scratch tensors."""
    validate_prequantized(q, scales, up, up_scales, up_bias)
    if q.shape[0] != _ROWS or down.shape != (2048, 8192):
        raise ValueError("Unexpected H3 INT8 FFN shape")
    output = q.new_empty((_ROWS, 2048), dtype=torch.float16)
    act = q.new_empty((_CHUNK, 8192), dtype=torch.float16)
    hidden = q.new_empty((_CHUNK, 8192))
    hidden_scales = scales.new_empty((_CHUNK, 1))
    producer = _kernels()[0]
    for start in range(0, _ROWS, _CHUNK):
        size = min(_CHUNK, _ROWS - start)
        for offset, count, bm, bn, bk, stages in _up_tiles(size):
            grid = ((count + bm - 1) // bm * (8192 // bn),)
            producer[grid](
                q[start + offset :],
                up,
                scales[start + offset :],
                up_scales,
                up_bias,
                act[offset:],
                count,
                8192,
                2048,
                bm,
                bn,
                bk,
                True,
                1,
                num_warps=4,
                num_stages=stages,
                enable_fp_fusion=False,
            )
        _quantizer()[(size,)](
            act, hidden, hidden_scales, 8192, num_warps=8, enable_fp_fusion=False
        )
        _prequantized_linear(
            hidden[:size],
            hidden_scales[:size],
            down,
            down_scales,
            down_bias,
            output[start : start + size],
        )
    return output.view(4, 1797, 2048)


def _block(h, prev, gate, cos, sin, weights):
    (
        norm,
        qw,
        qs,
        qb,
        proj,
        ps,
        pb,
        scale1,
        norm2,
        up,
        us,
        ub,
        down,
        ds,
        db,
        scale2,
    ) = weights
    _validate_residual_qkv(h, prev, gate, norm, qw, qs, qb)
    q, scales, _ = _produce_norm1(h, prev, gate, norm)
    qkv = torch.ops.h3vae_cutlass.qkv(q, scales, qw, qs, qb, cos, sin)
    y = torch.ops.h3vae_cutlass.attention(qkv)
    del qkv
    attn = prequantized_linear(*quantize_attention(y), proj, ps, pb).view_as(h)
    del y
    h, q, scales = residual_quant(h, attn, scale1, norm2, 1.0e-5, 8)
    return h, _ffn(q, scales, up, us, ub, down, ds, db), scale2


# One opaque span avoids a deeply nested dependency graph in Inductor.
# The original entry block and final normalization stay in the compiled graph.
@torch.library.custom_op("h3vae_int8::cutlass_blocks", mutates_args=())
def cutlass_blocks(
    h: Tensor,
    prev: Tensor,
    gate: Tensor,
    cos: Tensor,
    sin: Tensor,
    weights: list[Tensor],
) -> tuple[Tensor, Tensor]:
    if len(weights) != 35 * _PER_BLOCK or not h.is_cuda or torch.is_grad_enabled():
        raise ValueError("Expected 35 H3 blocks in CUDA inference mode")
    with torch.cuda.device(h.device):
        # The norm1 producer writes the residual. Keep the caller's input intact.
        h = h.clone()
        for start in range(0, len(weights), _PER_BLOCK):
            h, prev, gate = _block(
                h, prev, gate, cos, sin, weights[start : start + _PER_BLOCK]
            )
    return h, prev


@cutlass_blocks.register_fake
def _fake(h, prev, gate, cos, sin, weights):
    return torch.empty_like(h), torch.empty_like(h)


def _parameters_for(block):
    attn = block.attn.original
    weights = [block.norm1.weight]
    for linear in (attn.to_qkv, attn.to_out):
        weights.extend((linear.qweight, linear.weight_scale, linear.bias))
    weights.extend((block.scale1, block.norm2.weight))
    for linear in (block.ff.w1, block.ff.w2):
        weights.extend((linear.qweight, linear.weight_scale, linear.bias))
    weights.append(block.scale2)
    return weights


class CutlassBlocks(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        for block in blocks:
            a = block.attn.original
            if (
                block.attn.rows != 8
                or a.heads != 32
                or a.dim_head != 64
                or a.norm_q.eps != 1.0e-5
                or a.norm_k.eps != 1.0e-5
                or any(w is None for w in _parameters_for(block))
            ):
                raise ValueError(
                    "cutlass_int8 requires biased H3 linears and the standard QK norms"
                )

    def forward(self, states, rotary_pos_emb=None, pack_info=None):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("cutlass_int8 requires inference mode")
        if not isinstance(states, tuple) or pack_info or rotary_pos_emb is None:
            # Partial tile batches and other shapes retain the original INT8 blocks.
            for block in self.blocks:
                states = block(states, rotary_pos_emb, pack_info)
            return states
        weights = []
        for block in self.blocks:
            weights.extend(_parameters_for(block))
        h, out = cutlass_blocks(*states, *rotary_pos_emb, weights)
        return h, out, self.blocks[-1].scale2


def _full_batch_view(decoder):
    if (
        not getattr(decoder, "_h3vae_norm1_quant_enabled", False)
        or len(decoder.transformer_blocks) != 36
        or decoder.training
        or decoder.t_causal
    ):
        raise ValueError("cutlass_int8 requires the unmasked H3 norm1 decoder")
    # Only the container differs. The original decoder remains the sole
    # registered owner of all weights and buffers, including after offload.
    view = copy.copy(decoder)
    view._modules = decoder._modules.copy()
    first, *rest = decoder.transformer_blocks
    view.transformer_blocks = nn.ModuleList([first, CutlassBlocks(rest).eval()])
    return view


class CutlassDecoder(nn.Module):
    """Choose the compiled graph before entering the transformer."""

    def __init__(self, decoder, mode):
        super().__init__()
        full = _full_batch_view(decoder)
        self.original = torch.compile(decoder, mode=mode, dynamic=False)
        self._full_forward = torch.compile(full.forward, mode=mode, dynamic=False)
        self.out_channels = getattr(decoder.config, "out_channels", 3)
        self.eval()

    def forward(self, x):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("cutlass_int8 requires inference mode")
        if x.ndim == 5 and x.shape[0] == 4 and x.shape[2:] == (7, 16, 16):
            return self._full_forward(x)
        return self.original(x)
