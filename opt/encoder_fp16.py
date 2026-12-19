"""Opt-in SM120 H3 FP16 encoder prefix. No checkpoint or spatial grid changes."""

import torch
import torch.nn.functional as F
from encoder_fused_norm_bias import bias_temporal_norm_pack
from encoder_fused_residual_pack import residual_downsample_pack
from encoder_staged_batch import EncoderPrefix


def _output(x, weight):
    _, _, d, h, w = x.shape
    return torch.empty(
        (1, weight.shape[0], d - 2, h - 2, w - 2),
        device=x.device,
        dtype=x.dtype,
        memory_format=torch.channels_last_3d,
    )


@torch.library.custom_op(
    "h3vae_encoder::causal_conv_fp16", mutates_args=(), device_types="cuda"
)
def causal_conv_fp16(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Unit stride on an already packed tensor with two leading zero planes."""
    c = x.shape[1]
    if (
        x.dtype != torch.float16
        or weight.dtype != x.dtype
        or weight.device != x.device
        or x.ndim != 5
        or x.shape[0] != 1
        or x.shape[2] not in (7, 19)
        or c not in (128, 256)
        or weight.shape != (c, c, 3, 3, 3)
    ):
        raise ValueError("Expected a packed H3 FP16 clip and matching 3x3x3 weights")
    y = _output(x, weight)

    def conv(a, b, target):
        # Place each temporal slab directly into one output allocation. Do
        # not change the caller's process-wide cuDNN settings.
        torch.ops.aten.cudnn_convolution.out(
            a,
            b,
            (0, 0, 0),
            (1, 1, 1),
            (1, 1, 1),
            1,
            torch.backends.cudnn.benchmark,
            torch.backends.cudnn.deterministic,
            torch.backends.cudnn.allow_tf32,
            out=target,
        )

    # With C=256 a one-plane filter can change cuDNN's reduction order.
    # Process the first two positions together with one zero plane instead.
    two = weight[:, :, 1:].contiguous(memory_format=torch.channels_last_3d)
    if c == 128:
        one = weight[:, :, 2:].contiguous(memory_format=torch.channels_last_3d)
        conv(x[:, :, 2:3], one, y[:, :, :1])
        conv(x[:, :, 2:4], two, y[:, :, 1:2])
    else:
        conv(x[:, :, 1:4], two, y[:, :, :2])
    conv(x[:, :, 2:], weight, y[:, :, 2:])
    return y


causal_conv_fp16.register_fake(_output)


def _project(x, layer):
    # Only split the two measured 672px prefix shapes. Other grids keep
    # full cuDNN filters and still benefit from the final-clip optimization.
    if layer.weight.shape[0] != layer.weight.shape[1] or x.shape[3:] != (
        (674, 674) if x.shape[1] == 128 else (338, 338)
    ):
        return F.conv3d(x, layer.weight)
    return causal_conv_fp16(x, layer.weight)


class FastFP16Prefix(EncoderPrefix):
    """Process the final five input frames needed by the last two H3 tokens."""

    def __init__(self, prefix, core):
        # Keep the same parameter names and the original tensors for offload.
        torch.nn.Module.__init__(self)
        self.conv_in = prefix.conv_in
        self.stages = prefix.stages
        if (
            (core.clip_length, core.token_drop, core.vae_ratio_t) != (17, 3, 4)
            or core.quant_conv.kernel_size != (1, 1, 1)
            or len(self.stages) != 2
            or self.stages[0].downsample.conv.stride != (1, 2, 2)
            or self.conv_in.stride != (1, 1, 1)
            or self.conv_in.bias is None
            or not hasattr(self.stages[1].block[-1], "down_weight")
        ):
            raise ValueError("fast_fp16_encode requires the H3 causal 17-frame encoder")
        for layer in core.encoder.modules():
            if not isinstance(layer, torch.nn.Conv3d) or layer.kernel_size[0] <= 1:
                continue
            if (
                not getattr(layer, "causal", False)
                or getattr(layer, "pad_mode_t", None) != "constant"
                or getattr(layer, "spatial_parallel", False)
            ):
                raise ValueError(
                    "fast_fp16_encode requires causal zero-padded convolutions"
                )
        for stage in self.stages:
            for block in stage.block:
                if block.first.stride != (1, 1, 1) or block.second.stride != (1, 1, 1):
                    raise ValueError("Unexpected H3 residual stride")

    def forward(self, x):
        if x.shape[2] == 1:
            return super().forward(x)
        if x.shape[2] not in (5, 17):
            raise ValueError("Expected 5 or 17 frames for the H3 prefix")
        # Keep the unrounded bias addition for the residual. Inductor can
        # otherwise materialize it in FP16 when compiling a short clip.
        h = F.conv3d(self.conv_in._apply_padding(x), self.conv_in.weight)
        h = h.float() + self.conv_in.bias.float().view(1, -1, 1, 1, 1)
        for stage in self.stages:
            for block in stage.block:
                first, second = block.first, block.second
                v = _project(first(h.half()), first)
                v = bias_temporal_norm_pack(
                    v,
                    first.bias,
                    second.norm_weight,
                    second.norm_bias,
                    second.eps,
                )
                v = _project(v, second)
                if hasattr(block, "down_weight"):
                    v = residual_downsample_pack(v, h, second.bias)
                    if x.shape[2] == 5:
                        # Restore the normal cuDNN downsample shape. The suffix
                        # is causal and outputs following token two are dropped.
                        v = F.pad(v, (0, 0, 0, 0, 0, 12))
                    h = F.conv3d(
                        v, block.down_weight, block.down_bias, stride=(2, 2, 2)
                    )
                else:
                    if block.shortcut is not None:
                        h = block.shortcut(h)
                    h = (
                        h.float()
                        + (v.float() + second.bias.view(1, -1, 1, 1, 1).float())
                    ).half()
            if hasattr(stage, "downsample"):
                h = stage.downsample(h)
        return h
