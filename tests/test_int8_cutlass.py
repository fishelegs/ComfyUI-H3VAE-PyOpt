"""SM120 H3 INT8 QKV tests. Set H3VAE_TEST_CUTLASS=1 to opt in."""

import inspect
import os
import unittest
from unittest.mock import Mock, patch

import torch

from h3vae_runtime import H3VAEPyOptRuntime
from opt.cutlass_ffn import load_cutlass_qkv


class Int8CutlassOptions(unittest.TestCase):
    @torch.inference_mode()
    def test_original_graph_for_tail_and_other_shapes(self):
        from opt.int8_cutlass import CutlassDecoder

        fast, original = Mock(), Mock()
        model = CutlassDecoder.__new__(CutlassDecoder)
        torch.nn.Module.__init__(model)
        model._full_forward = fast
        model.original = original
        model.eval()
        for b in range(1, 5):
            z = torch.empty((b, 24, 7, 16, 16), device="meta")
            self.assertIs(model(z), (fast if b == 4 else original).return_value)
        self.assertIs(
            model(torch.empty((4, 24, 7, 12, 14), device="meta")), original.return_value
        )
        self.assertEqual(original.call_count, 4)
        fast.assert_called_once()

    def test_guard(self):
        self.assertIs(
            inspect.signature(H3VAEPyOptRuntime).parameters["cutlass_int8"].default,
            False,
        )
        params = {
            "cutlass_int8": True,
            "int8_decode": True,
            "decode_fusions": True,
            "tile_batch": 4,
        }
        with patch("h3vae_runtime._load_klvae_core") as factory:
            for bad in (
                {"int8_decode": False},
                {"decode_fusions": False},
                {"tile_batch": 2},
                {"decoder_tile_size": 368},
                {"qk_rows": 16},
            ):
                with self.assertRaisesRegex(ValueError, "cutlass_int8"):
                    H3VAEPyOptRuntime(**(params | bad))
            with (
                patch.dict(os.environ, {"MINIMAX_H3_TORCH_SDPA_BACKEND": "math"}),
                self.assertRaisesRegex(ValueError, "SDPA"),
            ):
                H3VAEPyOptRuntime(**params)
            factory.assert_not_called()


@unittest.skipUnless(
    os.environ.get("H3VAE_TEST_CUTLASS") == "1", "Opt-in SM120 CUDA build"
)
class Int8CutlassGpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_cutlass_qkv()
        load_cutlass_qkv()

    @torch.inference_mode()
    def test_qkv_on_current_stream(self):
        import comfy_kitchen as ck

        from h3vae_runtime import _import_opt_modules
        from opt.int8_swiglu_fused import prequantized_linear

        _import_opt_modules()
        from decoder_fused_qk_rope import qk_rope

        g = torch.Generator(device="cuda").manual_seed(47)

        def half(*shape):
            return torch.randn(*shape, generator=g, device="cuda", dtype=torch.float16)

        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            x, s = ck.quantize_int8_rowwise(half(7188, 2048), stochastic_rounding=0)
            w, sw = ck.quantize_int8_rowwise(
                half(6144, 2048) * 0.02, stochastic_rounding=0
            )
            b, c, t = half(6144), half(4, 1797, 1, 48), half(4, 1797, 1, 48)
            args = (x, s.reshape(-1, 1), w, sw.flatten(), b)
            qkv = prequantized_linear(*args).view(4, 1797, 6144)
            q, k = qk_rope(qkv, c, t, 32, 1.0e-5, 8)
            v = qkv.view(4, 1797, 32, 192)[..., 128:]
            out = torch.ops.h3vae_cutlass.qkv(*args, c, t)
            for a, ref in zip(out, (q, k, v)):
                self.assertTrue(torch.equal(a.view(torch.int16), ref.view(torch.int16)))
            for bad in (c.float(), c[1:], c.cpu(), half(c.numel() + 1)[1:].view_as(c)):
                with self.assertRaises(RuntimeError):
                    torch.ops.h3vae_cutlass.qkv(*args, bad, t)
        stream.synchronize()

    @torch.inference_mode()
    def test_quantization(self):
        import comfy_kitchen as ck

        from opt.int8_attention_quant import _quantizer, quantize_attention
        from opt.int8_ffn_up_fused import _kernels

        gen = torch.Generator(device="cuda").manual_seed(48)
        for width in (2048, 8192):
            x = torch.randn(7188, width, device="cuda", dtype=torch.half, generator=gen)
            x[0].zero_()
            x[1].fill_(2.0**-24)
            x[2].fill_(65504.0)
            x[3, :4] = torch.tensor(
                [float("nan"), float("inf"), -float("inf"), 0.0], device="cuda"
            )
            if width == 2048:
                ref, rs = ck.quantize_int8_rowwise(
                    x.nan_to_num(0.0), stochastic_rounding=0
                )
                q, s = quantize_attention(x.view(4, 1797, 32, 64))
            else:
                q = x.new_empty(x.shape, dtype=torch.int8)
                s = x.new_empty((7188, 1), dtype=torch.float32)
                ref, rs = torch.empty_like(q), torch.empty_like(s)
                _kernels()[1][(7188,)](
                    x, ref, rs, width, width, num_warps=8, enable_fp_fusion=False
                )
                _quantizer()[(7188,)](
                    x, q, s, width, num_warps=8, enable_fp_fusion=False
                )
            self.assertTrue(torch.equal(q, ref))
            self.assertTrue(torch.equal(s.flatten(), rs.flatten()))
