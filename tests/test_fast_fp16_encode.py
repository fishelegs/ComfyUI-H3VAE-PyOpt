"""Contracts for the opt-in causal FP16 video encoder."""

import inspect
import os
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from h3vae_runtime import H3VAEPyOptRuntime
from opt.encoder_staged_batch import encode_staged


class FastFP16Options(unittest.TestCase):
    def test_preflight_and_default(self):
        self.assertIs(
            inspect.signature(H3VAEPyOptRuntime).parameters["fast_fp16_encode"].default,
            False,
        )
        with patch("h3vae_runtime._import_opt_modules") as load:
            for kwargs in (
                {"int8_encode": True},
                {"dtype": torch.bfloat16},
                {"compile_encoder": False},
            ):
                with self.assertRaisesRegex(ValueError, "fast_fp16_encode"):
                    H3VAEPyOptRuntime(fast_fp16_encode=True, **kwargs)
            with self.assertRaisesRegex(RuntimeError, "SM120"):
                H3VAEPyOptRuntime(fast_fp16_encode=True, device="cpu")
            load.assert_not_called()

    def test_only_last_clip_is_shortened(self):
        # A causal stand-in keeps input positions 0,4,8,12,16 in each
        # independent clip. Only 0,4 survive in the last clip.
        for batch in (1, 2, 4):
            for frames in (2, 5, 17, 18, 22, 39, 56, 73, 124, 243):
                x = torch.arange(frames, dtype=torch.float32).reshape(1, 1, -1, 1, 1)
                lengths = []

                def prefix(v, lengths=lengths):
                    lengths.append(v.shape[2])
                    return F.pad(v, (0, 0, 0, 0, 0, 17 - v.shape[2]))

                def run(short, x=x, batch=batch, prefix=prefix):
                    return encode_staged(
                        x,
                        prefix,
                        lambda v: v[:, :, ::4],
                        clip_length=17,
                        token_drop=3,
                        batch_size=batch,
                        cut=2,
                        short_tail=short,
                    )

                ref = run(False)
                n = (frames + 16) // 17
                self.assertEqual(lengths, [17] * n)
                lengths.clear()
                self.assertTrue(torch.equal(ref, run(True)))
                self.assertEqual(lengths, [17] * (n - 1) + [5])

    def test_no_other_token_schedule(self):
        with self.assertRaisesRegex(ValueError, "Short final"):
            encode_staged(
                torch.zeros(1, 3, 17, 16, 16),
                None,
                None,
                clip_length=17,
                token_drop=0,
                batch_size=4,
                cut=2,
                short_tail=True,
            )


@unittest.skipUnless(os.environ.get("H3VAE_TEST_CUDA") == "1", "opt-in CUDA test")
class FastFP16Kernels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            12,
            0,
        ):
            raise unittest.SkipTest("Requires SM120")
        from h3vae_runtime import _import_opt_modules

        _import_opt_modules()

    @torch.inference_mode()
    def test_split_matches_full_convolution(self):
        from encoder_fp16 import causal_conv_fp16

        gen = torch.Generator(device="cuda").manual_seed(98)
        for c in (128, 256):
            for depth in (5, 17):

                def sample(*shape):
                    # Exact tensor core products and sums on small integers.
                    t = torch.randint(-1, 2, shape, device="cuda", generator=gen)
                    return t.half().contiguous(memory_format=torch.channels_last_3d)

                x = sample(1, c, depth + 2, 10, 12)
                x[:, :, :2].zero_()
                w = sample(c, c, 3, 3, 3)
                out = causal_conv_fp16(x, w)
                self.assertTrue(out.is_contiguous(memory_format=torch.channels_last_3d))
                self.assertTrue(torch.equal(F.conv3d(x, w), out))

    @torch.inference_mode()
    def test_two_clip_suffix_matches_independent_calls(self):
        from encoder_fused_batched_norm import batched_temporal_norm_pack as pack

        gen = torch.Generator(device="cuda").manual_seed(11)
        x = torch.randn(
            (2, 256, 9, 32, 32), device="cuda", dtype=torch.half, generator=gen
        )
        x = x.contiguous(memory_format=torch.channels_last_3d)
        w, b = torch.randn((2, 256), device="cuda", dtype=x.dtype, generator=gen)
        for bias in (None, b):
            out = pack(x, bias, w, b, 1e-6)
            ref = torch.cat([pack(v, bias, w, b, 1e-6) for v in x.split(1)])
            self.assertTrue(torch.equal(out, ref))
