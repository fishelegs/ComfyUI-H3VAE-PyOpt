"""Set H3VAE_TEST_CUTLASS=1 and H3_CUTLASS_INCLUDE to run native SM120 checks."""

import inspect
import os
import unittest
from unittest.mock import patch

import torch

from h3vae_runtime import H3VAEPyOptRuntime
from opt import cutlass_ffn
from opt.fp16_swiglu_gemm import fused_w1_swiglu, projection_backend, w1_swiglu


class CutlassOptions(unittest.TestCase):
    def test_explicit_fp16_fusion_only(self):
        self.assertIs(
            inspect.signature(H3VAEPyOptRuntime).parameters["cutlass_ffn"].default,
            False,
        )
        with patch("h3vae_runtime._load_klvae_core") as factory:
            for flags in ({}, {"decode_fusions": True, "int8_decode": True}):
                with self.assertRaisesRegex(ValueError, "cutlass_ffn"):
                    H3VAEPyOptRuntime(cutlass_ffn=True, **flags)
            with (
                patch("torch.cuda.get_device_capability", return_value=(9, 0)),
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.version.hip", None),
                self.assertRaisesRegex(RuntimeError, "SM120"),
            ):
                H3VAEPyOptRuntime(cutlass_ffn=True, decode_fusions=True)
            factory.assert_not_called()

    def test_headers_required_on_opt_in(self):
        with (
            patch.object(cutlass_ffn, "_loaded", False),
            patch.dict(os.environ, {"H3_CUTLASS_INCLUDE": ""}),
            self.assertRaisesRegex(RuntimeError, "H3_CUTLASS_INCLUDE"),
        ):
            cutlass_ffn.load_cutlass()


@unittest.skipUnless(
    os.environ.get("H3VAE_TEST_CUTLASS") == "1", "Opt-in SM120 CUDA build"
)
class CutlassCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cutlass_ffn.load_cutlass()
        cutlass_ffn.load_cutlass()

    @torch.inference_mode()
    def test_exact_tail_and_stream(self):
        gen = torch.Generator(device="cuda").manual_seed(42)

        def make(*shape):
            return torch.randn(
                *shape, generator=gen, device="cuda", dtype=torch.float16
            )

        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            w = make(16384, 2048) * 0.0125
            b = make(16384)
            for m in (1, 7, 127, 128, 129, 1797, 3594, 7188, 14376):
                x = make(1, m, 2048)
                ref = fused_w1_swiglu(x, w, b, (128, 64, 64, 4, 2))
                y = torch.ops.h3vae_cutlass.project(x, w, b)
                self.assertTrue(
                    torch.equal(ref.view(torch.int16), y.view(torch.int16)), m
                )
        stream.synchronize()

    @torch.inference_mode()
    def test_scoped_backend_does_not_leak(self):
        x = torch.ones((1, 2048), device="cuda", dtype=torch.float16)
        w = torch.zeros((16384, 2048), device="cuda", dtype=torch.float16)
        bias = torch.ones((16384,), device="cuda", dtype=torch.float16)

        def project():
            return w1_swiglu(x, w, bias, 128, 64, 64, 4, 2)

        op = torch.ops.h3vae_cutlass.project
        with patch.object(torch.ops.h3vae_cutlass, "project", wraps=op) as native:
            ref = project()
            with projection_backend(cutlass=True):
                with (
                    self.assertRaisesRegex(RuntimeError, "nested"),
                    projection_backend(cutlass=False),
                ):
                    project()
                    raise RuntimeError("nested")
                self.assertTrue(torch.equal(project(), ref))
            project()
            native.assert_called_once()

    @torch.inference_mode()
    def test_invalid_inputs(self):
        x, w, b = [
            torch.zeros(*s, device="cuda", dtype=torch.float16)
            for s in ((1, 2048), (16384, 2048), (16384,))
        ]
        bad = torch.empty(2049, device="cuda", dtype=torch.float16)[1:].view(1, 2048)
        for args in (
            (x.float(), w, b),
            (bad, w, b),
            (x, w[:8192], b),
            (x, w, b[:1]),
            (x, w, b.cpu()),
            (x[:0], w, b),
        ):
            with self.assertRaises(RuntimeError):
                torch.ops.h3vae_cutlass.project(*args)
