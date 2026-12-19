"""Fast initialization must preserve real nonpersistent buffers and strict checks."""

import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from h3vae_runtime import H3VAEPyOptRuntime, _EmptyOnMeta, _load_weights
from opt.fp16_swiglu_gemm import _launch_group


class FastLoadTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = str(Path(directory.name) / "weights.pt")
        self.original = torch.nn.Linear(17, 31).half()
        torch.save(self.original.state_dict(), self.path)

    def test_weights_and_transient_buffers(self):
        with _EmptyOnMeta():
            module = torch.nn.Linear(17, 31)
            module.register_buffer(
                "freq", torch.arange(8, dtype=torch.float32), persistent=False
            )
        self.assertTrue(module.weight.is_meta)
        self.assertFalse(torch.empty(1).is_meta)
        _load_weights(module, self.path, assign=True)
        self.assertTrue(torch.equal(module.freq, torch.arange(8, dtype=torch.float32)))
        for key, value in module.state_dict().items():
            self.assertEqual(value.dtype, torch.float16)
            self.assertTrue(torch.equal(value, self.original.state_dict()[key]))

    def test_uninitialized_buffer_rejected(self):
        with _EmptyOnMeta():
            module = torch.nn.Linear(17, 31)
            module.register_buffer("bad", torch.empty(8), persistent=False)
        with self.assertRaisesRegex(RuntimeError, "bad"):
            _load_weights(module, self.path, assign=True)

    def test_missing_weight_and_wrong_dtype(self):
        with _EmptyOnMeta():
            module = torch.nn.Linear(17, 31)
        torch.save({"weight": self.original.weight}, self.path)
        with self.assertRaisesRegex(RuntimeError, "missing"):
            _load_weights(module, self.path, assign=True)
        torch.save(self.original.double().state_dict(), self.path)
        with self.assertRaisesRegex(ValueError, "FP16 or FP32"):
            _load_weights(module, self.path, assign=True)

    def test_fast_load_is_opt_in(self):
        self.assertIs(
            inspect.signature(H3VAEPyOptRuntime).parameters["fast_load"].default, False
        )
        with patch("h3vae_runtime._import_opt_modules") as load_kernels:
            with self.assertRaisesRegex(ValueError, "safetensors"):
                H3VAEPyOptRuntime(weights_path=self.path, fast_load=True)
            with self.assertRaisesRegex(ValueError, "CUDA"):
                H3VAEPyOptRuntime(
                    weights_path="weights.safetensors", device="cpu", fast_load=True
                )
            load_kernels.assert_not_called()

    def test_fp16_launch_profile(self):
        config = (128, 64, 64, 4, 2)
        with (
            patch("torch.cuda.get_device_capability", return_value=(12, 0)),
            patch("torch.version.hip", None),
        ):
            self.assertEqual(_launch_group(8 * 1797, 8192, 2048, config, "cuda"), 128)
            self.assertEqual(_launch_group(4 * 1797, 8192, 2048, config, "cuda"), 8)
            self.assertEqual(
                _launch_group(8 * 1797, 8192, 2048, (128, 64, 32, 4, 4), "cuda"), 8
            )
        with patch("torch.cuda.get_device_capability", return_value=(9, 0)):
            self.assertEqual(_launch_group(8 * 1797, 8192, 2048, config, "cuda"), 8)
