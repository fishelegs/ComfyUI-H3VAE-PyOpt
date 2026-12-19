import os
import unittest

import torch

from opt.encoder_pixels import prepare_pixels, supports_pixels


class EncoderPixelsTests(unittest.TestCase):
    @torch.inference_mode()
    def test_cpu_stays_on_reference(self):
        x = torch.ones(1, 3, 17, 32, 32)
        constant = torch.ones(1, 3, 1, 1, 1)
        self.assertFalse(supports_pixels(x, constant, constant, 17, torch.float16))

    @unittest.skipUnless(os.getenv("H3VAE_TEST_CUDA") == "1", "opt-in SM120 test")
    @torch.inference_mode()
    def test_normalization_pad_layout(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            12,
            0,
        ):
            self.skipTest("SM120 required")
        mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view_as(mean)
        generator = torch.Generator(device="cuda").manual_seed(42)
        for t in (2, 16, 17, 18, 34):
            x = torch.rand(1, 3, t, 35, 49, device="cuda", generator=generator) * 2 - 1
            for v in (
                x,
                x.half(),
                x.half().contiguous(memory_format=torch.channels_last_3d),
                x[..., 1:33, 2:34],
            ):
                self.assertTrue(supports_pixels(v, mean, std, 17, torch.float16))
                ref = (((v.float() + 1) * 0.5 - mean) / std).half()
                pad = (-t) % 17
                if pad:
                    ref = torch.cat(
                        [ref, ref[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2
                    )
                y = prepare_pixels(v, mean, std, 17)
                self.assertTrue(y.is_contiguous(memory_format=torch.channels_last_3d))
                self.assertTrue(torch.equal(y.view(torch.int16), ref.view(torch.int16)))
        for v in (x[:, :, :1], x.double(), x.expand(2, -1, -1, -1, -1)):
            self.assertFalse(supports_pixels(v, mean, std, 17, torch.float16))
