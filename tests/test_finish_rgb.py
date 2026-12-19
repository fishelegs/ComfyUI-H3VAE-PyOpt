import unittest

import torch

from h3vae_runtime import _finish_rgb


class FinishRGBTests(unittest.TestCase):
    @torch.inference_mode()
    def test_exact_with_and_without_destination(self):
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
        mean = torch.tensor([0.485, 0.456, 0.406]).view_as(std)
        for dtype in (torch.float16, torch.float32):
            x = (
                torch.linspace(-4, 4, 504, dtype=dtype)
                .view(1, 3, 4, 6, 7)
                .transpose(-1, -2)
            )
            original = x.clone()
            ref = (x.float() * std + mean).clamp_(0, 1)
            for dst in (None, torch.empty(ref.shape)):
                actual = _finish_rgb(x, std, mean, dst)
                if dst is not None:
                    self.assertIs(actual, dst)
                self.assertTrue(
                    torch.equal(actual.view(torch.int32), ref.view(torch.int32))
                )
                self.assertTrue(torch.equal(x, original))
