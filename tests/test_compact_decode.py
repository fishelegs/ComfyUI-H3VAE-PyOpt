import inspect
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from h3vae_runtime import H3VAEPyOptRuntime, _configure_decoder_tiles


class CompactDecodeTests(unittest.TestCase):
    def test_default_and_layout(self):
        self.assertIs(
            inspect.signature(H3VAEPyOptRuntime).parameters["compact_decode"].default,
            False,
        )
        core = SimpleNamespace(
            vae_ratio=16, decoder_tile_overlap_min=64, tile_overlap_min=64
        )
        split = H3VAEPyOptRuntime._split_encoder_tiles
        for compact, starts in [(False, [0, 128, 272, 416]), (True, [0, 208, 416])]:
            _configure_decoder_tiles(core, 256, compact)
            overlap = core.decoder_tile_overlap_min
            self.assertEqual(split(672, core.decoder_tile_size, overlap, 16)[0], starts)
            self.assertEqual(core.tile_overlap_min, 64)
            self.assertEqual(split(768, 256, overlap, 16), split(768, 256, 64, 16))

    def test_rejects_mismatched_config(self):
        for tile, ratio, original in [(272, 16, 64), (256, 8, 64), (256, 16, 32)]:
            core = SimpleNamespace(vae_ratio=ratio, decoder_tile_overlap_min=original)
            with self.assertRaisesRegex(ValueError, "compact_decode"):
                _configure_decoder_tiles(core, tile, True)
            self.assertEqual(core.decoder_tile_overlap_min, original)

    def test_loader_has_separate_cache_entries(self):
        with patch.dict(sys.modules, {"folder_paths": SimpleNamespace()}):
            import h3vae_nodes as nodes
        loader = nodes.H3VAEPyOptLoader()
        options = loader.INPUT_TYPES()
        self.assertIs(options["optional"]["compact_decode"][1]["default"], False)
        self.assertEqual(options["required"]["tile_batch"][1]["default"], 2)
        self.assertEqual(options["required"]["tile_batch"][1]["max"], 16)
        self.assertIs(options["optional"]["fp16_attention"][1]["default"], False)
        params = {
            name: spec[1]["default"] for name, spec in options["required"].items()
        }
        params.update(weights_path="example", warmup="none")
        with (
            patch.multiple(
                nodes,
                _VAE_CACHE={},
                torch=Mock(),
                build_comfy_vae=lambda r: SimpleNamespace(first_stage_model=r),
            ),
            patch.object(nodes, "H3VAEPyOptRuntime") as create,
        ):
            first = loader.load(**params)[0]
            kernel = loader.load(**params, decode_fusions=True, cutlass_ffn=True)[0]
            self.assertIsNot(kernel, first)
            self.assertTrue(create.call_args.kwargs["cutlass_ffn"])
            int8 = params | {"tile_batch": 4, "decode_fusions": True, "int8_decode": True}
            control = loader.load(**int8)[0]
            native = loader.load(**int8, cutlass_int8=True)[0]
            self.assertIsNot(control, native)
            self.assertTrue(create.call_args.kwargs["cutlass_int8"])
            self.assertIs(loader.load(**int8)[0], control)
            fast = loader.load(**params, fast_load=True)[0]
            self.assertIsNot(fast, first)
            self.assertTrue(create.call_args.kwargs["fast_load"])
            second = loader.load(**params, compact_decode=True)[0]
            self.assertIsNot(first, second)
            self.assertIs(loader.load(**params)[0], first)
            self.assertEqual(
                [c.kwargs["compact_decode"] for c in create.call_args_list],
                [False, False, False, False, False, True],
            )
            fp16 = params | {"tile_batch": 4, "decode_fusions": True, "cutlass_ffn": True}
            sdpa = loader.load(**fp16)[0]
            native_fp16 = loader.load(**fp16, fp16_attention=True)[0]
            self.assertIsNot(sdpa, native_fp16)
            self.assertTrue(create.call_args.kwargs["fp16_attention"])
            self.assertIs(loader.load(**fp16)[0], sdpa)
