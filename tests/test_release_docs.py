"""Keep published benchmark charts and the native API example reproducible."""

import json
import statistics
import unittest
from pathlib import Path
from xml.etree import ElementTree

from scripts.render_release_chart import DATA, chart

ROOT = Path(__file__).resolve().parents[1]


class ReleaseDocumentationTests(unittest.TestCase):
    def test_chart_uses_measured_medians(self):
        results = {}
        for run in json.loads(DATA.read_text(encoding="utf-8"))["runs"]:
            key = run["version"], run["profile"], run["stage"]
            self.assertNotIn(key, results)
            self.assertEqual(len(run["seconds"]), 3)
            self.assertEqual(run["median_s"], statistics.median(run["seconds"]))
            results[key] = run["seconds"]
        for lang, suffix in ((False, ""), (True, "_zh")):
            asset = ROOT / "docs" / "images" / f"release_latency{suffix}.svg"
            contents = asset.read_text(encoding="utf-8")
            ElementTree.fromstring(contents)
            self.assertEqual(contents, chart(results, lang))

    def test_native_profile(self):
        path = ROOT / "examples" / "minimal_h3vae_pyopt_int8_native_prompt.json"
        nodes = json.loads(path.read_text(encoding="utf-8"))["prompt"]
        loader = nodes["1"]["inputs"]
        for key in ("int8_decode", "decode_fusions", "cutlass_int8", "compile_decoder"):
            self.assertTrue(loader[key])
        for key in ("int8_encode", "cutlass_ffn", "compact_decode", "fast_linear"):
            self.assertFalse(loader.get(key, False))
        self.assertEqual((loader["tile_batch"], loader["decoder_tile_size"]), (4, 256))
        self.assertEqual(nodes["3"]["inputs"]["vae"], ["1", 0])
        self.assertEqual(
            nodes["2"]["inputs"], {"width": 672, "height": 672, "length": 243}
        )
