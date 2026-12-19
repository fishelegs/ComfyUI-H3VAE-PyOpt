"""Time one fresh Linux runtime load or compare the two FP16 B8 schedules."""

import argparse
import json
import resource
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import torch

from h3vae_runtime import H3VAEPyOptRuntime
from opt import fp16_swiglu_gemm as ffn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-load", action="store_true")
    parser.add_argument(
        "--latent",
        type=Path,
        help="Raw unnormalized 672px H3 tensor. Omit to measure load only.",
    )
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    load_only = args.latent is None
    start = time.perf_counter()
    model = H3VAEPyOptRuntime(
        tile_batch=4 if load_only else 8,
        int8_decode=load_only,
        decode_fusions=True,
        compile_encoder=False,
        log_calls=False,
        fast_load=args.fast_load,
    ).eval()
    torch.cuda.synchronize()
    report = {
        "fast_load": args.fast_load,
        "load_s": time.perf_counter() - start,
        "peak_host_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    if not load_only:
        report.update(compare(model, args.latent, args.reverse))
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report)


@torch.inference_mode()
def compare(model, latent, reverse):
    if (
        ffn._launch_group(8 * 1797, 8192, 2048, (128, 64, 64, 4, 2), model._device())
        != 128
    ):
        raise RuntimeError("This schedule comparison requires SM120")
    v = torch.load(latent, map_location="cpu", weights_only=True).cuda().float()
    if tuple(v.shape) != (1, 24, 72, 42, 42):
        raise ValueError("expected raw [1,24,72,42,42] latent")
    z = (
        ((v - model.latents_mean.float()) / model.latents_std.float())
        .half()
        .contiguous(memory_format=torch.channels_last_3d)
    )
    current = ffn._launch_group

    def run(key):
        with patch.object(
            ffn, "_launch_group", current if key == "B" else lambda *args: 8
        ):
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            out = model.decode(z)
            end.record()
            end.synchronize()
            return out, start.elapsed_time(end) / 1000

    ref, _ = run("A")
    if not torch.isfinite(ref).all():
        raise RuntimeError("nonfinite reference")
    order = "BAABABBA" if reverse else "ABBABAAB"
    times = {"A": [], "B": []}
    for i, key in enumerate("AB" + order):
        out, seconds = run(key)
        if not torch.equal(out.view(torch.int32), ref.view(torch.int32)):
            raise RuntimeError("FP32 RGB mismatch")
        del out
        if i >= 2:
            times[key].append(seconds)
    return {
        "order": order,
        "seconds": times,
        "speedup": statistics.median(times["A"]) / statistics.median(times["B"]),
    }


if __name__ == "__main__":
    main()
