"""Compare H3 FP16 encoders on the same device and optional FP16 round trips."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from h3vae_runtime import H3VAEPyOptRuntime


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rgb", type=Path, required=True, help="torch.save RGB [1,3,T,H,W] in [0,1]"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--tile", type=int, default=672)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--roundtrip", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.benchmark_limit = 5
    models = {
        label: H3VAEPyOptRuntime(
            compile_decoder=args.roundtrip,
            compile_encoder=True,
            fast_load=True,
            fast_fp16_encode=(label == "B"),
            encoder_tile_size=args.tile,
            log_calls=False,
        ).eval()
        for label in "AB"
    }
    video = torch.load(args.rgb, weights_only=True, map_location="cpu")
    if video.ndim != 5 or tuple(video.shape[:2]) != (1, 3):
        parser.error("Expected RGB [1,3,T,H,W]")
    if args.frames is not None and not 1 <= args.frames <= video.shape[2]:
        parser.error("Requested frame count is outside the input")
    x = video[:, :, : args.frames].contiguous().cuda().float().mul_(2).sub_(1).half()
    if not torch.isfinite(x).all() or x.abs().max() > 1:
        parser.error("Expected finite pixels in [0,1]")
    refs = {}
    timings = []
    order = "ABBAABBAAB" if args.reverse else "ABABBAABBA"
    for label in order:
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        latent = models[label].encode(x)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated()
        warmup = label not in refs
        refs.setdefault(label, latent)
        stable = torch.equal(latent.view(torch.int32), refs[label].view(torch.int32))
        if not stable or not torch.isfinite(latent).all():
            raise RuntimeError(f"Unstable or nonfinite output for {label}")
        timings.append(
            {
                "profile": label,
                "seconds": elapsed,
                "warmup": warmup,
                "peak_bytes": peak,
                "extra_bytes": peak - baseline,
                "stable": stable,
            }
        )
        del latent
    medians = {
        label: statistics.median(
            t["seconds"] for t in timings if not t["warmup"] and t["profile"] == label
        )
        for label in "AB"
    }
    a, b = refs["A"], refs["B"]
    d = a - b
    record = {
        "input_shape": list(x.shape),
        "tile": args.tile,
        "order": order,
        "medians": medians,
        "measurements": timings,
        "max_abs": d.abs().max().item(),
        "mae": d.abs().mean().item(),
        "relative_l2": (d.norm() / a.norm().clamp_min(1e-20)).item(),
        "differing_elements": int((a.view(torch.int32) != b.view(torch.int32)).sum()),
    }
    if args.roundtrip:

        def decode(z):
            return models["A"].decode(
                z.half().contiguous(memory_format=torch.channels_last_3d)
            )

        diff = (decode(a) - decode(b)).abs()
        if not torch.isfinite(diff).all():
            raise RuntimeError("Nonfinite RGB")
        record["rgb_mae"] = diff.mean().item()
        record["rgb_max_abs"] = diff.max().item()
        if diff.max().item() != 0:
            record["rgb_psnr_db"] = (-10 * torch.log10(diff.square().mean())).item()
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps(medians), "latent max abs", record["max_abs"])


if __name__ == "__main__":
    main()
