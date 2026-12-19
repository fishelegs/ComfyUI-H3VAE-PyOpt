"""Compare the H3 256px decoder with 64px and 48px minimum overlap."""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch

from h3vae_runtime import H3VAEPyOptRuntime


def compare(out, ref):
    d = out - ref
    mse = d.square().mean((0, 1, 3, 4))

    def psnr(v):
        return -10 * math.log10(v) if v else None

    return {
        "mae": d.abs().mean().item(),
        "max_abs": d.abs().max().item(),
        "psnr_db": psnr(mse.mean().item()),
        "worst_frame_psnr_db": psnr(mse.max().item()),
        "temporal_delta_mae": d.diff(dim=2).abs().mean().item(),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latent", type=Path, required=True)
    parser.add_argument("--denormalized", action="store_true")
    parser.add_argument("--int8-decode", action="store_true")
    parser.add_argument("--decode-fusions", action="store_true")
    parser.add_argument("--runs", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("at least one pair is required")
    z = torch.load(args.latent, map_location="cpu", weights_only=True).cuda()
    if (
        z.ndim != 5
        or z.shape[:2] != (1, 24)
        or z.shape[2] < 7
        or z.shape[3:] != (42, 42)
    ):
        parser.error("use a 672x672 video latent [1,24,T,42,42] with T >= 7")
    models = {}
    for name, batch in (("standard", 4), ("compact", 3)):
        models[name] = H3VAEPyOptRuntime(
            tile_batch=batch,
            compact_decode=name == "compact",
            compile_encoder=False,
            log_calls=False,
            decode_fusions=args.decode_fusions,
            int8_decode=args.int8_decode,
        ).eval()
    if args.denormalized:
        r = models["standard"]
        z = (z.float() - r.latents_mean.float()) / r.latents_std.float()
    z = z.half().contiguous(memory_format=torch.channels_last_3d)
    references = {name: model.decode(z) for name, model in models.items()}
    if not all(torch.isfinite(y).all() for y in references.values()):
        raise RuntimeError("nonfinite warmup")
    report = {
        "int8_decode": args.int8_decode,
        "decode_fusions": args.decode_fusions,
        "latent": list(z.shape),
        "standard": [],
        "compact": [],
        "peak_extra_bytes": dict.fromkeys(models, 0),
        "difference": compare(references["compact"], references["standard"]),
    }
    print(report, flush=True)
    for i in range(args.runs):
        for name in reversed(models) if i % 2 else models:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start_bytes = torch.cuda.memory_allocated()
            t = time.perf_counter()
            out = models[name].decode(z)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t
            peak = torch.cuda.max_memory_allocated() - start_bytes
            if not torch.equal(out, references[name]):
                raise RuntimeError(f"unstable {name} decode")
            del out
            report[name].append(elapsed)
            report["peak_extra_bytes"][name] = max(
                peak, report["peak_extra_bytes"][name]
            )
            print(i, name, elapsed, flush=True)
    report["speedup"] = statistics.median(report["standard"]) / statistics.median(
        report["compact"]
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
