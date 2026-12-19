"""Compare two independent FP16 or fused INT8 H3 decoders on one GPU."""

import argparse
import json
import statistics
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

from h3vae_runtime import H3VAEPyOptRuntime
from opt.fp16_swiglu_gemm import FusedFP16FFN


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--latent",
        required=True,
        type=Path,
        help="Raw unnormalized tensor saved with torch.save",
    )
    parser.add_argument("--tile-batch", type=int, default=2, choices=(2, 4, 8))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--reverse", action="store_true", help="Time the baseline first"
    )
    parser.add_argument(
        "--int8", action="store_true", help="Compare the INT8 QKV pipeline at batch 4"
    )
    args = parser.parse_args()
    if args.int8 and args.tile_batch != 4:
        parser.error("--int8 requires --tile-batch 4")
    models = {}
    baseline = "int8" if args.int8 else "triton"
    for name in (baseline, "cutlass"):
        native = name == "cutlass"
        model = H3VAEPyOptRuntime(
            compile_encoder=False,
            fast_load=True,
            log_calls=False,
            tile_batch=args.tile_batch,
            decode_fusions=True,
            int8_decode=args.int8,
            cutlass_int8=native and args.int8,
            cutlass_ffn=native and not args.int8,
        ).eval()
        if args.int8:
            from opt.int8_cutlass import CutlassDecoder

            count = sum(
                isinstance(m, CutlassDecoder) for m in model.core.decoder.modules()
            )
            if (
                count != int(native)
                or not model.int8_decode
                or model.cutlass_int8 != native
            ):
                raise RuntimeError("Unexpected INT8 decoder configuration")
        else:
            count = sum(
                isinstance(m, FusedFP16FFN) for m in model.core.decoder.modules()
            )
            if count != 36 or model.cutlass_ffn != native:
                raise RuntimeError(f"Unexpected fused FFN configuration, count {count}")
        models[name] = model
    v = torch.load(args.latent, map_location="cpu", weights_only=True).cuda().float()
    if v.ndim != 5 or v.shape[:2] != (1, 24):
        raise ValueError("Expected raw H3 BCTHW latent")
    z = (
        ((v - model.latents_mean.float()) / model.latents_std.float())
        .half()
        .contiguous(memory_format=torch.channels_last_3d)
    )
    names = {"A": baseline, "P": "cutlass"}
    report = {
        "latent": list(z.shape),
        "tile_batch": args.tile_batch,
        "order": "APPAPAAP" if args.reverse else "PAAPAPPA",
        "warmup_native_calls": {},
        "peak_extra_bytes": {},
        baseline: [],
        "cutlass": [],
    }
    op_name = "qkv" if args.int8 else "project"
    op = getattr(torch.ops.h3vae_cutlass, op_name)

    def counted(*args):
        nonlocal calls
        calls += 1
        return op(*args)

    for i, key in enumerate("AP" + report["order"]):
        name = names[key]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        mem = torch.cuda.memory_allocated()
        calls = 0
        check = (
            patch.object(torch.ops.h3vae_cutlass, op_name, counted)
            if i < 2
            else nullcontext()
        )
        with check:
            start = time.perf_counter()
            y = models[name].decode(z)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
        if i < 2:
            if bool(calls) != (key == "P"):
                raise RuntimeError(f"Unexpected native calls for {name}: {calls}")
            report["warmup_native_calls"][name] = calls
        peak = torch.cuda.max_memory_allocated() - mem
        if i == 0:
            ref = y
            if not torch.isfinite(ref).all():
                raise RuntimeError("Nonfinite reference")
        if not torch.equal(ref.view(torch.int32), y.view(torch.int32)):
            raise RuntimeError(
                f"RGB mismatch for {name}, max abs {(ref - y).abs().max().item()}"
            )
        if i >= 2:
            report[name].append(seconds)
            report["peak_extra_bytes"][name] = max(
                peak, report["peak_extra_bytes"].get(name, 0)
            )
        print(i, name, seconds, peak, flush=True)
        del y
    report["speedup"] = statistics.median(report[baseline]) / statistics.median(
        report["cutlass"]
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
