"""Measure one release/profile in a fresh Python process. See version_benchmarks.md."""

import argparse
import hashlib
import importlib.metadata
import json
import statistics
import sys
import time
from pathlib import Path

import torch


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkout", required=True, type=Path)
    p.add_argument("--version", required=True)
    p.add_argument("--stage", choices=["encode", "decode"], required=True)
    p.add_argument(
        "--profile",
        required=True,
        choices=["fp16", "int8", "fusion-int8", "native-int8", "native-fp16"],
    )
    p.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Raw latent for decode or decoded [0,1] BCTHW RGB for encode",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--save-tensor", type=Path)
    args = p.parse_args()
    if args.stage == "encode" and args.profile not in ("fp16", "int8"):
        p.error("Fused and native profiles apply to decode only")
    if not (args.checkout / "h3vae_runtime.py").is_file():
        p.error("Expected a PyOpt checkout")
    return args


@torch.inference_mode()
def main():
    args = parse_args()
    sys.path.insert(0, str(args.checkout.resolve()))
    from h3vae_runtime import H3VAEPyOptRuntime

    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.benchmark_limit = 5
    enc = args.stage == "encode"
    int8 = args.profile.endswith("int8")
    settings = {
        "tile_batch": 4 if int8 and not enc else 2,
        "decoder_tile_size": 256,
        "encoder_tile_size": 672,
        "encoder_staged_batch": 4,
        "compile_encoder": enc,
        "compile_decoder": not enc,
        "log_calls": False,
    }
    ck = None
    if int8:
        settings["int8_" + args.stage] = True
        ck = importlib.metadata.version("comfy-kitchen")
    if args.profile.startswith(("fusion-", "native-")):
        settings["decode_fusions"] = True
    if args.profile.startswith("native-"):
        settings["cutlass_int8" if int8 else "cutlass_ffn"] = True
    model = H3VAEPyOptRuntime(**settings).eval()
    x = torch.load(args.input, map_location="cpu", weights_only=True).cuda().float()
    if enc:
        if x.shape != (1, 3, 243, 672, 672):
            raise ValueError("Expected 243 frames of 672 × 672 RGB")
        x = x.mul_(2).sub_(1).half()
        fn = model.encode
    else:
        if x.shape != (1, 24, 72, 42, 42):
            raise ValueError("Expected a raw 1 × 24 × 72 × 42 × 42 H3 latent")
        x = (x - model.latents_mean.float()) / model.latents_std.float()
        x = x.half().contiguous(memory_format=torch.channels_last_3d)
        fn = model.decode

    data = {
        "version": args.version,
        "stage": args.stage,
        "profile": args.profile,
        "settings": settings,
        "ck": ck,
        "warmup_s": [],
        "seconds": [],
        "peak_bytes": [],
        "same_as_warmup": [],
    }
    for i in range(5):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        y = fn(x)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated()
        if not torch.isfinite(y).all():
            raise RuntimeError("Non-finite output")
        if i < 2:
            data["warmup_s"].append(elapsed)
            if i == 1:
                ref = y.clone()
        else:
            data["seconds"].append(elapsed)
            data["peak_bytes"].append(peak)
            data["same_as_warmup"].append(
                torch.equal(
                    y.contiguous().view(torch.uint8), ref.contiguous().view(torch.uint8)
                )
            )
        del y
    data["output_shape"] = list(ref.shape)
    data["median_s"] = statistics.median(data["seconds"])
    data["output_sha256"] = hashlib.sha256(ref.contiguous().cpu().numpy()).hexdigest()
    if args.save_tensor:
        torch.save(ref.cpu(), args.save_tensor)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
