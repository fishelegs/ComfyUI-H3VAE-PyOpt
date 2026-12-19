"""Run with torchrun --standalone --nproc-per-node=4 bench_distributed_decode.py ..."""

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist

from h3vae_runtime import H3VAEPyOptRuntime


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--latent", type=Path, required=True, help="BCTHW tensor saved with torch.save"
    )
    parser.add_argument("--denormalized", action="store_true")
    parser.add_argument("--int8-decode", action="store_true")
    parser.add_argument("--decode-fusions", action="store_true")
    parser.add_argument("--tile-batch", type=int, default=4)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("at least one timed run required")
    return args


def main():
    args = parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        runtime = H3VAEPyOptRuntime(
            device=device,
            tile_batch=args.tile_batch,
            log_calls=False,
            int8_decode=args.int8_decode,
            decode_fusions=args.decode_fusions,
            compile_encoder=False,
        ).eval()
        z = torch.load(args.latent, map_location="cpu", weights_only=True).to(device)
        if args.denormalized:
            z = (z.float() - runtime.latents_mean.float()) / runtime.latents_std.float()
        z = z.half().contiguous(memory_format=torch.channels_last_3d)
        with torch.inference_mode():
            benchmark(runtime, z, args)
    finally:
        dist.destroy_process_group()


def benchmark(runtime, z, args):
    rank = dist.get_rank()
    report = {
        "world": dist.get_world_size(),
        "latent": list(z.shape),
        "tile_batch": args.tile_batch,
        "int8_decode": args.int8_decode,
        "decode_fusions": args.decode_fusions,
        "single": [],
        "distributed": [],
        "peak_bytes": {},
    }
    # Warm all local decoders, then compare each distributed output against rank 0.
    ref = runtime.decode(z)
    dist.broadcast(ref, src=0)
    if not torch.isfinite(ref).all():
        raise RuntimeError("nonfinite reference")
    report["rgb_shape"] = list(ref.shape)
    if rank == 0:
        report["rgb_sha256"] = hashlib.sha256(
            ref.cpu().contiguous().numpy()
        ).hexdigest()
        print("Reference ready", report, flush=True)

    def measure(mode, warmup=False):
        parallel = mode == "distributed"
        active = parallel or rank == 0
        # Non-participating ranks wait on the CPU; an NCCL barrier spinning
        # during the single-GPU measurement would change the machine load.
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        if active:
            out = runtime.decode_distributed(z) if parallel else runtime.decode(z)
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t if active else 0.0
        peak = torch.cuda.max_memory_allocated() if active else 0
        exact = not active or torch.equal(out.view(torch.int32), ref.view(torch.int32))
        results = [None] * dist.get_world_size()
        with torch.inference_mode(False):
            dist.all_gather_object(results, (elapsed, peak, exact), group=cpu_group)
        if not all(r[2] for r in results):
            raise RuntimeError(f"RGB mismatch: {results}")
        if not warmup:
            report[mode].append(max(r[0] for r in results))
            report["peak_bytes"][mode] = max(
                report["peak_bytes"].get(mode, 0), max(r[1] for r in results)
            )
        if rank == 0:
            print(mode, "warmup" if warmup else "timed", results, flush=True)

    # Gloo object collectives allocate mutable tensors outside inference mode.
    cpu_group = dist.new_group(backend="gloo")
    measure("distributed", warmup=True)
    for i in range(args.runs):
        for mode in (
            ("single", "distributed") if i % 2 == 0 else ("distributed", "single")
        ):
            measure(mode)
    if rank == 0:
        report["speedup"] = statistics.median(report["single"]) / statistics.median(
            report["distributed"]
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(report, flush=True)


if __name__ == "__main__":
    main()
