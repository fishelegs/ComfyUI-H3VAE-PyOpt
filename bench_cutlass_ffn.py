"""Compare H3 decode paths on one GPU, including optional attention kernels."""

import argparse
import json
import math
import statistics
import time
from contextlib import ExitStack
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
    parser.add_argument("--tile-batch", type=int, default=2, choices=(2, 4, 8, 16))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--reverse", action="store_true", help="Time the baseline first"
    )
    parser.add_argument(
        "--int8", action="store_true", help="Compare the INT8 QKV pipeline at batch 4"
    )
    parser.add_argument(
        "--attention",
        action="store_true",
        help="Compare PyTorch SDPA to native attention in the same CUTLASS INT8 decoder",
    )
    parser.add_argument(
        "--legacy-ffn",
        action="store_true",
        help="Also restore the original FFN-up launch plan for the SDPA baseline",
    )
    parser.add_argument(
        "--fp16-attention",
        action="store_true",
        help="Use CUTLASS FFN in both FP16 runs and compare the native attention switch",
    )
    parser.add_argument(
        "--reference-tile-batch", type=int, choices=(4, 8, 16),
        help="Compare two tile batches with native FP16 QKV and attention on both sides",
    )
    args = parser.parse_args()
    if args.reference_tile_batch is not None and (
        not args.fp16_attention or args.reference_tile_batch == args.tile_batch
    ):
        parser.error("--reference-tile-batch requires --fp16-attention and different batches")
    if args.fp16_attention and (args.int8 or args.tile_batch not in (4, 8, 16)):
        parser.error("--fp16-attention requires FP16 and --tile-batch 4, 8 or 16")
    if args.legacy_ffn and not args.attention:
        parser.error("--legacy-ffn requires --attention")
    if args.attention and not args.int8:
        parser.error("--attention requires --int8")
    if args.int8 and args.tile_batch != 4:
        parser.error("--int8 requires --tile-batch 4")
    models = {}
    baseline = "int8" if args.int8 else "triton"
    if args.attention or args.fp16_attention:
        baseline = "sdpa"
    if args.reference_tile_batch is not None:
        baseline = "reference"
    for name in ("cutlass",) if args.attention else (baseline, "cutlass"):
        native = name == "cutlass"
        model = H3VAEPyOptRuntime(
            compile_encoder=False,
            fast_load=True,
            log_calls=False,
            tile_batch=args.tile_batch if native else (args.reference_tile_batch or args.tile_batch),
            decode_fusions=True,
            int8_decode=args.int8,
            cutlass_int8=native and args.int8,
            cutlass_ffn=(native or args.fp16_attention) and not args.int8,
            fp16_attention=args.fp16_attention and (native or args.reference_tile_batch is not None),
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
            if count != 36 or model.cutlass_ffn != (native or args.fp16_attention):
                raise RuntimeError(f"Unexpected fused FFN configuration, count {count}")
        models[name] = model
    if args.attention:
        models[baseline] = models["cutlass"]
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
    if args.attention:
        op_name = "attention"
        report["legacy_ffn_baseline"] = args.legacy_ffn
    if args.fp16_attention:
        report["fp16_attention"] = True
        report["reference_tile_batch"] = args.reference_tile_batch
        op_name = "fp16_attention"
    op = getattr(torch.ops.h3vae_cutlass, op_name)

    def sdpa(qkv):
        nonlocal sdpa_calls
        sdpa_calls += 1
        q, k, v = qkv.transpose(2, 3).unbind()
        return torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2)

    def legacy_tiles(size):
        nonlocal legacy_calls
        legacy_calls += 1
        yield 0, size, 128, 64, 64, 4

    def counted(*args):
        nonlocal calls
        calls += 1
        return op(*args)

    def fp16_qkv(x, weight, bias, cosine, sine):
        # Use the existing runtime import to avoid registering qk_rope twice.
        from decoder_fused_qk_rope import qk_rope

        nonlocal qkv_calls
        qkv_calls += 1
        projected = torch.nn.functional.linear(x, weight, bias)
        q, k = qk_rope(projected, cosine, sine, 32, 1e-5, 8)
        v = projected.view(*x.shape[:2], 32, 192)[..., 128:]
        return torch.stack((q, k, v))

    def fp16_sdpa(qkv):
        nonlocal sdpa_calls
        q, k, v = qkv.unbind()
        sdpa_calls += 1
        y = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=0.125
        )
        return y.transpose(1, 2).nan_to_num(0.0)

    for i, key in enumerate("AP" + report["order"]):
        name = names[key]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        mem = torch.cuda.memory_allocated()
        calls = 0
        sdpa_calls = legacy_calls = 0
        with ExitStack() as stack:
            if args.attention and key == "A":
                stack.enter_context(
                    patch.object(torch.ops.h3vae_cutlass, op_name, sdpa)
                )
                if args.legacy_ffn:
                    stack.enter_context(
                        patch("opt.int8_cutlass._up_tiles", legacy_tiles)
                    )
            elif i < 2 and not args.fp16_attention:
                stack.enter_context(
                    patch.object(torch.ops.h3vae_cutlass, op_name, counted)
                )
            start = time.perf_counter()
            y = models[name].decode(z)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
        if i < 2 and not args.fp16_attention:
            if bool(calls) != (key == "P"):
                raise RuntimeError(f"Unexpected native calls for {name}: {calls}")
            report["warmup_native_calls"][name] = calls
        if args.attention:
            if key == "A":
                if not sdpa_calls or legacy_calls != (
                    2 * sdpa_calls if args.legacy_ffn else 0
                ):
                    raise RuntimeError("Unexpected SDPA or FFN-up baseline call count")
                report["sdpa_calls"] = sdpa_calls
                report["legacy_ffn_calls"] = legacy_calls
            elif i == 1 and calls != report["sdpa_calls"]:
                raise RuntimeError("Mismatched native and SDPA attention call counts")
        peak = torch.cuda.max_memory_allocated() - mem
        if i == 0:
            ref = y
            if not torch.isfinite(ref).all():
                raise RuntimeError("Nonfinite reference")
        if args.fp16_attention and i == 1:
            # Isolate the attention change from retuning in the two compiled models.
            # Override only the generated graph's dispatcher in this untimed check.
            qkv_calls = 0
            with (
                patch.object(op, "default", fp16_sdpa),
                patch.object(torch.ops.h3vae_cutlass.fp16_qkv, "default", fp16_qkv),
            ):
                control = models[name].decode(z)
            if not sdpa_calls or qkv_calls != sdpa_calls:
                raise RuntimeError("Unexpected native QKV and attention counts")
            if not torch.equal(control.view(torch.int32), y.view(torch.int32)):
                raise RuntimeError(f"Same-graph RGB mismatch, max abs {(control - y).abs().max().item()}")
            del control
            report.pop("warmup_native_calls")
            report["same_graph_sdpa_calls"] = sdpa_calls
            report["same_graph_qkv_calls"] = qkv_calls
            report["same_graph_rgb_exact"] = True
            if not torch.isfinite(y).all():
                raise RuntimeError("Nonfinite candidate")
            diff = y - ref
            mse = diff.square().mean().item()
            report["separate_graph_rgb"] = {
                "exact": torch.equal(ref.view(torch.int32), y.view(torch.int32)),
                "max_abs": diff.abs().max().item(),
                "mae": diff.abs().mean().item(),
                "rmse": mse ** 0.5,
                "psnr_db": -10 * math.log10(mse) if mse else None,
            }
            del diff
            native_ref = y
        expected = native_ref if args.fp16_attention and key == "P" else ref
        if not torch.equal(expected.view(torch.int32), y.view(torch.int32)):
            raise RuntimeError(
                f"RGB mismatch for {name}, max abs {(expected - y).abs().max().item()}"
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
