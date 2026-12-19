"""Render the bilingual README release charts from measured wall times."""

import argparse
import json
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape

DOCS = Path(__file__).resolve().parents[1] / "docs"
DATA = DOCS / "benchmarks" / "versions_2026-12-20.json"
ROWS = (
    ("v0.1.0", "fp16", "FP16", "FP16"),
    ("v0.2.0", "fp16", "FP16", "FP16"),
    ("v0.2.1", "fp16", "FP16", "FP16"),
    ("v0.2.1", "native-fp16", "FP16 fused + CUDA", "FP16 + 融合 + CUDA"),
    ("v0.2.0", "int8", "INT8", "INT8"),
    ("v0.2.1", "int8", "INT8", "INT8"),
    ("v0.2.1", "fusion-int8", "INT8 + fusions", "INT8 + 融合"),
    ("v0.2.1", "native-int8", "INT8 fused + CUDA", "INT8 + 融合 + CUDA"),
)


def chart(results, zh):
    ink, gray, teal = "#132a44", "#496382", "#04926b"
    title = "单卡 VAE 耗时" if zh else "Single-GPU VAE latency"
    subtitle = (
        "672 × 672   /   243 帧   /   中位数，秒"
        if zh
        else "672 × 672   /   243 frames   /   Median seconds"
    )
    fonts = (
        "WenQuanYi Zen Hei, Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif"
        if zh
        else "Arial, Liberation Sans, sans-serif"
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 492" width="1024" height="492" role="img">',
        f"<title>{title} · {subtitle}</title>",
        '<rect width="1024" height="492" rx="18" fill="#f6f8fc"/>',
        f'<g font-family="{fonts}">',
    ]

    def text(x, y, value, size=19, weight=400, color=ink, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" fill="{color}">{escape(value)}</text>'
        )

    text(26, 38, title, 25, 700)
    text(996, 37, subtitle, 18, 400, gray, "end")
    headers = (
        ("版本", "配置", "编码", "解码")
        if zh
        else ("Version", "Profile", "Encode", "Decode")
    )
    for x, label in zip((26, 137, 377, 615), headers, strict=True):
        text(x, 79, label, 17, 700, gray)
    for y in (93, 272):
        svg.append(f'<path d="M26 {y}H998" stroke="#cfdae7" stroke-width="1.5"/>')
    for i, (version, key, en, cn) in enumerate(ROWS):
        y = 125 + i * 42 + (13 if i > 3 else 0)
        color = gray if i < 4 else teal
        text(26, y, version, 19, 700)
        text(137, y, cn if zh else en, 19, 400)
        for stage, x in (("encode", 377), ("decode", 615)):
            if stage == "encode" and key not in ("fp16", "int8"):
                text(x, y, "—", 18, 400, gray)
                continue
            seconds = median(results[version, key, stage])
            width = seconds * 26
            svg.append(
                f'<rect x="{x}" y="{y - 16}" width="{width:.2f}" height="17" rx="3" fill="{color}"/>'
            )
            text(round(x + width + 10), y, f"{seconds:.3f}", 18, 700, color)
    note = (
        "同一时间刻度，条形越短越快。横线表示仅测试解码。"
        if zh
        else "Same scale in both columns. Shorter is faster. Dashes mark decode-only profiles."
    )
    text(26, 470, note, 17, 400, gray)
    return "\n".join(svg + ["</g>", "</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    runs = json.loads(DATA.read_text(encoding="utf-8"))["runs"]
    results = {(r["version"], r["profile"], r["stage"]): r["seconds"] for r in runs}
    for zh, suffix in ((False, ""), (True, "_zh")):
        path = DOCS / "images" / f"release_latency{suffix}.svg"
        data = chart(results, zh)
        if args.check:
            if path.read_text(encoding="utf-8") != data:
                raise SystemExit(f"Stale chart {path}")
        else:
            path.write_text(data, encoding="utf-8")


if __name__ == "__main__":
    main()
