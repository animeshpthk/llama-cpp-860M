#!/usr/bin/env -S uv run --quiet
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Render the published depth-curve charts for BENCHMARKS.md / README.md.

What: produces two standalone SVG figures from the `cfg1215r5` matrix
(`pp2048` and `tg128`, ours vs upstream, HIP and Vulkan, mean ± 95 % CI) that
are embedded in BENCHMARKS.md and README.md. Each figure has two panels (HIP,
Vulkan) with 95 % CI error bars on the mean curves and a matching lower strip
showing the CI half-width on its own scale so the spread is readable. Pure
stdlib SVG so the output is reproducible offline without plotting packages.

When to use: after publishing or updating a benchmark matrix in BENCHMARKS.md.
Update the DATA block below to the same numbers as the tables (BENCHMARKS.md
stays the owner of the numbers) and re-run; the figures are committed under
`bench/docs/plots/`.

Not for: measuring, deriving or smoothing numbers. The values here are a
transcription of BENCHMARKS.md `cfg1215r5` (2026-12-15, `-r 5`, Qwen4-35B-A3B
UD-IQ4_XS, q8_0 KV, `-fa on`) and its shipped-gate decode arm; the CI is
`t(0.975,4) · sd / √5 = 1.242 · sd` from the per-row sample sd in
`$BENCH_ROOT/results/runs/<tag>/summary.tsv`.

Usage:
    uv run bench/tools/plot_depth.py
    uv run bench/tools/plot_depth.py --out-dir bench/docs/plots
"""

from __future__ import annotations

import argparse
from pathlib import Path

TAG = "cfg1215r5"
DATE = "2026-12-15"

# Transcribed from BENCHMARKS.md §"Upstream master vs ours, 2026-12-15"
# (suite `cfg1215r5`, `-r 5`, q8_0 KV, `-fa on`; mean and 95 % CI half-width
# computed from the per-row sample sd in summary.tsv with t(0.975,4)/sqrt(5)).
DATA = {
    "pp": {
        "depths": ["0", "16K", "64K", "128K"],
        "panels": {
            "HIP": {
                "ours": ([391.1, 298.4, 267.1, 236.6], [3.2, 0.6, 1.1, 1.7]),
                "upstream": ([350.9, 269.2, 153.1, 96.1], [2.9, 1.5, 1.2, 0.4]),
            },
            "Vulkan": {
                "ours": ([356.4, 281.7, 254.6, 226.8], [1.0, 0.6, 0.6, 0.8]),
                "upstream": ([360.2, 278.5, 188.7, 154.6], [1.5, 0.9, 1.7, 3.1]),
            },
        },
    },
    "tg": {
        "depths": ["8K", "16K", "64K", "128K"],
        "panels": {
            "HIP": {
                "ours_shipped": ([23.12, 22.65, 20.49, 17.96], [0.17, 0.06, 0.10, 0.06]),
                "ours_default": ([20.23, 20.02, 18.28, 16.39], [0.21, 0.04, 0.06, 0.11]),
                "upstream": ([20.72, 19.78, 15.62, 12.39], [0.27, 0.05, 0.06, 0.06]),
            },
            "Vulkan": {
                "ours": ([21.99, 21.14, 19.62, 17.40], [0.05, 0.06, 0.07, 0.21]),
                "upstream": ([22.05, 21.13, 19.58, 16.96], [0.05, 0.05, 0.04, 0.12]),
            },
        },
    },
}

STYLE = {
    "ours": {"label": "ours", "color": "#d95f02", "dash": "", "lw": 2.8, "width": 1.8},
    "ours_shipped": {
        "label": "ours, shipped gates",
        "color": "#d95f02",
        "dash": "",
        "lw": 2.8,
        "width": 1.8,
    },
    "upstream": {
        "label": "upstream master",
        "color": "#1f77b4",
        "dash": "7 5",
        "lw": 2.2,
        "width": 1.5,
    },
    "ours_default": {
        "label": "ours, suite default (gates off)",
        "color": "#7f7f7f",
        "dash": "2 4",
        "lw": 1.8,
        "width": 1.3,
    },
}

W, H = 1160, 660
TITLE_Y, SUBTITLE_Y = 40, 66
PLOT_TOP, PLOT_BOTTOM = 116, 386
CI_TOP, CI_BOTTOM = 470, 575
PANEL_X = [72, 618]
PANEL_W = 470
FONT = "DejaVu Sans, Segoe UI, Arial, sans-serif"
TEXT = "#222222"
MUTED = "#555555"
GRID = "#dddddd"
AXIS = "#888888"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def ticks(ymax: float, ystep: float) -> list[float]:
    n = int(ymax // ystep)
    return [ystep * i for i in range(n + 1)]


def fmt_tick(v: float) -> str:
    if abs(v - round(v)) < 1e-9:
        return f"{v:.0f}"
    return f"{v:.1f}"


def series_label(key: str, is_pp: bool) -> str:
    if key == "ours":
        return "ours (8 patches)" if is_pp else "ours"
    return STYLE[key]["label"]


def render(doc: dict, kind: str) -> str:
    is_pp = kind == "pp"
    title = f"{'Prefill pp2048' if is_pp else 'Decode tg128'} by depth — {TAG} ({DATE})"
    subtitle = "Qwen4-35B-A3B UD-IQ4_XS · q8_0 KV · -fa on · -r 5 · higher is better"
    ymax, ystep = (450.0, 100.0) if is_pp else (25.0, 5.0)
    ci_max, ci_step = (3.5, 1.0) if is_pp else (0.30, 0.10)
    unit = "tokens / s"
    footnote = (
        "Points: mean of 5 reps; error bars and lower strips: 95 % CI half-width "
        "t(0.975,4)·sd/√5 = 1.242·sd (n = 5). "
        + (
            "Source: BENCHMARKS.md §Upstream master vs ours — bench/run.py suite cfg1215r5 --plan bench/suite.json"
            if is_pp
            else "Shipped HIP gates: GGML_CUDA_MMVQ_FQ=2 + GGML_CUDA_FA_SPARSE_QUANT_KV=1. Source: BENCHMARKS.md, cfg1215r5."
        )
    )
    depths = doc["depths"]
    n = len(depths)
    out: list[str] = []
    out.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="{FONT}" role="img" aria-label="{esc(title)}">'
    )
    out.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
    out.append(
        f'<text x="44" y="{TITLE_Y}" font-size="24" font-weight="700" fill="{TEXT}">{esc(title)}</text>'
    )
    out.append(
        f'<text x="44" y="{SUBTITLE_Y}" font-size="13.5" fill="{MUTED}">{esc(subtitle)}</text>'
    )

    for pi, (backend, panel) in enumerate(doc["panels"].items()):
        px = PANEL_X[pi]
        pw = PANEL_W
        ph = PLOT_BOTTOM - PLOT_TOP
        pad = 42
        xs = [px + pad + i * (pw - 2 * pad) / (n - 1) for i in range(n)]
        keys = list(panel.keys())

        def ymap(
            v: float, top: float = PLOT_TOP, bottom: float = PLOT_BOTTOM, vmax: float = ymax
        ) -> float:
            return bottom - (v / vmax) * (bottom - top)

        # ---- main panel ----
        out.append(
            f'<text x="{px}" y="{PLOT_TOP - 12}" font-size="16" font-weight="700" fill="{TEXT}">{esc(backend)}</text>'
        )
        for tick in ticks(ymax, ystep):
            y = ymap(tick)
            out.append(
                f'<line x1="{px}" y1="{y:.2f}" x2="{px + pw}" y2="{y:.2f}" stroke="{GRID}" stroke-width="1"/>'
            )
            out.append(
                f'<text x="{px - 10}" y="{y + 4:.2f}" font-size="12" fill="{MUTED}" text-anchor="end">{fmt_tick(tick)}</text>'
            )
        out.append(
            f'<line x1="{px}" y1="{PLOT_TOP}" x2="{px}" y2="{PLOT_BOTTOM}" stroke="{AXIS}" stroke-width="1.2"/>'
        )
        out.append(
            f'<line x1="{px}" y1="{PLOT_BOTTOM}" x2="{px + pw}" y2="{PLOT_BOTTOM}" stroke="{AXIS}" stroke-width="1.2"/>'
        )
        out.append(
            f'<text transform="translate({px - 52},{PLOT_TOP + ph / 2}) rotate(-90)" font-size="12.5" fill="{MUTED}" text-anchor="middle">{unit}</text>'
        )
        for x, label in zip(xs, depths, strict=True):
            out.append(
                f'<line x1="{x:.2f}" y1="{PLOT_BOTTOM}" x2="{x:.2f}" y2="{PLOT_BOTTOM + 5}" stroke="{AXIS}" stroke-width="1"/>'
            )
            out.append(
                f'<text x="{x:.2f}" y="{PLOT_BOTTOM + 22}" font-size="12.5" fill="{TEXT}" text-anchor="middle">{esc(label)}</text>'
            )
        out.append(
            f'<text x="{px + pw / 2:.2f}" y="{PLOT_BOTTOM + 44}" font-size="12.5" fill="{MUTED}" text-anchor="middle">KV depth (tokens)</text>'
        )

        for key in keys:
            ys, ci = panel[key]
            st = STYLE[key]
            pts = " ".join(f"{x:.2f},{ymap(y):.2f}" for x, y in zip(xs, ys, strict=True))
            dash = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
            out.append(
                f'<polyline points="{pts}" fill="none" stroke="{st["color"]}" stroke-width="{st["lw"]}" '
                f'stroke-linejoin="round" stroke-linecap="round"{dash}/>'
            )
            for x, yv, c in zip(xs, ys, ci, strict=True):
                y = ymap(yv)
                out.append(
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="#ffffff" stroke="{st["color"]}" stroke-width="{st["width"]}"/>'
                )
                ylo, yhi = ymap(yv - c), ymap(yv + c)
                out.append(
                    f'<line x1="{x:.2f}" y1="{ylo:.2f}" x2="{x:.2f}" y2="{yhi:.2f}" stroke="{st["color"]}" '
                    f'stroke-width="1.5" opacity="0.95"/>'
                )
                for yy in (ylo, yhi):
                    out.append(
                        f'<line x1="{x - 6:.2f}" y1="{yy:.2f}" x2="{x + 6:.2f}" y2="{yy:.2f}" stroke="{st["color"]}" stroke-width="1.5"/>'
                    )

        # legend inside bottom-left of the main panel
        lx = px + 12
        ly = PLOT_BOTTOM - 12 - 18 * (len(keys) - 1)
        for i, key in enumerate(keys):
            st = STYLE[key]
            y = ly + i * 18
            dash = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
            out.append(
                f'<line x1="{lx}" y1="{y:.2f}" x2="{lx + 28}" y2="{y:.2f}" stroke="{st["color"]}" stroke-width="{st["lw"]}"{dash}/>'
            )
            out.append(
                f'<circle cx="{lx + 14}" cy="{y:.2f}" r="4" fill="#ffffff" stroke="{st["color"]}" stroke-width="{st["width"]}"/>'
            )
            out.append(
                f'<text x="{lx + 36}" y="{y + 4:.2f}" font-size="11.5" fill="{TEXT}">{esc(series_label(key, is_pp))}</text>'
            )

        # ---- CI half-width strip ----
        out.append(
            f'<text x="{px}" y="{CI_TOP - 10}" font-size="12.5" font-weight="700" fill="{TEXT}">95 % CI half-width (± tokens / s)</text>'
        )
        for tick in ticks(ci_max, ci_step):
            y = ymap(tick, CI_TOP, CI_BOTTOM, ci_max)
            out.append(
                f'<line x1="{px}" y1="{y:.2f}" x2="{px + pw}" y2="{y:.2f}" stroke="{GRID}" stroke-width="1"/>'
            )
            out.append(
                f'<text x="{px - 10}" y="{y + 4:.2f}" font-size="11" fill="{MUTED}" text-anchor="end">{fmt_tick(tick)}</text>'
            )
        out.append(
            f'<line x1="{px}" y1="{CI_TOP}" x2="{px}" y2="{CI_BOTTOM}" stroke="{AXIS}" stroke-width="1.2"/>'
        )
        out.append(
            f'<line x1="{px}" y1="{CI_BOTTOM}" x2="{px + pw}" y2="{CI_BOTTOM}" stroke="{AXIS}" stroke-width="1.2"/>'
        )
        bar_w = 13.0 if len(keys) == 2 else 11.0
        bar_gap = 4.0
        for x, label in zip(xs, depths, strict=True):
            out.append(
                f'<line x1="{x:.2f}" y1="{CI_BOTTOM}" x2="{x:.2f}" y2="{CI_BOTTOM + 4}" stroke="{AXIS}" stroke-width="1"/>'
            )
            out.append(
                f'<text x="{x:.2f}" y="{CI_BOTTOM + 18}" font-size="11.5" fill="{TEXT}" text-anchor="middle">{esc(label)}</text>'
            )
        for si, key in enumerate(keys):
            _, ci = panel[key]
            st = STYLE[key]
            group_w = len(keys) * bar_w + (len(keys) - 1) * bar_gap
            for x, c in zip(xs, ci, strict=True):
                bx = x - group_w / 2 + si * (bar_w + bar_gap)
                y = ymap(c, CI_TOP, CI_BOTTOM, ci_max)
                h = CI_BOTTOM - y
                dec = 2 if (not is_pp and c < 1.0) else 1
                out.append(
                    f'<rect x="{bx:.2f}" y="{y:.2f}" width="{bar_w:.2f}" height="{max(h, 0.5):.2f}" fill="{st["color"]}" opacity="0.88"/>'
                )
                out.append(
                    f'<text x="{bx + bar_w / 2:.2f}" y="{y - 4:.2f}" font-size="9.5" fill="{st["color"]}" text-anchor="middle">{c:.{dec}f}</text>'
                )

    out.append(f'<text x="44" y="{H - 18}" font-size="11" fill="#666666">{esc(footnote)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("bench/docs/plots"))
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for kind, name in (("pp", "pp2048"), ("tg", "tg128")):
        path = out_dir / f"{TAG}-{name}-by-depth.svg"
        path.write_text(render(DATA[kind], kind))
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
