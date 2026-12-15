#!/usr/bin/env python3
"""Render the published depth-curve charts for BENCHMARKS.md / README.md.

What: produces two single-panel SVG figures from the `cfg1215r5` matrix
(`pp2048` and `tg128`, all four series: ours/upstream on HIP and Vulkan, with
mean ± 95 % CI) embedded in BENCHMARKS.md and README.md. Uses matplotlib with
a seaborn theme/palette; 95 % CI is drawn as error bars on the curves. Both
axes start at 0 and the depth (x) axis is linear in tokens.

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
    uv run --project bench/charts bench/charts/plot_depth.py
    uv run --project bench/charts bench/charts/plot_depth.py --out-dir bench/docs/plots
    uv run --project bench/charts bench/charts/plot_depth.py --suffix v4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

TAG = "cfg1215r5"
DATE = "2026-12-15"

# Transcribed from BENCHMARKS.md §"Upstream master vs ours, 2026-12-15"
# (suite `cfg1215r5`, `-r 5`, q8_0 KV, `-fa on`; mean and 95 % CI half-width
# computed from the per-row sample sd in summary.tsv with t(0.975,4)/sqrt(5)).
# Decode HIP is the shipped-gate arm (`GGML_CUDA_MMVQ_FQ=2`,
# `GGML_CUDA_FA_SPARSE_QUANT_KV=1`).
DATA = {
    "pp": {
        "depths": [0, 16384, 65536, 131072],
        "series": {
            "ours_hip": ([391.1, 298.4, 267.1, 236.6], [3.2, 0.6, 1.1, 1.7]),
            "ours_vk": ([356.4, 281.7, 254.6, 226.8], [1.0, 0.6, 0.6, 0.8]),
            "upstream_hip": ([350.9, 269.2, 153.1, 96.1], [2.9, 1.5, 1.2, 0.4]),
            "upstream_vk": ([360.2, 278.5, 188.7, 154.6], [1.5, 0.9, 1.7, 3.1]),
        },
    },
    "tg": {
        "depths": [8192, 16384, 65536, 131072],
        "series": {
            "ours_hip": ([23.12, 22.65, 20.49, 17.96], [0.17, 0.06, 0.10, 0.06]),
            "ours_vk": ([21.99, 21.14, 19.62, 17.40], [0.05, 0.06, 0.07, 0.21]),
            "upstream_hip": ([20.72, 19.78, 15.62, 12.39], [0.27, 0.05, 0.06, 0.06]),
            "upstream_vk": ([22.05, 21.13, 19.58, 16.96], [0.05, 0.05, 0.04, 0.12]),
        },
    },
}

# Okabe-Ito colour-blind safe palette; ours = solid/warm+cool, upstream =
# dashed/blue+purple, with distinct markers so line style, colour and shape all
# identify the series.
SERIES_STYLE = {
    "ours_hip": {
        "label": "ours · HIP",
        "color": "#D55E00",
        "linestyle": "-",
        "marker": "o",
        "lw": 3.0,
    },
    "ours_vk": {
        "label": "ours · Vulkan",
        "color": "#009E73",
        "linestyle": "-",
        "marker": "D",
        "lw": 3.0,
    },
    "upstream_hip": {
        "label": "upstream · HIP",
        "color": "#0072B2",
        "linestyle": "--",
        "marker": "s",
        "lw": 2.2,
    },
    "upstream_vk": {
        "label": "upstream · Vulkan",
        "color": "#CC79A7",
        "linestyle": "--",
        "marker": "^",
        "lw": 2.2,
    },
}

ORDER = ["ours_hip", "ours_vk", "upstream_hip", "upstream_vk"]


def render(doc: dict, kind: str, out_dir: Path, suffix: str = "v3") -> Path:
    is_pp = kind == "pp"
    title = f"{'Prefill pp2048' if is_pp else 'Decode tg128'} by depth — {TAG} ({DATE})"
    subtitle = "Qwen4-35B-A3B UD-IQ4_XS · q8_0 KV · -fa on · -r 5 · higher is better"
    ylabel = "tokens / s"
    footnote_1 = (
        "Points: mean of 5 reps; error bars: 95 % CI of the mean (t(0.975,4)·sd/√5, n = 5); "
        "both axes start at 0 and depth is linear."
    )
    footnote_2 = (
        "Source: BENCHMARKS.md — cfg1215r5 (8-patch baseline bb24a6211)."
        if is_pp
        else "HIP ours: shipped gates GGML_CUDA_MMVQ_FQ=2 + GGML_CUDA_FA_SPARSE_QUANT_KV=1. Source: BENCHMARKS.md — cfg1215r5."
    )

    sns.set_theme(
        style="whitegrid",
        context="paper",
        font="DejaVu Sans",
        rc={
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 1.0,
            "axes.labelcolor": "#334155",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0F172A",
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.9,
            "svg.fonttype": "none",
            "figure.facecolor": "#F8FAFC",
            "axes.facecolor": "#FFFFFF",
        },
    )

    fig, ax = plt.subplots(figsize=(12.8, 6.1))
    fig.suptitle(title, fontsize=18.5, fontweight="bold", x=0.045, ha="left", y=0.975)
    fig.text(0.045, 0.905, subtitle, fontsize=12, color="#64748B", ha="left")

    depths = [int(d) for d in doc["depths"]]
    xs = depths
    all_vals = [
        v + sgn * c
        for vals, cis in doc["series"].values()
        for v, c in zip(vals, cis, strict=True)
        for sgn in (1, -1)
    ]
    hi = max(all_vals)
    ax.set_ylim(0, hi * 1.10)
    ax.set_xlim(0, max(depths) * 1.06)
    tick_depths = sorted({0, *xs})
    ax.set_xticks(tick_depths)
    ax.set_xticklabels(["0" if d == 0 else f"{d // 1024}K" for d in tick_depths], fontsize=12.5)
    ax.set_xlabel("KV depth (tokens)", fontsize=13, labelpad=8)
    ax.set_ylabel(ylabel, fontsize=13, labelpad=8)
    ax.tick_params(axis="y", labelsize=12)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    sns.despine(ax=ax, top=True, right=True, offset=4)
    # subtle outer card border
    fig.patch.set_edgecolor("#CBD5E1")
    fig.patch.set_linewidth(1.0)

    for key in ORDER:
        if key not in doc["series"]:
            continue
        ys, ci = doc["series"][key]
        st = SERIES_STYLE[key]
        color = st["color"]
        label = st["label"]
        if key == "ours_hip" and not is_pp:
            label = "ours · HIP (gates on)"
        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=st["lw"],
            linestyle=st["linestyle"],
            marker=st["marker"],
            markersize=7.5,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=2.0,
            label=label,
            zorder=4,
        )
        ax.errorbar(
            xs,
            ys,
            yerr=ci,
            fmt="none",
            ecolor=color,
            elinewidth=2.2,
            capsize=6,
            capthick=2.2,
            zorder=6,
        )

    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=4,
        frameon=False,
        fontsize=11.5,
        handlelength=2.6,
        columnspacing=1.7,
        borderaxespad=0.0,
    )

    fig.text(0.045, 0.074, footnote_1, fontsize=9.4, color="#64748B", ha="left")
    fig.text(0.045, 0.036, footnote_2, fontsize=9.4, color="#64748B", ha="left")
    fig.subplots_adjust(left=0.062, right=0.985, top=0.775, bottom=0.18)

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{TAG}-depth-{'pp2048' if is_pp else 'tg128'}-{suffix}.svg"
    fig.savefig(
        path, format="svg", metadata={"Date": DATE, "Creator": "bench/charts/plot_depth.py"}
    )
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("bench/docs/plots"))
    parser.add_argument(
        "--suffix", default="v3", help="filename suffix (bump to bypass GitHub raw cache)"
    )
    args = parser.parse_args()
    for kind in ("pp", "tg"):
        print(f"wrote {render(DATA[kind], kind, args.out_dir, args.suffix)}")


if __name__ == "__main__":
    main()
