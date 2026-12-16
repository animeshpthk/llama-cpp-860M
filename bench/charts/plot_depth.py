#!/usr/bin/env python3
"""Render the published depth-curve charts for BENCHMARKS.md / README.md.

What: produces single-panel SVG figures from the `ovn-20261216` rebased-igpu
matrix (`pp2048` and `tg128`, all four series: ours/upstream on HIP and Vulkan,
with mean ± 95 % CI) for Qwen4-35B-A3B and Gemma-4 E4B, embedded in
BENCHMARKS.md and README.md. Uses matplotlib with a seaborn theme/palette;
95 % CI is drawn as error bars on the curves. Both axes start at 0 and the
depth (x) axis is linear in tokens.

When to use: after publishing or updating a benchmark matrix in BENCHMARKS.md.
Update the DATA block below to the same numbers as the tables (BENCHMARKS.md
stays the owner of the numbers) and re-run; the figures are committed under
`bench/docs/plots/`.

Not for: measuring, deriving or smoothing numbers. The values here are a
transcription of BENCHMARKS.md `ovn-20261216` (2026-12-17, `-r 5`, q8_0 KV,
`-fa on`) and its shipped-gate decode arm; the CI is
`t(0.975,4) · sd / √5 = 1.242 · sd` from the per-row sample sd in
`$BENCH_ROOT/results/runs/ovn-20261216-{qwen,gemma}/summary.tsv`.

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

TAG = "ovn-20261216"
DATE = "2026-12-17"

# Transcribed from BENCHMARKS.md §"Rebased 9-patch vs upstream master, 2026-12-17"
# (`ovn-20261216-{qwen,gemma}`, `-r 5`, q8_0 KV, `-fa on`; mean and 95 % CI
# half-width computed from the per-row sample sd in summary.tsv with
# t(0.975,4)/sqrt(5)).  Ours HIP decode is the shipped-gate arm
# (`GGML_CUDA_MMVQ_FQ=2`, `GGML_CUDA_FA_SPARSE_QUANT_KV=1`,
# `LLAMA_IDX_K_RAW=1`).
DEPTHS = [0, 16384, 32768, 65536, 131072]
MODELS = {
    "qwen4": {
        "title": "Qwen4-35B-A3B",
        "subtitle": "Qwen4-35B-A3B UD-IQ4_XS · q8_0 KV · -fa on · -r 5 · higher is better",
        "data": {
            "pp": {
                "depths": DEPTHS,
                "series": {
                    "ours_hip": (
                        [405.81, 307.90, 288.55, 269.02, 249.14],
                        [2.55, 4.98, 0.61, 2.11, 2.11],
                    ),
                    "ours_vk": (
                        [343.66, 265.93, 248.59, 232.39, 212.96],
                        [1.13, 2.22, 0.92, 1.33, 1.12],
                    ),
                    "upstream_hip": (
                        [352.60, 270.41, 214.08, 152.12, 97.81],
                        [0.66, 0.68, 0.37, 1.24, 0.36],
                    ),
                    "upstream_vk": (
                        [348.47, 263.34, 248.24, 232.00, 212.27],
                        [0.91, 0.70, 0.84, 1.85, 0.63],
                    ),
                },
            },
            "tg": {
                "depths": DEPTHS,
                "series": {
                    "ours_hip": (
                        [23.74, 23.21, 22.83, 21.99, 20.41],
                        [0.84, 0.05, 0.06, 0.06, 0.16],
                    ),
                    "ours_vk": (
                        [23.09, 22.40, 21.23, 19.77, 17.48],
                        [0.63, 0.05, 0.06, 0.09, 0.15],
                    ),
                    "upstream_hip": (
                        [21.35, 19.72, 18.16, 15.60, 12.42],
                        [0.60, 0.02, 0.05, 0.04, 0.07],
                    ),
                    "upstream_vk": (
                        [23.15, 22.23, 21.35, 19.98, 17.71],
                        [0.66, 0.09, 0.05, 0.06, 0.10],
                    ),
                },
            },
        },
    },
    "gemma4": {
        "title": "Gemma-4 E4B",
        "subtitle": "Gemma-4 E4B QAT Q4_K_XL · q8_0 KV · -fa on · -r 5 · higher is better",
        "data": {
            "pp": {
                "depths": DEPTHS,
                "series": {
                    "ours_hip": (
                        [941.65, 574.09, 419.41, 273.36, 161.23],
                        [1.30, 0.29, 0.76, 0.37, 0.43],
                    ),
                    "ours_vk": (
                        [1021.81, 674.62, 509.08, 332.88, 198.53],
                        [3.01, 0.96, 1.71, 2.60, 2.06],
                    ),
                    "upstream_hip": (
                        [942.47, 575.76, 418.82, 273.54, 161.31],
                        [1.97, 0.96, 0.31, 0.52, 0.25],
                    ),
                    "upstream_vk": (
                        [1020.44, 674.14, 509.35, 331.69, 199.33],
                        [2.77, 2.60, 2.57, 1.35, 1.39],
                    ),
                },
            },
            "tg": {
                "depths": DEPTHS,
                "series": {
                    "ours_hip": (
                        [31.20, 27.35, 24.71, 20.68, 15.65],
                        [0.26, 0.22, 0.06, 0.06, 0.07],
                    ),
                    "ours_vk": (
                        [32.78, 26.04, 22.18, 16.94, 11.52],
                        [0.20, 0.10, 0.05, 0.02, 0.02],
                    ),
                    "upstream_hip": (
                        [31.27, 27.85, 25.58, 21.97, 17.26],
                        [0.34, 0.09, 0.11, 0.07, 0.09],
                    ),
                    "upstream_vk": (
                        [32.86, 26.01, 22.15, 16.86, 11.52],
                        [0.19, 0.11, 0.07, 0.04, 0.01],
                    ),
                },
            },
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


def render(model: str, kind: str, out_dir: Path, suffix: str = "v1") -> Path:
    is_pp = kind == "pp"
    doc = MODELS[model]["data"][kind]
    title = f"{'Prefill pp2048' if is_pp else 'Decode tg128'} by depth — {MODELS[model]['title']} ({TAG}, {DATE})"
    subtitle = MODELS[model]["subtitle"]
    ylabel = "tokens / s"
    footnote_1 = (
        "Points: mean of 5 reps; error bars: 95 % CI of the mean (t(0.975,4)·sd/√5, n = 5); "
        "both axes start at 0 and depth is linear."
    )
    footnote_2 = (
        "Source: BENCHMARKS.md — ovn-20261216 (base 98c03e148c, 9-patch dual backend)."
        if is_pp
        else "HIP ours: shipped gates GGML_CUDA_MMVQ_FQ=2 + GGML_CUDA_FA_SPARSE_QUANT_KV=1 + LLAMA_IDX_K_RAW=1. Source: BENCHMARKS.md — ovn-20261216."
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
    path = out_dir / f"{TAG}-{model}-depth-{'pp2048' if is_pp else 'tg128'}-{suffix}.svg"
    fig.savefig(
        path, format="svg", metadata={"Date": DATE, "Creator": "bench/charts/plot_depth.py"}
    )
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("bench/docs/plots"))
    parser.add_argument(
        "--suffix", default="v1", help="filename suffix (bump to bypass GitHub raw cache)"
    )
    args = parser.parse_args()
    for model in MODELS:
        for kind in ("pp", "tg"):
            print(f"wrote {render(model, kind, args.out_dir, args.suffix)}")


if __name__ == "__main__":
    main()
