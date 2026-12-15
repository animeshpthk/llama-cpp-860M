#!/usr/bin/env python3
"""Render the published depth-curve charts for BENCHMARKS.md / README.md.

What: produces two SVG figures from the `cfg1215r5` matrix (`pp2048` and
`tg128`, ours vs upstream, HIP and Vulkan, mean ± 95 % CI) embedded in
BENCHMARKS.md and README.md. Styled with seaborn; 95 % CI is drawn as error
bars on the main curves.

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
                "ours": ([23.12, 22.65, 20.49, 17.96], [0.17, 0.06, 0.10, 0.06]),
                "upstream": ([20.72, 19.78, 15.62, 12.39], [0.27, 0.05, 0.06, 0.06]),
            },
            "Vulkan": {
                "ours": ([21.99, 21.14, 19.62, 17.40], [0.05, 0.06, 0.07, 0.21]),
                "upstream": ([22.05, 21.13, 19.58, 16.96], [0.05, 0.05, 0.04, 0.12]),
            },
        },
    },
}

COLORS = {"ours": "#d55e00", "upstream": "#0072b2"}
LABELS = {"ours": "ours", "upstream": "upstream master"}


def render(doc: dict, kind: str, out_dir: Path) -> Path:
    is_pp = kind == "pp"
    title = f"{'Prefill pp2048' if is_pp else 'Decode tg128'} by depth — {TAG} ({DATE})"
    subtitle = "Qwen4-35B-A3B UD-IQ4_XS · q8_0 KV · -fa on · -r 5 · higher is better"
    ylabel = "tokens / s"
    footnote_1 = (
        "Points: mean of 5 reps; error bars: 95 % CI of the mean (t(0.975,4)·sd/√5, n = 5); "
        "y-axis is scaled to the data range."
    )
    footnote_2 = (
        "Source: BENCHMARKS.md — bench/run.py suite cfg1215r5 --plan bench/suite.json"
        if is_pp
        else "HIP ours: shipped gates GGML_CUDA_MMVQ_FQ=2 + GGML_CUDA_FA_SPARSE_QUANT_KV=1. Source: BENCHMARKS.md, cfg1215r5."
    )

    sns.set_theme(
        style="whitegrid",
        context="paper",
        font="DejaVu Sans",
        rc={
            "axes.edgecolor": "#888888",
            "axes.linewidth": 1.0,
            "axes.labelcolor": "#333333",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "text.color": "#222222",
            "grid.color": "#e3e3e3",
            "grid.linewidth": 0.8,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        },
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.9), sharey=True)
    fig.suptitle(title, fontsize=17, fontweight="bold", x=0.04, ha="left", y=0.97)
    fig.text(0.04, 0.895, subtitle, fontsize=11.5, color="#555555", ha="left")

    depths = doc["depths"]
    xs = list(range(len(depths)))
    all_vals = [
        v + sgn * c
        for panel in doc["panels"].values()
        for vals, cis in panel.values()
        for v, c in zip(vals, cis, strict=True)
        for sgn in (1, -1)
    ]
    lo, hi = min(all_vals), max(all_vals)
    pad = 0.07 * (hi - lo)
    ylim = (max(0.0, lo - pad), hi + pad)
    for ax, (backend, panel) in zip(axes, doc["panels"].items(), strict=True):
        ax.set_title(backend, loc="left", fontsize=14, fontweight="bold", pad=10, color="#222222")
        ax.set_ylim(*ylim)
        ax.set_xlim(-0.3, len(depths) - 0.7)
        ax.set_xticks(xs)
        ax.set_xticklabels(depths, fontsize=12)
        ax.set_xlabel("KV depth (tokens)", fontsize=12.5, labelpad=8)
        if backend == "HIP":
            ax.set_ylabel(ylabel, fontsize=12.5, labelpad=8)
        ax.tick_params(axis="y", labelsize=11.5)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
        sns.despine(ax=ax, top=True, right=True, offset=4)

        for key, (ys, ci) in panel.items():
            color = COLORS[key]
            label = LABELS[key]
            if key == "ours" and not is_pp and backend == "HIP":
                label = "ours (shipped gates)"
            ax.plot(
                xs,
                ys,
                color=color,
                linewidth=2.8 if key == "ours" else 2.2,
                linestyle="-" if key == "ours" else "--",
                marker="o" if key == "ours" else "s",
                markersize=7.0,
                markerfacecolor="white",
                markeredgecolor=color,
                markeredgewidth=1.8,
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
            frameon=False,
            fontsize=11.5,
            handlelength=2.4,
            borderaxespad=0.4,
        )

    fig.text(0.04, 0.075, footnote_1, fontsize=9.0, color="#666666", ha="left")
    fig.text(0.04, 0.036, footnote_2, fontsize=9.0, color="#666666", ha="left")
    fig.subplots_adjust(left=0.065, right=0.988, top=0.81, bottom=0.205, wspace=0.10)

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{TAG}-{'pp2048' if is_pp else 'tg128'}-by-depth.svg"
    fig.savefig(
        path, format="svg", metadata={"Date": DATE, "Creator": "bench/charts/plot_depth.py"}
    )
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("bench/docs/plots"))
    args = parser.parse_args()
    for kind in ("pp", "tg"):
        print(f"wrote {render(DATA[kind], kind, args.out_dir)}")


if __name__ == "__main__":
    main()
