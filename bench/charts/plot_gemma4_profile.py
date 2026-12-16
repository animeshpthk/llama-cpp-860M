#!/usr/bin/env python3
"""Render the Gemma-4 E4B dense prefill profile charts.

What: produces two single-panel SVG figures from the 2026-12-16 profile ladder
(base Gemma-4 E4B QAT Q4_K_XL, no draft/mmproj, pp2048, depths 0/8K/16K/32K/
64K/128K, `-r 3`, q8_0 KV, sclk 2408-3000 MHz):
  1. prefill throughput `pp2048` (t/s) by depth, with 95 % CI error bars;
  2. kernel-time breakdown per 2048-token prefill (ms), stacked by class
     (matmul, flash_attn, elemwise, quant) with total CI error bars.

When to use: after updating the profile evidence in
`bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`; update DATA below to the
same numbers and re-run. The result docs own the numbers.

Not for: measurement or deriving numbers. DATA is transcribed from the profile
doc: per-depth mean of the last 3 timed 2048-token batches (`llama-bench -r 3`),
CI half-width = t(0.975,2) * sd / sqrt(3) = 2.484 * sd. Uses the same seaborn
theme / Okabe-Ito palette / zero-origin linear depth axis / above-plot legend
conventions as `bench/charts/plot_depth.py`.

Usage:
    uv run --project bench/charts bench/charts/plot_gemma4_profile.py
    /home/fine/AI-slop/mplib/.venv/bin/python bench/charts/plot_gemma4_profile.py \
        --out-dir bench/docs/plots
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

DATE = "2026-12-16"
TAG = "gemma4-e4b-prefill"

DEPTHS = [0, 8192, 16384, 32768, 65536, 131072]

# Mean ± 95 % CI half-width, transcribed from GEMMA4-PREFILL-PROFILE-2026-12-16.md.
TPS = {
    "mean": [955.2, 715.5, 575.7, 419.1, 273.8, 162.2],
    "ci": [15.8, 1.2, 7.7, 2.3, 0.4, 0.9],
}
TOTAL = {
    "mean": [2122.3, 2841.0, 3534.4, 4862.7, 7453.6, 12592.7],
    "ci": [42.2, 2.9, 42.7, 24.6, 8.6, 69.1],
}
CLASSES = {
    "matmul": {
        "label": "matmul (Q4_0)",
        "mean": [1562.7, 1572.9, 1589.1, 1582.7, 1574.6, 1574.9],
        "ci": [15.8, 2.4, 24.0, 7.9, 2.6, 7.1],
        "color": "#0072B2",
    },
    "flash_attn": {
        "label": "flash_attn (tile 512 + SWA 256)",
        "mean": [248.6, 946.2, 1620.7, 2959.3, 5556.3, 10693.5],
        "ci": [8.2, 1.1, 13.2, 13.3, 3.4, 58.0],
        "color": "#D55E00",
    },
    "elemwise": {
        "label": "elemwise (norm/gelu/rope)",
        "mean": [231.7, 240.6, 240.2, 238.1, 239.5, 240.9],
        "ci": [16.1, 1.1, 3.9, 3.1, 2.6, 1.3],
        "color": "#009E73",
    },
    "quant": {
        "label": "quant (q8_1/dequant)",
        "mean": [79.3, 81.3, 84.3, 82.6, 83.1, 83.2],
        "ci": [2.1, 0.2, 4.8, 0.7, 2.0, 2.7],
        "color": "#CC79A7",
    },
}
CLASS_ORDER = ["matmul", "flash_attn", "elemwise", "quant"]


def _style() -> None:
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


def _header(fig, title: str, subtitle: str) -> None:
    fig.suptitle(title, fontsize=18.5, fontweight="bold", x=0.045, ha="left", y=0.975)
    fig.text(0.045, 0.905, subtitle, fontsize=12, color="#64748B", ha="left")


def _xticks(ax) -> None:
    ax.set_xticks(DEPTHS)
    ax.set_xticklabels(["0" if d == 0 else f"{d // 1024}K" for d in DEPTHS], fontsize=12.5)
    ax.set_xlabel("KV depth (tokens)", fontsize=13, labelpad=8)
    ax.tick_params(axis="y", labelsize=12)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    sns.despine(ax=ax, top=True, right=True, offset=4)


def render_throughput(out_dir: Path, suffix: str) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(12.8, 6.1))
    _header(
        fig,
        f"Prefill pp2048 by depth — Gemma-4 E4B dense ({DATE})",
        "QAT Q4_K_XL · q8_0 KV · -fa on · -r 3 · sclk max 2994-3000 MHz · higher is better",
    )
    color = "#D55E00"
    ax.plot(
        DEPTHS,
        TPS["mean"],
        color=color,
        linewidth=3.0,
        marker="o",
        markersize=8.0,
        markerfacecolor="white",
        markeredgecolor=color,
        markeredgewidth=2.0,
        label="pp2048",
        zorder=4,
    )
    ax.errorbar(
        DEPTHS,
        TPS["mean"],
        yerr=TPS["ci"],
        fmt="none",
        ecolor=color,
        elinewidth=2.2,
        capsize=6,
        capthick=2.2,
        zorder=6,
    )
    hi = max(v + c for v, c in zip(TPS["mean"], TPS["ci"], strict=True))
    ax.set_ylim(0, hi * 1.12)
    ax.set_xlim(0, max(DEPTHS) * 1.04)
    _xticks(ax)
    ax.set_ylabel("tokens / s", fontsize=13, labelpad=8)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=1,
        frameon=False,
        fontsize=11.5,
        handlelength=2.6,
        borderaxespad=0.0,
    )
    fig.text(
        0.045,
        0.074,
        "Points: mean of 3 timed reps; error bars: 95 % CI of the mean "
        "(t(0.975,2)·sd/√3 = 2.484·sd); both axes start at 0; depth linear in tokens.",
        fontsize=9.4,
        color="#64748B",
        ha="left",
    )
    fig.text(
        0.045,
        0.036,
        "Source: bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md — base Gemma-4 E4B "
        "(no draft/mmproj), llama-fork-dual fca76e14b.",
        fontsize=9.4,
        color="#64748B",
        ha="left",
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.775, bottom=0.18)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{TAG}-depth-throughput-{suffix}.svg"
    fig.savefig(
        path,
        format="svg",
        metadata={"Date": DATE, "Creator": "bench/charts/plot_gemma4_profile.py"},
    )
    plt.close(fig)
    return path


def render_breakdown(out_dir: Path, suffix: str) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(12.8, 6.1))
    _header(
        fig,
        f"Prefill kernel-time breakdown by depth — Gemma-4 E4B dense ({DATE})",
        "per 2048-token prefill (ms) · mean of 3 timed reps · q8_0 KV · zero-origin linear depth",
    )
    width = 4096
    bottom = [0.0] * len(DEPTHS)
    for key in CLASS_ORDER:
        c = CLASSES[key]
        ys = c["mean"]
        ax.bar(
            DEPTHS,
            ys,
            width=width,
            bottom=bottom,
            align="edge",
            color=c["color"],
            edgecolor="#FFFFFF",
            linewidth=0.8,
            label=c["label"],
            zorder=3,
        )
        bottom = [b + y for b, y in zip(bottom, ys, strict=True)]
    # Total 95% CI at the top of each stacked bar.
    ax.errorbar(
        [d + width / 2 for d in DEPTHS],
        TOTAL["mean"],
        yerr=TOTAL["ci"],
        fmt="none",
        ecolor="#334155",
        elinewidth=1.4,
        capsize=4,
        capthick=1.4,
        zorder=6,
    )
    for d, y in zip(DEPTHS, TOTAL["mean"], strict=True):
        ax.text(
            d + width / 2,
            y * 1.012,
            f"{y:,.0f}",
            ha="center",
            va="bottom",
            fontsize=9.0,
            color="#334155",
        )
    ax.set_ylim(0, max(TOTAL["mean"]) * 1.14)
    ax.set_xlim(0, max(DEPTHS) + width)
    _xticks(ax)
    ax.set_ylabel("milliseconds / 2048-token prefill", fontsize=13, labelpad=8)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=4,
        frameon=False,
        fontsize=11.0,
        handlelength=1.8,
        columnspacing=1.4,
        borderaxespad=0.0,
    )
    fig.text(
        0.045,
        0.074,
        "Stacked bar = kernel class sum; top error bar = 95 % CI of total (t(0.975,2)·sd/√3 = 2.484·sd); "
        "numbers above bars = total ms; both axes start at 0.",
        fontsize=9.4,
        color="#64748B",
        ha="left",
    )
    fig.text(
        0.045,
        0.036,
        "Source: bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md — flash_attn_tile<512,512,8,4> "
        "(full attention) drives the 16K-128K growth.",
        fontsize=9.4,
        color="#64748B",
        ha="left",
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.775, bottom=0.18)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{TAG}-depth-breakdown-{suffix}.svg"
    fig.savefig(
        path,
        format="svg",
        metadata={"Date": DATE, "Creator": "bench/charts/plot_gemma4_profile.py"},
    )
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path("bench/docs/plots"))
    ap.add_argument(
        "--suffix", default="v1", help="filename suffix (bump to bypass GitHub raw cache)"
    )
    args = ap.parse_args()
    print(f"wrote {render_throughput(args.out_dir, args.suffix)}")
    print(f"wrote {render_breakdown(args.out_dir, args.suffix)}")


if __name__ == "__main__":
    main()
