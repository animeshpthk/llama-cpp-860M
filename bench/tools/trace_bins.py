#!/usr/bin/env python3
"""Bucket a rocprofv3 kernel trace by ubatch and classify kernels.

Why: a single windowed trace is useless for cost attribution (per-call times
drift ~1.8x between runs, and a fixed window catches whatever happens to be
there). During a prefill the KV cache grows monotonically, so binning by ubatch
gives N different depths *inside one run* with no cross-run drift.

Usage:
  trace_bins.py CSV [--qsa 11] [--tokens 512] [--json]
  trace_bins.py CSV --decode [--qsa 10] [--steps N]

Bins are cut at the QSA indexer calls: a graph issues exactly one per QSA layer,
so every --qsa calls start a new ubatch.

--decode is for a `tg` trace: the KV depth is constant inside the run, so bins
are per token, not per depth. The trace still contains the warmup and the depth
fill, which are the leading bins; llama-bench always finishes with `n_gen` decode
steps, so --steps keeps the last N bins (the `tg` count) and per-kernel time is
summed over them. The per-bin table printed first shows the split. Compare two
depths by running this on each trace and diffing the kernel table.
"""

import argparse
import bisect
import collections
import csv
import json
import statistics
import sys
from pathlib import Path

CLASSES = [
    ("indexer", ("lightning_indexer",)),
    ("top-k", ("top_k",)),
    ("flash_attn", ("flash_attn", "fattn")),
    ("matmul", ("mul_mat_q", "mul_mat_vec", "mmq", "Cijk", "mmb_", "gemm")),
    ("gdn", ("gated_delta_net", "gdn_", "ssm_conv", "conv_long", "conv_state")),
    (
        "elemwise",
        (
            "concat",
            "dsv4_hc",
            "rms_norm",
            "set_rows",
            "unary",
            "k_bin_bcast",
            "cpy_",
            "convert_",
            "quantize_",
        ),
    ),
]


def classify(name):
    low = name.lower()
    for label, keys in CLASSES:
        if any(k.lower() in low for k in keys):
            return label
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument(
        "--qsa", type=int, default=10, help="indexer calls per graph (QSA layers; Qwen4-35B-A3B=10)"
    )
    ap.add_argument(
        "--marker",
        help="kernel-name substring whose occurrence ends a ubatch/graph (non-indexer models, e.g. softcap_f32)",
    )
    ap.add_argument(
        "--marker-count",
        type=int,
        default=1,
        help="marker occurrences per ubatch bin (default 1)",
    )
    ap.add_argument(
        "--no-bins",
        action="store_true",
        help="aggregate the whole trace into one bin (inventory only; no marker/indexer)",
    )
    ap.add_argument(
        "--tokens", type=int, default=512, help="tokens per ubatch, for the n_kv column"
    )
    ap.add_argument("--json", action="store_true")
    ap.add_argument(
        "--decode",
        action="store_true",
        help="tg trace: keep short bins (per token) and aggregate per kernel",
    )
    ap.add_argument(
        "--steps",
        type=int,
        default=0,
        help="decode mode: keep the last N bins (default: all short)",
    )
    ap.add_argument(
        "--max-bin-ms", type=float, default=500.0, help="cutoff when --steps is 0 (default 500 ms)"
    )
    a = ap.parse_args()

    with Path(a.csv).open() as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        sys.exit("empty trace")
    per = collections.defaultdict(collections.Counter)
    calls = collections.defaultdict(collections.Counter)
    kern = collections.defaultdict(collections.Counter)
    if a.marker:
        if a.marker_count < 1:
            sys.exit("--marker-count must be >= 1")
        ix = sorted(int(r["End_Timestamp"]) for r in rows if a.marker in r["Kernel_Name"])
        if not ix:
            sys.exit(f"no {a.marker!r} kernels in {a.csv}: cannot cut ubatch bins")
        bounds = [ix[i] for i in range(0, len(ix), a.marker_count)]
        for r in rows:
            s = int(r["Start_Timestamp"])
            b = bisect.bisect_left(bounds, s)
            dur = (int(r["End_Timestamp"]) - s) / 1e6
            per[b][classify(r["Kernel_Name"])] += dur
            calls[b][r["Kernel_Name"]] += 1
            kern[b][r["Kernel_Name"]] += dur
    elif a.no_bins:
        for r in rows:
            s = int(r["Start_Timestamp"])
            dur = (int(r["End_Timestamp"]) - s) / 1e6
            per[0][classify(r["Kernel_Name"])] += dur
            calls[0][r["Kernel_Name"]] += 1
            kern[0][r["Kernel_Name"]] += dur
    else:
        ix = sorted(
            int(r["Start_Timestamp"]) for r in rows if "lightning_indexer" in r["Kernel_Name"]
        )
        if not ix:
            sys.exit(
                f"no lightning_indexer kernels in {a.csv}: no indexer calls, cannot cut "
                "ubatch bins (model has no indexer, or this is not a prefill/decode trace); "
                "pass --marker for a non-indexer model"
            )

        bounds = [ix[i] for i in range(0, len(ix) - a.qsa + 1, a.qsa)]
        for r in rows:
            s = int(r["Start_Timestamp"])
            b = 0
            lo, hi = 0, len(bounds)
            while lo < hi:
                mid = (lo + hi) // 2
                if bounds[mid] <= s:
                    lo = mid + 1
                else:
                    hi = mid
            b = lo - 1
            if b < 0:
                continue
            dur = (int(r["End_Timestamp"]) - s) / 1e6
            per[b][classify(r["Kernel_Name"])] += dur
            calls[b][r["Kernel_Name"]] += 1
            kern[b][r["Kernel_Name"]] += dur

    labels = [c for c, _ in CLASSES] + ["other"]
    out = []
    for b in sorted(per):
        row = {"bin": b, "n_kv": a.tokens * (b + 1), "total_ms": sum(per[b].values())}
        for lab in labels:
            row[lab] = per[b][lab]
        out.append(row)

    if a.decode:
        bins = sorted(per)
        if a.no_bins:
            keep = bins
        elif a.steps:
            keep = bins[-a.steps :]
        else:
            keep = [b for b in bins if sum(per[b].values()) <= a.max_bin_ms]
        if not keep:
            sys.exit(f"no decode bins under {a.max_bin_ms:g} ms: is this a tg trace?")
        print(f"# bins: {len(bins)} total, keeping {len(keep)} (last {a.steps or 'short'})")
        for b in bins:
            mark = "*" if b in keep else " "
            print(
                f"# {mark} bin {b:3d} {sum(per[b].values()):9.1f} ms "
                f"{sum(calls[b].values()):6d} kernels"
            )
        total = collections.Counter()
        count = collections.Counter()
        for b in keep:
            for name, dur in kern[b].items():
                total[name] += dur
                count[name] += calls[b][name]
        bins_total = sum(sum(per[b].values()) for b in keep)
        print(
            f"# {len(keep)} decode bins, median {statistics.median([sum(per[b].values()) for b in keep]):.1f} ms/bin"
        )
        print(f"{'kernel':48s} {'calls':>8} {'mean_us':>9} {'total_ms':>9} {'%':>6}")
        for name, dur in total.most_common():
            print(
                f"{name[:48]:48s} {count[name]:8d} {dur / count[name] * 1000:9.1f} "
                f"{dur:9.1f} {100 * dur / bins_total:6.1f}"
            )
        print(f"{'TOTAL':48s} {sum(count.values()):8d} {'':9s} {bins_total:9.1f} {100.0:6.1f}")
        print()
        by_class = collections.Counter()
        for name, dur in total.items():
            by_class[classify(name)] += dur
        print("by class: " + "  ".join(f"{k}={v:.1f} ms" for k, v in by_class.most_common()))
        return

    if a.json:
        print(json.dumps(out, indent=1))
        return

    print(f"{'ub':>3} {'n_kv':>7} " + "".join(f"{lab:>11}" for lab in labels) + f"{'total':>10}")
    for r in out:
        print(
            f"{r['bin']:3d} {r['n_kv']:7d} "
            + "".join(f"{r[lab]:11.1f}" for lab in labels)
            + f"{r['total_ms']:10.1f}"
        )
    if len(out) > 1:
        first, last = out[0], out[-1]
        print(
            f"\ngrowth bin {first['bin']} -> {last['bin']} (n_kv {first['n_kv']} -> {last['n_kv']}):"
        )
        for lab in labels:
            if first[lab] > 0:
                print(
                    f"  {lab:12s} {first[lab]:8.1f} -> {last[lab]:8.1f} ms  "
                    f"x{last[lab] / first[lab]:5.2f}  (+{last[lab] - first[lab]:7.1f})"
                )
        print(
            f"  {'total':12s} {first['total_ms']:8.1f} -> {last['total_ms']:8.1f} ms  "
            f"x{last['total_ms'] / first['total_ms']:5.2f}"
        )


if __name__ == "__main__":
    main()
