#!/usr/bin/env python3
"""Bucket a rocprofv3 kernel trace by ubatch and classify kernels.

Why: a single windowed trace is useless for cost attribution (per-call times
drift ~1.8x between runs, and a fixed window catches whatever happens to be
there). During a prefill the KV cache grows monotonically, so binning by ubatch
gives N different depths *inside one run* with no cross-run drift.

Usage:
  trace_bins.py CSV [--qsa 11] [--tokens 512] [--json]

Bins are cut at the QSA indexer calls: a graph issues exactly one per QSA layer,
so every --qsa calls start a new ubatch.
"""

import argparse
import collections
import csv
import json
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
    ap.add_argument("--qsa", type=int, default=11, help="indexer calls per ubatch (QSA layers)")
    ap.add_argument(
        "--tokens", type=int, default=512, help="tokens per ubatch, for the n_kv column"
    )
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    with Path(a.csv).open() as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        sys.exit("empty trace")
    ix = sorted(int(r["Start_Timestamp"]) for r in rows if "lightning_indexer" in r["Kernel_Name"])
    if not ix:
        sys.exit("no indexer calls: cannot cut ubatch bins")

    bounds = [ix[i] for i in range(0, len(ix) - a.qsa + 1, a.qsa)]
    per = collections.defaultdict(collections.Counter)
    calls = collections.defaultdict(collections.Counter)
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

    labels = [c for c, _ in CLASSES] + ["other"]
    out = []
    for b in sorted(per):
        row = {"bin": b, "n_kv": a.tokens * (b + 1), "total_ms": sum(per[b].values())}
        for lab in labels:
            row[lab] = per[b][lab]
        out.append(row)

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
