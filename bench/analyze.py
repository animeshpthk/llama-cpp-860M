#!/usr/bin/env python3
"""Summarize runs.jsonl / probes.jsonl from prefill_ab.py."""

import argparse
import collections
import json
import statistics
from pathlib import Path

import benv

RESULTS = Path(benv.get_path("BENCH_ROOT", "/var/home/fine/llama-swap/bench/direct")) / "results"


def load(path):
    rows = []
    p = Path(path)
    if not p.exists():
        return rows
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def probes():
    rows = load(RESULTS / "probes.jsonl")
    if not rows:
        return
    print("\n== fit probes ==")
    print(
        "{:<16} {:>10} {:>8} {:>8} {:>10} {:>8}".format(
            "label", "fit_mib", "n_ctx", "gtt", "mem_avail", "rss"
        )
    )
    for r in sorted(rows, key=lambda x: x.get("fit_target", 0)):
        print(
            "{:<16} {:>10} {:>8} {:>8.2f} {:>10.0f} {:>8.0f}".format(
                r["label"],
                r.get("fit_target"),
                r.get("server_ctx"),
                r.get("gtt_gib") or 0,
                r.get("mem_avail_mib") or 0,
                r.get("peak_rss_mib") or 0,
            )
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default=str(RESULTS / "runs.jsonl"))
    ap.add_argument("--base", default="base-131k-64k")
    args = ap.parse_args()

    probes()
    rows = load(args.jsonl)
    if not rows:
        print("no runs yet")
        return

    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["label"], r["kind"], r["depth"])].append(r)

    print("\n== per run ==")
    fmt = "{:<16} {:<12} {:>8} {:>8} {:>4} {:>10} {:>10} {:>10} {:>7} {:>7} {:>7}"
    print(
        fmt.format(
            "label",
            "kind",
            "depth",
            "srv_ctx",
            "n",
            "pp_med",
            "pp_min",
            "pp_max",
            "temp",
            "gtt",
            "rss",
        )
    )
    for key in sorted(groups):
        label, kind, depth = key
        rs = groups[key]
        pp = [r["pp"] for r in rs if r.get("pp")]
        if not pp:
            continue
        ctx = next((r.get("server_ctx") or r.get("ctx") for r in rs), None)
        print(
            fmt.format(
                label,
                kind,
                depth,
                ctx or "?",
                len(pp),
                f"{statistics.median(pp):.1f}",
                f"{min(pp):.1f}",
                f"{max(pp):.1f}",
                f"{max((r.get('peak_temp_c') or r.get('temp_c') or 0) for r in rs):.1f}",
                f"{max((r.get('peak_gtt_gib') or r.get('gtt_gib') or 0) for r in rs):.2f}",
                f"{max((r.get('peak_rss_mib') or 0) for r in rs):.0f}",
            )
        )

    base = collections.defaultdict(list)
    for r in rows:
        if r["label"] == args.base and r.get("pp"):
            base[(r["kind"], r["depth"])].append(r["pp"])

    print(f"\n== ratios vs {args.base} ==")
    ratios = collections.defaultdict(list)
    for r in rows:
        if r["label"] != args.base and r.get("pp"):
            b = base.get((r["kind"], r["depth"]))
            if b:
                ratios[(r["label"], r["kind"], r["depth"])].append(r["pp"] / statistics.median(b))
    for key in sorted(ratios):
        vals = ratios[key]
        print(
            f"{key[0]:<18} {key[1]:<12} {key[2]:>8}  "
            f"x{statistics.median(vals):.3f}  (n={len(vals)})"
        )

    bad = [r for r in rows if r.get("watchdog_abort")]
    if bad:
        print("\n== watchdog aborts ==")
        for r in bad:
            print(r["label"], r["kind"], r["depth"], r["watchdog_abort"])


if __name__ == "__main__":
    main()
