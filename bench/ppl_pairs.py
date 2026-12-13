#!/usr/bin/env python3
"""Paired perplexity comparison across KV types.

Reads results/ppl-chunks.jsonl: one row per (kv, chunk) with the per-chunk PPL
that llama-perplexity prints as [i]PPL. Chunks are the same text for every arm,
so the comparison is paired and text variance cancels.

Reports mean PPL, and paired delta of ln(PPL) vs a reference with a 95% CI.
A CI that contains 0 means "indistinguishable on this corpus".
"""

import json
import math
import pathlib
import sys

import benv

ROOT = pathlib.Path(benv.get_path("BENCH_ROOT", "/var/home/fine/llama-swap/bench/direct"))
SRC = ROOT / "results" / "ppl-chunks.jsonl"
OUT = ROOT / "results" / "ppl-pairs.txt"  # overridable below


def load(src):
    arms = {}
    for line in src.read_text().splitlines():
        r = json.loads(line)
        arms.setdefault(r["kv"], {})[r["chunk"]] = r["ppl"]
    return arms


def paired(a, b, name_a, name_b):
    common = sorted(set(a) & set(b))
    if len(common) < 3:
        return f"{name_a} vs {name_b}: not enough paired chunks ({len(common)})"
    d = [math.log(b[i]) - math.log(a[i]) for i in common]
    n = len(d)
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / (n - 1)
    se = math.sqrt(var / n)
    ci = 1.96 * se
    lo, hi = mean - ci, mean + ci
    if lo <= 0.0 <= hi:
        verdict = "indistinguishable (CI contains 0)"
    elif hi < 0.0:
        verdict = f"{name_b} has LOWER ppl (better on this corpus)"
    else:
        verdict = f"{name_b} has HIGHER ppl (worse on this corpus)"
    return (
        f"{name_a} -> {name_b}: n={n} mean dlnPPL={mean:+.6f} "
        f"95%CI=[{lo:+.6f},{hi:+.6f}]  {verdict}"
    )


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    src = pathlib.Path(a.src)
    out = pathlib.Path(a.out)
    if not src.exists():
        print(f"missing {src}", file=sys.stderr)
        return 2
    arms = load(src)
    out = ["=== paired perplexity (same chunks, same text) ==="]
    for kv, vals in sorted(arms.items()):
        m = sum(math.exp(math.log(v)) for v in vals.values()) / len(vals)
        out.append(f"{kv:8s} chunks={len(vals):3d} meanPPL={m:.6f}")

    ref = "f16" if "f16" in arms else ("q8_0" if "q8_0" in arms else None)
    if ref:
        for kv in sorted(arms):
            if kv == ref:
                continue
            out.append(paired(arms[ref], arms[kv], ref, kv))
    if "q8_0" in arms and "q4_0" in arms:
        out.append(paired(arms["q8_0"], arms["q4_0"], "q8_0", "q4_0"))

    text = "\n".join(out)
    print(text)
    out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
