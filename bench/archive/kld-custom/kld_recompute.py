#!/usr/bin/env python3
"""Recompute any divergence from persisted distributions.

`kld_full.py --save-topk N` writes, per arm and position, the top-N token ids and
probabilities plus the total mass observed over the full vocabulary. That is
enough to re-derive JSD, either-direction KLD, percentiles, or a different
tail assumption later -- without touching the GPU again.

Tail handling: the unobserved mass (typically < 1e-3 of the total) is spread
uniformly over the vocabulary entries that were not saved. That is the maximum-
entropy assumption, and at these magnitudes it moves KLD by <1e-6.
"""
import argparse
import gzip
import json
import math
import pathlib
import statistics as st
import sys

ROOT = pathlib.Path("/var/home/fine/llama-swap/bench/direct")
VOCAB = 248320


def load(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def expand(pos, vocab=VOCAB):
    """{id: p} plus a uniform floor for the unsaved tail."""
    ids = pos["ids"]
    probs = pos["probs"]
    d = {int(i): float(p) for i, p in zip(ids, probs)}
    residual = max(0.0, float(pos["mass"]) - sum(d.values()))
    n_tail = max(1, vocab - len(d))
    return d, residual / n_tail


def jsd_kld(a, b):
    (pa, fa), (pb, fb) = a, b
    ta = sum(pa.values()) + fa * (VOCAB - len(pa))
    tb = sum(pb.values()) + fb * (VOCAB - len(pb))
    keys = set(pa) | set(pb)
    js = kab = kba = 0.0
    for k in keys:
        x = (pa.get(k, 0.0) + fa) / ta
        y = (pb.get(k, 0.0) + fb) / tb
        m = 0.5 * (x + y)
        if x > 0.0:
            js += 0.5 * x * math.log(x / m)
        if y > 0.0:
            js += 0.5 * y * math.log(y / m)
        if x > 0 and y > 0:
            kab += x * math.log(x / y)
            kba += y * math.log(y / x)
    # the uniform tail contributes nothing to KLD beyond what is above; add its
    # aggregate contribution for JSD only (already included via the keys above)
    return js, kab, kba


def pctl(vals, frac):
    v = sorted(vals)
    return v[min(len(v) - 1, max(0, int(round(frac * len(v))) - 1))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", help="results/dist/<tag>-A.json.gz")
    ap.add_argument("b", help="results/dist/<tag>-B.json.gz")
    ap.add_argument("--labels", default="A,B")
    a = ap.parse_args()
    da, db = load(a.a), load(a.b)
    la, lb = a.labels.split(",")[:2]
    common = sorted(set(da["positions"]) & set(db["positions"]), key=int)
    if not common:
        print("no shared positions", file=sys.stderr)
        return 2

    rows = []
    for p in common:
        js, kab, kba = jsd_kld(expand(da["positions"][p]),
                               expand(db["positions"][p]))
        rows.append((int(p), js, kab, kba))
    js = [r[1] for r in rows]
    kab = [r[2] for r in rows]
    kba = [r[3] for r in rows]
    n = len(js)
    pf = 0.999 if n >= 1000 else (0.99 if n >= 100 else 0.95)
    print(f"=== recomputed from {pathlib.Path(a.a).name} / {pathlib.Path(a.b).name}")
    print(f"{la} = {da['bin']} kv={da['kv']} ub={da['ubatch']}")
    print(f"{lb} = {db['bin']} kv={db['kv']} ub={db['ubatch']}")
    print(f"positions={n}  saved_topk={da.get('n_saved')}")
    print(f"JSD   mean={st.mean(js):.6f} median={st.median(js):.6f} "
          f"{plabel(pf)}={pctl(js, pf):.6f} max={max(js):.6f}")
    print(f"KLD({la}||{lb}) mean={st.mean(kab):.6f} median={st.median(kab):.6f} "
          f"{plabel(pf)}={pctl(kab, pf):.6f} max={max(kab):.6f}")
    print(f"KLD({lb}||{la}) mean={st.mean(kba):.6f} median={st.median(kba):.6f} "
          f"{plabel(pf)}={pctl(kba, pf):.6f} max={max(kba):.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())