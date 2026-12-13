#!/usr/bin/env python3
"""Steady-state summary for the KV x sparse sweep.

The first rep of each arm runs cold (no warm-up request), so the median of two
reps understates the steady state by ~5%. Report both reps, the max (steady),
and the ratio to the q8_0 steady value.
"""
import json
import statistics as st

ROWS = "/var/home/fine/llama-swap/bench/direct/results/runs.jsonl"

rows = [json.loads(l) for l in open(ROWS)]
rows = [r for r in rows if str(r.get("label", "")).startswith("kvsparse-")]
by = {}
for r in rows:
    by.setdefault(r["ctk"], []).append(r)

order = ["q8_0", "q4_0", "iq4_nl", "q5_1", "q4_1", "q5_0"]
present = [k for k in order if k in by]
base = max(r["pp"] for r in by["q8_0"]) if "q8_0" in by else None

print(f"{'kv':8s} {'reps':>18s} {'median':>7s} {'steady':>7s} {'vs q8':>7s}")
for kv in present:
    v = [r["pp"] for r in by[kv]]
    steady = max(v)
    ratio = f"{100*steady/base:6.1f}%" if base else "     -"
    print(f"{kv:8s} {'/'.join(f'{x:.1f}' for x in v):>18s} "
          f"{st.median(v):7.1f} {steady:7.1f} {ratio:>7s}")
