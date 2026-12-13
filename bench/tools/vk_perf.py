#!/usr/bin/env python3
"""Aggregate a `GGML_VK_PERF_LOGGER=1` llama-bench log into per-op dispatch time.

The Vulkan backend prints one block per graph compute:

    ----------------
    Vulkan Timings:
    mul_mat_vec_q4_0_q8_1: 1000 x 3.50 us = 3500 us (12.3 GFLOPS/s)
    ...
    Total time: 55000 us.

A decode run submits one graph per token, so the last N blocks are the decode
steps and everything before them is the context fill. `--steps N` keeps the last
N blocks and reports the mean per block (i.e. per token) for every op, sorted by
time. Compare two depths by running this on each log and diffing the table.

Usage:
    bench/tools/vk_perf.py LOG [--steps 16] [--kind tg]
    bench/tools/vk_perf.py LOG --blocks          # per-block totals only

This parses stderr captured by `run.py b abs ... --env GGML_VK_PERF_LOGGER=1`.
The t/s in that log is not usable (the logger prints inside the graph compute);
only the op breakdown is.
"""

from __future__ import annotations

import argparse
import collections
import re
import statistics
import sys
from pathlib import Path

LINE = re.compile(r"^(?P<name>.+?): (?P<count>\d+) x (?P<mean>[0-9.]+) us = (?P<total>[0-9.]+) us")
TOTAL = re.compile(r"^Total time: ([0-9.]+) us\.")


def blocks(path: Path) -> list[dict[str, tuple[int, float]]]:
    """Split the log into graph blocks: op -> (calls, total us) inside one block."""
    out: list[dict[str, tuple[int, float]]] = []
    cur: dict[str, tuple[int, float]] | None = None
    for line in path.read_text(errors="replace").splitlines():
        if line.strip() == "Vulkan Timings:":
            cur = {}
            out.append(cur)
            continue
        if cur is None:
            continue
        if TOTAL.match(line):
            cur = None
            continue
        m = LINE.match(line)
        if m:
            name = m.group("name")
            calls, total = int(m.group("count")), float(m.group("total"))
            prev_c, prev_t = cur.get(name, (0, 0.0))
            cur[name] = (prev_c + calls, prev_t + total)
    return [b for b in out if b]


def main() -> int:
    ap = argparse.ArgumentParser(description="aggregate GGML_VK_PERF_LOGGER blocks")
    ap.add_argument("log")
    ap.add_argument("--steps", type=int, default=16, help="keep the last N blocks (default 16)")
    ap.add_argument("--blocks", action="store_true", help="print per-block totals only")
    ap.add_argument("--min-ms", type=float, default=0.0, help="hide ops below this total")
    a = ap.parse_args()

    bs = blocks(Path(a.log))
    if not bs:
        sys.exit(f"no Vulkan Timings blocks in {a.log}: was GGML_VK_PERF_LOGGER=1 set?")

    if a.blocks:
        for i, b in enumerate(bs):
            print(f"block {i:4d}  {sum(t for _, t in b.values()) / 1000:9.2f} ms  {len(b)} ops")
        return 0

    keep = bs[-a.steps :]
    total: collections.Counter[str] = collections.Counter()
    count: collections.Counter[str] = collections.Counter()
    for b in keep:
        for name, (calls, us) in b.items():
            total[name] += us
            count[name] += calls
    per_block = sum(total.values()) / len(keep) / 1000

    print(f"# {len(keep)} blocks, {per_block:.2f} ms/block (token)")
    print(f"{'op':52s} {'calls/blk':>9} {'mean_us':>9} {'ms/blk':>8} {'%':>6}")
    for name, us in total.most_common():
        ms = us / len(keep) / 1000
        if ms < a.min_ms:
            continue
        print(
            f"{name[:52]:52s} {count[name] / len(keep):9.1f} "
            f"{us / count[name]:9.1f} {ms:8.2f} {100 * us / sum(total.values()):6.1f}"
        )
    print(f"{'TOTAL':52s} {'':9s} {'':9s} {per_block:8.2f} {100.0:6.1f}")
    spread = statistics.pstdev([sum(t for _, t in b.values()) / 1000 for b in keep])
    print(f"# block sd {spread:.2f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
