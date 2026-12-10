#!/usr/bin/env python3
"""Parse the last GGML_VK_PERF_LOGGER block into results/vulkan-attribution.txt."""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
LOGS = RES / "logs"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="server-vk-perf-64k-*.log")
    ap.add_argument("--out", default="vulkan-attribution.txt")
    ap.add_argument("--raw", default="vulkan-timings-last.txt")
    a = ap.parse_args()
    logs = sorted(LOGS.glob(a.glob), key=lambda p: p.stat().st_mtime)
    if not logs:
        print("no server-vk-perf log")
        return 1
    text = logs[-1].read_text(errors="replace")
    blocks = text.split("Vulkan Timings:")
    if len(blocks) < 2:
        print("no Vulkan Timings block")
        return 1
    block = blocks[-1]
    (RES / a.raw).write_text("Vulkan Timings:" + block)

    rows = {}
    for line in block.splitlines():
        m = re.match(r"^\s*(.+?):\s*(\d+)\s*x\s*([\d.]+)\s*us\s*=\s*([\d.]+)\s*us"
                     r"(?:\s*\(([\d.eE+-]+)\s*GFLOPS/s\))?", line)
        if not m:
            continue
        op, n, avg, total, gflops = m.groups()
        r = rows.setdefault(op, {"us": 0.0, "flops": 0.0, "gf": None})
        r["us"] += float(total)
        if gflops:
            r["gf"] = float(gflops)
    if not rows:
        print("no rows parsed")
        return 1
    grand = sum(r["us"] for r in rows.values())
    out = []
    for op, r in sorted(rows.items(), key=lambda kv: -kv[1]["us"]):
        pct = 100.0 * r["us"] / grand if grand else 0
        gf = f"{r['gf']:.1f}" if r["gf"] is not None else ""
        out.append(f"{op} {r['us']:.0f} {pct:.1f}% {gf}")
    (RES / a.out).write_text("\n".join(out) + "\n")
    print(f"parsed {len(rows)} pipelines, {grand/1e6:.1f}s total")
    for line in out[:12]:
        print(" ", line)

if __name__ == "__main__":
    sys.exit(main())
