#!/usr/bin/env python3
"""Unattended full run: build both dual-backend trees, then the whole suite.

What: waits until no benchmark owns the GPU, builds `llama-upstream-dual` and
`llama-fork-dual` (same upstream base, one with `patches/series`), then runs
`run.py suite --plan bench/suite.json`: pp2048 at 0/16K/64K/128K for both builds
and both backends, one logits file per (build, kv), and the KLD pair matrix.

Why: the build and the suite take about 2.5 hours, and the two must not overlap -
a compile steals package power and moves the GPU clocks, which invalidates any
benchmark row measured at the same time.

Usage:
    bench/tools/full_suite.py --tag cfg1214            # build (if needed) + suite
    bench/tools/full_suite.py --tag cfg1214 --no-build # suite only

Logs: results/runs/<tag>/driver.log (plus each run.py log next to it).

Not for: interactive tuning (use run.py directly); this is the release-shaped,
one-shot measurement of the whole matrix.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = "/var/home/fine/llama-swap/bench/direct/src"
BUILDS = {
    "llama-upstream-dual": "upstream master, no patches",
    "llama-fork-dual": "upstream master + patches/series",
}
OWNERS = ("llama-bench", "llama-perplexity")


def gpu_busy() -> list[str]:
    busy = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) == os.getpid():
            continue
        try:
            with open(f"/proc/{entry}/cmdline", "rb") as f:
                argv = f.read().decode(errors="ignore").split("\0")
        except OSError:
            continue
        if argv and os.path.basename(argv[0]) in OWNERS:
            busy.append(f"{entry}:{' '.join(argv[:2])}")
    return busy


def wait_idle(limit_s: int = 3600) -> None:
    start = time.monotonic()
    while True:
        busy = gpu_busy()
        if not busy:
            return
        if time.monotonic() - start > limit_s:
            sys.exit(f"GPU still busy after {limit_s}s: {'; '.join(busy)}")
        print(f"waiting for GPU: {'; '.join(busy)}", flush=True)
        time.sleep(30)


def run(cmd: list[str], log: str) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    with open(log, "a") as fh:
        fh.write(f"\n+ {' '.join(cmd)}\n")
        fh.flush()
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        sys.exit(f"failed rc={rc}: {' '.join(cmd)} (see {log})")


def build(tree: str, log: str, jobs: int) -> None:
    src = os.path.join(SRC, tree)
    if not os.path.isdir(os.path.join(src, ".git")) and not os.path.isfile(
        os.path.join(src, ".git")
    ):
        sys.exit(f"missing worktree {src}")
    cmd = [
        "distrobox",
        "enter",
        "steambox",
        "--",
        "bash",
        "-lc",
        "export PATH=/opt/rocm/bin:$PATH; "
        f"cd {REPO} && SRC={src} BUILD={src}/build JOBS={jobs} bash bench/build_igpu.sh",
    ]
    run(cmd, log)


def main() -> int:
    ap = argparse.ArgumentParser(description="build both trees, then run the suite")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--plan", default=os.path.join(REPO, "bench/suite.json"))
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--jobs", type=int, default=14)
    a = ap.parse_args()

    d = os.path.join("/var/home/fine/llama-swap/bench/direct/results/runs", a.tag)
    os.makedirs(d, exist_ok=True)
    log = os.path.join(d, "driver.log")

    wait_idle()
    if not a.no_build:
        for tree in BUILDS:
            print(f"building {tree} ({BUILDS[tree]})", flush=True)
            build(tree, log, a.jobs)
    cmd = [os.path.join(REPO, "bench/run.py"), "suite", a.tag, "--plan", a.plan]
    run(cmd, log)
    print(f"done: {log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
