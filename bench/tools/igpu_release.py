#!/usr/bin/env python3
"""igpu release checklist: is the dual-backend binary as fast and as correct as
the single-backend builds it replaces?

What it does (the order in `bench/docs/RELEASE-igpu.md`):

1. lists devices on the dual binary
2. 16K `pp2048`, interleaved dual/single/dual/single per backend; the test is
   the mean of the two paired differences, so a monotone clock ramp cancels
3. 64K `pp2048`, record only
4. `FLASH_ATTN_EXT` op counts on all four binaries
5. 8K PPL on all four binaries
6. the verdict, written to `<out>/verdict.txt`

Why a separate gate: the suite measures "ours vs upstream"; this one answers the
release question "does the dual build lose anything against the single builds".
They are different comparisons and must not share a table.

Usage:
    bench/tools/igpu_release.py --dual <dual>/llama-bench \
        --vk <vk>/llama-bench --hip <hip>/llama-bench [--out DIR]
    ... --no-ops --no-ppl --depths 1024 --reps 1      # fast orchestration test

Bounded like the shell gate it replaces: every run is under the memory guard and
a timeout; one GPU owner (the runner refuses to start while another bench runs).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run as runner

BASE = [
    "-m",
    str(runner.MODEL),
    "-fa",
    "on",
    "-ngl",
    "999",
    "-ctk",
    "q8_0",
    "-ctv",
    "q8_0",
    "-lm",
    "mmap",
    "-lzm",
    "on",
    "-ot",
    "per_layer_token_embd=CPU",
]
RESULTS = Path(runner.ROOT, "results")


def sibling(binary: str, name: str) -> str | None:
    path = Path(binary).parent / name
    return str(path) if os.access(path, os.X_OK) else None


class Gate:
    def __init__(self, a) -> None:
        self.a = a
        self.out = Path(a.out or RESULTS / f"igpu-checklist-{time.strftime('%Y%m%d-%H%M')}")
        self.logs = self.out / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.sum = self.out / "summary.txt"
        self.sum.write_text("")
        self.runtime = (
            runner.RUNTIME_BUNDLE
            if (runner.bundle_dir() / "lib/libhipblas.so.3").exists()
            else runner.RUNTIME_CONTAINER
        )

    def say(self, text: str) -> None:
        print(text, flush=True)
        with self.sum.open("a") as fh:
            fh.write(text + "\n")

    def run(self, name: str, argv: list[str], timeout: int) -> str:
        log = str(self.logs / name)
        rc = runner.execute(log, argv, self.runtime, [], timeout=timeout)
        if rc != 0:
            self.say(f"  {name}: rc={rc} (log {log})")
        return log

    # -- stages ------------------------------------------------------------
    def devices(self) -> None:
        self.say("== devices (dual) ==")
        p = subprocess.run([self.a.dual, "--list-devices"], capture_output=True, text=True)
        body = p.stdout + p.stderr
        tail = body[body.find("Available devices") :] if "Available devices" in body else body
        for line in tail.strip().splitlines():
            self.say(line)

    def pp(self, label: str, binary: str, dev: str, depth: int, timeout: int) -> None:
        argv = [binary, *BASE, "-p", "2048", "-n", "0", "-d", str(depth), "-r", str(self.a.reps)]
        if dev:
            argv += ["--device", dev]
        log = self.run(f"pp-{label}.log", argv, timeout)
        text = Path(log).read_text()
        row = next((ln for ln in text.splitlines() if ln.startswith("| qwen")), "")
        m = re.search(r"([0-9.]+) ± +([0-9.]+)", row)
        ts, sd = (m.group(1), m.group(2)) if m else ("0", "0")
        self.say(f"{label} pp2048 d={depth}{f' [{dev}]' if dev else ''}  {ts} ± {sd} t/s")
        (self.out / f"pp-{label}.txt").write_text(f"{ts} {sd} {self.a.reps}\n")

    def ops(self, label: str, binary: str, dev: str) -> None:
        tool = sibling(binary, "test-backend-ops")
        if not tool:
            self.say(f"{label} ops: NO test-backend-ops")
            return
        argv = [tool, "-o", "FLASH_ATTN_EXT"] + (["-b", dev] if dev else [])
        log = self.run(f"ops-{label}.log", argv, 3600)
        lines = Path(log).read_text().splitlines()
        passed = next((ln for ln in reversed(lines) if "tests passed" in ln), "NO SUMMARY")
        fails = sum(1 for ln in lines if ln.startswith("FAIL"))
        self.say(f"{label} ops: {passed} fails={fails}")
        (self.out / f"ops-{label}.txt").write_text(passed + "\n")

    def ppl(self, label: str, binary: str, dev: str) -> None:
        tool = sibling(binary, "llama-perplexity")
        if not tool:
            self.say(f"{label} ppl: NO llama-perplexity")
            return
        sample = RESULTS / "ppl-sample.txt"
        argv = [tool, *BASE, "-f", str(sample), "-c", "8192", "--chunks", "1", "-t", "7"]
        if dev:
            argv += ["--device", dev]
        log = self.run(f"ppl-{label}.log", argv, 1200)
        m = re.search(r"Final estimate: PPL = ([0-9.]+)", Path(log).read_text())
        value = m.group(1) if m else "0"
        self.say(f"{label} 8K PPL: {value}")
        (self.out / f"ppl-{label}.txt").write_text(value + "\n")

    # -- verdict -----------------------------------------------------------
    def read(self, name: str) -> float:
        try:
            return float((self.out / name).read_text().split()[0])
        except (OSError, ValueError, IndexError):
            return 0.0

    def verdict(self) -> bool:
        ok = True
        lines = []
        g_depth = int(self.a.depths.split(",")[0])
        for dev in ("vk", "hip"):
            d1, d2 = self.read(f"pp-{dev}-dual-r1.txt"), self.read(f"pp-{dev}-dual-r2.txt")
            s1, s2 = self.read(f"pp-{dev}-single-r1.txt"), self.read(f"pp-{dev}-single-r2.txt")
            name = f"{g_depth // 1024}K pp2048 {dev}"
            if not (d1 and d2 and s1 and s2):
                lines.append(f"{name}: MISSING")
                ok = False
                continue
            p1, p2 = (d1 / s1 - 1) * 100, (d2 / s2 - 1) * 100
            mean_pct = ((d1 + d2) / 2 / ((s1 + s2) / 2) - 1) * 100
            spread = abs(p1 - p2)
            good = mean_pct > -3.0
            ok = ok and good
            note = "drift-dominated" if spread > 2.0 else "stable"
            lines.append(
                f"{name:22s} dual {d1:7.2f}/{d2:7.2f}  single {s1:7.2f}/{s2:7.2f}  "
                f"rounds {p1:+5.2f}%/{p2:+5.2f}%  mean {mean_pct:+5.2f}%  ({note}) -> "
                f"{'PASS' if good else 'FAIL'}"
            )
        for name in ("dual-vk", "dual-hip"):
            v = self.read(f"ppl-{name}.txt")
            single = self.read(f"ppl-{'vk-only' if 'vk' in name else 'hip-only'}.txt")
            if v and single:
                pct = abs(v / single - 1) * 100
                good = pct < 0.005
                ok = ok and good
                lines.append(
                    f"8K PPL {name:15s} dual {v:.4f}  single {single:.4f}  {pct:+.3f}% -> "
                    f"{'PASS' if good else 'FAIL'}"
                )
            else:
                lines.append(f"8K PPL {name:15s} MISSING")
        for name in ("dual-vk", "dual-hip", "vk-only", "hip-only"):
            path = self.out / f"ops-{name}.txt"
            text = path.read_text().strip() if path.exists() else ""
            m = re.search(r"(\d+)/(\d+) tests passed", text)
            good = bool(m) and m.group(1) == m.group(2)
            ok = ok and good
            lines.append(f"ops {name:14s} {text or 'MISSING'} -> {'PASS' if good else 'FAIL'}")
        lines.append("VERDICT: " + ("PASS" if ok else "FAIL"))
        (self.out / "verdict.txt").write_text("\n".join(lines) + "\n")
        self.say("== verdict ==")
        for line in lines:
            self.say(line)
        return ok


def main() -> int:
    ap = argparse.ArgumentParser(description="igpu release checklist")
    ap.add_argument("--dual", required=True, help="dual-backend llama-bench")
    ap.add_argument("--vk", required=True, help="Vulkan-only llama-bench")
    ap.add_argument("--hip", required=True, help="HIP-only llama-bench")
    ap.add_argument("--out")
    ap.add_argument(
        "--depths", default="16384", help="comma list, default 16K (64K unless --skip-64k)"
    )
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--skip-64k", action="store_true")
    ap.add_argument("--no-ops", action="store_true")
    ap.add_argument("--no-ppl", action="store_true")
    a = ap.parse_args()

    g = Gate(a)
    g.devices()
    depths = [int(x) for x in a.depths.split(",") if x]
    for depth in depths:
        g.say(f"== {depth // 1024}K pp2048 (interleaved) ==")
        g.pp("vk-dual-r1", a.dual, "Vulkan0", depth, 1200)
        g.pp("vk-single-r1", a.vk, "", depth, 1200)
        g.pp("hip-dual-r1", a.dual, "ROCm0", depth, 1200)
        g.pp("hip-single-r1", a.hip, "", depth, 1200)
        g.pp("vk-single-r2", a.vk, "", depth, 1200)
        g.pp("vk-dual-r2", a.dual, "Vulkan0", depth, 1200)
        g.pp("hip-single-r2", a.hip, "", depth, 1200)
        g.pp("hip-dual-r2", a.dual, "ROCm0", depth, 1200)
    if not a.skip_64k and depths == [16384]:
        g.say("== 64K pp2048 (record only) ==")
        g.pp("dual-vk64", a.dual, "Vulkan0", 65536, 1800)
        g.pp("dual-hip64", a.dual, "ROCm0", 65536, 1800)
    if not a.no_ops:
        g.say("== FLASH_ATTN_EXT ==")
        g.ops("dual-vk", a.dual, "Vulkan0")
        g.ops("dual-hip", a.dual, "ROCm0")
        g.ops("vk-only", a.vk, "")
        g.ops("hip-only", a.hip, "")
    if not a.no_ppl:
        g.say("== 8K PPL ==")
        g.ppl("dual-vk", a.dual, "Vulkan0")
        g.ppl("dual-hip", a.dual, "ROCm0")
        g.ppl("vk-only", a.vk, "")
        g.ppl("hip-only", a.hip, "")
    return 0 if g.verdict() else 1


if __name__ == "__main__":
    sys.exit(main())
