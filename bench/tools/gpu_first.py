#!/usr/bin/env python3
"""Put this APU into the measured benchmark configuration: 65 W ceiling, frugal CPU.

What: sets `platform_profile=performance` (raises the package budget from ~30 W to
~65 W), `cpufreq/boost=0` and EPP=`power` on every policy, so the CPU stays at its
2.0 GHz nominal and leaves the package headroom to the GPU.

Why: on this part the CPU and GPU share one power budget. Measured 2026-12-13:
8 CPU spinners at boost=1 pin the GPU to 600 MHz (its minimum); with boost=0 the
GPU holds 2.64 GHz in the same test. Prefill `pp2048@16K` goes 258.5 -> 281.8 t/s
(+9 %), `tg128` 15.95 -> 15.70 (-1.6 %). Decode trades a little for prefill.

When: once per boot/session before a benchmark run, and after any profile change
(`tuned-ppd` re-applies its own EPP on a profile switch).

Not for: leaving applied for interactive work (the CPU is capped at 2.0 GHz).
Use `--revert` for the stock `balanced` configuration, which is what every row in
`BENCHMARKS.md` before 2026-12-13 used.

Usage (needs CAP_SYS_ADMIN, so run it through run0):

    run0 ./bench/tools/gpu_first.py                 # 65 W, CPU capped at nominal (2.0 GHz)
    run0 ./bench/tools/gpu_first.py --cpu-max 3.5   # 65 W, CPU capped at 3.5 GHz (boost on)
    run0 ./bench/tools/gpu_first.py --revert        # balanced / boost / balance_performance
    ./bench/tools/gpu_first.py --show               # read-only, no privileges needed

EPP is written at the policy level (`cpufreq/policy*/energy_performance_preference`);
per-CPU paths return EBUSY when the policy owns them.
"""

from __future__ import annotations

import argparse
import glob
import sys
import time

PROFILE = "/sys/firmware/acpi/platform_profile"
BOOST = "/sys/devices/system/cpu/cpufreq/boost"
POLICIES = sorted(glob.glob("/sys/devices/system/cpu/cpufreq/policy*"))
APPLY = ("performance", "0", "power")
REVERT = ("balanced", "1", "balance_performance")
# with a frequency cap the CPU keeps boost below the cap and idles frugally; the
# package stayed at 38-45 W of the 65 W budget with boost off, so there is room
CAP_POLICY = ("boost", "powersave", "balance_power")


def read(path: str) -> str:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError as exc:
        return f"<{exc.strerror}>"


def show() -> None:
    print(f"platform_profile {read(PROFILE)}")
    print(f"boost            {read(BOOST)}")
    for p in POLICIES:
        print(
            f"{p.split('/')[-1]:9s} epp={read(p + '/energy_performance_preference'):18s} "
            f"gov={read(p + '/scaling_governor'):12s} max_khz={read(p + '/scaling_max_freq')}"
        )


def write(path: str, value: str) -> bool:
    try:
        with open(path, "w") as f:
            f.write(value + "\n")
        return True
    except OSError as exc:
        print(f"  {path}: {exc.strerror}", file=sys.stderr)
        return False


def apply_cap(ghz: float) -> int:
    """65 W profile, CPU boost allowed up to `ghz`, frugal idle policy.

    `cpuinfo_max_freq` is the nominal clock while `boost=0`, so the frequency cap
    is out of range until boost is enabled: enable it and wait for the range to
    widen before writing the cap, otherwise the kernel rejects it with EINVAL.
    """
    failed = 0
    if read(PROFILE) != "performance":
        failed += not write(PROFILE, "performance")
    if read(BOOST) != "1":
        failed += not write(BOOST, "1")
    khz = int(ghz * 1_000_000)
    for p in POLICIES:
        top = int(read(p + "/cpuinfo_max_freq") or 0)
        for _ in range(20):
            if top >= khz:
                break
            time.sleep(0.1)
            top = int(read(p + "/cpuinfo_max_freq") or 0)
        cap = str(min(khz, top))
        if top < khz:
            print(f"  {p}: boost max {top} kHz < requested {khz} kHz, clamping", file=sys.stderr)
        for name, value in (
            ("scaling_governor", CAP_POLICY[1]),
            ("energy_performance_preference", CAP_POLICY[2]),
            ("scaling_max_freq", cap),
        ):
            path = f"{p}/{name}"
            if read(path) != value:
                failed += not write(path, value)
    show()
    return 1 if failed else 0


def apply(state: tuple[str, str, str]) -> int:
    wanted, boost, epp = state
    failed = 0
    cur = read(PROFILE)
    if cur != wanted:
        failed += not write(PROFILE, wanted)
    if read(BOOST) != boost:
        failed += not write(BOOST, boost)
    for p in POLICIES:
        target = p + "/energy_performance_preference"
        if read(target) != epp:
            failed += not write(target, epp)
    show()
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="benchmark power/CPU configuration")
    ap.add_argument(
        "--revert", action="store_true", help="restore balanced/boost/balance_performance"
    )
    ap.add_argument("--show", action="store_true", help="print current state only")
    ap.add_argument(
        "--cpu-max", type=float, metavar="GHZ", help="allow boost up to GHZ instead of boost off"
    )
    a = ap.parse_args()
    if a.show:
        show()
        return 0
    if a.revert:
        return apply(REVERT)
    if a.cpu_max:
        return apply_cap(a.cpu_max)
    return apply(APPLY)


if __name__ == "__main__":
    sys.exit(main())
