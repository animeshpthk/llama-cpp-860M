#!/usr/bin/env python3
"""DRAM read/write bytes and bandwidth from the AMD data-fabric counters.

What: opens the `amd_df` PMU (one event per DRAM channel) with the read/write
"data beats" events from the Zen 5 tables in the Linux kernel
(`tools/perf/pmu-events/arch/x86/amdzen5/data-fabric.json`), runs a command, and
reports bytes moved and GB/s. Each beat is 64 bytes.

Why: the roofline's DRAM number was an op proxy (`peak_ops` dram_add: 2 reads +
1 write). These counters separate the directions and, unlike the proxy, can
measure DRAM traffic inside a real run.

When: to calibrate the proxy, or to answer "is this op bandwidth-bound" for a
shape the proxy cannot isolate.

Not for: gate decisions on its own (it does not change numerics), and it needs
`CAP_PERFMON`. Uncore PMUs are privileged: as uid 1000 with
`kernel.perf_event_paranoid=3` every open returns EACCES. Either grant the
capability to the interpreter once (`sudo setcap cap_perfmon+ep $(readlink -f
$(command -v python3))`) or, if the perf docs hold for this kernel, relax the
sysctl (`sudo sysctl -w kernel.perf_event_paranoid=-1`). `--probe` says which
case you are in.

Usage:
    bench/tools/dram_counters.py --probe
    bench/tools/dram_counters.py --group read  -- llama-bench ...
    bench/tools/dram_counters.py --group write -- llama-bench ...
    bench/tools/dram_counters.py --group read --seconds 5     # idle baseline

One group per invocation: the DF PMU has four counters here, and read+write
needs eight events, so the command is run twice instead of multiplexing.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import struct
import subprocess
import sys
import time

SYS_PERF_EVENT_OPEN = 298
IOC_ENABLE = 0x2400
IOC_DISABLE = 0x2401
DF_DIR = "/sys/bus/event_source/devices/amd_df"
CHANNELS = 4  # amd_umc_0..3 on this APU
BEAT_BYTES = 64  # the kernel tables say "data beats (64 bytes)"
# EventCode = 0x1f + 0x40 * channel; umask 0xffe read, 0xfff write
READ_UMASK = 0xFFE
WRITE_UMASK = 0xFFF


def df_type() -> int:
    with open(f"{DF_DIR}/type") as f:
        return int(f.read())


def encode(event: int, umask: int) -> int:
    """amd_df config: event bits 0-7,32-37; umask bits 8-15,24-27."""
    return (
        (event & 0xFF)
        | ((umask & 0xFF) << 8)
        | (((umask >> 8) & 0xF) << 24)
        | (((event >> 8) & 0x3F) << 32)
    )


class Attr(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_uint32),
        ("size", ctypes.c_uint32),
        ("config", ctypes.c_uint64),
        ("sample_period", ctypes.c_uint64),
        ("sample_type", ctypes.c_uint64),
        ("read_format", ctypes.c_uint64),
        ("flags", ctypes.c_uint64),
        ("wakeup", ctypes.c_uint32),
        ("bp_type", ctypes.c_uint32),
        ("config1", ctypes.c_uint64),
        ("config2", ctypes.c_uint64),
        ("branch_sample_type", ctypes.c_uint64),
        ("sample_regs_user", ctypes.c_uint64),
        ("sample_stack_user", ctypes.c_uint32),
        ("clockid", ctypes.c_int32),
        ("sample_regs_intr", ctypes.c_uint64),
        ("aux_watermark", ctypes.c_uint32),
        ("sample_max_stack", ctypes.c_uint16),
        ("reserved2", ctypes.c_uint16),
        ("aux_sample_size", ctypes.c_uint32),
        ("reserved3", ctypes.c_uint32),
        ("sig_data", ctypes.c_uint64),
        ("config3", ctypes.c_uint64),
    ]


def open_counter(type_: int, config: int, cpu: int) -> tuple[int | None, str]:
    """Uncore: pid=-1, a cpu from the PMU's cpumask, and exclude_kernel=0
    (uncore PMUs reject exclude_kernel/exclude_hv)."""
    attr = Attr()
    attr.type = type_
    attr.size = ctypes.sizeof(Attr)
    attr.config = config
    attr.flags = 1  # disabled=1
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    fd = libc.syscall(SYS_PERF_EVENT_OPEN, ctypes.byref(attr), -1, cpu, -1, 0)
    if fd < 0:
        errno = ctypes.get_errno()
        return None, os.strerror(errno)
    return fd, "ok"


def ioctl(fd: int, request: int) -> None:
    ctypes.CDLL("libc.so.6", use_errno=True).ioctl(fd, request, 0)


def read_fd(fd: int) -> int:
    buf = (ctypes.c_char * 8)()
    n = ctypes.CDLL("libc.so.6", use_errno=True).read(fd, buf, 8)
    return struct.unpack("Q", buf.raw)[0] if n == 8 else 0


def probe() -> int:
    type_ = df_type()
    print(f"amd_df type={type_} channels={CHANNELS}")
    fd, err = open_counter(type_, encode(0x1F, READ_UMASK), 0)
    if fd is None:
        print(f"open read channel 0: {err}")
        print(
            "hint: uncore PMUs need CAP_PERFMON. This box has run0 and a\n"
            "read-only /usr, so either relax the sysctl for the session:\n"
            "  run0 sysctl -w kernel.perf_event_paranoid=-1\n"
            "or give a copy of the interpreter the capability:\n"
            "  cp /usr/bin/python3.15 ~/bin/python3.15-perf\n"
            "  run0 setcap cap_perfmon+ep ~/bin/python3.15-perf\n"
            "  ~/bin/python3.15-perf bench/tools/dram_counters.py --probe"
        )
        return 1
    ioctl(fd, IOC_ENABLE)
    end = time.monotonic() + 0.5
    while time.monotonic() < end:
        pass
    ioctl(fd, IOC_DISABLE)
    print(f"open read channel 0: ok, idle half-second count={read_fd(fd)}")
    return 0


def run_group(group: str, argv: list[str] | None, seconds: float) -> int:
    type_ = df_type()
    umask = READ_UMASK if group == "read" else WRITE_UMASK
    fds: list[int] = []
    for ch in range(CHANNELS):
        fd, err = open_counter(type_, encode(0x1F + 0x40 * ch, umask), 0)
        if fd is None:
            print(f"channel {ch}: {err}", file=sys.stderr)
            return 1
        ioctl(fd, IOC_ENABLE)
        fds.append(fd)
    start = time.monotonic()
    rc = 0
    if argv:
        rc = subprocess.run(argv).returncode
    else:
        time.sleep(seconds)
    elapsed = time.monotonic() - start
    for fd in fds:
        ioctl(fd, IOC_DISABLE)
    beats = [read_fd(fd) for fd in fds]
    total = sum(beats)
    gbs = total * BEAT_BYTES / elapsed / 1e9
    print(
        json.dumps(
            {
                "group": group,
                "seconds": round(elapsed, 3),
                "beats": beats,
                "bytes": total * BEAT_BYTES,
                "gbps": round(gbs, 2),
                "rc": rc,
            }
        )
    )
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description="amd_df DRAM byte counters")
    ap.add_argument("--probe", action="store_true", help="check whether the PMU opens")
    ap.add_argument("--group", choices=("read", "write"), default="read")
    ap.add_argument("--seconds", type=float, default=5.0, help="idle baseline length")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.probe:
        return probe()
    argv = a.command[1:] if a.command[:1] == ["--"] else a.command
    return run_group(a.group, argv or None, a.seconds)


if __name__ == "__main__":
    sys.exit(main())
