#!/usr/bin/env -S uv run --quiet
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Canonical benchmark runner for llama-cpp-860M. One entry point, fixed flags.

  run.py b abs  TAG BIN DEPTH  [--pp N --tg N --dev D --reps N --host --env K=V --note S]
  run.py suite  TAG BIN  [--depths 0,16384,65536,131072] [same b options]  # prefill ladder
  run.py b pair TAG BIN_A BIN_B DEPTH  [same options]        # A B B A, order-reversed
  run.py p      TAG BIN DEPTH  [--pp N --tg N --qsa N --kv T --ctk T --ctv T]  # rocprofv3 trace
  run.py host   TAG BIN DEPTH  [same shape flags]  # host-stage wall-vs-kernel + /proc
  run.py op     TAG BIN OP     [--case "k=v,..." --env K=V]  # test-backend-ops perf
  run.py k      TAG BASE TEST  [--env-base K=V --env-test K=V --ctx N --chunks N]
  run.py ppl    TAG PERPLEXITY [--ctx N --chunks N --ub N --env K=V]  # plain PPL, decode check
  run.py server TAG BIN [--np N --kvu --cache-reuse N --ctx N --pp N --tg N --reps N
                         --prefix distinct|shared --cache-prompt --env K=V
                         --spec-profile --slot-dir DIR --slot-cycle NAME
                         --depth-prompt N --prompt-source FILE --trace]  # multi-stream
  run.py bundle OUT [BIN_DIR]  [--arch gfx1152]              # self-contained ROCm runtime

Why Python and not shell: the two harness failures we had were shell argument
bugs (a pkill that matched its own command line, a nested heredoc). Everything
here composes argv lists; there is no shell string left, including the
container-side part of `bundle`, which is `tools/rocm_closure.py`.

Machine paths come from `.env` (gitignored) through `bench/benv.py`: BENCH_ROOT,
BENCH_MODEL, BENCH_CORPUS, BENCH_CONTAINER. Stdlib only, on purpose: the entry
point must run offline with no install step.

Output: results/runs/<TAG>/ holds raw logs plus summary.tsv (date, tag, kind,
shape, device, reps, value, sd, bin, sha, sclk, note). That file is the index to
compare runs months later, so every run records the in-run mean clock and the
binary's commit. Timed commands also write a `sys-*.json` sidecar with in-run
0.5 s diagnostic samples of GPU DPM clocks (sclk/mclk/fclk/socclk/dcefclk),
amdgpu temp/PPT, k10temp and CPU scaling frequency; a compact `sys=` line is
appended to the note (diagnostic only, never an acceptance gate).

One GPU owner: every command refuses to start while another llama-bench /
llama-perplexity is running.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import contextlib
import glob
import hashlib
import json
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import benv

ROOT = str(benv.get_path("BENCH_ROOT", "/var/home/fine/llama-swap/bench/direct"))
MODEL = str(
    benv.get_path(
        "BENCH_MODEL",
        "/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
    )
)
CORPUS = str(benv.get_path("BENCH_CORPUS", Path(ROOT, "results/corpus-large.txt")))
RUNS = os.path.join(ROOT, "results/runs")

PP, TG, REPS, DEV = 2048, 0, 3, "ROCm0"
DEPTH_DEFAULT = 16384
TRACE_MAX_DEPTH = 16384  # a 64K trace hard-crashed this host on 2026-12-12
CONTAINER = benv.get("BENCH_CONTAINER", "steambox")
ROCM_PATH = "/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin"
# 27G is the published-measurement guard. BENCH_MEMORY_MAX may only tighten it for
# diagnostic containment probes (e.g. proving the stock logits reserve is killed in-scope).
MEM_MAX = os.environ.get("BENCH_MEMORY_MAX", "27G")
GUARD = [
    "systemd-run",
    "--user",
    "--scope",
    "-q",
    "-p",
    f"MemoryMax={MEM_MAX}",
    "-p",
    "MemorySwapMax=0",
    "--",
]
BASE_ENV = ["GGML_CUDA_ENABLE_UNIFIED_MEMORY=0"]


def _drm_attr(name: str) -> str:
    paths = sorted(glob.glob(f"/sys/class/drm/card*/device/{name}"))
    return paths[0] if paths else f"/sys/class/drm/card0/device/{name}"


SCLK_F = _drm_attr("pp_dpm_sclk")
GTT_USED_F = _drm_attr("mem_info_gtt_used")
GTT_TOTAL_F = _drm_attr("mem_info_gtt_total")

# In-run diagnostic sysfs domains. The run-time read path is deliberately tiny
# (a few sysfs opens) so the sampler can stay inside every timed command; the
# sidecar JSON is the record for drift/thermal analysis, never an acceptance gate.
DRM_CLOCK_F = {
    name: _drm_attr(f"pp_dpm_{name}") for name in ("sclk", "mclk", "fclk", "socclk", "dcefclk")
}
CPU_FREQ_F = "/sys/devices/system/cpu/cpufreq/policy*/scaling_cur_freq"
CPU_FREQ_ALT_F = "/sys/devices/system/cpu/cpufreq/policy*/cpuinfo_cur_freq"


def _hwmon_dir(name: str) -> str | None:
    for pattern in (
        "/sys/class/drm/card*/device/hwmon/hwmon*",
        "/sys/class/hwmon/hwmon*",
    ):
        for base in sorted(glob.glob(pattern)):
            try:
                if Path(base, "name").read_text().strip() == name:
                    return base
            except OSError:
                continue
    return None


AMDGPU_HWMON = _hwmon_dir("amdgpu")
K10TEMP_HWMON = _hwmon_dir("k10temp")
SENSOR_FIELDS = (
    ("sclk_mhz", "sclk", "MHz"),
    ("mclk_mhz", "mclk", "MHz"),
    ("fclk_mhz", "fclk", "MHz"),
    ("socclk_mhz", "socclk", "MHz"),
    ("dcefclk_mhz", "dcefclk", "MHz"),
    ("gpu_temp_c", "gpuT", "C"),
    ("gpu_power_w", "PPT", "W"),
    ("cpu_temp_c", "cpuT", "C"),
    ("cpu_freq_mhz", "cpuF", "MHz"),
    ("cpu_freq_max_mhz", "cpuFmax", "MHz"),
)


def _read_float(path: str) -> float | None:
    try:
        return float(Path(path).read_text().strip())
    except (OSError, ValueError):
        return None


def _read_dpm_mhz(path: str) -> int | None:
    try:
        with open(path) as f:
            for line in f:
                if "*" in line:
                    m = re.search(r"(\d+)\s*Mhz", line, re.I)
                    if m:
                        return int(m.group(1))
                    break
    except OSError:
        pass
    return None


def _read_cpu_freq_mhz() -> tuple[float | None, float | None]:
    vals = []
    for pattern in (CPU_FREQ_F, CPU_FREQ_ALT_F):
        for path in sorted(glob.glob(pattern)):
            v = _read_float(path)
            if v is not None and v > 0:
                vals.append(v / 1000.0)
        if vals:
            break
    if not vals:
        return None, None
    return statistics.mean(vals), max(vals)


def sample_sysfs() -> dict[str, float | int | None]:
    """One in-run diagnostic snapshot: GPU DPM clocks, temps/PPT, CPU freq."""
    rec: dict[str, float | int | None] = {
        f"{name}_mhz": _read_dpm_mhz(path) for name, path in DRM_CLOCK_F.items()
    }
    if AMDGPU_HWMON:
        t = _read_float(os.path.join(AMDGPU_HWMON, "temp1_input"))
        rec["gpu_temp_c"] = None if t is None else t / 1000.0
        pw = _read_float(os.path.join(AMDGPU_HWMON, "power1_average"))
        if pw is None:
            pw = _read_float(os.path.join(AMDGPU_HWMON, "power1_input"))
        rec["gpu_power_w"] = None if pw is None else pw / 1e6
    if K10TEMP_HWMON:
        t = _read_float(os.path.join(K10TEMP_HWMON, "temp1_input"))
        rec["cpu_temp_c"] = None if t is None else t / 1000.0
    cpu_mean, cpu_max = _read_cpu_freq_mhz()
    rec["cpu_freq_mhz"] = cpu_mean
    rec["cpu_freq_max_mhz"] = cpu_max
    return rec


def summarize_sysfs(samples: list[dict]) -> dict[str, dict[str, float | int]]:
    out: dict[str, dict[str, float | int]] = {}
    for key, _, _ in SENSOR_FIELDS:
        vals = [float(s[key]) for s in samples if s.get(key) is not None]
        if not vals:
            continue
        out[key] = {
            "n": len(vals),
            "min": round(min(vals), 2),
            "mean": round(statistics.mean(vals), 2),
            "median": round(statistics.median(vals), 2),
            "max": round(max(vals), 2),
        }
    return out


def sensors_note(samples: list[dict]) -> str:
    summary = summarize_sysfs(samples)
    if not summary:
        return "sys=-"
    parts = []
    for key, short, unit in SENSOR_FIELDS:
        v = summary.get(key)
        if not v:
            continue
        nd = 1 if unit in ("C", "W") else 0
        parts.append(f"{short} {v['mean']:.{nd}f}/{v['max']:.{nd}f}{unit}")
    return "sys=" + " ".join(parts) if parts else "sys=-"


def write_sysfs_json(
    path: str,
    samples: list[dict],
    interval_s: float,
    meta: dict | None = None,
) -> None:
    data: dict = {
        "interval_s": interval_s,
        "n_samples": len(samples),
        "summary": summarize_sysfs(samples),
        "samples": samples,
    }
    if meta:
        data.update(meta)
    with open(path, "w") as f:
        json.dump(data, f)


# ---------------------------------------------------------------- infrastructure


def die(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(2)


OWNERS = {"llama-bench", "llama-perplexity", "llama-server"}
_SLOT_EVENT_HOOK = None

# The package (65 W under gpu-first) is shared by the CUs and the CPU cores, so a
# build, a quantizer or a compressor running beside a measurement moves the
# numbers by more than most of the effects being measured. Same one-owner rule,
# broader scope: refuse unless BENCH_ALLOW_BUSY is set.
PACKAGE_HOGS = {
    "ninja",
    "cc1plus",
    "cc1",
    "clang",
    "clang++",
    "hipcc",
    "ld",
    "llama-quantize",
    "xz",
    "zstd",
    "pigz",
    "rustc",
    "cargo",
}


def package_busy() -> list[str]:
    """PID list of CPU-heavy work that shares the power/thermal budget."""
    busy = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().decode(errors="ignore").split("\0")
        except OSError:
            continue
        if argv and os.path.basename(argv[0]) in PACKAGE_HOGS:
            busy.append(f"{entry.name}:{' '.join(argv[:2])}")
    return busy


def gpu_busy() -> list[str]:
    """PIDs whose *executable* is a llama tool. Matching the whole cmdline would
    count any shell or editor that merely mentions the name in its arguments.
    Stdlib on purpose: the entry point must run with no install step."""
    busy = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().decode(errors="ignore").split("\0")
        except OSError:
            continue
        if argv and os.path.basename(argv[0]) in OWNERS:
            busy.append(f"{entry.name}:{' '.join(argv[:3])}")
    return busy


class ClockSampler(threading.Thread):
    """In-run diagnostic sysfs sampler: GPU DPM clocks, temps/PPT, CPU freq.

    Sampling after a run reads idle values and is useless. The full series goes
    to a per-run sidecar JSON; `result()` keeps the historical `sclk mean/maxMHz`
    string used in `summary.tsv` for compatibility.
    """

    def __init__(self, interval: float = 0.5) -> None:
        super().__init__(daemon=True)
        self.stop_flag = threading.Event()
        self.series: list[dict] = []
        self.interval = interval
        self.started_mono = time.monotonic()
        self.started_wall = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self.started_unix = time.time()

    def run(self) -> None:
        while not self.stop_flag.is_set():
            now = time.monotonic()
            self.series.append({"t": round(now - self.started_mono, 3), **sample_sysfs()})
            self.stop_flag.wait(self.interval)

    def result(self) -> str:
        vals = [s["sclk_mhz"] for s in self.series if s.get("sclk_mhz") is not None]
        if not vals:
            return "sclk -/-"
        return f"sclk {statistics.mean(vals):.0f}/{max(vals)}MHz"

    def sensor_note(self) -> str:
        return sensors_note(self.series)

    def write_json(self, path: str, extra: dict | None = None) -> None:
        meta = {
            "started_wall": self.started_wall,
            "started_unix": self.started_unix,
            "started_mono": self.started_mono,
            "interval_s": self.interval,
        }
        if extra:
            meta.update(extra)
        write_sysfs_json(path, self.series, self.interval, meta)


class GttSampler(threading.Thread):
    """In-run sysfs GTT (mem_info_gtt_used/total) samples; ground truth for memory.

    `hipMemGetInfo` is optimistic vs sysfs under load (~48-221 MiB measured on
    this APU), so capacity evidence uses this sysfs counter. The default 0.1 s
    interval resolves single-load/request transitions; report the sampler
    interval with any plateau delta.
    """

    def __init__(self, interval: float = 0.1) -> None:
        super().__init__(daemon=True)
        self.stop_flag = threading.Event()
        self.samples: list[int] = []
        self.totals: list[int] = []
        self.sample_times: list[float] = []
        self.interval = interval

    def run(self) -> None:
        while not self.stop_flag.is_set():
            now = time.monotonic()
            try:
                with open(GTT_USED_F) as f:
                    used = int(f.read().strip())
                with open(GTT_TOTAL_F) as f:
                    total = int(f.read().strip())
                self.samples.append(used)
                self.totals.append(total)
                self.sample_times.append(now)
            except (OSError, ValueError):
                pass
            self.stop_flag.wait(self.interval)

    def summary(self) -> dict[str, float | int]:
        if not self.samples:
            return {}
        tail_s = 3.0
        tail = [
            v
            for t, v in zip(self.sample_times, self.samples, strict=True)
            if t >= self.sample_times[-1] - tail_s
        ]
        tail = tail or self.samples[-min(len(self.samples), 5) :]
        return {
            "n": len(self.samples),
            "baseline": self.samples[0],
            "peak": max(self.samples),
            "tail_median": int(statistics.median(tail)),
            "total": self.totals[-1],
        }

    def note(self) -> str:
        s = self.summary()
        if not s:
            return "gtt=-"
        mib = 1024.0 * 1024.0
        return (
            f"gtt_base={int(s['baseline']) / mib:.1f}MiB "
            f"gtt_peak={int(s['peak']) / mib:.1f}MiB "
            f"gtt_tail={int(s['tail_median']) / mib:.1f}MiB"
        )

    def write_trace(self, path: str, tag: str, shape: str, extra: dict | None = None) -> None:
        s = self.summary()
        data: dict = {
            "tag": tag,
            "shape": shape,
            "interval_s": self.interval,
            "baseline_bytes": s.get("baseline"),
            "peak_bytes": s.get("peak"),
            "tail_median_bytes": s.get("tail_median"),
            "total_bytes": s.get("total"),
            "samples": [
                {"t": round(t, 3), "used_bytes": used, "total_bytes": total}
                for t, used, total in zip(self.sample_times, self.samples, self.totals, strict=True)
            ],
        }
        if extra:
            data.update(extra)
        with open(path, "w") as f:
            json.dump(data, f)


class HostSampler(threading.Thread):
    """Read-only /proc + sysfs sampler for the benchmark process itself.

    The container shares the host PID namespace, so /proc can see the inner
    `llama-bench` / `test-backend-ops` process. Sampling is in-band while the
    binary is alive: per-thread CPU, faults, I/O, total RSS, per-GGUF mapping RSS
    (page-cache residency) and sclk. Diagnostic only; it is not e2e evidence.
    """

    def __init__(
        self,
        target: str,
        interval: float = 0.05,
        model_hint: str | None = None,
        smaps: bool = True,
        sclk: bool = True,
    ) -> None:
        super().__init__(daemon=True)
        self.target = target
        self.interval = max(0.01, float(interval))
        self.model_hint = model_hint
        self.do_smaps = smaps
        self.do_sclk = sclk
        self.stop_flag = threading.Event()
        self.samples: list[dict] = []
        self.pid: int | None = None
        self._smaps_every = max(1, round(0.5 / self.interval)) if smaps else 0
        self._sensor_every = max(1, round(0.5 / self.interval))
        self._last_gguf: dict[str, dict] = {}
        self._tick = 0
        self.sensor_samples: list[dict] = []
        self.started_t = time.monotonic()
        self.ended_t = self.started_t

    @staticmethod
    def _stat(path: str) -> dict | None:
        try:
            raw = Path(path).read_text()
        except OSError:
            return None
        lparen = raw.find("(")
        rparen = raw.rfind(")")
        if lparen < 0 or rparen < 0:
            return None
        try:
            rest = raw[rparen + 2 :].split()
            return {
                "comm": raw[lparen + 1 : rparen],
                "minflt": int(rest[7]),
                "majflt": int(rest[9]),
                "utime": int(rest[11]),
                "stime": int(rest[12]),
                "nthreads": int(rest[17]),
                "rss_pages": int(rest[21]),
            }
        except (IndexError, ValueError):
            return None

    def _find_pid(self) -> int | None:
        cands = []
        try:
            entries = list(Path("/proc").iterdir())
        except OSError:
            return None
        for entry in entries:
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            try:
                raw = (entry / "cmdline").read_bytes()
            except OSError:
                continue
            argv = [x.decode(errors="ignore") for x in raw.split(b"\0") if x]
            if not argv or os.path.basename(argv[0]) != self.target:
                continue
            try:
                status = (entry / "status").read_text()
            except OSError:
                continue
            tgid = None
            for line in status.splitlines():
                if line.startswith("Tgid:"):
                    with contextlib.suppress(IndexError, ValueError):
                        tgid = int(line.split()[1])
                    break
            if tgid is not None and tgid != pid:
                continue
            score = 0
            if self.model_hint:
                hint_base = os.path.basename(self.model_hint)
                if any(hint_base in arg for arg in argv):
                    score = 1
            cands.append((score, pid))
        if not cands:
            return None
        cands.sort(key=lambda x: (-x[0], x[1]))
        return cands[0][1]

    @staticmethod
    def _sclk() -> int | None:
        return _read_dpm_mhz(SCLK_F)

    @staticmethod
    def _status(path: str) -> dict:
        out: dict[str, int] = {}
        try:
            with open(path) as f:
                for line in f:
                    key, _, val = line.partition(":")
                    if key in ("VmRSS", "VmHWM"):
                        with contextlib.suppress(IndexError, ValueError):
                            out[key] = int(val.split()[0]) * 1024
        except OSError:
            pass
        return out

    @staticmethod
    def _io(path: str) -> dict:
        out: dict[str, int] = {}
        try:
            with open(path) as f:
                for line in f:
                    key, _, val = line.partition(":")
                    if key in ("rchar", "wchar", "read_bytes", "write_bytes", "syscr", "syscw"):
                        with contextlib.suppress(ValueError):
                            out[key] = int(val.strip())
        except OSError:
            pass
        return out

    def _gguf_smaps(self, pid: int) -> dict[str, dict]:
        acc: dict[str, int] = collections.defaultdict(int)
        cur_path = None
        cur_rss = 0
        try:
            with open(f"/proc/{pid}/smaps") as f:
                for line in f:
                    if re.match(r"^[0-9a-f]+-[0-9a-f]+ ", line):
                        fields = line.rstrip("\n").split(None, 5)
                        if cur_path and cur_path.endswith(".gguf") and cur_rss:
                            acc[cur_path] += cur_rss
                        cur_path = fields[5].strip() if len(fields) >= 6 else None
                        cur_rss = 0
                    elif line.startswith("Rss:") and cur_path:
                        with contextlib.suppress(IndexError, ValueError):
                            cur_rss = int(line.split()[1]) * 1024
            if cur_path and cur_path.endswith(".gguf") and cur_rss:
                acc[cur_path] += cur_rss
        except OSError:
            pass
        return {p: {"rss_bytes": v} for p, v in acc.items()}

    def _sample(self, pid: int) -> dict | None:
        now = time.monotonic()
        leader = self._stat(f"/proc/{pid}/stat")
        if leader is None:
            return None
        status = self._status(f"/proc/{pid}/status")
        io = self._io(f"/proc/{pid}/io")
        hz = os.sysconf("SC_CLK_TCK")
        total_user = total_sys = 0.0
        threads: list[dict] = []
        try:
            tids = os.listdir(f"/proc/{pid}/task")
        except OSError:
            tids = []
        for tid_s in tids:
            st = self._stat(f"/proc/{pid}/task/{tid_s}/stat")
            if st is None:
                continue
            u = st["utime"] / hz
            s = st["stime"] / hz
            total_user += u
            total_sys += s
            if st["utime"] + st["stime"] > 0:
                threads.append(
                    {
                        "tid": int(tid_s),
                        "comm": st["comm"],
                        "user_s": round(u, 4),
                        "sys_s": round(s, 4),
                    }
                )
        threads.sort(key=lambda t: t["user_s"] + t["sys_s"], reverse=True)
        threads = threads[:64]
        self._tick += 1
        if self.do_smaps and (self._tick % self._smaps_every == 0 or not self._last_gguf):
            self._last_gguf = self._gguf_smaps(pid)
        sample = {
            "t": now,
            "pid": pid,
            "cpu_user_s": round(total_user, 4),
            "cpu_sys_s": round(total_sys, 4),
            "n_threads": leader["nthreads"],
            "minflt": leader["minflt"],
            "majflt": leader["majflt"],
            "rss_bytes": status.get("VmRSS"),
            "hwm_bytes": status.get("VmHWM"),
            "io_rchar": io.get("rchar"),
            "io_read_bytes": io.get("read_bytes"),
            "io_syscr": io.get("syscr"),
            "io_syscw": io.get("syscw"),
            "gguf_rss": {k: dict(v) for k, v in self._last_gguf.items()},
            "threads": threads,
        }
        if self.do_sclk:
            sample["sclk_mhz"] = self._sclk()
        if (self._tick - 1) % self._sensor_every == 0:
            self.sensor_samples.append({"t": now, **sample_sysfs()})
        return sample

    def run(self) -> None:
        while not self.stop_flag.is_set():
            if self.pid is None:
                self.pid = self._find_pid()
                if self.pid is None:
                    self.stop_flag.wait(min(self.interval, 0.05))
                    continue
            sample = self._sample(self.pid)
            if sample is None:
                break
            self.samples.append(sample)
            self.stop_flag.wait(self.interval)
        self.ended_t = time.monotonic()

    def result(self) -> str:
        vals = [s["sclk_mhz"] for s in self.samples if s.get("sclk_mhz")]
        if not vals:
            return "sclk -/-"
        return f"sclk {statistics.mean(vals):.0f}/{max(vals)}MHz"

    def sensor_note(self) -> str:
        return sensors_note(self.sensor_samples)

    def sensor_summary(self) -> dict[str, dict[str, float | int]]:
        return summarize_sysfs(self.sensor_samples)

    def write_sensor_json(self, path: str, extra: dict | None = None) -> None:
        meta = {"interval_s": round(self.interval * self._sensor_every, 3)}
        if extra:
            meta.update(extra)
        write_sysfs_json(path, self.sensor_samples, self.interval * self._sensor_every, meta)

    def write_json(self, path: str, extra: dict | None = None) -> None:
        data: dict = {
            "target": self.target,
            "interval_s": self.interval,
            "started_t": self.started_t,
            "ended_t": self.ended_t,
            "target_pid": self.pid,
            "samples": self.samples,
            "sensors_interval_s": round(self.interval * self._sensor_every, 3),
            "sensors": self.sensor_samples,
            "sensors_summary": summarize_sysfs(self.sensor_samples),
        }
        if extra:
            data.update(extra)
        with open(path, "w") as f:
            json.dump(data, f)


DRAM_BEAT_BYTES = 64
CAP_PERFMON = 38
DRAM_PROGRESS_RE = re.compile(r"^llama-bench: benchmark \d+/\d+: (.+?)\s*$")


def _perfmon_effective() -> bool:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("CapEff:"):
                    return bool(int(line.split()[1], 16) & (1 << CAP_PERFMON))
    except (OSError, ValueError, IndexError):
        pass
    return False


def ensure_dram_perfmon() -> None:
    """`--dram` opens uncore perf fds, so run under the CAP_PERFMON interpreter."""
    if _perfmon_effective():
        return
    perf_py = benv.get("BENCH_PERF_PYTHON")
    if not perf_py or not os.path.exists(perf_py):
        die(
            "--dram needs CAP_PERFMON: set BENCH_PERF_PYTHON to a Python copy with "
            "cap_perfmon+ep (see bench/docs/PROFILING.md)"
        )
    if os.environ.get("BENCH_DRAM_REEXEC") == "1":
        die(f"{perf_py} does not grant CAP_PERFMON (check getcap)")
    env = dict(os.environ, BENCH_DRAM_REEXEC="1")
    os.execve(perf_py, [perf_py, os.path.abspath(__file__), *sys.argv[1:]], env)


def _dram_tools():
    tools = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import dram_counters

    return dram_counters


class DramWatcher(threading.Thread):
    """Cut llama-bench `--progress` phases against live DRAM counter counts.

    Reads the progress markers from the redirected log and records the current
    PMU byte count at each marker. `read_bytes()` while enabled returns the
    running count without resetting it. Sampling is diagnostic: it does not
    change the run, only adds millisecond-scale boundary reads.
    """

    def __init__(self, log_path: str, group, poll: float = 0.005) -> None:
        super().__init__(daemon=True)
        self.log_path = log_path
        self.group = group
        self.poll = poll
        self.stop_flag = threading.Event()
        self.events: list[dict] = []

    @staticmethod
    def marker(line: str) -> str | None:
        m = DRAM_PROGRESS_RE.match(line.strip())
        if not m:
            return None
        rest = m.group(1).strip()
        if rest == "starting":
            return "load+init"
        for prefix in (
            "warmup prompt run",
            "warmup generation run",
            "depth run",
            "prompt run",
            "generation run",
        ):
            if rest.startswith(prefix):
                return rest
        return None

    def _record(self, label: str) -> None:
        t = time.monotonic()
        raw = self.group.read_bytes()
        self.events.append({"label": label, "t": t, "bytes": raw})

    def _read_lines(self, f) -> None:
        while True:
            line = f.readline()
            if line:
                label = self.marker(line)
                if label:
                    self._record(label)
                continue
            if self.stop_flag.is_set():
                break
            time.sleep(self.poll)

    def run(self) -> None:
        deadline = time.monotonic() + 5.0
        while True:
            try:
                with open(self.log_path) as f:
                    self._read_lines(f)
                return
            except FileNotFoundError:
                if self.stop_flag.is_set() or time.monotonic() > deadline:
                    return
                time.sleep(0.002)


def _timed_summary(phases: list[dict], pp: int, tg: int, only_clean: bool) -> dict:
    chosen = [p for p in phases if p["timed"] and not (only_clean and p["ends_process"])]
    raw = sum(p["raw_bytes"] for p in chosen)
    net = sum(p["net_bytes"] for p in chosen)
    sec = sum(p["seconds"] for p in chosen)
    tokens = 0
    for p in chosen:
        tokens += pp if p["phase"].startswith("prompt run") else tg
    return {
        "phases": len(chosen),
        "seconds": round(sec, 4),
        "raw_bytes": raw,
        "net_bytes": round(net),
        "raw_gbps": round(raw / sec / 1e9, 3) if sec > 0 else None,
        "net_gbps": round(net / sec / 1e9, 3) if sec > 0 else None,
        "tokens": tokens,
        "raw_bytes_per_token": round(raw / tokens, 1) if tokens else None,
        "net_bytes_per_token": round(net / tokens, 1) if tokens else None,
    }


def build_dram_report(
    *,
    tag: str,
    shape: str,
    group: str,
    device: str,
    model: str,
    binary: str,
    pp: int,
    tg: int,
    reps: int,
    events: list[dict],
    t0: float,
    t_end: float,
    final_bytes: int,
    idle_before: dict | None,
    idle_after: dict | None,
) -> dict:
    """Phase table + timed totals, with the measured idle rate subtracted."""
    idle_samples = [s for s in (idle_before, idle_after) if s]
    idle_sec = sum(s["seconds"] for s in idle_samples)
    idle_bytes = sum(s["bytes"] for s in idle_samples)
    idle_gbps = idle_bytes / idle_sec / 1e9 if idle_sec > 0 else 0.0
    rate_bps = idle_gbps * 1e9

    pts = [(t0, "launch", 0)]
    last_t, last_b = t0, 0
    for ev in events:
        t = min(max(ev["t"], last_t), t_end)
        b = min(max(ev["bytes"], last_b), final_bytes)
        pts.append((t, ev["label"], b))
        last_t, last_b = t, b
    pts.append((t_end, None, final_bytes))

    phases: list[dict] = []
    for k in range(len(pts) - 1):
        t_a, label_a, b_a = pts[k]
        t_b, _, b_b = pts[k + 1]
        sec = max(t_b - t_a, 0.0)
        raw = max(b_b - b_a, 0)
        net = raw - rate_bps * sec
        timed = label_a.startswith(("prompt run", "generation run"))
        phases.append(
            {
                "phase": label_a,
                "start_s": round(t_a - t0, 4),
                "seconds": round(sec, 4),
                "raw_bytes": raw,
                "net_bytes": round(net),
                "raw_gbps": round(raw / sec / 1e9, 3) if sec > 0 else None,
                "net_gbps": round(net / sec / 1e9, 3) if sec > 0 else None,
                "timed": timed,
                "ends_process": k == len(pts) - 2,
            }
        )
    total_sec = max(t_end - t0, 0.0)
    return {
        "tag": tag,
        "shape": shape,
        "group": group,
        "device": device,
        "model": os.path.basename(model),
        "bin": os.path.basename(binary),
        "sha": bin_sha(binary),
        "pp": pp,
        "tg": tg,
        "reps": reps,
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "idle": {
            "before": idle_before,
            "after": idle_after,
            "seconds": round(idle_sec, 4),
            "combined_gbps": round(idle_gbps, 3) if idle_sec > 0 else None,
        },
        "process": {
            "seconds": round(total_sec, 4),
            "raw_bytes": final_bytes,
            "net_bytes": round(final_bytes - rate_bps * total_sec),
            "raw_gbps": round(final_bytes / total_sec / 1e9, 3) if total_sec > 0 else None,
            "net_gbps": round((final_bytes - rate_bps * total_sec) / total_sec / 1e9, 3)
            if total_sec > 0
            else None,
        },
        "timed": _timed_summary(phases, pp, tg, only_clean=False),
        "timed_marker_bounded": _timed_summary(phases, pp, tg, only_clean=True),
        "phases": phases,
    }


def dram_note(report: dict) -> str:
    t = report["timed_marker_bounded"]
    if t["tokens"] == 0:
        t = report["timed"]
    if t["raw_gbps"] is None:
        return f"dram={report['group']} (no timed phase)"
    parts = [
        f"dram={report['group']}",
        f"raw={t['raw_gbps']:.1f}GB/s",
        f"net={t['net_gbps']:.1f}GB/s",
        f"idle={report['idle']['combined_gbps']:.2f}GB/s"
        if report["idle"]["combined_gbps"] is not None
        else "idle=-",
    ]
    if t["raw_bytes_per_token"] is not None:
        parts += [
            f"raw_bpt={t['raw_bytes_per_token'] / 1e9:.3f}GB",
            f"net_bpt={t['net_bytes_per_token'] / 1e9:.3f}GB",
        ]
    return " ".join(parts)


class DramTimeline(threading.Thread):
    """Time-series amd_df counter sampler aligned to host monotonic seconds.

    Used by `run.py host` (matched against trace anchors by host_profile.py) and
    `run.py server` (per-rep / slot action windows). The PMU group is opened by
    the constructor under CAP_PERFMON, enabled by start(), and sampled without
    resetting the cumulative counts. `stop()` disables and closes the fds.
    """

    def __init__(self, group: str, interval: float = 0.01) -> None:
        super().__init__(daemon=True)
        if interval <= 0:
            raise ValueError("DRAM timeline interval must be > 0")
        self.group = group
        self.interval = interval
        self.stop_flag = threading.Event()
        self.dc = _dram_tools()
        self.pmu = self.dc.PmuGroup(group).open()
        self.samples: list[list[float | int]] = []
        self.t0: float | None = None
        self.t1: float | None = None
        self.final_bytes = 0

    def start(self) -> None:
        self.t0 = time.monotonic()
        self.samples = [[self.t0, 0]]
        self.pmu.enable()
        super().start()

    def run(self) -> None:
        while not self.stop_flag.is_set():
            t = time.monotonic()
            try:
                b = self.pmu.read_bytes()
            except OSError:
                break
            self.samples.append([t, b])
            self.stop_flag.wait(self.interval)

    def stop(self) -> DramTimeline:
        if self.t1 is not None:
            return self
        self.stop_flag.set()
        if self.is_alive():
            self.join(timeout=2)
        self.t1 = time.monotonic()
        self.final_bytes = self.pmu.read_bytes()
        self.pmu.disable()
        self.pmu.close()
        self.samples.append([self.t1, self.final_bytes])
        return self


def dram_timeline_payload(
    tl: DramTimeline,
    idle_before: dict | None,
    idle_after: dict | None,
    extra: dict | None = None,
) -> dict:
    if tl.t1 is None:
        tl.stop()
    idle_samples = [s for s in (idle_before, idle_after) if s]
    idle_sec = sum(s["seconds"] for s in idle_samples)
    idle_bytes = sum(s["bytes"] for s in idle_samples)
    idle_gbps = idle_bytes / idle_sec / 1e9 if idle_sec > 0 else 0.0
    elapsed = max((tl.t1 or 0.0) - (tl.t0 or 0.0), 0.0)
    net = tl.final_bytes - idle_gbps * 1e9 * elapsed
    out = {
        "group": tl.group,
        "interval_s": tl.interval,
        "t0": round(tl.t0 or 0.0, 6),
        "t1": round(tl.t1 or 0.0, 6),
        "seconds": round(elapsed, 4),
        "raw_bytes": tl.final_bytes,
        "net_bytes": round(net),
        "raw_gbps": round(tl.final_bytes / elapsed / 1e9, 3) if elapsed > 0 else None,
        "net_gbps": round(net / elapsed / 1e9, 3) if elapsed > 0 else None,
        "idle": {
            "before": idle_before,
            "after": idle_after,
            "seconds": round(idle_sec, 4),
            "combined_gbps": round(idle_gbps, 3) if idle_sec > 0 else None,
        },
        "samples": [
            {"t": round(float(t), 6), "rel": round(float(t) - (tl.t0 or 0.0), 6), "bytes": int(b)}
            for t, b in tl.samples
        ],
    }
    if extra:
        out.update(extra)
    return out


def bin_sha(binary: str) -> str:
    d = os.path.dirname(os.path.abspath(binary))
    while d != "/" and not os.path.exists(os.path.join(d, ".git")):
        d = os.path.dirname(d)
    if not os.path.exists(os.path.join(d, ".git")):
        return "-"
    try:
        sha = subprocess.run(
            ["git", "-C", d, "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", d, "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except subprocess.CalledProcessError:
        return "-"


def run_dir(tag: str) -> str:
    if not tag:
        die("a tag is required (e.g. gdn-w4, stock-1.1.1)")
    d = os.path.join(RUNS, tag)
    os.makedirs(d, exist_ok=True)
    return d


def append_summary(d: str, **kw) -> None:
    f = os.path.join(d, "summary.tsv")
    cols = [
        "date",
        "tag",
        "kind",
        "shape",
        "device",
        "reps",
        "value",
        "sd",
        "bin",
        "sha",
        "sclk",
        "note",
    ]
    if not os.path.exists(f):
        with open(f, "w") as fh:
            fh.write("\t".join("#" + c if c == "date" else c for c in cols) + "\n")
    with open(f, "a") as fh:
        fh.write("\t".join(str(kw.get(c, "")) for c in cols) + "\n")


RUNTIME_AUTO, RUNTIME_BUNDLE, RUNTIME_CONTAINER, RUNTIME_HOST = (
    "auto",
    "bundle",
    "container",
    "host",
)


def bundle_dir() -> Path:
    return Path(benv.get("BENCH_ROCM_BUNDLE") or Path(ROOT, "dist/rocm"))


def runtime_of(args) -> str:
    """Where the ROCm user-mode runtime comes from for this run.

    bundle: host process + LD_LIBRARY_PATH from `run.py bundle` (default once the
    bundle exists; no container, no /opt/rocm). container: distrobox steambox with
    /opt/rocm (fallback, and the only way to run rocprofv3). host: no ROCm at all
    (the stock Vulkan/CPU build).
    """
    if getattr(args, "host", False):
        return RUNTIME_HOST
    if args.container:
        return RUNTIME_CONTAINER
    if args.bundle:
        return RUNTIME_BUNDLE
    return RUNTIME_BUNDLE if (bundle_dir() / "lib/libhipblas.so.3").exists() else RUNTIME_CONTAINER


def check_busy() -> None:
    """One-owner guard: no other llama tool and no CPU-heavy package hog."""
    busy = gpu_busy()
    if busy:
        die("another benchmark is running (one GPU owner): " + "; ".join(busy))
    if not os.environ.get("BENCH_ALLOW_BUSY"):
        hogs = package_busy()
        if hogs:
            die(
                "CPU-heavy work shares the power package with the GPU "
                "(set BENCH_ALLOW_BUSY=1 to override): " + "; ".join(hogs)
            )


def merge_env(*env_lists: list[str] | None) -> list[str]:
    """Combine K=V lists left to right; a later entry overrides an earlier key.

    Suite builds carry the gate env used for every leg of that build, including
    the saved base logits and the KLD test run. A pair may add or override keys
    for its test side, but it must not silently drop the test build's env: the
    suite used to pass only `pair.get("env")`, so a gate-on plan could measure
    gates off on the test side.
    """
    merged: dict[str, str] = {}
    for env in env_lists:
        for item in env or []:
            key = item.split("=", 1)[0]
            merged[key] = item
    return list(merged.values())


def wrap_argv(argv: list[str], runtime: str, extra_env: list[str]) -> list[str]:
    """The memory guard + env + runtime wrapper shared by execute and server."""
    env = list(BASE_ENV)
    if runtime == RUNTIME_BUNDLE:
        env.append(f"LD_LIBRARY_PATH={bundle_dir() / 'lib'}")
    inner = [*GUARD, "env", *env, *extra_env, *argv]
    if runtime == RUNTIME_CONTAINER:
        inner = [
            "distrobox",
            "enter",
            CONTAINER,
            "--",
            "env",
            "LD_LIBRARY_PATH=/opt/rocm/lib",
            f"PATH={ROCM_PATH}",
            *inner,
        ]
    return inner


def execute(
    log_path: str, argv: list[str], runtime: str, extra_env: list[str], timeout: int | None = None
) -> int:
    """Run argv under the memory guard, logging output. No shell anywhere."""
    check_busy()
    inner = wrap_argv(argv, runtime, extra_env)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w") as log:
        try:
            rc = subprocess.run(
                inner, stdout=log, stderr=subprocess.STDOUT, timeout=timeout
            ).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    if rc != 0:
        print(f"--- run failed rc={rc}; tail of {log_path}:", file=sys.stderr)
        with open(log_path) as fh:
            print("".join(fh.readlines()[-6:]), file=sys.stderr)
    return rc


def kv_types(args) -> tuple[str, str]:
    """Resolve K/V cache types from --kv plus optional --ctk/--ctv overrides."""
    kv = getattr(args, "kv", "q8_0") or "q8_0"
    ctk = getattr(args, "ctk", None) or kv
    ctv = getattr(args, "ctv", None) or kv
    return ctk, ctv


def kv_label(args) -> str:
    ctk, ctv = kv_types(args)
    return f"{ctk}/{ctv}" if ctk != ctv else ctk


def lb_flags(
    depth: int,
    pp: int,
    tg: int,
    dev: str,
    reps: int,
    kv: str = "q8_0",
    ub: int = 0,
    batch: int = 0,
    ctv: str | None = None,
) -> list[str]:
    """llama-bench flags. `ub` > 0 overrides the compute ubatch (`-ub`); 0 keeps
    the binary default (512). `batch` > 0 overrides the logical batch (`-b`);
    keep it >= `ub` because llama_context clamps n_ubatch to n_batch. Raises
    the rows per weight read, so it is the knob that tests whether a
    matmul-bound shape is limited by weight reuse."""
    flags = [
        "-p",
        str(pp),
        "-n",
        str(tg),
        "-d",
        str(depth),
        "-r",
        str(reps),
        "-fa",
        "on",
        "-ngl",
        "999",
        "-t",
        "7",
        "-lm",
        "mmap",
        "-lzm",
        "on",
        "-ot",
        "per_layer_token_embd=CPU",
        "-ctk",
        kv,
        "-ctv",
        ctv or kv,
        "--device",
        dev,
    ]
    if batch:
        flags += ["-b", str(batch)]
    if ub:
        flags += ["-ub", str(ub)]
    return flags


def parse_lb(log_path: str) -> tuple[float, float]:
    txt = Path(log_path).read_text()
    m = re.search(r"(?:pp|tg)\d+(?: @ d\d+)?\s*\|\s*([0-9.]+)\s*±\s*([0-9.]+)", txt)
    if not m:
        die(f"could not parse a result row from {log_path}")
    return float(m.group(1)), float(m.group(2))


# ------------------------------------------------------------------- subcommands


def cmd_bench(args) -> None:
    d = run_dir(args.tag)
    shape = f"pp{args.pp}" + (f"-tg{args.tg}" if args.tg else "") + f"@d{args.depth}"
    extra = list(args.env or [])
    runtime = runtime_of(args)
    ctk, ctv = kv_types(args)
    kv_note = (
        f" kv={kv_label(args)}" if getattr(args, "ctk", None) or getattr(args, "ctv", None) else ""
    )
    model = getattr(args, "model", MODEL)
    dram = getattr(args, "dram", None)
    dram_idle = float(getattr(args, "dram_idle", 2.0))
    if dram and dram_idle < 0:
        die("--dram-idle must be >= 0")
    dc = _dram_tools() if dram else None
    model_note = f" model={os.path.basename(model)}" if dram else ""

    def one(
        binary: str, label: str, run: int
    ) -> tuple[str, str, GttSampler | None, dict | None, str]:
        log = os.path.join(d, f"{label}-{shape}-{run}.log")
        idle_before = dc.sample_idle(dram, dram_idle) if dram and dram_idle > 0 else None
        sampler = ClockSampler()
        sampler.start()
        gtt = GttSampler() if getattr(args, "gtt_trace", False) else None
        if gtt is not None:
            gtt.start()
        group = None
        watcher = None
        t0 = t_end = None
        final_bytes = 0
        rc = None
        try:
            argv = [
                binary,
                "-m",
                model,
                *lb_flags(
                    args.depth,
                    args.pp,
                    args.tg,
                    args.dev,
                    args.reps,
                    ctk,
                    args.ub,
                    args.batch,
                    ctv=ctv,
                ),
            ]
            if dram:
                argv.append("--progress")
                Path(log).write_text("")
                try:
                    group = dc.PmuGroup(dram).open()
                except OSError as e:
                    die(f"dram PMU open failed: {e} (see bench/docs/PROFILING.md)")
                watcher = DramWatcher(log, group)
                watcher.start()
                t0 = time.monotonic()
                group.enable()
            try:
                rc = execute(log, argv, runtime=runtime, extra_env=extra)
            finally:
                if group is not None:
                    t_end = time.monotonic()
                    group.disable()
                    final_bytes = group.read_bytes()
                    watcher.stop_flag.set()
                    watcher.join(timeout=2)
                    group.close()
        finally:
            sampler.stop_flag.set()
            sampler.join(timeout=2)
            if gtt is not None:
                gtt.stop_flag.set()
                gtt.join(timeout=2)
        if gtt is not None:
            gtt.write_trace(
                os.path.join(d, f"gtt-trace-{label}-{shape}-{run}.json"),
                args.tag,
                shape,
                {"log": log, "note": args.note or ""},
            )
        sampler.write_json(
            os.path.join(d, f"sys-{label}-{shape}-{run}.json"),
            {
                "tag": args.tag,
                "shape": shape,
                "label": label,
                "run": run,
                "binary": os.path.basename(binary),
                "bin_path": binary,
                "env": extra,
            },
        )
        if rc != 0:
            die(f"run failed, see {log}")
        dram_report = None
        if dram:
            idle_after = dc.sample_idle(dram, dram_idle) if dram_idle > 0 else None
            dram_report = build_dram_report(
                tag=args.tag,
                shape=shape,
                group=dram,
                device=args.dev,
                model=model,
                binary=binary,
                pp=args.pp,
                tg=args.tg,
                reps=args.reps,
                events=watcher.events,
                t0=t0,
                t_end=t_end,
                final_bytes=final_bytes,
                idle_before=idle_before,
                idle_after=idle_after,
            )
            art = os.path.join(d, f"dram-{label}-{shape}-{run}-{dram}.json")
            dram_report["artifact"] = art
            with open(art, "w") as f:
                json.dump(dram_report, f, indent=1)
        return sampler.result(), log, gtt, dram_report, sampler.sensor_note()

    if args.mode == "abs":
        clk, log, gtt, dram_report, sys_note = one(args.bins[0], "abs", 1)
        v, sd = parse_lb(log)
        gtt_note = f" {gtt.note()}" if gtt is not None else ""
        dram_note_txt = ""
        if dram_report is not None:
            dram_note_txt = (
                f" {dram_note(dram_report)} artifact={os.path.basename(dram_report['artifact'])}"
            )
        print(
            f"{args.tag} {shape} {args.dev} reps={args.reps} {clk}"
            f"{'' if gtt is None else ' ' + gtt.note()} -> {v:.2f} ± {sd:.2f}"
        )
        if sys_note != "sys=-":
            print(f"  {sys_note}")
        if dram_report is not None:
            print(f"  {dram_note(dram_report)} artifact={dram_report['artifact']}")
        append_summary(
            d,
            date=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            tag=args.tag,
            kind="abs",
            shape=shape,
            device=args.dev,
            reps=args.reps,
            value=f"{v:.2f}",
            sd=f"{sd:.2f}",
            bin=os.path.basename(args.bins[0]),
            sha=bin_sha(args.bins[0]),
            sclk=clk,
            note=(args.note or "")
            + kv_note
            + model_note
            + gtt_note
            + dram_note_txt
            + (f" {sys_note}" if sys_note != "sys=-" else ""),
        )
        return

    if len(args.bins) != 2:
        die("pair needs two binaries")
    runs = {}
    for label, idx, run in (("A", 0, 1), ("B", 1, 1), ("B", 1, 2), ("A", 0, 2)):
        runs[(label, run)] = one(args.bins[idx], label, run)
    a1 = parse_lb(runs[("A", 1)][1])[0]
    b1 = parse_lb(runs[("B", 1)][1])[0]
    b2 = parse_lb(runs[("B", 2)][1])[0]
    a2 = parse_lb(runs[("A", 2)][1])[0]
    d1, d2 = 100 * (b1 / a1 - 1), 100 * (b2 / a2 - 1)
    print(
        f"{args.tag} {shape}: A {a1:.2f}/{a2:.2f}  B {b1:.2f}/{b2:.2f}  "
        f"paired {d1:+.2f}% / {d2:+.2f}%  mean {(d1 + d2) / 2:+.2f}%"
    )
    dram_note_txt = ""
    if dram:
        bits = []
        arts = []
        for key in (("A", 1), ("B", 1), ("B", 2), ("A", 2)):
            rep = runs[key][3]
            t = (
                rep["timed_marker_bounded"]
                if rep["timed_marker_bounded"]["tokens"]
                else rep["timed"]
            )
            val = t["net_gbps"]
            bits.append(f"{key[0]}{key[1]}={val:.2f}" if val is not None else f"{key[0]}{key[1]}=-")
            arts.append(os.path.basename(rep["artifact"]))
        dram_note_txt = f" dram={dram} net_gbps[{','.join(bits)}] artifacts={','.join(arts)}"
        print(f"  dram={dram} net_gbps {', '.join(bits)}")
    append_summary(
        d,
        date=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        tag=args.tag,
        kind="pair",
        shape=shape,
        device=args.dev,
        reps=args.reps,
        value=f"A={a1:.2f},{a2:.2f}",
        sd=f"B={b1:.2f},{b2:.2f}",
        bin=f"{os.path.basename(args.bins[0])}/{os.path.basename(args.bins[1])}",
        sha=f"{bin_sha(args.bins[0])}/{bin_sha(args.bins[1])}",
        sclk=runs[("A", 1)][0],
        note=(args.note or "")
        + kv_note
        + model_note
        + dram_note_txt
        + (f" {runs[('A', 1)][4]}" if runs[("A", 1)][4] != "sys=-" else ""),
    )


def load_plan(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def save_logits(args, builds: list[dict], spec: dict) -> dict[tuple[str, str], str]:
    """One logits file per (build, kv): the expensive part, done once each."""
    files: dict[tuple[str, str], str] = {}
    for b in builds:
        for kv in spec["kv"]:
            out = os.path.join(ROOT, "results", f"logits-{args.tag}-{b['label']}-{kv}.bin")
            ns = argparse.Namespace(
                tag=f"{args.tag}-logits-{b['label']}",
                bin=perplexity_of(b["bin"]),
                dev=b.get("dev", args.dev),
                kv=kv,
                ctx=spec.get("ctx", 512),
                chunks=spec.get("chunks", 4),
                out=out,
                host=b.get("host", False),
                container=b.get("container", False),
                bundle=b.get("bundle", False),
                env=b.get("env"),
            )
            cmd_logits(ns)
            files[(b["label"], kv)] = out
    return files


def run_pairs(args, builds: list[dict], spec: dict, files: dict[tuple[str, str], str]) -> None:
    """KLD between saved logits: only the test side runs, the base file is reused."""
    by_label = {b["label"]: b for b in builds}
    for pair in spec.get("pairs", []):
        bl, bk = pair["base"], pair["base_kv"]
        tl, tk = pair["test"], pair["test_kv"]
        entry = by_label[tl]
        ns = argparse.Namespace(
            tag=f"{args.tag}-kld-{tl}-{tk}-vs-{bl}-{bk}",
            base=perplexity_of(by_label[bl]["bin"]),
            test=perplexity_of(entry["bin"]),
            env_base=by_label[bl].get("env"),
            env_test=merge_env(entry.get("env"), pair.get("env")),
            ctx=spec.get("ctx", 512),
            chunks=spec.get("chunks", 4),
            force=False,
            base_kld=files[(bl, bk)],
            kv=tk,
            dev=entry.get("dev", args.dev),
            host=entry.get("host", False),
            container=entry.get("container", False),
            bundle=entry.get("bundle", False),
        )
        print(f"--- KLD {tl}/{tk} vs {bl}/{bk}")
        cmd_kld(ns)


def cmd_suite(args) -> None:
    """Full bench: every (build, depth) row, then the KLD deviation check.

    Two forms:
      suite TAG BIN [--depths a,b,c]          one binary
      suite TAG --plan suite.json             the plan owns builds, depths, quality

    The plan is the definition of "full bench" so it cannot drift per session.
    """
    only = {x.strip() for x in (args.only or "prefill,tg,logits,pairs").split(",")}
    plan = load_plan(args.plan) if args.plan else None
    if plan is None:
        if not args.bin:
            die("suite needs either BIN or --plan")
        builds = [{"label": os.path.basename(args.bin), "bin": args.bin, "dev": args.dev}]
        depths = [int(x) for x in (args.depths or "0,16384,65536,131072").split(",")]
        kv = args.kv
        quality = None
        tg_depths: list[int] = []
    else:
        builds = plan["builds"]
        depths = [int(x) for x in (args.depths or plan.get("depths", [0, 16384, 65536, 131072]))]
        kv = args.kv or plan.get("kv", "q8_0")
        tg_depths = plan.get("tg_depths", [])
        quality = plan.get("quality")

    def arm_order(i: int) -> list[dict]:
        """Reverse the arm order on alternate depth blocks so a monotonic thermal
        drift cancels instead of loading onto one build."""
        return builds if i % 2 == 0 else list(reversed(builds))

    for i, depth in enumerate(depths if "prefill" in only else []):
        for b in arm_order(i):
            ns = argparse.Namespace(
                tag=args.tag,
                bins=[b["bin"]],
                mode="abs",
                depth=int(depth),
                pp=args.pp,
                tg=0,
                dev=b.get("dev", args.dev),
                reps=args.reps,
                ub=0,
                batch=0,
                kv=kv,
                ctk=getattr(args, "ctk", None),
                ctv=getattr(args, "ctv", None),
                host=b.get("host", args.host),
                container=b.get("container", False),
                bundle=b.get("bundle", False),
                env=b.get("env"),
                model=b.get("model", getattr(args, "model", MODEL)),
                dram=getattr(args, "dram", None),
                dram_idle=getattr(args, "dram_idle", 2.0),
                note=f"{b['label']} {b.get('note', '')}".strip(),
            )
            cmd_bench(ns)

    if "tg" in only:
        for i, depth in enumerate(tg_depths):
            for b in arm_order(i):
                ns = argparse.Namespace(
                    tag=args.tag,
                    bins=[b["bin"]],
                    mode="abs",
                    depth=int(depth),
                    pp=0,
                    tg=args.tg,
                    dev=b.get("dev", args.dev),
                    reps=args.reps,
                    ub=0,
                    batch=0,
                    kv=kv,
                    ctk=getattr(args, "ctk", None),
                    ctv=getattr(args, "ctv", None),
                    host=b.get("host", args.host),
                    container=b.get("container", False),
                    bundle=b.get("bundle", False),
                    env=b.get("env"),
                    model=b.get("model", getattr(args, "model", MODEL)),
                    dram=getattr(args, "dram", None),
                    dram_idle=getattr(args, "dram_idle", 2.0),
                    note=f"{b['label']} decode".strip(),
                )
                cmd_bench(ns)

    logits = plan.get("logits") if plan and ({"logits", "pairs"} & only) else None
    if logits:
        files = save_logits(args, builds, logits)
        run_pairs(args, builds, logits, files)
    if not quality:
        return
    by_label = {b["label"]: b for b in builds}
    pairs = quality.get("pairs") or [
        {"base": quality["base"], "test": t} for t in quality.get("tests", [])
    ]
    kld_cache: dict[str, str] = {}
    for pair in pairs:
        base_label, test_label = pair["base"], pair["test"]
        base_entry, entry = by_label[base_label], by_label[test_label]
        if base_label not in kld_cache:
            kld_cache[base_label] = os.path.join(
                ROOT, "results", f"kld-base-{args.tag}-{base_label}.kld"
            )
        base_kld = kld_cache[base_label]
        print(f"--- KLD {test_label} vs {base_label} (base logits {base_kld})")
        ns = argparse.Namespace(
            tag=f"{args.tag}-kld-{test_label}-vs-{base_label}",
            base=base_entry["bin"],
            test=entry["bin"],
            env_base=base_entry.get("env"),
            env_test=merge_env(entry.get("env"), pair.get("env")),
            ctx=quality.get("ctx", 512),
            chunks=quality.get("chunks", 4),
            force=False,
            base_kld=base_kld,
            host=entry.get("host", False),
            container=entry.get("container", False),
            bundle=entry.get("bundle", False),
        )
        cmd_kld(ns)


def cmd_profile(args) -> None:
    model = getattr(args, "model", MODEL)
    if args.depth > TRACE_MAX_DEPTH and not getattr(args, "allow_deep_trace", False):
        die(
            f"refusing a trace at d={args.depth}: >{TRACE_MAX_DEPTH} crashed the host on 2026-12-12; "
            "pass --allow-deep-trace only after verifying the model/context fits"
        )
    d = run_dir(args.tag)
    ctk, ctv = kv_types(args)
    shape = f"tg{args.tg}@d{args.depth}" if args.tg else f"pp{args.pp}@d{args.depth}"
    pref = os.path.join(d, f"trace-{shape}")
    for f in os.listdir(d):
        if f.startswith(os.path.basename(pref)) and f.endswith((".csv", ".txt")):
            os.remove(os.path.join(d, f))
    log = pref + ".log"
    sampler = ClockSampler()
    sampler.start()
    rc = execute(
        log,
        [
            "rocprofv3",
            "--kernel-trace",
            "-f",
            "csv",
            "-o",
            pref,
            "--",
            args.bin,
            "-m",
            model,
            *lb_flags(
                args.depth,
                0 if args.tg else args.pp,
                args.tg,
                args.dev,
                getattr(args, "reps", 1),
                ctk,
                args.ub,
                args.batch,
                ctv=ctv,
            ),
        ],
        runtime=RUNTIME_CONTAINER,
        extra_env=list(args.env or []),
    )
    sampler.stop_flag.set()
    sampler.join(timeout=2)
    sampler.write_json(
        os.path.join(d, f"sys-trace-{shape}.json"),
        {
            "tag": args.tag,
            "shape": shape,
            "binary": os.path.basename(args.bin),
            "bin_path": args.bin,
            "env": list(args.env or []),
        },
    )
    if rc != 0:
        die(f"trace failed, see {log}")
    csv = sorted(
        f for f in os.listdir(d) if f.startswith(os.path.basename(pref)) and f.endswith(".csv")
    )
    # rocprofv3 also writes an *_agent_info.csv; only the kernel trace has kernels
    csv = [f for f in csv if "kernel_trace" in f] or csv
    if not csv:
        die(f"no csv produced for {pref}")
    out = pref + ".txt"
    header = (
        f"# {time.strftime('%Y-%m-%dT%H:%M:%S%z')} {sampler.result()} "
        f"{os.path.basename(args.bin)} sha={bin_sha(args.bin)} "
        f"model={os.path.basename(model)} depth={args.depth} pp={args.pp} "
        f"reps={getattr(args, 'reps', 1)} qsa={args.qsa} marker={args.marker} "
        f"no_bins={int(getattr(args, 'no_bins', False))} kv={ctk}/{ctv}\n"
    )
    p = subprocess.run(
        [
            sys.executable,
            os.path.join(os.path.dirname(__file__), "tools/trace_bins.py"),
            os.path.join(d, csv[0]),
            "--qsa",
            str(args.qsa),
            *(
                ["--marker", args.marker, "--marker-count", str(args.marker_count)]
                if args.marker
                else []
            ),
            *(["--no-bins"] if getattr(args, "no_bins", False) else []),
            "--tokens",
            "1" if args.tg else str(args.tokens),
            *(["--decode", "--steps", str(args.tg)] if args.tg else []),
        ],
        capture_output=True,
        text=True,
    )
    if p.returncode != 0:
        detail = (p.stderr or p.stdout or f"rc={p.returncode}").strip().splitlines()
        die(
            f"trace_bins failed ({detail[-1] if detail else f'rc={p.returncode}'}); "
            "likely no lightning indexer in this model (cannot cut ubatch bins); "
            f"CSV kept at {os.path.join(d, csv[0])}"
        )
    Path(out).write_text(header + p.stdout)
    print(Path(out).read_text())
    append_summary(
        d,
        date=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        tag=args.tag,
        kind="trace",
        shape=shape,
        device=args.dev,
        reps=getattr(args, "reps", 1),
        value=csv[0],
        sd="",
        bin=os.path.basename(args.bin),
        sha=bin_sha(args.bin),
        sclk=sampler.result(),
        note=f"model={os.path.basename(model)} kv={ctk}/{ctv} {sampler.sensor_note()}",
    )


def cmd_host(args) -> None:
    """Host-stage timeline: rocprofv3 runtime-trace + in-band /proc sampler.

    Captures what kernel-only traces miss: the period wall between graph
    anchors, GPU-busy union (kernels + copies), GPU-idle host gap split into
    HIP API vs host CPU outside it, and per-window CPU/faults/I/O/GGUF RSS/sclk.
    Also samples sysfs DPM clocks (sclk/mclk/fclk/socclk/dcefclk), amdgpu
    temp/PPT, k10temp and CPU scaling_khz at ~0.5 s into the sampler JSON.
    Diagnostic evidence only; tracing and sampling perturb timings.
    """
    model = getattr(args, "model", MODEL)
    if args.depth > TRACE_MAX_DEPTH and not getattr(args, "allow_deep_trace", False):
        die(
            f"refusing a host trace at d={args.depth}: >{TRACE_MAX_DEPTH} crashed the host on 2026-12-12; "
            "pass --allow-deep-trace only after verifying the model/context fits"
        )
    d = run_dir(args.tag)
    ctk, ctv = kv_types(args)
    shape = f"tg{args.tg}@d{args.depth}" if args.tg else f"pp{args.pp}@d{args.depth}"
    pref = os.path.join(d, f"host-{shape}")
    for f in os.listdir(d):
        if f.startswith(os.path.basename(pref)) and f.endswith((".csv", ".txt")):
            os.remove(os.path.join(d, f))
    log = pref + ".log"
    dram = getattr(args, "dram", None)
    dram_idle = float(getattr(args, "dram_idle", 2.0))
    dram_interval = float(getattr(args, "dram_interval", 0.01))
    dc = _dram_tools() if dram else None
    idle_before = None
    idle_after = None
    tl = None
    if dram:
        if dram_idle > 0:
            idle_before = dc.sample_idle(dram, dram_idle)
        if dram_interval <= 0:
            die("--dram-interval must be > 0")
    sampler = HostSampler(
        os.path.basename(args.bin),
        interval=getattr(args, "sample_interval", 0.05),
        model_hint=model,
        smaps=True,
        sclk=True,
    )
    sampler.start()
    trace_flag = {
        "runtime": ["--runtime-trace"],
        "sys": ["--sys-trace"],
        "kernel": ["--kernel-trace"],
    }[getattr(args, "trace_mode", "runtime")]
    if dram:
        tl = DramTimeline(dram, interval=dram_interval)
        tl.start()
    rc = execute(
        log,
        [
            "rocprofv3",
            *trace_flag,
            "-f",
            "csv",
            "-o",
            pref,
            "--",
            args.bin,
            "-m",
            model,
            *lb_flags(
                args.depth,
                0 if args.tg else args.pp,
                args.tg,
                args.dev,
                getattr(args, "reps", 1),
                ctk,
                args.ub,
                args.batch,
                ctv=ctv,
            ),
        ],
        runtime=RUNTIME_CONTAINER,
        extra_env=list(args.env or []),
    )
    if tl is not None:
        tl.stop()
    sampler.stop_flag.set()
    sampler.join(timeout=2)
    sampler_path = os.path.join(d, f"host-sampler-{shape}.json")
    sampler.write_json(sampler_path, {"tag": args.tag, "shape": shape, "env": list(args.env or [])})
    dram_timeline_path = None
    if dram and tl is not None:
        if dram_idle > 0:
            idle_after = dc.sample_idle(dram, dram_idle)
        dram_timeline_path = os.path.join(d, f"dram-timeline-{shape}.json")
        payload = dram_timeline_payload(
            tl,
            idle_before,
            idle_after,
            {
                "tag": args.tag,
                "shape": shape,
                "model": os.path.basename(model),
                "bin": os.path.basename(args.bin),
                "sha": bin_sha(args.bin),
                "mode": getattr(args, "trace_mode", "runtime"),
            },
        )
        Path(dram_timeline_path).write_text(json.dumps(payload, indent=1))
        print(
            f"{args.tag} dram timeline {dram} "
            f"raw={payload['raw_gbps']}GB/s net={payload['net_gbps']}GB/s "
            f"idle={payload['idle']['combined_gbps']} -> {dram_timeline_path}",
            flush=True,
        )
    if rc != 0:
        die(f"host trace failed rc={rc}, see {log}")
    ub_eff = args.ub or 512
    batch_eff = args.batch or 2048
    if ub_eff > batch_eff:
        ub_eff = batch_eff
    if args.tg:
        keep_last = max(1, getattr(args, "reps", 1) * args.tg)
    else:
        per_run = max(1, (args.pp + ub_eff - 1) // ub_eff)
        keep_last = max(1, getattr(args, "reps", 1) * per_run)
    bins_path = os.path.join(d, f"host-bins-{shape}.tsv")
    json_path = os.path.join(d, f"host-report-{shape}.json")
    out = pref + ".txt"
    parser_cmd = [
        sys.executable,
        os.path.join(os.path.dirname(__file__), "tools/host_profile.py"),
        pref,
        "--qsa",
        str(args.qsa),
        "--tokens",
        "1" if args.tg else str(args.tokens),
        "--keep-last",
        str(keep_last),
        "--sampler",
        sampler_path,
        "--bins-tsv",
        bins_path,
        "--json-out",
        json_path,
    ]
    if args.marker:
        parser_cmd += ["--marker", args.marker, "--marker-count", str(args.marker_count)]
    if args.tg:
        parser_cmd += ["--decode"]
    if dram_timeline_path:
        parser_cmd += ["--dram-timeline", dram_timeline_path]
    p = subprocess.run(parser_cmd, capture_output=True, text=True)
    if p.returncode != 0:
        detail = (p.stderr or p.stdout or f"rc={p.returncode}").strip().splitlines()
        die(
            f"host_profile failed ({detail[-1] if detail else f'rc={p.returncode}'}); "
            f"trace CSVs kept under {d}"
        )
    header = (
        f"# {time.strftime('%Y-%m-%dT%H:%M:%S%z')} {sampler.result()} "
        f"{os.path.basename(args.bin)} sha={bin_sha(args.bin)} "
        f"model={os.path.basename(model)} depth={args.depth} pp={args.pp} tg={args.tg} "
        f"reps={getattr(args, 'reps', 1)} ub={args.ub or 'default'} batch={args.batch or 'default'} "
        f"qsa={args.qsa} marker={args.marker} mode={getattr(args, 'trace_mode', 'runtime')} "
        f"kv={ctk}/{ctv} sampler={os.path.basename(sampler_path)}"
        + (
            f" dram={dram} timeline={os.path.basename(dram_timeline_path)}"
            if dram_timeline_path
            else ""
        )
        + "\n"
    )
    Path(out).write_text(header + p.stdout)
    print(Path(out).read_text())
    append_summary(
        d,
        date=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        tag=args.tag,
        kind="host",
        shape=shape,
        device=args.dev,
        reps=getattr(args, "reps", 1),
        value=os.path.basename(out),
        sd="",
        bin=os.path.basename(args.bin),
        sha=bin_sha(args.bin),
        sclk=sampler.result(),
        note=f"model={os.path.basename(model)} kv={ctk}/{ctv} sampler={os.path.basename(sampler_path)} {sampler.sensor_note()}"
        + (
            f" dram={dram} timeline={os.path.basename(dram_timeline_path)}"
            if dram_timeline_path
            else ""
        ),
    )


def cmd_opsweep(args) -> None:
    """Cold/warm HIP op sweep with L2 flush and HIP event timing (diagnostic)."""
    d = run_dir(args.tag)
    log = os.path.join(d, f"op-sweep-{args.tag}.jsonl")
    argv = [
        args.bin,
        "--reps",
        str(args.reps),
        "--warmup",
        str(args.warmup),
        "--warm-copies",
        str(args.warm_copies),
    ]
    argv += ["--flush-mb", str(args.flush_mb)]
    if args.cases:
        argv += ["--cases", args.cases]
    if args.roof_gbps:
        argv += ["--roof-gbps", str(args.roof_gbps)]
    if args.roof_tflops:
        argv += ["--roof-tflops", str(args.roof_tflops)]
    sampler = ClockSampler()
    sampler.start()
    rc = execute(log, argv, runtime_of(args), extra_env=list(args.env or []))
    sampler.stop_flag.set()
    sampler.join(timeout=2)
    sampler.write_json(
        os.path.join(d, f"sys-opsweep-{args.tag}.json"),
        {
            "tag": args.tag,
            "shape": f"opsweep:{args.cases or 'all'}",
            "binary": os.path.basename(args.bin),
            "bin_path": args.bin,
            "env": list(args.env or []),
        },
    )
    sclk = sampler.result()
    sys_note = sampler.sensor_note()
    if rc != 0:
        die(f"opsweep failed rc={rc}, see {log}")
    text = Path(log).read_text(errors="ignore")
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            print(line)
    for row in rows:
        if "skipped" in row:
            print(f"{row.get('case')}: skipped ({row.get('skipped')})")
        elif "warm_us" in row:
            print(
                f"{row.get('case')}: warm {row['warm_us']:.2f} us "
                f"cold {row['cold_median_us']:.2f} us "
                f"(cold/warm {row.get('cold_over_warm', 0):.3f}, "
                f"warm {row.get('warm_gbps', 0):.1f} GB/s, cold {row.get('cold_gbps', 0):.1f} GB/s)"
            )
    append_summary(
        d,
        date=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        tag=args.tag,
        kind="opsweep",
        shape=f"opsweep:{args.cases or 'all'}",
        device=args.dev,
        reps=args.reps,
        value=f"{len(rows)} cases",
        sd="jsonl",
        bin=os.path.basename(args.bin),
        sha=bin_sha(args.bin),
        sclk=sclk,
        note=(
            f"flush_mb={args.flush_mb} warmup={args.warmup} "
            f"warm_copies={args.warm_copies} "
            f"roof_gbps={args.roof_gbps} roof_tflops={args.roof_tflops} "
            f"log={log}" + (f" {sys_note}" if sys_note != "sys=-" else "")
        ),
    )
    print(f"opsweep JSONL: {log}")


def cmd_op(args) -> None:
    """Op-level evidence.

    Default is `test-backend-ops perf` (throughput, one case, `--case` selects it).
    `--test` runs the correctness mode instead (no `perf` subcommand): the backend
    compares each case against the CPU reference and prints a pass count. In that
    mode `--case` is a filter, not a selector, because several cases legitimately
    match one shape.
    """
    d = run_dir(args.tag)
    tag = args.op + ("-" + re.sub(r"[,=]", "_", args.case) if args.case else "")
    log = os.path.join(d, f"op-{tag}.log")
    argv = [args.bin] + ([] if args.test else ["perf"]) + ["-o", args.op, "-b", args.dev]
    if args.case:
        argv += ["-p", args.case]
    sampler = HostSampler(os.path.basename(args.bin), interval=0.1, smaps=False, sclk=True)
    sampler.start()
    rc = execute(log, argv, runtime_of(args), extra_env=list(args.env or []))
    sampler.stop_flag.set()
    sampler.join(timeout=2)
    sampler.write_sensor_json(
        os.path.join(d, f"sys-op-{tag}.json"),
        {
            "tag": args.tag,
            "shape": f"{args.op}{':' + args.case if args.case else ''}",
            "binary": os.path.basename(args.bin),
            "bin_path": args.bin,
            "env": list(args.env or []),
        },
    )
    sclk = sampler.result()
    sys_note = sampler.sensor_note()
    if rc != 0:
        die(f"op bench failed, see {log}")
    if args.test:
        txt = Path(log).read_text()
        m = re.search(r"(\d+)/(\d+) (?:tests )?passed", txt) or re.search(
            r"passed\s*:?\s*(\d+)\s*/\s*(\d+)", txt
        )
        if not m:
            die(f"could not parse a pass count from {log}")
        npass, ntot = m.groups()
        print(f"{args.tag} {tag} -> {npass}/{ntot} passed")
        append_summary(
            d,
            date=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            tag=args.tag,
            kind="op-test",
            shape=f"{args.op}{':' + args.case if args.case else ''}",
            device=args.dev,
            reps=1,
            value=f"{npass}/{ntot}",
            sd="passed",
            bin=os.path.basename(args.bin),
            sha=bin_sha(args.bin),
            sclk=sclk,
            note=(
                ("env=" + ",".join(args.env or []) if args.env else "")
                + (" " if args.env and sys_note != "sys=-" else "")
                + (sys_note if sys_note != "sys=-" else "")
            ),
        )
        return
    rows = [ln.strip() for ln in Path(log).read_text().splitlines() if args.op + "(" in ln]
    if args.case:
        rows = [ln for ln in rows if args.case in ln]
    if not rows:
        die(f"no {args.op}( row matched --case {args.case!r} in {log}")
    if len(rows) > 1:
        die(f"{len(rows)} {args.op} cases matched; pass --case to select one (see {log})")
    line = rows[0]
    m = re.search(r"([0-9.]+) us/run", line)
    if not m:
        die(f"could not parse a us/run value from {log}")
    us = float(m.group(1))
    print(f"{args.tag} {tag} -> {us:.2f} us/run")
    append_summary(
        d,
        date=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        tag=args.tag,
        kind="op",
        shape=f"{args.op}{':' + args.case if args.case else ''}",
        device=args.dev,
        reps=1,
        value=f"{us:.2f}",
        sd="us/run",
        bin=os.path.basename(args.bin),
        sha=bin_sha(args.bin),
        sclk=sclk,
        note=sys_note if sys_note != "sys=-" else "",
    )


def ppl_flags(
    ctx: int,
    chunks: int,
    kv: str,
    dev: str | None = None,
    ub: int = 512,
    batch: int = 0,
    ctv: str | None = None,
) -> list[str]:
    flags = [
        "-m",
        MODEL,
        "-f",
        CORPUS,
        "-c",
        str(ctx),
        "--chunks",
        str(chunks),
        "-fa",
        "on",
        "-ngl",
        "999",
        "-t",
        "7",
        "-lm",
        "mmap",
        "-lzm",
        "on",
        "-ot",
        "per_layer_token_embd=CPU",
        "-ub",
        str(ub),
        "-ctk",
        kv,
        "-ctv",
        ctv or kv,
    ]
    if batch > 0:
        flags += ["-b", str(batch)]
    if dev:
        flags.extend(["--device", dev])
    return flags


def perplexity_of(bench_bin: str) -> str:
    """The KLD/logits tool lives next to llama-bench in the same build tree."""
    return os.path.join(os.path.dirname(bench_bin), "llama-perplexity")


def cmd_logits(args) -> None:
    """Save the full-vocab log-probabilities of one build for offline KLD pairs."""
    d = run_dir(args.tag)
    out = args.out or os.path.join(ROOT, "results", f"logits-{args.tag}.bin")
    ctk, ctv = kv_types(args)
    kv_tag = kv_label(args).replace("/", "-")
    log = os.path.join(d, f"logits-{os.path.basename(args.bin)}-{kv_tag}.log")
    rc = execute(
        log,
        [
            args.bin,
            *ppl_flags(
                args.ctx,
                args.chunks,
                ctk,
                args.dev,
                getattr(args, "ub", 512),
                getattr(args, "batch", 0),
                ctv=ctv,
            ),
            "--save-all-logits",
            out,
        ],
        runtime=runtime_of(args),
        extra_env=list(args.env or []),
    )
    if rc != 0:
        die(f"logits run failed, see {log}")
    mb = os.path.getsize(out) / 2**20
    print(f"{args.tag} logits {kv_label(args)} {mb:.0f} MiB -> {out}")
    append_summary(
        d,
        date=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        tag=args.tag,
        kind="logits",
        shape=f"ctx{args.ctx}-chunks{args.chunks}-{kv_tag}",
        device=args.dev,
        reps=args.chunks,
        value=out,
        sd="",
        bin=os.path.basename(args.bin),
        sha=bin_sha(args.bin),
        sclk="",
        note=f"kv={kv_label(args)}",
    )


def cmd_kld(args) -> None:
    """Perplexity + KLD against the same-binary control (the acceptance gate)."""
    d = run_dir(args.tag)
    base_kld = getattr(args, "base_kld", None) or os.path.join(
        ROOT, "results", f"kld-base-{args.tag}.kld"
    )
    ctk, ctv = kv_types(args)
    common = ppl_flags(
        args.ctx,
        args.chunks,
        ctk,
        getattr(args, "dev", None),
        getattr(args, "ub", 512),
        getattr(args, "batch", 0),
        ctv=ctv,
    )
    log_base = os.path.join(d, "kld-base.log")
    if not os.path.exists(base_kld) or args.force:
        rc = execute(
            log_base,
            [args.base, *common, "--save-all-logits", base_kld],
            runtime=runtime_of(args),
            extra_env=list(args.env_base or []),
        )
        if rc != 0:
            die(f"base logits failed, see {log_base}")
    log = os.path.join(d, "kld-test.log")
    rc = execute(
        log,
        [args.test, *common, "--kl-divergence", "--kl-divergence-base", base_kld],
        runtime=runtime_of(args),
        extra_env=list(args.env_test or []),
    )
    if rc != 0:
        die(f"KLD run failed, see {log}")
    txt = Path(log).read_text()
    keys = ("Mean    KLD", "Median  KLD", "Maximum KLD", "99.9%   KLD", "Same top p", "Mean PPL")
    for ln in txt.splitlines():
        if any(ln.strip().startswith(k) for k in keys) or "Mean PPL(" in ln:
            print(ln.strip())

    def val(label: str) -> str:
        m = re.search(label + r"\s*:\s*([-0-9.]+)", txt)
        return m.group(1) if m else "-"

    append_summary(
        d,
        date=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        tag=args.tag,
        kind="kld",
        shape=f"ctx{args.ctx}-chunks{args.chunks}",
        device="GPU",
        reps=args.chunks,
        value=val("Mean    KLD"),
        sd=val("Maximum KLD"),
        bin=f"{os.path.basename(args.base)}/{os.path.basename(args.test)}",
        sha=bin_sha(args.test),
        sclk="",
        note=f"base={','.join(args.env_base or ['none'])} test={','.join(args.env_test or ['none'])}",
    )


def cmd_ppl(args) -> None:
    """Plain perplexity with an explicit ubatch, for what the KLD gate misses.

    The KLD gate runs prefill-shaped batches (512 tokens), so a change that only
    picks a different kernel when n_tokens == 1 is invisible to it. `-ub 1`
    decodes every token one at a time, which is the path under test.
    """
    d = run_dir(args.tag)
    log = os.path.join(d, f"ppl-ctx{args.ctx}-ub{args.ub}-chunks{args.chunks}.log")
    ctk, ctv = kv_types(args)
    rc = execute(
        log,
        [
            args.bin,
            *ppl_flags(args.ctx, args.chunks, ctk, args.dev, args.ub, args.batch, ctv=ctv),
        ],
        runtime=runtime_of(args),
        extra_env=list(args.env or []),
        timeout=args.timeout,
    )
    if rc != 0:
        die(f"ppl run failed, see {log}")
    m = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", Path(log).read_text())
    if not m:
        die(f"could not parse PPL from {log}")
    value, sd = m.group(1), m.group(2)
    print(
        f"{args.tag} ppl ctx{args.ctx} ub{args.ub} chunks{args.chunks} "
        f"{args.dev or ''} -> {value} +/- {sd}"
    )
    append_summary(
        d,
        date=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        tag=args.tag,
        kind="ppl",
        shape=f"ctx{args.ctx}-ub{args.ub}-chunks{args.chunks}",
        device=args.dev or "GPU",
        reps=args.chunks,
        value=value,
        sd=sd,
        bin=os.path.basename(args.bin),
        sha=bin_sha(args.bin),
        sclk="",
        note=f"env={','.join(args.env or ['none'])}",
    )


SERVER_HEALTH_TIMEOUT = 600
SERVER_CPT = 4.5  # chars/token estimate (same calibration as prefill_ab.py)
SERVER_CTX_MARGIN = 64  # tokens kept below --ctx beyond --tg for --depth-prompt
DEPTH_PROMPT_BAND_FRAC = 0.002  # declared near-target band: max(16 tok, 0.2% of target)
DEPTH_PROMPT_BAND_MIN = 16
SERVER_TRACE_MARGIN = 128  # template/tokenization margin on the --trace size estimate
SERVER_TRACE_TG_MAX = 32  # plan deadline guard for the traced arm
DEFAULT_PROMPT_SOURCE = str(Path(__file__).resolve().parent / "results/corpus-large.txt")
SHARED_TEXT = "The quick brown fox jumps over the lazy dog. "
SERVER_WORDS = [
    "the",
    "quick",
    "brown",
    "fox",
    "jumps",
    "over",
    "a",
    "lazy",
    "dog",
    "while",
    "steady",
    "river",
    "water",
    "runs",
    "past",
    "an",
    "old",
    "stone",
    "mill",
    "and",
    "birds",
    "sing",
    "in",
    "the",
    "tall",
    "pines",
    "before",
    "the",
    "morning",
    "light",
    "reaches",
    "the",
    "quiet",
    "valley",
    "and",
    "warm",
    "wind",
    "moves",
    "through",
    "green",
    "grass",
    "under",
    "clear",
    "blue",
    "sky",
    "near",
    "the",
    "distant",
    "hills",
    "where",
    "small",
    "streams",
    "gather",
    "into",
    "wide",
    "lakes",
    "and",
    "boats",
    "rest",
    "beside",
    "wooden",
    "docks",
    "until",
    "the",
    "evening",
    "tide",
    "turns",
    "toward",
    "shore",
]


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def server_prompt(stream: int, n_chars: int, mode: str) -> str:
    """Same character length for every stream; distinct streams get rotated text."""
    if mode == "shared":
        return (SHARED_TEXT * (n_chars // len(SHARED_TEXT) + 1))[:n_chars]
    parts: list[str] = []
    total = 0
    i = stream * 7
    while total <= n_chars:
        word = SERVER_WORDS[i % len(SERVER_WORDS)]
        parts.append(word)
        total += len(word) + 1
        i += 1
    return " ".join(parts)[:n_chars]


def wait_health(proc: subprocess.Popen, base_url: str, timeout: int) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(base_url + "/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def stop_server(proc: subprocess.Popen) -> None:
    """Terminate the server process group; never leave a llama-server behind."""
    pgid = proc.pid  # start_new_session=True makes the child its own group leader
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGTERM)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pgid, signal.SIGKILL)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    deadline = time.time() + 5
    while time.time() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.2)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGKILL)


def _proc_argv(entry: Path) -> list[str]:
    try:
        return [
            a for a in (entry / "cmdline").read_bytes().decode(errors="ignore").split("\0") if a
        ]
    except OSError:
        return []


def _proc_pids(predicate) -> list[int]:
    pids: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        argv = _proc_argv(entry)
        if argv and predicate(argv):
            pids.append(int(entry.name))
    return pids


def server_pids_on_port(port: int, binary: str) -> list[int]:
    names = {os.path.basename(binary), "llama-server"}

    def match(argv: list[str]) -> bool:
        if os.path.basename(argv[0]) not in names:
            return False
        return any(
            argv[i] == "--port" and i + 1 < len(argv) and argv[i + 1] == str(port)
            for i in range(len(argv))
        )

    return _proc_pids(match)


def server_pids_on_socket(socket_path: str, binary: str) -> list[int]:
    names = {os.path.basename(binary), "llama-server"}

    def match(argv: list[str]) -> bool:
        if os.path.basename(argv[0]) not in names:
            return False
        return any(
            argv[i] == "--host" and i + 1 < len(argv) and argv[i + 1] == socket_path
            for i in range(len(argv))
        )

    return _proc_pids(match)


def rocprof_pids_for_trace(trace_pref: str | None) -> list[int]:
    if not trace_pref:
        return []

    def match(argv: list[str]) -> bool:
        if trace_pref not in argv:
            return False
        return any(os.path.basename(arg).startswith("rocprofv3") for arg in argv)

    return _proc_pids(match)


def kill_leftover_server(port: int, binary: str) -> list[int]:
    """Fallback: any llama-server still holding our private port gets killed."""
    killed: list[int] = []
    for pid in server_pids_on_port(port, binary):
        try:
            os.kill(pid, signal.SIGKILL)
            killed.append(pid)
        except ProcessLookupError:
            pass
    return killed


def kill_leftover_traced(socket_path: str, binary: str, trace_pref: str | None) -> list[int]:
    """Kill any leftover container llama-server (by --host socket) / rocprofv3."""
    pids = list(
        dict.fromkeys(
            server_pids_on_socket(socket_path, binary) + rocprof_pids_for_trace(trace_pref)
        )
    )
    killed: list[int] = []
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
            killed.append(pid)
        except ProcessLookupError:
            pass
    return killed


def stop_traced_server(
    proc: subprocess.Popen, socket_path: str, binary: str, trace_pref: str | None
) -> None:
    """Stop the inner llama-server (matched by --host socket) so rocprofv3 flushes."""
    pids = server_pids_on_socket(socket_path, binary)
    if pids:
        for pid in pids:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGTERM)
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        stop_server(proc)
    deadline = time.time() + 10
    while time.time() < deadline and server_pids_on_socket(socket_path, binary):
        time.sleep(0.2)
    leftovers = kill_leftover_traced(socket_path, binary, trace_pref)
    if leftovers:
        print(f"killed leftover traced pids: {leftovers}", file=sys.stderr)


class UnixSocketRelay:
    """Host TCP 127.0.0.1:<port> byte relay to a Unix-domain socket.

    The trace server binds a Unix socket inside the container's isolated
    network namespace; the host-side HTTP code keeps using base_url over this
    relay. Handles sequential/parallel HTTP connections with daemon threads
    and stops without hanging on idle sockets.
    """

    def __init__(self, unix_path: str) -> None:
        self.unix_path = unix_path
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._sockets: set[socket.socket] = set()
        self._threads: list[threading.Thread] = []
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 0))
            listener.listen(64)
            listener.settimeout(0.5)
        except OSError:
            listener.close()
            raise
        self._listener = listener
        self.port = int(listener.getsockname()[1])
        self._accept_thread = threading.Thread(
            target=self._accept_loop, name="unix-relay-accept", daemon=True
        )

    def start(self) -> None:
        self._accept_thread.start()

    def _track(self, sock: socket.socket) -> None:
        with self._lock:
            self._sockets.add(sock)

    def _untrack(self, sock: socket.socket) -> None:
        with self._lock:
            self._sockets.discard(sock)

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                client, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            client.settimeout(0.5)
            self._track(client)
            thread = threading.Thread(
                target=self._handle_client,
                args=(client,),
                name="unix-relay-client",
                daemon=True,
            )
            with self._lock:
                self._threads.append(thread)
            thread.start()

    def _pump(self, src: socket.socket, dst: socket.socket) -> None:
        while not self._stop.is_set():
            try:
                data = src.recv(65536)
            except TimeoutError:
                continue
            except OSError:
                return
            if not data:
                with contextlib.suppress(OSError):
                    dst.shutdown(socket.SHUT_WR)
                return
            try:
                dst.sendall(data)
            except OSError:
                return

    def _handle_client(self, client: socket.socket) -> None:
        upstream: socket.socket | None = None
        pumps: list[threading.Thread] = []
        try:
            upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            upstream.settimeout(0.5)
            upstream.connect(self.unix_path)
            self._track(upstream)
            for src, dst in ((client, upstream), (upstream, client)):
                pump = threading.Thread(
                    target=self._pump,
                    args=(src, dst),
                    name="unix-relay-pump",
                    daemon=True,
                )
                pumps.append(pump)
                pump.start()
            while not self._stop.is_set() and any(t.is_alive() for t in pumps):
                for pump in pumps:
                    pump.join(timeout=0.2)
        except OSError:
            pass
        finally:
            if self._stop.is_set():
                for sock in (client, upstream):
                    if sock is not None:
                        with contextlib.suppress(OSError):
                            sock.shutdown(socket.SHUT_RDWR)
            for sock in (client, upstream):
                if sock is not None:
                    self._untrack(sock)
                    with contextlib.suppress(OSError):
                        sock.close()
            for pump in pumps:
                if pump.is_alive():
                    pump.join(timeout=1.0)

    def stop(self) -> None:
        self._stop.set()
        with contextlib.suppress(OSError):
            self._listener.close()
        with self._lock:
            socks = list(self._sockets)
            threads = list(self._threads)
        for sock in socks:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                sock.close()
        if self._accept_thread.is_alive():
            self._accept_thread.join(timeout=2.0)
        for thread in threads:
            if thread.is_alive():
                thread.join(timeout=2.0)


def http_json(
    method: str, url: str, payload: dict | None = None, timeout: int = 120
) -> tuple[int, dict, float]:
    """JSON HTTP helper (stdlib): returns status, parsed body and client wall ms."""
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            status = int(r.status)
    except urllib.error.HTTPError as e:
        raw = e.read()
        status = int(e.code)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    try:
        body = json.loads(raw.decode("utf-8", errors="replace")) if raw else {}
    except json.JSONDecodeError:
        body = {"raw": raw.decode("utf-8", errors="replace")[:2000]}
    if not isinstance(body, dict):
        body = {"value": body}
    return status, body, wall_ms


def gtt_used_bytes() -> int | None:
    try:
        return int(Path(GTT_USED_F).read_text().strip())
    except (OSError, ValueError):
        return None


def load_prompt_source(path: str) -> str:
    txt = Path(path).read_text()
    if txt.lstrip().startswith("["):
        try:
            data = json.loads(txt)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, list) and data and all(isinstance(x, str) for x in data):
            txt = "\n\n".join(data)
    if not txt.strip():
        die(f"--prompt-source {path} is empty")
    return txt


def source_text(source: str, n_chars: int) -> str:
    """Deterministic text of exactly n_chars characters from a fixed source."""
    if n_chars <= 0:
        return ""
    unit = source.rstrip() or source
    if len(unit) >= n_chars:
        return unit[:n_chars]
    sep = "\n\n"
    reps = n_chars // (len(unit) + len(sep)) + 1
    return sep.join([unit] * reps)[:n_chars]


def count_prompt_tokens(base_url: str, text: str, chat: bool) -> tuple[int, str]:
    if chat:
        status, body, _ = http_json(
            "POST",
            base_url + "/v1/chat/completions/input_tokens",
            {"messages": [{"role": "user", "content": text}]},
            timeout=600,
        )
        n = body.get("input_tokens")
        if status != 200 or not isinstance(n, int):
            die(f"chat prompt token count failed (status {status}): {body}")
        return n, "chat_input_tokens"
    status, body, _ = http_json(
        "POST",
        base_url + "/tokenize",
        {"content": text, "add_special": True, "parse_special": True},
        timeout=600,
    )
    tokens = body.get("tokens")
    if status != 200 or not isinstance(tokens, list):
        die(f"raw prompt token count failed (status {status}): {body}")
    return len(tokens), "tokenize"


def size_depth_prompt(
    base_url: str, target: int, source_path: str, chat: bool
) -> tuple[str, int, dict]:
    source = load_prompt_source(source_path)
    band = max(DEPTH_PROMPT_BAND_MIN, round(DEPTH_PROMPT_BAND_FRAC * target))
    goal = max(1, min(8, band))
    chars = max(1, int(target * SERVER_CPT))
    best: tuple[int, str, int, int] | None = None
    calls = 0
    mode = ""
    for _ in range(24):
        text = source_text(source, chars)
        count, mode = count_prompt_tokens(base_url, text, chat)
        calls += 1
        diff = abs(count - target)
        if best is None or diff < best[0]:
            best = (diff, text, count, chars)
        if diff <= goal:
            break
        if count <= 0:
            new_chars = chars + max(1, int(target * SERVER_CPT))
        else:
            new_chars = round(chars * target / count)
            if new_chars == chars:
                new_chars = chars + max(1, (target - count) * 2)
        chars = max(1, new_chars)
    assert best is not None
    diff, text, count, chars = best
    if diff > band:
        die(
            f"depth prompt sizing missed: target={target} counted={count} "
            f"band=±{band} chars={chars} source={source_path}"
        )
    meta = {
        "target_tokens": target,
        "counted_tokens": count,
        "band_tokens": band,
        "mode": mode,
        "count_calls": calls,
        "chars": len(text),
        "source": source_path,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "chat": chat,
    }
    return text, count, meta


def _digest_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _digest_json(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _slot_action(
    base_url: str, slot: int, action: str, filename: str | None, gtt_trace: bool
) -> dict:
    body = {} if filename is None else {"filename": filename}
    path = f"/slots/{slot}?action={action}"
    gtt_before = gtt_used_bytes() if gtt_trace else None
    err = None
    t0 = time.monotonic()
    try:
        status, resp, wall_ms = http_json("POST", base_url + path, body, timeout=7200)
    except Exception as e:  # record transport failure as evidence
        status, resp, wall_ms, err = None, {}, None, repr(e)
    t1 = time.monotonic()
    if _SLOT_EVENT_HOOK is not None:
        _SLOT_EVENT_HOOK(
            {
                "kind": "slot",
                "action": action,
                "slot": slot,
                "filename": filename,
                "t0": t0,
                "t1": t1,
                "status": status,
            }
        )
    gtt_after = gtt_used_bytes() if gtt_trace else None
    rec: dict = {
        "method": "POST",
        "path": path,
        "body": body,
        "status": status,
        "response": resp,
        "wall_ms": round(wall_ms, 3) if wall_ms is not None else None,
    }
    if err is not None:
        rec["exception"] = err
    if gtt_trace:
        rec["gtt_before_bytes"] = gtt_before
        rec["gtt_after_bytes"] = gtt_after
    return rec


def _generation_digest_fields(body: dict, chat: bool) -> dict:
    """Digest/content-length fields available from one generation response."""
    if not isinstance(body, dict):
        return {}
    if chat:
        choices = body.get("choices")
        msg: dict = {}
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            m = choices[0].get("message")
            if isinstance(m, dict):
                msg = m
        content = msg.get("content") or ""
        if not isinstance(content, str):
            content = json.dumps(content)
        return {
            "content_sha256": _digest_text(content),
            "content_len": len(content),
            "message_sha256": _digest_json(msg),
        }
    content = body.get("content", "")
    if not isinstance(content, str):
        content = json.dumps(content)
    out: dict = {
        "content_sha256": _digest_text(content),
        "content_len": len(content),
    }
    tokens = body.get("tokens")
    if isinstance(tokens, list):
        out["tokens_sha256"] = _digest_json(tokens)
        out["tokens_n"] = len(tokens)
    return out


def _server_payload(
    args,
    chat: bool,
    prompt_text: str,
    cache_prompt: bool | None = None,
    id_slot: int | None = None,
) -> dict:
    """The deterministic greedy request payload used by measured reps and replays."""
    cp = args.cache_prompt if cache_prompt is None else cache_prompt
    if chat:
        image_url = getattr(args, "_image_url", None)
        audio_data = getattr(args, "_audio_data", None)
        content: object = prompt_text
        if image_url or audio_data:
            parts: list[dict] = [{"type": "text", "text": prompt_text}]
            if image_url:
                parts.append({"type": "image_url", "image_url": {"url": image_url}})
            if audio_data:
                parts.append(
                    {"type": "input_audio", "input_audio": {"data": audio_data, "format": "wav"}}
                )
            content = parts
        payload = {
            "messages": [{"role": "user", "content": content}],
            "max_tokens": args.tg,
            "temperature": 0,
            "top_k": 1,
            "seed": 1,
            "cache_prompt": cp,
            "ignore_eos": args.ignore_eos,
        }
    else:
        payload = {
            "prompt": prompt_text,
            "n_predict": args.tg,
            "temperature": 0,
            "top_k": 1,
            "seed": 1,
            "cache_prompt": cp,
            "ignore_eos": args.ignore_eos,
        }
    if id_slot is not None:
        payload["id_slot"] = id_slot
    return payload


def _server_gen_record(
    base_url: str, chat: bool, payload: dict, gtt_trace: bool
) -> tuple[dict, dict]:
    endpoint = "/v1/chat/completions" if chat else "/completion"
    gtt_before = gtt_used_bytes() if gtt_trace else None
    err = None
    try:
        status, body, wall_ms = http_json("POST", base_url + endpoint, payload, timeout=7200)
    except Exception as e:
        status, body, wall_ms, err = None, {}, None, repr(e)
    gtt_after = gtt_used_bytes() if gtt_trace else None
    req_json = json.dumps(payload, sort_keys=True)
    req_rec: dict = {
        "method": "POST",
        "endpoint": endpoint,
        "id_slot": payload.get("id_slot"),
        "cache_prompt": payload.get("cache_prompt"),
        "request_sha256": _digest_json(payload),
        "request_chars": len(req_json),
    }
    if len(req_json) <= 65536:
        req_rec["request"] = payload
    else:
        req_rec["request_omitted"] = "payload >64 KiB; see request_sha256 and server log"
    rec: dict = {
        "request": req_rec,
        "status": status,
        "wall_ms": round(wall_ms, 3) if wall_ms is not None else None,
    }
    if err is not None:
        rec["exception"] = err
    if status == 200 and isinstance(body, dict):
        timings = body.get("timings") if isinstance(body.get("timings"), dict) else {}
        if chat:
            choices = body.get("choices")
            msg: dict = {}
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                m = choices[0].get("message")
                if isinstance(m, dict):
                    msg = m
            content = msg.get("content") or ""
            if not isinstance(content, str):
                content = json.dumps(content)
            rec["response"] = {
                "content": content,
                "content_sha256": _digest_text(content),
                "message": msg,
                "message_sha256": _digest_json(msg),
                "timings": timings,
            }
        else:
            content = body.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content)
            resp: dict = {
                "content": content,
                "content_sha256": _digest_text(content),
                "timings": timings,
            }
            tokens = body.get("tokens")
            if isinstance(tokens, list):
                resp["tokens"] = tokens
                resp["tokens_n"] = len(tokens)
                resp["tokens_sha256"] = _digest_json(tokens)
            else:
                resp["tokens"] = None
            rec["response"] = resp
    else:
        rec["response"] = body
    for key in (
        "prompt_n",
        "prompt_ms",
        "predicted_n",
        "predicted_ms",
        "cache_n",
        "draft_n",
        "draft_n_accepted",
    ):
        t = rec.get("response", {}).get("timings", {}) if status == 200 else {}
        if key in t:
            rec[key] = t[key]
    if gtt_trace:
        rec["gtt_before_bytes"] = gtt_before
        rec["gtt_after_bytes"] = gtt_after
    return req_rec, rec


def _file_sha256_limited(path: str, limit: int = 64 * 1024 * 1024) -> str | None:
    size = os.path.getsize(path)
    if size > limit:
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _rec_response(rec: dict) -> dict:
    resp = rec.get("response")
    return resp if isinstance(resp, dict) else rec


def _rec_value(rec: dict, key: str):
    if key in rec and rec[key] is not None:
        return rec[key]
    resp = _rec_response(rec)
    timings = resp.get("timings") if isinstance(resp.get("timings"), dict) else rec.get("timings")
    if isinstance(timings, dict) and key in timings:
        return timings[key]
    return resp.get(key)


def _compare_rollout(check, phase: str, live: dict, other: dict, shared: bool = False) -> None:
    lr = _rec_response(live)
    orr = _rec_response(other)
    if not isinstance(lr, dict) or not isinstance(orr, dict):
        return
    for key in ("content_sha256", "tokens_sha256", "message_sha256"):
        if key in lr or key in orr:
            check(phase, key, lr.get(key) == orr.get(key), f"{lr.get(key)} != {orr.get(key)}")
    for key in ("predicted_n", "draft_n", "draft_n_accepted"):
        lv = _rec_value(live, key)
        ov = _rec_value(other, key)
        check(phase, key, lv == ov, f"{lv} != {ov}")
    lp = _rec_value(live, "prompt_n")
    lc = _rec_value(live, "cache_n")
    op = _rec_value(other, "prompt_n")
    oc = _rec_value(other, "cache_n")
    if all(isinstance(v, int) for v in (lp, lc, op, oc)):
        check(
            phase,
            "prompt_plus_cache_n",
            lp + lc == op + oc,
            f"live={lp}+{lc} replay={op}+{oc}",
        )
    if shared and isinstance(lp, int) and isinstance(op, int):
        check(phase, "prompt_n", lp == op, f"{lp} != {op}")
        check(phase, "cache_n", lc == oc, f"{lc} != {oc}")


def _slot_bad_file_tests(
    base_url: str,
    slot_id: int,
    name: str,
    slot_dir: str,
    src_path: str | None,
    gtt_trace: bool,
    check,
) -> tuple[list[dict], bool]:
    """Missing/truncated/wrong-header slot restores must fail cleanly."""
    bad_tests: list[dict] = []

    def health_ok() -> bool:
        status, _, _ = http_json("GET", base_url + "/health", timeout=30)
        return status == 200

    def rejected(rec: dict) -> bool:
        resp = rec.get("response")
        return rec.get("status") != 200 or (isinstance(resp, dict) and "error" in resp)

    missing_name = f"{name}-missing.bin"
    missing_path = os.path.join(slot_dir, missing_name)
    with contextlib.suppress(FileNotFoundError):
        os.unlink(missing_path)
    rec = _slot_action(base_url, slot_id, "restore", missing_name, gtt_trace)
    healthy = health_ok()
    check("bad_missing", "rejected", rejected(rec), rec.get("status"))
    check("bad_missing", "server_healthy", healthy)
    bad_tests.append(
        {
            "kind": "missing",
            "filename": missing_name,
            "restore": rec,
            "rejected": rejected(rec),
            "server_healthy_after": healthy,
        }
    )

    saved_size = os.path.getsize(src_path) if src_path else 0
    hdr_prefix = b""
    if src_path:
        with open(src_path, "rb") as fh:
            hdr_prefix = fh.read(12)
    trunc_name = f"{name}-truncated.bin"
    trunc_path = os.path.join(slot_dir, trunc_name)
    if saved_size:
        cut = min(saved_size, 16)
        if cut >= saved_size:
            cut = max(1, saved_size // 2)
        with open(src_path, "rb") as fh:
            trunc_bytes = fh.read(cut)
        Path(trunc_path).write_bytes(trunc_bytes)
    else:
        Path(trunc_path).write_bytes(b"GGUF")
    rec = _slot_action(base_url, slot_id, "restore", trunc_name, gtt_trace)
    healthy = health_ok()
    check("bad_truncated", "rejected", rejected(rec), rec.get("status"))
    check("bad_truncated", "server_healthy", healthy)
    bad_tests.append(
        {
            "kind": "truncated",
            "filename": trunc_name,
            "source_file": src_path,
            "written_bytes": os.path.getsize(trunc_path),
            "restore": rec,
            "rejected": rejected(rec),
            "server_healthy_after": healthy,
        }
    )

    wrong_name = f"{name}-wrong-config.bin"
    wrong_path = os.path.join(slot_dir, wrong_name)
    hdr = bytearray(hdr_prefix) if hdr_prefix else bytearray(12)
    if len(hdr) >= 8:
        hdr[4:8] = (0xDEADBEEF).to_bytes(4, "little")  # header version mismatch
    else:
        hdr = bytearray(b"\xde\xad\xbe\xef" * 3)
    Path(wrong_path).write_bytes(bytes(hdr))
    rec = _slot_action(base_url, slot_id, "restore", wrong_name, gtt_trace)
    healthy = health_ok()
    check("bad_wrong_config", "rejected", rejected(rec), rec.get("status"))
    check("bad_wrong_config", "server_healthy", healthy)
    bad_tests.append(
        {
            "kind": "wrong_config",
            "filename": wrong_name,
            "source_file": src_path,
            "mutation": "header version bytes 4..8 set to 0xDEADBEEF",
            "written_bytes": len(hdr),
            "restore": rec,
            "rejected": rejected(rec),
            "server_healthy_after": healthy,
        }
    )

    final_healthy = health_ok()
    check("final", "server_healthy_after_bad", final_healthy)
    return bad_tests, final_healthy


def _gtt_growth(cycles: list[dict], gtt_trace: bool) -> tuple[int | None, bool]:
    if not gtt_trace or not cycles:
        return None, False
    vals = []
    for cyc in cycles:
        for key in ("save", "erase", "restore", "replay"):
            rec_ = cyc.get(key, {})
            for k in ("gtt_before_bytes", "gtt_after_bytes"):
                if isinstance(rec_.get(k), int):
                    vals.append(rec_[k])
    if not vals:
        return None, False
    growth = max(vals) - min(vals)
    return growth, growth > 100 * 1024 * 1024


def run_deep_slot_cycle(
    args,
    base_url: str,
    shape: str,
    log_path: str,
    jsonl_path: str,
    prompt_text: str,
    chat: bool,
    slot_dir: str,
    gtt_trace: bool,
    deep: dict,
) -> dict:
    """Deep/post-measured slot cycle: no pre-erase, seed or second prompt fill.

    After the measured request reps populated slot 0, save that state, erase,
    restore and replay the SAME measured request once with cache_prompt=true
    and id_slot=0. Digest/counters/total prompt tokens must match the measured
    row, replay cache_n must be > 0, and replay prompt_ms must be < 50% of the
    best measured prompt_ms (no full refill); the exact cache_n fraction is
    recorded as a diagnostic because restored SWA checkpoints may reuse less
    than total-1 tokens while still avoiding a refill.
    """
    name = args.slot_cycle
    slot_id = 0
    checks: list[dict] = []
    failures: list[str] = []
    diagnostics: list[dict] = []

    def check(phase: str, label: str, ok: bool, detail: object = None) -> None:
        item: dict = {"phase": phase, "check": label, "ok": bool(ok)}
        if detail is not None:
            item["detail"] = detail
        checks.append(item)
        if not ok:
            failures.append(f"{phase}:{label}" + (f" ({detail})" if detail is not None else ""))

    measured = deep["measured"]
    measured_prompt_ms = deep.get("measured_prompt_ms")
    replay_payload = deep["payload"]
    phase = "deep_cycle"
    filename = f"{name}-deep.bin"
    filepath = os.path.join(slot_dir, filename)
    with contextlib.suppress(FileNotFoundError):
        os.unlink(filepath)
    save = _slot_action(base_url, slot_id, "save", filename, gtt_trace)
    file_bytes = os.path.getsize(filepath) if os.path.exists(filepath) else None
    file_sha = _file_sha256_limited(filepath) if file_bytes else None
    save_resp = save.get("response", {})
    check(phase, "save_status_200", save.get("status") == 200, save.get("status"))
    check(phase, "save_written_present", isinstance(save_resp.get("n_written"), int), save_resp)
    check(phase, "save_file_present", bool(file_bytes), file_bytes)
    check(
        phase,
        "save_n_written_eq_file_bytes",
        save_resp.get("n_written") == file_bytes,
        f"n_written={save_resp.get('n_written')} file={file_bytes}",
    )

    erase = _slot_action(base_url, slot_id, "erase", None, gtt_trace)
    erase_resp = erase.get("response", {})
    check(phase, "erase_status_200", erase.get("status") == 200, erase.get("status"))
    check(
        phase,
        "erase_n_erased_eq_saved",
        erase_resp.get("n_erased") == save_resp.get("n_saved"),
        f"n_erased={erase_resp.get('n_erased')} n_saved={save_resp.get('n_saved')}",
    )

    restore = _slot_action(base_url, slot_id, "restore", filename, gtt_trace)
    restore_resp = restore.get("response", {})
    check(phase, "restore_status_200", restore.get("status") == 200, restore.get("status"))
    check(
        phase,
        "restore_n_read_eq_file_bytes",
        restore_resp.get("n_read") == file_bytes,
        f"n_read={restore_resp.get('n_read')} file={file_bytes}",
    )
    check(
        phase,
        "restore_n_restored_eq_saved",
        restore_resp.get("n_restored") == save_resp.get("n_saved"),
        f"n_restored={restore_resp.get('n_restored')} n_saved={save_resp.get('n_saved')}",
    )

    replay_req, replay = _server_gen_record(base_url, chat, replay_payload, gtt_trace)
    check(phase, "replay_status_200", replay.get("status") == 200, replay.get("status"))
    _compare_rollout(check, f"{phase}/vs_measured", measured, replay)

    measured_pn = _rec_value(measured, "prompt_n")
    measured_cn = _rec_value(measured, "cache_n")
    replay_pn = _rec_value(replay, "prompt_n")
    replay_cn = _rec_value(replay, "cache_n")
    replay_prompt_ms = _rec_value(replay, "prompt_ms")
    if all(isinstance(v, int) for v in (measured_pn, measured_cn, replay_pn, replay_cn)):
        measured_total = measured_pn + measured_cn
        replay_total = replay_pn + replay_cn
        check(
            phase,
            "prompt_plus_cache_n_matches_measured",
            measured_total == replay_total,
            f"measured={measured_pn}+{measured_cn} replay={replay_pn}+{replay_cn}",
        )
        check(phase, "replay_cache_n_nonzero", replay_cn > 0, replay_cn)
        expected_min_cache = max(1, measured_total - 1)
        cache_fraction = replay_cn / measured_total if measured_total else None
        diag = {
            "measured_prompt_n": measured_pn,
            "measured_cache_n": measured_cn,
            "measured_prompt_total": measured_total,
            "replay_prompt_n": replay_pn,
            "replay_cache_n": replay_cn,
            "expected_min_cache_n": expected_min_cache,
            "cache_n_ge_total_minus_one": replay_cn >= expected_min_cache,
            "cache_n_fraction": cache_fraction,
        }
        diagnostics.append(diag)
    else:
        check(
            phase,
            "measured_and_replay_prompt_timings",
            False,
            f"measured={measured_pn},{measured_cn} replay={replay_pn},{replay_cn}",
        )
    if (
        isinstance(measured_prompt_ms, (int, float))
        and measured_prompt_ms > 0
        and isinstance(replay_prompt_ms, (int, float))
    ):
        ratio = replay_prompt_ms / measured_prompt_ms
        check(
            phase,
            "replay_prompt_ms_lt_half_measured",
            ratio < 0.5,
            f"replay={replay_prompt_ms} measured_max={measured_prompt_ms} ratio={ratio:.4f}",
        )
    else:
        ratio = None
        check(
            phase,
            "replay_prompt_ms_lt_half_measured",
            False,
            f"replay_prompt_ms={replay_prompt_ms} measured_prompt_ms={measured_prompt_ms}",
        )
    if diagnostics:
        diagnostics[0].update(
            {
                "measured_prompt_ms_max": measured_prompt_ms,
                "replay_prompt_ms": replay_prompt_ms,
                "replay_prompt_ms_ratio": ratio,
                "no_full_refill_prompt_ms_lt_half": bool(
                    isinstance(ratio, (int, float)) and ratio < 0.5
                ),
            }
        )
    cycles = [
        {
            "cycle": 1,
            "mode": "deep_after_measured",
            "filename": filename,
            "filepath": filepath,
            "file_bytes": file_bytes,
            "file_sha256": file_sha,
            "save": save,
            "erase": erase,
            "restore": restore,
            "replay": replay,
            "replay_request": replay_req,
            "diagnostics": diagnostics,
        }
    ]

    src_path = filepath if os.path.exists(filepath) else None
    bad_tests, final_healthy = _slot_bad_file_tests(
        base_url, slot_id, name, slot_dir, src_path, gtt_trace, check
    )
    gtt_growth, gtt_finding = _gtt_growth(cycles, gtt_trace)
    findings: list[str] = []
    if gtt_finding and gtt_growth is not None:
        findings.append(f"GTT grew {gtt_growth} bytes (>100 MiB) across slot cycle")
    if diagnostics and not diagnostics[0].get("cache_n_ge_total_minus_one"):
        findings.append(
            "partial restored cache reuse: replay cache_n="
            f"{diagnostics[0]['replay_cache_n']} < expected {diagnostics[0]['expected_min_cache_n']} "
            "(diagnostic; hard gate is cache_n>0 + total match + prompt_ms ratio)"
        )
    return {
        "tag": args.tag,
        "shape": shape,
        "name": name,
        "mode": "deep_after_measured",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "log": log_path,
        "jsonl": jsonl_path,
        "slot_dir": slot_dir,
        "slot_id": slot_id,
        "chat": chat,
        "tg": args.tg,
        "ctx": args.ctx,
        "slot_endpoint": {
            "save": "POST /slots/0?action=save body={'filename': NAME}",
            "restore": "POST /slots/0?action=restore body={'filename': NAME}",
            "erase": "POST /slots/0?action=erase body={}",
        },
        "pre_erase": None,
        "seed_request": None,
        "seed": None,
        "continuation": None,
        "live_control": None,
        "live_control_request": None,
        "measured_jsonl_row": measured,
        "measured_prompt_ms_max": measured_prompt_ms,
        "replay_request": replay_req,
        "cycles": cycles,
        "bad_slot_tests": bad_tests,
        "server_healthy_after_bad": final_healthy,
        "gtt_enabled": gtt_trace,
        "gtt_run": None,
        "gtt_growth_bytes": gtt_growth,
        "gtt_growth_over_100mib": gtt_finding,
        "diagnostics": diagnostics,
        "findings": findings,
        "validation": {"ok": not failures, "failures": failures, "checks": checks},
    }


def run_slot_cycle(
    args,
    base_url: str,
    shape: str,
    log_path: str,
    jsonl_path: str,
    prompts: list[str],
    chat: bool,
    slot_dir: str,
    gtt_trace: bool,
    deep: dict | None = None,
) -> dict:
    """Save/erase/restore replay protocol against /slots/{id}?action=... .

    Matches d830ee1d3 server-context: POST /slots/0?action=save|restore|erase;
    save/restore body {"filename": "..."}; erase ignores the body and clears
    the slot prompt cache. Shallow mode pins greedy continuation requests to
    id_slot 0 with cache_prompt=true and runs two save/erase/restore cycles
    after a live continuation control. Deep mode (`deep` provided, used by
    --depth-prompt --slot-cycle) instead saves the already-populated slot 0
    after the measured reps, erases, restores and replays the SAME measured
    request once (no pre_erase/seed/second prompt fill). Missing/truncated/
    wrong-header slot files must be rejected cleanly in both modes.
    """
    if deep is not None:
        return run_deep_slot_cycle(
            args,
            base_url,
            shape,
            log_path,
            jsonl_path,
            prompts[0] if prompts else "",
            chat,
            slot_dir,
            gtt_trace,
            deep,
        )
    name = args.slot_cycle
    slot_id = 0
    tg = args.tg
    checks: list[dict] = []
    failures: list[str] = []

    def check(phase: str, label: str, ok: bool, detail: object = None) -> None:
        item: dict = {"phase": phase, "check": label, "ok": bool(ok)}
        if detail is not None:
            item["detail"] = detail
        checks.append(item)
        if not ok:
            failures.append(f"{phase}:{label}" + (f" ({detail})" if detail is not None else ""))

    p0 = prompts[0] if prompts else ""
    p1 = prompts[1] if len(prompts) > 1 else "Continue."
    if not p0.strip():
        p0 = "Respond with a short deterministic sentence."

    gen_params = {
        "temperature": 0,
        "top_k": 1,
        "seed": 1,
        "cache_prompt": True,
        "ignore_eos": bool(args.ignore_eos),
        "id_slot": slot_id,
    }
    if chat:
        gen_params["max_tokens"] = tg
    else:
        gen_params["n_predict"] = tg
        gen_params["return_tokens"] = True

    def make_payload(prompt_text: str | None = None, messages: list | None = None):
        payload = dict(gen_params)
        if chat:
            payload["messages"] = messages
        else:
            payload["prompt"] = prompt_text
        return payload

    def compare_rollout(phase: str, live: dict, other: dict, shared: bool = False) -> None:
        _compare_rollout(check, phase, live, other, shared)

    pre_erase = _slot_action(base_url, slot_id, "erase", None, gtt_trace)
    check(
        "pre_erase",
        "status_200",
        pre_erase.get("status") == 200,
        pre_erase.get("status"),
    )
    seed_payload = make_payload(prompt_text=p0, messages=[{"role": "user", "content": p0}])
    seed_req, seed = _server_gen_record(base_url, chat, seed_payload, gtt_trace)
    check("seed", "status_200", seed.get("status") == 200, seed.get("status"))
    if isinstance(seed.get("cache_n"), int):
        check("seed", "cache_n_zero_after_erase", seed["cache_n"] == 0, seed["cache_n"])
    seed_content = ""
    if seed.get("status") == 200 and isinstance(seed.get("response"), dict):
        seed_content = seed["response"].get("content", "")
    assistant_msg: dict = {"role": "assistant", "content": seed_content}
    if chat:
        smsg = (
            seed.get("response", {}).get("message")
            if isinstance(seed.get("response"), dict)
            else None
        )
        if isinstance(smsg, dict) and smsg.get("reasoning_content"):
            assistant_msg["reasoning_content"] = smsg["reasoning_content"]
        continuation_messages = [
            {"role": "user", "content": p0},
            assistant_msg,
            {"role": "user", "content": p1},
        ]
        live_payload = make_payload(messages=continuation_messages)
    else:
        continuation_prompt = f"{p0}{seed_content}\n{p1}"
        live_payload = make_payload(prompt_text=continuation_prompt)
    live_req, live = _server_gen_record(base_url, chat, live_payload, gtt_trace)
    check("live_control", "status_200", live.get("status") == 200, live.get("status"))

    cycles: list[dict] = []
    saved_paths: list[str] = []
    prev_replay: dict | None = None
    for cycle in (1, 2):
        phase = f"cycle{cycle}"
        filename = f"{name}-cycle{cycle}.bin"
        filepath = os.path.join(slot_dir, filename)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(filepath)
        save = _slot_action(base_url, slot_id, "save", filename, gtt_trace)
        file_bytes = os.path.getsize(filepath) if os.path.exists(filepath) else None
        file_sha = _file_sha256_limited(filepath) if file_bytes else None
        save_resp = save.get("response", {})
        check(phase, "save_status_200", save.get("status") == 200, save.get("status"))
        check(phase, "save_written_present", isinstance(save_resp.get("n_written"), int), save_resp)
        check(phase, "save_file_present", bool(file_bytes), file_bytes)
        check(
            phase,
            "save_n_written_eq_file_bytes",
            save_resp.get("n_written") == file_bytes,
            f"n_written={save_resp.get('n_written')} file={file_bytes}",
        )
        if filepath not in saved_paths:
            saved_paths.append(filepath)

        erase = _slot_action(base_url, slot_id, "erase", None, gtt_trace)
        erase_resp = erase.get("response", {})
        check(phase, "erase_status_200", erase.get("status") == 200, erase.get("status"))
        check(
            phase,
            "erase_n_erased_eq_saved",
            erase_resp.get("n_erased") == save_resp.get("n_saved"),
            f"n_erased={erase_resp.get('n_erased')} n_saved={save_resp.get('n_saved')}",
        )

        restore = _slot_action(base_url, slot_id, "restore", filename, gtt_trace)
        restore_resp = restore.get("response", {})
        check(phase, "restore_status_200", restore.get("status") == 200, restore.get("status"))
        check(
            phase,
            "restore_n_read_eq_file_bytes",
            restore_resp.get("n_read") == file_bytes,
            f"n_read={restore_resp.get('n_read')} file={file_bytes}",
        )
        check(
            phase,
            "restore_n_restored_eq_saved",
            restore_resp.get("n_restored") == save_resp.get("n_saved"),
            f"n_restored={restore_resp.get('n_restored')} n_saved={save_resp.get('n_saved')}",
        )

        replay_req, replay = _server_gen_record(base_url, chat, live_payload, gtt_trace)
        check(phase, "replay_status_200", replay.get("status") == 200, replay.get("status"))
        live_cache = live.get("cache_n", live.get("response", {}).get("timings", {}).get("cache_n"))
        replay_cache = replay.get(
            "cache_n", replay.get("response", {}).get("timings", {}).get("cache_n")
        )
        if isinstance(replay_cache, int):
            check(
                phase,
                "restored_cache_n_nonzero",
                replay_cache > 0,
                replay_cache,
            )
            if isinstance(live_cache, int):
                check(
                    phase,
                    "restored_cache_ge_live_cache",
                    replay_cache >= live_cache,
                    f"replay={replay_cache} live={live_cache}",
                )
        compare_rollout(f"{phase}/vs_live", live, replay)
        if prev_replay is not None:
            compare_rollout(f"{phase}/vs_prev_replay", prev_replay, replay, shared=True)
        prev_replay = replay
        cycles.append(
            {
                "cycle": cycle,
                "filename": filename,
                "filepath": filepath,
                "file_bytes": file_bytes,
                "file_sha256": file_sha,
                "save": save,
                "erase": erase,
                "restore": restore,
                "replay": replay,
                "replay_request": replay_req,
            }
        )

    src_path = saved_paths[-1] if saved_paths and os.path.exists(saved_paths[-1]) else None
    bad_tests, final_healthy = _slot_bad_file_tests(
        base_url, slot_id, name, slot_dir, src_path, gtt_trace, check
    )
    gtt_growth, gtt_finding = _gtt_growth(cycles, gtt_trace)

    cont_msgs_json = json.dumps(continuation_messages) if chat else ""
    cont_msgs_omitted = bool(chat and len(cont_msgs_json) > 65536)
    result = {
        "tag": args.tag,
        "shape": shape,
        "name": name,
        "mode": "shallow_seed_live_two_cycles",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "log": log_path,
        "jsonl": jsonl_path,
        "slot_dir": slot_dir,
        "slot_id": slot_id,
        "chat": chat,
        "tg": tg,
        "ctx": args.ctx,
        "slot_endpoint": {
            "save": "POST /slots/0?action=save body={'filename': NAME}",
            "restore": "POST /slots/0?action=restore body={'filename': NAME}",
            "erase": "POST /slots/0?action=erase body={}",
        },
        "pre_erase": pre_erase,
        "seed_request": seed_req,
        "seed": seed,
        "continuation": {
            "prompts_file_index": [0, 1],
            "chat_messages": (continuation_messages if chat and not cont_msgs_omitted else None),
            "chat_messages_omitted": cont_msgs_omitted,
            "chat_messages_sha256": (_digest_text(cont_msgs_json) if cont_msgs_omitted else None),
            "raw_prefix_chars": len(p0),
            "raw_continuation_sha256": (
                _digest_text(live_payload.get("prompt", "")) if not chat else None
            ),
        },
        "live_control": live,
        "live_control_request": live_req,
        "cycles": cycles,
        "bad_slot_tests": bad_tests,
        "server_healthy_after_bad": final_healthy,
        "gtt_enabled": gtt_trace,
        "gtt_run": None,
        "gtt_growth_bytes": gtt_growth,
        "gtt_growth_over_100mib": gtt_finding,
        "findings": (
            [f"GTT grew {gtt_growth} bytes (>100 MiB) across slot cycles"]
            if gtt_finding and gtt_growth is not None
            else []
        ),
        "validation": {
            "ok": not failures,
            "failures": failures,
            "checks": checks,
        },
    }
    return result


def cmd_server(args) -> None:
    """Multi-stream llama-server harness (CHECKLIST §6/§7): np slots, one shape.

    Starts one private llama-server on a free loopback port under the same guard,
    runtime and package one-owner rule as every other command. Each rep sends
    `--np` concurrent POST /completion requests (barrier-synchronized), each with
    a prompt of roughly `--pp` tokens (distinct streams get distinct rotated text
    of the same character length; `--prefix shared` gives every stream identical
    text) and `n_predict = --tg`, `temperature 0`, `top_k 1`, `seed 1`,
    `cache_prompt = --cache-prompt`, `ignore_eos = --ignore-eos`.
    Optional `--draft-model`, `--spec-type`, `--spec-draft-n-max` and `--mmproj`
    forward the corresponding llama-server flags for speculative decoding or
    multimodal load accounting. Draft acceptance (`draft_n`,
    `draft_n_accepted`) is recorded from response timings when present.
    `--prompts-file` reads a JSON array of prompt strings cycled across streams
    instead of the synthetic `SERVER_WORDS` text; `--chat` sends each prompt as
    a user message to `/v1/chat/completions` with `--jinja` (and optional
    `--chat-template-file`) so draft acceptance is measured through the real
    chat template. Defaults keep the legacy synthetic raw `/completion` path.

    Per request we record the response `timings` (prompt_n, prompt_ms,
    prompt_per_second, predicted_n, predicted_ms, predicted_per_second, cache_n)
    and the client wall time into `server-<shape>-<stamp>.jsonl` in the run dir.

    Profiling extensions (all optional; existing server output unchanged):
      --spec-profile  parse lv4 `common_speculative_print_stats`, per-request
                      draft acceptance and probe `DFLASH_PROFILE key=value`
                      lines into `spec-profile-<shape>-<stamp>.json` (absent
                      probe lines recorded as `probe: absent`; final `srv_*`/
                      `spec_*` schema adds per-request reconciled stages).
      --spec-rounds   set LLAMA_TRACE=1 and include per-round accepted/window
                      trace in spec-profile + spec-rounds-<shape>-<stamp>.jsonl
                      (implies --spec-profile).
      --phase-timeline set LLAMA_SERVER_PHASE_TIMELINE=1 and include PHASE_TRACE
                      phase durations/events in spec-profile +
                      phase-timeline-<shape>-<stamp>.jsonl (implies --spec-profile).
      --slot-dir DIR / --slot-cycle NAME
                      create DIR and forward `--slot-save-path` (default
                      `<run>/slots`, never a shared cache); drive POST
                      `/slots/0?action=save|erase|restore` with `{"filename": ...}`
                      body. Shallow mode runs two cycles after a seed/live
                      continuation control; with `--depth-prompt` it instead
                      saves the populated slot after the measured reps, erases,
                      restores, and replays the SAME measured request once
                      (`cache_prompt=true`, `id_slot=0`, `--np 1`) with no
                      second fill. Both reject missing/truncated/wrong-config
                      restore files, write `slot-<NAME>.json`, and exit nonzero
                      on validation failure.
      --depth-prompt N / --prompt-source FILE
                      size a deterministic prompt via `/v1/chat/completions/input_tokens`
                      (with --chat) or `/tokenize` after health; require the
                      actual input tokens (`prompt_n + cache_n`) in a declared
                      near-target band and `input + tg + margin <= ctx`, write
                      `depth-prompt-*.json`.
      --trace         wrap the private server in `rocprofv3 --kernel-trace` in
                      the container, refuse estimated prompt+tg >16384 tokens
                      unless `--allow-deep-trace`, stop gracefully so the trace
                      flushes, write `server-trace-<shape>*.csv` + `.txt` from
                      `tools/server_profile.py` (inventory/marker windows; no
                      invented target/draft attribution).

    Per rep (wall = client wall for the concurrent round):
      aggregate wall t/s = sum(predicted_n) / wall (includes prompt wait)
      aggregate prompt t/s = sum(prompt_n) / wall
      per-stream latency  = client request wall: mean and max

    summary.tsv row:
      kind  = "server"
      shape = np<N>-kvu<0|1>-cr<CACHE_REUSE>-<prefix>-ctx<N>-pp<N>-tg<N>
      value = mean over reps of aggregate wall t/s
      sd    = sample stdev over reps of aggregate wall t/s (round spread);
              0.00 with one rep
      note  = aggregate prompt t/s, weighted decode_tps/prefill_tps and
              draft_acceptance (phase timings), flags, env and server log path

    Not for: TTFT (add a streaming endpoint if that is the question) or quality;
    it measures serving throughput, not numerics.
    """
    global _SLOT_EVENT_HOOK
    if args.np < 1:
        die("--np must be >= 1")
    if args.reps < 1:
        die("--reps must be >= 1")
    if args.depth_prompt is not None and args.prompts_file:
        die("--depth-prompt and --prompts-file are mutually exclusive")
    if args.prompt_source and args.depth_prompt is None:
        die("--prompt-source requires --depth-prompt")
    if args.chat and not args.prompts_file and args.depth_prompt is None:
        die("--chat requires --prompts-file (use --prompts-file real-prompts.json)")
    image_path = getattr(args, "image", None)
    image_url = None
    if image_path:
        if not args.chat:
            die("--image requires --chat")
        if not os.path.exists(image_path):
            die(f"--image {image_path} does not exist")
        import base64
        import mimetypes

        mime = mimetypes.guess_type(image_path)[0] or "image/png"
        image_url = f"data:{mime};base64," + base64.b64encode(Path(image_path).read_bytes()).decode(
            "ascii"
        )
    args._image_url = image_url
    audio_path = getattr(args, "audio", None)
    audio_data = None
    if audio_path:
        if not args.chat:
            die("--audio requires --chat")
        if not os.path.exists(audio_path):
            die(f"--audio {audio_path} does not exist")
        import base64

        audio_data = base64.b64encode(Path(audio_path).read_bytes()).decode("ascii")
    args._audio_data = audio_data
    dram = getattr(args, "dram", None)
    dram_idle = float(getattr(args, "dram_idle", 2.0))
    dram_interval = float(getattr(args, "dram_interval", 0.02))
    dc = _dram_tools() if dram else None
    if dram and (dram_idle < 0 or dram_interval <= 0):
        die("--dram-idle must be >= 0 and --dram-interval > 0")
    if args.depth_prompt is not None:
        if args.depth_prompt <= 0:
            die("--depth-prompt must be > 0")
        if args.depth_prompt + args.tg + SERVER_CTX_MARGIN > args.ctx:
            die(
                f"--depth-prompt {args.depth_prompt} + --tg {args.tg} + margin "
                f"{SERVER_CTX_MARGIN} exceeds --ctx {args.ctx}"
            )
    if args.slot_cycle:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", args.slot_cycle):
            die("--slot-cycle NAME must match [A-Za-z0-9._-]+ (used in filenames)")
        if args.tg < 1:
            die("--slot-cycle requires --tg >= 1")
        if args.depth_prompt is not None and args.np != 1:
            die("--slot-cycle with --depth-prompt requires --np 1 (replays slot 0)")
        if args.depth_prompt is not None and args.cache_prompt:
            die(
                "--cache-prompt is not supported with --depth-prompt --slot-cycle "
                "(replay must measure the full-fill prompt before the slot restore)"
            )
    check_busy()
    d = run_dir(args.tag)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    pp_label = (
        "file"
        if args.prompts_file
        else (f"dp{args.depth_prompt}" if args.depth_prompt is not None else str(args.pp))
    )
    shape = (
        f"np{args.np}-kvu{int(args.kvu)}-cr{args.cache_reuse}-{args.prefix}"
        f"-ctx{args.ctx}-pp{pp_label}-tg{args.tg}"
        + ("-pf" if args.prompts_file else "")
        + ("-chat" if args.chat else "")
        + ("-img" if image_path else "")
        + ("-aud" if audio_path else "")
    )
    log_path = os.path.join(d, f"server-{shape}-{stamp}.log")
    jsonl_path = os.path.join(d, f"server-{shape}-{stamp}.jsonl")

    raw_prompts: list[str] | None = None
    if args.prompts_file:
        raw_prompts = json.loads(Path(args.prompts_file).read_text())
        if (
            not isinstance(raw_prompts, list)
            or not raw_prompts
            or not all(isinstance(p, str) and p.strip() for p in raw_prompts)
        ):
            die("--prompts-file must be a non-empty JSON array of non-empty strings")
    slot_dir_abs: str | None = None
    if args.slot_cycle or args.slot_dir:
        slot_dir_abs = os.path.abspath(args.slot_dir if args.slot_dir else os.path.join(d, "slots"))
        try:
            os.makedirs(slot_dir_abs, exist_ok=True)
        except OSError as e:
            die(f"cannot create --slot-dir {slot_dir_abs}: {e}")

    trace = bool(getattr(args, "trace", False))
    trace_pref: str | None = None
    trace_socket: str | None = None
    relay: UnixSocketRelay | None = None
    runtime = runtime_of(args)
    if trace:
        if args.host:
            die("--trace requires rocprofv3 in the container; --host is not supported")
        if args.reps != 1:
            die("--trace requires --reps 1 (deadline guard; traced throughput is not e2e evidence)")
        if args.tg > SERVER_TRACE_TG_MAX and not args.allow_deep_trace:
            die(
                f"--trace deadline guard: --tg <= {SERVER_TRACE_TG_MAX} for the traced arm "
                "(pass --allow-deep-trace only for a deliberate longer trace)"
            )
        if args.depth_prompt is not None:
            est_tokens = float(args.depth_prompt + args.tg)
        elif raw_prompts is not None:
            est_tokens = max(len(p) for p in raw_prompts) / SERVER_CPT + args.tg
        else:
            est_tokens = float(args.pp + args.tg)
        est_tokens += SERVER_TRACE_MARGIN
        if est_tokens > TRACE_MAX_DEPTH:
            if not args.allow_deep_trace:
                die(
                    f"refusing server trace: estimated prompt+tg ~{est_tokens:.0f} tokens "
                    f"> {TRACE_MAX_DEPTH}; --trace is shallow kernel attribution only "
                    "(a 64K trace hard-crashed this host on 2026-12-12; pass "
                    "--allow-deep-trace only after verifying the context fits)"
                )
            print(
                f"warning: --allow-deep-trace: estimated prompt+tg ~{est_tokens:.0f} "
                f"tokens > {TRACE_MAX_DEPTH}",
                file=sys.stderr,
            )
        runtime = RUNTIME_CONTAINER
        trace_pref = os.path.join(d, f"server-trace-{shape}")
        for f in os.listdir(d):
            if f.startswith(os.path.basename(trace_pref)) and f.endswith((".csv", ".txt")):
                os.remove(os.path.join(d, f))
        trace_socket = os.path.join(RUNS, f".i30-{os.getpid()}-{stamp}.sock")
        if len(os.fsencode(trace_socket)) > 100:
            die(f"trace unix socket path too long (>100 bytes): {trace_socket}")
        try:
            if os.path.lexists(trace_socket):
                os.unlink(trace_socket)
        except OSError as e:
            die(f"cannot remove stale trace socket {trace_socket}: {e}")
        try:
            relay = UnixSocketRelay(trace_socket)
        except OSError as e:
            die(f"cannot create trace TCP relay: {e}")

    if args.depth_prompt is None:
        if raw_prompts is not None:
            if args.prefix == "shared":
                prompts = [raw_prompts[0]] * args.np
            else:
                prompts = [raw_prompts[i % len(raw_prompts)] for i in range(args.np)]
        else:
            n_chars = max(64, int(args.pp * SERVER_CPT))
            prompts = [server_prompt(i, n_chars, args.prefix) for i in range(args.np)]
    else:
        prompts = [""] * args.np  # sized after health via /tokenize or input_tokens

    port = relay.port if relay is not None else free_port()
    base_url = f"http://127.0.0.1:{port}"
    extra_env = list(args.env or [])
    if getattr(args, "spec_rounds", False) and not any(
        e.startswith("LLAMA_TRACE=") for e in extra_env
    ):
        extra_env.append("LLAMA_TRACE=1")
    if getattr(args, "phase_timeline", False) and not any(
        e.startswith("LLAMA_SERVER_PHASE_TIMELINE=") for e in extra_env
    ):
        extra_env.append("LLAMA_SERVER_PHASE_TIMELINE=1")
    ctk, ctv = kv_types(args)
    argv = [
        args.bin,
        "-m",
        args.model,
        "-c",
        str(args.ctx),
        "-fa",
        "on",
        "-ngl",
        "999",
        "-t",
        "7",
        "-lm",
        "mmap",
        "-lzm",
        "on",
        "-ot",
        "per_layer_token_embd=CPU",
        "-ctk",
        ctk,
        "-ctv",
        ctv,
        "--device",
        args.dev,
        "-np",
        str(args.np),
    ]
    if args.kvu:
        argv.append("--kv-unified")
    if args.cache_reuse > 0:
        argv += ["--cache-reuse", str(args.cache_reuse)]
    if args.mmproj:
        argv += ["--mmproj", args.mmproj]
    if args.draft_model:
        argv += ["--spec-draft-model", args.draft_model]
    if args.spec_type:
        argv += ["--spec-type", args.spec_type]
    if args.spec_draft_n_max:
        argv += ["--spec-draft-n-max", str(args.spec_draft_n_max)]
    if getattr(args, "image_max_tokens", 0):
        argv += ["--image-max-tokens", str(args.image_max_tokens)]
    if getattr(args, "lv", None) is not None:
        argv += ["-lv", str(args.lv)]
    if args.chat:
        argv.append("--jinja")
    if getattr(args, "chat_template_file", None):
        argv += ["--chat-template-file", args.chat_template_file]
    if slot_dir_abs:
        argv += ["--slot-save-path", slot_dir_abs]
    if trace:
        argv += ["--host", trace_socket or "", "--port", str(port)]
    else:
        argv += ["--host", "127.0.0.1", "--port", str(port)]
    launch_argv = (
        ["rocprofv3", "--kernel-trace", "-f", "csv", "-o", trace_pref, "--", *argv]
        if trace
        else argv
    )

    sampler = ClockSampler()
    sampler.start()
    gtt = GttSampler() if getattr(args, "gtt_trace", False) else None
    if gtt is not None:
        gtt.start()
    proc: subprocess.Popen | None = None
    round_dec: list[float] = []
    round_prompt: list[float] = []
    round_lat: list[float] = []
    all_rows: list[dict] = []
    depth_meta: dict | None = None
    slot_result: dict | None = None
    dram_tl: DramTimeline | None = None
    dram_artifact: str | None = None
    dram_reps: list[dict] = []
    dram_slot_events: list[dict] = []
    idle_before: dict | None = None
    idle_after: dict | None = None
    try:
        if relay is not None:
            relay.start()
        os.makedirs(d, exist_ok=True)
        with open(log_path, "w") as logf:
            proc = subprocess.Popen(
                wrap_argv(launch_argv, runtime, extra_env),
                stdout=logf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        if not wait_health(proc, base_url, SERVER_HEALTH_TIMEOUT):
            rc = proc.poll()
            tail = Path(log_path).read_text(errors="ignore").splitlines()[-30:]
            print("--- server failed to become healthy; log tail:", file=sys.stderr)
            print("\n".join(tail), file=sys.stderr)
            die(f"llama-server health timeout/exit (rc={rc}), see {log_path}")
        if args.depth_prompt is not None:
            source_path = args.prompt_source or DEFAULT_PROMPT_SOURCE
            if not os.path.exists(source_path):
                die(f"--prompt-source {source_path} does not exist")
            depth_text, counted, depth_meta = size_depth_prompt(
                base_url, args.depth_prompt, source_path, args.chat
            )
            if counted + args.tg + SERVER_CTX_MARGIN > args.ctx:
                die(
                    f"sized depth prompt {counted} + tg {args.tg} + margin "
                    f"{SERVER_CTX_MARGIN} exceeds ctx {args.ctx}"
                )
            prompts = [depth_text] * args.np
            print(
                f"{args.tag} depth prompt target={args.depth_prompt} counted={counted} "
                f"chars={len(depth_text)} source={source_path}",
                flush=True,
            )
        if getattr(args, "hold_s", 0.0) > 0:
            time.sleep(args.hold_s)
        if dram:
            if dram_idle > 0:
                idle_before = dc.sample_idle(dram, dram_idle)
            dram_tl = DramTimeline(dram, interval=dram_interval)
            dram_tl.start()
            _SLOT_EVENT_HOOK = dram_slot_events.append

        def one(stream: int, barrier: threading.Barrier) -> dict:
            barrier.wait(timeout=120)
            t0 = time.perf_counter()
            t0_mono = time.monotonic()
            endpoint = "/v1/chat/completions" if args.chat else "/completion"
            payload = _server_payload(args, args.chat, prompts[stream])
            req = urllib.request.Request(
                base_url + endpoint,
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=7200) as r:
                body = json.loads(r.read())
            t1_mono = time.monotonic()
            wall = time.perf_counter() - t0
            t = body.get("timings") or {}
            row = {
                "stream": stream,
                "wall_s": round(wall, 4),
                "t0_mono": round(t0_mono, 6),
                "t1_mono": round(t1_mono, 6),
                "prompt_n": t.get("prompt_n"),
                "prompt_ms": t.get("prompt_ms"),
                "prompt_per_second": t.get("prompt_per_second"),
                "predicted_n": t.get("predicted_n"),
                "predicted_ms": t.get("predicted_ms"),
                "predicted_per_second": t.get("predicted_per_second"),
            }
            if "cache_n" in t:
                row["cache_n"] = t.get("cache_n")
            if "draft_n" in t:
                row["draft_n"] = t.get("draft_n")
                row["draft_n_accepted"] = t.get("draft_n_accepted")
            row.update(_generation_digest_fields(body, args.chat))
            if args.depth_prompt is not None:
                pn = t.get("prompt_n")
                cn = t.get("cache_n")
                band = max(
                    DEPTH_PROMPT_BAND_MIN,
                    round(DEPTH_PROMPT_BAND_FRAC * args.depth_prompt),
                )
                if not isinstance(pn, int):
                    raise ValueError("depth prompt response has no prompt_n timing")
                total_in = pn + cn if isinstance(cn, int) else pn
                if total_in + args.tg + SERVER_CTX_MARGIN > args.ctx:
                    raise ValueError(
                        f"depth prompt overflow: prompt_n={pn} cache_n={cn} "
                        f"total_in={total_in} + tg={args.tg} + margin "
                        f"{SERVER_CTX_MARGIN} > ctx={args.ctx}"
                    )
                if abs(total_in - args.depth_prompt) > band:
                    raise ValueError(
                        f"depth prompt miss: prompt_n={pn} cache_n={cn} "
                        f"total_in={total_in} target={args.depth_prompt} band=+/-{band}"
                    )
            return row

        with open(jsonl_path, "w") as jf:
            for rep in range(1, args.reps + 1):
                rep_m0 = time.monotonic()
                barrier = threading.Barrier(args.np)
                t0 = time.perf_counter()
                errors: list[str] = []
                results: list[dict] = []
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.np) as ex:
                    futs = [ex.submit(one, i, barrier) for i in range(args.np)]
                    for f in futs:
                        try:
                            results.append(f.result())
                        except Exception as e:
                            errors.append(repr(e))
                wall = time.perf_counter() - t0
                rep_m1 = time.monotonic()
                if errors:
                    die(f"server request failed in rep {rep}: {'; '.join(errors)}")
                results.sort(key=lambda r: r["stream"])
                sum_pred = sum(r["predicted_n"] or 0 for r in results)
                sum_prompt = sum(r["prompt_n"] or 0 for r in results)
                agg_dec = sum_pred / wall if wall > 0 else 0.0
                agg_pp = sum_prompt / wall if wall > 0 else 0.0
                lats = [r["wall_s"] for r in results]
                lat_mean = statistics.mean(lats)
                lat_max = max(lats)
                cache_ns = [r.get("cache_n") for r in results if r.get("cache_n") is not None]
                round_dec.append(agg_dec)
                round_prompt.append(agg_pp)
                round_lat.append(lat_max)
                if dram:
                    dram_reps.append(
                        {
                            "rep": rep,
                            "t0": rep_m0,
                            "t1": rep_m1,
                            "wall_s": round(wall, 4),
                            "prompt_n": sum_prompt,
                            "predicted_n": sum_pred,
                            "cache_n": sum(cache_ns) if cache_ns else 0,
                            "draft_n": sum(r.get("draft_n") or 0 for r in results),
                            "draft_n_accepted": sum(
                                r.get("draft_n_accepted") or 0 for r in results
                            ),
                            "streams": [
                                {
                                    k: r.get(k)
                                    for k in (
                                        "stream",
                                        "wall_s",
                                        "prompt_n",
                                        "prompt_ms",
                                        "predicted_n",
                                        "predicted_ms",
                                        "cache_n",
                                        "draft_n",
                                        "draft_n_accepted",
                                    )
                                    if r.get(k) is not None
                                }
                                for r in results
                            ],
                        }
                    )
                print(
                    f"{args.tag} rep {rep}/{args.reps} wall={wall:.2f}s "
                    f"dec={agg_dec:.2f} t/s prompt={agg_pp:.2f} t/s "
                    f"lat mean={lat_mean:.2f}s max={lat_max:.2f}s"
                    + (f" cache_n={sum(cache_ns)}" if cache_ns else ""),
                    flush=True,
                )
                for r in results:
                    r["rep"] = rep
                    r["round_wall_s"] = round(wall, 4)
                    r["round_agg_decode_tps"] = round(agg_dec, 3)
                    r["round_agg_prompt_tps"] = round(agg_pp, 3)
                    r["round_latency_mean_s"] = round(lat_mean, 4)
                    r["round_latency_max_s"] = round(lat_max, 4)
                    jf.write(json.dumps(r) + "\n")
                all_rows.extend(results)
                jf.flush()
        if args.slot_cycle:
            if args.depth_prompt is not None:
                measured_row = all_rows[-1] if all_rows else {}
                prompt_ms_vals = [
                    r["prompt_ms"] for r in all_rows if isinstance(r.get("prompt_ms"), (int, float))
                ]
                measured_prompt_ms = max(prompt_ms_vals) if prompt_ms_vals else None
                deep_replay_payload = _server_payload(
                    args,
                    args.chat,
                    prompts[0],
                    cache_prompt=True,
                    id_slot=0,
                )
                slot_result = run_slot_cycle(
                    args,
                    base_url,
                    shape,
                    log_path,
                    jsonl_path,
                    [prompts[0]],
                    args.chat,
                    slot_dir_abs or "",
                    gtt is not None,
                    deep={
                        "measured": measured_row,
                        "measured_prompt_ms": measured_prompt_ms,
                        "payload": deep_replay_payload,
                    },
                )
            else:
                slot_prompts = raw_prompts if raw_prompts is not None else list(prompts)
                slot_result = run_slot_cycle(
                    args,
                    base_url,
                    shape,
                    log_path,
                    jsonl_path,
                    slot_prompts,
                    args.chat,
                    slot_dir_abs or "",
                    gtt is not None,
                )
        if getattr(args, "hold_s", 0.0) > 0:
            time.sleep(args.hold_s)
        if dram and dram_tl is not None:
            if dram_idle > 0:
                idle_after = dc.sample_idle(dram, dram_idle)
            dram_tl.stop()
            dram_artifact = os.path.join(d, f"dram-server-{shape}-{stamp}-{dram}.json")
            payload = dram_timeline_payload(
                dram_tl,
                idle_before,
                idle_after,
                {
                    "tag": args.tag,
                    "shape": shape,
                    "model": os.path.basename(args.model),
                    "bin": os.path.basename(args.bin),
                    "sha": bin_sha(args.bin),
                    "draft_model": os.path.basename(args.draft_model) if args.draft_model else None,
                    "spec_type": args.spec_type,
                    "spec_draft_n_max": args.spec_draft_n_max,
                    "image": os.path.basename(image_path) if image_path else None,
                    "np": args.np,
                    "ctx": args.ctx,
                    "pp": args.pp,
                    "tg": args.tg,
                    "reps": args.reps,
                    "cache_prompt": args.cache_prompt,
                    "rep_windows": dram_reps,
                    "slot_events": dram_slot_events,
                },
            )
            Path(dram_artifact).write_text(json.dumps(payload, indent=1))
            print(
                f"{args.tag} dram timeline {dram} raw={payload['raw_gbps']}GB/s "
                f"net={payload['net_gbps']}GB/s idle={payload['idle']['combined_gbps']} "
                f"-> {dram_artifact}",
                flush=True,
            )
    finally:
        _SLOT_EVENT_HOOK = None
        if dram_tl is not None and dram_tl.t1 is None:
            dram_tl.stop()
        if proc is not None:
            if trace:
                stop_traced_server(proc, trace_socket or "", args.bin, trace_pref)
            else:
                stop_server(proc)
                leftovers = kill_leftover_server(port, args.bin)
                if leftovers:
                    print(f"killed leftover llama-server pids: {leftovers}", file=sys.stderr)
        if relay is not None:
            relay.stop()
        if trace_socket:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(trace_socket)
        sampler.stop_flag.set()
        sampler.join(timeout=2)
        sampler.write_json(
            os.path.join(d, f"sys-server-{shape}.json"),
            {
                "tag": args.tag,
                "shape": shape,
                "binary": os.path.basename(args.bin),
                "bin_path": args.bin,
                "model": os.path.basename(args.model),
                "env": list(args.env or []),
            },
        )
        if gtt is not None:
            gtt.stop_flag.set()
            gtt.join(timeout=2)
            gtt.write_trace(
                os.path.join(d, f"gtt-trace-{shape}.json"),
                args.tag,
                shape,
                {"hold_s": getattr(args, "hold_s", 0.0), "log": log_path},
            )

    slot_json_path = None
    if slot_result is not None:
        if gtt is not None:
            slot_result["gtt_run"] = gtt.summary()
        slot_json_path = os.path.join(d, f"slot-{args.slot_cycle}.json")
        Path(slot_json_path).write_text(json.dumps(slot_result, indent=1) + "\n")
        print(
            f"{args.tag} slot cycle {args.slot_cycle} "
            f"ok={slot_result['validation']['ok']} -> {slot_json_path}"
        )

    trace_txt_path = None
    trace_csv_path = None
    if trace:
        csvs = sorted(
            f
            for f in os.listdir(d)
            if f.startswith(os.path.basename(trace_pref)) and f.endswith(".csv")
        )
        csvs = [f for f in csvs if "kernel_trace" in f] or csvs
        if not csvs:
            die(f"no trace csv produced for {trace_pref} (see {log_path})")
        trace_csv_path = os.path.join(d, csvs[0])
        trace_txt_path = trace_pref + ".txt"
        p = subprocess.run(
            [
                sys.executable,
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools/server_profile.py"),
                "trace",
                trace_csv_path,
                "--marker",
                getattr(args, "trace_marker", "softcap_f32"),
                "--marker-count",
                str(getattr(args, "trace_marker_count", 1)),
                "--log",
                log_path,
            ],
            capture_output=True,
            text=True,
        )
        if p.returncode != 0:
            detail = (p.stderr or p.stdout or f"rc={p.returncode}").strip().splitlines()
            die(
                f"server_profile trace failed "
                f"({detail[-1] if detail else f'rc={p.returncode}'}); CSV kept at {trace_csv_path}"
            )
        header = (
            f"# {time.strftime('%Y-%m-%dT%H:%M:%S%z')} {sampler.result()} "
            f"{os.path.basename(args.bin)} sha={bin_sha(args.bin)} shape={shape} "
            f"reps={args.reps} tg={args.tg} marker={getattr(args, 'trace_marker', 'softcap_f32')!r} "
            f"marker_count={getattr(args, 'trace_marker_count', 1)} log={log_path}\n"
        )
        Path(trace_txt_path).write_text(header + p.stdout)
        print(Path(trace_txt_path).read_text())

    spec_path = None
    spec_info = None
    if (
        getattr(args, "spec_profile", False)
        or getattr(args, "spec_rounds", False)
        or getattr(args, "phase_timeline", False)
    ):
        spec_path = os.path.join(d, f"spec-profile-{shape}-{stamp}.json")
        cmd = [
            sys.executable,
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools/server_profile.py"),
            "profile",
            "--log",
            log_path,
            "--jsonl",
            jsonl_path,
            "--out",
            spec_path,
            "--tag",
            args.tag,
            "--shape",
            shape,
        ]
        if args.depth_prompt is not None:
            cmd += ["--meta", f"depth_prompt_target={args.depth_prompt}"]
        if slot_json_path:
            cmd += ["--meta", f"slot={slot_json_path}"]
        if trace_txt_path:
            cmd += ["--meta", f"trace={trace_txt_path}"]
        rounds_jsonl_path = None
        if getattr(args, "spec_rounds", False):
            rounds_jsonl_path = os.path.join(d, f"spec-rounds-{shape}-{stamp}.jsonl")
            cmd += ["--rounds-jsonl", rounds_jsonl_path]
        phase_jsonl_path = None
        if getattr(args, "phase_timeline", False):
            phase_jsonl_path = os.path.join(d, f"phase-timeline-{shape}-{stamp}.jsonl")
            cmd += ["--phase-jsonl", phase_jsonl_path]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            detail = (p.stderr or p.stdout or f"rc={p.returncode}").strip().splitlines()
            die(
                f"server_profile profile failed "
                f"({detail[-1] if detail else f'rc={p.returncode}'}); log kept at {log_path}"
            )
        spec_info = json.loads(Path(spec_path).read_text())
        print(f"{args.tag} spec profile -> {spec_path} {p.stdout.strip()}")

    depth_path = None
    depth_note = ""
    if args.depth_prompt is not None and depth_meta is not None:
        actual = [r["prompt_n"] for r in all_rows if isinstance(r.get("prompt_n"), int)]
        totals = [
            r["prompt_n"] + r.get("cache_n", 0)
            for r in all_rows
            if isinstance(r.get("prompt_n"), int)
        ]
        depth_meta["actual_prompt_n"] = actual
        depth_meta["actual_prompt_total"] = totals
        if actual:
            depth_meta["actual_prompt_n_min"] = min(actual)
            depth_meta["actual_prompt_n_max"] = max(actual)
        if totals:
            depth_meta["actual_prompt_total_min"] = min(totals)
            depth_meta["actual_prompt_total_max"] = max(totals)
        depth_path = os.path.join(d, f"depth-prompt-{shape}-{stamp}.json")
        Path(depth_path).write_text(json.dumps(depth_meta, indent=1) + "\n")
        actual_s = f"{min(actual)}..{max(actual)}" if actual else "-"
        total_s = f"{min(totals)}..{max(totals)}" if totals else "-"
        depth_note = (
            f" depth_prompt={args.depth_prompt} actual_prompt_n={actual_s} "
            f"actual_prompt_total={total_s} prompt_source={depth_meta.get('source')} "
            f"depth_meta={depth_path}"
        )

    spec_note = ""
    if spec_info is not None:
        dflash_profile = spec_info.get("dflash_profile", {})
        spec_note = (
            f" spec_profile={spec_path} lv4_stats={len(spec_info.get('spec_stats', []))} "
            f"spec_rounds={spec_info.get('spec_rounds_summary', {}).get('n_rounds', 0)} "
            f"dflash_lines={dflash_profile.get('n_lines', 0)} "
            f"probe={'present' if dflash_profile.get('present') else 'absent'}"
        )
        if rounds_jsonl_path:
            spec_note += f" spec_rounds_jsonl={rounds_jsonl_path}"
        if phase_jsonl_path:
            spec_note += (
                f" phase_timeline={spec_info.get('phase_timeline_summary', {}).get('n_events', 0)}"
                f" phase_jsonl={phase_jsonl_path}"
            )
    slot_note = ""
    if slot_result is not None and slot_json_path:
        slot_note = (
            f" slot={slot_json_path} slot_ok={int(slot_result['validation']['ok'])} "
            f"slot_mode={slot_result.get('mode', '?')} slot_dir={slot_dir_abs}"
        )
    trace_note = f" trace={trace_txt_path} trace_csv={trace_csv_path}" if trace_txt_path else ""

    if slot_result is not None and not slot_result["validation"]["ok"]:
        fails = slot_result["validation"]["failures"]
        print(f"--- slot cycle validation failed ({len(fails)}):", file=sys.stderr)
        for item in fails:
            print(f"  {item}", file=sys.stderr)
        die(f"slot cycle {args.slot_cycle} validation failed; see {slot_json_path}")

    mean_dec = statistics.mean(round_dec)
    sd_dec = statistics.stdev(round_dec) if len(round_dec) > 1 else 0.0
    mean_pp = statistics.mean(round_prompt)
    pred_n_total = sum(r.get("predicted_n") or 0 for r in all_rows)
    pred_ms_total = sum(
        r.get("predicted_ms") or 0.0
        for r in all_rows
        if isinstance(r.get("predicted_ms"), (int, float))
    )
    decode_tps_phase = 1000.0 * pred_n_total / pred_ms_total if pred_ms_total > 0 else 0.0
    prompt_n_total = sum(r.get("prompt_n") or 0 for r in all_rows)
    prompt_ms_total = sum(
        r.get("prompt_ms") or 0.0 for r in all_rows if isinstance(r.get("prompt_ms"), (int, float))
    )
    prefill_tps_phase = 1000.0 * prompt_n_total / prompt_ms_total if prompt_ms_total > 0 else 0.0
    draft_n_total = sum(r.get("draft_n") or 0 for r in all_rows)
    draft_acc_total = sum(r.get("draft_n_accepted") or 0 for r in all_rows)
    draft_acc_ratio = draft_acc_total / draft_n_total if draft_n_total else None
    phase_note = f"decode_tps={decode_tps_phase:.2f} prefill_tps={prefill_tps_phase:.2f}" + (
        f" draft_acceptance={draft_acc_ratio:.4f}" if draft_acc_ratio is not None else ""
    )
    print(
        f"{args.tag} server {shape} {args.dev} reps={args.reps} {sampler.result()} -> "
        f"decode {mean_dec:.2f} ± {sd_dec:.2f} t/s  prompt {mean_pp:.2f} t/s  "
        f"max stream latency {max(round_lat):.2f}s  jsonl={jsonl_path}"
    )
    sys_note = sampler.sensor_note()
    if sys_note != "sys=-":
        print(f"  {sys_note}")
    flags = (
        f"kvu={int(args.kvu)} cache_reuse={args.cache_reuse} "
        f"cache_prompt={int(args.cache_prompt)} ignore_eos={int(args.ignore_eos)} "
        f"prefix={args.prefix} "
        + (f"prompts_file={args.prompts_file} chat={int(args.chat)} " if args.prompts_file else "")
        + (
            f"spec_type={args.spec_type} draft_model={args.draft_model} "
            f"spec_draft_n_max={args.spec_draft_n_max} mmproj={args.mmproj} "
            if args.draft_model or args.spec_type or args.mmproj
            else ""
        )
        + f"kv={kv_label(args)} env={','.join(extra_env) if extra_env else 'none'} log={log_path}"
        + (f" {gtt.note()}" if gtt is not None else "")
        + (f" hold_s={args.hold_s}" if getattr(args, "hold_s", 0.0) else "")
        + (f" slot_dir={slot_dir_abs}" if slot_dir_abs and not args.slot_cycle else "")
        + (f" image={image_path} image_max_tokens={args.image_max_tokens}" if image_path else "")
        + (f" audio={audio_path}" if audio_path else "")
        + (
            f" dram={dram} dram_idle={dram_idle} dram_interval={dram_interval} "
            f"dram_artifact={dram_artifact}"
            if dram
            else ""
        )
        + spec_note
        + slot_note
        + trace_note
        + depth_note
        + (f" {sys_note}" if sys_note != "sys=-" else "")
    )
    append_summary(
        d,
        date=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        tag=args.tag,
        kind="server",
        shape=shape,
        device=args.dev,
        reps=args.reps,
        value=f"{mean_dec:.2f}",
        sd=f"{sd_dec:.2f}",
        bin=os.path.basename(args.bin),
        sha=bin_sha(args.bin),
        sclk=sampler.result(),
        note=f"prompt_tps={mean_pp:.2f} {phase_note} {flags}"
        + (f" {args.note}" if args.note else ""),
    )


def cmd_bundle(args) -> None:
    """Assemble a self-contained ROCm user-mode runtime (checklist 0a).

    The copy itself is `tools/rocm_closure.py`, executed with the container's
    python because /opt/rocm only exists there; its docstring owns the closure
    and denylist rules. This function orchestrates and then proves the result:
    `llama-bench --list-devices` must print ROCm0 with *only* the bundle on
    LD_LIBRARY_PATH.
    """
    out, bins, arch = args.out, args.bins, args.arch
    if not os.path.exists(os.path.join(bins, "libggml-hip.so")):
        die(f"no libggml-hip.so in {bins}")
    helper = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools", "rocm_closure.py")
    p = subprocess.run(
        [
            "distrobox",
            "enter",
            CONTAINER,
            "--",
            "python3",
            helper,
            "--bins",
            os.path.abspath(bins),
            "--out",
            os.path.abspath(out),
            "--arch",
            arch,
        ],
        capture_output=True,
        text=True,
    )
    if p.returncode != 0:
        print(p.stdout + p.stderr, file=sys.stderr)
        die("runtime closure failed (is the container up?)")
    info = json.loads(p.stdout.strip().splitlines()[-1])
    with open(os.path.join(out, "info.txt"), "w") as fh:
        fh.write(
            f"# generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')} by bench/run.py bundle\n"
            f"rocm={info['rocm']} arch={info['arch']} entries={info['entries']} "
            f"copied={info['copied']} files={info['files']} "
            f"size={info['bytes'] / 2**20:.0f}MiB bins={bins}\n"
        )
    print(Path(out, "info.txt").read_text().strip())
    print("--- validation: --list-devices under env -i (must show ROCm0)")
    env = {
        "HOME": os.environ.get("HOME", "/root"),
        "PATH": "/usr/bin:/bin",
        "LD_LIBRARY_PATH": os.path.join(out, "lib"),
    }
    p = subprocess.run(
        [os.path.join(bins, "llama-bench"), "--list-devices"],
        env=env,
        capture_output=True,
        text=True,
    )
    output = p.stdout + p.stderr
    print(output.rstrip())
    if p.returncode != 0 or "ROCm0" not in output:
        die("bundle is not usable: llama-bench did not list ROCm0 (see message above)")


# ----------------------------------------------------------------------- parsing


def main() -> None:
    ap = argparse.ArgumentParser(description="canonical benchmark runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, pair=False):
        p.add_argument("tag")
        if pair:
            p.add_argument("bins", nargs=2)
        else:
            p.add_argument("bin")
        p.add_argument(
            "depth",
            type=int,
            nargs="?" if not pair else None,
            default=None if pair else DEPTH_DEFAULT,
        )
        p.add_argument("--pp", type=int, default=PP)
        p.add_argument("--tg", type=int, default=TG)
        p.add_argument("--dev", default=DEV)
        p.add_argument("--reps", type=int, default=REPS)
        p.add_argument(
            "--host",
            action="store_true",
            help="no ROCm: run the binary directly (stock Vulkan/CPU build)",
        )
        p.add_argument(
            "--container",
            action="store_true",
            help="force distrobox + /opt/rocm instead of the bundle",
        )
        p.add_argument(
            "--bundle",
            action="store_true",
            help="force the self-contained bundle (default when present)",
        )
        p.add_argument("--kv", default="q8_0", help="KV cache type (q8_0, q4_0, f16)")
        p.add_argument("--ctk", default=None, help="K cache override (default: --kv)")
        p.add_argument("--ctv", default=None, help="V cache override (default: --kv)")
        p.add_argument("--env", action="append", metavar="K=V")
        p.add_argument(
            "--gtt-trace",
            action="store_true",
            help="sample sysfs GTT at 0.1s; write gtt-trace JSON and note base/peak/tail",
        )
        p.add_argument(
            "--ub",
            type=int,
            default=0,
            help="compute ubatch (-ub); 0 = binary default (512). Tests weight reuse",
        )
        p.add_argument(
            "--batch",
            type=int,
            default=0,
            help="logical batch (-b); 0 = binary default (2048); keep >= --ub",
        )
        p.add_argument("--note", default="")
        p.add_argument("--model", default=MODEL, help="override BENCH_MODEL")
        p.add_argument(
            "--dram",
            choices=("read", "write"),
            default=None,
            help="sample amd_df PMU DRAM bytes for this direction (needs CAP_PERFMON; "
            "read/write are separate passes because the DF PMU has four counters)",
        )
        p.add_argument(
            "--dram-idle",
            type=float,
            default=2.0,
            help="idle DRAM baseline seconds sampled before/after the run (0 disables)",
        )

    b = sub.add_parser("b", help="llama-bench: abs or order-reversed pair")
    b_sub = b.add_subparsers(dest="mode", required=True)
    common(b_sub.add_parser("abs", help="single binary at one depth"))
    common(b_sub.add_parser("pair", help="A B B A order-reversed pair of binaries"), pair=True)

    su = sub.add_parser(
        "suite",
        help="standard prefill ladder (0/16K/64K/128K) for one binary; --plan for full matrix",
    )
    su.add_argument("tag")
    su.add_argument("bin", nargs="?")
    su.add_argument("--plan", help="JSON plan: builds, depths, kv, quality")
    su.add_argument("--depths", help="override, e.g. 0,16384,65536,131072")
    su.add_argument("--kv", default="q8_0", help="KV cache type (q8_0, q4_0, f16)")
    su.add_argument("--ctk", default=None, help="K cache override (default: --kv)")
    su.add_argument("--ctv", default=None, help="V cache override (default: --kv)")
    su.add_argument("--pp", type=int, default=PP)
    su.add_argument("--tg", type=int, default=128)
    su.add_argument("--dev", default=DEV)
    su.add_argument("--reps", type=int, default=5)
    su.add_argument("--host", action="store_true", help="no ROCm: stock/host build")
    su.add_argument("--container", action="store_true", help="force distrobox")
    su.add_argument("--bundle", action="store_true", help="force the bundle")
    su.add_argument("--env", action="append", metavar="K=V")
    su.add_argument("--only", help="prefill,tg,logits,pairs (default all)")
    su.add_argument("--note", default="")
    su.add_argument("--model", default=MODEL, help="override BENCH_MODEL")
    su.add_argument(
        "--dram",
        choices=("read", "write"),
        default=None,
        help="sample amd_df PMU DRAM bytes for each row (single direction)",
    )
    su.add_argument(
        "--dram-idle",
        type=float,
        default=2.0,
        help="idle DRAM baseline seconds sampled before/after each row (0 disables)",
    )

    p = sub.add_parser("p", help="rocprofv3 kernel trace + ubatch bins")
    p.add_argument("tag")
    p.add_argument("bin")
    p.add_argument("depth", type=int)
    p.add_argument("--pp", type=int, default=PP)
    p.add_argument(
        "--tg", type=int, default=0, help="trace decode (tg N tokens) instead of prefill"
    )
    p.add_argument("--dev", default=DEV)
    p.add_argument("--model", default=MODEL, help="override BENCH_MODEL")
    p.add_argument("--qsa", type=int, default=10, help="indexer calls per graph (Qwen4 = 10)")
    p.add_argument(
        "--marker",
        help="kernel-name substring ending each ubatch/graph for non-indexer models (e.g. softcap_f32)",
    )
    p.add_argument("--marker-count", type=int, default=1, help="marker occurrences per bin")
    p.add_argument(
        "--no-bins",
        action="store_true",
        help="aggregate the whole trace into one bin (kernel inventory; no marker/indexer)",
    )
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("-r", "--reps", type=int, default=1, help="llama-bench repetitions")
    p.add_argument(
        "--allow-deep-trace",
        action="store_true",
        help="bypass the Qwen-era 16K rocprof depth cap after checking model/context fits",
    )
    p.add_argument("--kv", default="q8_0", help="KV cache type (q8_0, q4_0, f16)")
    p.add_argument("--ctk", default=None, help="K cache override (default: --kv)")
    p.add_argument("--ctv", default=None, help="V cache override (default: --kv)")
    p.add_argument("--env", action="append", metavar="K=V")
    p.add_argument(
        "--ub",
        type=int,
        default=0,
        help="compute ubatch (-ub); 0 = binary default (512)",
    )
    p.add_argument(
        "--batch",
        type=int,
        default=0,
        help="logical batch (-b); 0 = binary default (2048); keep >= --ub",
    )

    h = sub.add_parser(
        "host",
        help="host-stage timeline: rocprofv3 runtime trace + /proc host sampler",
    )
    h.add_argument("tag")
    h.add_argument("bin")
    h.add_argument("depth", type=int)
    h.add_argument("--pp", type=int, default=PP)
    h.add_argument(
        "--tg", type=int, default=0, help="profile decode (tg N tokens) instead of prefill"
    )
    h.add_argument("--dev", default=DEV)
    h.add_argument("--model", default=MODEL, help="override BENCH_MODEL")
    h.add_argument("--qsa", type=int, default=10, help="indexer calls per graph (Qwen4 = 10)")
    h.add_argument(
        "--marker",
        help="kernel-name substring ending each ubatch/graph for non-indexer models",
    )
    h.add_argument("--marker-count", type=int, default=1, help="marker occurrences per bin")
    h.add_argument("--tokens", type=int, default=512)
    h.add_argument("-r", "--reps", type=int, default=1, help="llama-bench repetitions")
    h.add_argument(
        "--allow-deep-trace",
        action="store_true",
        help="bypass the Qwen-era 16K rocprof depth cap after checking model/context fits",
    )
    h.add_argument("--kv", default="q8_0", help="KV cache type (q8_0, q4_0, f16)")
    h.add_argument("--ctk", default=None, help="K cache override (default: --kv)")
    h.add_argument("--ctv", default=None, help="V cache override (default: --kv)")
    h.add_argument("--env", action="append", metavar="K=V")
    h.add_argument(
        "--ub",
        type=int,
        default=0,
        help="compute ubatch (-ub); 0 = binary default (512)",
    )
    h.add_argument(
        "--batch",
        type=int,
        default=0,
        help="logical batch (-b); 0 = binary default (2048); keep >= --ub",
    )
    h.add_argument(
        "--trace-mode",
        choices=("runtime", "sys", "kernel"),
        default="runtime",
        help="rocprofv3 --runtime-trace (default, adds HIP API+copies), --kernel-trace "
        "(lightest floor), or --sys-trace (adds HSA API)",
    )
    h.add_argument(
        "--sample-interval",
        type=float,
        default=0.05,
        help="host /proc sampler interval in seconds while the target runs",
    )
    h.add_argument(
        "--dram",
        choices=("read", "write"),
        default=None,
        help="sample amd_df PMU DRAM bytes as a monotonic timeline (needs CAP_PERFMON)",
    )
    h.add_argument(
        "--dram-idle",
        type=float,
        default=2.0,
        help="idle DRAM baseline seconds sampled before/after the run (0 disables)",
    )
    h.add_argument(
        "--dram-interval",
        type=float,
        default=0.01,
        help="PMU timeline sample interval in seconds",
    )

    o = sub.add_parser("op", help="test-backend-ops perf")
    o.add_argument("tag")
    o.add_argument("bin")
    o.add_argument("op")
    o.add_argument(
        "--test",
        action="store_true",
        help="correctness mode (no `perf` subcommand): compare against the CPU reference",
    )
    o.add_argument("--case", default="")
    o.add_argument("--dev", default=DEV)
    o.add_argument("--env", action="append", metavar="K=V")

    os_ = sub.add_parser("opsweep", help="cold/warm HIP op sweep (native op_sweep_hip)")
    os_.add_argument("tag")
    os_.add_argument("bin")
    os_.add_argument("--reps", type=int, default=32)
    os_.add_argument("--warmup", type=int, default=5)
    os_.add_argument("--warm-copies", type=int, default=32)
    os_.add_argument("--flush-mb", type=float, default=256.0)
    os_.add_argument("--cases", default="", help="comma-separated case names (default all)")
    os_.add_argument("--roof-gbps", type=float, default=0.0)
    os_.add_argument("--roof-tflops", type=float, default=0.0)
    os_.add_argument("--dev", default=DEV)
    os_.add_argument("--env", action="append", metavar="K=V")
    os_.add_argument("--host", action="store_true")
    os_.add_argument("--container", action="store_true")
    os_.add_argument("--bundle", action="store_true")

    lg = sub.add_parser("logits", help="save full-vocab logits for offline KLD pairs")
    lg.add_argument("tag")
    lg.add_argument("bin")
    lg.add_argument("--kv", default="q8_0")
    lg.add_argument("--ctk", default=None, help="K cache override (default: --kv)")
    lg.add_argument("--ctv", default=None, help="V cache override (default: --kv)")
    lg.add_argument("--ctx", type=int, default=512)
    lg.add_argument("--chunks", type=int, default=4)
    lg.add_argument("--ub", type=int, default=512, help="ubatch per step (-ub)")
    lg.add_argument("--batch", type=int, default=0, help="logical batch (-b); 0 = binary default")
    lg.add_argument("--dev", default=DEV)
    lg.add_argument("--out")
    lg.add_argument("--host", action="store_true")
    lg.add_argument("--container", action="store_true")
    lg.add_argument("--bundle", action="store_true")
    lg.add_argument("--env", action="append", metavar="K=V")

    k = sub.add_parser("k", help="perplexity + KLD vs the same-binary control")
    k.add_argument("tag")
    k.add_argument("base")
    k.add_argument("test")
    k.add_argument("--env-base", action="append", metavar="K=V")
    k.add_argument("--env-test", action="append", metavar="K=V")
    k.add_argument("--kv", default="q8_0", help="KV cache type for the test arm")
    k.add_argument("--ctk", default=None, help="K cache override (default: --kv)")
    k.add_argument("--ctv", default=None, help="V cache override (default: --kv)")
    k.add_argument("--dev", help="backend device (needed on a dual-backend binary)")
    k.add_argument("--base-kld", help="reuse this base logits file")
    k.add_argument("--ctx", type=int, default=512)
    k.add_argument("--chunks", type=int, default=4)
    k.add_argument("--ub", type=int, default=512, help="ubatch per step (-ub)")
    k.add_argument("--batch", type=int, default=0, help="logical batch (-b); 0 = binary default")
    k.add_argument("--force", action="store_true", help="regenerate the base logits")

    for sub_p in (o, k):
        sub_p.add_argument("--container", action="store_true", help="force distrobox + /opt/rocm")
        sub_p.add_argument("--bundle", action="store_true", help="force the bundle")

    pp = sub.add_parser("ppl", help="perplexity (llama-perplexity binary) with an explicit ubatch")
    pp.add_argument("tag")
    pp.add_argument("bin")
    pp.add_argument("--ctx", type=int, default=512)
    pp.add_argument("--chunks", type=int, default=4)
    pp.add_argument("--ub", type=int, default=1, help="ubatch per step; 1 decodes every token")
    pp.add_argument("--batch", type=int, default=0, help="logical batch (-b); 0 = binary default")
    pp.add_argument("--kv", default="q8_0")
    pp.add_argument("--ctk", default=None, help="K cache override (default: --kv)")
    pp.add_argument("--ctv", default=None, help="V cache override (default: --kv)")
    pp.add_argument("--dev", help="backend device (needed on a dual-backend binary)")
    pp.add_argument("--env", action="append", metavar="K=V")
    pp.add_argument("--timeout", type=int, default=7200)
    pp.add_argument("--container", action="store_true", help="force distrobox + /opt/rocm")
    pp.add_argument("--bundle", action="store_true", help="force the bundle")

    sv = sub.add_parser("server", help="multi-stream llama-server throughput (np slots)")
    sv.add_argument("tag")
    sv.add_argument("bin")
    sv.add_argument("--np", type=int, default=4, help="server slots (-np N)")
    sv.add_argument("--kvu", action="store_true", help="enable unified KV (--kv-unified)")
    sv.add_argument("--cache-reuse", type=int, default=0, help="server --cache-reuse N (0 = omit)")
    sv.add_argument("--ctx", type=int, default=16384, help="context size (-c N)")
    sv.add_argument("--pp", type=int, default=512, help="prompt tokens per request (~)")
    sv.add_argument("--tg", type=int, default=128, help="decode tokens per request")
    sv.add_argument("--reps", type=int, default=3)
    sv.add_argument("--dev", default=DEV)
    sv.add_argument("--kv", default="q8_0", help="KV cache type (q8_0, q4_0, f16)")
    sv.add_argument("--ctk", default=None, help="K cache override (default: --kv)")
    sv.add_argument("--ctv", default=None, help="V cache override (default: --kv)")
    sv.add_argument("--env", action="append", metavar="K=V")
    sv.add_argument(
        "--gtt-trace",
        action="store_true",
        help="sample sysfs GTT at 0.1s; write gtt-trace JSON and note base/peak/tail",
    )
    sv.add_argument(
        "--hold-s",
        type=float,
        default=0.0,
        help="sleep N s after health (post-load plateau) and before shutdown (idle plateau)",
    )
    sv.add_argument(
        "--lv",
        type=int,
        default=None,
        help="llama-server log verbosity (-lv N), e.g. 4 to log buffer breakdown lines",
    )
    sv.add_argument("--model", default=MODEL, help="override BENCH_MODEL")
    sv.add_argument("--prompts-file", help="JSON array of prompt strings cycled across streams")
    sv.add_argument("--chat", action="store_true", help="POST /v1/chat/completions with --jinja")
    sv.add_argument(
        "--chat-template-file",
        help="llama-server --chat-template-file (with --chat)",
    )
    sv.add_argument("--mmproj", help="optional multimodal projector (--mmproj)")
    sv.add_argument("--draft-model", help="speculative draft model (--spec-draft-model)")
    sv.add_argument("--spec-type", help="speculative decoding types (--spec-type)")
    sv.add_argument(
        "--spec-draft-n-max",
        type=int,
        default=0,
        help="max draft tokens per step (--spec-draft-n-max; 0 = server default)",
    )
    sv.add_argument(
        "--prefix",
        choices=("distinct", "shared"),
        default="distinct",
        help="distinct prompts or one identical prompt across streams",
    )
    sv.add_argument(
        "--cache-prompt",
        action="store_true",
        help="send cache_prompt=true in each request (default false)",
    )
    sv.add_argument(
        "--ignore-eos",
        action="store_true",
        help="send ignore_eos=true so every stream generates --tg tokens",
    )
    sv.add_argument(
        "--spec-profile",
        action="store_true",
        help="parse lv4 spec stats + DFLASH_PROFILE probe lines into spec-profile JSON",
    )
    sv.add_argument(
        "--spec-rounds",
        action="store_true",
        help="set LLAMA_TRACE=1 and include per-round accepted/window trace in spec-profile",
    )
    sv.add_argument(
        "--phase-timeline",
        action="store_true",
        help="set LLAMA_SERVER_PHASE_TIMELINE=1 and include PHASE_TRACE phase timeline",
    )
    sv.add_argument(
        "--slot-dir",
        help="forward --slot-save-path DIR (created); default <run>/slots for --slot-cycle",
    )
    sv.add_argument(
        "--slot-cycle",
        metavar="NAME",
        help="save/erase/restore replay cycle + bad-slot tests; writes slot-<NAME>.json",
    )
    sv.add_argument(
        "--depth-prompt",
        type=int,
        default=None,
        help="size a deterministic prompt to N tokens (chat input_tokens or /tokenize)",
    )
    sv.add_argument(
        "--prompt-source",
        help="source text for --depth-prompt (default bench/results/corpus-large.txt)",
    )
    sv.add_argument(
        "--trace",
        action="store_true",
        help="rocprofv3 kernel trace of this server run (container; shallow only)",
    )
    sv.add_argument(
        "--trace-marker",
        default="softcap_f32",
        help="kernel-name substring cutting server trace window boundaries",
    )
    sv.add_argument(
        "--trace-marker-count",
        type=int,
        default=1,
        help="marker occurrences per server trace window (default 1)",
    )
    sv.add_argument(
        "--allow-deep-trace",
        action="store_true",
        help="bypass the 16K server trace depth guard and traced-arm tg cap",
    )
    sv.add_argument("--host", action="store_true", help="no ROCm: run the binary directly")
    sv.add_argument("--container", action="store_true", help="force distrobox + /opt/rocm")
    sv.add_argument("--bundle", action="store_true", help="force the bundle")
    sv.add_argument("--note", default="")
    sv.add_argument(
        "--dram",
        choices=("read", "write"),
        default=None,
        help="sample amd_df PMU DRAM bytes as a timeline over reps/slot actions",
    )
    sv.add_argument(
        "--dram-idle",
        type=float,
        default=2.0,
        help="idle DRAM baseline seconds sampled after health/before reps and after reps",
    )
    sv.add_argument(
        "--dram-interval",
        type=float,
        default=0.02,
        help="PMU timeline sample interval in seconds",
    )
    sv.add_argument(
        "--image",
        help="image file to send as an OpenAI image_url content part (requires --chat)",
    )
    sv.add_argument(
        "--image-max-tokens",
        type=int,
        default=0,
        help="forward --image-max-tokens N to llama-server (0 = server default)",
    )
    sv.add_argument(
        "--audio",
        help="audio file to send as an OpenAI input_audio content part (requires --chat)",
    )

    bu = sub.add_parser("bundle", help="self-contained ROCm runtime next to a HIP build")
    bu.add_argument("out")
    bu.add_argument("bins", nargs="?", default=os.path.join(ROOT, "src/llama-igpu/build/bin"))
    bu.add_argument("--arch", default="gfx1152")

    a = ap.parse_args()
    if getattr(a, "dram", None):
        ensure_dram_perfmon()
    if a.cmd == "b":
        if a.mode == "abs":
            if a.depth is None:
                a.depth = DEPTH_DEFAULT
            a.bins = [a.bin]
        cmd_bench(a)
    elif a.cmd == "suite":
        cmd_suite(a)
    elif a.cmd == "logits":
        cmd_logits(a)
    elif a.cmd == "p":
        cmd_profile(a)
    elif a.cmd == "host":
        cmd_host(a)
    elif a.cmd == "op":
        cmd_op(a)
    elif a.cmd == "opsweep":
        cmd_opsweep(a)
    elif a.cmd == "k":
        cmd_kld(a)
    elif a.cmd == "ppl":
        cmd_ppl(a)
    elif a.cmd == "server":
        cmd_server(a)
    elif a.cmd == "bundle":
        cmd_bundle(a)


if __name__ == "__main__":
    main()
