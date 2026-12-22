#!/usr/bin/env python3
"""Host-stage/wall-vs-kernel timeline for a rocprofv3 runtime trace + /proc samples.

What it measures: per ubatch (prefill) or per token (decode), the wall period
between graph anchors (lightning_indexer groups or a marker kernel) is split into
GPU-busy union (kernels + memory copies), host gap (GPU idle), and how much of
the idle gap is inside a HIP API call vs host CPU outside HIP API. When a
host-sampler JSON from `bench/run.py host` is given, it also integrates the
measured window's host CPU time by thread, page faults, I/O, GGUFS mapping RSS
(page-cache residency) and in-band sclk plus sysfs clocks/temps/PPT/CPU freq.

When to use it: diagnosing stages that a kernel-only trace cannot see -- CPU
PLE/engram gather, graph splits, input copies, synchronous waits, short-op
clock ramp. It is a diagnostic timeline: tracing perturbs timings and traced
throughput is never e2e evidence; compare with the untraced arm.

Usage:
  host_profile.py PREFIX [--sampler host-sampler.json] [--qsa 10]
      [--marker NAME --marker-count N] [--tokens 512] [--keep-last N]
      [--decode] [--json] [--bins-tsv PATH]

PREFIX is the `-o` prefix given to rocprofv3 (files are `<PREFIX>_kernel_trace.csv`,
`_hip_api_trace.csv`, `_memory_copy_trace.csv`; absent files are optional).
"""

from __future__ import annotations

import argparse
import bisect
import collections
import csv
import itertools
import json
import os
import statistics
import sys
from pathlib import Path

from trace_bins import classify


def _to_float(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _to_int(v, default=0):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _csv_files(prefix: str) -> dict[str, str]:
    d = os.path.dirname(os.path.abspath(prefix)) or "."
    base = os.path.basename(prefix)
    found: dict[str, str] = {}
    try:
        names = sorted(os.listdir(d))
    except OSError:
        return found
    for name in names:
        if not name.startswith(base) or not name.endswith(".csv"):
            continue
        low = name.lower()
        if "kernel_trace" in low:
            found["kernel"] = os.path.join(d, name)
        elif "hip_api_trace" in low:
            found["hip_api"] = os.path.join(d, name)
        elif "memory_copy_trace" in low:
            found["memory_copy"] = os.path.join(d, name)
        elif "hip_graph_trace" in low:
            found["hip_graph"] = os.path.join(d, name)
    return found


def _merge(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    intervals.sort()
    out = [list(intervals[0])]
    for s, e in intervals[1:]:
        if e <= s:
            continue
        if s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return [(int(s), int(e)) for s, e in out]


def _total_len(merged: list[tuple[int, int]]) -> int:
    return sum(e - s for s, e in merged)


def _overlap_len(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    i = j = 0
    total = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            total += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _clip(intervals: list[tuple[int, int]], lo: int, hi: int) -> list[tuple[int, int]]:
    out = []
    for s, e in intervals:
        s = max(s, lo)
        e = min(e, hi)
        if e > s:
            out.append((s, e))
    return out


def _fmt_bytes(n):
    if n is None:
        return "-"
    mib = float(n) / (1024.0 * 1024.0)
    if mib >= 1024.0:
        return f"{mib / 1024.0:.2f} GiB"
    return f"{mib:.1f} MiB"


def _fmt_ms(v, nd=2):
    return "-" if v is None else f"{v:.{nd}f}"


def _sample_series(samples, key):
    return [(s["t"], s.get(key)) for s in samples if s.get(key) is not None]


def _integr_since(samples, key, lo, hi):
    """Integrate a monotonic per-sample counter's delta over [lo, hi]."""
    pts = _sample_series(samples, key)
    if len(pts) < 2:
        return 0.0
    total = 0.0
    for (t0, v0), (t1, v1) in itertools.pairwise(pts):
        if t1 <= t0:
            continue
        ov = min(t1, hi) - max(t0, lo)
        if ov <= 0:
            continue
        dv = v1 - v0
        if dv < 0:
            continue
        total += dv * (ov / (t1 - t0))
    return total


def _thread_cpu(samples, lo, hi):
    by_tid: dict[int, dict] = {}
    # each sample carries a list of thread dicts; build cumulative series per tid
    series: dict[int, list[tuple[float, str, float, float]]] = collections.defaultdict(list)
    for s in samples:
        for th in s.get("threads", []) or []:
            tid = _to_int(th.get("tid"), -1)
            if tid < 0:
                continue
            series[tid].append(
                (
                    _to_float(s["t"]),
                    str(th.get("comm", "?")),
                    _to_float(th.get("user_s")),
                    _to_float(th.get("sys_s")),
                )
            )
    for tid, pts in series.items():
        pts.sort()
        u = sy = 0.0
        for (t0, _, u0, s0), (t1, _, u1, s1) in itertools.pairwise(pts):
            if t1 <= t0:
                continue
            ov = min(t1, hi) - max(t0, lo)
            if ov <= 0:
                continue
            frac = ov / (t1 - t0)
            if u1 >= u0:
                u += (u1 - u0) * frac
            if s1 >= s0:
                sy += (s1 - s0) * frac
        if u + sy > 0:
            by_tid[tid] = {"tid": tid, "comm": pts[-1][1], "user_s": u, "sys_s": sy}
    return sorted(by_tid.values(), key=lambda x: x["user_s"] + x["sys_s"], reverse=True)


def _window_values(samples, lo, hi):
    in_win = [s for s in samples if lo <= _to_float(s["t"]) <= hi]
    if in_win:
        return in_win
    # nearest sample for very short windows
    if not samples:
        return []
    nearest = min(samples, key=lambda s: abs(_to_float(s["t"]) - (lo + hi) / 2.0))
    return [nearest]


def _rss_summary(samples, lo, hi):
    chosen = _window_values(samples, lo, hi)
    if not chosen:
        return None
    total = [s.get("rss_bytes") for s in chosen if s.get("rss_bytes") is not None]
    hwm = [s.get("hwm_bytes") for s in chosen if s.get("hwm_bytes") is not None]
    if not total:
        return None
    return {
        "n": len(chosen),
        "start_bytes": int(total[0]),
        "end_bytes": int(total[-1]),
        "min_bytes": int(min(total)),
        "peak_bytes": int(max(total)),
        "mean_bytes": int(statistics.mean(total)),
        "hwm_bytes": int(max(hwm)) if hwm else None,
    }


def _gguf_rss_summary(samples, lo, hi):
    chosen = _window_values(samples, lo, hi)
    paths: dict[str, list[tuple[int, dict]]] = collections.defaultdict(list)
    for idx, s in enumerate(chosen):
        for path, val in (s.get("gguf_rss") or {}).items():
            paths[path].append((idx, {**val}))
    out = {}
    for path, vals in sorted(paths.items()):
        rss = [v.get("rss_bytes", 0) for _, v in vals if v.get("rss_bytes") is not None]
        if not rss:
            continue
        out[path] = {
            "samples": len(vals),
            "start_bytes": int(rss[0]),
            "end_bytes": int(rss[-1]),
            "min_bytes": int(min(rss)),
            "peak_bytes": int(max(rss)),
            "mean_bytes": int(statistics.mean(rss)),
        }
    return out


def _sclk_summary(samples, lo, hi):
    vals = [
        _to_int(s.get("sclk_mhz"))
        for s in samples
        if lo <= _to_float(s["t"]) <= hi and s.get("sclk_mhz") is not None
    ]
    if not vals:
        return None
    return {
        "n": len(vals),
        "mean_mhz": round(statistics.mean(vals), 1),
        "median_mhz": statistics.median(vals),
        "min_mhz": min(vals),
        "max_mhz": max(vals),
    }


SENSOR_BIN_KEYS = (
    "sclk_mhz",
    "gpu_power_w",
    "gpu_temp_c",
    "cpu_temp_c",
    "cpu_freq_mhz",
    "cpu_freq_max_mhz",
)


SENSOR_KEYS = (
    ("sclk_mhz", "MHz"),
    ("mclk_mhz", "MHz"),
    ("fclk_mhz", "MHz"),
    ("socclk_mhz", "MHz"),
    ("dcefclk_mhz", "MHz"),
    ("gpu_temp_c", "C"),
    ("gpu_power_w", "W"),
    ("cpu_temp_c", "C"),
    ("cpu_freq_mhz", "MHz"),
    ("cpu_freq_max_mhz", "MHz"),
)


def _sensors_summary(sensor_samples, lo, hi):
    if not sensor_samples:
        return None
    out = {}
    for key, unit in SENSOR_KEYS:
        vals = [
            float(s[key])
            for s in sensor_samples
            if lo <= _to_float(s.get("t")) <= hi and s.get(key) is not None
        ]
        if not vals:
            continue
        out[key] = {
            "unit": unit,
            "n": len(vals),
            "mean": round(statistics.mean(vals), 2),
            "median": round(statistics.median(vals), 2),
            "min": round(min(vals), 2),
            "max": round(max(vals), 2),
        }
    return out or None


def _sampler_summary(sampler_path: str | None, lo_s: float | None, hi_s: float | None):
    if not sampler_path or not os.path.exists(sampler_path):
        return {"available": False, "reason": "no sampler file"}
    with open(sampler_path) as fh:
        data = json.load(fh)
    samples = sorted(data.get("samples", []), key=lambda s: _to_float(s.get("t")))
    if not samples:
        return {"available": False, "reason": "no samples"}
    t_first = _to_float(samples[0]["t"])
    t_last = _to_float(samples[-1]["t"])
    aligned = False
    if lo_s is not None and hi_s is not None and hi_s > lo_s:
        aligned = not (hi_s <= t_first or lo_s >= t_last)
    out = {
        "available": True,
        "file": sampler_path,
        "target": data.get("target"),
        "interval_s": data.get("interval_s"),
        "n_samples": len(samples),
        "first_t": t_first,
        "last_t": t_last,
    }
    if not aligned:
        out["aligned"] = False
        out["reason"] = (
            f"trace window [{lo_s}, {hi_s}] does not overlap sampler "
            f"[{t_first}, {t_last}]; sampler stats skipped (whole-process saved)"
        )
        return out
    out["aligned"] = True
    lo = max(lo_s, t_first)
    hi = min(hi_s, t_last)
    out["window_s"] = round(hi - lo, 4)
    out["wall_s"] = round(t_last - t_first, 4)
    user = sys_ = 0.0
    for key, target in (("cpu_user_s", "user"), ("cpu_sys_s", "sys")):
        val = _integr_since(samples, key, lo, hi)
        if target == "user":
            user = val
        else:
            sys_ = val
    if user == 0.0 and sys_ == 0.0:
        # older/minimal sampler may only carry total cpu_s
        user = _integr_since(samples, "cpu_s", lo, hi)
    threads = _thread_cpu(samples, lo, hi)
    out["cpu"] = {
        "user_s": round(user, 4),
        "sys_s": round(sys_, 4),
        "total_s": round(user + sys_, 4),
        "util": round((user + sys_) / (hi - lo), 3) if hi > lo else 0.0,
        "top_threads": [
            {**th, "user_s": round(th["user_s"], 4), "sys_s": round(th["sys_s"], 4)}
            for th in threads[:8]
        ],
    }
    out["faults"] = {
        "minflt": round(_integr_since(samples, "minflt", lo, hi)),
        "majflt": round(_integr_since(samples, "majflt", lo, hi)),
    }
    out["io"] = {
        "rchar": round(_integr_since(samples, "io_rchar", lo, hi)),
        "read_bytes": round(_integr_since(samples, "io_read_bytes", lo, hi)),
        "syscr": round(_integr_since(samples, "io_syscr", lo, hi)),
        "syscw": round(_integr_since(samples, "io_syscw", lo, hi)),
    }
    out["rss"] = _rss_summary(samples, lo, hi)
    out["gguf_rss"] = _gguf_rss_summary(samples, lo, hi)
    out["sclk"] = _sclk_summary(samples, lo, hi)
    out["sensors"] = _sensors_summary(data.get("sensors"), lo, hi)
    # whole-process aggregates still useful context
    whole_lo, whole_hi = t_first, t_last
    out["whole"] = {
        "cpu_s": round(
            _integr_since(samples, "cpu_user_s", whole_lo, whole_hi)
            + _integr_since(samples, "cpu_sys_s", whole_lo, whole_hi),
            3,
        ),
        "minflt": round(_integr_since(samples, "minflt", whole_lo, whole_hi)),
        "majflt": round(_integr_since(samples, "majflt", whole_lo, whole_hi)),
        "io_read_bytes": round(_integr_since(samples, "io_read_bytes", whole_lo, whole_hi)),
    }
    return out


def _load_sensor_samples(sampler_path: str | None):
    if not sampler_path or not os.path.exists(sampler_path):
        return []
    try:
        data = json.loads(Path(sampler_path).read_text())
    except (OSError, json.JSONDecodeError):
        return []
    return sorted(data.get("sensors") or [], key=lambda s: _to_float(s.get("t")))


def _dram_timeline_summary(
    path: str | None,
    bounds: list[int],
    bins: list[dict],
    complete_kept: list[int],
    bin_busy_iv: dict[int, list[tuple[int, int]]],
):
    """Integrate the amd_df PMU timeline onto host trace bins (monotonic s)."""
    if not path or not os.path.exists(path):
        return {"available": False, "reason": "no dram timeline file"}
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        return {"available": False, "reason": f"cannot read dram timeline: {e}", "file": path}
    pts: list[tuple[float, int]] = []
    for s in sorted(data.get("samples", []), key=lambda x: _to_float(x.get("t"))):
        t = _to_float(s.get("t"))
        b = _to_int(s.get("bytes"))
        if pts and t <= pts[-1][0]:
            continue
        pts.append((t, b))
    if len(pts) < 2:
        return {"available": False, "reason": "dram timeline has <2 samples", "file": path}
    ts = [p[0] for p in pts]
    bs = [p[1] for p in pts]
    idle = data.get("idle") or {}
    idle_gbps = _to_float(idle.get("combined_gbps"), 0.0)
    rate_bps = idle_gbps * 1e9

    def cum(t: float) -> float:
        if t <= ts[0]:
            return float(bs[0])
        if t >= ts[-1]:
            return float(bs[-1])
        i = bisect.bisect_right(ts, t) - 1
        t0, t1 = ts[i], ts[i + 1]
        if t1 <= t0:
            return float(bs[i])
        return bs[i] + (bs[i + 1] - bs[i]) * (t - t0) / (t1 - t0)

    def raw_between(lo: float, hi: float) -> float:
        if hi <= lo:
            return 0.0
        a = max(lo, ts[0])
        b = min(hi, ts[-1])
        if b <= a:
            return 0.0
        return max(0.0, cum(b) - cum(a))

    def net_between(lo: float, hi: float) -> float:
        return raw_between(lo, hi) - rate_bps * max(0.0, hi - lo)

    if not complete_kept:
        return {
            "available": False,
            "reason": "no complete kept bins",
            "file": path,
            "group": data.get("group"),
        }
    # per-bin integration
    for b in range(len(bins)):
        if not bins[b]["complete"]:
            continue
        lo = bounds[b] / 1e9
        hi = bounds[b + 1] / 1e9
        raw = raw_between(lo, hi)
        net = net_between(lo, hi)
        sec = hi - lo
        busy_iv_s = [
            (max(lo, s / 1e9), min(hi, e / 1e9))
            for s, e in bin_busy_iv.get(b, [])
            if min(hi, e / 1e9) > max(lo, s / 1e9)
        ]
        busy_raw = sum(raw_between(s, e) for s, e in busy_iv_s)
        busy_sec = sum(e - s for s, e in busy_iv_s)
        gap_sec = max(0.0, sec - busy_sec)
        gap_raw = max(0.0, raw - busy_raw)
        busy_net = busy_raw - rate_bps * busy_sec
        gap_net = gap_raw - rate_bps * gap_sec
        bins[b].update(
            {
                "dram_raw_bytes": round(raw),
                "dram_net_bytes": round(net),
                "dram_net_gbps": round(net / sec / 1e9, 3) if sec > 0 else None,
                "dram_busy_raw_bytes": round(busy_raw),
                "dram_busy_net_bytes": round(busy_net),
                "dram_busy_gbps": round(busy_net / busy_sec / 1e9, 3) if busy_sec > 0 else None,
                "dram_gap_raw_bytes": round(gap_raw),
                "dram_gap_net_bytes": round(gap_net),
                "dram_gap_gbps": round(gap_net / gap_sec / 1e9, 3) if gap_sec > 0 else None,
                "dram_busy_s": round(busy_sec, 4),
                "dram_gap_s": round(gap_sec, 4),
            }
        )
    lo_s = bounds[min(complete_kept)] / 1e9
    hi_s = bounds[max(complete_kept) + 1] / 1e9
    overlap = not (hi_s <= ts[0] or lo_s >= ts[-1])

    def tot(key: str) -> float:
        return sum(float(bins[b].get(key, 0.0)) for b in complete_kept)

    n = len(complete_kept)
    raw = tot("dram_raw_bytes")
    net = tot("dram_net_bytes")
    busy_raw = tot("dram_busy_raw_bytes")
    busy_net = tot("dram_busy_net_bytes")
    gap_raw = tot("dram_gap_raw_bytes")
    gap_net = tot("dram_gap_net_bytes")
    busy_sec = tot("dram_busy_s")
    gap_sec = tot("dram_gap_s")
    wall_sec = max(hi_s - lo_s, 0.0)
    out = {
        "available": True,
        "file": path,
        "group": data.get("group"),
        "interval_s": data.get("interval_s"),
        "n_samples": len(pts),
        "aligned": overlap,
        "window_s": round(wall_sec, 4),
        "idle_combined_gbps": idle_gbps,
        "raw_bytes": round(raw),
        "net_bytes": round(net),
        "net_bytes_per_bin": round(net / n, 1),
        "raw_gbps": round(raw / wall_sec / 1e9, 3) if wall_sec > 0 else None,
        "net_gbps": round(net / wall_sec / 1e9, 3) if wall_sec > 0 else None,
        "busy_raw_bytes": round(busy_raw),
        "busy_net_bytes": round(busy_net),
        "busy_seconds": round(busy_sec, 4),
        "busy_gbps": round(busy_net / busy_sec / 1e9, 3) if busy_sec > 0 else None,
        "gap_raw_bytes": round(gap_raw),
        "gap_net_bytes": round(gap_net),
        "gap_seconds": round(gap_sec, 4),
        "gap_gbps": round(gap_net / gap_sec / 1e9, 3) if gap_sec > 0 else None,
        "gap_byte_fraction": (gap_net / net) if net > 0 else None,
    }
    if not overlap:
        out["reason"] = (
            f"trace window [{lo_s}, {hi_s}] does not overlap dram timeline [{ts[0]}, {ts[-1]}]"
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--qsa", type=int, default=10)
    ap.add_argument("--marker")
    ap.add_argument("--marker-count", type=int, default=1)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--decode", action="store_true")
    ap.add_argument(
        "--keep-last",
        type=int,
        default=0,
        help="measurement bins are the last N anchor bins (0 = all)",
    )
    ap.add_argument("--sampler")
    ap.add_argument("--dram-timeline")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--json-out")
    ap.add_argument("--bins-tsv")
    ap.add_argument("--top-api", type=int, default=8)
    a = ap.parse_args()

    files = _csv_files(a.prefix)
    if "kernel" not in files:
        sys.exit(f"no kernel_trace CSV for prefix {a.prefix}")
    kernels = []
    with open(files["kernel"], newline="") as fh:
        for r in csv.DictReader(fh):
            s = _to_int(r.get("Start_Timestamp"), -1)
            e = _to_int(r.get("End_Timestamp"), -1)
            if s < 0 or e < s:
                continue
            kernels.append((s, e, r.get("Kernel_Name", "")))
    kernels.sort()
    if not kernels:
        sys.exit(f"empty kernel trace {files['kernel']}")

    if a.marker:
        if a.marker_count < 1:
            sys.exit("--marker-count must be >= 1")
        anchors = sorted(s for s, _, name in kernels if a.marker in name)
        step = a.marker_count
    else:
        anchors = sorted(s for s, _, name in kernels if "lightning_indexer" in name)
        step = a.qsa
    if step < 1:
        sys.exit("--qsa/--marker-count must be >= 1")
    if not anchors:
        what = a.marker if a.marker else "lightning_indexer"
        sys.exit(
            f"no {what!r} kernels in {files['kernel']}: cannot cut graph anchors "
            "(pass --marker for a non-indexer model)"
        )
    # One bound per anchor group. The anchored group lives in [bounds[i], bounds[i+1]).
    bounds = [anchors[i] for i in range(0, len(anchors) - step + 1, step)]
    n_bins = len(bounds)

    def bin_of(ts: int) -> int:
        return bisect.bisect_right(bounds, ts) - 1

    # Collect clipped GPU intervals per bin (kernels + copies) so the union is exact
    # even when streams overlap or an interval crosses an anchor.
    gpu_iv: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    kernel_iv: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    copy_iv: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    kernel_sum: dict[int, int] = collections.defaultdict(int)
    copy_sum: dict[int, int] = collections.defaultdict(int)
    kernel_calls: dict[int, int] = collections.defaultdict(int)
    copy_calls: dict[int, int] = collections.defaultdict(int)
    kernel_class: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    class_all: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    copy_dir: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)

    def add_event(start, end, table, sumtab, calltab):
        # kept for reference: events are attributed below with clipped spans per bin
        del start, end, table, sumtab, calltab

    # add kernels (only intervals starting at/after bounds[0] are attributed)
    for s, e, name in kernels:
        if s < bounds[0]:
            continue
        b0 = bin_of(s)
        if b0 < 0 or b0 >= n_bins:
            continue
        kernel_sum[b0] += e - s
        kernel_calls[b0] += 1
        cls = classify(name)
        kernel_class[b0][cls] += e - s
        class_all[b0][cls] += e - s
        # add clipped pieces to every bin window this kernel overlaps
        b = b0
        while b < n_bins:
            lo = bounds[b]
            hi = bounds[b + 1] if b + 1 < n_bins else None
            cs = max(s, lo)
            ce = e if hi is None else min(e, hi)
            if ce > cs:
                kernel_iv[b].append((cs, ce))
                gpu_iv[b].append((cs, ce))
            if hi is None or e <= hi:
                break
            b += 1

    if "memory_copy" in files:
        with open(files["memory_copy"], newline="") as fh:
            for r in csv.DictReader(fh):
                s = _to_int(r.get("Start_Timestamp"), -1)
                e = _to_int(r.get("End_Timestamp"), -1)
                if s < bounds[0] or e < s:
                    continue
                b0 = bin_of(s)
                if b0 < 0 or b0 >= n_bins:
                    continue
                d = r.get("Direction", "?")
                copy_dir[b0][d] += e - s
                copy_sum[b0] += e - s
                copy_calls[b0] += 1
                b = b0
                while b < n_bins:
                    lo = bounds[b]
                    hi = bounds[b + 1] if b + 1 < n_bins else None
                    cs = max(s, lo)
                    ce = e if hi is None else min(e, hi)
                    if ce > cs:
                        copy_iv[b].append((cs, ce))
                        gpu_iv[b].append((cs, ce))
                    if hi is None or e <= hi:
                        break
                    b += 1

    # HIP API intervals per bin + per-function totals
    api_iv: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    api_func_ms: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    api_func_calls: dict[int, collections.Counter] = collections.defaultdict(collections.Counter)
    api_calls: dict[int, int] = collections.defaultdict(int)
    if "hip_api" in files:
        with open(files["hip_api"], newline="") as fh:
            for r in csv.DictReader(fh):
                s = _to_int(r.get("Start_Timestamp"), -1)
                e = _to_int(r.get("End_Timestamp"), -1)
                if s < bounds[0] or e < s:
                    continue
                b0 = bin_of(s)
                if b0 < 0 or b0 >= n_bins:
                    continue
                fn = r.get("Function", "?")
                api_func_ms[b0][fn] += e - s
                api_func_calls[b0][fn] += 1
                api_calls[b0] += 1
                b = b0
                while b < n_bins:
                    lo = bounds[b]
                    hi = bounds[b + 1] if b + 1 < n_bins else None
                    cs = max(s, lo)
                    ce = e if hi is None else min(e, hi)
                    if ce > cs:
                        api_iv[b].append((cs, ce))
                    if hi is None or e <= hi:
                        break
                    b += 1

    # Keep selection: last N anchor bins (measured reps) or all.
    first_kept = max(0, n_bins - a.keep_last) if a.keep_last > 0 else 0
    kept = list(range(first_kept, n_bins))

    bins = []
    bin_busy_iv: dict[int, list[tuple[int, int]]] = {}
    for b in range(n_bins):
        lo = bounds[b]
        hi = bounds[b + 1] if b + 1 < n_bins else None
        wall_ns = (hi - lo) if hi is not None else None
        gpu_merged = _merge(_clip(gpu_iv[b], lo, hi) if hi is not None else gpu_iv[b])
        if hi is not None:
            bin_busy_iv[b] = gpu_merged
        api_merged = _merge(_clip(api_iv[b], lo, hi) if hi is not None else api_iv[b])
        gpu_busy = _total_len(gpu_merged)
        api_union = _total_len(api_merged)
        overlap_api_gpu = _overlap_len(api_merged, gpu_merged)
        idle_api = api_union - overlap_api_gpu
        host_gap = (wall_ns - gpu_busy) if wall_ns is not None else None
        idle_host = (host_gap - idle_api) if host_gap is not None else None
        bins.append(
            {
                "bin": b,
                "n_kv": a.tokens * (b + 1) if not a.decode else None,
                "kept": b in kept,
                "complete": wall_ns is not None,
                "wall_ms": wall_ns / 1e6 if wall_ns is not None else None,
                "kernel_ms": kernel_sum[b] / 1e6,
                "copy_ms": copy_sum[b] / 1e6,
                "gpu_busy_ms": gpu_busy / 1e6,
                "host_gap_ms": host_gap / 1e6 if host_gap is not None else None,
                "idle_api_ms": idle_api / 1e6 if wall_ns is not None else None,
                "idle_host_ms": idle_host / 1e6 if idle_host is not None else None,
                "kernel_calls": kernel_calls[b],
                "copy_calls": copy_calls[b],
                "hip_api_calls": api_calls[b],
                "api_union_ms": api_union / 1e6 if wall_ns is not None else None,
            }
        )

    complete_kept = [b for b in kept if bins[b]["complete"]]
    sensor_samples = _load_sensor_samples(a.sampler)
    if sensor_samples:
        for b in range(n_bins):
            hi_ns = bounds[b + 1] if b + 1 < n_bins else None
            if hi_ns is None or hi_ns <= bounds[b]:
                continue
            ss = _sensors_summary(sensor_samples, bounds[b] / 1e9, hi_ns / 1e9)
            if not ss:
                continue
            for key in SENSOR_BIN_KEYS:
                if key in ss:
                    bins[b][key] = ss[key]["mean"]
            bins[b]["sensor_n"] = max((v["n"] for v in ss.values()), default=0)
    summary = {
        "n_bins": n_bins,
        "n_kept": len(kept),
        "n_complete_kept": len(complete_kept),
        "unit": "decode token" if a.decode else "prefill ubatch",
        "measured": {},
        "hip_api": {},
        "kernel_classes": {},
        "copy_directions": {},
    }
    if complete_kept:

        def col(key):
            return [bins[b][key] for b in complete_kept]

        def stats_line(vals):
            return {
                "mean": statistics.mean(vals),
                "median": statistics.median(vals),
                "min": min(vals),
                "max": max(vals),
            }

        w = stats_line(col("wall_ms"))
        g = stats_line(col("host_gap_ms"))
        summary["measured"] = {
            "wall_ms": w,
            "kernel_ms": stats_line(col("kernel_ms")),
            "copy_ms": stats_line(col("copy_ms")),
            "gpu_busy_ms": stats_line(col("gpu_busy_ms")),
            "host_gap_ms": g,
            "idle_api_ms": stats_line(col("idle_api_ms")),
            "idle_host_ms": stats_line(col("idle_host_ms")),
            "host_gap_frac": g["mean"] / w["mean"] if w["mean"] else 0.0,
            "kernel_calls": stats_line(col("kernel_calls")),
            "hip_api_calls": stats_line(col("hip_api_calls")),
        }
        api_ms = collections.Counter()
        api_calls_sum = collections.Counter()
        classes = collections.Counter()
        dirs = collections.Counter()
        for b in complete_kept:
            for fn, ns in api_func_ms[b].items():
                api_ms[fn] += ns
            for fn, n in api_func_calls[b].items():
                api_calls_sum[fn] += n
            # classes/directions from per-bin sums normalized by bin count
            for cls, ns in kernel_class[b].items():
                classes[cls] += ns
            for d, ns in copy_dir[b].items():
                dirs[d] += ns
        n = len(complete_kept)
        summary["hip_api"] = {
            fn: {"ms_per_bin": ms / n / 1e6, "calls_per_bin": api_calls_sum[fn] / n}
            for fn, ms in sorted(api_ms.items(), key=lambda kv: kv[1], reverse=True)
        }
        summary["kernel_classes"] = {
            cls: ms / n / 1e6
            for cls, ms in sorted(classes.items(), key=lambda kv: kv[1], reverse=True)
        }
        summary["copy_directions"] = {
            d: ms / n / 1e6 for d, ms in sorted(dirs.items(), key=lambda kv: kv[1], reverse=True)
        }
        sensor_summary = {}
        for key in SENSOR_BIN_KEYS:
            vals = [bins[b][key] for b in complete_kept if key in bins[b]]
            if vals:
                sensor_summary[key] = stats_line(vals)
        if sensor_summary:
            summary["measured"]["sensors"] = sensor_summary

    lo_s = hi_s = None
    if complete_kept:
        lo_s = bounds[min(complete_kept)] / 1e9
        hi_s = bounds[max(complete_kept) + 1] / 1e9
    sampler = _sampler_summary(a.sampler, lo_s, hi_s)
    dram = _dram_timeline_summary(
        getattr(a, "dram_timeline", None), bounds, bins, complete_kept, bin_busy_iv
    )
    if dram.get("available") and complete_kept:
        summary["dram"] = dram
    report = {
        "prefix": a.prefix,
        "files": files,
        "params": {
            "qsa": a.qsa,
            "marker": a.marker,
            "marker_count": a.marker_count,
            "tokens": a.tokens,
            "decode": a.decode,
            "keep_last": a.keep_last,
        },
        "clock": {
            "anchor_lo_s": bounds[0] / 1e9 if bounds else None,
            "anchor_hi_s": bounds[-1] / 1e9 if bounds else None,
            "window_lo_s": lo_s,
            "window_hi_s": hi_s,
        },
        "summary": summary,
        "bins": bins,
        "sampler": sampler,
        "dram": dram,
    }

    if a.bins_tsv:
        cols = [
            "bin",
            "kept",
            "complete",
            "n_kv",
            "wall_ms",
            "kernel_ms",
            "copy_ms",
            "gpu_busy_ms",
            "host_gap_ms",
            "idle_api_ms",
            "idle_host_ms",
            "kernel_calls",
            "copy_calls",
            "hip_api_calls",
        ]
        sensor_cols = [k for k in SENSOR_BIN_KEYS if any(k in b for b in bins)]
        if sensor_cols:
            cols += (["sensor_n"] if any("sensor_n" in b for b in bins) else []) + sensor_cols
        if dram.get("available"):
            cols += [
                "dram_raw_bytes",
                "dram_net_bytes",
                "dram_net_gbps",
                "dram_busy_net_bytes",
                "dram_busy_gbps",
                "dram_gap_net_bytes",
                "dram_gap_gbps",
            ]
        with open(a.bins_tsv, "w") as fh:
            fh.write("\t".join(cols) + "\n")
            for row in bins:
                fh.write(
                    "\t".join(
                        ""
                        if row.get(c) is None
                        else (f"{row[c]:.3f}" if isinstance(row[c], float) else str(row[c]))
                        for c in cols
                    )
                    + "\n"
                )

    if a.json_out:
        Path(a.json_out).write_text(json.dumps(report, indent=1))

    if a.json:
        print(json.dumps(report, indent=1))
        return

    s = summary
    print(f"# host-stage timeline {a.prefix}")
    print("# files: " + " ".join(f"{k}={os.path.basename(v)}" for k, v in sorted(files.items())))
    print(
        f"# params: qsa={a.qsa} marker={a.marker or '-'} marker_count={a.marker_count} "
        f"tokens={a.tokens} decode={int(a.decode)} keep_last={a.keep_last}"
    )
    print(
        f"# bins: {s['n_bins']} total, kept={s['n_kept']}, complete_wall={s['n_complete_kept']} "
        f"({s['unit']})"
    )
    if s["n_complete_kept"]:
        m = s["measured"]
        print(
            f"measured complete bins ({s['n_complete_kept']}): "
            f"wall {m['wall_ms']['mean']:.2f} ms "
            f"(median {m['wall_ms']['median']:.2f}, range {m['wall_ms']['min']:.2f}-{m['wall_ms']['max']:.2f})"
        )
        print(
            f"  kernel_sum {m['kernel_ms']['mean']:.2f} | copy_sum {m['copy_ms']['mean']:.2f} "
            f"| gpu_busy_union {m['gpu_busy_ms']['mean']:.2f} | "
            f"host_gap {m['host_gap_ms']['mean']:.2f} ms "
            f"({100.0 * m['host_gap_frac']:.2f}% of wall; median {m['host_gap_ms']['median']:.2f})"
        )
        print(
            f"  idle_api {m['idle_api_ms']['mean']:.2f} | idle_host_outside_hip_api "
            f"{m['idle_host_ms']['mean']:.2f} | kernels/bin {m['kernel_calls']['mean']:.1f} "
            f"| hip_api_calls/bin {m['hip_api_calls']['mean']:.1f}"
        )
        if "sensors" in m:
            bits = []
            for key, label, nd in (
                ("sclk_mhz", "sclk", 0),
                ("gpu_power_w", "PPT", 1),
                ("gpu_temp_c", "gpuT", 1),
                ("cpu_temp_c", "cpuT", 1),
                ("cpu_freq_mhz", "cpuF", 0),
            ):
                v = m["sensors"].get(key)
                if v:
                    bits.append(
                        f"{label} mean {v['mean']:.{nd}f} ({v['min']:.{nd}f}-{v['max']:.{nd}f})"
                    )
            if bits:
                print("  phase sensors/bin: " + " | ".join(bits))
        if s["kernel_classes"]:
            print(
                "  kernel classes/bin ms: "
                + " ".join(f"{k}={v:.2f}" for k, v in s["kernel_classes"].items())
            )
        if s["copy_directions"]:
            print(
                "  copy directions/bin ms: "
                + " ".join(f"{k}={v:.2f}" for k, v in s["copy_directions"].items())
            )
        print("  top HIP API (ms/bin, calls/bin):")
        if not s["hip_api"]:
            print("    (no hip_api trace; kernel-only mode)")
        for i, (fn, v) in enumerate(s["hip_api"].items()):
            if i >= a.top_api:
                break
            print(f"    {fn:32s} {v['ms_per_bin']:9.3f} ms  {v['calls_per_bin']:9.1f} calls")

    if not sampler.get("available"):
        print(f"# sampler: {sampler.get('reason', 'unavailable')}")
    elif not sampler.get("aligned"):
        print(f"# sampler: {sampler.get('reason')}")
    else:
        cpu = sampler["cpu"]
        print(
            f"# host sampler window: {sampler['window_s']:.3f} s "
            f"({sampler['n_samples']} samples, interval {sampler.get('interval_s')} s)"
        )
        print(
            f"  cpu: total {cpu['total_s']:.3f} s (user {cpu['user_s']:.3f}, sys {cpu['sys_s']:.3f}) "
            f"util {cpu['util']:.2f} CPU"
        )
        if cpu["top_threads"]:
            print(
                "    threads: "
                + " ".join(
                    f"{th['comm']}[{th['tid']}]={th['user_s'] + th['sys_s']:.3f}s"
                    for th in cpu["top_threads"]
                )
            )
        faults = sampler["faults"]
        dur = sampler["window_s"] or 1.0
        print(
            f"  faults: minflt {faults['minflt']} ({faults['minflt'] / dur:.1f}/s) "
            f"majflt {faults['majflt']} ({faults['majflt'] / dur:.1f}/s)"
        )
        io = sampler["io"]
        print(
            f"  io: read_bytes {_fmt_bytes(io['read_bytes'])} "
            f"({_fmt_bytes(io['read_bytes'] / dur)}/s) "
            f"rchar {_fmt_bytes(io['rchar'])} syscr {io['syscr']} syscw {io['syscw']}"
        )
        rss = sampler.get("rss")
        if rss:
            print(
                f"  rss: start {_fmt_bytes(rss['start_bytes'])} end {_fmt_bytes(rss['end_bytes'])} "
                f"peak {_fmt_bytes(rss['peak_bytes'])} mean {_fmt_bytes(rss['mean_bytes'])}"
            )
        for path, v in (sampler.get("gguf_rss") or {}).items():
            print(
                f"  gguf_rss[{os.path.basename(path)}]: start {_fmt_bytes(v['start_bytes'])} "
                f"end {_fmt_bytes(v['end_bytes'])} peak {_fmt_bytes(v['peak_bytes'])} "
                f"mean {_fmt_bytes(v['mean_bytes'])}"
            )
        sclk = sampler.get("sclk")
        if sclk:
            print(
                f"  sclk: n={sclk['n']} mean {sclk['mean_mhz']:.0f} median {sclk['median_mhz']:.0f} "
                f"min {sclk['min_mhz']} max {sclk['max_mhz']} MHz"
            )
        sensors = sampler.get("sensors")
        if sensors:
            clocks = ("sclk_mhz", "mclk_mhz", "fclk_mhz", "socclk_mhz", "dcefclk_mhz")
            parts = [
                f"{k.removesuffix('_mhz')} {sensors[k]['mean']:.0f}/"
                f"{sensors[k]['min']:.0f}/{sensors[k]['max']:.0f}"
                for k in clocks
                if k in sensors
            ]
            if parts:
                print("  clocks MHz (mean/min/max): " + " ".join(parts))
            for key, label, nd in (
                ("gpu_temp_c", "gpuT", 1),
                ("gpu_power_w", "PPT", 1),
                ("cpu_temp_c", "cpuT", 1),
                ("cpu_freq_mhz", "cpuF", 0),
                ("cpu_freq_max_mhz", "cpuFmax", 0),
            ):
                v = sensors.get(key)
                if v:
                    print(
                        f"  {label}: mean {v['mean']:.{nd}f} median {v['median']:.{nd}f} "
                        f"min {v['min']:.{nd}f} max {v['max']:.{nd}f} {v['unit']}"
                    )
    if dram.get("available"):

        def _fnum(v, nd=2):
            return "-" if v is None else f"{float(v):.{nd}f}"

        print(
            f"# dram timeline: group={dram.get('group')} interval={dram.get('interval_s')} s "
            f"idle={_fnum(dram.get('idle_combined_gbps'))} GB/s "
            f"window={_fnum(dram.get('window_s'), 3)} s"
        )
        print(
            f"  net {_fnum(dram.get('net_gbps'))} GB/s ({dram.get('net_bytes')} B, "
            f"{dram.get('net_bytes_per_bin')} B/{'token' if a.decode else 'ubatch'}); "
            f"GPU busy {_fnum(dram.get('busy_gbps'))} GB/s over "
            f"{_fnum(dram.get('busy_seconds'), 3)} s, "
            f"host gap {_fnum(dram.get('gap_gbps'))} GB/s over "
            f"{_fnum(dram.get('gap_seconds'), 3)} s "
            f"(gap byte fraction {dram.get('gap_byte_fraction')})"
        )
    elif getattr(a, "dram_timeline", None):
        print(f"# dram timeline: {dram.get('reason', 'unavailable')}")


if __name__ == "__main__":
    main()
