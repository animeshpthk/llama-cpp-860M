#!/usr/bin/env python3
"""Align whole-process sysfs power/clock/thermal samples to server request phases.

What: reads `sys-server-*.json` (ClockSampler samples with `started_mono`),
`server-*.jsonl` (rows with `t0_mono`/`t1_mono` added by `run.py server`), and
reports mean/median/min/max of GPU clocks/PPT/temp and CPU temp/frequency over
whole run, request windows, and approximate prompt/decode phases derived from
the response `prompt_ms`/`predicted_ms` anchored at request end. Idle samples
outside every request window are reported separately.

Why: phase-attribute the shared 65 W package/power/thermal state and DPM clocks
instead of quoting only a whole-process mean (which is diluted by model load
and idle gaps). These are diagnostic values, never a normalization gate.

Usage:
  bench/tools/phase_power.py --sys SYS.json --jsonl SERVER.jsonl [--json-out F]
  bench/tools/phase_power.py --sys SYS.json --jsonl SERVER.jsonl --by-rep

Requires a run produced after 2026-12-22 (`sys` has `started_mono`, JSONL rows
have `t0_mono`/`t1_mono`). Phase boundaries are client-wall/response-timing
approximations, not synchronized server source timestamps; short phases may
have zero or one 0.5 s sample. See `run.py server`, `bench/tools/host_profile.py`
(per-bin host sensors), and `bench/docs/PROFILING.md`.

Not for: e2e throughput, precise per-kernel power, or old artifacts lacking the
monotonic fields (it fails loudly rather than guessing an alignment).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

KEYS = (
    "sclk_mhz",
    "mclk_mhz",
    "fclk_mhz",
    "socclk_mhz",
    "dcefclk_mhz",
    "gpu_temp_c",
    "gpu_power_w",
    "cpu_temp_c",
    "cpu_freq_mhz",
    "cpu_freq_max_mhz",
)


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _summ(samples: list[dict], lo: float, hi: float) -> dict:
    out = {}
    if hi <= lo:
        return {"n": 0, "window_s": 0.0, "metrics": out}
    in_window = [s for s in samples if lo <= _num(s.get("abs_t")) < hi]
    for key in KEYS:
        vals = [v for s in in_window if (v := _num(s.get(key))) is not None]
        if not vals:
            continue
        out[key] = {
            "n": len(vals),
            "mean": round(statistics.mean(vals), 3),
            "median": round(statistics.median(vals), 3),
            "min": round(min(vals), 3),
            "max": round(max(vals), 3),
        }
    return {"n": len(in_window), "window_s": round(hi - lo, 4), "metrics": out}


def _merge(ivs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    ivs = sorted((lo, hi) for lo, hi in ivs if hi > lo)
    out: list[tuple[float, float]] = []
    for lo, hi in ivs:
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def _union_summary(samples: list[dict], intervals: list[tuple[float, float]]) -> dict:
    merged = _merge(intervals)
    win = sum(hi - lo for lo, hi in merged)
    if win <= 0:
        return {"n": 0, "window_s": 0.0, "metrics": {}}
    per_key: dict[str, list[float]] = {k: [] for k in KEYS}
    n = 0
    for s in samples:
        t = _num(s.get("abs_t"))
        if t is None or not any(lo <= t < hi for lo, hi in merged):
            continue
        n += 1
        for k in KEYS:
            v = _num(s.get(k))
            if v is not None:
                per_key[k].append(v)
    metrics = {}
    for k, vals in per_key.items():
        if vals:
            metrics[k] = {
                "n": len(vals),
                "mean": round(statistics.mean(vals), 3),
                "median": round(statistics.median(vals), 3),
                "min": round(min(vals), 3),
                "max": round(max(vals), 3),
            }
    return {"n": n, "window_s": round(win, 4), "metrics": metrics}


def _print_row(label: str, rec: dict) -> None:
    m = rec.get("metrics") or {}
    if not m:
        print(
            f"{label:12s} n={rec.get('n', 0):4d} win={rec.get('window_s', 0):6.2f}s  (no samples)"
        )
        return
    bits = []
    for key, lab, nd in (
        ("sclk_mhz", "sclk", 0),
        ("gpu_power_w", "PPT", 1),
        ("gpu_temp_c", "gpuT", 1),
        ("cpu_temp_c", "cpuT", 1),
        ("cpu_freq_mhz", "cpuF", 0),
    ):
        v = m.get(key)
        if v:
            bits.append(f"{lab} {v['mean']:.{nd}f} [{v['min']:.{nd}f}-{v['max']:.{nd}f}]")
    print(
        f"{label:12s} n={rec.get('n', 0):4d} win={rec.get('window_s', 0):6.2f}s  "
        + " | ".join(bits)
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase-aligned power/clock/thermal report")
    ap.add_argument("--sys", required=True, help="sys-server-*.json")
    ap.add_argument("--jsonl", required=True, help="server-*.jsonl with t0_mono/t1_mono")
    ap.add_argument("--json-out", help="write JSON report")
    ap.add_argument("--by-rep", action="store_true", help="print one line per request row")
    a = ap.parse_args()

    try:
        sys_data = json.loads(Path(a.sys).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: cannot read --sys {a.sys}: {exc}", file=sys.stderr)
        return 2
    started = _num(sys_data.get("started_mono"))
    if started is None:
        print(
            "error: --sys lacks started_mono (old artifact); rerun run.py server with the "
            "updated ClockSampler before using phase_power",
            file=sys.stderr,
        )
        return 2
    samples = []
    for s in sys_data.get("samples") or []:
        rel = _num(s.get("t"))
        if rel is not None:
            samples.append({**s, "abs_t": started + rel})
    samples.sort(key=lambda s: s["abs_t"])
    if not samples:
        print("error: --sys has no samples", file=sys.stderr)
        return 2

    rows = []
    try:
        with Path(a.jsonl).open() as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: cannot read --jsonl {a.jsonl}: {exc}", file=sys.stderr)
        return 2
    if not rows:
        print("error: --jsonl has no rows", file=sys.stderr)
        return 2

    req_ivs = []
    prompt_ivs = []
    decode_ivs = []
    per_row = []
    for i, r in enumerate(rows):
        t0 = _num(r.get("t0_mono"))
        t1 = _num(r.get("t1_mono"))
        if t0 is None or t1 is None or t1 <= t0:
            print(
                f"error: --jsonl row {i + 1} lacks valid t0_mono/t1_mono "
                "(old artifact; rerun with updated run.py server)",
                file=sys.stderr,
            )
            return 2
        p_ms = _num(r.get("prompt_ms")) or 0.0
        d_ms = _num(r.get("predicted_ms")) or 0.0
        decode_start = max(t0, t1 - d_ms / 1000.0)
        prompt_start = max(t0, decode_start - p_ms / 1000.0)
        req_ivs.append((t0, t1))
        prompt_ivs.append((prompt_start, decode_start))
        decode_ivs.append((decode_start, t1))
        per_row.append(
            {
                "row": i + 1,
                "stream": r.get("stream"),
                "rep": r.get("rep"),
                "t0_mono": t0,
                "t1_mono": t1,
                "prompt_window": [round(prompt_start, 6), round(decode_start, 6)],
                "decode_window": [round(decode_start, 6), round(t1, 6)],
                "request": _summ(samples, t0, t1),
                "prompt": _summ(samples, prompt_start, decode_start),
                "decode": _summ(samples, decode_start, t1),
            }
        )

    req_union = _merge(req_ivs)
    idle_ivs = []
    if req_union:
        cursor = samples[0]["abs_t"]
        for lo, hi in req_union:
            if lo > cursor:
                idle_ivs.append((cursor, lo))
            cursor = max(cursor, hi)
        if samples[-1]["abs_t"] > cursor:
            idle_ivs.append((cursor, samples[-1]["abs_t"]))
    report = {
        "sys": a.sys,
        "jsonl": a.jsonl,
        "started_mono": started,
        "n_samples": len(samples),
        "n_requests": len(rows),
        "window": {
            "lo": samples[0]["abs_t"],
            "hi": samples[-1]["abs_t"],
            "whole": _summ(samples, samples[0]["abs_t"], samples[-1]["abs_t"] + 1e-9),
        },
        "request_union": _union_summary(samples, req_union),
        "prompt_union": _union_summary(samples, prompt_ivs),
        "decode_union": _union_summary(samples, decode_ivs),
        "idle_union": _union_summary(samples, idle_ivs),
        "rows": per_row,
        "note": (
            "phase boundaries approximate: request=[t0_mono,t1_mono]; decode starts at "
            "t1-predicted_ms, prompt at decode_start-prompt_ms; 0.5 s sampling can miss "
            "short phases; diagnostic only, not a normalization gate"
        ),
    }
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(report, indent=2) + "\n")

    print(f"# phase_power sys={a.sys} jsonl={a.jsonl}")
    print(
        f"# samples={len(samples)} requests={len(rows)} "
        f"interval={sys_data.get('interval_s')}s whole_window={samples[-1]['abs_t'] - samples[0]['abs_t']:.2f}s"
    )
    _print_row("whole", report["window"]["whole"])
    _print_row("request", report["request_union"])
    _print_row("prompt", report["prompt_union"])
    _print_row("decode", report["decode_union"])
    _print_row("idle", report["idle_union"])
    if a.by_rep:
        for rec in per_row:
            print(f"--- row {rec['row']} stream={rec['stream']} rep={rec['rep']}")
            _print_row("request", rec["request"])
            _print_row("prompt", rec["prompt"])
            _print_row("decode", rec["decode"])
    print(f"# {report['note']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
