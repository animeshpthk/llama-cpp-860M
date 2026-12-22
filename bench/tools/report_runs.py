#!/usr/bin/env python3
"""Canonical run / paired comparison report over bench/run.py artifacts.

What: reads `$BENCH_ROOT/results/runs/<tag>/summary.tsv` plus server JSONL,
spec-profile, GTT and log artifacts, normalises the metric, and reports paired
delta directions, spread, digests, GTT, graph reallocs and automatic guards.
It also decodes a `summary.tsv` row written by `run.py b pair`.

When: after any A/B block or before writing a result/verdict table; use it to
catch a paper metric (e.g. server wall t/s on a deep prompt), a digest mismatch,
a chunked GTT peak, a graph realloc or a missing arm before claiming a delta.
No GPU is used and the report is read-only.

Usage:
    bench/tools/report_runs.py show TAG [TAG ...] [--metric auto]
    bench/tools/report_runs.py pair TAG [--metric auto]
    bench/tools/report_runs.py pair --a TAG_A [--a TAG_A2] --b TAG_B [--b TAG_B2]
    bench/tools/report_runs.py pair TAG --json-out /tmp/report.json --strict

Not for: measuring throughput or replacing `run.py`; it only summarises
artifacts already produced through `bench/run.py`.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benv

NOTE_KEY = re.compile(r"(?:(?<=\s)|^)([A-Za-z_][A-Za-z0-9_]*)=")
GTT_NOTE = re.compile(r"gtt_(base|peak|tail)=([0-9.]+)(MiB|GiB|B)", re.I)
SYS_SCLK = re.compile(r"sclk\s+([0-9.]+)/([0-9.]+)MHz")
SYS_GPU_T = re.compile(r"gpuT\s+([0-9.]+)/([0-9.]+)C")
SYS_PPT = re.compile(r"PPT\s+([0-9.]+)/([0-9.]+)W")
SYS_CPU_T = re.compile(r"cpuT\s+([0-9.]+)/([0-9.]+)C")
SYS_CPU_F = re.compile(r"cpuF\s+([0-9.]+)/([0-9.]+)MHz")
SYS_CPU_FMAX = re.compile(r"cpuFmax\s+([0-9.]+)/([0-9.]+)MHz")
REALLOC = re.compile(r"graph reallocs\s*=\s*(\d+)\s*/\s*(\d+)")
DRAFT_ACCEPT = re.compile(
    r"draft acceptance\s*=\s*([0-9.]+)\s*\(\s*(\d+)\s+accepted\s*/\s*(\d+)\s+generated\)"
)
ACCEPT_LINE = re.compile(r"accepted_draft_tokens\s*=\s*(\d+).*rejected_draft_tokens\s*=\s*(\d+)")
OOM = re.compile(
    r"out of memory|ggml_backend_cuda_buffer_type_alloc_buffer|alloc_buffer: failed|"
    r"CUDA error: out of memory|HIP.*failed.*alloc",
    re.I,
)
EMPTY_DIGEST = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

METRICS = {
    "auto",
    "value",
    "decode_tps",
    "decode_tps_mean",
    "wall_tps",
    "prefill_tps",
    "draft_acceptance",
    "prompt_ms",
    "predicted_ms",
    "draft_n",
    "draft_n_accepted",
}


def _num(text: str | None) -> float | None:
    if text is None:
        return None
    try:
        value = float(str(text).strip())
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _int(text: str | None) -> int | None:
    v = _num(text)
    return int(v) if v is not None else None


def _mib(value: float, unit: str) -> float:
    u = unit.lower()
    if u == "gib":
        return value * 1024.0
    if u == "b":
        return value / 1024.0**2
    return value


def parse_note(note: str) -> dict[str, str]:
    """Parse `key=value` assignments from a summary note.

    Values may contain spaces (e.g. the trailing `sys=...` block); a value ends
    at the next whitespace-preceded `key=` assignment.
    """
    matches = list(NOTE_KEY.finditer(note))
    out: dict[str, str] = {}
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(note)
        out[m.group(1)] = note[start:end].strip()
    return out


@dataclass
class RunData:
    tag: str
    run_dir: Path
    row: dict[str, str]
    index: int = 0
    metric: str = "value"
    metric_value: float | None = None
    metric_sd: float | None = None
    values: dict[str, float] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)
    digest: str | None = None
    digest_field: str | None = None
    gtt: dict[str, float] = field(default_factory=dict)
    reallocs: tuple[int, int] | None = None
    sysfs: dict[str, float] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @property
    def kind(self) -> str:
        return self.row.get("kind", "")

    @property
    def shape(self) -> str:
        return self.row.get("shape", "")

    @property
    def device(self) -> str:
        return self.row.get("device", "")

    @property
    def reps(self) -> int | None:
        return _int(self.row.get("reps"))

    def label(self) -> str:
        return self.tag if self.index == 0 else f"{self.tag}[{self.index}]"

    def to_dict(self) -> dict:
        return {
            "tag": self.tag,
            "label": self.label(),
            "dir": str(self.run_dir),
            "kind": self.kind,
            "shape": self.shape,
            "device": self.device,
            "reps": self.reps,
            "metric": self.metric,
            "metric_value": self.metric_value,
            "metric_sd": self.metric_sd,
            "values": self.values,
            "digest": self.digest,
            "digest_field": self.digest_field,
            "gtt": self.gtt,
            "graph_reallocs": self.reallocs,
            "sysfs": self.sysfs,
            "artifacts": self.artifacts,
            "warnings": self.warnings,
            "failures": self.failures,
            "sha": self.row.get("sha"),
            "sclk": self.row.get("sclk"),
            "note": self.row.get("note"),
        }


def load_summary_rows(run_dir: Path) -> list[dict[str, str]]:
    path = run_dir / "summary.tsv"
    if not path.is_file():
        return []
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _read_jsonl(paths: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        try:
            with path.open() as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(row, dict):
                        rows.append(row)
        except OSError:
            continue
    return rows


def _parse_server_rows(data: RunData, rows: list[dict]) -> None:
    if not rows:
        return
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    means: dict[str, list[float]] = {}
    digests: list[tuple[str, str]] = []
    reps: set[int] = set()
    for r in rows:
        for key in (
            "predicted_n",
            "predicted_ms",
            "predicted_per_second",
            "prompt_n",
            "prompt_ms",
            "prompt_per_second",
            "draft_n",
            "draft_n_accepted",
            "wall_s",
            "round_wall_s",
            "round_latency_max_s",
        ):
            v = _num(r.get(key))
            if v is not None:
                sums[key] = sums.get(key, 0.0) + v
                counts[key] = counts.get(key, 0) + 1
                if key.endswith("_per_second") or key in ("wall_s", "round_wall_s"):
                    means.setdefault(key, []).append(v)
        if r.get("rep") is not None:
            with contextlib.suppress(TypeError, ValueError):
                reps.add(int(r["rep"]))
        for fld in ("message_sha256", "tokens_sha256", "content_sha256"):
            val = r.get(fld)
            if isinstance(val, str) and val and val != EMPTY_DIGEST:
                digests.append((fld, val))
    if not sums:
        return

    def put(name: str, value: float | None) -> None:
        if value is not None and math.isfinite(value):
            data.values[name] = value

    if sums.get("predicted_ms", 0) > 0:
        put("decode_tps", 1000.0 * sums.get("predicted_n", 0.0) / sums["predicted_ms"])
    if means.get("predicted_per_second"):
        put("decode_tps_mean", statistics.mean(means["predicted_per_second"]))
    if sums.get("prompt_ms", 0) > 0:
        put("prefill_tps", 1000.0 * sums.get("prompt_n", 0.0) / sums["prompt_ms"])
    if sums.get("predicted_ms") is not None and counts.get("predicted_ms"):
        put("predicted_ms", sums["predicted_ms"] / counts["predicted_ms"])
    if sums.get("prompt_ms") is not None and counts.get("prompt_ms"):
        put("prompt_ms", sums["prompt_ms"] / counts["prompt_ms"])
    if sums.get("draft_n", 0) > 0:
        put("draft_acceptance", sums.get("draft_n_accepted", 0.0) / sums["draft_n"])
    if sums.get("draft_n") is not None:
        put("draft_n", sums["draft_n"])
        put("draft_n_accepted", sums.get("draft_n_accepted", 0.0))
    if means.get("round_latency_max_s"):
        put("latency_max_s", max(means["round_latency_max_s"]))
    if reps:
        put("reps_rows", float(len(reps)))
    # Summary `value` for server is wall throughput over the request duration
    # (includes prompt phases). Keep it explicit; decode_tps is the timing-derived
    # decode-only metric.
    wall_tps = _num(data.row.get("value"))
    if wall_tps is not None:
        data.values["wall_tps"] = wall_tps
    if data.values.get("decode_tps") is None and data.values.get("decode_tps_mean") is None:
        data.failures.append("server JSONL has no decode timing")
    if digests:
        # Prefer message_sha256 (chat/greedy) over tokens_sha256/content_sha256.
        order = {"message_sha256": 0, "tokens_sha256": 1, "content_sha256": 2}
        digests.sort(key=lambda x: order.get(x[0], 9))
        data.digest_field, data.digest = digests[0]
        unique = {d for _, d in digests}
        if len(unique) > 1:
            data.failures.append(f"multiple digests within run: {len(unique)}")


def _parse_artifacts(data: RunData) -> None:
    d = data.run_dir
    notes = data.notes
    # JSONL request rows (server).
    jsonl_paths = sorted(d.glob("server-*.jsonl"))
    if jsonl_paths:
        data.artifacts["jsonl"] = str(jsonl_paths[0])
        _parse_server_rows(data, _read_jsonl(jsonl_paths))
    # Spec-profile: add aggregate draft/acceptance and timings if JSONL is absent.
    spec_paths = sorted(d.glob("spec-profile-*.json"))
    if spec_paths:
        data.artifacts["spec_profile"] = str(spec_paths[0])
        try:
            spec = json.loads(spec_paths[0].read_text())
        except (OSError, json.JSONDecodeError):
            spec = {}
        derived = spec.get("derived") or {}
        if derived:
            dt = _num(derived.get("decode_tps_from_timings"))
            if dt is not None:
                data.values.setdefault("decode_tps", dt)
            ratios = _num(derived.get("draft_acceptance_ratio"))
            if ratios is not None:
                data.values.setdefault("draft_acceptance", ratios)
        for req in spec.get("requests") or []:
            if data.digest is None:
                for fld in ("message_sha256", "tokens_sha256", "content_sha256"):
                    val = req.get(fld)
                    if isinstance(val, str) and val and val != EMPTY_DIGEST:
                        data.digest_field, data.digest = fld, val
                        break
        if not data.values.get("draft_acceptance"):
            for st in spec.get("spec_stats") or []:
                gen = _num(st.get("gen_tokens"))
                acc = _num(st.get("acc_tokens"))
                if gen:
                    data.values["draft_acceptance"] = (acc or 0.0) / gen
                    break
    # GTT trace is the exact sysfs source; note is fallback.
    gtt_paths = sorted(d.glob("gtt-trace-*.json"))
    if gtt_paths:
        data.artifacts["gtt_trace"] = str(gtt_paths[0])
        try:
            gtt = json.loads(gtt_paths[0].read_text())
        except (OSError, json.JSONDecodeError):
            gtt = {}
        for key, out in (
            ("baseline_bytes", "base_mib"),
            ("peak_bytes", "peak_mib"),
            ("tail_median_bytes", "tail_mib"),
            ("total_bytes", "total_mib"),
        ):
            v = _num(gtt.get(key))
            if v is not None:
                data.gtt[out] = v / 1024.0**2
    for mm in GTT_NOTE.finditer(notes.get("note", "")):
        which, val, unit = mm.group(1).lower(), float(mm.group(2)), mm.group(3)
        data.gtt.setdefault(f"{which}_mib", _mib(val, unit))
    if "peak_mib" in data.gtt and "total_mib" in data.gtt:
        data.gtt["headroom_mib"] = data.gtt["total_mib"] - data.gtt["peak_mib"]
        if data.gtt["headroom_mib"] < 0:
            data.failures.append("GTT peak exceeds total")
    # Log: graph reallocs, OOM, acceptance fallback.
    log_paths = sorted(d.glob("*.log"))
    log_text = ""
    for path in log_paths:
        try:
            text = path.read_text(errors="ignore")
        except OSError:
            continue
        if "graph reallocs" in text or "llama-server" in text or "llama-bench" in text:
            data.artifacts.setdefault("log", str(path))
            log_text += "\n" + text
    if log_text:
        matches = [(int(a), int(b)) for a, b in REALLOC.findall(log_text)]
        if matches:
            data.reallocs = (sum(a for a, _ in matches), sum(b for _, b in matches))
            if data.reallocs != (0, 0):
                data.failures.append(f"graph reallocs {data.reallocs[0]}/{data.reallocs[1]}")
        if OOM.search(log_text):
            data.failures.append("OOM allocation failure in log")
        if data.values.get("draft_acceptance") is None:
            m = DRAFT_ACCEPT.search(log_text)
            if m:
                data.values["draft_acceptance"] = float(m.group(1))
                data.values["draft_n_accepted"] = float(m.group(2))
                data.values["draft_n"] = float(m.group(3))
            else:
                acc = ACCEPT_LINE.search(log_text)
                if acc:
                    a, b = int(acc.group(1)), int(acc.group(2))
                    if a + b:
                        data.values["draft_acceptance"] = a / (a + b)
    # sys= in note or sys JSON summary.
    sys_text = notes.get("sys", "")
    for key, rx in (
        ("sclk_mean", SYS_SCLK),
        ("gpu_temp_max", SYS_GPU_T),
        ("ppt_max", SYS_PPT),
        ("cpu_temp_max", SYS_CPU_T),
        ("cpu_freq_mean", SYS_CPU_F),
        ("cpu_freq_max_mean", SYS_CPU_FMAX),
    ):
        m = rx.search(sys_text)
        if m:
            data.sysfs[key] = float(m.group(1) if key.endswith("mean") else m.group(2))
    if not data.sysfs:
        sys_paths = sorted(d.glob("sys-*.json"))
        if sys_paths:
            data.artifacts["sys"] = str(sys_paths[0])
            try:
                sys_json = json.loads(sys_paths[0].read_text())
            except (OSError, json.JSONDecodeError):
                sys_json = {}
            summary = sys_json.get("summary") or {}
            for key in ("sclk_mean", "sclk_max", "gpu_temp_max", "ppt_max", "cpu_temp_max"):
                v = _num(summary.get(key))
                if v is not None:
                    data.sysfs[key] = v
    if not data.digest and notes.get("digest"):
        data.digest_field, data.digest = "note", notes["digest"]


def select_metric(data: RunData, metric: str) -> None:
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; choose from {sorted(METRICS)}")
    if metric == "auto":
        if data.kind == "server":
            metric = "decode_tps" if data.values.get("decode_tps") is not None else "value"
        else:
            metric = "value"
    data.metric = metric
    if metric == "value":
        if data.kind == "pair":
            data.metric_value = None
            return
        data.metric_value = _num(data.row.get("value"))
        data.metric_sd = _num(data.row.get("sd"))
        if data.metric_value is None:
            data.failures.append("summary value is not numeric")
        return
    val = data.values.get(metric)
    if val is None:
        data.failures.append(f"metric {metric} unavailable")
        data.metric_value = None
    else:
        data.metric_value = val
    data.metric_sd = None


def load_run(tag: str, root: Path, row: dict[str, str], index: int, metric: str) -> RunData:
    run_dir = root / tag
    note = row.get("note", "")
    data = RunData(tag=tag, run_dir=run_dir, row=row, index=index)
    data.notes = parse_note(note)
    data.notes["note"] = note
    _parse_artifacts(data)
    select_metric(data, metric)
    if data.kind == "server":
        if data.values.get("wall_tps") is not None and data.metric == "wall_tps":
            data.metric_value = data.values["wall_tps"]
        # Surface the classic server summary trap: value includes prompt wall.
        wall = data.values.get("wall_tps")
        dec = data.values.get("decode_tps")
        if data.metric == "value" and wall is not None and dec is not None and wall < 0.5 * dec:
            data.warnings.append(
                f"summary value {wall:.2f} is wall t/s (includes prompt); decode_tps={dec:.2f}"
            )
    if not data.notes.get("shape") and data.kind in ("abs", "pair", "server"):
        pass
    return data


def _select_rows(rows: list[dict], shape: str | None, kind: str | None) -> list[dict]:
    out = []
    for r in rows:
        if shape and shape not in r.get("shape", ""):
            continue
        if kind and kind != r.get("kind", ""):
            continue
        out.append(r)
    return out


def load_tag_rows(
    tag: str,
    root: Path,
    *,
    shape: str | None = None,
    kind: str | None = None,
    metric: str = "auto",
) -> list[RunData]:
    run_dir = root / tag
    rows = load_summary_rows(run_dir)
    rows = _select_rows(rows, shape, kind)
    if not rows:
        raise FileNotFoundError(
            f"no summary row for {tag!r} under {run_dir} (shape={shape!r}, kind={kind!r})"
        )
    return [load_run(tag, root, r, i, metric) for i, r in enumerate(rows)]


def parse_pair_row(data: RunData) -> dict:
    """Decode a `run.py b pair` row: value=A1,A2 sd=B1,B2."""
    raw_a = data.row.get("value", "")
    raw_b = data.row.get("sd", "")
    ma = re.match(r"A=([-0-9.eE+]+),([-0-9.eE+]+)", raw_a)
    mb = re.match(r"B=([-0-9.eE+]+),([-0-9.eE+]+)", raw_b)
    if not ma or not mb:
        raise ValueError(f"{data.tag}: not a run.py b pair row (value={raw_a!r} sd={raw_b!r})")
    a = [float(ma.group(1)), float(ma.group(2))]
    b = [float(mb.group(1)), float(mb.group(2))]
    deltas = [(bv / av - 1.0) * 100.0 if av else None for av, bv in zip(a, b, strict=True)]
    valid = [d for d in deltas if d is not None]
    return {
        "label": data.tag,
        "mode": "b-pair-row",
        "metric": "value",
        "a_values": a,
        "b_values": b,
        "a_mean": statistics.mean(a),
        "b_mean": statistics.mean(b),
        "deltas_pct": deltas,
        "mean_delta_pct": statistics.mean(valid) if valid else None,
        "all_positive": all(d > 0 for d in valid) if len(valid) == len(deltas) else False,
        "guards": list(data.failures),
        "warnings": list(data.warnings),
        "runs": [data.to_dict()],
    }


def compare_runs(a_runs: list[RunData], b_runs: list[RunData], label: str) -> dict:
    warnings: list[str] = []
    failures: list[str] = []
    if len(a_runs) != len(b_runs):
        failures.append(f"unpaired arm count: A={len(a_runs)} B={len(b_runs)}")
    pairs = min(len(a_runs), len(b_runs))
    if pairs < 1:
        failures.append("no paired runs")
    a_vals: list[float] = []
    b_vals: list[float] = []
    deltas: list[float] = []
    for i in range(pairs):
        a, b = a_runs[i], b_runs[i]
        if a.kind != b.kind:
            failures.append(f"pair{i + 1}: kind {a.kind!r} != {b.kind!r}")
        if a.shape != b.shape and a.kind != "pair":
            failures.append(f"pair{i + 1}: shape {a.shape!r} != {b.shape!r}")
        if a.device != b.device:
            failures.append(f"pair{i + 1}: device {a.device!r} != {b.device!r}")
        if a.metric != b.metric:
            failures.append(f"pair{i + 1}: metric {a.metric!r} != {b.metric!r}")
        if a.digest and b.digest and a.digest != b.digest:
            failures.append(f"pair{i + 1}: digest mismatch {a.digest[:12]} != {b.digest[:12]}")
        if a.digest is None or b.digest is None:
            warnings.append(f"pair{i + 1}: digest missing on one arm")
        av, bv = a.metric_value, b.metric_value
        if av is None or bv is None:
            failures.append(f"pair{i + 1}: metric missing ({av!r}, {bv!r})")
            continue
        a_vals.append(av)
        b_vals.append(bv)
        if av != 0:
            deltas.append((bv / av - 1.0) * 100.0)
        else:
            failures.append(f"pair{i + 1}: A metric is zero")
        # GTT peak delta is reported; large unpaired growth is a guard.
        ap = a.gtt.get("peak_mib")
        bp = b.gtt.get("peak_mib")
        if ap is not None and bp is not None and abs(bp - ap) > 1024:
            warnings.append(f"pair{i + 1}: GTT peak delta {bp - ap:+.1f} MiB")
    for run in [*a_runs, *b_runs]:
        for msg in run.failures:
            failures.append(f"{run.label()}: {msg}")
        for msg in run.warnings:
            warnings.append(f"{run.label()}: {msg}")
    mean_delta = statistics.mean(deltas) if deltas else None
    median_delta = statistics.median(deltas) if deltas else None
    return {
        "label": label,
        "mode": "tags",
        "metric": a_runs[0].metric if a_runs else None,
        "a_runs": [r.to_dict() for r in a_runs],
        "b_runs": [r.to_dict() for r in b_runs],
        "a_values": a_vals,
        "b_values": b_vals,
        "a_mean": statistics.mean(a_vals) if a_vals else None,
        "b_mean": statistics.mean(b_vals) if b_vals else None,
        "deltas_pct": deltas,
        "mean_delta_pct": mean_delta,
        "median_delta_pct": median_delta,
        "spread_pct": (max(deltas) - min(deltas)) if len(deltas) > 1 else None,
        "all_positive": all(d > 0 for d in deltas) if deltas else False,
        "guards": failures,
        "warnings": sorted(set(warnings)),
    }


def _fmt_val(v: float | None, digits: int = 2) -> str:
    if v is None:
        return "-"
    if abs(v) >= 10000:
        return f"{v:.0f}"
    return f"{v:.{digits}f}"


def _fmt_gtt(run: RunData) -> str:
    if not run.gtt:
        return "-"
    peak = run.gtt.get("peak_mib")
    total = run.gtt.get("total_mib")
    if peak is not None and total is not None:
        head = total - peak
        return f"{peak:.0f}/{total:.0f}MiB ({head:+.0f})"
    if peak is not None:
        return f"{peak:.0f}MiB"
    return "-"


def format_show(runs: list[RunData]) -> str:
    lines = []
    for r in runs:
        val = _fmt_val(r.metric_value)
        extra = f" sd={_fmt_val(r.metric_sd)}" if r.metric_sd is not None else ""
        extra += f" vals={r.metric_value:.3f}" if r.metric == "value" and r.kind == "pair" else ""
        vals = []
        for k in ("decode_tps", "wall_tps", "prefill_tps", "draft_acceptance"):
            if k in r.values and k != r.metric:
                vals.append(f"{k}={_fmt_val(r.values[k], 3)}")
        dig = r.digest[:12] if r.digest else "-"
        realloc = f"{r.reallocs[0]}/{r.reallocs[1]}" if r.reallocs else "-"
        line = (
            f"{r.label()}\t{r.kind}\t{r.device}\t{r.shape}\t{r.metric}={val}{extra}\t"
            f"digest={dig}\tGTT={_fmt_gtt(r)}\trealloc={realloc}"
        )
        if vals:
            line += "\t" + " ".join(vals)
        lines.append(line)
        for w in r.warnings:
            lines.append(f"  WARN  {r.label()}: {w}")
        for f in r.failures:
            lines.append(f"  FAIL  {r.label()}: {f}")
    return "\n".join(lines)


def format_pair(report: dict) -> str:
    lines = [
        f"PAIR {report['label']}  metric={report.get('metric')}  "
        f"A={_fmt_val(report.get('a_mean'), 3)}  B={_fmt_val(report.get('b_mean'), 3)}",
    ]
    a_vals = report.get("a_values")
    b_vals = report.get("b_values")
    deltas = report.get("deltas_pct") or []
    if a_vals and b_vals and len(a_vals) == len(b_vals):
        for i, (av, bv, d) in enumerate(zip(a_vals, b_vals, deltas, strict=True), 1):
            lines.append(f"  dir{i}: A={_fmt_val(av, 3)}  B={_fmt_val(bv, 3)}  delta={d:+.2f}%")
    if deltas:
        spread = report.get("spread_pct")
        spread_s = f"  spread={spread:.2f}pp" if spread is not None else ""
        median = report.get("median_delta_pct")
        median_s = f"{median:+.2f}%" if median is not None else "-"
        lines.append(
            f"  paired mean={report.get('mean_delta_pct'):+.2f}%  "
            f"median={median_s}{spread_s}  "
            f"all_positive={report.get('all_positive')}"
        )
    for key in ("a_runs", "b_runs", "runs"):
        for r in report.get(key, []) or []:
            if isinstance(r, dict):
                lab = r.get("label", r.get("tag"))
                lines.append(
                    f"  run {lab}: {r.get('kind')} {r.get('device')} {r.get('shape')} "
                    f"{r.get('metric')}={_fmt_val(r.get('metric_value'), 3)} "
                    f"digest={(r.get('digest') or '-')[:12]} GTT={r.get('gtt') or '-'}"
                )
    for w in report.get("warnings") or []:
        lines.append(f"  WARN  {w}")
    for f in report.get("guards") or []:
        lines.append(f"  FAIL  {f}")
    return "\n".join(lines)


def cmd_show(args: argparse.Namespace) -> int:
    root = (
        Path(args.root).expanduser() if args.root else benv.get_path("BENCH_ROOT") / "results/runs"
    )
    if args.root:
        root = Path(args.root).expanduser()
    runs: list[RunData] = []
    for tag in args.tags:
        try:
            runs.extend(
                load_tag_rows(tag, root, shape=args.shape, kind=args.kind, metric=args.metric)
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps({"runs": [r.to_dict() for r in runs]}, indent=2) + "\n"
        )
    print(format_show(runs))
    return 0


def cmd_pair(args: argparse.Namespace) -> int:
    root = (
        Path(args.root).expanduser() if args.root else benv.get_path("BENCH_ROOT") / "results/runs"
    )
    if args.tag:
        if args.a or args.b:
            print("error: pass either a pair TAG or --a/--b, not both", file=sys.stderr)
            return 2
        try:
            rows = load_tag_rows(
                args.tag, root, shape=args.shape, kind=args.kind, metric=args.metric
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if len(rows) != 1:
            print(
                f"error: pair TAG {args.tag!r} matched {len(rows)} summary rows; pass --shape/--kind",
                file=sys.stderr,
            )
            return 2
        if rows[0].kind == "pair":
            report = parse_pair_row(rows[0])
        else:
            print(
                f"error: {args.tag!r} is kind={rows[0].kind!r}, not a run.py b pair row",
                file=sys.stderr,
            )
            return 2
    else:
        if not args.a or not args.b or len(args.a) != len(args.b):
            print("error: pair needs one positional TAG or equal --a/--b lists", file=sys.stderr)
            return 2
        a_runs: list[RunData] = []
        b_runs: list[RunData] = []
        for tag in args.a:
            try:
                a_runs.extend(
                    load_tag_rows(tag, root, shape=args.shape, kind=args.kind, metric=args.metric)
                )
            except (FileNotFoundError, ValueError) as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
        for tag in args.b:
            try:
                b_runs.extend(
                    load_tag_rows(tag, root, shape=args.shape, kind=args.kind, metric=args.metric)
                )
            except (FileNotFoundError, ValueError) as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
        if len(a_runs) != len(args.a) or len(b_runs) != len(args.b):
            print(
                "error: each --a/--b tag must resolve to exactly one summary row; pass --shape/--kind",
                file=sys.stderr,
            )
            return 2
        report = compare_runs(a_runs, b_runs, args.label or "pair")
    print(format_pair(report))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n")
    run_fail = any(
        r.get("failures")
        for key in ("runs", "a_runs", "b_runs")
        for r in report.get(key, []) or []
        if isinstance(r, dict)
    )
    run_warn = any(
        r.get("warnings")
        for key in ("runs", "a_runs", "b_runs")
        for r in report.get(key, []) or []
        if isinstance(r, dict)
    )
    bad = (
        bool(report.get("guards"))
        or run_fail
        or (args.strict and (bool(report.get("warnings")) or run_warn))
    )
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Canonical run / paired comparison report")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--root", help="runs directory (default $BENCH_ROOT/results/runs)")
        p.add_argument("--metric", default="auto", choices=sorted(METRICS), help="metric to report")
        p.add_argument("--shape", help="filter summary rows by shape substring")
        p.add_argument("--kind", help="filter summary rows by kind")
        p.add_argument("--json-out", help="write machine-readable JSON report")
        p.add_argument(
            "--strict", action="store_true", help="exit 1 on warnings as well as failures"
        )

    sh = sub.add_parser("show", help="show one or more run summaries")
    sh.add_argument("tags", nargs="+")
    common(sh)
    sh.set_defaults(func=cmd_show)

    pa = sub.add_parser("pair", help="paired comparison from a b-pair row or --a/--b groups")
    pa.add_argument("tag", nargs="?", help="run.py b pair tag")
    pa.add_argument("--a", action="append", default=[], help="A arm tag (repeatable)")
    pa.add_argument("--b", action="append", default=[], help="B arm tag (repeatable)")
    pa.add_argument("--label", help="label for the pair report")
    common(pa)
    pa.set_defaults(func=cmd_pair)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
