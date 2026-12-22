#!/usr/bin/env python3
"""Parse llama-server speculative/DFlash logs and rocprofv3 server traces.

Two stdlib-only helpers used by `bench/run.py server` (and usable standalone):

`profile` collects the server log's lv4 `common_speculative_print_stats`
lines, per-request `draft acceptance` lines, the default-off host probe's
`DFLASH_PROFILE ... key=value ...` lines, the DFlash feature-path load line,
and the request timings JSONL into one `spec-profile-<shape>-<stamp>.json`.
A baseline build has no probe lines; that is recorded as `probe.present=false`
instead of an error.

The probe's final schema uses `srv_*` fields (server-context timing/counts)
and `spec_*` fields (common/speculative profiling). `profile` computes one
`stages` entry per probe request: prompt/decode target and feature ms, draft
ms = build+submit+sync+walk, accept ms, state ms = get+set, begin ms, and
`residual_ms = srv_total_ms - (prompt_phase_ms + decode_phase_ms + draft_ms +
accept_ms + state_ms + begin_ms)`, with residual fraction and a warning when
`|residual| > 5%` of total or negative. `srv_prompt_feat_ms` /
`srv_decode_feat_ms` already contain `common_speculative_process`; the
`spec_process_*` fields overlap them and are never added a second time.
`spec_draft_submit_ms` is async host submission only and `spec_draft_sync_ms`
is the `ctx_dft` synchronize/readback bracket (includes pending draft/
injection GPU work + copy, not pure readback). `spec_accept_ms` is a noop for
DFlash2, so host acceptance/sampling lands in the residual. Target
layer-input extraction bytes use `spec_extract_proxy_bytes`, falling back to
`spec_inject_tokens * spec_extract_feature_bpt`.

**Async attribution caveat:** `srv_prompt_feat_ms` / `srv_decode_feat_ms`
wrap async `common_speculative_process()` calls. Target prompt batches
without output are not synchronized in `decode()`, so a following
draft-context call can absorb pending target GPU work/wait. Iter30's shallow
trace found raw prompt `feat` 2479 ms vs actual DFlash injection kernels
~29 ms and target prefill kernels ~2.55 s. Treat raw `prompt_target_ms` /
`prompt_feat_ms` (and decode) as host-bracket values and reconcile with
`trace`/source timers before using them as injection stage shares.

`trace` summarizes a rocprofv3 kernel-trace CSV from a server run into a
kernel inventory and `softcap_f32`-delimited marker windows with ordered
kernel tables. `set_rows` kernels are the target feature-buffer extraction
path; kernel names otherwise overlap between the target graph, DFlash draft
block and feature injection graphs, so this report does NOT invent target vs
draft attribution; marker windows and sequence order are reported factually
and must be reconciled with the srv_*/spec_* source timers before they are
trusted for stage attribution. Startup/warmup kernels before the request are
included at trace start (and traced timings are perturbed); exclude them when
attributing request stages, and never use traced throughput as e2e evidence.

Usage:
  server_profile.py profile --log LOG [--jsonl JSONL] [--out OUT.json]
      [--rounds-jsonl ROUNDS.jsonl]
  server_profile.py trace CSV [--marker softcap_f32] [--marker-count 1] [--log LOG]

`profile` also parses `LLAMA_TRACE=1` per-round `slot update_slots ... accepted
X/Y draft tokens` lines into `spec_rounds` (slot/task/round/accepted/window/
note/replay/effective_accepted/estimated generation position and line
timestamp); `--rounds-jsonl` exports them as one JSON object per line. Run
`run.py server --spec-rounds` to enable LLAMA_TRACE and auto-write the JSONL.

`LLAMA_SERVER_PHASE_TIMELINE=1` (default-off source probe) emits
`PHASE_TRACE t_us=... event=... slot=... task=...` lines for tokenization,
task queue/defer/launch, checkpoint restore, pre-decode, target/spec process,
decode batches, draft/verify/accept and finalize. `profile` normalizes these
into `phase_timeline` + `phase_timeline_summary` (paired begin/end durations
and per-task queue/launch/finalize waits); `--phase-jsonl` exports event lines.
Use `run.py server --phase-timeline` to enable the env and auto-write JSONL.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import csv
import json
import re
import sys
from pathlib import Path

from trace_bins import classify as classify_kernel

KV_RE = re.compile(r'([A-Za-z_][\w.-]*)=(?:"([^"]*)"|\'([^\']*)\'|(\S+))')
# Actual probe emission is `<prefix> DFLASH_PROFILE req=...`; warning text
# such as `invalid LLAMA_DFLASH_PROFILE='abc'` must never match.
DFLASH_PROBE_RE = re.compile(r"(?<![A-Za-z0-9_])DFLASH_PROFILE\s+req=")
PHASE_TRACE_RE = re.compile(r"(?<![A-Za-z0-9_])PHASE_TRACE\s+")
STATS_RE = re.compile(r"statistics\s+(\S+?):\s*#calls\(b,g,a\)\s*=\s*(\d+)\s+(\d+)\s+(\d+)")
DRAFT_RE = re.compile(
    r"draft acceptance = ([0-9.]+) \(\s*(\d+) accepted /\s*(\d+) generated\), "
    r"mean len =\s*([0-9.]+)"
)
SPEC_ROUND_RE = re.compile(
    r"\bslot\s+\S+:\s*id\s+(\d+)\s*\|\s*task\s+(-?\d+)\s*\|\s*"
    r"accepted\s+(\d+)\s*/\s*(\d+)\s+draft tokens(?:\.*\s*\(([^)]*)\))?"
)
TASK_PROMPT_RE = re.compile(r"id\s+(\d+)\s*\|\s*task\s+(-?\d+)\s*\|.*?task\.n_tokens\s*=\s*(\d+)")
PHASE_LAUNCH_PROMPT_RE = re.compile(
    r"PHASE_TRACE\b.*?\bevent=slot_launch_end\b.*?\bslot=(\d+)\b.*?\btask=(-?\d+)\b.*?\bn_tokens=(\d+)"
)
TIMING_RE = re.compile(
    r"print_timing:.*?\|\s*(prompt eval time|eval time|total time)\s*=\s*([0-9.]+) ms"
)

SPEC_INJECT_OVERLAP_NOTE = (
    "srv_prompt_feat_ms / srv_decode_feat_ms already include "
    "common_speculative_process (the same region as spec_process_prep_ms + "
    "spec_process_submit_ms); do not sum spec_process_* with srv_*_feat_ms. "
    "spec_draft_submit_ms is async host submission only; spec_draft_sync_ms is "
    "the ctx_dft synchronize/readback bracket including pending draft/injection "
    "GPU work and the lattice copy, not pure readback. spec_accept_ms is a noop "
    "for DFlash2; host acceptance/sampling work remains in residual_ms."
)
STAGE_SYNC_NOTE = (
    "draft_ms = spec_draft_build_ms + spec_draft_submit_ms + spec_draft_sync_ms "
    "+ spec_draft_walk_ms; sync is a bracket, so do not interpret it as pure "
    "readback without trace/source split."
)
STAGE_EXTRACT_NOTE = (
    "target layer-input extraction proxy bytes = spec_extract_proxy_bytes, or "
    "spec_inject_tokens * spec_extract_feature_bpt when the explicit field is "
    "absent; set_rows kernels in the trace are the extraction path."
)
TRACE_SET_ROWS_NOTE = (
    "set_rows kernels are the target layer-input extraction into the DFlash "
    "feature buffer; target vs draft/injection attribution remains manual "
    "reconciliation with srv_*/spec_* source timers (plan deviation documented)."
)


def _coerce_value(value: str):
    if re.fullmatch(r"[-+]?\d+", value):
        return int(value)
    if re.fullmatch(r"[-+]?(?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?", value):
        return float(value)
    low = value.lower()
    if low in ("true", "false"):
        return low == "true"
    return value


def parse_monotonic_timestamp(line: str) -> str | None:
    """Leading llama-server log timestamp (e.g. 0.18.628.671), if present."""
    m = re.match(r"\s*(\d+\.\d+\.\d+\.\d+)\b", line)
    return m.group(1) if m else None


def parse_spec_stats(log_text: str) -> list[dict]:
    """lv4 `common_speculative_print_stats` lines (cumulative per impl)."""
    out: list[dict] = []
    for line_no, line in enumerate(log_text.splitlines(), 1):
        m = STATS_RE.search(line)
        if not m:
            continue
        rec: dict = {
            "line": line_no,
            "timestamp": parse_monotonic_timestamp(line),
            "implementation": m.group(1),
            "calls_begin": int(m.group(2)),
            "calls_draft": int(m.group(3)),
            "calls_accept": int(m.group(4)),
        }
        patterns = {
            "gen_drafts": r"#gen drafts\s*=\s*(\d+)",
            "acc_drafts": r"#acc drafts\s*=\s*(\d+)",
            "gen_tokens": r"#gen tokens\s*=\s*(\d+)",
            "acc_tokens": r"#acc tokens\s*=\s*(\d+)",
            "mean_acc_len": r"#mean acc len\s*=\s*([0-9.]+)",
        }
        for key, pat in patterns.items():
            mm = re.search(pat, line)
            if mm:
                rec[key] = int(mm.group(1)) if key != "mean_acc_len" else float(mm.group(1))
        mm = re.search(r"#acc rate/pos\s*=\s*\(([^)]*)\)", line)
        if mm:
            rec["acc_rate_per_pos"] = [float(x) for x in mm.group(1).split(",") if x.strip()]
        mm = re.search(r"dur\(b,g,a\)\s*=\s*([0-9.]+),\s*([0-9.]+),\s*([0-9.]+)\s*ms", line)
        if mm:
            rec["dur_begin_ms"] = float(mm.group(1))
            rec["dur_draft_ms"] = float(mm.group(2))
            rec["dur_accept_ms"] = float(mm.group(3))
        out.append(rec)
    return out


def parse_draft_acceptance(log_text: str) -> list[dict]:
    out: list[dict] = []
    for line_no, line in enumerate(log_text.splitlines(), 1):
        m = DRAFT_RE.search(line)
        if not m:
            continue
        slot = re.search(r"\bid\s+(\d+)\s*\|\s*task\s+(-?\d+)", line)
        rec: dict = {
            "line": line_no,
            "timestamp": parse_monotonic_timestamp(line),
            "ratio": float(m.group(1)),
            "accepted": int(m.group(2)),
            "generated": int(m.group(3)),
            "mean_len": float(m.group(4)),
        }
        if slot:
            rec["slot"] = int(slot.group(1))
            rec["task"] = int(slot.group(2))
        out.append(rec)
    return out


def parse_spec_rounds(log_text: str) -> list[dict]:
    """Per-round acceptance lines emitted when LLAMA_TRACE=1 (slot update_slots).

    Position is estimated from the task's prompt token count plus committed tokens;
    restore-checkpoint lines do not advance (the following normal line is marked
    replay=true and its effective accepted count is reduced by one, matching the
    server's replay accounting). Raw accepted/window are kept as logged.
    """
    lines = log_text.splitlines()
    task_prompt: dict[tuple[int, int], int] = {}
    for line in lines:
        m = TASK_PROMPT_RE.search(line)
        if m:
            task_prompt[(int(m.group(1)), int(m.group(2)))] = int(m.group(3))
            continue
        m = PHASE_LAUNCH_PROMPT_RE.search(line)
        if m:
            task_prompt[(int(m.group(1)), int(m.group(2)))] = int(m.group(3))
    next_pos: dict[tuple[int, int], int | None] = {}
    pending_replay: dict[tuple[int, int], bool] = {}
    round_no: dict[tuple[int, int], int] = collections.Counter()
    out: list[dict] = []
    for line_no, line in enumerate(lines, 1):
        m = SPEC_ROUND_RE.search(line)
        if not m:
            continue
        slot, task = int(m.group(1)), int(m.group(2))
        accepted, window = int(m.group(3)), int(m.group(4))
        note = (m.group(5) or "").strip()
        key = (slot, task)
        if key not in next_pos:
            next_pos[key] = task_prompt.get(key)
        is_restore = "restore checkpoint" in note.lower()
        replay = bool(pending_replay.pop(key, False)) and not is_restore
        if is_restore:
            pending_replay[key] = True
        round_no[key] += 1
        eff = max(0, accepted - (1 if replay else 0))
        pos = next_pos.get(key)
        if not is_restore and pos is not None:
            next_pos[key] = pos + eff + 1
        out.append(
            {
                "line": line_no,
                "timestamp": parse_monotonic_timestamp(line),
                "slot": slot,
                "task": task,
                "round": round_no[key],
                "accepted": accepted,
                "window": window,
                "accepted_frac": (accepted / window) if window else None,
                "note": note or None,
                "replay": replay,
                "effective_accepted": eff,
                "gen_pos_est": pos,
                "gen_pos_after_est": next_pos.get(key),
            }
        )
    return out


def parse_dflash_profile(log_text: str) -> list[dict]:
    """Parse probe lines: `DFLASH_PROFILE req=... phase=... key=value ...`."""
    out: list[dict] = []
    for line_no, line in enumerate(log_text.splitlines(), 1):
        m_probe = DFLASH_PROBE_RE.search(line)
        if not m_probe:
            continue
        tail = line[m_probe.start() :]
        tail = re.sub(r"^DFLASH_PROFILE\s+", "", tail).strip()
        fields: dict = {}
        duplicates: list[str] = []
        for m in KV_RE.finditer(tail):
            raw = (
                m.group(2)
                if m.group(2) is not None
                else (m.group(3) if m.group(3) is not None else m.group(4))
            )
            key = m.group(1)
            if key in fields:
                duplicates.append(key)
            fields[key] = _coerce_value(raw)
        rec: dict = {
            "line": line_no,
            "timestamp": parse_monotonic_timestamp(line),
            "fields": fields,
            "raw": line.strip(),
        }
        if duplicates:
            rec["duplicate_keys"] = duplicates
        out.append(rec)
    return out


def parse_phase_timeline(log_text: str) -> list[dict]:
    """Parse `PHASE_TRACE key=value ...` lines from LLAMA_SERVER_PHASE_TIMELINE=1."""
    out: list[dict] = []
    for line_no, line in enumerate(log_text.splitlines(), 1):
        m = PHASE_TRACE_RE.search(line)
        if not m:
            continue
        tail = line[m.end() :].strip()
        fields: dict = {}
        for kv in KV_RE.finditer(tail):
            raw = (
                kv.group(2)
                if kv.group(2) is not None
                else (kv.group(3) if kv.group(3) is not None else kv.group(4))
            )
            fields[kv.group(1)] = _coerce_value(raw)
        if "event" not in fields:
            continue
        out.append(
            {
                "line": line_no,
                "timestamp": parse_monotonic_timestamp(line),
                "fields": fields,
                "raw": line.strip(),
            }
        )
    return out


def _phase_stats(vals: list[float]) -> dict:
    vals = sorted(vals)
    if not vals:
        return {"n": 0}
    mid = len(vals) // 2
    median = vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2
    return {
        "n": len(vals),
        "total_ms": round(sum(vals), 3),
        "mean_ms": round(sum(vals) / len(vals), 3),
        "median_ms": round(median, 3),
        "min_ms": round(vals[0], 3),
        "max_ms": round(vals[-1], 3),
    }


def summarize_phase_timeline(events: list[dict]) -> dict:
    """Pair *_begin/*_end by (prefix, slot, task), plus queue/launch waits."""
    open_events: dict[tuple[str, int, int], list[int]] = collections.defaultdict(list)
    durations: dict[str, list[float]] = collections.defaultdict(list)
    tasks: dict[str, dict] = {}
    for rec in events:
        f = rec["fields"]
        ev = str(f.get("event"))
        slot = int(f.get("slot", -1))
        task = int(f.get("task", -1))
        t_us = int(f.get("t_us", 0))
        key = str(task)
        task_rec = tasks.setdefault(
            key,
            {"task": task, "slots": [], "enters": 0, "defers": [], "events": []},
        )
        task_rec["events"].append(ev)
        if slot >= 0 and slot not in task_rec["slots"]:
            task_rec["slots"].append(slot)
        if ev == "task_enter":
            task_rec["enters"] += 1
            task_rec["first_enter_us"] = min(task_rec.get("first_enter_us", t_us), t_us)
            task_rec["last_enter_us"] = max(task_rec.get("last_enter_us", t_us), t_us)
        elif ev == "task_defer":
            task_rec["defers"].append(f.get("reason", "unknown"))
        elif ev in ("slot_launch_end", "slot_finalize"):
            task_rec[ev] = t_us
        if ev.endswith("_begin"):
            prefix = ev[: -len("_begin")]
            open_events[(prefix, slot, task)].append(t_us)
        elif ev.endswith("_end"):
            prefix = ev[: -len("_end")]
            st = open_events.get((prefix, slot, task))
            if st:
                t0 = st.pop()
                durations[prefix].append((t_us - t0) / 1000.0)
    for _key, task_rec in tasks.items():
        if task_rec["task"] < 0:
            continue
        launch = task_rec.get("slot_launch_end")
        if launch is not None and "first_enter_us" in task_rec:
            task_rec["queue_first_enter_to_launch_ms"] = round(
                (launch - task_rec["first_enter_us"]) / 1000.0, 3
            )
            task_rec["queue_last_enter_to_launch_ms"] = round(
                (launch - task_rec["last_enter_us"]) / 1000.0, 3
            )
        fin = task_rec.get("slot_finalize")
        if launch is not None and fin is not None:
            task_rec["launch_to_finalize_ms"] = round((fin - launch) / 1000.0, 3)
    return {
        "n_events": len(events),
        "n_tasks": sum(1 for t in tasks.values() if t["task"] >= 0),
        "durations_ms": {k: _phase_stats(v) for k, v in sorted(durations.items())},
        "tasks": {k: v for k, v in tasks.items() if v["task"] >= 0},
    }


def parse_dflash_features(log_text: str) -> list[dict]:
    out: list[dict] = []
    for line_no, line in enumerate(log_text.splitlines(), 1):
        if "DFlash target features via" not in line:
            continue
        tail = line.split("DFlash target features via", 1)[1].strip()
        out.append(
            {
                "line": line_no,
                "timestamp": parse_monotonic_timestamp(line),
                "path": tail.strip().rstrip(".\\n"),
                "device_buffer": "device" in tail.lower(),
            }
        )
    return out


def _numeric_aggregate(records: list[dict]) -> dict:
    """Sum/min/max/mean over numeric fields inside parsed profile records."""
    values: dict[str, list[float | int]] = collections.defaultdict(list)
    skip = {"req", "request", "seq", "task"}
    for rec in records:
        for key, val in rec["fields"].items():
            if key in skip or isinstance(val, bool) or not isinstance(val, (int, float)):
                continue
            values[key].append(val)
    agg = {}
    for key, vals in values.items():
        agg[key] = {
            "n": len(vals),
            "sum": sum(vals),
            "min": min(vals),
            "max": max(vals),
            "mean": sum(vals) / len(vals),
        }
    return agg


def parse_requests_jsonl(path: str | None) -> list[dict]:
    if not path:
        return []
    rows: list[dict] = []
    for line in Path(path).read_text(errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _num_field(fields: dict, key: str) -> float | int | None:
    val = fields.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    return val


def _sum_stage_fields(fields: dict, keys: list[str]) -> tuple[float | int | None, list[str]]:
    vals = [_num_field(fields, k) for k in keys]
    present = [v for v in vals if v is not None]
    missing = [k for k, v in zip(keys, vals, strict=True) if v is None]
    if not present:
        return None, missing
    return sum(present), missing


def compute_stage(req: str, records: list[dict]) -> dict:
    """Reconcile one probe request's srv_* / spec_* fields into stage totals."""
    merged: dict = {}
    duplicate_keys: list[str] = []
    phases: list[str] = []
    for rec in records:
        for key in rec.get("duplicate_keys", []):
            if key not in duplicate_keys:
                duplicate_keys.append(key)
        for key, val in rec["fields"].items():
            if key in merged and key in ("req", "request"):
                continue
            merged[key] = val
        phase = rec["fields"].get("phase")
        if phase is not None and str(phase) not in phases:
            phases.append(str(phase))

    prefixed = any(k.startswith(("srv_", "spec_")) for k in merged)
    notes: list[str] = []
    warnings: list[str] = []
    if duplicate_keys:
        warnings.append(f"duplicate DFLASH_PROFILE keys (schema drift): {duplicate_keys}")

    if not prefixed:
        notes.extend(
            [
                "unprefixed/legacy DFLASH_PROFILE schema; srv_*/spec_* stage reconciliation",
                SPEC_INJECT_OVERLAP_NOTE,
            ]
        )
        if duplicate_keys:
            notes.append(f"duplicate keys recorded: {duplicate_keys}")
        return {
            "req": req,
            "available": False,
            "phases": phases,
            "raw_fields": merged,
            "notes": notes,
            "warnings": warnings,
            "spec_inject_overlap_note": SPEC_INJECT_OVERLAP_NOTE,
        }

    prompt_phase = _num_field(merged, "srv_prompt_phase_ms")
    decode_phase = _num_field(merged, "srv_decode_phase_ms")
    draft_ms, draft_missing = _sum_stage_fields(
        merged,
        [
            "spec_draft_build_ms",
            "spec_draft_submit_ms",
            "spec_draft_sync_ms",
            "spec_draft_walk_ms",
        ],
    )
    accept_ms = _num_field(merged, "spec_accept_ms")
    state_ms, state_missing = _sum_stage_fields(merged, ["spec_get_state_ms", "spec_set_state_ms"])
    begin_ms = _num_field(merged, "spec_begin_ms")
    total_ms = _num_field(merged, "srv_total_ms")

    components = {
        "prompt_phase_ms": prompt_phase,
        "decode_phase_ms": decode_phase,
        "draft_ms": draft_ms,
        "accept_ms": accept_ms,
        "state_ms": state_ms,
        "begin_ms": begin_ms,
    }
    missing_components = [k for k, v in components.items() if v is None]
    if draft_missing:
        missing_components.append("draft_fields:" + ",".join(draft_missing))
    if state_missing:
        missing_components.append("state_fields:" + ",".join(state_missing))

    residual_ms = None
    residual_fraction = None
    residual_warning = False
    if total_ms is None:
        notes.append("srv_total_ms absent; residual_ms unavailable")
    elif missing_components:
        notes.append("missing stage components: " + ", ".join(missing_components))
    else:
        residual_ms = total_ms - sum(components.values())
        residual_fraction = residual_ms / total_ms if total_ms else None
        if residual_ms < 0 or (total_ms and abs(residual_ms) > 0.05 * abs(total_ms)):
            residual_warning = True
            warnings.append(
                f"residual_ms={residual_ms:.3f} fraction={residual_fraction} "
                f"exceeds ±5% of srv_total_ms={total_ms} or is negative"
            )

    proxy_bytes = _num_field(merged, "spec_extract_proxy_bytes")
    proxy_source = "spec_extract_proxy_bytes" if proxy_bytes is not None else None
    if proxy_bytes is None:
        inj_tokens = _num_field(merged, "spec_inject_tokens")
        feature_bpt = _num_field(merged, "spec_extract_feature_bpt")
        if inj_tokens is not None and feature_bpt is not None:
            proxy_bytes = inj_tokens * feature_bpt
            proxy_source = "fallback:spec_inject_tokens*spec_extract_feature_bpt"

    notes.extend([SPEC_INJECT_OVERLAP_NOTE, STAGE_SYNC_NOTE, STAGE_EXTRACT_NOTE])
    if duplicate_keys:
        notes.append(f"duplicate keys recorded: {duplicate_keys}")
    if residual_ms is not None and not residual_warning:
        notes.append(f"residual within ±5%: {residual_ms:.3f} ms")

    return {
        "req": req,
        "available": True,
        "phases": phases,
        "prompt_target_ms": _num_field(merged, "srv_prompt_target_ms"),
        "prompt_feat_ms": _num_field(merged, "srv_prompt_feat_ms"),
        "prompt_phase_ms": prompt_phase,
        "decode_target_ms": _num_field(merged, "srv_decode_target_ms"),
        "decode_feat_ms": _num_field(merged, "srv_decode_feat_ms"),
        "decode_phase_ms": decode_phase,
        "draft_ms": draft_ms,
        "draft_components": {
            "build_ms": _num_field(merged, "spec_draft_build_ms"),
            "submit_ms": _num_field(merged, "spec_draft_submit_ms"),
            "sync_ms": _num_field(merged, "spec_draft_sync_ms"),
            "walk_ms": _num_field(merged, "spec_draft_walk_ms"),
        },
        "accept_ms": accept_ms,
        "begin_ms": begin_ms,
        "state_ms": state_ms,
        "state_components": {
            "get_state_ms": _num_field(merged, "spec_get_state_ms"),
            "set_state_ms": _num_field(merged, "spec_set_state_ms"),
        },
        "total_ms": total_ms,
        "residual_ms": residual_ms,
        "residual_fraction": residual_fraction,
        "residual_warning": residual_warning,
        "target_extract_layers": _num_field(merged, "spec_extract_layers"),
        "target_extract_feature_bpt": _num_field(merged, "spec_extract_feature_bpt"),
        "target_extract_proxy_bytes": proxy_bytes,
        "target_extract_proxy_source": proxy_source,
        "raw_fields": merged,
        "spec_inject_overlap_note": SPEC_INJECT_OVERLAP_NOTE,
        "notes": notes,
        "warnings": warnings,
    }


def build_spec_profile(
    log_path: str,
    jsonl_path: str | None = None,
    meta: dict | None = None,
) -> dict:
    log_text = Path(log_path).read_text(errors="ignore")
    requests = parse_requests_jsonl(jsonl_path)
    spec_stats = parse_spec_stats(log_text)
    draft_acceptance = parse_draft_acceptance(log_text)
    dflash_lines = parse_dflash_profile(log_text)
    dflash_features = parse_dflash_features(log_text)
    phase_events = parse_phase_timeline(log_text)
    phase_summary = summarize_phase_timeline(phase_events)
    spec_rounds = parse_spec_rounds(log_text)
    round_tasks: dict[str, list[dict]] = {}
    for rec in spec_rounds:
        round_tasks.setdefault(f"{rec['slot']}:{rec['task']}", []).append(rec)
    spec_rounds_summary = {
        "n_rounds": len(spec_rounds),
        "n_tasks": len(round_tasks),
        "by_task": {
            k: {
                "n_rounds": len(recs),
                "accepted_sum": sum(r["accepted"] for r in recs),
                "window_sum": sum(r["window"] for r in recs),
                "replay_rounds": sum(1 for r in recs if r["replay"]),
                "restore_rounds": sum(
                    1 for r in recs if r["note"] and "restore checkpoint" in r["note"].lower()
                ),
                "first_pos_est": recs[0].get("gen_pos_est"),
                "last_pos_after_est": recs[-1].get("gen_pos_after_est"),
            }
            for k, recs in round_tasks.items()
        },
    }

    by_req: dict[str, list[dict]] = {}
    by_phase: dict[str, list[dict]] = collections.defaultdict(list)
    for rec in dflash_lines:
        fields = rec["fields"]
        req = str(fields.get("req", fields.get("request", f"line{rec['line']}")))
        phase = str(fields.get("phase", "unknown"))
        by_req.setdefault(req, []).append(rec)
        by_phase[phase].append(rec)
    stages = [compute_stage(req, recs) for req, recs in by_req.items()]

    nums = {
        "prompt_n",
        "predicted_n",
        "cache_n",
        "draft_n",
        "draft_n_accepted",
        "prompt_ms",
        "predicted_ms",
    }
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for row in requests:
        for key in nums:
            val = row.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                sums[key] = sums.get(key, 0) + val
                counts[key] = counts.get(key, 0) + 1
    derived: dict = {
        "n_requests": len(requests),
        "sums": sums,
        "counts": counts,
    }
    if sums.get("draft_n"):
        derived["draft_acceptance_ratio"] = sums.get("draft_n_accepted", 0) / sums["draft_n"]
    if sums.get("predicted_n") and sums.get("predicted_ms"):
        derived["decode_tps_from_timings"] = 1000.0 * sums["predicted_n"] / sums["predicted_ms"]

    notes: list[str] = []
    if not dflash_lines:
        notes.append(
            "DFLASH_PROFILE probe lines absent (baseline binary or "
            "LLAMA_DFLASH_PROFILE off/invalid)"
        )
    if not spec_stats:
        notes.append("lv4 common_speculative_print_stats lines absent (use -lv 4)")
    if not dflash_features:
        notes.append("no 'DFlash target features via' load line in log")
    if not spec_rounds:
        notes.append(
            "LLAMA_TRACE=1 per-round accepted lines absent (use --spec-rounds or env LLAMA_TRACE=1)"
        )
    if not phase_events:
        notes.append(
            "PHASE_TRACE lines absent (LLAMA_SERVER_PHASE_TIMELINE=1 probe not enabled/present)"
        )
    for rec in dflash_lines:
        if rec.get("duplicate_keys"):
            notes.append(
                f"DFLASH_PROFILE duplicate keys at line {rec['line']}: {rec['duplicate_keys']}"
            )
    for stage in stages:
        if not stage.get("available"):
            notes.append(
                f"DFLASH_PROFILE req={stage['req']} uses legacy/unprefixed fields; "
                "srv_*/spec_* stages unavailable"
            )
        for warning in stage.get("warnings", []):
            notes.append(f"DFLASH_PROFILE req={stage['req']}: {warning}")
    residual_warnings = [
        s["req"] for s in stages if s.get("available") and s.get("residual_warning")
    ]

    profile: dict = {
        "log": log_path,
        "jsonl": jsonl_path,
        "meta": meta or {},
        "requests": requests,
        "derived": derived,
        "spec_stats": spec_stats,
        "spec_stats_last": spec_stats[-1] if spec_stats else None,
        "draft_acceptance": draft_acceptance,
        "spec_rounds": spec_rounds,
        "spec_rounds_summary": spec_rounds_summary,
        "phase_timeline": phase_events,
        "phase_timeline_summary": phase_summary,
        "dflash_features": dflash_features,
        "dflash_profile": {
            "present": bool(dflash_lines),
            "n_lines": len(dflash_lines),
            "lines": dflash_lines,
            "by_req": by_req,
            "by_phase": {
                phase: {
                    "n_lines": len(recs),
                    "numeric": _numeric_aggregate(recs),
                }
                for phase, recs in by_phase.items()
            },
        },
        "stages": stages,
        "spec_inject_overlap_note": SPEC_INJECT_OVERLAP_NOTE,
        "residual_warnings": residual_warnings,
        "notes": notes,
    }
    return profile


def profile_summary(profile: dict) -> str:
    derived = profile.get("derived", {})
    sums = derived.get("sums", {})
    draft = ""
    if sums.get("draft_n"):
        draft = (
            f" draft={int(sums.get('draft_n_accepted', 0))}/{int(sums.get('draft_n', 0))}"
            f" accept={derived.get('draft_acceptance_ratio', 0):.4f}"
        )
    probe = profile.get("dflash_profile", {})
    stages = profile.get("stages", [])
    available = sum(1 for s in stages if s.get("available"))
    warn = len(profile.get("residual_warnings", []))
    return (
        f"lv4_stats={len(profile.get('spec_stats', []))} "
        f"draft_accept_lines={len(profile.get('draft_acceptance', []))} "
        f"spec_rounds={profile.get('spec_rounds_summary', {}).get('n_rounds', 0)} "
        f"phase_events={profile.get('phase_timeline_summary', {}).get('n_events', 0)} "
        f"dflash_lines={probe.get('n_lines', 0)} "
        f"probe={'present' if probe.get('present') else 'absent'} "
        f"stages={available}/{len(stages)} residual_warnings={warn} "
        f"requests={derived.get('n_requests', 0)}{draft}"
    )


# ------------------------------------------------------------------- trace


def _kernel_windows(events: list[tuple[int, int, str]], marker_bounds: list[int]) -> list[dict]:
    """Group events into windows cut by marker end timestamps."""
    windows: dict[int, dict] = {}
    for start, end, name in events:
        b = bisect.bisect_left(marker_bounds, start) if marker_bounds else 0
        dur_ms = (end - start) / 1e6
        win = windows.setdefault(
            b,
            {
                "window": b,
                "calls": 0,
                "total_ms": 0.0,
                "start_ns": start,
                "end_ns": end,
                "markers": 0,
                "_order": [],
                "_kernels": {},
            },
        )
        win["calls"] += 1
        win["total_ms"] += dur_ms
        win["start_ns"] = min(win["start_ns"], start)
        win["end_ns"] = max(win["end_ns"], end)
        kern = win["_kernels"].get(name)
        if kern is None:
            kern = {"kernel": name, "calls": 0, "total_ms": 0.0}
            win["_kernels"][name] = kern
            win["_order"].append(name)
        kern["calls"] += 1
        kern["total_ms"] += dur_ms
    out: list[dict] = []
    for b in sorted(windows):
        win = windows[b]
        ordered = []
        for name in win.pop("_order"):
            row = win["_kernels"][name]
            row["mean_us"] = row["total_ms"] / row["calls"] * 1000.0
            row["class"] = classify_kernel(name)
            ordered.append(row)
        win.pop("_kernels")
        win["kernels_ordered"] = ordered
        out.append(win)
    return out


def parse_kernel_trace(csv_path: str, marker: str = "softcap_f32", marker_count: int = 1) -> dict:
    if marker_count < 1:
        raise ValueError("--marker-count must be >= 1")
    with Path(csv_path).open() as fh:
        rows = list(csv.DictReader(fh))
    events: list[tuple[int, int, str, dict]] = []
    for row in rows:
        name = (row.get("Kernel_Name") or "").strip()
        if not name:
            continue
        try:
            start = int(row["Start_Timestamp"])
            end = int(row["End_Timestamp"])
        except (KeyError, TypeError, ValueError):
            continue
        events.append((start, end, name, row))
    if not events:
        raise ValueError(f"no kernel rows in {csv_path}")
    events.sort(key=lambda e: e[0])

    inv: dict[str, dict] = {}
    order: list[str] = []
    total_ms = 0.0
    for start, end, name, _ in events:
        dur_ms = (end - start) / 1e6
        total_ms += dur_ms
        rec = inv.get(name)
        if rec is None:
            rec = {"kernel": name, "calls": 0, "total_ms": 0.0, "class": classify_kernel(name)}
            inv[name] = rec
            order.append(name)
        rec["calls"] += 1
        rec["total_ms"] += dur_ms
    inventory = []
    for name in order:
        rec = inv[name]
        rec["mean_us"] = rec["total_ms"] / rec["calls"] * 1000.0
        inventory.append(rec)
    inventory_by_time = sorted(inventory, key=lambda r: r["total_ms"], reverse=True)
    by_class: dict[str, float] = collections.defaultdict(float)
    for rec in inventory:
        by_class[rec["class"]] += rec["total_ms"]

    t0 = events[0][0]
    t1 = max(e[1] for e in events)
    markers = sorted(end for start, end, name, _ in events if marker and marker in name)
    bounds = [markers[i] for i in range(0, len(markers), marker_count)]
    simple_events = [(s, e, n) for s, e, n, _ in events]
    windows = _kernel_windows(simple_events, bounds)
    marker_per_window: dict[int, int] = collections.Counter()
    for start, _end, name, _ in events:
        if marker and marker in name:
            b = bisect.bisect_left(bounds, start) if bounds else 0
            marker_per_window[b] += 1
    for win in windows:
        win["markers"] = marker_per_window.get(win["window"], 0)
        win["start_ms"] = (win["start_ns"] - t0) / 1e6
        win["end_ms"] = (win["end_ns"] - t0) / 1e6
        win.pop("start_ns")
        win.pop("end_ns")
    set_rows_calls = 0
    set_rows_ms = 0.0
    for rec in inventory:
        if "set_rows" in rec["kernel"]:
            set_rows_calls += rec["calls"]
            set_rows_ms += rec["total_ms"]
    return {
        "csv": csv_path,
        "events": len(events),
        "total_ms": total_ms,
        "span_ms": (t1 - t0) / 1e6,
        "start_ns": t0,
        "end_ns": t1,
        "inventory": inventory_by_time,
        "inventory_ordered": inventory,
        "by_class": dict(sorted(by_class.items(), key=lambda kv: kv[1], reverse=True)),
        "marker": marker,
        "marker_count": marker_count,
        "marker_occurrences": len(markers),
        "windows": windows,
        "set_rows": {
            "calls": set_rows_calls,
            "total_ms": set_rows_ms,
            "note": TRACE_SET_ROWS_NOTE,
        },
    }


def parse_log_timing_totals(log_path: str | None) -> dict:
    if not log_path:
        return {}
    text = Path(log_path).read_text(errors="ignore")
    totals = {"prompt eval time": 0.0, "eval time": 0.0, "total time": 0.0}
    n = 0
    for line in text.splitlines():
        m = TIMING_RE.search(line)
        if not m:
            continue
        totals[m.group(1)] += float(m.group(2))
        if m.group(1) == "total time":
            n += 1
    out = {"requests": n}
    for key, val in totals.items():
        out[key.replace(" ", "_") + "_ms"] = val
    out["dflash_profile_lines"] = sum(
        bool(DFLASH_PROBE_RE.search(line)) for line in text.splitlines()
    )
    return out


def format_trace_report(
    report: dict,
    csv_path: str,
    marker: str,
    marker_count: int,
    log_path: str | None = None,
) -> str:
    lines: list[str] = []
    lines.append(f"# trace_csv: {csv_path}")
    lines.append(
        f"# events={report['events']} kernel_total_ms={report['total_ms']:.3f} "
        f"trace_span_ms={report['span_ms']:.3f}"
    )
    lines.append(
        f"# marker={marker!r} occurrences={report['marker_occurrences']} "
        f"marker_count={marker_count} windows={len(report['windows'])}"
    )
    if marker and report["marker_occurrences"] == 0:
        lines.append(
            "# NOTE: marker not found in trace; whole trace reported as one window "
            "(use --marker to select the graph-boundary kernel)"
        )
    lines.append(
        "# attribution: kernel names overlap between target verify, DFlash draft/injection "
        "and target prefill graphs; this report does NOT label target vs draft/injection. "
        "Marker windows and ordered kernel tables are factual; reconcile totals against "
        "srv_*/spec_* DFLASH_PROFILE and lv4 source timers before trusting stage attribution."
    )
    lines.append(
        f"# set_rows: calls={report.get('set_rows', {}).get('calls', 0)} "
        f"total_ms={report.get('set_rows', {}).get('total_ms', 0.0):.3f} - " + TRACE_SET_ROWS_NOTE
    )
    lines.append(
        "# spec_draft_sync_ms is a ctx_dft synchronize/readback bracket; split pending "
        "injection vs draft-block work with these windows + srv_*/spec_* timers."
    )
    log_times = parse_log_timing_totals(log_path)
    if log_times:
        lines.append(
            f"# log_reconcile: requests={log_times.get('requests')} "
            f"prompt_eval_ms={log_times.get('prompt_eval_time_ms', 0):.1f} "
            f"eval_ms={log_times.get('eval_time_ms', 0):.1f} "
            f"total_ms={log_times.get('total_time_ms', 0):.1f} "
            f"dflash_profile_lines={log_times.get('dflash_profile_lines', 0)}"
        )
        log_total = log_times.get("total_time_ms", 0.0)
        if log_total > 0:
            ratio = report["total_ms"] / log_total
            lines.append(
                f"# reconcile kernel_total_ms/log_total_ms={ratio:.3f} "
                "(kernel sums include startup/trace overhead and exclude host gaps)"
            )
            if abs(ratio - 1.0) > 0.05:
                lines.append(
                    "# WARNING: kernel total differs from server log total by >5%; "
                    "reconcile with source timers before trusting attribution"
                )
    lines.append("")
    lines.append("## kernel inventory (by total ms)")
    lines.append(f"{'kernel':60s} {'calls':>8s} {'total_ms':>10s} {'mean_us':>9s} {'%':>6s}  class")
    for rec in report["inventory"]:
        pct = 100.0 * rec["total_ms"] / report["total_ms"] if report["total_ms"] else 0.0
        lines.append(
            f"{rec['kernel'][:60]:60s} {rec['calls']:8d} {rec['total_ms']:10.2f} "
            f"{rec['mean_us']:9.1f} {pct:6.1f}  {rec['class']}"
        )
    lines.append(
        f"{'TOTAL':60s} {report['events']:8d} {report['total_ms']:10.2f} "
        f"{'':9s} {100.0 if report['total_ms'] else 0.0:6.1f}"
    )
    lines.append("")
    lines.append("by class: " + "  ".join(f"{k}={v:.1f} ms" for k, v in report["by_class"].items()))
    lines.append("")
    lines.append("## marker windows")
    lines.append(
        f"{'win':>4s} {'start_ms':>10s} {'end_ms':>10s} {'markers':>8s} "
        f"{'calls':>8s} {'total_ms':>10s}  top_kernels"
    )
    for win in report["windows"]:
        top = sorted(win["kernels_ordered"], key=lambda r: r["total_ms"], reverse=True)[:3]
        top_s = "; ".join(f"{r['kernel'][:36]}:{r['calls']}x/{r['total_ms']:.1f}ms" for r in top)
        lines.append(
            f"{win['window']:4d} {win['start_ms']:10.1f} {win['end_ms']:10.1f} "
            f"{win['markers']:8d} {win['calls']:8d} {win['total_ms']:10.2f}  {top_s}"
        )
    lines.append("")
    lines.append("## ordered kernel tables per window (first-occurrence order)")
    for win in report["windows"]:
        lines.append(
            f"# window {win['window']} start_ms={win['start_ms']:.1f} "
            f"end_ms={win['end_ms']:.1f} markers={win['markers']} "
            f"calls={win['calls']} total_ms={win['total_ms']:.2f}"
        )
        lines.append(f"{'  kernel':62s} {'calls':>8s} {'total_ms':>10s} {'mean_us':>9s}  class")
        for rec in win["kernels_ordered"]:
            lines.append(
                f"  {rec['kernel'][:60]:60s} {rec['calls']:8d} {rec['total_ms']:10.2f} "
                f"{rec['mean_us']:9.1f}  {rec['class']}"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("profile", help="parse server log + jsonl into spec-profile JSON")
    pr.add_argument("--log", required=True, help="llama-server log path")
    pr.add_argument("--jsonl", help="server-<shape>-<stamp>.jsonl request timings")
    pr.add_argument("--out", help="write JSON here instead of stdout")
    pr.add_argument("--tag", default="")
    pr.add_argument("--shape", default="")
    pr.add_argument("--meta", action="append", metavar="K=V", help="extra metadata keys")
    pr.add_argument(
        "--rounds-jsonl",
        help="write per-round accepted/window/position_est records as JSONL",
    )
    pr.add_argument(
        "--phase-jsonl",
        help="write PHASE_TRACE event records as JSONL",
    )

    tr = sub.add_parser("trace", help="summarize a rocprofv3 kernel-trace CSV")
    tr.add_argument("csv", help="rocprofv3 *_kernel_trace.csv")
    tr.add_argument("--marker", default="softcap_f32", help="graph end marker substring")
    tr.add_argument("--marker-count", type=int, default=1)
    tr.add_argument("--log", help="server log for timing reconciliation")
    tr.add_argument("--out", help="write report here instead of stdout")

    a = ap.parse_args()
    if a.cmd == "profile":
        meta: dict = {}
        if a.tag:
            meta["tag"] = a.tag
        if a.shape:
            meta["shape"] = a.shape
        for item in a.meta or []:
            key, _, val = item.partition("=")
            meta[key] = val
        profile = build_spec_profile(a.log, a.jsonl, meta)
        profile["meta"] = meta
        if a.rounds_jsonl:
            rpath = Path(a.rounds_jsonl)
            rpath.parent.mkdir(parents=True, exist_ok=True)
            rpath.write_text(
                "".join(json.dumps(rec) + "\n" for rec in profile.get("spec_rounds", []))
            )
            profile.setdefault("meta", {})["rounds_jsonl"] = str(rpath)
        if a.phase_jsonl:
            ppath = Path(a.phase_jsonl)
            ppath.parent.mkdir(parents=True, exist_ok=True)
            ppath.write_text(
                "".join(json.dumps(rec) + "\n" for rec in profile.get("phase_timeline", []))
            )
            profile.setdefault("meta", {})["phase_jsonl"] = str(ppath)
        if a.out:
            Path(a.out).write_text(json.dumps(profile, indent=1) + "\n")
            print(profile_summary(profile))
        else:
            print(json.dumps(profile, indent=1))
    else:
        report = parse_kernel_trace(a.csv, a.marker, a.marker_count)
        text = format_trace_report(report, a.csv, a.marker, a.marker_count, a.log)
        if a.out:
            Path(a.out).write_text(text)
        else:
            sys.stdout.write(text)


if __name__ == "__main__":
    main()
