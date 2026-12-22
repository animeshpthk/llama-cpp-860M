#!/usr/bin/env python3
"""Bucket a rocprofv3 kernel trace by ubatch and classify kernels.

Why: a single windowed trace is useless for cost attribution (per-call times
drift ~1.8x between runs, and a fixed window catches whatever happens to be
there). During a prefill the KV cache grows monotonically, so binning by ubatch
gives N different depths *inside one run* with no cross-run drift.

Usage:
  trace_bins.py CSV [--qsa 11] [--tokens 512] [--json]
  trace_bins.py CSV --decode [--qsa 10] [--steps N]
  trace_bins.py CSV --report [--warmup-bins N] [--nkv-offset N]
  trace_bins.py CSV --report --targets targets.json --sort deficit

Bins are cut at the QSA indexer calls: a graph issues exactly one per QSA layer,
so every --qsa calls start a new ubatch.

`--report` prints a target-ranking table with full (untruncated) kernel names,
class, calls, per-call/per-bin time, growth across selected bins, and the
VGPR/SGPR/LDS/Scratch/workgroup/grid metadata present in rocprofv3's CSV. Known
traps are made explicit: `--warmup-bins` excludes leading warmup bins from the
report, `--nkv-offset` corrects the `n_kv = tokens*(bin+1)` label (e.g. -2048
when four leading warmup bins were observed), and `--targets` optionally joins
analytic per-call bytes/FLOPs to a measured practical roof:

  {"peaks": {"dram_read_gbps": 102.0, "f16_tflops": 4.3},
   "targets": [{"match": "mul_mat_q<Q4_K", "kind": "bandwidth",
                "bytes_per_call": 123456, "peak": "dram_read_gbps"}]}

`kind` is `bandwidth` (bytes_per_call -> achieved GB/s vs peak_gbps) or
`compute` (flops_per_call -> achieved TFLOP/s vs peak_tflops); `peak` may be a
key in `peaks` or a numeric value. Deficits are diagnostic, never e2e evidence.

--decode is for a `tg` trace: the KV depth is constant inside the run, so bins
are per token, not per depth. The trace still contains the warmup and the depth
fill, which are the leading bins; llama-bench always finishes with `n_gen` decode
steps, so --steps keeps the last N bins (the `tg` count) and per-kernel time is
summed over them. The per-bin table printed first shows the split. Compare two
depths by running this on each trace and diffing the kernel table.
"""

import argparse
import bisect
import collections
import csv
import json
import statistics
import sys
from pathlib import Path

CLASSES = [
    ("indexer", ("lightning_indexer",)),
    ("top-k", ("top_k",)),
    ("flash_attn", ("flash_attn", "fattn")),
    ("matmul", ("mul_mat_q", "mul_mat_vec", "mmq", "Cijk", "mmb_", "gemm")),
    ("gdn", ("gated_delta_net", "gdn_", "ssm_conv", "conv_long", "conv_state")),
    (
        "elemwise",
        (
            "concat",
            "dsv4_hc",
            "rms_norm",
            "set_rows",
            "unary",
            "k_bin_bcast",
            "cpy_",
            "convert_",
            "quantize_",
        ),
    ),
]


def classify(name):
    low = name.lower()
    for label, keys in CLASSES:
        if any(k.lower() in low for k in keys):
            return label
    return "other"


META_NUM_KEYS = (
    "vgpr",
    "sgpr",
    "lds_b",
    "scratch_b",
    "wg_max",
    "grid_max",
)


def _axis_product(row, prefix):
    vals = []
    for axis in "XYZ":
        raw = row.get(f"{prefix}_{axis}") or 1
        try:
            vals.append(max(1, int(raw)))
        except (TypeError, ValueError):
            vals.append(1)
    return vals[0] * vals[1] * vals[2]


def _meta_row(row):
    def ival(name):
        try:
            return max(0, int(row.get(name) or 0))
        except (TypeError, ValueError):
            return 0

    return {
        "vgpr": ival("VGPR_Count"),
        "sgpr": ival("SGPR_Count"),
        "lds_b": ival("LDS_Block_Size"),
        "scratch_b": ival("Scratch_Size"),
        "wg_max": _axis_product(row, "Workgroup_Size"),
        "grid_max": _axis_product(row, "Grid_Size"),
    }


def record_meta(dst, name, row):
    m = dst.get(name)
    if m is None:
        m = dict.fromkeys(META_NUM_KEYS, 0)
        dst[name] = m
    r = _meta_row(row)
    for k in META_NUM_KEYS:
        if r[k] > m[k]:
            m[k] = r[k]


def load_targets(path):
    if not path:
        return None, {}
    data = json.loads(Path(path).read_text())
    peaks = data.get("peaks") or {}
    targets = data.get("targets") or []
    if not isinstance(targets, list):
        raise SystemExit("--targets: targets must be a list")
    return targets, peaks


def apply_target(rec, targets, peaks):
    if not targets:
        return None
    for t in targets:
        if not isinstance(t, dict) or not t.get("match"):
            continue
        if t["match"].lower() not in rec["name"].lower():
            continue
        n = rec["calls"]
        sec = rec["total_ms"] / 1000.0
        if n <= 0 or sec <= 0:
            continue
        kind = t.get("kind")
        peak = t.get("peak")
        if isinstance(peak, str):
            if peak not in peaks:
                raise SystemExit(f"--targets: peak key {peak!r} not in peaks")
            peak = peaks[peak]
        try:
            peak_f = float(peak) if peak is not None else None
        except (TypeError, ValueError):
            peak_f = None
        out = {
            "match": t["match"],
            "kind": kind,
            "note": t.get("note", ""),
            "peak": peak_f,
        }
        if kind == "bandwidth":
            bpc = t.get("bytes_per_call")
            if bpc is None or peak_f is None:
                out["error"] = "bandwidth target needs bytes_per_call and peak"
            else:
                achieved = float(bpc) * n / sec / 1e9
                out["achieved"] = achieved
                out["unit"] = "GB/s"
                out["deficit_pct"] = max(0.0, 100.0 * (1.0 - achieved / peak_f)) if peak_f else None
        elif kind == "compute":
            fpc = t.get("flops_per_call")
            if fpc is None or peak_f is None:
                out["error"] = "compute target needs flops_per_call and peak"
            else:
                achieved = float(fpc) * n / sec / 1e12
                out["achieved"] = achieved
                out["unit"] = "TFLOP/s"
                out["deficit_pct"] = max(0.0, 100.0 * (1.0 - achieved / peak_f)) if peak_f else None
        else:
            out["error"] = "kind must be bandwidth or compute"
        if out.get("deficit_pct") is not None:
            rec["deficit_ms"] = rec["total_ms"] * out["deficit_pct"] / 100.0
        rec["target"] = out
        return out
    return None


def build_report(per, calls, kern, meta_b, selected, a, targets=None, peaks=None):
    total_ms = sum(sum(kern[b].values()) for b in selected)
    selected = sorted(selected)
    first_b, last_b = selected[0], selected[-1]
    agg = collections.defaultdict(lambda: {"calls": 0, "total_ms": 0.0, "bin_ms": {}})
    meta = {}
    for b in selected:
        for name, dur in kern[b].items():
            r = agg[name]
            r["calls"] += calls[b][name]
            r["total_ms"] += dur
            r["bin_ms"][b] = dur
        for name, m in meta_b[b].items():
            dst = meta.setdefault(name, dict.fromkeys(META_NUM_KEYS, 0))
            for k in META_NUM_KEYS:
                dst[k] = max(dst[k], m[k])
    records = []
    for name, r in agg.items():
        m = meta.get(name, dict.fromkeys(META_NUM_KEYS, 0))
        flags = []
        if m["scratch_b"] > 0:
            flags.append("spill")
        if m["lds_b"] >= 32768:
            flags.append("lds>=32KiB")
        rec = {
            "name": name,
            "class": classify(name),
            "calls": r["calls"],
            "total_ms": r["total_ms"],
            "mean_us": 1000.0 * r["total_ms"] / r["calls"] if r["calls"] else None,
            "share_pct": 100.0 * r["total_ms"] / total_ms if total_ms else 0.0,
            "bin_ms": {str(b): round(v, 4) for b, v in sorted(r["bin_ms"].items())},
            "first_ms": r["bin_ms"].get(first_b, 0.0),
            "last_ms": r["bin_ms"].get(last_b, 0.0),
            "per_bin_ms": r["total_ms"] / len(selected) if selected else 0.0,
            **m,
            "flags": flags,
            "deficit_ms": 0.0,
        }
        apply_target(rec, targets or [], peaks or {})
        records.append(rec)
    if a.sort == "deficit":
        records.sort(key=lambda r: (r["deficit_ms"], r["total_ms"]), reverse=True)
    else:
        records.sort(key=lambda r: r["total_ms"], reverse=True)
    class_totals = collections.Counter()
    for r in records:
        class_totals[r["class"]] += r["total_ms"]
    return {
        "csv": a.csv,
        "selected_bins": selected,
        "n_selected": len(selected),
        "warmup_bins": a.warmup_bins,
        "nkv_offset": a.nkv_offset,
        "total_ms": total_ms,
        "classes_ms": {k: round(v, 3) for k, v in class_totals.most_common()},
        "n_targets_matched": sum(1 for r in records if r.get("target")),
        "kernels": records,
    }


def print_report(rep, name_width=0, top=0):
    recs = rep["kernels"]
    if top > 0:
        recs = recs[:top]
    print(
        f"# target report csv={rep['csv']} bins={rep['selected_bins']} "
        f"n_bins={rep['n_selected']} warmup_bins={rep['warmup_bins']} "
        f"nkv_offset={rep['nkv_offset']} total_ms={rep['total_ms']:.1f}"
    )
    print("# classes(ms): " + " ".join(f"{k}={v:.1f}" for k, v in rep["classes_ms"].items()))
    if rep["n_targets_matched"]:
        print(f"# roofline targets matched: {rep['n_targets_matched']}")
    print(
        "# flags: spill = Scratch_Size > 0; names are full (--name-width cuts for layout only); "
        "n_kv label is tokens*(bin+1)+nkv_offset; warmup bins are excluded only with --report"
    )
    names = [
        (
            (r["name"][:name_width] + "…")
            if name_width and len(r["name"]) > name_width
            else r["name"]
        )
        for r in recs
    ]
    w_name = max([len("kernel")] + [len(x) for x in names]) if names else len("kernel")
    hdr = (
        f"{'kernel':{w_name}} {'class':11} {'calls':>7} {'us/call':>9} "
        f"{'total_ms':>9} {'share%':>6} {'first->last_ms':>17} "
        f"{'VGPR':>4} {'SGPR':>4} {'LDS_B':>7} {'ScrB':>6} {'flags':12} target"
    )
    print(hdr)
    for r, shown in zip(recs, names, strict=True):
        tgt = ""
        if r.get("target"):
            t = r["target"]
            if "error" in t:
                tgt = f"ERR:{t['error']}"
            else:
                unit = t.get("unit", "")
                tgt = f"{t.get('kind')} {t['achieved']:.2f}/{t['peak']:.2f} {unit} def={t['deficit_pct']:.1f}%"
        fl = ",".join(r["flags"]) or "-"
        grow = f"{r['first_ms']:.1f}->{r['last_ms']:.1f}"
        print(
            f"{shown:{w_name}} {r['class']:11} {r['calls']:7d} "
            f"{(r['mean_us'] or 0):9.1f} {r['total_ms']:9.1f} {r['share_pct']:6.2f} "
            f"{grow:>17} {r['vgpr']:4d} {r['sgpr']:4d} {r['lds_b']:7d} "
            f"{r['scratch_b']:6d} {fl:12} {tgt}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument(
        "--qsa", type=int, default=10, help="indexer calls per graph (QSA layers; Qwen4-35B-A3B=10)"
    )
    ap.add_argument(
        "--marker",
        help="kernel-name substring whose occurrence ends a ubatch/graph (non-indexer models, e.g. softcap_f32)",
    )
    ap.add_argument(
        "--marker-count",
        type=int,
        default=1,
        help="marker occurrences per ubatch bin (default 1)",
    )
    ap.add_argument(
        "--no-bins",
        action="store_true",
        help="aggregate the whole trace into one bin (inventory only; no marker/indexer)",
    )
    ap.add_argument(
        "--tokens", type=int, default=512, help="tokens per ubatch, for the n_kv column"
    )
    ap.add_argument("--json", action="store_true")
    ap.add_argument(
        "--decode",
        action="store_true",
        help="tg trace: keep short bins (per token) and aggregate per kernel",
    )
    ap.add_argument(
        "--steps",
        type=int,
        default=0,
        help="decode mode: keep the last N bins (default: all short)",
    )
    ap.add_argument(
        "--max-bin-ms", type=float, default=500.0, help="cutoff when --steps is 0 (default 500 ms)"
    )
    ap.add_argument(
        "--report",
        action="store_true",
        help="print target-ranking report with resource metadata and optional roofline join",
    )
    ap.add_argument(
        "--warmup-bins",
        type=int,
        default=0,
        help="exclude bins < N from --report aggregation (leading warmup)",
    )
    ap.add_argument(
        "--nkv-offset",
        type=int,
        default=0,
        help="additive correction for n_kv label: tokens*(bin+1)+offset",
    )
    ap.add_argument(
        "--name-width",
        type=int,
        default=0,
        help="cut displayed kernel names to N chars in --report (0 = full names)",
    )
    ap.add_argument(
        "--sort",
        choices=("time", "deficit"),
        default="time",
        help="--report ranking: total time or target deficit",
    )
    ap.add_argument(
        "--top",
        type=int,
        default=0,
        help="--report: print only top N kernels (0 = all)",
    )
    ap.add_argument(
        "--targets",
        help="JSON file of per-kernel analytic bytes/FLOPs and roofline peaks (see docstring)",
    )
    a = ap.parse_args()
    if a.warmup_bins < 0:
        sys.exit("--warmup-bins must be >= 0")
    targets, peaks = load_targets(a.targets)

    with Path(a.csv).open() as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        sys.exit("empty trace")
    per = collections.defaultdict(collections.Counter)
    calls = collections.defaultdict(collections.Counter)
    kern = collections.defaultdict(collections.Counter)
    meta_b = collections.defaultdict(dict)
    if a.marker:
        if a.marker_count < 1:
            sys.exit("--marker-count must be >= 1")
        ix = sorted(int(r["End_Timestamp"]) for r in rows if a.marker in r["Kernel_Name"])
        if not ix:
            sys.exit(f"no {a.marker!r} kernels in {a.csv}: cannot cut ubatch bins")
        bounds = [ix[i] for i in range(0, len(ix), a.marker_count)]
        for r in rows:
            s = int(r["Start_Timestamp"])
            b = bisect.bisect_left(bounds, s)
            dur = (int(r["End_Timestamp"]) - s) / 1e6
            per[b][classify(r["Kernel_Name"])] += dur
            calls[b][r["Kernel_Name"]] += 1
            kern[b][r["Kernel_Name"]] += dur
            record_meta(meta_b[b], r["Kernel_Name"], r)
    elif a.no_bins:
        for r in rows:
            s = int(r["Start_Timestamp"])
            dur = (int(r["End_Timestamp"]) - s) / 1e6
            per[0][classify(r["Kernel_Name"])] += dur
            calls[0][r["Kernel_Name"]] += 1
            kern[0][r["Kernel_Name"]] += dur
            record_meta(meta_b[0], r["Kernel_Name"], r)
    else:
        ix = sorted(
            int(r["Start_Timestamp"]) for r in rows if "lightning_indexer" in r["Kernel_Name"]
        )
        if not ix:
            sys.exit(
                f"no lightning_indexer kernels in {a.csv}: no indexer calls, cannot cut "
                "ubatch bins (model has no indexer, or this is not a prefill/decode trace); "
                "pass --marker for a non-indexer model"
            )

        bounds = [ix[i] for i in range(0, len(ix) - a.qsa + 1, a.qsa)]
        for r in rows:
            s = int(r["Start_Timestamp"])
            b = 0
            lo, hi = 0, len(bounds)
            while lo < hi:
                mid = (lo + hi) // 2
                if bounds[mid] <= s:
                    lo = mid + 1
                else:
                    hi = mid
            b = lo - 1
            if b < 0:
                continue
            dur = (int(r["End_Timestamp"]) - s) / 1e6
            per[b][classify(r["Kernel_Name"])] += dur
            calls[b][r["Kernel_Name"]] += 1
            kern[b][r["Kernel_Name"]] += dur
            record_meta(meta_b[b], r["Kernel_Name"], r)

    labels = [c for c, _ in CLASSES] + ["other"]
    out = []
    for b in sorted(per):
        row = {
            "bin": b,
            "n_kv": a.tokens * (b + 1) + a.nkv_offset,
            "total_ms": sum(per[b].values()),
        }
        for lab in labels:
            row[lab] = per[b][lab]
        out.append(row)

    if a.decode:
        bins = sorted(per)
        if a.no_bins:
            keep = bins
        elif a.steps:
            keep = bins[-a.steps :]
        else:
            keep = [b for b in bins if sum(per[b].values()) <= a.max_bin_ms]
        if a.warmup_bins:
            keep = [b for b in keep if b >= a.warmup_bins]
        if not keep:
            sys.exit(f"no decode bins under {a.max_bin_ms:g} ms: is this a tg trace?")
        if a.report:
            rep = build_report(per, calls, kern, meta_b, keep, a, targets, peaks)
            if a.json:
                print(json.dumps(rep, indent=1))
            else:
                print_report(rep, a.name_width, a.top)
            return
        print(f"# bins: {len(bins)} total, keeping {len(keep)} (last {a.steps or 'short'})")
        for b in bins:
            mark = "*" if b in keep else " "
            print(
                f"# {mark} bin {b:3d} {sum(per[b].values()):9.1f} ms "
                f"{sum(calls[b].values()):6d} kernels"
            )
        total = collections.Counter()
        count = collections.Counter()
        for b in keep:
            for name, dur in kern[b].items():
                total[name] += dur
                count[name] += calls[b][name]
        bins_total = sum(sum(per[b].values()) for b in keep)
        print(
            f"# {len(keep)} decode bins, median {statistics.median([sum(per[b].values()) for b in keep]):.1f} ms/bin"
        )
        print(f"{'kernel':48s} {'calls':>8} {'mean_us':>9} {'total_ms':>9} {'%':>6}")
        for name, dur in total.most_common():
            print(
                f"{name[:48]:48s} {count[name]:8d} {dur / count[name] * 1000:9.1f} "
                f"{dur:9.1f} {100 * dur / bins_total:6.1f}"
            )
        print(f"{'TOTAL':48s} {sum(count.values()):8d} {'':9s} {bins_total:9.1f} {100.0:6.1f}")
        print()
        by_class = collections.Counter()
        for name, dur in total.items():
            by_class[classify(name)] += dur
        print("by class: " + "  ".join(f"{k}={v:.1f} ms" for k, v in by_class.most_common()))
        return

    if a.report:
        selected = [b for b in sorted(per) if b >= a.warmup_bins]
        if not selected:
            sys.exit(f"no bins >= warmup-bins {a.warmup_bins} in trace")
        rep = build_report(per, calls, kern, meta_b, selected, a, targets, peaks)
        if a.json:
            print(json.dumps(rep, indent=1))
        else:
            print_report(rep, a.name_width, a.top)
        return

    if a.json:
        print(json.dumps(out, indent=1))
        return

    print(f"{'ub':>3} {'n_kv':>7} " + "".join(f"{lab:>11}" for lab in labels) + f"{'total':>10}")
    for r in out:
        print(
            f"{r['bin']:3d} {r['n_kv']:7d} "
            + "".join(f"{r[lab]:11.1f}" for lab in labels)
            + f"{r['total_ms']:10.1f}"
        )
    if len(out) > 1:
        first, last = out[0], out[-1]
        print(
            f"\ngrowth bin {first['bin']} -> {last['bin']} (n_kv {first['n_kv']} -> {last['n_kv']}):"
        )
        for lab in labels:
            if first[lab] > 0:
                print(
                    f"  {lab:12s} {first[lab]:8.1f} -> {last[lab]:8.1f} ms  "
                    f"x{last[lab] / first[lab]:5.2f}  (+{last[lab] - first[lab]:7.1f})"
                )
        print(
            f"  {'total':12s} {first['total_ms']:8.1f} -> {last['total_ms']:8.1f} ms  "
            f"x{last['total_ms'] / first['total_ms']:5.2f}"
        )


if __name__ == "__main__":
    main()
