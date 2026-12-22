#!/usr/bin/env python3
"""Sweep bench/run.py server across slot count, prompt prefix and draft width.

What: orchestrates sequential `bench/run.py server` invocations for a batch-size
ladder and shared-prefix vs distinct-prompt experiments, optionally sweeping
speculative draft widths. Each arm runs in a separate tag through the normal
server harness (same one-owner guard, GTT/JSONL/summary artifacts). At the end it
reads each arm through `report_runs.load_tag_rows` and writes a combined JSON
and TSV with decode/prefill/wall t/s, draft acceptance, digest and GTT peak.

Why: `run.py server` handles one (`--np`, `--prefix`, config) cell; this fills
the sweep gap without bypassing `run.py` or running two servers at once.

When: batch-serving throughput ladders, shared prefix page dedup checks and
MTP/DFlash width or batch interactions. For shared prefix, all streams receive
the same prompt (including when --prompts-file is supplied); distinct streams
receive rotated prompts (synthetic or from --prompts-file/--prompts-source).

Usage:
  bench/tools/batch_sweep.py TAG /path/to/llama-server \\
      --nps 1,2,4,8 --prefixes shared,distinct --reps 3 \\
      --ctx 16384 --pp 512 --tg 128 --kv q8_0
  bench/tools/batch_sweep.py TAG BIN --nps 1,4 --prefixes distinct \\
      --prompts-source bench/results/corpus-large.txt --pp 2048
  bench/tools/batch_sweep.py TAG BIN --dry-run

Not for: replacing `run.py server` in docs/evidence; it only schedules arms and
summarizes their artifacts. A failed arm stops the sweep by default.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import benv  # noqa: E402
import report_runs  # noqa: E402


def parse_list(value: str, kind):
    out = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        out.append(kind(part))
    if not out:
        raise argparse.ArgumentTypeError("list cannot be empty")
    return out


def build_prompts_source(path: str, max_np: int, prompt_chars: int, stride: int, workdir: Path):
    text = Path(path).read_text()
    if not text.strip():
        raise SystemExit(f"--prompts-source is empty: {path}")
    prompts = []
    width = max(prompt_chars, 64)
    step = max(stride, width)
    need = width + step * max(0, max_np - 1)
    while len(text) < need:
        text += "\n" + text
    for i in range(max_np):
        a = i * step
        piece = text[a : a + width].strip()
        if not piece:
            raise SystemExit(f"--prompts-source slice {i} empty at char {a}")
        prompts.append(piece)
    out = workdir / "prompts.json"
    out.write_text(json.dumps(prompts))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Sweep run.py server across np/prefix/draft-width arms"
    )
    ap.add_argument("tag")
    ap.add_argument("bin")
    ap.add_argument("--nps", default="1,2,4,8", help="comma-separated server -np values")
    ap.add_argument("--prefixes", default="shared,distinct", help="comma-separated prefix modes")
    ap.add_argument(
        "--spec-n-max-list",
        default="0",
        help="comma-separated --spec-draft-n-max values (0 omits the flag)",
    )
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--pp", type=int, default=512)
    ap.add_argument("--tg", type=int, default=128)
    ap.add_argument("--kv", default="q8_0")
    ap.add_argument("--model")
    ap.add_argument("--dev")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--prompts-file")
    ap.add_argument(
        "--prompts-source",
        help="optional real-text file; slice non-overlapping prompts of --prompt-chars with --prompt-stride-chars",
    )
    ap.add_argument("--prompt-chars", type=int, default=0, help="slice chars (default --pp * 4.5)")
    ap.add_argument(
        "--prompt-stride-chars", type=int, default=0, help="stride chars (default 2x slice)"
    )
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--kvu", action="store_true")
    ap.add_argument("--cache-reuse", type=int, default=0)
    ap.add_argument("--cache-prompt", action="store_true")
    ap.add_argument("--ignore-eos", action="store_true")
    ap.add_argument("--draft-model")
    ap.add_argument("--spec-type")
    ap.add_argument("--spec-draft-n-max", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="print commands and write no runs")
    ap.add_argument("--allow-failure", action="store_true", help="continue after a failed arm")
    ap.add_argument("--json-out", help="combined sweep JSON path")
    args = ap.parse_args()

    nps = parse_list(args.nps, int)
    prefixes = parse_list(args.prefixes, str)
    if any(p not in ("shared", "distinct") for p in prefixes):
        raise SystemExit("--prefixes must contain shared/distinct")
    widths = parse_list(args.spec_n_max_list, int)
    if args.spec_draft_n_max:
        widths = [args.spec_draft_n_max]

    tmpdir = None
    prompts_file = args.prompts_file
    if args.prompts_source:
        if prompts_file:
            raise SystemExit("pass either --prompts-file or --prompts-source, not both")
        tmpdir = tempfile.TemporaryDirectory(prefix="batch-sweep-", dir="/tmp/opencode")
        prompt_chars = args.prompt_chars or max(64, int(args.pp * 4.5))
        stride = args.prompt_stride_chars or 2 * prompt_chars
        prompts_file = str(
            build_prompts_source(
                args.prompts_source, max(nps), prompt_chars, stride, Path(tmpdir.name)
            )
        )

    run_py = str(HERE.parent / "run.py")
    commands = []
    arms = []
    for np in nps:
        for prefix in prefixes:
            for width in widths:
                suffix = f"np{np}-{prefix}"
                if width:
                    suffix += f"-s{width}"
                tag = f"{args.tag}-{suffix}"
                cmd = [
                    sys.executable,
                    run_py,
                    "server",
                    tag,
                    args.bin,
                    "--np",
                    str(np),
                    "--prefix",
                    prefix,
                    "--reps",
                    str(args.reps),
                    "--ctx",
                    str(args.ctx),
                    "--pp",
                    str(args.pp),
                    "--tg",
                    str(args.tg),
                    "--kv",
                    args.kv,
                ]
                for flag, val in (
                    ("--model", args.model),
                    ("--dev", args.dev),
                    ("--prompts-file", prompts_file),
                    ("--cache-reuse", str(args.cache_reuse) if args.cache_reuse else None),
                    ("--draft-model", args.draft_model),
                    ("--spec-type", args.spec_type),
                    ("--spec-draft-n-max", str(width) if width else None),
                ):
                    if val is not None:
                        cmd += [flag, val]
                for flag, on in (
                    ("--chat", args.chat),
                    ("--kvu", args.kvu),
                    ("--cache-prompt", args.cache_prompt),
                    ("--ignore-eos", args.ignore_eos),
                ):
                    if on:
                        cmd.append(flag)
                for env in args.env:
                    cmd += ["--env", env]
                commands.append(cmd)
                arms.append(
                    {
                        "tag": tag,
                        "np": np,
                        "prefix": prefix,
                        "spec_draft_n_max": width,
                    }
                )

    if args.dry_run:
        for cmd in commands:
            print("+ " + " ".join(cmd))
        if tmpdir:
            tmpdir.cleanup()
        return 0

    failed = []
    for cmd, arm in zip(commands, arms, strict=True):
        print("+ " + " ".join(cmd), flush=True)
        rc = subprocess.run(cmd).returncode
        if rc != 0:
            failed.append((arm["tag"], rc))
            if not args.allow_failure:
                break

    root = benv.get_path("BENCH_ROOT") / "results/runs"
    rows = []
    for arm in arms:
        if any(arm["tag"] == t for t, _ in failed):
            rows.append({**arm, "status": "failed"})
            continue
        try:
            runs = report_runs.load_tag_rows(arm["tag"], root, metric="auto")
        except (FileNotFoundError, ValueError) as exc:
            rows.append({**arm, "status": f"missing: {exc}"})
            continue
        for r in runs:
            rows.append(
                {
                    **arm,
                    "status": "ok",
                    "shape": r.shape,
                    "device": r.device,
                    "reps": r.reps,
                    "decode_tps": r.values.get("decode_tps"),
                    "decode_tps_mean": r.values.get("decode_tps_mean"),
                    "wall_tps": r.values.get("wall_tps"),
                    "prefill_tps": r.values.get("prefill_tps"),
                    "draft_acceptance": r.values.get("draft_acceptance"),
                    "latency_max_s": r.values.get("latency_max_s"),
                    "digest": r.digest,
                    "gtt_peak_mib": r.gtt.get("peak_mib"),
                    "gtt_headroom_mib": r.gtt.get("headroom_mib"),
                    "warnings": r.warnings,
                    "failures": r.failures,
                }
            )
    out = {
        "sweep_tag": args.tag,
        "bin": args.bin,
        "nps": nps,
        "prefixes": prefixes,
        "spec_n_max_list": widths,
        "reps": args.reps,
        "ctx": args.ctx,
        "pp": args.pp,
        "tg": args.tg,
        "kv": args.kv,
        "prompts_source": args.prompts_source,
        "prompts_file": args.prompts_file,
        "failed": failed,
        "arms": rows,
    }
    json_path = Path(args.json_out or (root / args.tag / f"sweep-{args.tag}.json"))
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(out, indent=2) + "\n")
    tsv_path = json_path.with_suffix(".tsv")
    cols = [
        "tag",
        "np",
        "prefix",
        "spec_draft_n_max",
        "status",
        "decode_tps",
        "decode_tps_mean",
        "wall_tps",
        "prefill_tps",
        "draft_acceptance",
        "gtt_peak_mib",
        "gtt_headroom_mib",
    ]
    lines = ["\t".join(cols)]
    for row in rows:
        lines.append(
            "\t".join(
                ""
                if row.get(c) is None
                else f"{row[c]:.4f}"
                if isinstance(row.get(c), float)
                else str(row[c])
                for c in cols
            )
        )
    tsv_path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"sweep artifacts: {json_path} {tsv_path}")
    if tmpdir:
        tmpdir.cleanup()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
