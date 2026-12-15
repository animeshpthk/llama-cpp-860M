#!/usr/bin/env -S uv run --quiet
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Vision (image projector) harness: wraps llama-mtmd-cli under run.py's guard.

What it measures: one image through the mmproj / vision path with `llama-mtmd-cli`
and parses the printed timings into structured fields:
  image_tokens, image_encode_ms, image_decode_ms,
  prompt_eval_ms, prompt_eval_tokens, prompt_eval_ms_per_tok, prompt_eval_tps,
  eval_ms, eval_runs, eval_ms_per_tok, eval_tps,
  load_ms, total_ms, total_tokens.
The mmproj encode/decode lines come from `mtmd batch encoding done in N ms` and
`image decoded (batch k/n) in N ms`; the rest come from the
`llama_perf_context_print:` block (`-lv 4` is required for it to be printed).

When to use: vision-path timing or OOM/flag probes (e.g. `-ub 4096`,
`--no-mmproj-offload`, `--image-max-tokens`).

What it is not for: text-only model benchmarks, quality gates, or tracing (use
rocprofv3 through the container when a kernel window is the question). It does
not bypass the one-owner rule: it imports run.py's package_busy()/PACKAGE_HOGS/
gpu_busy() and executes through run.execute, so the CPU/GPU power-package guard
and memory scope always apply.

Usage:
  uv run bench/mmproj.py vision-mm src/llama-arc/build/bin/llama-mtmd-cli \
    --image /tmp/opencode/vision/img1024.png \
    -- -ub 4096 --no-mmproj-offload

Output: results/runs/<TAG>/mmproj-<shape>-r<N>.log per rep and a `summary.tsv`
row with kind="mmproj", value = mean image_encode_ms (or total_ms when no image
encode line is printed), sd = spread across reps (0.00 for one rep), and note
carrying the mean parsed fields, flags, env and log path(s).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time
from pathlib import Path

import benv
from run import (
    MODEL,
    PACKAGE_HOGS,
    ClockSampler,
    GttSampler,
    append_summary,
    bin_sha,
    die,
    execute,
    gpu_busy,
    package_busy,
    run_dir,
    runtime_of,
)

DEFAULT_MMPROJ = str(
    benv.get_path(
        "BENCH_MMPROJ",
        "/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-mmproj-BF16.gguf",
    )
)
DEFAULT_PROMPT = "Describe this image in detail."
TIMEOUT_S = 3600


def assert_idle() -> None:
    """One-owner preflight. run.execute checks again; this keeps the rule in code."""
    busy = gpu_busy()
    if busy:
        die("another benchmark is running (one GPU owner): " + "; ".join(busy))
    if not os.environ.get("BENCH_ALLOW_BUSY"):
        hogs = package_busy()
        if hogs:
            die(
                "CPU-heavy work shares the power package with the GPU "
                "(set BENCH_ALLOW_BUSY=1 to override; "
                f"PACKAGE_HOGS={','.join(sorted(PACKAGE_HOGS))}): " + "; ".join(hogs)
            )


def parse_timings(text: str, warmup_images: int = 0) -> dict[str, float | int]:
    out: dict[str, float | int] = {}
    enc = [float(x) for x in re.findall(r"mtmd batch encoding done in\s+([0-9.]+)\s*ms", text)]
    if enc:
        out["image_batches"] = len(enc)
        out["image_encode_ms"] = sum(enc[warmup_images:])
    dec = [
        float(x) for x in re.findall(r"image decoded \(batch \d+/\d+\) in\s+([0-9.]+)\s*ms", text)
    ]
    if dec:
        out["image_decode_ms"] = sum(dec[warmup_images:])
    toks = [int(x) for x in re.findall(r"n_tokens_batch\s*=\s*(\d+)", text)]
    if toks:
        out["image_tokens"] = sum(toks[warmup_images:])
    m = re.search(r"llama_perf_context_print:\s+load time\s*=\s*([0-9.]+)\s*ms", text)
    if m:
        out["load_ms"] = float(m.group(1))
    m = re.search(
        r"llama_perf_context_print:\s+prompt eval time\s*=\s*([0-9.]+)\s+ms\s*/\s*"
        r"(\d+)\s+tokens\s*\(\s*([0-9.]+)\s+ms per token,\s*([0-9.]+)\s+tokens per second\)",
        text,
    )
    if m:
        out["prompt_eval_ms"] = float(m.group(1))
        out["prompt_eval_tokens"] = int(m.group(2))
        out["prompt_eval_ms_per_tok"] = float(m.group(3))
        out["prompt_eval_tps"] = float(m.group(4))
    m = re.search(
        r"llama_perf_context_print:\s+eval time\s*=\s*([0-9.]+)\s+ms\s*/\s*"
        r"(\d+)\s+(?:runs|tokens)\s*\(\s*([0-9.]+)\s+ms per token,\s*"
        r"([0-9.]+)\s+tokens per second\)",
        text,
    )
    if m:
        out["eval_ms"] = float(m.group(1))
        out["eval_runs"] = int(m.group(2))
        out["eval_ms_per_tok"] = float(m.group(3))
        out["eval_tps"] = float(m.group(4))
    m = re.search(
        r"llama_perf_context_print:\s+total time\s*=\s*([0-9.]+)\s+ms\s*/\s*(\d+)\s+tokens",
        text,
    )
    if m:
        out["total_ms"] = float(m.group(1))
        out["total_tokens"] = int(m.group(2))
    return out


def fmt(v: float | int | None, unit: str = "") -> str:
    if v is None:
        return "-"
    if isinstance(v, int):
        return f"{v}{unit}"
    return f"{v:.2f}{unit}"


def main() -> None:
    ap = argparse.ArgumentParser(
        description="llama-mtmd-cli vision path under run.py's one-owner guard",
        epilog=(
            "Extra unknown arguments are appended verbatim to llama-mtmd-cli, "
            "e.g. `-ub 4096 --no-mmproj-offload`; use `--` to separate them."
        ),
    )
    ap.add_argument("tag")
    ap.add_argument("bin")
    ap.add_argument("--image", required=True, help="image path passed as --image")
    ap.add_argument("--mmproj", default=DEFAULT_MMPROJ, help="projector GGUF (-mm)")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT, help="prompt text (-p)")
    ap.add_argument("--n", type=int, default=8, help="decode tokens (-n)")
    ap.add_argument("--ctx", type=int, default=8192, help="context size (-c)")
    ap.add_argument("--ub", type=int, default=0, help="ubatch (-ub); 0 = omit (binary default)")
    ap.add_argument(
        "--warmup-images",
        type=int,
        default=0,
        metavar="N",
        help="prepend N untimed copies of --image; report the last image's timings (hot path)",
    )
    ap.add_argument("--dev", default="ROCm0", help="backend device")
    ap.add_argument("--env", action="append", metavar="K=V")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--host", action="store_true", help="no ROCm: run the binary directly")
    ap.add_argument("--container", action="store_true", help="force distrobox + /opt/rocm")
    ap.add_argument("--bundle", action="store_true", help="force the bundle")
    ap.add_argument(
        "--clock-trace",
        action="store_true",
        help="write timestamped 0.1s sclk samples to clock-trace-<shape>.json",
    )
    ap.add_argument(
        "--gtt-trace",
        action="store_true",
        help="sample sysfs GTT at 0.1s; write gtt-trace-<shape>.json and note base/peak/tail",
    )
    ap.add_argument("--note", default="")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    if args.reps < 1:
        die("--reps must be >= 1")
    if args.warmup_images < 0:
        die("--warmup-images must be >= 0")

    assert_idle()
    d = run_dir(args.tag)
    stem = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(args.image).stem)
    shape = f"img-{stem}-n{args.n}-c{args.ctx}" + (f"-ub{args.ub}" if args.ub else "")
    argv = [
        args.bin,
        "-lv",
        "4",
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
        "--device",
        args.dev,
        "-m",
        MODEL,
        "-mm",
        args.mmproj,
        "-p",
        args.prompt,
        "-n",
        str(args.n),
        "-c",
        str(args.ctx),
    ]
    if args.ub > 0:
        argv += ["-ub", str(args.ub)]
    for _ in range(args.warmup_images + 1):
        argv += ["--image", args.image]
    argv += extra
    runtime = runtime_of(args)
    extra_env = list(args.env or [])
    reps_data: list[dict[str, float | int]] = []
    log_paths: list[str] = []
    rep_windows: list[dict[str, float | str]] = []
    sampler = ClockSampler(interval=0.1 if args.clock_trace else 0.5)
    sampler.start()
    gtt = GttSampler() if args.gtt_trace else None
    if gtt is not None:
        gtt.start()
    try:
        for rep in range(1, args.reps + 1):
            log = os.path.join(d, f"mmproj-{shape}-r{rep}.log")
            log_paths.append(log)
            t0 = time.monotonic()
            rc = execute(log, argv, runtime=runtime, extra_env=extra_env, timeout=TIMEOUT_S)
            t1 = time.monotonic()
            if rc != 0:
                die(f"llama-mtmd-cli failed rc={rc}, see {log}")
            rep_windows.append({"rep": rep, "start": t0, "end": t1, "log": log})
            parsed = parse_timings(Path(log).read_text(errors="ignore"), args.warmup_images)
            if args.warmup_images and parsed.get("image_batches", 0) < args.warmup_images + 1:
                die(
                    f"expected at least {args.warmup_images + 1} image encode batches, "
                    f"parsed {parsed.get('image_batches', 0)} from {log}"
                )
            if "image_encode_ms" not in parsed and "total_ms" not in parsed:
                die(f"no llama_perf_context_print/image timings parsed from {log}")
            reps_data.append(parsed)
            print(
                f"{args.tag} rep {rep}/{args.reps} "
                f"img_tok={fmt(parsed.get('image_tokens'))} "
                f"encode={fmt(parsed.get('image_encode_ms'), ' ms')} "
                f"decode={fmt(parsed.get('image_decode_ms'), ' ms')} "
                f"prompt_eval={fmt(parsed.get('prompt_eval_ms'), ' ms')}/"
                f"{fmt(parsed.get('prompt_eval_tokens'))}tok "
                f"({fmt(parsed.get('prompt_eval_tps'))} t/s) "
                f"eval={fmt(parsed.get('eval_ms'), ' ms')}/"
                f"{fmt(parsed.get('eval_runs'))}runs "
                f"load={fmt(parsed.get('load_ms'), ' ms')} "
                f"total={fmt(parsed.get('total_ms'), ' ms')}",
                flush=True,
            )
    finally:
        sampler.stop_flag.set()
        sampler.join(timeout=2)
        if gtt is not None:
            gtt.stop_flag.set()
            gtt.join(timeout=2)

    if gtt is not None:
        gtt_path = os.path.join(d, f"gtt-trace-{shape}.json")
        gtt.write_trace(
            gtt_path,
            args.tag,
            shape,
            {"reps": rep_windows, "logs": log_paths, "extra": extra, "env": extra_env},
        )
        print(f"{args.tag} gtt trace: {gtt_path}", flush=True)

    if args.clock_trace:
        trace_path = os.path.join(d, f"clock-trace-{shape}.json")
        with open(trace_path, "w") as f:
            json.dump(
                {
                    "tag": args.tag,
                    "shape": shape,
                    "interval_s": sampler.interval,
                    "samples": [
                        {"t": t, "mhz": mhz}
                        for t, mhz in zip(sampler.sample_times, sampler.samples, strict=True)
                    ],
                    "reps": rep_windows,
                },
                f,
            )
        print(f"{args.tag} clock trace: {trace_path}", flush=True)

    def mean_of(key: str):
        vals = [float(r[key]) for r in reps_data if key in r]
        return statistics.mean(vals) if vals else None

    values = [
        float(r["image_encode_ms"] if "image_encode_ms" in r else r["total_ms"]) for r in reps_data
    ]
    value = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    fields = (
        "image_tokens",
        "image_encode_ms",
        "image_batches",
        "image_decode_ms",
        "prompt_eval_ms",
        "prompt_eval_tokens",
        "prompt_eval_ms_per_tok",
        "prompt_eval_tps",
        "eval_ms",
        "eval_runs",
        "eval_ms_per_tok",
        "eval_tps",
        "load_ms",
        "total_ms",
        "total_tokens",
    )
    means = {k: mean_of(k) for k in fields}
    parsed_note = " ".join(f"{k}={fmt(means[k])}" for k in fields if means[k] is not None)
    flags = (
        f"dev={args.dev} n={args.n} ctx={args.ctx} ub={args.ub} "
        f"warmup_images={args.warmup_images} "
        f"prompt={args.prompt!r} image={args.image} mmproj={args.mmproj} "
        f"extra={' '.join(extra) if extra else 'none'} "
        f"env={','.join(extra_env) if extra_env else 'none'} "
        f"logs={','.join(log_paths)}" + (f" {gtt.note()}" if gtt is not None else "")
    )
    note = " ".join(part for part in (parsed_note, flags, args.note) if part)
    note = note.replace("\t", " ").replace("\n", " ")
    print(
        f"{args.tag} mmproj {shape} {args.dev} reps={args.reps} {sampler.result()}"
        f"{'' if gtt is None else ' ' + gtt.note()} "
        f"-> {'encode' if all('image_encode_ms' in r for r in reps_data) else 'total'} "
        f"{value:.2f} ± {sd:.2f} ms  log={log_paths[-1]}"
    )
    append_summary(
        d,
        date=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        tag=args.tag,
        kind="mmproj",
        shape=shape,
        device=args.dev,
        reps=args.reps,
        value=f"{value:.2f}",
        sd=f"{sd:.2f}",
        bin=os.path.basename(args.bin),
        sha=bin_sha(args.bin),
        sclk=sampler.result(),
        note=note,
    )


if __name__ == "__main__":
    main()
