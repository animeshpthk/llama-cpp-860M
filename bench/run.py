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
  run.py op     TAG BIN OP     [--case "k=v,..." --env K=V]  # test-backend-ops perf
  run.py k      TAG BASE TEST  [--env-base K=V --env-test K=V --ctx N --chunks N]
  run.py ppl    TAG PERPLEXITY [--ctx N --chunks N --ub N --env K=V]  # plain PPL, decode check
  run.py server TAG BIN [--np N --kvu --cache-reuse N --ctx N --pp N --tg N --reps N
                         --prefix distinct|shared --cache-prompt --env K=V]  # multi-stream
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
binary's commit.

One GPU owner: every command refuses to start while another llama-bench /
llama-perplexity is running.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import glob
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


# ---------------------------------------------------------------- infrastructure


def die(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(2)


OWNERS = {"llama-bench", "llama-perplexity", "llama-server"}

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
    """In-run sclk. Sampling after a run reads the idle clock and is useless."""

    def __init__(self, interval: float = 0.5) -> None:
        super().__init__(daemon=True)
        self.stop_flag = threading.Event()
        self.samples: list[int] = []
        self.sample_times: list[float] = []
        self.interval = interval

    def run(self) -> None:
        while not self.stop_flag.is_set():
            now = time.monotonic()
            try:
                with open(SCLK_F) as f:
                    for line in f:
                        if "*" in line:
                            m = re.search(r"(\d+)Mhz", line)
                            if m:
                                self.samples.append(int(m.group(1)))
                                self.sample_times.append(now)
                            break
            except OSError:
                pass
            self.stop_flag.wait(self.interval)

    def result(self) -> str:
        if not self.samples:
            return "sclk -/-"
        return f"sclk {statistics.mean(self.samples):.0f}/{max(self.samples)}MHz"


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

    def one(binary: str, label: str, run: int) -> tuple[str, str, GttSampler | None]:
        log = os.path.join(d, f"{label}-{shape}-{run}.log")
        sampler = ClockSampler()
        sampler.start()
        gtt = GttSampler() if getattr(args, "gtt_trace", False) else None
        if gtt is not None:
            gtt.start()
        try:
            rc = execute(
                log,
                [
                    binary,
                    "-m",
                    MODEL,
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
                ],
                runtime=runtime,
                extra_env=extra,
            )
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
        if rc != 0:
            die(f"run failed, see {log}")
        return sampler.result(), log, gtt

    if args.mode == "abs":
        clk, log, gtt = one(args.bins[0], "abs", 1)
        v, sd = parse_lb(log)
        gtt_note = f" {gtt.note()}" if gtt is not None else ""
        print(
            f"{args.tag} {shape} {args.dev} reps={args.reps} {clk}"
            f"{'' if gtt is None else ' ' + gtt.note()} -> {v:.2f} ± {sd:.2f}"
        )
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
            note=(args.note or "") + kv_note + gtt_note,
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
        note=(args.note or "") + kv_note,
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
        note=f"model={os.path.basename(model)} kv={ctk}/{ctv}",
    )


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
    rc = execute(log, argv, runtime_of(args), extra_env=list(args.env or []))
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
            sclk="",
            note="env=" + ",".join(args.env or []) if args.env else "",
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
        sclk="",
        note="",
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


def kill_leftover_server(port: int, binary: str) -> list[int]:
    """Fallback: any llama-server still holding our private port gets killed."""
    names = {os.path.basename(binary), "llama-server"}
    killed: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().decode(errors="ignore").split("\0")
        except OSError:
            continue
        argv = [a for a in argv if a]
        if not argv or os.path.basename(argv[0]) not in names:
            continue
        has_port = any(
            argv[i] == "--port" and i + 1 < len(argv) and argv[i + 1] == str(port)
            for i in range(len(argv))
        )
        if not has_port:
            continue
        try:
            os.kill(int(entry.name), signal.SIGKILL)
            killed.append(int(entry.name))
        except ProcessLookupError:
            pass
    return killed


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

    Per rep (wall = client wall for the concurrent round):
      aggregate decode t/s = sum(predicted_n) / wall
      aggregate prompt t/s = sum(prompt_n) / wall
      per-stream latency  = client request wall: mean and max

    summary.tsv row:
      kind  = "server"
      shape = np<N>-kvu<0|1>-cr<CACHE_REUSE>-<prefix>-ctx<N>-pp<N>-tg<N>
      value = mean over reps of aggregate decode t/s
      sd    = sample stdev over reps of aggregate decode t/s (round spread);
              0.00 with one rep
      note  = aggregate prompt t/s, flags (kvu, cache-reuse, cache-prompt,
              prefix), env and server log path

    Not for: TTFT (add a streaming endpoint if that is the question) or quality;
    it measures serving throughput, not numerics.
    """
    if args.np < 1:
        die("--np must be >= 1")
    if args.reps < 1:
        die("--reps must be >= 1")
    check_busy()
    d = run_dir(args.tag)
    if args.chat and not args.prompts_file:
        die("--chat requires --prompts-file (use --prompts-file real-prompts.json)")
    pp_label = "file" if args.prompts_file else str(args.pp)
    shape = (
        f"np{args.np}-kvu{int(args.kvu)}-cr{args.cache_reuse}-{args.prefix}"
        f"-ctx{args.ctx}-pp{pp_label}-tg{args.tg}"
        + ("-pf" if args.prompts_file else "")
        + ("-chat" if args.chat else "")
    )
    stamp = time.strftime("%Y%m%d-%H%M%S")
    log_path = os.path.join(d, f"server-{shape}-{stamp}.log")
    jsonl_path = os.path.join(d, f"server-{shape}-{stamp}.jsonl")
    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    runtime = runtime_of(args)
    extra_env = list(args.env or [])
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
    if getattr(args, "lv", None) is not None:
        argv += ["-lv", str(args.lv)]
    if args.chat:
        argv.append("--jinja")
    if getattr(args, "chat_template_file", None):
        argv += ["--chat-template-file", args.chat_template_file]
    argv += ["--host", "127.0.0.1", "--port", str(port)]

    if args.prompts_file:
        raw_prompts = json.loads(Path(args.prompts_file).read_text())
        if (
            not isinstance(raw_prompts, list)
            or not raw_prompts
            or not all(isinstance(p, str) and p.strip() for p in raw_prompts)
        ):
            die("--prompts-file must be a non-empty JSON array of non-empty strings")
        prompts = [raw_prompts[i % len(raw_prompts)] for i in range(args.np)]
    else:
        n_chars = max(64, int(args.pp * SERVER_CPT))
        prompts = [server_prompt(i, n_chars, args.prefix) for i in range(args.np)]

    sampler = ClockSampler()
    sampler.start()
    gtt = GttSampler() if getattr(args, "gtt_trace", False) else None
    if gtt is not None:
        gtt.start()
    proc: subprocess.Popen | None = None
    round_dec: list[float] = []
    round_prompt: list[float] = []
    round_lat: list[float] = []
    try:
        os.makedirs(d, exist_ok=True)
        with open(log_path, "w") as logf:
            proc = subprocess.Popen(
                wrap_argv(argv, runtime, extra_env),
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
        if getattr(args, "hold_s", 0.0) > 0:
            time.sleep(args.hold_s)

        def one(stream: int, barrier: threading.Barrier) -> dict:
            barrier.wait(timeout=120)
            t0 = time.perf_counter()
            if args.chat:
                endpoint = "/v1/chat/completions"
                payload = {
                    "messages": [{"role": "user", "content": prompts[stream]}],
                    "max_tokens": args.tg,
                    "temperature": 0,
                    "top_k": 1,
                    "seed": 1,
                    "cache_prompt": args.cache_prompt,
                    "ignore_eos": args.ignore_eos,
                }
            else:
                endpoint = "/completion"
                payload = {
                    "prompt": prompts[stream],
                    "n_predict": args.tg,
                    "temperature": 0,
                    "top_k": 1,
                    "seed": 1,
                    "cache_prompt": args.cache_prompt,
                    "ignore_eos": args.ignore_eos,
                }
            req = urllib.request.Request(
                base_url + endpoint,
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=7200) as r:
                body = json.loads(r.read())
            wall = time.perf_counter() - t0
            t = body.get("timings") or {}
            row = {
                "stream": stream,
                "wall_s": round(wall, 4),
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
            return row

        with open(jsonl_path, "w") as jf:
            for rep in range(1, args.reps + 1):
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
                jf.flush()
        if getattr(args, "hold_s", 0.0) > 0:
            time.sleep(args.hold_s)
    finally:
        if proc is not None:
            stop_server(proc)
            leftovers = kill_leftover_server(port, args.bin)
            if leftovers:
                print(f"killed leftover llama-server pids: {leftovers}", file=sys.stderr)
        sampler.stop_flag.set()
        sampler.join(timeout=2)
        if gtt is not None:
            gtt.stop_flag.set()
            gtt.join(timeout=2)
            gtt.write_trace(
                os.path.join(d, f"gtt-trace-{shape}.json"),
                args.tag,
                shape,
                {"hold_s": getattr(args, "hold_s", 0.0), "log": log_path},
            )

    mean_dec = statistics.mean(round_dec)
    sd_dec = statistics.stdev(round_dec) if len(round_dec) > 1 else 0.0
    mean_pp = statistics.mean(round_prompt)
    print(
        f"{args.tag} server {shape} {args.dev} reps={args.reps} {sampler.result()} -> "
        f"decode {mean_dec:.2f} ± {sd_dec:.2f} t/s  prompt {mean_pp:.2f} t/s  "
        f"max stream latency {max(round_lat):.2f}s  jsonl={jsonl_path}"
    )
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
        note=f"prompt_tps={mean_pp:.2f} {flags}" + (f" {args.note}" if args.note else ""),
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
    sv.add_argument("--host", action="store_true", help="no ROCm: run the binary directly")
    sv.add_argument("--container", action="store_true", help="force distrobox + /opt/rocm")
    sv.add_argument("--bundle", action="store_true", help="force the bundle")
    sv.add_argument("--note", default="")

    bu = sub.add_parser("bundle", help="self-contained ROCm runtime next to a HIP build")
    bu.add_argument("out")
    bu.add_argument("bins", nargs="?", default=os.path.join(ROOT, "src/llama-igpu/build/bin"))
    bu.add_argument("--arch", default="gfx1152")

    a = ap.parse_args()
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
    elif a.cmd == "op":
        cmd_op(a)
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
