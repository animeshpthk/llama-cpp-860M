#!/usr/bin/env -S uv run --quiet
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Canonical benchmark runner for llama-cpp-860M. One entry point, fixed flags.

  run.py b abs  TAG BIN DEPTH  [--pp N --tg N --dev D --reps N --host --env K=V --note S]
  run.py suite  TAG BIN  [--depths 16384,65536,131072] [same b options]   # depth ladder
  run.py b pair TAG BIN_A BIN_B DEPTH  [same options]        # A B B A, order-reversed
  run.py p      TAG BIN DEPTH  [--pp N --tg N --qsa N --kv T]  # rocprofv3 kernel trace
  run.py op     TAG BIN OP     [--case "k=v,..." --env K=V]  # test-backend-ops perf
  run.py k      TAG BASE TEST  [--env-base K=V --env-test K=V --ctx N --chunks N]
  run.py ppl    TAG PERPLEXITY [--ctx N --chunks N --ub N --env K=V]  # plain PPL, decode check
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
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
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
GUARD = [
    "systemd-run",
    "--user",
    "--scope",
    "-q",
    "-p",
    "MemoryMax=27G",
    "-p",
    "MemorySwapMax=0",
    "--",
]
BASE_ENV = ["GGML_CUDA_ENABLE_UNIFIED_MEMORY=0"]
SCLK_F = "/sys/class/drm/card0/device/pp_dpm_sclk"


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

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.stop_flag = threading.Event()
        self.samples: list[int] = []

    def run(self) -> None:
        while not self.stop_flag.is_set():
            try:
                with open(SCLK_F) as f:
                    for line in f:
                        if "*" in line:
                            m = re.search(r"(\d+)Mhz", line)
                            if m:
                                self.samples.append(int(m.group(1)))
                            break
            except OSError:
                pass
            self.stop_flag.wait(0.5)

    def result(self) -> str:
        if not self.samples:
            return "sclk -/-"
        return f"sclk {statistics.mean(self.samples):.0f}/{max(self.samples)}MHz"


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


def execute(
    log_path: str, argv: list[str], runtime: str, extra_env: list[str], timeout: int | None = None
) -> int:
    """Run argv under the memory guard, logging output. No shell anywhere."""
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


def lb_flags(
    depth: int, pp: int, tg: int, dev: str, reps: int, kv: str = "q8_0", ub: int = 0
) -> list[str]:
    """llama-bench flags. `ub` > 0 overrides the compute ubatch (`-ub`); 0 keeps
    the binary default (512). Raises the rows per weight read, so it is the knob
    that tests whether a matmul-bound shape is limited by weight reuse."""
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
        kv,
        "--device",
        dev,
    ]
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

    def one(binary: str, label: str, run: int) -> str:
        log = os.path.join(d, f"{label}-{shape}-{run}.log")
        sampler = ClockSampler()
        sampler.start()
        rc = execute(
            log,
            [
                binary,
                "-m",
                MODEL,
                *lb_flags(args.depth, args.pp, args.tg, args.dev, args.reps, args.kv, args.ub),
            ],
            runtime=runtime,
            extra_env=extra,
        )
        sampler.stop_flag.set()
        sampler.join(timeout=2)
        if rc != 0:
            die(f"run failed, see {log}")
        return sampler.result(), log

    if args.mode == "abs":
        clk, log = one(args.bins[0], "abs", 1)
        v, sd = parse_lb(log)
        print(f"{args.tag} {shape} {args.dev} reps={args.reps} {clk} -> {v:.2f} ± {sd:.2f}")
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
            note=args.note or "",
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
        note=args.note or "",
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
            env_base=None,
            env_test=pair.get("env"),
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
                kv=kv,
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
                    kv=kv,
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
            env_base=None,
            env_test=entry.get("env"),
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
    if args.depth > TRACE_MAX_DEPTH:
        die(
            f"refusing a trace at d={args.depth}: >{TRACE_MAX_DEPTH} crashed the host on 2026-12-12"
        )
    d = run_dir(args.tag)
    shape = f"tg{args.tg}@d{args.depth}" if args.tg else f"pp{args.pp}@d{args.depth}"
    pref = os.path.join(d, f"trace-{shape}")
    for f in os.listdir(d):
        if f.startswith(os.path.basename(pref)) and f.endswith(".csv"):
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
            MODEL,
            *lb_flags(
                args.depth, 0 if args.tg else args.pp, args.tg, args.dev, 1, args.kv, args.ub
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
    with open(out, "w") as fh:
        fh.write(
            f"# {time.strftime('%Y-%m-%dT%H:%M:%S%z')} {sampler.result()} "
            f"{os.path.basename(args.bin)} sha={bin_sha(args.bin)} "
            f"depth={args.depth} pp={args.pp} qsa={args.qsa}\n"
        )
        fh.flush()
        subprocess.run(
            [
                sys.executable,
                os.path.join(os.path.dirname(__file__), "tools/trace_bins.py"),
                os.path.join(d, csv[0]),
                "--qsa",
                str(args.qsa),
                "--tokens",
                "1" if args.tg else str(args.tokens),
                *(["--decode", "--steps", str(args.tg)] if args.tg else []),
            ],
            stdout=fh,
        )
    print(Path(out).read_text())
    append_summary(
        d,
        date=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        tag=args.tag,
        kind="trace",
        shape=shape,
        device=args.dev,
        reps=1,
        value=csv[0],
        sd="",
        bin=os.path.basename(args.bin),
        sha=bin_sha(args.bin),
        sclk=sampler.result(),
        note="",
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


def ppl_flags(ctx: int, chunks: int, kv: str, dev: str | None = None, ub: int = 512) -> list[str]:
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
        kv,
    ]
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
    log = os.path.join(d, f"logits-{os.path.basename(args.bin)}-{args.kv}.log")
    rc = execute(
        log,
        [args.bin, *ppl_flags(args.ctx, args.chunks, args.kv, args.dev), "--save-all-logits", out],
        runtime=runtime_of(args),
        extra_env=list(args.env or []),
    )
    if rc != 0:
        die(f"logits run failed, see {log}")
    mb = os.path.getsize(out) / 2**20
    print(f"{args.tag} logits {args.kv} {mb:.0f} MiB -> {out}")
    append_summary(
        d,
        date=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        tag=args.tag,
        kind="logits",
        shape=f"ctx{args.ctx}-chunks{args.chunks}-{args.kv}",
        device=args.dev,
        reps=args.chunks,
        value=out,
        sd="",
        bin=os.path.basename(args.bin),
        sha=bin_sha(args.bin),
        sclk="",
        note=f"kv={args.kv}",
    )


def cmd_kld(args) -> None:
    """Perplexity + KLD against the same-binary control (the acceptance gate)."""
    d = run_dir(args.tag)
    base_kld = getattr(args, "base_kld", None) or os.path.join(
        ROOT, "results", f"kld-base-{args.tag}.kld"
    )
    common = ppl_flags(
        args.ctx, args.chunks, getattr(args, "kv", "q8_0"), getattr(args, "dev", None)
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
    rc = execute(
        log,
        [args.bin, *ppl_flags(args.ctx, args.chunks, args.kv, args.dev, args.ub)],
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
        p.add_argument("--env", action="append", metavar="K=V")
        p.add_argument(
            "--ub",
            type=int,
            default=0,
            help="compute ubatch (-ub); 0 = binary default (512). Tests weight reuse",
        )
        p.add_argument("--note", default="")

    b = sub.add_parser("b", help="llama-bench: abs or order-reversed pair")
    b.add_argument("mode", choices=("abs", "pair"))
    common(b)

    su = sub.add_parser("suite", help="standard depth ladder (16K/64K/128K) for one binary")
    su.add_argument("tag")
    su.add_argument("bin", nargs="?")
    su.add_argument("--plan", help="JSON plan: builds, depths, kv, quality")
    su.add_argument("--depths", help="override, e.g. 0,16384,65536,131072")
    su.add_argument("--kv", default="q8_0", help="KV cache type (q8_0, q4_0, f16)")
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
    p.add_argument("--qsa", type=int, default=10, help="indexer calls per graph (Qwen4 = 10)")
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--kv", default="q8_0", help="KV cache type (q8_0, q4_0, f16)")
    p.add_argument("--env", action="append", metavar="K=V")
    p.add_argument(
        "--ub",
        type=int,
        default=0,
        help="compute ubatch (-ub); 0 = binary default (512)",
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
    lg.add_argument("--ctx", type=int, default=512)
    lg.add_argument("--chunks", type=int, default=4)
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
    k.add_argument("--dev", help="backend device (needed on a dual-backend binary)")
    k.add_argument("--base-kld", help="reuse this base logits file")
    k.add_argument("--ctx", type=int, default=512)
    k.add_argument("--chunks", type=int, default=4)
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
    pp.add_argument("--kv", default="q8_0")
    pp.add_argument("--dev", help="backend device (needed on a dual-backend binary)")
    pp.add_argument("--env", action="append", metavar="K=V")
    pp.add_argument("--timeout", type=int, default=7200)
    pp.add_argument("--container", action="store_true", help="force distrobox + /opt/rocm")
    pp.add_argument("--bundle", action="store_true", help="force the bundle")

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
    elif a.cmd == "bundle":
        cmd_bundle(a)


if __name__ == "__main__":
    main()
