#!/usr/bin/env -S uv run --quiet
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Canonical benchmark runner for llama-cpp-860M. One entry point, fixed flags.

  run.py b abs  TAG BIN DEPTH  [--pp N --tg N --dev D --reps N --host --env K=V --note S]
  run.py b pair TAG BIN_A BIN_B DEPTH  [same options]        # A B B A, order-reversed
  run.py p      TAG BIN DEPTH  [--pp N --qsa N --tokens N]   # rocprofv3 + ubatch bins
  run.py op     TAG BIN OP     [--case "k=v,..." --env K=V]  # test-backend-ops perf
  run.py k      TAG BASE TEST  [--env-base K=V --env-test K=V --ctx N --chunks N]
  run.py bundle OUT [BIN_DIR]  [--arch gfx1152]              # self-contained ROCm runtime

Why Python and not shell: the two harness failures we had were shell argument
bugs (a pkill that matched its own command line, a nested heredoc). Everything
here composes argv lists; the only shell left is the short container-side glue
that has to run where /opt/rocm lives.

Output: results/runs/<TAG>/ holds raw logs plus summary.tsv (date, tag, kind,
shape, device, reps, value, sd, bin, sha, sclk, note). That file is the index to
compare runs months later, so every run records the in-run mean clock and the
binary's commit.

One GPU owner: every command refuses to start while another llama-bench /
llama-perplexity is running.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time

ROOT = os.environ.get("ROOT", "/var/home/fine/llama-swap/bench/direct")
MODEL = os.environ.get(
    "MODEL", "/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
CORPUS = os.environ.get("CORPUS", os.path.join(ROOT, "results/corpus-large.txt"))
RUNS = os.path.join(ROOT, "results/runs")

PP, TG, REPS, DEV = 2048, 0, 3, "ROCm0"
DEPTH_DEFAULT = 16384
TRACE_MAX_DEPTH = 16384          # a 64K trace hard-crashed this host on 2026-12-12
CONTAINER = "steambox"
ROCM_PATH = "/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin"
GUARD = ["systemd-run", "--user", "--scope", "-q",
         "-p", "MemoryMax=27G", "-p", "MemorySwapMax=0", "--"]
BASE_ENV = ["GGML_CUDA_ENABLE_UNIFIED_MEMORY=0"]
SCLK_F = "/sys/class/drm/card0/device/pp_dpm_sclk"


# ---------------------------------------------------------------- infrastructure

def die(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(2)


def gpu_busy() -> bool:
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().decode(errors="ignore")
        except OSError:
            continue
        if "llama-bench" in cmd or "llama-perplexity" in cmd:
            if int(pid) != os.getpid():
                return True
    return False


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
        return subprocess.run(["git", "-C", d, "rev-parse", "--short=12", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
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
    cols = ["date", "tag", "kind", "shape", "device", "reps", "value", "sd",
            "bin", "sha", "sclk", "note"]
    if not os.path.exists(f):
        with open(f, "w") as fh:
            fh.write("\t".join("#" + c if c == "date" else c for c in cols) + "\n")
    with open(f, "a") as fh:
        fh.write("\t".join(str(kw.get(c, "")) for c in cols) + "\n")


def execute(log_path: str, argv: list[str], container: bool, extra_env: list[str]) -> int:
    """Run argv under the memory guard, in or out of the container, logging output."""
    if gpu_busy():
        die("another benchmark is running (one GPU owner); wait for it to finish")
    inner = GUARD + ["env"] + BASE_ENV + extra_env + argv
    if container:
        inner = ["distrobox", "enter", CONTAINER, "--", "env",
                 "LD_LIBRARY_PATH=/opt/rocm/lib", f"PATH={ROCM_PATH}"] + inner
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w") as log:
        rc = subprocess.run(inner, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        print(f"--- run failed rc={rc}; tail of {log_path}:", file=sys.stderr)
        with open(log_path) as fh:
            print("".join(fh.readlines()[-6:]), file=sys.stderr)
    return rc


def lb_flags(depth: int, pp: int, tg: int, dev: str, reps: int) -> list[str]:
    return ["-p", str(pp), "-n", str(tg), "-d", str(depth), "-r", str(reps),
            "-fa", "on", "-ngl", "999", "-t", "7", "-lm", "mmap", "-lzm", "on",
            "-ot", "per_layer_token_embd=CPU", "-ctk", "q8_0", "-ctv", "q8_0",
            "--device", dev]


def parse_lb(log_path: str) -> tuple[float, float]:
    txt = open(log_path).read()
    m = re.search(r"(?:pp|tg)\d+(?: @ d\d+)?\s*\|\s*([0-9.]+)\s*±\s*([0-9.]+)", txt)
    if not m:
        die(f"could not parse a result row from {log_path}")
    return float(m.group(1)), float(m.group(2))


# ------------------------------------------------------------------- subcommands

def cmd_bench(args) -> None:
    d = run_dir(args.tag)
    shape = f"pp{args.pp}" + (f"-tg{args.tg}" if args.tg else "") + f"@d{args.depth}"
    extra = list(args.env or [])
    host = args.host

    def one(binary: str, label: str, run: int) -> str:
        log = os.path.join(d, f"{label}-{shape}-{run}.log")
        sampler = ClockSampler()
        sampler.start()
        rc = execute(log, [binary, "-m", MODEL] + lb_flags(args.depth, args.pp, args.tg,
                                                           args.dev, args.reps),
                     container=not host, extra_env=extra)
        sampler.stop_flag.set()
        sampler.join(timeout=2)
        if rc != 0:
            die(f"run failed, see {log}")
        return sampler.result(), log

    if args.mode == "abs":
        clk, log = one(args.bins[0], "abs", 1)
        v, sd = parse_lb(log)
        print(f"{args.tag} {shape} {args.dev} reps={args.reps} {clk} -> {v:.2f} ± {sd:.2f}")
        append_summary(d, date=time.strftime("%Y-%m-%dT%H:%M:%S%z"), tag=args.tag,
                       kind="abs", shape=shape, device=args.dev, reps=args.reps,
                       value=f"{v:.2f}", sd=f"{sd:.2f}",
                       bin=os.path.basename(args.bins[0]), sha=bin_sha(args.bins[0]),
                       sclk=clk, note=args.note or "")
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
    print(f"{args.tag} {shape}: A {a1:.2f}/{a2:.2f}  B {b1:.2f}/{b2:.2f}  "
          f"paired {d1:+.2f}% / {d2:+.2f}%  mean {(d1 + d2) / 2:+.2f}%")
    append_summary(d, date=time.strftime("%Y-%m-%dT%H:%M:%S%z"), tag=args.tag,
                   kind="pair", shape=shape, device=args.dev, reps=args.reps,
                   value=f"A={a1:.2f},{a2:.2f}", sd=f"B={b1:.2f},{b2:.2f}",
                   bin=f"{os.path.basename(args.bins[0])}/{os.path.basename(args.bins[1])}",
                   sha=f"{bin_sha(args.bins[0])}/{bin_sha(args.bins[1])}",
                   sclk=runs[("A", 1)][0], note=args.note or "")


def cmd_profile(args) -> None:
    if args.depth > TRACE_MAX_DEPTH:
        die(f"refusing a trace at d={args.depth}: >{TRACE_MAX_DEPTH} crashed the host on 2026-12-12")
    d = run_dir(args.tag)
    pref = os.path.join(d, f"trace-pp{args.pp}@d{args.depth}")
    for f in os.listdir(d):
        if f.startswith(os.path.basename(pref)) and f.endswith(".csv"):
            os.remove(os.path.join(d, f))
    log = pref + ".log"
    sampler = ClockSampler()
    sampler.start()
    rc = execute(log, ["rocprofv3", "--kernel-trace", "-f", "csv", "-o", pref, "--",
                       args.bin, "-m", MODEL] + lb_flags(args.depth, args.pp, 0, args.dev, 1),
                 container=True, extra_env=[])
    sampler.stop_flag.set()
    sampler.join(timeout=2)
    if rc != 0:
        die(f"trace failed, see {log}")
    csv = sorted(f for f in os.listdir(d) if f.startswith(os.path.basename(pref)) and f.endswith(".csv"))
    if not csv:
        die(f"no csv produced for {pref}")
    out = pref + ".txt"
    with open(out, "w") as fh:
        fh.write(f"# {time.strftime('%Y-%m-%dT%H:%M:%S%z')} {sampler.result()} "
                 f"{os.path.basename(args.bin)} sha={bin_sha(args.bin)} "
                 f"depth={args.depth} pp={args.pp} qsa={args.qsa}\n")
        fh.flush()
        subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "tools/trace_bins.py"),
                        os.path.join(d, csv[0]), "--qsa", str(args.qsa),
                        "--tokens", str(args.tokens)], stdout=fh)
    print(open(out).read())
    append_summary(d, date=time.strftime("%Y-%m-%dT%H:%M:%S%z"), tag=args.tag,
                   kind="trace", shape=f"pp{args.pp}@d{args.depth}", device=args.dev,
                   reps=1, value=csv[0], sd="", bin=os.path.basename(args.bin),
                   sha=bin_sha(args.bin), sclk=sampler.result(), note="")


def cmd_op(args) -> None:
    d = run_dir(args.tag)
    tag = args.op + ("-" + re.sub(r"[,=]", "_", args.case) if args.case else "")
    log = os.path.join(d, f"op-{tag}.log")
    argv = [args.bin, "perf", "-o", args.op, "-b", args.dev]
    if args.case:
        argv += ["-p", args.case]
    rc = execute(log, argv, container=True, extra_env=list(args.env or []))
    if rc != 0:
        die(f"op bench failed, see {log}")
    line = next((ln.strip() for ln in open(log) if args.op + "(" in ln), "")
    m = re.search(r"([0-9.]+) us/run", line)
    if not m:
        die(f"could not parse a us/run value from {log}")
    us = float(m.group(1))
    print(f"{args.tag} {tag} -> {us:.2f} us/run")
    append_summary(d, date=time.strftime("%Y-%m-%dT%H:%M:%S%z"), tag=args.tag,
                   kind="op", shape=f"{args.op}{':' + args.case if args.case else ''}",
                   device=args.dev, reps=1, value=f"{us:.2f}", sd="us/run",
                   bin=os.path.basename(args.bin), sha=bin_sha(args.bin),
                   sclk="", note="")


def cmd_kld(args) -> None:
    """Perplexity + KLD against the same-binary control (the acceptance gate)."""
    d = run_dir(args.tag)
    base_kld = os.path.join(ROOT, "results", f"kld-base-{args.tag}.kld")
    common = ["-m", MODEL, "-f", CORPUS, "-c", str(args.ctx), "--chunks", str(args.chunks),
              "-fa", "on", "-ngl", "999", "-t", "7", "-lm", "mmap", "-lzm", "on",
              "-ot", "per_layer_token_embd=CPU", "-ub", "512", "-ctk", "q8_0", "-ctv", "q8_0"]
    log_base = os.path.join(d, "kld-base.log")
    if not os.path.exists(base_kld) or args.force:
        rc = execute(log_base, [args.base] + common + ["--save-all-logits", base_kld],
                     container=True, extra_env=list(args.env_base or []))
        if rc != 0:
            die(f"base logits failed, see {log_base}")
    log = os.path.join(d, "kld-test.log")
    rc = execute(log, [args.test] + common + ["--kl-divergence", "--kl-divergence-base", base_kld],
                 container=True, extra_env=list(args.env_test or []))
    if rc != 0:
        die(f"KLD run failed, see {log}")
    txt = open(log).read()
    keys = ("Mean    KLD", "Median  KLD", "Maximum KLD", "99.9%   KLD", "Same top p", "Mean PPL")
    for ln in txt.splitlines():
        if any(ln.strip().startswith(k) for k in keys) or "Mean PPL(" in ln:
            print(ln.strip())
    def val(label: str) -> str:
        m = re.search(label + r"\s*:\s*([-0-9.]+)", txt)
        return m.group(1) if m else "-"
    append_summary(d, date=time.strftime("%Y-%m-%dT%H:%M:%S%z"), tag=args.tag, kind="kld",
                   shape=f"ctx{args.ctx}-chunks{args.chunks}", device="GPU", reps=args.chunks,
                   value=val("Mean    KLD"), sd=val("Maximum KLD"),
                   bin=f"{os.path.basename(args.base)}/{os.path.basename(args.test)}",
                   sha=bin_sha(args.test), sclk="",
                   note=f"base={','.join(args.env_base or ['none'])} test={','.join(args.env_test or ['none'])}")


def cmd_bundle(args) -> None:
    """Assemble a self-contained ROCm user-mode runtime (see checklist 0a)."""
    out, bins, arch = args.out, args.bins, args.arch
    if not os.path.exists(os.path.join(bins, "libggml-hip.so")):
        die(f"no libggml-hip.so in {bins}")
    os.makedirs(os.path.join(out, "lib"), exist_ok=True)
    # the container-side part must run where /opt/rocm lives; keep it short
    glue = f"""
set -e
L=/opt/rocm/lib
ldd '{os.path.abspath(bins)}/libggml-hip.so' | awk '/=> \\//{{print $3}}' | sort -u > /tmp/d1
while read -r f; do ldd "$f" 2>/dev/null | awk '/=> \\//{{print $3}}'; done < /tmp/d1 | sort -u >> /tmp/d1
sort -u /tmp/d1 | grep '^/opt/rocm/' > /tmp/d2 || true
echo "closure: $(wc -l < /tmp/d2) files under /opt/rocm"
while read -r f; do cp -L "$f" '{out}/lib/'$(basename "$f"); done < /tmp/d2
mkdir -p '{out}/lib/rocblas/library'
cp -L $L/rocblas/library/*{arch}* '{out}/lib/rocblas/library/' 2>/dev/null || true
for f in $L/rocblas/library/*; do case "$(basename "$f")" in *gfx*) ;; *) cp -L "$f" '{out}/lib/rocblas/library/' 2>/dev/null || true;; esac; done
"""
    rc = subprocess.run(["distrobox", "enter", CONTAINER, "--", "bash", "-lc", glue]).returncode
    if rc != 0:
        die("closure copy failed (is the container up?)")
    ver = subprocess.run(["distrobox", "enter", CONTAINER, "--", "bash", "-lc",
                          "cat /opt/rocm/.info/version 2>/dev/null || echo unknown"],
                         capture_output=True, text=True).stdout.strip()
    nfiles = sum(len(f) for _, _, f in os.walk(os.path.join(out, "lib")))
    size = subprocess.run(["du", "-sh", os.path.join(out, "lib")],
                          capture_output=True, text=True).stdout.split()[0]
    with open(os.path.join(out, "info.txt"), "w") as fh:
        fh.write(f"# generated {time.strftime('%Y-%m-%dT%H:%M:%S%z')} by bench/run.py bundle\n"
                 f"rocm={ver} arch={arch} files={nfiles} size={size} bins={bins}\n")
    print(open(os.path.join(out, "info.txt")).read().strip())
    print("--- validation: --list-devices under env -i (must show ROCm0)")
    env = {"HOME": os.environ.get("HOME", "/root"), "PATH": "/usr/bin:/bin",
           "LD_LIBRARY_PATH": os.path.join(out, "lib")}
    subprocess.run([os.path.join(bins, "llama-bench"), "--list-devices"], env=env)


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
        p.add_argument("depth", type=int, nargs="?" if not pair else None,
                       default=None if pair else DEPTH_DEFAULT)
        p.add_argument("--pp", type=int, default=PP)
        p.add_argument("--tg", type=int, default=TG)
        p.add_argument("--dev", default=DEV)
        p.add_argument("--reps", type=int, default=REPS)
        p.add_argument("--host", action="store_true",
                       help="run directly, not through distrobox (host/stock build)")
        p.add_argument("--env", action="append", metavar="K=V")
        p.add_argument("--note", default="")

    b = sub.add_parser("b", help="llama-bench: abs or order-reversed pair")
    b.add_argument("mode", choices=("abs", "pair"))
    common(b)

    p = sub.add_parser("p", help="rocprofv3 kernel trace + ubatch bins")
    p.add_argument("tag"); p.add_argument("bin"); p.add_argument("depth", type=int)
    p.add_argument("--pp", type=int, default=PP); p.add_argument("--dev", default=DEV)
    p.add_argument("--qsa", type=int, default=11); p.add_argument("--tokens", type=int, default=512)

    o = sub.add_parser("op", help="test-backend-ops perf")
    o.add_argument("tag"); o.add_argument("bin"); o.add_argument("op")
    o.add_argument("--case", default=""); o.add_argument("--dev", default=DEV)
    o.add_argument("--env", action="append", metavar="K=V")

    k = sub.add_parser("k", help="perplexity + KLD vs the same-binary control")
    k.add_argument("tag"); k.add_argument("base"); k.add_argument("test")
    k.add_argument("--env-base", action="append", metavar="K=V")
    k.add_argument("--env-test", action="append", metavar="K=V")
    k.add_argument("--ctx", type=int, default=512); k.add_argument("--chunks", type=int, default=4)
    k.add_argument("--force", action="store_true", help="regenerate the base logits")

    bu = sub.add_parser("bundle", help="self-contained ROCm runtime next to a HIP build")
    bu.add_argument("out")
    bu.add_argument("bins", nargs="?", default=os.path.join(ROOT, "src/llama-igpu/build/bin"))
    bu.add_argument("--arch", default="gfx1152")

    a = ap.parse_args()
    if a.cmd == "b":
        if a.mode == "abs" and a.depth is None:
            a.depth = DEPTH_DEFAULT
        cmd_bench(a)
    elif a.cmd == "p":
        cmd_profile(a)
    elif a.cmd == "op":
        cmd_op(a)
    elif a.cmd == "k":
        cmd_kld(a)
    elif a.cmd == "bundle":
        cmd_bundle(a)


if __name__ == "__main__":
    main()
