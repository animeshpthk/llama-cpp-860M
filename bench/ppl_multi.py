#!/usr/bin/env python3
"""Paired perplexity over many short runs instead of one long one.

llama-perplexity dies past ~32K tokens here, so a single run cannot give us more
than ~7 chunks. But the limit is per *process*, not per measurement: run 4-chunk
jobs on several different corpus slices and pool the paired per-chunk deltas.

Two independent things improve:

  * precision  -- n paired chunks. The CI on the mean dln(PPL) shrinks as 1/sqrt(n).
  * generality -- k distinct slices. Guards against one lucky/unlucky passage,
                  which a single 400 KB sample cannot.

Design: for each slice s and chunk c, both arms see identical text, so text
variance cancels and d = ln(PPL_B[s,c]) - ln(PPL_A[s,c]) is a paired sample.
Chunks inside a slice are disjoint, so they are nearly independent; the slice
mean is reported too, so a single pathological slice is visible instead of being
averaged away.

Cost: one model load (~25 s) + 4 chunks (~60 s) per process, so ~1.5 min per
(slice, arm). 6 slices x 2 arms ~= 20 min.
"""

import argparse
import math
import pathlib
import statistics as st
import subprocess
import sys
import time

import benv

ROOT = pathlib.Path(benv.get_path("BENCH_ROOT", "/var/home/fine/llama-swap/bench/direct"))
RESULTS = ROOT / "results"
MODEL = str(
    benv.get_path(
        "BENCH_MODEL", "/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-IQ4_XS.gguf"
    )
)
PLE = str(
    benv.get_path("BENCH_PLE", pathlib.Path(MODEL).with_name("Qwen4-35B-A3B-engram-Q8_0.gguf"))
)
CHUNK_RE = __import__("re").compile(r"\[(\d+)\]\s*([0-9]+\.[0-9]+)")
FINAL_RE = __import__("re").compile(r"Final estimate: PPL = ([0-9.]+)")


def make_slice(seed: int, chars: int, out: pathlib.Path) -> None:
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "sample_corpus.py"),
            "--corpus",
            str(RESULTS / "corpus-large.txt"),
            "--chars",
            str(chars),
            "--seed",
            str(seed),
            "--out",
            str(out),
        ],
        check=True,
        capture_output=True,
    )


def run_arm(
    bin_path: pathlib.Path, sample: pathlib.Path, chunks: int, ctx: int, kv: str, tag: str
) -> dict:
    log = RESULTS / f"pplm-{tag}.log"
    cmd = [
        str(bin_path),
        "-m",
        MODEL,
        "--ple",
        PLE,
        "-f",
        str(sample),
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
        "-ctk",
        kv,
        "-ctv",
        kv,
        "-lm",
        "mmap",
        "-lzm",
        "on",
        "-ot",
        "per_layer_token_embd=CPU",
    ]
    with open(log, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=900).returncode
    text = log.read_text(errors="replace")
    ppls = {int(i): float(v) for i, v in CHUNK_RE.findall(text)}
    final = FINAL_RE.search(text)
    return {
        "rc": rc,
        "chunks": ppls,
        "ppl": float(final.group(1)) if final else None,
        "log": log.name,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-a", required=True)
    ap.add_argument("--bin-b", required=True)
    ap.add_argument("--slices", type=int, default=6)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--kv", default="q8_0")
    ap.add_argument("--seed0", type=int, default=770100)
    ap.add_argument("--out", default=str(RESULTS / "ppl-multi.txt"))
    a = ap.parse_args()

    chars = a.chunks * a.ctx * 5 + 4096  # slack for tokenizer
    bin_a, bin_b = pathlib.Path(a.bin_a), pathlib.Path(a.bin_b)
    rows, per_slice = [], []

    print(
        f"=== paired PPL: {a.slices} slices x {a.chunks} chunks "
        f"({a.slices * a.chunks * a.ctx} tokens/arm) {time.strftime('%FT%T')}",
        flush=True,
    )
    for s in range(a.slices):
        seed = a.seed0 + s
        sample = RESULTS / f"pplm-slice-{seed}.txt"
        make_slice(seed, chars, sample)
        ra = run_arm(bin_a, sample, a.chunks, a.ctx, a.kv, f"a-s{seed}")
        rb = run_arm(bin_b, sample, a.chunks, a.ctx, a.kv, f"b-s{seed}")
        if ra["rc"] != 0 or rb["rc"] != 0:
            print(f"[slice {seed}] ARM FAILED rc={ra['rc']}/{rb['rc']} -- stopping", flush=True)
            break
        common = sorted(set(ra["chunks"]) & set(rb["chunks"]))
        if len(common) < a.chunks:
            print(f"[slice {seed}] only {len(common)}/{a.chunks} chunks parsed", flush=True)
        ds = []
        for c in common:
            d = math.log(rb["chunks"][c]) - math.log(ra["chunks"][c])
            ds.append(d)
            rows.append({"slice": seed, "chunk": c, "dln": d})
        per_slice.append((seed, st.mean(ds), len(ds)))
        print(
            f"[slice {seed}] n={len(ds)} mean dlnPPL={st.mean(ds):+.6f} "
            f"ppl A={ra['ppl']:.4f} B={rb['ppl']:.4f}",
            flush=True,
        )

    if not rows:
        print("no paired chunks", file=sys.stderr)
        return 2

    ds = [r["dln"] for r in rows]
    n = len(ds)
    mean = st.mean(ds)
    sd = st.stdev(ds) if n > 1 else 0.0
    ci = 1.96 * sd / math.sqrt(n) if n > 1 else float("inf")
    lines = [
        f"=== paired PPL, many short runs ({time.strftime('%FT%T')}) ===",
        f"bin A: {bin_a}",
        f"bin B: {bin_b}",
        f"kv: {a.kv}   ctx: {a.ctx}   chunks/run: {a.chunks}   slices: {len(per_slice)}",
        f"paired chunks: {n}  (tokens/arm: {n * a.ctx})",
        "",
        "per slice (guard against one pathological passage):",
    ]
    for seed, m, k in per_slice:
        lines.append(f"  seed {seed}: n={k}  mean dlnPPL={m:+.6f}")
    lines += [
        "",
        f"pooled: mean dlnPPL={mean:+.6f}  sd={sd:.6f}  95%CI=[{mean - ci:+.6f},{mean + ci:+.6f}]",
    ]
    if mean - ci <= 0.0 <= mean + ci:
        lines.append("verdict: indistinguishable (CI contains 0)")
    else:
        lines.append("verdict: " + ("B lower PPL" if mean < 0 else "B higher PPL"))
    lines.append("")
    text = "\n".join(lines)
    pathlib.Path(a.out).write_text(text + "\n")
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
