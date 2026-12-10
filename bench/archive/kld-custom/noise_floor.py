#!/usr/bin/env python3
"""Calibrate the numerical noise floor of the quality gate.

The gate says "KLD 0.000000 = inert, anything else = investigate". That
threshold is arbitrary until we know how much KLD and PPL move when *nothing*
changed except arithmetic order. Changing `-ub` does exactly that: the tokens
and the KV values are identical, but the matmul/FA shapes are not, so the
summation order changes -- the same class of perturbation a kernel patch makes
(more so than a `-t` change, which only touches host threads).

Three questions, one binary, one KV type, one seeded slice:

  * determinism  -- same config twice. Any difference here means atomics and
                    the gate can never be exactly 0.
  * re-batching  -- ub 128 / 512 / 1024 pairwise. The spread is the floor.
  * KLD under re-batching -- how large is "KLD != 0" when only order changed?

Output: results/noise-floor.txt, plus the raw logs. Nothing here is a benchmark;
it exists so later verdicts can say "outside the floor" instead of guessing.
"""
import argparse
import json
import math
import pathlib
import re
import subprocess
import sys
import time

ROOT = pathlib.Path("/var/home/fine/llama-swap/bench/direct")
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT))
import ppl_pairs as pp  # noqa: E402

MODEL = "/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-IQ4_XS.gguf"
PLE = "/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-engram-Q8_0.gguf"
SAMPLES = RESULTS / "ppl-sample.txt"

def ensure_sample(log_path: pathlib.Path) -> int:
    """Reuse tonight's PPL slice so every arm is directly comparable to it."""
    if log_path.exists():
        print(f"sample: reusing {log_path}", flush=True)
        return 0
    seed_txt = (RESULTS / "quality-seed.txt").read_text() if (RESULTS / "quality-seed.txt").exists() else ""
    m = re.search(r"seed=(\d+)", seed_txt)
    seed = int(m.group(1)) if m else int(time.time())
    print(f"sample: drawing 400000 chars with seed={seed}", flush=True)
    subprocess.run([sys.executable, str(ROOT / "sample_corpus.py"),
                    "--corpus", str(RESULTS / "corpus-large.txt"),
                    "--chars", "400000", "--seed", str(seed),
                    "--out", str(log_path)], check=True)
    return seed


CHUNK_RE = re.compile(r"\[(\d+)\]\s*([0-9]+\.[0-9]+)")
FINAL_RE = re.compile(r"Final estimate: PPL = ([0-9.]+)")
KLD_RE = re.compile(r"approx KLD mean=([-\d.eE+]+)\s+median=([-\d.eE+]+)\s+max=([-\d.eE+]+)")
HDR_RE = re.compile(r"positions=(\d+) top1_match=(\d+)/(\d+)")


def ppl_arm(bin_path, ub, ctk, ctv, tag):
    log = RESULTS / f"noise-ppl-{tag}.log"
    cmd = [bin_path, "-m", MODEL, "--ple", PLE, "-f", str(SAMPLES),
           "-c", "4096", "--chunks", "20", "-fa", "on", "-ngl", "999", "-t", "7",
           "-b", "2048", "-ub", str(ub),
           "-ctk", ctk, "-ctv", ctv, "-lm", "mmap", "-lzm", "on",
           "-ot", "per_layer_token_embd=CPU"]
    print(f"[ppl {tag}] -ub {ub}", flush=True)
    with open(log, "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    text = log.read_text(errors="replace")
    chunks = {int(i): float(v) for i, v in CHUNK_RE.findall(text)}
    final = FINAL_RE.search(text)
    print(f"[ppl {tag}] rc={r.returncode} chunks={len(chunks)} "
          f"ppl={final.group(1) if final else '?'}", flush=True)
    return {"ub": ub, "rc": r.returncode, "chunks": chunks,
            "ppl": float(final.group(1)) if final else None}


def kld_pair(bin_path, ub_a, ub_b, ctk, ctv, depth, ctx, seed, tag):
    cmd = [sys.executable, str(ROOT / "kld_corpus.py"),
           "--bin-a", bin_path, "--bin-b", bin_path,
           "--a-ctk", ctk, "--a-ctv", ctv, "--b-ctk", ctk, "--b-ctv", ctv,
           "--a-ubatch", str(ub_a), "--b-ubatch", str(ub_b),
           "--depth", str(depth), "--ctx", str(ctx), "--seed", str(seed),
           "--tag", tag]
    print(f"[kld {tag}] ub {ub_a} vs {ub_b}", flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = p.stdout + p.stderr
    (RESULTS / f"noise-kld-{tag}.log").write_text(out)
    m = KLD_RE.search(out)
    h = HDR_RE.search(out)
    row = {"ub_a": ub_a, "ub_b": ub_b, "rc": p.returncode,
           "kld_mean": float(m.group(1)) if m else None,
           "kld_max": float(m.group(3)) if m else None,
           "positions": int(h.group(1)) if h else None,
           "top1": f"{h.group(2)}/{h.group(3)}" if h else None}
    print(f"[kld {tag}] {row}", flush=True)
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(ROOT / "src/llama-keeper/build-keeper/bin/llama-perplexity"))
    ap.add_argument("--ctk", default="q8_0")
    ap.add_argument("--ctv", default="q8_0")
    ap.add_argument("--ubs", default="128,512,1024")
    ap.add_argument("--kld-depth", type=int, default=16384)
    ap.add_argument("--kld-ctx", type=int, default=65536)
    ap.add_argument("--kld-seed", type=int, default=20261209)
    ap.add_argument("--skip-kld", action="store_true")
    ap.add_argument("--kld-only", action="store_true",
                    help="skip the PPL arms; llama-perplexity is not runnable here")
    a = ap.parse_args()

    ubs = [int(x) for x in a.ubs.split(",")]
    t0 = time.strftime("%FT%T")
    ensure_sample(SAMPLES)
    print(f"=== noise floor start {t0} bin={a.bin} kv={a.ctk}", flush=True)

    arms, repeat = [], None
    if not a.kld_only:
        for ub in ubs:
            arms.append(ppl_arm(a.bin, ub, a.ctk, a.ctv, f"ub{ub}"))
        repeat = ppl_arm(a.bin, ubs[len(ubs) // 2], a.ctk, a.ctv,
                         f"ub{ubs[len(ubs) // 2]}-repeat")
    else:
        print("kld-only: PPL arms skipped", flush=True)

    lines = [f"=== noise floor {t0} ===",
             f"bin: {a.bin}",
             f"kv:  {a.ctk}/{a.ctv}",
             f"ppl: {SAMPLES.name}, 20 x 4096 chunks, seeded slice",
             ""]

    # --- determinism -------------------------------------------------------
    det_max, det_exact = float("nan"), None
    if arms and repeat:
        base = arms[len(arms) // 2]
        common = sorted(set(base["chunks"]) & set(repeat["chunks"]))
        diffs = [abs(base["chunks"][i] - repeat["chunks"][i]) for i in common]
        det_max = max(diffs) if diffs else float("nan")
        det_exact = all(base["chunks"][i] == repeat["chunks"][i] for i in common)
        lines += ["## determinism (same config, twice)",
                  f"ub={base['ub']}: {len(common)} chunks, "
                  f"bitwise_identical={det_exact}, max|dPPL|={det_max:.6g}",
                  ""]

    # --- re-batching spread ------------------------------------------------
    lines += ["## re-batching spread (same binary, same KV, different -ub)"]
    for arm in arms:
        lines.append(f"ub={arm['ub']:4d}  ppl={arm['ppl']:.6f}  overall dlnPPL="
                     f"{math.log(arm['ppl'] / base['ppl']):+.6f}")
    lines.append("")

    pair_stats = []
    base = arms[len(arms) // 2] if arms else None
    for arm in arms:
        if base is None or arm is base:
            continue
        txt = pp.paired(base["chunks"], arm["chunks"],
                        f"ub{base['ub']}", f"ub{arm['ub']}")
        lines.append(txt)
        common = sorted(set(base["chunks"]) & set(arm["chunks"]))
        per_chunk = [abs(math.log(arm["chunks"][i] / base["chunks"][i])) for i in common]
        if per_chunk:
            pair_stats.append((max(per_chunk), sorted(per_chunk)[len(per_chunk) // 2]))
    lines.append("")

    # --- KLD under re-batching --------------------------------------------
    kld_rows = []
    if not a.skip_kld:
        lines += ["## KLD when only -ub changed",
                  f"(depth={a.kld_depth} ctx={a.kld_ctx} seed={a.kld_seed})"]
        mid = ubs[len(ubs) // 2]
        for other in ubs:
            if other == mid:
                continue
            kld_rows.append(kld_pair(a.bin, mid, other, a.ctk, a.ctv,
                                     a.kld_depth, a.kld_ctx, a.kld_seed,
                                     f"ub{mid}-vs-ub{other}"))
        kld_rows.append(kld_pair(a.bin, mid, mid, a.ctk, a.ctv,
                                 a.kld_depth, a.kld_ctx, a.kld_seed,
                                 f"ub{mid}-vs-ub{mid}"))
        for r in kld_rows:
            lines.append(f"ub {r['ub_a']} vs {r['ub_b']}: "
                         f"KLD mean={r['kld_mean']} max={r['kld_max']} "
                         f"positions={r['positions']} top1={r['top1']}")
        lines.append("")

    # --- verdict -----------------------------------------------------------
    kld_vals = [r["kld_mean"] for r in kld_rows if r["kld_mean"] is not None]
    kld_floor = max(kld_vals) if kld_vals else None
    ppl_floor = max((s[0] for s in pair_stats), default=float("nan"))
    lines += ["## verdict",
              ("PPL determinism: bitwise identical" if det_exact else
               ("PPL skipped (kld-only)" if det_exact is None else f"PPL determinism: max |dPPL| {det_max:.3g}")),
              (f"PPL floor (max per-chunk |dlnPPL| from re-batching): {ppl_floor:.6f} "
               f"({ppl_floor * 100:.3f}%)" if pair_stats else "PPL floor: n/a (kld-only)"),
              f"KLD floor (max mean from re-batching): {kld_floor if kld_floor is None else f'{kld_floor:.6f}'}",
              "",
              "Interpretation: a patch delta at or below these numbers is "
              "indistinguishable from changing the batch shape. Above them it is "
              "a real numerical change and needs the paired-CI treatment.",
              ""]

    out = RESULTS / "noise-floor.txt"
    out.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"=== noise floor done {time.strftime('%FT%T')} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
