#!/usr/bin/env python3
"""Teacher-forced divergence over many positions, via growing prefixes.

Why this exists: comparing *generated* positions is hopeless for a gate, because
the two arms diverge at the first token flip and every later position has a
different context. That left 1-2 usable positions and made the metric noise.

Here the text is fixed. For each sampled position p we send prompt=text[:p] with
cache_prompt, and the server returns the next-token distribution *after* that
prefix. Both arms see identical text, so every position is paired and valid.

Cost: the KV cache makes the total prefill one pass over the text; sampling 128
positions costs the same prefill as sampling 8. Only the responses add up.

Metric: Jensen-Shannon on the observed top-k plus one aggregate "rest" bucket,
so mass is conserved and the value is bounded by ln 2. Reported per position and
averaged with a 95% CI, plus top-1 agreement as a separate, discontinuous hint.
"""
import argparse
import math
import pathlib
import statistics as st
import sys
import time

ROOT = pathlib.Path("/var/home/fine/llama-swap/bench/direct")
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT))
import prefill_ab as pa          # noqa: E402
import kv_kld as kk              # noqa: E402


def js(p: dict, q: dict) -> float:
    p = dict(p)
    q = dict(q)
    p["\x00rest"] = max(0.0, 1.0 - sum(p.values()))
    q["\x00rest"] = max(0.0, 1.0 - sum(q.values()))
    keys = set(p) | set(q)
    m = {k: 0.5 * (p.get(k, 0.0) + q.get(k, 0.0)) for k in keys}
    out = 0.0
    for k in keys:
        if p.get(k, 0.0) > 0:
            out += 0.5 * p[k] * math.log(p[k] / m[k])
        if q.get(k, 0.0) > 0:
            out += 0.5 * q[k] * math.log(q[k] / m[k])
    return out


def arm(bin_path, text, positions, ctx, kv, ubatch, n_probs, tag):
    pa.BIN = bin_path
    opts = kk.make_opts(tag, ctx, kv, kv, ubatch=ubatch)
    proc, logf, log, wd = pa.start_server(opts, opts.ckpt, opts.env)
    out = {}
    try:
        for i, p in enumerate(positions):
            prompt = text[:p]
            resp = pa.post("/completion", {
                "prompt": prompt,
                "n_predict": 1,
                "cache_prompt": True,
                "temperature": 0,
                "seed": 1,
                "n_probs": n_probs,
            })
            seq = kk.extract(resp)
            if seq:
                out[p] = seq[0]
            print(f"[{tag}] pos={p} probs={len(seq[0]['probs']) if seq else 0}",
                  flush=True)
    finally:
        print(f"[{tag}] watchdog: {pa.stop_server(proc, logf, wd)}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-a", required=True)
    ap.add_argument("--bin-b", required=True)
    ap.add_argument("--depth-chars", type=int, default=72000)  # ~16K tokens
    ap.add_argument("--positions", type=int, default=128)
    ap.add_argument("--first-char", type=int, default=4096)
    ap.add_argument("--n-probs", type=int, default=50)
    ap.add_argument("--kv", default="q8_0")
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--tag", default="teacher")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    corpus = (RESULTS / "corpus-large.txt").read_text(errors="replace")
    import random
    start = random.Random(a.seed).randrange(0, max(1, len(corpus) - a.depth_chars - 1))
    text = corpus[start:start + a.depth_chars]
    step = max(1, (len(text) - a.first_char) // a.positions)
    positions = list(range(a.first_char, len(text) - 1, step))[:a.positions]
    print(f"text chars={len(text)} start={start} positions={len(positions)} "
          f"n_probs={a.n_probs}", flush=True)

    t0 = time.time()
    ra = arm(a.bin_a, text, positions, a.ctx, a.kv, 512, a.n_probs, f"{a.tag}-A")
    rb = arm(a.bin_b, text, positions, a.ctx, a.kv, 512, a.n_probs, f"{a.tag}-B")

    rows = []
    for p in positions:
        if p in ra and p in rb and ra[p]["probs"] and rb[p]["probs"]:
            rows.append({"pos": p,
                         "js": js(ra[p]["probs"], rb[p]["probs"]),
                         "top1": ra[p]["tok"] == rb[p]["tok"]})
    if not rows:
        print("no comparable positions", file=sys.stderr)
        return 2

    vals = [r["js"] for r in rows]
    n = len(vals)
    mean = st.mean(vals)
    sd = st.stdev(vals) if n > 1 else 0.0
    ci = 1.96 * sd / math.sqrt(n) if n > 1 else float("inf")
    match = sum(1 for r in rows if r["top1"])
    lines = [f"=== teacher-forced JS ({time.strftime('%FT%T')}) ===",
             f"A: {a.bin_a}",
             f"B: {a.bin_b}",
             f"kv={a.kv} positions={n} n_probs={a.n_probs} wall={time.time()-t0:.0f}s",
             f"JS mean={mean:.6f} median={st.median(vals):.6f} "
             f"p95={sorted(vals)[int(0.95*n)-1]:.6f} max={max(vals):.6f}",
             f"95%CI=[{mean-ci:+.6f},{mean+ci:+.6f}]",
             f"top1 agreement={match}/{n} ({100.0*match/n:.0f}%)",
             ""]
    text_out = "\n".join(lines)
    print(text_out, flush=True)
    out = pathlib.Path(a.out) if a.out else RESULTS / f"teacher-{a.tag}.txt"
    out.write_text(text_out + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
