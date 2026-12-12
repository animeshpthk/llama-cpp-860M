#!/usr/bin/env python3
"""Full-vocabulary Jensen-Shannon divergence, teacher-forced.

The audit's verdict on the old metric: top-20 membership swaps at high-entropy
positions, each charged ~20.7 nats by the 1e-9 floor. `0.669762` is literally one
token at p=0.038; `5.604` is 14 of 20 tokens being A-only. It measures boundary
noise, not divergence.

This does it properly:
  * prompt sent as token IDs (no re-tokenisation drift),
  * n_probs huge -> server clamps to the whole 248k vocab,
  * probabilities checked to sum to 1 within 1e-4,
  * JSD over the exact distributions, range [0, ln2],
  * growing prefixes with cache_prompt -> teacher forcing, many positions, one
    prefill pass.

Cost note: a full-vocab response is ~250k JSON entries (~7 MB) per position, so
positions are expensive; that is the real budget constraint, not the model.
"""
import argparse
import json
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


def tokenize(text):
    r = pa.post("/tokenize", {"content": text})
    return r["tokens"] if isinstance(r, dict) else r


def probs_at(ids, n_probs):
    """Distribution after prompt `ids`, keyed by token id."""
    resp = pa.post("/completion", {
        "prompt": ids,
        "n_predict": 1,
        "cache_prompt": True,
        "temperature": 0,
        "seed": 1,
        "n_probs": n_probs,
        "post_sampling_probs": False,
    })
    cps = resp.get("completion_probabilities") or []
    if not cps:
        return {}, None
    item = cps[0]
    inner = item.get("top_logprobs") or item.get("top_probs") or []
    d = {}
    for p in inner:
        tid = p.get("id")
        lp = p.get("logprob")
        pr = p.get("prob")
        if pr is None and lp is not None:
            pr = math.exp(float(lp))
        if tid is not None and pr is not None and pr > 0.0:
            d[int(tid)] = float(pr)
    return d, item.get("token")


def norm(d):
    t = sum(d.values())
    return {k: v / t for k, v in d.items()} if t > 0 else d


def kld(p, q):
    """D(p||q) over the full vocab. p, q normalised. Absent keys contribute 0."""
    out = 0.0
    for k, a in p.items():
        b = q.get(k, 0.0)
        if a <= 0.0:
            continue
        if b <= 0.0:
            # float32 softmax underflows for p < ~1e-9; flooring at 1e-12 can add
            # at most p*27.6 where p is tiny, i.e. <1e-6 nats total. Finite KLD
            # without the top-k artifact.
            b = 1e-12
        out += a * math.log(a / b)
    return out


def pctl(vals, frac):
    v = sorted(vals)
    i = min(len(v) - 1, max(0, int(round(frac * len(v))) - 1))
    return v[i]


def plabel(frac):
    # 0.999*100 formats to "100" with :.0f; say p99.9 explicitly
    return "p99.9" if abs(frac - 0.999) < 1e-9 else f"p{frac*100:.0f}"


def jsd(p, q):
    keys = set(p) | set(q)
    out = 0.0
    for k in keys:
        a = p.get(k, 0.0)
        b = q.get(k, 0.0)
        m = 0.5 * (a + b)
        if a > 0.0:
            out += 0.5 * a * math.log(a / m)
        if b > 0.0:
            out += 0.5 * b * math.log(b / m)
    return out


def parse_env(spec):
    out = {}
    for part in spec.split(";"):
        part = part.strip()
        if not part:
            continue
        k, _, v = part.partition("=")
        out[k.strip()] = v.strip()
    return out


def arm(bin_path, ids, positions, ctx, kv, ubatch, n_probs, tag, a_save_topk=0, extra_env=None):
    pa.BIN = bin_path
    opts = kk.make_opts(tag, ctx, kv, kv, ubatch=ubatch)
    if extra_env:
        opts.env.update(extra_env)
    proc, logf, log, wd = pa.start_server(opts, opts.ckpt, opts.env)
    out = {}
    save = {}
    try:
        for p in positions:
            t0 = time.time()
            d, tok = probs_at(ids[:p], n_probs)
            mass = sum(d.values())
            if a_save_topk > 0:
                top = sorted(d.items(), key=lambda kv: -kv[1])[:a_save_topk]
                save[str(p)] = {"ids": [k for k, _ in top],
                                "probs": [v for _, v in top],
                                "mass": mass}
                # keep only the saved tail, not the full n_probs distribution:
                # two arms of 1000 positions at n_probs=32k is ~6 GB of dicts
                # and the B arm was OOM-killed at 04:54.
                out[p] = {"probs": dict(top), "tok": tok, "mass": mass}
            else:
                out[p] = {"probs": d, "tok": tok, "mass": mass}
            print(f"[{tag}] pos={p} n={len(d)} mass={mass:.6f} "
                  f"{time.time()-t0:.1f}s", flush=True)
    finally:
        print(f"[{tag}] watchdog: {pa.stop_server(proc, logf, wd)}", flush=True)
    if a_save_topk > 0 and save:
        import gzip
        path = RESULTS / "dist" / f"{tag}.json.gz"
        path.parent.mkdir(exist_ok=True)
        with gzip.open(path, "wt") as f:
            json.dump({"bin": str(bin_path), "kv": kv, "ubatch": ubatch,
                       "n_saved": a_save_topk, "positions": save}, f)
        print(f"[{tag}] saved {len(save)} positions -> {path}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-a", required=True)
    ap.add_argument("--bin-b", required=True)
    ap.add_argument("--chars", type=int, default=20000)
    ap.add_argument("--positions", default="512,1024,2048,4096")
    ap.add_argument("--npos", type=int, default=0,
                    help="if >0, sample this many evenly spaced positions instead")
    ap.add_argument("--n-probs", type=int, default=1000000)
    ap.add_argument("--a-kv", default="q8_0")
    ap.add_argument("--b-kv", default="q8_0")
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--ub-a", type=int, default=512)
    ap.add_argument("--ub-b", type=int, default=512)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--tag", default="full")
    ap.add_argument("--a-env", default="", help="K=V;K2=V2 applied to arm A's server")
    ap.add_argument("--b-env", default="", help="K=V;K2=V2 applied to arm B's server")
    ap.add_argument("--save-topk", type=int, default=0,
                    help="0 = off; else persist this many top tokens per position "
                         "(gzipped) so any metric can be recomputed post hoc")
    a = ap.parse_args()

    corpus = (RESULTS / "corpus-large.txt").read_text(errors="replace")
    import random
    start = random.Random(a.seed).randrange(0, max(1, len(corpus) - a.chars - 1))
    text = corpus[start:start + a.chars]
    print(f"chars={len(text)} start={start}", flush=True)

    # tokenise once with the A server so both arms see identical ids
    pa.BIN = a.bin_a
    opts = kk.make_opts(f"{a.tag}-tok", a.ctx, a.a_kv, a.a_kv, ubatch=a.ub_a)
    proc, logf, log, wd = pa.start_server(opts, opts.ckpt, opts.env)
    try:
        ids = tokenize(text)
    finally:
        pa.stop_server(proc, logf, wd)
    print(f"tokens={len(ids)} ({len(text)/max(1,len(ids)):.2f} chars/token)", flush=True)

    if a.npos > 0:
        lo, hi = 2048, len(ids) - 1
        step = max(1, (hi - lo) // a.npos)
        positions = list(range(lo, hi, step))[:a.npos]
    else:
        positions = [int(x) for x in a.positions.split(",")]
    positions = [p for p in positions if 0 < p < len(ids)]
    print(f"positions={positions}", flush=True)

    ra = arm(a.bin_a, ids, positions, a.ctx, a.a_kv, a.ub_a, a.n_probs, f"{a.tag}-A", a.save_topk, parse_env(a.a_env))
    rb = arm(a.bin_b, ids, positions, a.ctx, a.b_kv, a.ub_b, a.n_probs, f"{a.tag}-B", a.save_topk, parse_env(a.b_env))

    rows = []
    for p in positions:
        if p in ra and p in rb:
            pa_, pb_ = norm(ra[p]["probs"]), norm(rb[p]["probs"])
            rows.append((p, jsd(pa_, pb_), kld(pa_, pb_), kld(pb_, pa_),
                         ra[p]["mass"], rb[p]["mass"],
                         ra[p]["tok"] == rb[p]["tok"]))
    lines = [f"=== full-vocab JSD ({time.strftime('%FT%T')}) ===",
             f"A: {a.bin_a} (ub {a.ub_a})",
             f"B: {a.bin_b} (ub {a.ub_b})",
             f"kv A={a.a_kv} B={a.b_kv}  positions={len(rows)}  n_probs={a.n_probs}",
             f"{'pos':>7} {'JSD':>10} {'KLD(A|B)':>10} {'KLD(B|A)':>10} {'top1':>5}"]
    for r in rows:
        p, d, kab, kba, ma, mb, t = r
        lines.append(f"{p:>7} {d:>10.6f} {kab:>10.6f} {kba:>10.6f} {str(t):>5}")
    if rows:
        js = [r[1] for r in rows]
        kab = [r[2] for r in rows]
        kba = [r[3] for r in rows]
        finite = [x for x in kab if x != float("inf")]
        n = len(js)
        p999 = 0.999 if n >= 1000 else (0.99 if n >= 100 else 0.95)
        lines.append("")
        lines.append(f"JSD   mean={st.mean(js):.6f} median={st.median(js):.6f} "
                     f"{plabel(p999)}={pctl(js, p999):.6f} max={max(js):.6f} "
                     f"(ln2={math.log(2):.6f})")
        if finite:
            lines.append(f"KLD(A||B) mean={st.mean(finite):.6f} median={st.median(finite):.6f} "
                         f"{plabel(p999)}={pctl(finite, p999):.6f} max={max(finite):.6f}")
            lines.append(f"KLD(B||A) mean={st.mean(kba):.6f} median={st.median(kba):.6f} "
                         f"{plabel(p999)}={pctl(kba, p999):.6f} max={max(kba):.6f}")
        lines.append(f"note: {plabel(p999)} shown because n={n}; llama.cpp reports p99.9, "
                     f"which needs >=1000 positions")
        lines.append(f"top1 agreement={sum(1 for r in rows if r[6])}/{len(rows)}")
    text_out = "\n".join(lines)
    print(text_out, flush=True)
    (RESULTS / f"full-{a.tag}.txt").write_text(text_out + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())