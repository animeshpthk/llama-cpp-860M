#!/usr/bin/env python3
"""Compare two KV cache types at depth via generated-token logprobs.

Starts a direct llama-server for each KV type, prefills to a target depth,
generates a short greedy continuation with n_probs, and compares the top-k
distributions. Reports top-1 agreement and approximate KL divergence.
"""

import argparse
import json
import math
import time
from types import SimpleNamespace

import prefill_ab as pa

RESULTS = pa.RESULTS


def make_opts(label, ctx, ctk, ctv, ubatch=512, ckpt=0, cache_ram=512):
    return SimpleNamespace(
        label=label,
        depth=ctx,
        cold=0,
        reps=1,
        cold_reps=0,
        ctx=ctx,
        ubatch=ubatch,
        batch=2048,
        ckpt=ckpt,
        cache_ram=cache_ram,
        fit=False,
        fit_auto=False,
        fit_target=512,
        fit_ctx=4096,
        no_ot=False,
        no_warmup=True,
        mem_floor=900.0,
        rss_cap=26624.0,
        temp_cap=99.0,
        env={},
        ctk=ctk,
        ctv=ctv,
        lazy="on",
        probe_only=False,
        save_samples=False,
    )


def completion_with_probs(prompt, n_predict, n_probs):
    return pa.post(
        "/completion",
        {
            "prompt": prompt,
            "n_predict": n_predict,
            "cache_prompt": True,
            "temperature": 0,
            "seed": 1,
            "n_probs": n_probs,
        },
    )


def extract(resp):
    cps = resp.get("completion_probabilities") or []
    out = []
    for item in cps:
        # The server emits "top_probs" only when post_sampling_probs is honoured,
        # otherwise "top_logprobs"; accept every spelling we have seen.
        probs = item.get("top_probs") or item.get("top_logprobs") or item.get("probs") or []
        if isinstance(probs, dict):
            probs = [{"token": k, "prob": v} for k, v in probs.items()]
        d = {}
        for p in probs:
            tok = p.get("token") or p.get("tok_str")
            pr = p.get("prob")
            if pr is None:
                lp = p.get("logprob")
                if lp is not None:
                    pr = math.exp(float(lp))
            if tok is not None and pr is not None:
                d[tok] = float(pr)
        if not d and out == []:
            # one-shot diagnostic: what did the server actually send?
            try:
                import json as _j

                with (pa.RESULTS / "kld-probe.txt").open("w") as f:
                    f.write("item keys: " + repr(sorted(item.keys())) + "\n")
                    inner = item.get("top_probs") or item.get("top_logprobs") or item.get("probs")
                    f.write(
                        "inner type: "
                        + type(inner).__name__
                        + " len: "
                        + str(len(inner) if hasattr(inner, "__len__") else "?")
                        + "\n"
                    )
                    if isinstance(inner, list) and inner:
                        f.write("inner[0] keys: " + repr(sorted(inner[0].keys())) + "\n")
                    f.write("raw item: " + _j.dumps(item)[:1200] + "\n")
            except Exception:
                pass
        out.append({"tok": item.get("token") or item.get("content"), "probs": d})
    return out


def run_one(label, ctx, ctk, ctv, depth, gen, n_probs):
    opts = make_opts(label, ctx, ctk, ctv)
    proc, logf, _log, wd = pa.start_server(opts, opts.ckpt, opts.env)
    try:
        pa.complete("hello", False)
        prefix = pa.text_tokens(depth)
        pa.complete(prefix, True)
        prompt = prefix + " Continue with a precise technical explanation."
        t0 = time.time()
        resp = completion_with_probs(prompt, gen, n_probs)
        wall = time.time() - t0
        seq = extract(resp)
        row = {
            "ts": time.strftime("%FT%T"),
            "label": label,
            "ctx": ctx,
            "ctk": ctk,
            "ctv": ctv,
            "depth": depth,
            "gen": gen,
            "wall_s": round(wall, 2),
            "timings": resp.get("timings"),
            "n_pos": len(seq),
            "seq": seq,
            **pa.power_profile(),
            **wd.snapshot(),
        }
        with open(RESULTS / "kld.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"[{label}] pos={len(seq)} wall={wall:.1f}s "
            f"gtt={pa.gtt_gib()} mem={pa.mem_available_mib():.0f}MiB",
            flush=True,
        )
        return row
    finally:
        stats = pa.stop_server(proc, logf, wd)
        print(f"[{label}] watchdog: {stats}", flush=True)


def compare(a, b):
    n = min(len(a["seq"]), len(b["seq"]))
    klds = []
    jss = []
    matched = 0
    for i in range(n):
        ta, tb = a["seq"][i], b["seq"][i]
        # The position where the two arms diverge is still valid: both saw the
        # identical prefix, so their distributions are comparable there. Compute
        # it, then stop -- every later position has a different context.
        keys = set(ta["probs"]) | set(tb["probs"])
        if keys:
            floor = 1e-9
            kld = 0.0
            for k in keys:
                p = max(ta["probs"].get(k, floor), floor)
                q = max(tb["probs"].get(k, floor), floor)
                kld += p * math.log(p / q)
            klds.append(kld)
            # Jensen-Shannon on the observed top-k plus one aggregate "rest"
            # bucket. Mass-conserving, bounded by ln 2, and immune to the 1e-9
            # floor that made the legacy number track truncation noise.
            pa_, pb_ = dict(ta["probs"]), dict(tb["probs"])
            pa_["\x00rest"] = max(0.0, 1.0 - sum(pa_.values()))
            pb_["\x00rest"] = max(0.0, 1.0 - sum(pb_.values()))
            keys2 = set(pa_) | set(pb_)
            m_ = {k: 0.5 * (pa_.get(k, 0.0) + pb_.get(k, 0.0)) for k in keys2}
            js = 0.0
            for k in keys2:
                if pa_.get(k, 0.0) > 0:
                    js += 0.5 * pa_[k] * math.log(pa_[k] / m_[k])
                if pb_.get(k, 0.0) > 0:
                    js += 0.5 * pb_[k] * math.log(pb_[k] / m_[k])
            jss.append(js)
        if ta["tok"] != tb["tok"]:
            break
        matched += 1
    print(f"\nA={a['label']} B={b['label']} positions={n} top1_match={matched}/{n}")
    if klds:
        print(
            f"legacy-KLD mean={sum(klds) / len(klds):.6f} "
            f"median={sorted(klds)[len(klds) // 2]:.6f} "
            f"max={max(klds):.6f}   [truncation-dominated, do not use]"
        )
    if jss:
        print(
            f"JS mean={sum(jss) / len(jss):.6f} "
            f"median={sorted(jss)[len(jss) // 2]:.6f} "
            f"max={max(jss):.6f}   [bounded, mass-conserving]"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=65536)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--n-probs", type=int, default=20)
    ap.add_argument("--a-ctk", default="q8_0")
    ap.add_argument("--a-ctv", default="q8_0")
    ap.add_argument("--b-ctk", default="q4_0")
    ap.add_argument("--b-ctv", default="q4_0")
    args = ap.parse_args()

    a = run_one("kld-q8", args.ctx, args.a_ctk, args.a_ctv, args.depth, args.gen, args.n_probs)
    b = run_one("kld-q4", args.ctx, args.b_ctk, args.b_ctv, args.depth, args.gen, args.n_probs)
    compare(a, b)


if __name__ == "__main__":
    main()
