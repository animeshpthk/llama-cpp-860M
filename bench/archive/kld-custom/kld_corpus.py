#!/usr/bin/env python3
"""KLD between two (binary, KV type) pairs on a real text corpus.

Unlike kv_kld.py this takes the prefix from a corpus file (e.g. wikitext)
instead of the repeated filler paragraph, and can swap the binary per arm,
so it can measure both q4-vs-q8 and patched-vs-unpatched at the same KV type.
"""
import argparse
import random
import time

import prefill_ab as pa
import kv_kld as kk


def run_one(label, ctx, ctk, ctv, depth, gen, n_probs, corpus, offset, ubatch=512):
    opts = kk.make_opts(label, ctx, ctk, ctv, ubatch=ubatch)
    proc, logf, log, wd = pa.start_server(opts, opts.ckpt, opts.env)
    try:
        pa.complete("hello", False)
        need = int(depth * pa.CPT)
        max_start = max(0, len(corpus) - need)
        start = offset % (max_start + 1) if max_start else 0
        prefix = corpus[start:start + need]
        pa.complete(prefix, True)
        prompt = prefix + "\n\nContinue with a precise technical explanation."
        t0 = time.time()
        resp = kk.completion_with_probs(prompt, gen, n_probs)
        wall = time.time() - t0
        seq = kk.extract(resp)
        print(f"[{label}] pos={len(seq)} wall={wall:.1f}s "
              f"gtt={pa.gtt_gib()} mem={pa.mem_available_mib():.0f}MiB", flush=True)
        return {"label": label, "seq": seq, "timings": resp.get("timings")}
    finally:
        stats = pa.stop_server(proc, logf, wd)
        print(f"[{label}] watchdog: {stats}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-a", required=True)
    ap.add_argument("--bin-b", required=True)
    ap.add_argument("--a-ctk", default="q8_0")
    ap.add_argument("--a-ctv", default="q8_0")
    ap.add_argument("--b-ctk", default="q4_0")
    ap.add_argument("--b-ctv", default="q4_0")
    ap.add_argument("--depth", type=int, default=16384)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--n-probs", type=int, default=20)
    ap.add_argument("--corpus", default="results/corpus-large.txt")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--a-ubatch", type=int, default=512)
    ap.add_argument("--b-ubatch", type=int, default=512)
    ap.add_argument("--seed", type=int, default=None,
                    help="draw the offset from this seed instead of --offset")
    ap.add_argument("--tag", default="kld")
    a = ap.parse_args()

    corpus = open(a.corpus, encoding="utf8", errors="replace").read()
    if a.seed is not None:
        need = int(a.depth * pa.CPT)
        max_start = max(0, len(corpus) - need)
        a.offset = random.Random(a.seed).randrange(max_start + 1) if max_start else 0
        print(f"sampled offset={a.offset} seed={a.seed}")
    print(f"corpus {a.corpus}: {len(corpus)} chars (~{len(corpus)//4.5:.0f} tok)")

    pa.BIN = a.bin_a
    ra = run_one(f"{a.tag}-A", a.ctx, a.a_ctk, a.a_ctv,
                 a.depth, a.gen, a.n_probs, corpus, a.offset, a.a_ubatch)
    pa.BIN = a.bin_b
    rb = run_one(f"{a.tag}-B", a.ctx, a.b_ctk, a.b_ctv,
                 a.depth, a.gen, a.n_probs, corpus, a.offset, a.b_ubatch)
    kk.compare(ra, rb)


if __name__ == "__main__":
    main()
