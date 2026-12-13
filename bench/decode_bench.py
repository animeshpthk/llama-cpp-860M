#!/usr/bin/env python3
"""Decode throughput (tg) at depth, from the server's own timings.

prefill_ab measures prefill only; this measures the other half so decode-side
PRs can be judged without guessing.
"""

import argparse
import json
import time
from pathlib import Path

import kv_kld as kk
import prefill_ab as pa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--bin", default="")
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--depth", type=int, default=4096)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--ctk", default="q8_0")
    ap.add_argument("--ctv", default="q8_0")
    ap.add_argument("--corpus", default="")
    a = ap.parse_args()

    if a.bin:
        pa.BIN = a.bin
    opts = kk.make_opts(a.label, a.ctx, a.ctk, a.ctv)
    proc, logf, _log, wd = pa.start_server(opts, opts.ckpt, opts.env)
    try:
        pa.complete("hello", False)
        if a.corpus:
            corpus = Path(a.corpus).read_text(encoding="utf8", errors="replace")
            need = int(a.depth * pa.CPT)
            prefix = corpus[:need]
        else:
            prefix = pa.text_tokens(a.depth)
        pa.complete(prefix, True)
        prompt = prefix + "\n\nContinue with a precise technical explanation."
        t0 = time.time()
        resp = pa.post(
            "/completion",
            {
                "prompt": prompt,
                "n_predict": a.gen,
                "cache_prompt": True,
                "temperature": 0,
                "top_k": 1,
                "seed": 1,
            },
        )
        wall = time.time() - t0
        tm = resp.get("timings") or {}
        row = {
            "ts": time.strftime("%FT%T"),
            "label": a.label,
            "bin": pa.BIN,
            "ctx": a.ctx,
            "depth": a.depth,
            "gen": a.gen,
            "ctk": a.ctk,
            "ctv": a.ctv,
            "pp": tm.get("prompt_per_second"),
            "prompt_n": tm.get("prompt_n"),
            "tg": tm.get("predicted_per_second"),
            "predicted_n": tm.get("predicted_n"),
            "wall_s": round(wall, 2),
            "gtt_gib": round(pa.gtt_gib(), 2),
            "temp_c": wd.snapshot().get("peak_temp_c"),
        }
        snap = wd.snapshot()
        row.update(
            {
                k: snap.get(k)
                for k in (
                    "gpu_compute_ms",
                    "gpu_gfx_ms",
                    "gpu_duty_pct",
                    "energy_j",
                    "dram_read_mbs",
                    "dram_write_mbs",
                    "bw_peak_gbs",
                )
            }
        )
        with open(pa.RESULTS / "decode.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"[{a.label}] depth={a.depth} pp={row['pp']:.1f} tg={row['tg']:.2f} "
            f"predicted_n={row['predicted_n']} wall={wall:.1f}s",
            flush=True,
        )
    finally:
        print(f"[{a.label}] watchdog: {pa.stop_server(proc, logf, wd)}", flush=True)


if __name__ == "__main__":
    main()
