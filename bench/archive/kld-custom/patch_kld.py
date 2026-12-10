#!/usr/bin/env python3
"""Compare next-token distributions from two different llama-server binaries."""
import argparse

import prefill_ab as pa
import kv_kld as kk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-a", required=True)
    ap.add_argument("--bin-b", required=True)
    ap.add_argument("--depth", type=int, default=16384)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--n-probs", type=int, default=20)
    ap.add_argument("--tag", default="patch")
    a = ap.parse_args()

    pa.BIN = a.bin_a
    ra = kk.run_one(f"kld-{a.tag}-A", a.ctx, "q8_0", "q8_0",
                    a.depth, a.gen, a.n_probs)
    pa.BIN = a.bin_b
    rb = kk.run_one(f"kld-{a.tag}-B", a.ctx, "q8_0", "q8_0",
                    a.depth, a.gen, a.n_probs)
    kk.compare(ra, rb)


if __name__ == "__main__":
    main()
