#!/usr/bin/env python3
"""Draw a reproducible random slice of the large corpus.

The corpus is never used for training, so it is always held out; random sampling
just prevents quietly reusing one favourable slice. The seed is printed and must
be recorded with the results so a comparison can be reproduced.
"""

import argparse
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="results/corpus-large.txt")
    ap.add_argument("--chars", type=int, default=400000)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    text = Path(a.corpus).read_text(encoding="utf8", errors="replace")
    n = min(a.chars, len(text))
    start = 0 if n >= len(text) else random.Random(a.seed).randrange(0, len(text) - n + 1)
    Path(a.out).write_text(text[start : start + n])
    print(f"sample corpus={a.corpus} chars={n} start={start} seed={a.seed} -> {a.out}")


if __name__ == "__main__":
    main()
