#!/usr/bin/env -S uv run --quiet
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Confidence-bucketed per-token KLD and confident top-1 from .kld logits files.

What: reads two `llama-perplexity --save-all-logits` (`.kld`) files computed on
the same tokens/config, decodes the stored quantised full-vocab log-probability
rows, and reports per-token KLD mean/median/p90/p99/max overall and by reference
top-token confidence bucket, plus top-1 agreement and confident top-1 agreement
(reference top-2 log-prob margin > --margin). An optional `--floor` file is a
same-binary/re-batch `.kld` control compared against the same reference; its
per-token KLD is subtracted before bucketing so a quant/kernel delta is visible
above the control floor.

Why: mean KLD over the full vocab is dominated by low-confidence/near-tie
tokens; a high-confidence bucket and confident top-1 isolate actual model damage
from tokens two correct paths may resolve differently.

When: after a KLD gate has saved base logits (or when an arm explicitly saved
test logits), especially for quant or kernel changes; diagnostic companion to
`tools/kld_gate.py`, not a replacement for its printed gate.

Output: human table (or --json-out FILE). `.kld` stores base log-probs as
uint16 with a per-row scale/min; both sides here are quantised to that format,
so absolute KLD differs slightly from upstream's float-test-vs-uint16 gate.

Usage:
  # save the test arm's logits once (same model/config/tokens as the base .kld)
  llama-perplexity -m model.gguf -f corpus.txt -c 512 --chunks 4 -ub 512 \\
      --save-all-logits /tmp/test.kld
  bench/tools/kld_buckets.py BASE.kld TEST.kld [--floor FLOOR.kld] \\
      [--margin 1.0] [--json-out buckets.json]

Not for: throughput, re-batching floor definition (use kld_gate --floor), or
comparing files with different tokens/vocab/context/chunks.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

MAGIC = b"_logits_"
CONF_BUCKETS = [(0.0, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 0.95), (0.95, 1.0000001)]


class KldFile:
    """Reader for llama-perplexity `--save-all-logits` files."""

    def __init__(self, path: str):
        self.path = Path(path)
        self.size = self.path.stat().st_size
        with self.path.open("rb") as fh:
            if fh.read(8) != MAGIC:
                raise ValueError(f"{path}: not a _logits_ file")
            (self.n_ctx,) = struct.unpack("<I", fh.read(4))
            self.n_vocab, self.n_chunk = struct.unpack("<ii", fh.read(8))
            n_tokens = self.n_chunk * self.n_ctx
            self.tokens = fh.read(n_tokens * 4)
            if len(self.tokens) != n_tokens * 4:
                raise ValueError(f"{path}: truncated token table")
            self.data_offset = 8 + 4 + 8 + n_tokens * 4
        self.rows_per_chunk = self.n_ctx - 1 - self.n_ctx // 2
        self.nv = 2 * ((self.n_vocab + 1) // 2) + 4
        self.n_rows = self.n_chunk * self.rows_per_chunk
        expected = self.data_offset + self.n_rows * self.nv * 2
        if self.size != expected:
            raise ValueError(
                f"{path}: size {self.size} != expected {expected} "
                f"(n_vocab={self.n_vocab}, n_chunk={self.n_chunk}, n_ctx={self.n_ctx})"
            )

    def iter_rows(self):
        row_bytes = self.nv * 2
        with self.path.open("rb") as fh:
            fh.seek(self.data_offset)
            for _ in range(self.n_rows):
                raw = fh.read(row_bytes)
                if len(raw) != row_bytes:
                    raise ValueError(f"{self.path}: truncated logits row")
                q = np.frombuffer(raw, dtype="<u2")
                scale, min_log_prob = struct.unpack("<ff", raw[:8])
                lp = scale * q[4 : 4 + self.n_vocab].astype(np.float32) + min_log_prob
                yield lp


def _fit_header(base: KldFile, other: KldFile, name: str) -> None:
    for attr in ("n_ctx", "n_vocab", "n_chunk"):
        if getattr(base, attr) != getattr(other, attr):
            raise ValueError(f"{name} {attr} {getattr(other, attr)} != base {getattr(base, attr)}")
    if base.tokens != other.tokens:
        raise ValueError(f"{name} token table differs from base (must use same corpus/ctx/chunks)")


def _kld(base_lp, other_lp):
    mask = base_lp > -16.0
    if not mask.any():
        return 0.0
    p = np.exp(base_lp[mask].astype(np.float64))
    return float(np.sum(p * (base_lp[mask].astype(np.float64) - other_lp[mask].astype(np.float64))))


def _stats(values: np.ndarray) -> dict:
    if values.size == 0:
        return {"n": 0, "mean": None, "median": None, "p90": None, "p99": None, "max": None}
    a = values.astype(np.float64)
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p90": float(np.quantile(a, 0.90)),
        "p99": float(np.quantile(a, 0.99)),
        "max": float(a.max()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Confidence-bucketed per-token KLD from .kld files")
    ap.add_argument("base", help="reference .kld logits file")
    ap.add_argument("test", help="test .kld logits file")
    ap.add_argument("--floor", help="optional control .kld (same-binary/re-batch) vs same base")
    ap.add_argument(
        "--margin",
        type=float,
        default=1.0,
        help="reference top-1 minus top-2 log-prob margin for confident top-1 (default 1.0)",
    )
    ap.add_argument("--json-out", help="write JSON report")
    a = ap.parse_args()

    try:
        base = KldFile(a.base)
        test = KldFile(a.test)
        floor = KldFile(a.floor) if a.floor else None
        _fit_header(base, test, "test")
        if floor is not None:
            _fit_header(base, floor, "floor")
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    kld = np.empty(base.n_rows, dtype=np.float64)
    floor_kld = np.empty(base.n_rows, dtype=np.float64) if floor is not None else None
    conf = np.empty(base.n_rows, dtype=np.float64)
    margin = np.empty(base.n_rows, dtype=np.float64)
    top1_same = np.empty(base.n_rows, dtype=bool)
    top1_lp = np.empty(base.n_rows, dtype=np.float64)

    floor_iter = floor.iter_rows() if floor is not None else None
    for i, (b_lp, t_lp) in enumerate(zip(base.iter_rows(), test.iter_rows(), strict=True)):
        if floor_iter is not None:
            f_lp = next(floor_iter)
            floor_kld[i] = _kld(b_lp, f_lp)
        kld[i] = _kld(b_lp, t_lp)
        imax = int(np.argmax(b_lp))
        top1_lp[i] = float(b_lp[imax])
        conf[i] = float(np.exp(b_lp[imax]))
        second = float(np.partition(b_lp, -2)[-2]) if base.n_vocab > 1 else top1_lp[i]
        margin[i] = top1_lp[i] - second
        top1_same[i] = int(np.argmax(t_lp)) == imax

    confident = margin > a.margin
    excess = kld - floor_kld if floor_kld is not None else None
    overall = {
        "n_tokens": int(base.n_rows),
        "kld": _stats(kld),
        "top1_agreement": float(top1_same.mean()) if base.n_rows else None,
        "confident_top1_agreement": (
            float(top1_same[confident].mean()) if confident.any() else None
        ),
        "confident_tokens": int(confident.sum()),
        "confident_share": float(confident.mean()) if base.n_rows else None,
        "margin_threshold": a.margin,
    }
    if excess is not None:
        overall["floor_kld"] = _stats(floor_kld)
        overall["excess_kld"] = _stats(excess)

    buckets = []
    for lo, hi in CONF_BUCKETS:
        m = (conf >= lo) & (conf < hi)
        rec = {
            "range": [lo, min(hi, 1.0)],
            "n": int(m.sum()),
            "share": float(m.mean()) if base.n_rows else None,
            "kld": _stats(kld[m]),
            "top1_agreement": float(top1_same[m].mean()) if m.any() else None,
            "confident_top1_agreement": (
                float(top1_same[m & confident].mean()) if (m & confident).any() else None
            ),
        }
        if excess is not None:
            rec["floor_kld"] = _stats(floor_kld[m])
            rec["excess_kld"] = _stats(excess[m])
        buckets.append(rec)

    report = {
        "base": str(base.path),
        "test": str(test.path),
        "floor": str(floor.path) if floor is not None else None,
        "shape": {
            "n_ctx": base.n_ctx,
            "n_vocab": base.n_vocab,
            "n_chunk": base.n_chunk,
            "n_rows": base.n_rows,
        },
        "overall": overall,
        "buckets": buckets,
    }
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(report, indent=2) + "\n")

    def fmt(v):
        return f"{v:.6f}" if v is not None else "-"

    print(
        f"# kld_buckets base={base.path} test={test.path}"
        + (f" floor={floor.path}" if floor is not None else "")
    )
    print(
        f"# n_ctx={base.n_ctx} n_vocab={base.n_vocab} chunks={base.n_chunk} "
        f"rows={base.n_rows} margin>{a.margin}"
    )
    k = overall["kld"]
    line = (
        f"overall n={base.n_rows} mean={fmt(k['mean'])} median={fmt(k['median'])} "
        f"p90={fmt(k['p90'])} p99={fmt(k['p99'])} max={fmt(k['max'])} "
        f"top1={100 * overall['top1_agreement']:.3f}% "
        f"confident_top1={100 * overall['confident_top1_agreement']:.3f}% "
        f"(n={overall['confident_tokens']})"
    )
    if excess is not None:
        e = overall["excess_kld"]
        fl = overall["floor_kld"]
        line += (
            f" floor_mean={fmt(fl['mean'])} excess_mean={fmt(e['mean'])} "
            f"excess_median={fmt(e['median'])}"
        )
    print(line)
    print("bucket            share%     n    mean       median     p90        top1%   conf_top1%")
    for b in buckets:
        lo, hi = b["range"]
        st = b["kld"]
        extra = ""
        if excess is not None:
            es = b["excess_kld"]
            extra = f" excess_mean={fmt(es['mean'])}"
        print(
            f"[{lo:.2f},{hi:.2f})   {100 * (b['share'] or 0):6.1f}% {b['n']:6d} "
            f"{fmt(st['mean']):>10} {fmt(st['median']):>10} {fmt(st['p90']):>10} "
            f"{100 * (b['top1_agreement'] or 0):6.2f}% "
            f"{100 * (b['confident_top1_agreement'] or 0):7.2f}%{extra}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
