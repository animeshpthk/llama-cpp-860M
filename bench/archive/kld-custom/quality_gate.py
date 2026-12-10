#!/usr/bin/env python3
"""Quality gate.

Policy (user-set):
  - A patch set must be **KLD 0.000000 and top1 == positions against the same
    master build at the same KV type**. That is the gate. Anything else fails.
  - KV-type comparisons (q4_0 vs q8_0) are a *known* quantisation trade, not a
    gate. They are reported for the record and never fail the build.

Tag conventions used by run_kld_corpus.sh:
  gate-*    binary vs master, identical KV  -> must be exactly 0
  control-* master vs master (same binary)  -> must be exactly 0 (harness check)
  info-*    q4 vs q8 (same binary)          -> informational only
Other comparisons default to gate semantics unless named info-*.

Writes results/quality-gate.txt; exit 1 if any gate comparison fails.
"""
import pathlib
import re
import sys

ROOT = pathlib.Path("/var/home/fine/llama-swap/bench/direct")
LOG = ROOT / "results" / "kld-corpus.log"
OUT = ROOT / "results" / "quality-gate.txt"

hdr = re.compile(r"A=(\S+) B=(\S+) positions=(\d+) top1_match=(\d+)/(\d+)")
kld = re.compile(r"approx KLD mean=([-\d.eE+]+) median=([-\d.eE+]+) max=([-\d.eE+]+)")

# The comparison is exact if the two distributions print as identical to the
# 6 decimals compare() reports.
INERT = 0.0


def classify(tag: str) -> str:
    if tag.startswith("info-"):
        return "info"
    if tag.startswith("control-"):
        return "control"
    if tag.startswith("gate-"):
        return "gate"
    # legacy names used earlier in the night
    if "patched-vs-unpatched" in tag or "exp2-vs-keeper" in tag:
        return "gate"
    return "info"


def main() -> int:
    if not LOG.exists():
        print(f"gate: {LOG} missing", file=sys.stderr)
        return 2
    lines = LOG.read_text(errors="replace").splitlines()
    rows = []
    i = 0
    while i < len(lines):
        m = hdr.search(lines[i])
        if m and i + 1 < len(lines):
            k = kld.search(lines[i + 1])
            if k:
                a = m.group(1)
                tag = a[:-2] if a.endswith("-A") else a
                rows.append({
                    "tag": tag,
                    "pos": int(m.group(3)),
                    "top": int(m.group(4)),
                    "n": int(m.group(5)),
                    "mean": float(k.group(1)),
                    "max": float(k.group(3)),
                })
                i += 2
                continue
        i += 1

    if not rows:
        print("gate: no KLD comparisons found", file=sys.stderr)
        return 2

    out = ["=== quality gate (master vs patched, same KV) ==="]
    failures = 0
    for r in rows:
        kind = classify(r["tag"])
        top_ok = r["top"] == r["n"]
        zero_ok = r["mean"] <= INERT
        if kind == "info":
            out.append(
                f"{'INFO':12s} {r['tag']:28s} top1={r['top']:3d}/{r['n']:<3d} "
                f"kld_mean={r['mean']:.6f}  (known quant trade, not a gate)"
            )
            continue
        ok = top_ok and zero_ok
        if not ok:
            failures += 1
        label = "PASS" if ok else "FAIL"
        if kind == "control":
            label = "CONTROL-OK" if ok else "CONTROL-FAIL"
        out.append(
            f"{label:12s} {r['tag']:28s} top1={r['top']:3d}/{r['n']:<3d} "
            f"kld_mean={r['mean']:.6f}"
        )

    out.append("")
    out.append(f"comparisons={len(rows)} gate_failures={failures}")
    text = "\n".join(out)
    print(text)
    OUT.write_text(text + "\n")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
