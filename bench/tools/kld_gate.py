#!/usr/bin/env python3
"""KLD gate: upstream `llama-perplexity --kl-divergence`, base logits reused.

What: saves the reference full-vocab logits once, then compares any number of
test binaries against them. Reports the fields the gate reads (mean/median/max
KLD, 99.9 %, top-p, PPL) and writes the raw output next to the logits.

Why this exists next to `run.py k`: the release gate needs options `run.py k`
does not carry - a per-arm ubatch, per-arm KV type, a corpus/model override and
the re-batching floor arm - and it wants the full stats block on disk.

When: any patch that changes numerics, and every release tag.

Usage:
    bench/tools/kld_gate.py --base BIN --test BIN --tag NAME [--floor]
    bench/tools/kld_gate.py --base BIN --test BIN --tag NAME \
        --env-base GGML_GDN_CHUNK=0 --env-test GGML_GDN_CHUNK=1

    --floor also measures `--ub-base` vs `--ub-test` on the same binary, which is
    the re-batching floor the gate compares against (~1e-2 mean KLD).

    --buckets additionally saves the test arm's full logits and runs
    tools/kld_buckets.py for confidence-bucketed per-token KLD and confident
    top-1 (with per-token floor subtraction when --floor is set). It adds one
    test logits run (plus one base-ub-test control run with --floor) and a JSON
    report at results/kld-<tag>-buckets.json.

Not for: throughput numbers, and not a substitute for the same-binary control
(the floor arm is that control).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run as runner

KEYS = re.compile(
    r"(Mean\s+KLD|Median\s+KLD|Maximum KLD|99\.9%\s+KLD|Mean PPL|Same top p|PPL\(Q\)/PPL\(base\))"
)


def resolve(binary: str) -> str:
    """Accept llama-server paths; the KLD tool sits next to it."""
    if os.path.basename(binary) == "llama-server":
        cand = os.path.join(os.path.dirname(binary), "llama-perplexity")
        if os.access(cand, os.X_OK):
            return cand
    return binary


def env_list(spec: str | None) -> list[str]:
    if not spec:
        return []
    return [item for item in spec.replace(";", ",").split(",") if item]


def common_flags(a, kv_type: str) -> list[str]:
    flags = [
        "-m",
        a.model,
        "-f",
        a.corpus,
        "-c",
        str(a.ctx),
        "--chunks",
        str(a.chunks),
        "-fa",
        "on",
        "-ngl",
        "999",
        "-t",
        "7",
        "-lm",
        "mmap",
        "-lzm",
        "on",
        "-ot",
        "per_layer_token_embd=CPU",
    ]
    if kv_type:
        flags += ["-ctk", kv_type, "-ctv", kv_type]
    return flags


def stats(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if KEYS.search(ln)]


def main() -> int:
    ap = argparse.ArgumentParser(description="KLD gate (upstream llama-perplexity)")
    ap.add_argument("--base", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--corpus", default=str(runner.CORPUS))
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--ub-base", type=int, default=512)
    ap.add_argument("--ub-test", type=int, default=512)
    ap.add_argument("--ctk-base", default="q8_0")
    ap.add_argument("--ctk-test", default="q8_0")
    ap.add_argument("--env-base")
    ap.add_argument("--env-test")
    ap.add_argument("--model", default=str(runner.MODEL))
    ap.add_argument("--force", action="store_true", help="regenerate the base logits")
    ap.add_argument("--floor", action="store_true", help="also measure the re-batching floor")
    ap.add_argument(
        "--buckets",
        action="store_true",
        help="also save test logits and report confidence-bucketed KLD/confident top-1",
    )
    ap.add_argument(
        "--buckets-json",
        help="path for --buckets JSON report (default results/kld-<tag>-buckets.json)",
    )
    a = ap.parse_args()

    base, test = resolve(a.base), resolve(a.test)
    for path in (base, test):
        if not os.access(path, os.X_OK):
            sys.exit(f"not executable: {path}")
    if not os.path.isfile(a.corpus):
        sys.exit(f"missing corpus: {a.corpus}")

    results = os.path.join(runner.ROOT, "results")
    os.makedirs(results, exist_ok=True)
    kld = os.path.join(results, f"kld-base-{a.tag}.kld")
    out = os.path.join(results, f"kld-{a.tag}.txt")
    summary = os.path.join(results, f"kld-{a.tag}-summary.txt")
    logs = os.path.join(runner.RUNS, a.tag)
    os.makedirs(logs, exist_ok=True)
    runtime = (
        runner.RUNTIME_BUNDLE
        if (runner.bundle_dir() / "lib/libhipblas.so.3").exists()
        else runner.RUNTIME_CONTAINER
    )

    def go(log: str, argv: list[str], env: list[str]) -> int:
        return runner.execute(os.path.join(logs, log), argv, runtime, env)

    if a.force or not os.path.exists(kld):
        print(f"=== save base logits ({a.tag})", flush=True)
        rc = go(
            "kld-base.log",
            [base, *common_flags(a, a.ctk_base), "-ub", str(a.ub_base), "--save-all-logits", kld],
            env_list(a.env_base),
        )
        if rc != 0:
            sys.exit("base logits failed")

    print(f"=== KLD {a.tag}: {os.path.basename(test)} vs {os.path.basename(base)}", flush=True)
    rc = runner.execute(
        out,
        [
            test,
            *common_flags(a, a.ctk_test),
            "-ub",
            str(a.ub_test),
            "--kl-divergence",
            "--kl-divergence-base",
            kld,
        ],
        runtime,
        env_list(a.env_test),
    )
    if rc != 0:
        sys.exit(f"KLD failed rc={rc}, see {out}")
    text = Path(out).read_text()
    lines = stats(text)
    Path(summary).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    if a.floor:
        floor_kld = os.path.join(results, f"kld-base-{a.tag}-floor.kld")
        go(
            "kld-floor-base.log",
            [
                base,
                *common_flags(a, a.ctk_base),
                "-ub",
                str(a.ub_base),
                "--save-all-logits",
                floor_kld,
            ],
            env_list(a.env_base),
        )
        floor_out = os.path.join(results, f"kld-{a.tag}-floor.txt")
        runner.execute(
            floor_out,
            [
                base,
                *common_flags(a, a.ctk_base),
                "-ub",
                str(a.ub_test),
                "--kl-divergence",
                "--kl-divergence-base",
                floor_kld,
            ],
            runtime,
            env_list(a.env_base),
        )
        print("\n".join("floor: " + ln for ln in stats(Path(floor_out).read_text())))

    if a.buckets:
        test_logits = os.path.join(results, f"kld-test-{a.tag}.kld")
        if a.force or not os.path.exists(test_logits):
            print(f"=== save test logits ({a.tag})", flush=True)
            rc = go(
                "kld-test.log",
                [
                    test,
                    *common_flags(a, a.ctk_test),
                    "-ub",
                    str(a.ub_test),
                    "--save-all-logits",
                    test_logits,
                ],
                env_list(a.env_test),
            )
            if rc != 0:
                sys.exit("test logits failed")
        bucket_cmd = [
            "uv",
            "run",
            "--quiet",
            str(Path(__file__).with_name("kld_buckets.py")),
            kld,
            test_logits,
            "--json-out",
            a.buckets_json or os.path.join(results, f"kld-{a.tag}-buckets.json"),
        ]
        if a.floor:
            floor_test_logits = os.path.join(results, f"kld-floor-test-{a.tag}.kld")
            if a.force or not os.path.exists(floor_test_logits):
                print(f"=== save floor test logits ({a.tag})", flush=True)
                rc = go(
                    "kld-floor-test.log",
                    [
                        base,
                        *common_flags(a, a.ctk_base),
                        "-ub",
                        str(a.ub_test),
                        "--save-all-logits",
                        floor_test_logits,
                    ],
                    env_list(a.env_base),
                )
                if rc != 0:
                    sys.exit("floor test logits failed")
            bucket_cmd += ["--floor", floor_test_logits]
        print(f"=== confidence buckets ({a.tag})", flush=True)
        proc = subprocess.run(bucket_cmd, capture_output=True, text=True)
        if proc.stdout:
            print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n")
        if proc.returncode != 0:
            print(proc.stderr or "kld_buckets failed", file=sys.stderr)
            return proc.returncode
    print(f"full output: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
