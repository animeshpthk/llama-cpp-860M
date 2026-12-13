#!/usr/bin/env python3
"""Task-level quality probes, not just perplexity.

PPL on wikitext says how well the model fits English prose; it is famously bad
at catching KV-cache damage, because retrieval/long-context tasks degrade first.
This harness runs deterministic, exactly-scorable probes on the same server:

  niah    passkey retrieval at depth (the RULER/NIAH canary)
  code    retrieve a BUILD_ID from a long source file
  multi   retrieve a number from German/Japanese/Hindi text
  tool    emit a valid JSON tool call carrying values from the context
  arith   read two operands out of a long context and multiply

Every probe is exact-match, so the result is a pass rate rather than a distance.
"""

import argparse
import json
import re
import time

import kv_kld as kk
import prefill_ab as pa

ROOT = pa.ROOT
CORPORA = {
    "wiki": "results/corpus-wikitext.txt",
    "code": "results/corpus-code.txt",
    "multi": "results/corpus-multilingual.txt",
}


def load_corpora():
    out = {}
    for k, rel in CORPORA.items():
        p = ROOT / rel
        out[k] = p.read_text(errors="replace")
    return out


def prefix_with(corpus, depth, pos, needle):
    need = int(depth * pa.CPT)
    need = min(need, max(0, len(corpus) - len(needle) - 1))
    base = corpus[:need]
    cut = int(len(base) * pos)
    return base[:cut] + needle + base[cut:]


def ask(prefix, query, gen=32):
    pa.complete(prefix, True)
    resp = pa.post(
        "/completion",
        {
            "prompt": prefix + query,
            "n_predict": gen,
            "cache_prompt": True,
            "temperature": 0,
            "top_k": 1,
            "seed": 1,
        },
    )
    return (resp.get("content") or "").strip()


def digits(s):
    return "".join(re.findall(r"\d", s))


def first_json(s):
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def build_tasks(scale):
    tasks = []

    def niah(depth, pos):
        key = f"{1000000 + (hash((depth, pos)) % 8999999):07d}"
        needle = f"\nThe vault pass key is {key}.\n"
        tasks.append(
            {
                "name": f"niah-{depth // 1024}k-{int(pos * 100)}",
                "corpus": "wiki",
                "depth": depth,
                "pos": pos,
                "needle": needle,
                "query": "\n\nQuestion: what is the vault pass key? Answer with the digits only.",
                "expect": key,
                "checker": "digits",
            }
        )

    for pos in (0.1, 0.5, 0.9) if scale == "full" else (0.1, 0.9):
        niah(8192, pos)
    for pos in (0.1, 0.5, 0.9) if scale == "full" else (0.5,):
        niah(32768, pos)
    niah(65536, 0.5)
    if scale == "full":
        niah(65536, 0.1)
        niah(65536, 0.9)

    build_id = "ZX81-QWERTY-42"
    tasks.append(
        {
            "name": "code-build-id",
            "corpus": "code",
            "depth": 16384,
            "pos": 0.5,
            "needle": f"\n// BUILD_ID: {build_id}\n",
            "query": "\n\nWhat is the BUILD_ID in the comment? Answer with the token only.",
            "expect": build_id,
            "checker": "contains",
        }
    )

    number = "739184"
    tasks.append(
        {
            "name": "multi-number",
            "corpus": "multi",
            "depth": 16384,
            "pos": 0.5,
            "needle": f"\nDie Nummer des Tresors ist {number}. 金庫の番号は {number} です。 तिजोरी की संख्या {number} है।\n",
            "query": "\n\nWhich six-digit number appears in the text? Answer with digits only.",
            "expect": number,
            "checker": "digits",
        }
    )

    city, unit = "Osaka", "celsius"
    tasks.append(
        {
            "name": "tool-call",
            "corpus": "wiki",
            "depth": 16384,
            "pos": 0.5,
            "needle": f"\nRequest: city={city}, unit={unit}.\n",
            "query": (
                "\n\nReply with JSON only, no prose: "
                '{"tool":"get_weather","city":"<CITY>","unit":"<UNIT>"}'
            ),
            "expect": {"tool": "get_weather", "city": city, "unit": unit},
            "checker": "json",
        }
    )

    tasks.append(
        {
            "name": "arith",
            "corpus": "code",
            "depth": 16384,
            "pos": 0.5,
            "needle": "\n// operands: a=137, b=29\n",
            "query": "\n\nReturn a*b as digits only.",
            "expect": "3973",
            "checker": "digits",
        }
    )
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--bin", default="")
    ap.add_argument("--ctk", default="q8_0")
    ap.add_argument("--ctv", default="q8_0")
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--scale", choices=("lite", "full"), default="lite")
    ap.add_argument("--only", default="", help="task-name prefix filter, e.g. niah")
    a = ap.parse_args()

    if a.bin:
        pa.BIN = a.bin
    corpora = load_corpora()
    tasks = build_tasks(a.scale)
    if a.only:
        tasks = [t for t in tasks if t["name"].startswith(a.only)]
    out = ROOT / "results" / f"quality-tasks-{a.label}.jsonl"

    opts = kk.make_opts(a.label, a.ctx, a.ctk, a.ctv)
    proc, logf, _log, wd = pa.start_server(opts, opts.ckpt, opts.env)
    rows = []
    try:
        pa.complete("hello", False)
        for t in tasks:
            pre = prefix_with(corpora[t["corpus"]], t["depth"], t["pos"], t["needle"])
            t0 = time.time()
            got = ask(pre, t["query"])
            ok = False
            if t["checker"] == "digits":
                # exact-match a *number*, not every digit concatenated: the model
                # often repeats the needle ("... is 9381636. ... is 9381636."),
                # which the old join turned into 93816369381636 and failed.
                ok = t["expect"] in re.findall(r"\d+", got)
            elif t["checker"] == "contains":
                ok = t["expect"].lower() in got.lower()
            elif t["checker"] == "json":
                j = first_json(got)
                ok = isinstance(j, dict) and all(
                    str(j.get(k, "")).lower() == str(v).lower() for k, v in t["expect"].items()
                )
            row = {
                "ts": time.strftime("%FT%T"),
                "label": a.label,
                "task": t["name"],
                "kv": f"{a.ctk}/{a.ctv}",
                "depth": t["depth"],
                "ok": ok,
                "expect": t["expect"],
                "got": got[:120],
                "wall_s": round(time.time() - t0, 1),
            }
            rows.append(row)
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(
                f"[{a.label}] {t['name']:18s} {'PASS' if ok else 'FAIL'}  got={got[:50]!r}",
                flush=True,
            )
    finally:
        print(f"[{a.label}] watchdog: {pa.stop_server(proc, logf, wd)}", flush=True)

    n = len(rows)
    k = sum(1 for r in rows if r["ok"])
    print(f"\n[{a.label}] {k}/{n} passed ({100.0 * k / n:.0f}%)")
    print(f"rows -> {out}")


if __name__ == "__main__":
    main()
