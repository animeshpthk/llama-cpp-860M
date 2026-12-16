#!/usr/bin/env -S uv run --quiet
"""Check doc-only drift between README.md, BENCHMARKS.md and the patch series.

What: asserts that the four headline depth tables in README.md (Qwen4 and
Gemma, pp2048 and tg128) agree cell-for-cell with the published 4-series
tables in BENCHMARKS.md including base commit and deltas, and that the README
"Current payload" list matches `patches/series` and `patches/manifest.tsv`
(and the STACK overview table) in count, order and names.

When: after any edit to README.md, BENCHMARKS.md, STACK.md, `patches/series` or
`patches/manifest.tsv`; safe to run anywhere (stdlib only, no GPU, no model).

What it is not for: checking prose, links, or numbers against raw runs (that is
what the evidence files and `bench/BENCHMARKS.md` history own). It fails on
mismatch, not on stale evidence beyond the shared headline table.

Usage:
    uv run bench/tools/check_docs.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MINUS = str.maketrans("\u2212\u2013\u2014", "---")
NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")


def first_num(cell: str) -> float | None:
    s = cell.translate(MINUS).replace(",", "")
    m = NUM.search(s)
    return float(m.group()) if m else None


def parse_tables(text: str) -> list[list[list[str]]]:
    tables: list[list[list[str]]] = []
    cur: list[list[str]] = []
    for line in text.splitlines():
        if line.lstrip().startswith("|"):
            cur.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    return tables


def data_rows(table: list[list[str]]) -> list[list[str]]:
    rows = []
    for row in table:
        if all(re.fullmatch(r":?-+:?", c.replace(" ", "")) for c in row):
            continue
        rows.append(row)
    return rows[1:]  # drop header


def find_table(tables: list[list[list[str]]], *headers: str) -> list[list[str]] | None:
    for table in tables:
        if not table:
            continue
        head = " ".join(table[0])
        if all(h in head for h in headers):
            return table
    return None


def column_index(header: list[str], needle: str) -> int | None:
    for i, cell in enumerate(header):
        if needle in cell:
            return i
    return None


def section(text: str, heading: str) -> str:
    m = re.search(rf"^{re.escape(heading)}\s*$", text, re.M)
    if not m:
        return ""
    rest = text[m.end() :]
    nxt = re.search(r"^## ", rest, re.M)
    return rest[: nxt.start()] if nxt else rest


def main() -> int:
    readme = (ROOT / "README.md").read_text()
    bench = (ROOT / "BENCHMARKS.md").read_text()
    errors: list[str] = []

    rtables = parse_tables(readme)
    btables = parse_tables(bench)

    # ---- base commit ---------------------------------------------------------
    rb = re.search(r"upstream base \*{0,2}`([0-9a-f]+)`", readme)
    bb = re.search(r"same upstream base `([0-9a-f]+)`", bench)
    if not rb or not bb:
        errors.append(
            "base commit: README 'upstream base' or BENCHMARKS 'same upstream base' missing"
        )
    elif rb.group(1) != bb.group(1):
        errors.append(f"base commit: README {rb.group(1)} != BENCHMARKS {bb.group(1)}")

    # ---- headline depth tables (Qwen4 + Gemma, pp2048 + tg128) ---------------
    # README exports 4 compact "ours HIP / upstream" + "ours Vulkan / upstream"
    # tables in order (Qwen pp, Qwen tg, Gemma pp, Gemma tg); BENCHMARKS owns
    # the same 4 full 4-series tables in that order. Check every cell and delta.
    b_tables = [
        t
        for t in btables
        if all(
            x in " ".join(t[0])
            for x in ("ours HIP", "upstream HIP", "ours Vulkan", "upstream Vulkan")
        )
    ]
    r_tables = [t for t in rtables if "ours HIP / upstream" in " ".join(t[0])]
    if not r_tables:
        errors.append("README headline depth tables not found")
    if not b_tables:
        errors.append("BENCHMARKS 4-series depth tables not found")
    if len(r_tables) != len(b_tables):
        errors.append(
            f"headline depth tables: README {len(r_tables)} != BENCHMARKS {len(b_tables)}"
        )
    for ti, (rt, bt) in enumerate(zip(r_tables, b_tables, strict=False)):
        rhead, bhead = rt[0], bt[0]
        r_hip = next((i for i, c in enumerate(rhead) if "ours HIP / upstream" in c), None)
        r_vk = next((i for i, c in enumerate(rhead) if "Vulkan" in c and "/" in c), None)
        b_ci = {
            k: column_index(bhead, k)
            for k in ("ours HIP", "upstream HIP", "ours Vulkan", "upstream Vulkan")
        }
        if None in (r_hip, r_vk) or any(v is None for v in b_ci.values()):
            errors.append(f"headline table {ti}: column headers incomplete")
            continue
        brows = {r[0]: r for r in data_rows(bt)}
        for row in data_rows(rt):
            depth = row[0]
            if depth not in brows:
                errors.append(f"headline table {ti}: depth {depth!r} missing in BENCHMARKS")
                continue
            b = brows[depth]
            for label, pair_col, delta_col, oi, ui in (
                ("HIP", r_hip, r_hip + 1, b_ci["ours HIP"], b_ci["upstream HIP"]),
                ("Vulkan", r_vk, r_vk + 1, b_ci["ours Vulkan"], b_ci["upstream Vulkan"]),
            ):
                parts = [first_num(p) for p in row[pair_col].split("/")]
                bv = [first_num(b[oi]), first_num(b[ui])]
                if len(parts) != 2 or any(v is None for v in parts) or any(v is None for v in bv):
                    errors.append(f"headline table {ti} {depth} {label}: malformed cells")
                    continue
                for arm, rv, bval in (("ours", parts[0], bv[0]), ("upstream", parts[1], bv[1])):
                    if abs(rv - bval) > 1e-9:
                        errors.append(
                            f"headline table {ti} {depth} {label} {arm}: README {rv} != BENCHMARKS {bval}"
                        )
                dv = first_num(row[delta_col])
                exp = (parts[0] / parts[1] - 1.0) * 100.0
                if dv is None or abs(exp - dv) > 0.3:
                    errors.append(
                        f"headline table {ti} {depth} {label} delta: README {dv} vs computed {exp:+.1f}%"
                    )

    # ---- other table (decode, A1b, KLD, ops) --------------------------------
    r_other = find_table(rtables, "other", "value")
    b_dec = find_table(btables, "ours HIP (shipped gates)", "upstream HIP", "ours Vulkan")
    b_a1b = find_table(btables, "shape", "rounds", "off", "on", "delta")
    b_quality = find_table(btables, "comparison", "mean KLD", "top-p")
    if not r_other:
        errors.append("README 'other' headline table not found")

    if r_other:
        dec_rows = {}
        if b_dec:
            dh = b_dec[0]
            hcol = column_index(dh, "ours HIP (shipped gates)")
            vcol = column_index(dh, "ours Vulkan")
            for r in data_rows(b_dec):
                if hcol is not None and vcol is not None:
                    dec_rows[r[0]] = (first_num(r[hcol]), first_num(r[vcol]))
        a1b_rows = {}
        if b_a1b:
            ah = b_a1b[0]
            oncol = column_index(ah, "on")
            for r in data_rows(b_a1b):
                m = re.search(r"decode `tg128` @ (\d+K)", r[0])
                if m and oncol is not None:
                    a1b_rows[m.group(1)] = first_num(r[oncol])
        kld_rows = {}
        if b_quality:
            qh = b_quality[0]
            mcol = column_index(qh, "mean KLD")
            pcol = column_index(qh, "top-p")
            for r in data_rows(b_quality):
                if mcol is not None and pcol is not None:
                    kld_rows[r[0]] = (first_num(r[mcol]), first_num(r[pcol]))

        for row in data_rows(r_other):
            label, value = row[0], row[1]
            m = re.fullmatch(r"decode `tg128` (\d+K), Vulkan / HIP \(shipped gates\)", label)
            if m:
                depth = m.group(1)
                parts = [first_num(p) for p in value.split("/")]
                if depth not in dec_rows:
                    errors.append(f"decode {depth}: missing in BENCHMARKS decode table")
                elif len(parts) < 2 or parts[0] is None or parts[1] is None:
                    errors.append(f"decode {depth}: cannot parse README value {value!r}")
                else:
                    hip, vk = dec_rows[depth]
                    # README column order is Vulkan / HIP.
                    if vk is not None and abs(parts[0] - vk) > 1e-9:
                        errors.append(
                            f"decode {depth} Vulkan: README {parts[0]} != BENCHMARKS {vk}"
                        )
                    if hip is not None and abs(parts[1] - hip) > 1e-9:
                        errors.append(f"decode {depth} HIP: README {parts[1]} != BENCHMARKS {hip}")
                continue
            m = re.fullmatch(
                r"decode `tg128` (16K) / (64K), HIP \+ A1b \(baseline `[^`]+`, [^)]+\)", label
            )
            if m:
                parts = [first_num(p) for p in value.split("/")]
                for depth, got in zip((m.group(1), m.group(2)), parts, strict=False):
                    want = a1b_rows.get(depth)
                    if want is None or got is None or abs(got - want) > 1e-9:
                        errors.append(
                            f"A1b decode {depth}: README {got} != BENCHMARKS A1b 'on' {want}"
                        )
                continue
            if label.startswith("KLD vs upstream master, HIP / Vulkan"):
                before, _, after = value.partition(",")
                parts = [first_num(p) for p in before.split("/")]
                tp = re.search(r"top-p\s+(\d+(?:\.\d+)?)\s*%", after)
                for comp, got in zip(
                    ("ours HIP vs upstream HIP", "ours Vulkan vs upstream Vulkan"),
                    parts,
                    strict=False,
                ):
                    want = kld_rows.get(comp)
                    if want is None or got is None or abs(got - want[0]) > 5e-10:
                        errors.append(f"KLD {comp}: README {got} != BENCHMARKS quality row {want}")
                    elif tp and abs(float(tp.group(1)) - want[1]) > 1e-6:
                        errors.append(
                            f"KLD {comp} top-p: README {tp.group(1)}% != BENCHMARKS {want[1]}%"
                        )
                continue
            if label.startswith("`FLASH_ATTN_EXT` ops, HIP") and not re.search(r"\d+/\d+", value):
                errors.append(f"FLASH_ATTN_EXT ops row malformed: {value!r}")

    # ---- patch series / manifest / README payload / STACK -------------------
    series = [
        ln.strip()
        for ln in (ROOT / "patches/series").read_text().splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    manifest = [
        ln.split("\t")[1].strip()
        for ln in (ROOT / "patches/manifest.tsv").read_text().splitlines()
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if manifest != series:
        errors.append(f"patches/manifest.tsv order/names {manifest} != patches/series {series}")

    payload = section(readme, "## Current payload")
    readme_patches = re.findall(r"^(\d+)\.\s+`([^`]+)`", payload, re.M)
    if [int(n) for n, _ in readme_patches] != list(range(1, len(series) + 1)):
        errors.append(
            f"README payload numbering {[int(n) for n, _ in readme_patches]} != 1..{len(series)}"
        )
    if [p for _, p in readme_patches] != series:
        errors.append(
            f"README payload list {[p for _, p in readme_patches]} != patches/series {series}"
        )

    stack = (ROOT / "bench/docs/STACK.md").read_text()
    s_table = find_table(parse_tables(stack), "patch", "backend", "source / author")
    if not s_table:
        errors.append("STACK overview table not found")
    else:
        srows = data_rows(s_table)
        snames = [r[1].strip("`").strip() for r in srows]
        if snames != [p.removesuffix(".patch") for p in series]:
            errors.append(f"STACK overview names {snames} != patches/series {series}")
        if [r[0] for r in srows] != [str(i) for i in range(1, len(series) + 1)]:
            errors.append("STACK overview numbering is not 1..N")

    if errors:
        for e in errors:
            print(f"DRIFT: {e}", file=sys.stderr)
        print(f"check_docs: {len(errors)} drift(s)", file=sys.stderr)
        return 1
    print(
        f"check_docs: OK ({len(series)} patches; README headline tables, "
        "quality row, A1b row and base match BENCHMARKS.md)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
