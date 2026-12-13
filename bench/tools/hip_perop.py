#!/usr/bin/env python3
"""Aggregate a rocprofv3 kernel-trace CSV into the summary-hip-* format.

Input is the CSV written by
    rocprofv3 --kernel-trace -f csv -o PREFIX -- <app>
Columns: Kind, Kernel_Name, Start_Timestamp, End_Timestamp, VGPR_Count,
Scratch_Size, ... (ns timestamps).

Output (stdout, or -o FILE) matches the existing summaries:
    total_ms 214340
      9825.65 ms  10048x void dsv4_hc_post<...>

--mean-us appends the per-call mean in microseconds, which is what the tester
reports for attribution. The leading columns stay byte-compatible with the
old summaries so grep/diff still works.
"""

import argparse
import csv
import re
import sys

NAME_MAX = 110


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("csv", help="rocprofv3 kernel trace CSV")
    p.add_argument("-o", "--out", help="write here instead of stdout")
    p.add_argument("--top", type=int, default=30, help="rows to print, 0 = all (default 30)")
    p.add_argument(
        "--min-ms", type=float, default=0.0, help="drop rows below this total (default 0)"
    )
    p.add_argument("--mean-us", action="store_true", help="append mean us per call to each row")
    p.add_argument("--kernel", help="regex on the kernel name; print only matches")
    p.add_argument(
        "--geometry",
        action="store_true",
        help="append block/grid/VGPR/scratch of the largest launch",
    )
    return p.parse_args()


def main():
    args = parse_args()
    pat = re.compile(args.kernel) if args.kernel else None

    # name -> [count, total_ns, block, grid, vgpr, scratch]
    agg = {}

    with open(args.csv, newline="") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        need = {"Kind", "Kernel_Name", "Start_Timestamp", "End_Timestamp"}
        missing = need - cols
        if missing:
            sys.exit(
                "missing columns in {}: {} (header: {})".format(
                    args.csv, ",".join(sorted(missing)), reader.fieldnames
                )
            )

        for row in reader:
            if row.get("Kind") != "KERNEL_DISPATCH":
                continue
            name = row.get("Kernel_Name") or ""
            if not name.strip():
                continue
            if pat and not pat.search(name):
                continue
            try:
                dur_ns = int(row["End_Timestamp"]) - int(row["Start_Timestamp"])
            except (KeyError, TypeError, ValueError):
                continue
            if dur_ns <= 0:
                continue

            rec = agg.get(name)
            if rec is None:
                rec = [0, 0.0, "", "", "", ""]
                agg[name] = rec
            rec[0] += 1
            rec[1] += dur_ns

    if not agg:
        sys.exit(f"no kernel dispatches aggregated from {args.csv}")

    # second pass for per-name launch geometry is not worth it; capture the
    # largest dispatch per name from the same CSV only when asked.
    if args.geometry:
        with open(args.csv, newline="") as f:
            reader = csv.DictReader(f)
            best = {}
            for row in reader:
                if row.get("Kind") != "KERNEL_DISPATCH":
                    continue
                name = row.get("Kernel_Name") or ""
                if not name.strip() or name not in agg:
                    continue
                try:
                    dur = int(row["End_Timestamp"]) - int(row["Start_Timestamp"])
                except (KeyError, TypeError, ValueError):
                    continue
                cur = best.get(name)
                if cur is None or dur > cur[0]:
                    best[name] = (
                        dur,
                        "blk {}x{}x{}".format(
                            row.get("Workgroup_Size_X", "?"),
                            row.get("Workgroup_Size_Y", "?"),
                            row.get("Workgroup_Size_Z", "?"),
                        ),
                        "grid {}x{}x{}".format(
                            row.get("Grid_Size_X", "?"),
                            row.get("Grid_Size_Y", "?"),
                            row.get("Grid_Size_Z", "?"),
                        ),
                        "vgpr {}".format(row.get("VGPR_Count", "?")),
                        "scratch {}".format(row.get("Scratch_Size", "?")),
                    )
            for name, (_, blk, grid, vgpr, scratch) in best.items():
                agg[name][2:6] = [blk, grid, vgpr, scratch]

    rows = []
    grand_ms = 0.0
    for name, (count, total_ns, blk, grid, vgpr, scratch) in agg.items():
        ms = total_ns / 1e6
        grand_ms += ms
        rows.append((ms, count, name, blk, grid, vgpr, scratch))

    rows.sort(key=lambda r: r[0], reverse=True)
    rows = [r for r in rows if r[0] >= args.min_ms]
    if args.top:
        rows = rows[: args.top]

    lines = [f"total_ms {round(grand_ms)}"]
    for ms, count, name, blk, grid, vgpr, scratch in rows:
        short = name[:NAME_MAX]
        line = f"{ms:9.2f} ms {count:6d}x {short}"
        if args.mean_us:
            line += f"  mean {ms * 1000.0 / count:.1f} us"
        if args.geometry:
            line += f"  {blk} {grid} {vgpr} {scratch}"
        lines.append(line)

    text = "\n".join(lines) + "\n"
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
        print(f"wrote {args.out} ({len(rows)} kernels, {grand_ms:.0f} ms total)")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
