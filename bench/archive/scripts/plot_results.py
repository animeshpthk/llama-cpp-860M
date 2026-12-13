#!/usr/bin/env python3
"""Build results/report.html from the benchmark summaries, no dependencies.

Charts are inline SVG. The Vulkan per-pipeline section is filled if
results/vulkan-attribution.txt exists (parse_vk_perf.py writes it).
"""
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"

W, H = 880, 420
PAD_L, PAD_R, PAD_T, PAD_B = 70, 25, 45, 55
COLORS = ["#3b82f6", "#ef4444", "#10b981", "#f59e0b", "#8b5cf6", "#06b6d4"]


def esc(s):
    return html.escape(str(s))


def chart_line(title, xs, series, ylabel):
    """series: list of (name, [values]) with one value per x label."""
    allv = [v for _, ys in series for v in ys]
    vmax = max(allv) * 1.12 if allv else 1
    plot_w = W - PAD_L - PAD_R
    plot_h = H - PAD_T - PAD_B

    def sx(i):
        return PAD_L + (plot_w * i / max(1, len(xs) - 1))

    def sy(v):
        return PAD_T + plot_h * (1 - v / vmax)

    out = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">',
           f'<text x="{W/2}" y="24" text-anchor="middle" font-size="17" font-weight="600">{esc(title)}</text>']
    for k in range(5):
        v = vmax * k / 4
        y = sy(v)
        out.append(f'<line x1="{PAD_L}" y1="{y:.1f}" x2="{W-PAD_R}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        out.append(f'<text x="{PAD_L-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#6b7280">{v:.0f}</text>')
    out.append(f'<text x="16" y="{H/2}" transform="rotate(-90 16 {H/2})" text-anchor="middle" font-size="12" fill="#6b7280">{esc(ylabel)}</text>')
    for i, x in enumerate(xs):
        out.append(f'<text x="{sx(i):.1f}" y="{H-PAD_B+20}" text-anchor="middle" font-size="12">{esc(x)}</text>')
    for si, (name, ys) in enumerate(series):
        c = COLORS[si % len(COLORS)]
        pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(ys))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2.5"/>')
        for i, v in enumerate(ys):
            out.append(f'<circle cx="{sx(i):.1f}" cy="{sy(v):.1f}" r="4" fill="{c}"/>')
        out.append(f'<text x="{W-PAD_R-8}" y="{PAD_T+16+si*18}" text-anchor="end" font-size="12" fill="{c}">{esc(name)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def chart_bar(title, labels, values, ylabel):
    vmax = max(values) * 1.15 if values else 1
    plot_w = W - PAD_L - PAD_R
    plot_h = H - PAD_T - PAD_B
    bw = plot_w / max(1, len(labels)) * 0.6
    out = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">',
           f'<text x="{W/2}" y="24" text-anchor="middle" font-size="17" font-weight="600">{esc(title)}</text>']
    for k in range(5):
        v = vmax * k / 4
        y = PAD_T + plot_h * (1 - v / vmax)
        out.append(f'<line x1="{PAD_L}" y1="{y:.1f}" x2="{W-PAD_R}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        out.append(f'<text x="{PAD_L-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#6b7280">{v:.0f}</text>')
    out.append(f'<text x="16" y="{H/2}" transform="rotate(-90 16 {H/2})" text-anchor="middle" font-size="12" fill="#6b7280">{esc(ylabel)}</text>')
    for i, (lab, v) in enumerate(zip(labels, values)):
        x = PAD_L + plot_w * (i + 0.5) / len(labels) - bw / 2
        y = PAD_T + plot_h * (1 - v / vmax)
        h = PAD_T + plot_h - y
        out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{h:.1f}" fill="{COLORS[i%len(COLORS)]}" rx="3"/>')
        out.append(f'<text x="{x+bw/2:.1f}" y="{y-6:.1f}" text-anchor="middle" font-size="11">{v:.1f}</text>')
        out.append(f'<text x="{x+bw/2:.1f}" y="{H-PAD_B+20}" text-anchor="middle" font-size="12">{esc(lab)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def parse_attribution():
    rows = []
    f = RES / "attribution.txt"
    if not f.exists():
        return rows
    for line in f.read_text().splitlines():
        m = re.match(r"^(dense|sparse)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", line.strip())
        if m:
            rows.append(dict(mode=m.group(1), depth=int(m.group(2)), pp=float(m.group(3)),
                             ms=float(m.group(4)), mb=float(m.group(5)), j=float(m.group(6))))
    return rows


def parse_kv():
    f = RES / "kvsparse-summary.txt"
    if not f.exists():
        return []
    blocks = f.read_text().split("=== kvsparse summary")
    rows = []
    for block in reversed(blocks):
        for line in block.splitlines():
            m = re.match(r"\s*(\w+)\s+n=3\s+pp=\s*([\d.]+)", line)
            if m:
                rows.append((m.group(1), float(m.group(2))))
        if len(rows) >= 6:
            break
    order = ["q8_0", "q5_1", "iq4_nl", "q4_1", "q5_0", "q4_0"]
    rows.sort(key=lambda t: order.index(t[0]) if t[0] in order else 99)
    return rows


def parse_tables():
    f = RES / "compact-table.txt"
    if not f.exists():
        return []
    text = f.read_text()
    blocks = re.split(r"=== compact table ([^\n]+) ===", text)
    out = []
    for i in range(1, len(blocks), 2):
        ts, body = blocks[i], blocks[i + 1]
        row = {"ts": ts, "rows": [], "decode": []}
        for line in body.splitlines():
            m = re.match(r"prefill\s+(\d+): master\s+([\d.]+)\s+full\s+([\d.]+)\s+([+-][\d.]+)%", line.strip())
            if m:
                row["rows"].append((int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))))
            m = re.match(r"decode \d+ : (\S+)\s+tg=([\d.]+)", line.strip())
            if m:
                row["decode"].append((m.group(1), float(m.group(2))))
        if row["rows"]:
            out.append(row)
    return out


def parse_vk(fname="vulkan-attribution.txt"):
    f = RES / fname
    if not f.exists():
        return []
    rows = []
    for line in f.read_text().splitlines():
        m = re.match(r"(.+?)\s+([\d.]+)\s+([\d.]+)%\s*([\d.]*)", line.strip())
        if m:
            rows.append((m.group(1), float(m.group(2)), float(m.group(3)), m.group(4)))
    return rows[:15]


def table(headers, rows):
    h = "".join(f"<th>{esc(x)}</th>" for x in headers)
    b = "".join("<tr>" + "".join(f"<td>{esc(x)}</td>" for x in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def main():
    attr = parse_attribution()
    kv = parse_kv()
    tables = parse_tables()
    vk = parse_vk()
    vkd = parse_vk("vulkan-attribution-dense.txt")
    vkc = parse_vk("vulkan-attribution-dec.txt")

    parts = ["<!doctype html><meta charset='utf-8'><title>860M benchmark report</title>",
             "<style>body{font-family:system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#111}"
             "table{border-collapse:collapse;margin:12px 0;font-size:14px}th,td{border:1px solid #d1d5db;padding:4px 8px;text-align:right}"
             "th{background:#f3f4f6}td:first-child,th:first-child{text-align:left}"
             "svg{max-width:100%;height:auto;margin:16px 0;border:1px solid #e5e7eb;border-radius:6px}"
             "h2{margin-top:32px}small{color:#6b7280}</style>",
             "<h1>Radeon 860M (gfx1152) benchmark report</h1>",
             "<p><small>Generated from results/. Stock config, balanced profile.</small></p>"]

    if attr:
        xs = [f"{r['depth']//1024}k" for r in attr if r["mode"] == "dense"]
        dense = [r["pp"] for r in attr if r["mode"] == "dense"]
        sparse = [r["pp"] for r in attr if r["mode"] == "sparse"]
        parts.append("<h2>Prefill vs depth</h2>")
        parts.append(chart_line("Prefill, q8_0, keeper", xs, [("dense", dense), ("sparse", sparse)], "tokens/s"))
        parts.append(chart_line("Energy per token", xs, [("dense", [r["j"] for r in attr if r["mode"] == "dense"]),
                                                         ("sparse", [r["j"] for r in attr if r["mode"] == "sparse"])], "J/token"))
        parts.append(table(["mode", "depth", "pp", "ms/tok", "J/tok"],
                           [(r["mode"], r["depth"], f"{r['pp']:.1f}", f"{r['ms']:.1f}", f"{r['j']:.3f}") for r in attr]))

    if kv:
        parts.append("<h2>KV type at 64K, sparse on, 3 reps</h2>")
        parts.append(chart_bar("KV type, 64K, sparse on", [k for k, _ in kv], [v for _, v in kv], "tokens/s"))
        parts.append(table(["KV", "pp @ 64K"], [(k, f"{v:.1f}") for k, v in kv]))

    for t in tables[-2:]:
        parts.append(f"<h2>Compact table, {esc(t['ts'])}</h2>")
        parts.append(table(["depth", "master", "full", "delta"],
                           [(d, f"{m:.1f}", f"{f:.1f}", f"{p:+.1f}%") for d, m, f, p in t["rows"]]))
        if t["decode"]:
            parts.append(table(["arm", "tg"], [(a, f"{v:.2f}") for a, v in t["decode"]]))

    if vk:
        parts.append("<h2>Vulkan per-pipeline attribution, prefill 64K, sparse on</h2>")
        parts.append(chart_bar("Vulkan time by pipeline", [r[0][:28] for r in vk[:10]],
                               [r[2] for r in vk[:10]], "% of GPU time"))
        parts.append(table(["pipeline", "total us", "%", "GFLOPS/s"],
                           [(r[0][:70], f"{r[1]:.0f}", f"{r[2]:.1f}", r[3]) for r in vk]))
    else:
        parts.append("<h2>Vulkan per-pipeline attribution</h2><p><small>Run parse_vk_perf.py first.</small></p>")

    if vkd:
        sp = {r[0]: r for r in vk}
        de = {r[0]: r for r in vkd}
        names = sorted(set(sp) | set(de),
                       key=lambda n: -(de[n][2] if n in de else 0))[:10]
        rows = []
        for n in names:
            rows.append((n[:70],
                         f"{sp[n][2]:.1f}" if n in sp else "-",
                         f"{de[n][2]:.1f}" if n in de else "-",
                         sp[n][3] if n in sp else "-",
                         de[n][3] if n in de else "-"))
        parts.append("<h2>Prefill 64K: sparse on vs off</h2>")
        parts.append(table(["pipeline", "sparse %", "dense %", "sparse GFLOPS/s", "dense GFLOPS/s"], rows))

    if vkc:
        parts.append("<h2>Vulkan per-pipeline attribution, decode 64K</h2>")
        parts.append(chart_bar("Decode time by pipeline", [r[0][:28] for r in vkc[:10]],
                               [r[2] for r in vkc[:10]], "% of GPU time"))
        parts.append(table(["pipeline", "total us", "%", "GFLOPS/s"],
                           [(r[0][:70], f"{r[1]:.0f}", f"{r[2]:.1f}", r[3]) for r in vkc]))

    (RES / "report.html").write_text("\n".join(parts))
    print(f"wrote {RES / 'report.html'}")


if __name__ == "__main__":
    main()
