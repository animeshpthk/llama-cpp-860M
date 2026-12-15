# Depth charts

`plot_depth.py` renders the two published depth-curve SVGs embedded in
`BENCHMARKS.md` and `README.md`:

- `bench/docs/plots/cfg1215r5-depth-pp2048-v3.svg`
- `bench/docs/plots/cfg1215r5-depth-tg128-v3.svg`

## Rules (user requirement)

- **One single-panel chart per metric** (`pp2048` and `tg128`), with all four
  series in the same chart: ours/upstream × HIP/Vulkan.
- Seaborn theme/palette with colorblind-safe Okabe-Ito colours and distinct
  markers/line styles; clean despined panels; legends above the plot.
- **95 % CI error bars on the main curves** (no separate CI subplot). The CI is
  `t(0.975,4) · sd / √5 = 1.242 · sd` from `summary.tsv` sample sd (n = 5).
- **Both axes start at 0** with a `0` tick at the origin, and the depth axis is
  **linear in tokens** (`0, 8K, 16K, 64K, 128K` positions match their values).
- Numbers in `DATA` are transcribed from `BENCHMARKS.md` (the owner of numbers);
  update both together.

## Run

```bash
# with network/PyPI available
uv sync --project bench/charts        # creates uv.lock on first run
uv run --project bench/charts bench/charts/plot_depth.py --out-dir bench/docs/plots

# offline fallback (this host has no PyPI route; use an existing venv with
# matplotlib + seaborn, e.g. /home/fine/AI-slop/mplib/.venv/bin/python)
/home/fine/AI-slop/mplib/.venv/bin/python bench/charts/plot_depth.py --out-dir bench/docs/plots
```

Bump the cache-bust suffix after a chart change so GitHub's raw image cache
serves the new SVG, and update the links in `BENCHMARKS.md`, `README.md` and
`bench/HANDOFF.md`:

```bash
uv run --project bench/charts bench/charts/plot_depth.py --suffix v4
```

`uv.lock` is not committed yet because PyPI is unreachable from this host; add
it once `uv sync` can reach the index.
