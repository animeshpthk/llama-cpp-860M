# Depth charts

`plot_depth.py` renders the four published depth-curve SVGs embedded in
`BENCHMARKS.md` and `README.md` (base `98c03e148c`, matrix `ovn-20261216`,
2026-12-17):

- `bench/docs/plots/ovn-20261216-qwen4-depth-pp2048-v1.svg`
- `bench/docs/plots/ovn-20261216-qwen4-depth-tg128-v1.svg`
- `bench/docs/plots/ovn-20261216-gemma4-depth-pp2048-v1.svg`
- `bench/docs/plots/ovn-20261216-gemma4-depth-tg128-v1.svg`

## Rules (user requirement)

- **One single-panel chart per metric per model** (`pp2048` and `tg128`), with
  all four series in the same chart: ours/upstream × HIP/Vulkan.
  Seaborn theme/palette with colorblind-safe Okabe-Ito colours and distinct
  markers/line styles; clean despined panels; legends above the plot.
- **95 % CI error bars on the main curves** (no separate CI subplot). The CI is
  `t(0.975,4) · sd / √5 = 1.242 · sd` from `summary.tsv` sample sd (n = 5).
- **Both axes start at 0** with a `0` tick at the origin, and the depth axis is
  **linear in tokens** (`0, 16K, 32K, 64K, 128K` positions match their values).
- Numbers in `MODELS` are transcribed from `BENCHMARKS.md` (the owner of
  numbers); update both together.

## Gemma-4 E4B dense prefill profile charts

`plot_gemma4_profile.py` renders the two profile charts embedded in
`bench/results/GEMMA4-PREFILL-PROFILE-2026-12-16.md`:

- `bench/docs/plots/gemma4-e4b-prefill-depth-throughput-v1.svg`
- `bench/docs/plots/gemma4-e4b-prefill-depth-breakdown-v1.svg`

Same style rules (single-panel per metric, seaborn theme + Okabe-Ito palette,
CI error bars, zero-origin linear depth axis, legend above the plot). Data is
transcribed from the profile results doc: mean of the last 3 timed 2048-token
`llama-bench` reps per depth, 95 % CI = `t(0.975,2)·sd/√3 = 2.484·sd`
(n = 3). Run with the offline matplotlib/seaborn venv:

```bash
/home/fine/AI-slop/mplib/.venv/bin/python bench/charts/plot_gemma4_profile.py --out-dir bench/docs/plots
```

Bump the `--suffix` (`v1` → `v2`) after changing a chart and update links in the
profile results doc.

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
uv run --project bench/charts bench/charts/plot_depth.py --suffix v2
```

`uv.lock` is not committed yet because PyPI is unreachable from this host; add
it once `uv sync` can reach the index.
