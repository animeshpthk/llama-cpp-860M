# Archived one-off benchmark drivers

These are retired experiment drivers, moved here on 2026-12-13 when the repo
settled on a single measurement entry point (`bench/run.py`). They are kept for
provenance — `HISTORY.md` describes experiments that used them — and are **not**
maintained: paths, flags and defaults may no longer match the tree.

Do not add to this directory (see `AGENTS.md` §Measurements). If a measurement is
needed again, it belongs in `bench/` as a `run.py` subcommand or as a named
script with a header docstring saying what it measures, when to use it, and how.

Numbered `run_*` scripts here include the per-iteration drivers from iter1-iter9
(e.g. `run_ws_sweep.sh` was superseded by `bench/run.py p` + `tools/trace_bins.py`,
which are still live in `bench/`).
