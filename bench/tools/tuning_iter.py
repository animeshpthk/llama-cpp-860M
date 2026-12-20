#!/usr/bin/env python3
"""Prepare/close one tuning iteration's worktree, state and scoped reviewer.

Why: the orchestrator should route roles, not repeat worktree bookkeeping or
provision broad write access. `prepare` creates the iteration worktree from
BENCH_BASELINE, writes a small JSON state file, and generates
`.opencode/agents/reviewer-iter<N>.md` from the read-only reviewer template with
edit permission for exactly `bench/results/TUNING-VERDICT-iter<N>.md` and no
other path. `close` removes the worktree, branch and generated reviewer after
checking a diff was preserved if the worktree is dirty.

Usage:
  python3 bench/tools/tuning_iter.py prepare --iter 34 \
      --item muse-adaptive-draft-length --branch iter34-muse-adaptive-draft
  python3 bench/tools/tuning_iter.py show --iter 34
  python3 bench/tools/tuning_iter.py close --iter 34 [--keep-worktree] [--force]

State and scratch live under `/tmp/opencode/iter<N>/` (state.json); raw runs
stay under `$BENCH_ROOT/results/runs/iter<N>-*`. This tool never runs the GPU
or commits; the orchestrator uses the checklist tools and commit tool itself.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))

import benv  # noqa: E402

SCRATCH = Path("/tmp/opencode")


def run_git(args: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True)
    if check and result.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed ({result.returncode}):\n{result.stdout}{result.stderr}"
        )
    return result


def state_path(iter_n: int) -> Path:
    return SCRATCH / f"iter{iter_n}" / "state.json"


def load_state(iter_n: int) -> dict:
    path = state_path(iter_n)
    if not path.is_file():
        raise FileNotFoundError(f"no iteration state at {path}; run prepare first")
    return json.loads(path.read_text())


def save_state(iter_n: int, state: dict) -> None:
    path = state_path(iter_n)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2) + "\n")


def write_scoped_reviewer(iter_n: int) -> tuple[str, Path]:
    """Copy the read-only reviewer template and allow edit to one verdict file."""
    base = ROOT / ".opencode" / "agents" / "reviewer.md"
    text = base.read_text()
    if not text.startswith("---\n"):
        raise RuntimeError(f"{base} lacks YAML frontmatter")
    split = text.find("\n---\n", 4)
    if split < 0:
        raise RuntimeError(f"{base} frontmatter has no closing ---")
    frontmatter = text[:split]
    rest = text[split:]

    # The base reviewer is read-only. A generated per-iteration agent adds one
    # edit rule for exactly its assigned verdict file; no wildcard survives.
    if re.search(r"action:\s*edit", frontmatter):
        raise RuntimeError(f"{base} must stay read-only; remove its edit permission")
    verdict_rel = f"bench/results/TUNING-VERDICT-iter{iter_n}.md"
    rule = f'\n  - action: edit\n    resource: "{verdict_rel}"\n    effect: allow\n'
    generated = frontmatter + rule + rest
    target = ROOT / ".opencode" / "agents" / f"reviewer-iter{iter_n}.md"
    target.write_text(generated)
    return f"reviewer-iter{iter_n}", target


def cmd_prepare(args: argparse.Namespace) -> None:
    baseline = benv.get_path("BENCH_BASELINE")
    if not baseline.is_dir():
        raise RuntimeError(f"BENCH_BASELINE is not a directory: {baseline}")
    src_root = benv.get_path("BENCH_SRC")
    worktree = Path(args.worktree) if args.worktree else src_root / f"llama-iter{args.iter}"
    branch = args.branch or f"iter{args.iter}-{args.item}"
    base = args.base or run_git(["rev-parse", "--short", "HEAD"], baseline).stdout.strip()

    if worktree.exists():
        if not (worktree / ".git").exists():
            raise RuntimeError(f"{worktree} exists but is not a git worktree")
    else:
        worktree.parent.mkdir(parents=True, exist_ok=True)
        run_git(["worktree", "add", "-b", branch, str(worktree), base], baseline)

    agent, agent_path = write_scoped_reviewer(args.iter)
    verdict_rel = f"bench/results/TUNING-VERDICT-iter{args.iter}.md"
    state = {
        "iter": args.iter,
        "item_id": args.item,
        "worktree": str(worktree),
        "branch": branch,
        "base": base,
        "baseline": str(baseline),
        "plan": f"bench/results/TUNING-PLAN-iter{args.iter}.md",
        "verdict": verdict_rel,
        "evidence": f"bench/results/TUNING-EVIDENCE-iter{args.iter}.md",
        "reviewer_agent": agent,
        "reviewer_agent_file": str(agent_path.relative_to(ROOT)),
        "stage": "prepared",
        "prepared_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    save_state(args.iter, state)
    print(json.dumps(state, indent=2))


def cmd_show(args: argparse.Namespace) -> None:
    print(json.dumps(load_state(args.iter), indent=2))


def cmd_set_stage(args: argparse.Namespace) -> None:
    state = load_state(args.iter)
    state["stage"] = args.stage
    save_state(args.iter, state)
    print(json.dumps({k: state[k] for k in ("iter", "stage", "worktree", "verdict")}, indent=2))


def cmd_close(args: argparse.Namespace) -> None:
    state = load_state(args.iter)
    baseline = Path(state["baseline"])
    worktree = Path(state["worktree"])
    branch = state["branch"]

    if worktree.exists():
        dirty = run_git(["status", "--porcelain"], worktree).stdout.strip()
        if dirty:
            diff = Path(f"/tmp/opencode/iter{args.iter}.diff")
            if not diff.is_file() and not args.force:
                raise RuntimeError(
                    f"{worktree} is dirty and {diff} is missing; preserve the diff or pass --force"
                )
        if not args.keep_worktree:
            run_git(["worktree", "remove", "--force", str(worktree)], baseline)

    if not args.keep_worktree:
        exists = run_git(["rev-parse", "--verify", f"refs/heads/{branch}"], baseline, check=False)
        if exists.returncode == 0:
            run_git(["branch", "-D", branch], baseline)

    agent_file = ROOT / state.get("reviewer_agent_file", "")
    if state.get("reviewer_agent_file") and agent_file.is_file():
        agent_file.unlink()

    state["stage"] = "closed"
    state["closed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    state["worktree_kept"] = bool(args.keep_worktree)
    save_state(args.iter, state)
    print(json.dumps(state, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="create worktree/state and scoped reviewer agent")
    p.add_argument("--iter", type=int, required=True)
    p.add_argument("--item", required=True, help="checklist item id")
    p.add_argument("--worktree", help="default $BENCH_SRC/llama-iter<N>")
    p.add_argument("--branch", help="default iter<N>-<item>")
    p.add_argument("--base", help="default BENCH_BASELINE HEAD")
    p.set_defaults(func=cmd_prepare)

    s = sub.add_parser("show", help="print iteration state")
    s.add_argument("--iter", type=int, required=True)
    s.set_defaults(func=cmd_show)

    st = sub.add_parser("set-stage", help="update state stage label")
    st.add_argument("--iter", type=int, required=True)
    st.add_argument("--stage", required=True)
    st.set_defaults(func=cmd_set_stage)

    c = sub.add_parser("close", help="delete worktree/branch and scoped reviewer")
    c.add_argument("--iter", type=int, required=True)
    c.add_argument("--keep-worktree", action="store_true")
    c.add_argument(
        "--force", action="store_true", help="remove dirty worktree without preserved diff"
    )
    c.set_defaults(func=cmd_close)

    args = parser.parse_args()
    try:
        args.func(args)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
