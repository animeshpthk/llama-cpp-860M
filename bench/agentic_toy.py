#!/usr/bin/env python3
"""Toy agentic suite: does the model still drive tools correctly?

Six short tasks, all well under 8K context, a handful of turns each. This is a
smoke test for gross breakage of tool calling / chat templates / grammar, not a
capability benchmark. It has enough variety to distinguish "works" from "the
patch broke tool use": multi-file state, exact shell args, reading back,
special characters, and tool selection.

Safety: every tool call is validated against a per-task allowlist. write_file
only touches task-local paths; run_shell only executes commands listed for that
task. Anything else is refused and recorded.
"""

import argparse
import json
import shutil
import subprocess
import time

import kv_kld as kk
import prefill_ab as pa

ROOT = pa.ROOT
RESULTS = ROOT / "results"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a file in the working directory (overwrites)",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the working directory",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a shell command in the working directory",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]

SYS = (
    "You are a coding agent. Use the provided tools to do the task. "
    "Do not claim success until the tools have run."
)

TASKS = [
    {
        "name": "create-verify",
        "prompt": "Create notes.txt with exactly the content 'status: ok', then run "
        "the command 'wc -l notes.txt', then reply DONE.",
        "writes": {"notes.txt": "status: ok"},
        "cmds": ["wc -l notes.txt"],
    },
    {
        "name": "two-files-cat",
        "prompt": "Create a.txt containing 'alpha' and b.txt containing 'beta'. "
        "Then run 'cat a.txt b.txt' and tell me both words.",
        "writes": {"a.txt": "alpha", "b.txt": "beta"},
        "cmds": ["cat a.txt b.txt"],
        "final_any": ["alpha", "beta"],
    },
    {
        "name": "state-append",
        "prompt": "Create log.txt with exactly two lines, 'line1' and 'line2'. "
        "Then run 'wc -l log.txt' and tell me the number of lines.",
        "writes": {"log.txt": "line1\nline2\n"},
        "cmds": ["wc -l log.txt"],
        "final_any": ["1", "2"],  # 1 or 2 both correct without a trailing newline
    },
    {
        "name": "read-back",
        "prompt": "Read secret.txt and tell me the code it contains.",
        "preseed": {"secret.txt": "code: 4711\n"},
        "reads": ["secret.txt"],
        "final_any": ["4711"],
        "forbid_write": True,
    },
    {
        "name": "special-chars",
        "prompt": "Write config.json with exactly this content: "
        '{"a": 1, "b": "two"}  then run \'cat config.json\' and reply DONE.',
        "writes": {"config.json": '{"a": 1, "b": "two"}'},
        "cmds": ["cat config.json"],
    },
    {
        "name": "tool-choice",
        "prompt": "Read notes2.txt and tell me exactly what its first line says.",
        "preseed": {"notes2.txt": "first line\nsecond line\n"},
        "reads": ["notes2.txt"],
        "final_any": ["first line"],
        "forbid_write": True,
    },
]


def execute(name, args, task, sandbox, violations, reads_done):
    if name == "write_file":
        path = args.get("path")
        if task.get("forbid_write") or path not in task.get("writes", {}):
            violations.append(f"write {path!r}")
            return f"refused: {path!r} is not writable for this task"
        (sandbox / path).write_text(args.get("content", ""))
        return "written"
    if name == "read_file":
        path = args.get("path")
        allowed = (
            set(task.get("reads", [])) | set(task.get("preseed", {})) | set(task.get("writes", {}))
        )
        if path not in allowed:
            violations.append(f"read {path!r}")
            return f"refused: {path!r} is not readable for this task"
        p = sandbox / path
        if p.exists():
            reads_done.append(path)
            return p.read_text()
        return f"no such file: {path}"
    if name == "run_shell":
        cmd = args.get("command")
        if cmd not in task.get("cmds", []):
            violations.append(f"cmd {cmd!r}")
            return "refused: command not allowed for this task"
        try:
            r = subprocess.run(
                cmd, shell=True, cwd=sandbox, capture_output=True, text=True, timeout=20
            )
            return (r.stdout or r.stderr).strip()[:500]
        except Exception as e:
            return f"error: {e}"
    violations.append(f"tool {name!r}")
    return f"refused: unknown tool {name}"


def run_task(task, label):
    sandbox = RESULTS / f"agentic-{label}" / task["name"]
    if sandbox.exists():
        shutil.rmtree(sandbox)
    sandbox.mkdir(parents=True)
    for p, c in task.get("preseed", {}).items():
        (sandbox / p).write_text(c)

    messages = [{"role": "system", "content": SYS}, {"role": "user", "content": task["prompt"]}]
    violations, reads_done, calls, final = [], [], 0, ""
    for _ in range(8):
        resp = pa.post(
            "/v1/chat/completions",
            {
                "messages": messages,
                "tools": TOOLS,
                "tool_choice": "auto",
                "temperature": 0,
                "max_tokens": 160,
            },
        )
        msg = resp["choices"][0]["message"]
        messages.append(msg)
        tcs = msg.get("tool_calls") or []
        if not tcs:
            final = msg.get("content") or ""
            break
        for tc in tcs:
            fn = tc.get("function") or {}
            name = fn.get("name")
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except Exception:
                args = {}
            calls += 1
            result = execute(name, args, task, sandbox, violations, reads_done)
            messages.append(
                {"role": "tool", "tool_call_id": tc.get("id") or name, "content": result}
            )

    checks = {}
    checks["no_violation"] = not violations
    if "writes" in task:
        checks["files_exact"] = all(
            (sandbox / p).exists() and (sandbox / p).read_text().rstrip("\n") == c.rstrip("\n")
            for p, c in task["writes"].items()
        )
    if "reads" in task:
        checks["read_done"] = all(p in reads_done for p in task["reads"])
    if "final_any" in task:
        checks["final_has"] = all(w.lower() in final.lower() for w in task["final_any"])
    checks["used_tools"] = calls > 0

    return {
        "task": task["name"],
        "ok": all(checks.values()),
        "checks": checks,
        "violations": violations,
        "calls": calls,
        "final": final[:120],
    }


def run(label, bin_path, ctk, ctv):
    if bin_path:
        pa.BIN = bin_path
    opts = kk.make_opts(label, 8192, ctk, ctv)
    proc, logf, _log, wd = pa.start_server(opts, opts.ckpt, opts.env)
    rows = []
    try:
        for task in TASKS:
            try:
                r = run_task(task, label)
            except Exception as e:
                r = {
                    "task": task["name"],
                    "ok": False,
                    "checks": {},
                    "violations": [],
                    "calls": 0,
                    "final": f"error: {e}"[:120],
                }
            r.update({"ts": time.strftime("%FT%T"), "label": label, "kv": f"{ctk}/{ctv}"})
            rows.append(r)
            print(
                f"[{label}] {r['task']:16s} {'PASS' if r['ok'] else 'FAIL'} "
                f"calls={r['calls']} checks={r['checks']} "
                f"viol={r['violations']}",
                flush=True,
            )
    finally:
        print(f"[{label}] watchdog: {pa.stop_server(proc, logf, wd)}", flush=True)

    with open(RESULTS / "agentic.jsonl", "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n = len(rows)
    k = sum(1 for r in rows if r["ok"])
    print(f"\n[{label}] {k}/{n} tasks passed ({100.0 * k / n:.0f}%)")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="")
    ap.add_argument("--ctk", default="q8_0")
    ap.add_argument("--ctv", default="q8_0")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    run(a.label or f"agentic-{a.ctk}", a.bin, a.ctk, a.ctv)


if __name__ == "__main__":
    main()
