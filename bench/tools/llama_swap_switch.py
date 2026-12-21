#!/usr/bin/env -S uv run --quiet
"""Measure llama-swap unload/load switch latency through the live router.

Sends one tiny OpenAI chat-completions request per model in a sequence and
reports the client wall time for each. The first request after `--unload`
measures a cold load; each later request to a different model measures a full
switch (old-model unload + new-model load + tiny prompt/decode). Requests to
the same model back-to-back are not a switch.

Use this when changing llama-swap/wrapper shutdown or timeout settings; it is
not a throughput benchmark (decode is capped to one token). Run only while no
other GPU job is active.

Example:
    uv run bench/tools/llama_swap_switch.py \
        --sequence MuseChat,GemmaChat,MuseChat,GemmaChat \
        --json-out /tmp/opencode/switch.json
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def request_json(url: str, payload: dict | None = None, timeout: float = 900.0) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument(
        "--sequence",
        default="MuseChat,GemmaChat,MuseChat,GemmaChat",
        help="comma-separated model ids to request in order",
    )
    ap.add_argument("--prompt", default="Reply with OK.")
    ap.add_argument("--max-tokens", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument(
        "--no-unload",
        action="store_true",
        help="skip the initial unload of all models",
    )
    ap.add_argument("--json-out", help="write raw rows to this path")
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    if not args.no_unload:
        request_json(f"{base}/api/models/unload", {}, timeout=30)

    rows = []
    prev = None
    for idx, model in enumerate([m.strip() for m in args.sequence.split(",") if m.strip()]):
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": args.prompt}],
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "stream": False,
        }
        t0 = time.perf_counter()
        try:
            resp = request_json(f"{base}/v1/chat/completions", payload, timeout=args.timeout)
            wall = time.perf_counter() - t0
            usage = resp.get("usage") or {}
            row = {
                "step": idx + 1,
                "model": model,
                "transition": "load" if prev is None else ("same" if prev == model else "switch"),
                "from": prev,
                "wall_s": round(wall, 3),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "ok": True,
            }
            text = (resp.get("choices") or [{}])[0].get("message", {}).get("content", "")
            if text:
                row["reply_preview"] = text[:60]
        except Exception as exc:
            wall = time.perf_counter() - t0
            row = {
                "step": idx + 1,
                "model": model,
                "transition": "load" if prev is None else ("same" if prev == model else "switch"),
                "from": prev,
                "wall_s": round(wall, 3),
                "ok": False,
                "error": str(exc),
            }
        rows.append(row)
        print(
            f"{row['step']}\t{row['transition']}\t{row['from'] or '-'}->{model}\t"
            f"wall={row['wall_s']:.3f}s\tok={row['ok']}"
            + (f"\t{row['error']}" if not row["ok"] else ""),
            flush=True,
        )
        prev = model
        if not row["ok"]:
            break

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=2) + "\n")
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
