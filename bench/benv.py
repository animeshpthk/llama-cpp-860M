"""Machine-local paths for the harness: `.env` at the repo root, gitignored.

Why: where the model, corpus, container and worktrees live is a property of the
machine, not of the benchmark. Hardcoding them in every script made a path move a
grep-and-edit chore, and a wrong path failed halfway through a 10-minute run.

Format: `KEY=VALUE` lines, `#` comments, optional `export ` prefix, optional
matching single/double quotes, no interpolation and no multiline values. An
already-exported environment variable wins over the file, so a one-off
`BENCH_MODEL=... uv run bench/run.py ...` works without editing anything.

Copy `.env.example` to `.env` once per machine; `.env` is gitignored.

Usage:

    import benv

    model = benv.get_path("BENCH_MODEL", "/fallback/model.gguf")
    tag = benv.get("BENCH_CONTAINER", "steambox")

Not for: secrets, or anything a run must record in `summary.tsv` (record the
resolved value instead).
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ENV_FILE = Path(os.environ.get("BENCH_ENV", REPO / ".env"))

_cache: dict[str, str] | None = None


def parse(text: str) -> dict[str, str]:
    """KEY=VALUE lines -> dict. Tolerant of comments, `export`, and quotes."""
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].rstrip()
        if key:
            out[key] = value
    return out


def load() -> dict[str, str]:
    """Read `.env` once and seed os.environ (without overriding real exports)."""
    global _cache
    if _cache is None:
        _cache = parse(ENV_FILE.read_text()) if ENV_FILE.is_file() else {}
        for key, value in _cache.items():
            os.environ.setdefault(key, value)
    return _cache


def get(key: str, default: str | None = None) -> str | None:
    load()
    return os.environ.get(key, default)


def get_path(key: str, default: str | os.PathLike[str] | None = None) -> Path:
    """Same as get() but as an expanded Path; raises if unset with no default."""
    value = get(key)
    if value is None:
        if default is None:
            raise KeyError(f"{key} is not set (see .env.example)")
        return Path(default).expanduser()
    return Path(value).expanduser()
