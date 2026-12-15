"""Collect the ROCm user-mode runtime that a HIP build needs, from inside the container.

Why: `bench/run.py bundle` produces a directory that lets a HIP build run on the
host, where /opt/rocm does not exist. This module does the part that must execute
where /opt/rocm lives, so it is plain Python instead of a bash heredoc - it can be
linted and unit-checked, and there is no shell quoting to get wrong.

It resolves the *transitive* ldd closure of the given binaries and their ggml
backends, copies every library that is not part of the host's own runtime, and
copies the rocblas kernel database for the target arch. The host keeps its glibc,
libgcc_s, Vulkan loader and libdrm (see DENY) so the bundle cannot shadow the
kernel-matched pieces.

Usage (host side, via run.py):

    bench/run.py bundle OUT [BIN_DIR] [--arch gfx1152]

or directly inside the container:

    distrobox enter steambox -- python3 bench/tools/rocm_closure.py \
        --bins /path/to/build/bin --out /path/to/dist/rocm --arch gfx1152

Output: one line of JSON on stdout (entries, copied, files, bytes, rocm). Not for
measuring anything - it only assembles the runtime.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# sonames that must come from the host: the loader/glibc family (must match the
# kernel), libgcc_s, the Vulkan loader (so the host's ICDs are used) and libdrm
# (matched to the host kernel driver).
DENY = (
    "ld-linux",
    "libc.so",
    "libm.so",
    "libmvec.so",
    "libpthread.so",
    "libdl.so",
    "librt.so",
    "libresolv.so",
    "libutil.so",
    "libgcc_s.so",
    "libvulkan.so",
    "libdrm.so",
    "libdrm_amdgpu.so",
    # the build's own libraries are resolved next to the binary (RPATH $ORIGIN);
    # copying them here makes LD_LIBRARY_PATH shadow a freshly built backend
    "libggml",
    "libllama",
    "libmtmd",
    "llama-",
    "test-backend-ops",
)
SEEDS = (
    "llama-bench",
    "llama-perplexity",
    "llama-cli",
    "llama-server",
    "libggml-hip.so",
    "libggml-vulkan.so",
)


def ldd_deps(path: str) -> list[str]:
    """Absolute paths ldd resolves for `path` (Linux only, this is a container helper)."""
    try:
        out = subprocess.run(
            ["ldd", path], capture_output=True, text=True, timeout=60, check=False
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    deps = []
    for line in out.splitlines():
        parts = line.split()
        # "libfoo.so.1 => /path/libfoo.so.1 (0x...)" ; also the bare loader line
        if len(parts) >= 3 and parts[1] == "=>" and parts[2].startswith("/"):
            deps.append(parts[2])
        elif len(parts) == 2 and parts[0].startswith("/"):
            deps.append(parts[0])
    return deps


def closure(roots: list[str]) -> list[str]:
    seen: dict[str, str] = {}
    queue = [r for r in roots if os.path.isfile(r)]
    while queue:
        cur = queue.pop()
        for dep in ldd_deps(cur):
            key = os.path.normpath(dep)
            if key in seen:
                continue
            seen[key] = dep
            queue.append(dep)
    return sorted(seen)


def wanted(path: str) -> bool:
    base = os.path.basename(path)
    return not any(base.startswith(d) for d in DENY)


def main() -> int:
    ap = argparse.ArgumentParser(description="copy the ROCm runtime closure for a HIP build")
    ap.add_argument("--bins", required=True, help="directory holding llama-bench / libggml-hip.so")
    ap.add_argument("--out", required=True, help="bundle directory to create (gets lib/)")
    ap.add_argument("--arch", default="gfx1152")
    a = ap.parse_args()

    libdir = os.path.join(a.out, "lib")
    os.makedirs(libdir, exist_ok=True)

    roots = [os.path.join(a.bins, s) for s in SEEDS]
    entries = closure(roots)
    copied = 0
    for src in entries:
        if not wanted(src):
            continue
        dst = os.path.join(libdir, os.path.basename(src))
        shutil.copyfile(src, dst)  # follows symlinks: keep the .so.N name, take the content
        shutil.copymode(src, dst)
        copied += 1

    rocblas = "/opt/rocm/lib/rocblas/library"
    db = os.path.join(libdir, "rocblas", "library")
    os.makedirs(db, exist_ok=True)
    if os.path.isdir(rocblas):
        for name in os.listdir(rocblas):
            if "gfx" in name and a.arch not in name:
                continue
            src = os.path.join(rocblas, name)
            if os.path.isfile(src):
                shutil.copyfile(src, os.path.join(db, name))

    ver_path = "/opt/rocm/.info/version"
    rocm = Path(ver_path).read_text().strip() if os.path.exists(ver_path) else "unknown"

    files = 0
    total = 0
    for dirpath, _, names in os.walk(libdir):
        for n in names:
            files += 1
            total += os.path.getsize(os.path.join(dirpath, n))
    print(
        json.dumps(
            {
                "entries": len(entries),
                "copied": copied,
                "files": files,
                "bytes": total,
                "rocm": rocm,
                "arch": a.arch,
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
