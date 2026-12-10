#!/usr/bin/env python3
"""Make `--fit` fail loudly instead of silently collapsing to the minimum ctx.

Background. #34080 subtracts every host-side byte from the device budget:

    dmds_full[0].free -= dmds_full.back().mb.total();     // fit.cpp, IGPU only

On RADV/UMA that figure is dominated by `CPU_Mapped` -- the file-backed mmap of
the engram PLE shard (page cache, ~20.7 GiB), plus `Vulkan_Host` allocations that
are *already* counted in the Vulkan heap usage. So "free" becomes 1240 MiB,
`sum_used_target` becomes 216 MiB (or negative), and the minimum-context
footprint (18.9 GiB) cannot fit. The code then sets n_ctx to `--fit-ctx` (4096)
and **reports success**; only `LOG_TRC` says otherwise, so with default
verbosity the failure is invisible.

Two independent defects:
  1. the estimate (host buffers are the wrong pool / double counted)
  2. the fallback (clamp to minimum context is silently treated as success)

This patch fixes (2) only, deliberately: it is small, unconditionally correct,
and turns a 40x context loss into an error message. (1) is a policy question --
whether a Vulkan heap budget may be adjusted with OS memory figures -- and
belongs in the PR discussion, not in a silent local patch.

Usage: apply_fit_fix.py <tree>   (idempotent)
"""

import argparse
import pathlib
import sys

OLD = """                    } else {
                        const int64_t memory_reduction = sum_projected_used - sum_projected_used_min_ctx;
                        LOG_TRC("%s: context size reduced from %" PRIu32 " to %" PRIu32 " -> need %" PRId64 " MiB less memory in total\\n",
                            __func__, n_ctx_max, cparams->n_ctx, memory_reduction/MiB);
                    }
"""

NEW = """                    } else {
                        // The target cannot be met even at the minimum context. Clamping
                        // n_ctx to the minimum and returning success hides a large
                        // reduction (observed: 163584 -> 4096); report it as a failure.
                        const int64_t deficit = sum_projected_used_min_ctx - sum_used_target;
                        LOG_ERR("%s: minimum context %" PRIu32 " already exceeds the free-memory target by %" PRId64 " MiB\\n",
                            __func__, n_ctx_min_total, deficit/MiB);
                        throw common_params_fit_exception("cannot meet the free-memory target even at the minimum context size, abort");
                    }
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tree", type=pathlib.Path)
    a = ap.parse_args()
    p = a.tree / "common" / "fit.cpp"
    if not p.exists():
        print(f"not a llama.cpp tree: {a.tree}", file=sys.stderr)
        return 2
    s = p.read_text()
    if "cannot meet the free-memory target even at the minimum context" in s:
        print("fit-fix: already applied")
        return 0
    if OLD not in s:
        print("fit-fix: anchor not found (tree already patched differently?)", file=sys.stderr)
        return 1
    p.write_text(s.replace(OLD, NEW, 1))
    print("fit-fix: silent clamp -> hard error")
    return 0


if __name__ == "__main__":
    sys.exit(main())
