#!/usr/bin/env python3
"""Force subgroup 32 on the FA coopmat1 pipeline (gfx1152 / 4-WGP UMA).

Why: RADV reports subgroup size 64 on this part, and the FA pipeline is created
with `device->subgroup_size`. MMQ already runs wave32 (`subgroup_min_size<=32 ->
32`), so the two hot kernels disagree: FA pays for ACO splitting each 16x16x16
WMMA across two waves.

Env-gated (`GGML_VK_FA_SG32=1`) because the pipeline is built at device init:
one binary gives both arms, so the A/B needs no rebuild and no cross-build noise.

Usage: apply_fa_sg32.py <tree>
"""
import argparse
import pathlib
import sys

OLD = """    result.subgroup_size = device->subgroup_size;
    result.workgroup_size = num_subgroups * result.subgroup_size;
"""

NEW = """    // gfx1152 is wave32-native and MMQ already runs wave32, but RADV reports
    // subgroup 64, so FA was built for wave64 and ACO splits every 16x16x16 WMMA
    // across two waves. Env-gated: the pipeline is created at device init, so one
    // binary can serve both arms.
    static const bool fa_sg32 = getenv("GGML_VK_FA_SG32") != nullptr;
    const uint32_t fa_sg = (fa_sg32 && device->subgroup_size_control && device->subgroup_min_size <= 32)
                               ? 32u : device->subgroup_size;
    result.subgroup_size = fa_sg;
    result.workgroup_size = num_subgroups * fa_sg;
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tree", type=pathlib.Path)
    a = ap.parse_args()
    p = a.tree / "ggml/src/ggml-vulkan/ggml-vulkan.cpp"
    if not p.exists():
        print(f"not a llama.cpp tree: {a.tree}", file=sys.stderr)
        return 2
    s = p.read_text()
    if "GGML_VK_FA_SG32" in s:
        print("fa-sg32: already applied")
        return 0
    if OLD not in s:
        print("fa-sg32: anchor not found", file=sys.stderr)
        return 1
    p.write_text(s.replace(OLD, NEW, 1))
    print("fa-sg32: applied")
    return 0


if __name__ == "__main__":
    sys.exit(main())