#!/usr/bin/env python3
"""Extend #30738's fused dequant+transpose to every other KV-capable quant.

#30738 added the DEQUANT_TRANSPOSE path to dequant_q4_0.comp so that a q4_0 KV
cache can be dequantised into a per-head-contiguous F16 scratch and then fed to
the same F16 FA kernels as q8_0. Before that, q4_0 hit the slow direct-quant FA
path (135 t/s vs 239 t/s at 64K).

The host-side gate is already type-generic: `use_dequant_kv` only asks
`k_quant && v_quant` and then requires `pipeline_dequant_transpose[type]` to
exist. So a type is "slow" only because no transposed pipeline is registered for
it. The remaining KV-capable types (common/arg.cpp whitelist) all use the same
32-element block and the same i/il/ir workgroup mapping as q4_0:

    q4_1  20 B/32   q5_0  22 B/32   q5_1  20 B/32   iq4_nl  18 B/32

So each one needs: the transposed base-index block (instead of
`1024*i + 32*ir`), the binding-2 row-list source, and registration.

K-quants are intentionally absent: they are not valid KV types at all
(`kv_cache_types` in common/arg.cpp), and a 256-element superblock would need
per-element index mapping when it straddles a head boundary.

Usage:
    apply_kv_transpose.py <tree-root> [--diff out.diff]

The value math is never touched; only where a dequantised element lands.
"""

import argparse
import pathlib
import subprocess
import sys

SHADERS = [
    "dequant_q4_1.comp",
    "dequant_q5_0.comp",
    "dequant_q5_1.comp",
    "dequant_iq4_nl.comp",
]

BINDING_ANCHOR = "layout (binding = 1) writeonly buffer D {D_TYPE data_b[];};"

BINDING_ADD = BINDING_ANCHOR + """
#ifdef DEQUANT_TRANSPOSE
layout (binding = 2) readonly buffer R {int data_rows[];};
#endif"""

# Written for 32-element blocks that never straddle an HS boundary (HS % 32 == 0).
# q4_0's version writes 8+8 halves; all four of these do too, so the zero-fill
# and the offsets are identical.
INDEX_BLOCK = """    const uint q_idx = 8*il;

    uint a_idx = ib;
#ifdef DEQUANT_TRANSPOSE
    // read [HS, NH, KV, NS], write [HS, KV, NH, NS]
    const uint HS = p.M, NH = p.K, KVn = p.stride_a;
    const uint e0 = ib * 32;
    const uint blk_base = (e0 % HS)
                        + ((e0 / (HS * NH)) % KVn) * HS
                        + ((e0 / HS) % NH) * (HS * KVn)
                        + (e0 / (HS * NH * KVn)) * (HS * KVn * NH);
#else
    const uint blk_base = 1024*i + 32*ir;
#endif
    const uint b_idx = blk_base + q_idx;
#ifdef DEQUANT_TRANSPOSE
    // A nonzero stride_b is the size of the shared cache for row-list gathers.
    if (p.stride_b != 0) {
        const uint blocks_per_row = HS * NH / 32;
        const uint row = uint(data_rows[ib / blocks_per_row]);
        if (row >= p.stride_b) {
            [[unroll]] for (uint l = 0; l < 8; ++l) {
                data_b[b_idx + l +  0] = D_TYPE(0.0);
                data_b[b_idx + l + 16] = D_TYPE(0.0);
            }
            return;
        }
        a_idx = row * blocks_per_row + ib % blocks_per_row;
    }
#endif
"""


def patch_shader(path: pathlib.Path) -> bool:
    src = path.read_text()
    if "DEQUANT_TRANSPOSE" in src:
        print(f"  {path.name}: already transposed, skip")
        return False

    if BINDING_ANCHOR not in src:
        raise SystemExit(f"{path.name}: no binding anchor")
    src = src.replace(BINDING_ANCHOR, BINDING_ADD, 1)

    # Drop both orderings of the old lines, then insert the new block where the
    # old b_idx was. q_idx is re-declared inside the block.
    lines = src.splitlines(keepends=True)
    out, placed = [], False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("const uint b_idx = 1024*i") or \
           stripped == "const uint q_idx = 8*il;" or \
           stripped == "const uint b_idx = 1024*i + 32*ir + q_idx;":
            if not placed:
                out.append(INDEX_BLOCK)
                placed = True
            continue
        out.append(line)
    if not placed:
        raise SystemExit(f"{path.name}: b_idx line not found")

    src = "".join(out)
    # Every remaining access must go through the (possibly row-list remapped) block.
    src = src.replace("data_a[ib].", "data_a[a_idx].")
    path.write_text(src)
    print(f"  {path.name}: transposed")
    return True


def patch_gen(root: pathlib.Path) -> bool:
    p = root / "ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp"
    src = p.read_text()
    old = 'if (tname == "q8_0" || tname == "q4_0") {'
    new = ('if (tname == "q8_0" || tname == "q4_0" || tname == "q4_1" ||\n'
           '            tname == "q5_0" || tname == "q5_1" || tname == "iq4_nl") {')
    if new in src:
        print("  shaders-gen: already extended, skip")
        return False
    if old not in src:
        raise SystemExit("shaders-gen: condition not found")
    p.write_text(src.replace(old, new, 1))
    print("  shaders-gen: extended")
    return True


def patch_host(root: pathlib.Path) -> bool:
    p = root / "ggml/src/ggml-vulkan/ggml-vulkan.cpp"
    src = p.read_text()
    anchor = ('    ggml_vk_create_pipeline(device, device->pipeline_dequant_transpose[GGML_TYPE_Q4_0], '
              '"dequant_q4_0_transpose", dequant_q4_0_transpose_len, dequant_q4_0_transpose_data, '
              '"main", 3, 5 * sizeof(uint32_t), {256 * 16, 1, 1}, {}, 1);\n')
    if "dequant_iq4_nl_transpose" in src:
        print("  ggml-vulkan: already extended, skip")
        return False
    if anchor not in src:
        raise SystemExit("ggml-vulkan: Q4_0 transpose pipeline line not found")
    add = ""
    for t, name in (("Q4_1", "q4_1"), ("Q5_0", "q5_0"), ("Q5_1", "q5_1"), ("IQ4_NL", "iq4_nl")):
        add += ('    ggml_vk_create_pipeline(device, device->pipeline_dequant_transpose[GGML_TYPE_%s], '
                '"dequant_%s_transpose", dequant_%s_transpose_len, dequant_%s_transpose_data, '
                '"main", 3, 5 * sizeof(uint32_t), {256 * 16, 1, 1}, {}, 1);\n') % (t, name, name, name)
    p.write_text(src.replace(anchor, anchor + add, 1))
    print("  ggml-vulkan: 4 pipelines registered")
    return True


def patch_tests(root: pathlib.Path) -> bool:
    p = root / "tests/test-backend-ops.cpp"
    src = p.read_text()
    if "GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL" in src:
        print("  tests: already extended, skip")
        return False

    rows_anchor = ('            test_cases.emplace_back(new test_flash_attn_ext_kv_rows( 64, 4, 2, 3000, 768,  nb, n_slices, GGML_TYPE_Q4_0));\n')
    ext_anchor = ('    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, {0, 2, 1, 3}, false));\n')
    if rows_anchor not in src or ext_anchor not in src:
        raise SystemExit("tests: q4_0 anchors not found (expected #30738 applied)")

    rows_add, ext_add = "", ""
    for t in ("Q4_1", "Q5_0", "Q5_1", "IQ4_NL"):
        rows_add += ('            test_cases.emplace_back(new test_flash_attn_ext_kv_rows( 64, 4, 2, 3000, 768,  nb, n_slices, GGML_TYPE_%s));\n' % t)
        ext_add += ('    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {1, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_%s, GGML_TYPE_%s, {0, 2, 1, 3}, false));\n' % (t, t))
        ext_add += ('    test_cases.emplace_back(new test_flash_attn_ext(64, 64, 4, {4, 1}, 512, 75, true, false, 0, 0, GGML_PREC_F32, GGML_TYPE_%s, GGML_TYPE_%s, {0, 2, 1, 3}, false));\n' % (t, t))
    src = src.replace(rows_anchor, rows_anchor + rows_add, 1)
    src = src.replace(ext_anchor, ext_anchor + ext_add, 1)
    p.write_text(src)
    print("  tests: 12 FA cases added (kv_rows + 2 batch per type)")
    return True


def emit_diff(root: pathlib.Path, out: pathlib.Path) -> None:
    files = [f"ggml/src/ggml-vulkan/vulkan-shaders/{s}" for s in SHADERS] + [
        "ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp",
        "ggml/src/ggml-vulkan/ggml-vulkan.cpp",
        "tests/test-backend-ops.cpp",
    ]
    chunks = []
    for rel in files:
        a = subprocess.run(["git", "-C", str(root), "show", f"HEAD:{rel}"],
                           capture_output=True, text=True)
        if a.returncode != 0:
            print(f"  {rel}: not in HEAD, cannot diff", file=sys.stderr)
            continue
        d = subprocess.run(["diff", "-u", "--label", f"a/{rel}", "--label", f"b/{rel}",
                            "-", str(root / rel)],
                           input=a.stdout, capture_output=True, text=True)
        if d.stdout:
            chunks.append(f"diff --git a/{rel} b/{rel}\n" + d.stdout)
    out.write_text("".join(chunks))
    print(f"  diff: {out} ({sum(c.count(chr(10)) for c in chunks)} lines)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=pathlib.Path)
    ap.add_argument("--diff", type=pathlib.Path, default=None)
    a = ap.parse_args()
    root = a.root.resolve()
    if not (root / "ggml/src/ggml-vulkan").is_dir():
        return print(f"not a llama.cpp tree: {root}") or 2
    print(f"=== kv transpose -> {root}")
    for s in SHADERS:
        patch_shader(root / "ggml/src/ggml-vulkan/vulkan-shaders" / s)
    patch_gen(root)
    patch_host(root)
    patch_tests(root)
    if a.diff:
        emit_diff(root, a.diff)
    return 0


if __name__ == "__main__":
    sys.exit(main())
