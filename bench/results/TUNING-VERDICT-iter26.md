# TUNING-VERDICT — iter26

**Verdict: accept.** Both previous revise blockers are resolved; no remaining blocking findings. Worktree untouched by this review; no GPU/build run.

## Findings

### Resolved blockers

1. **Eligible D128 GQA6 eval fixture — fixed.**
   - `tests/test-backend-ops/attention.cpp:1619-1620` now uses `kv=512, nb=32` for `f16/f16` and `q8_0/q8_0`.
   - With GQA6, `ncols2=2`, `32/ncols2=16`; `Q->ne[1]=32 > 16` satisfies `fattn.cu:550` and reaches the widest baseline branch (`fattn.cu:603-623`) so gates 1/2 select `<128,128,16,2>` / `<128,128,8,2>` and gate 3 selects the dense tile (`fattn.cu:1269-1273`). `mask=1`, `sinks=0`, `max_bias=0`, `logit_softcap=0`, `prec=f32`, default `kv_view=true` are correct.
   - Plan was updated to match: `bench/results/TUNING-PLAN-iter26.md:268,367-372` now says `kv=512,nb=32`.
   - Verified logs:
     - `iter26-fa-test-elig-g0..3`: each `2/2 passed`, `3/3 backends passed`; logs show exactly the two expected rows (`nb=32`, F16 and Q8_0) and no other.
     - `iter26-full2-g0..3`: each `4717/4717 tests passed`, `3/3 backends passed`, same two GQA6 `nb=32` rows at log lines 5677–5678; no `NO_DEVICE_CODE`/trap/fatal/FAILED matches in the run tree.
     - `iter26-inelig2-g0..3`: each `4/4 passed` (indexed bias/kv_rows/softcap/D256 unchanged).
   - Perf fixture unchanged at `attention.cpp:2202-2203` (`kv=33280, nb=512`, f16/f16 and q8_0/q8_0); still unique in `attention.cpp` and the planned `CASE_Q8` substring matches the printed `vars()` order.

2. **Static/off-path codegen comparison — resolved and credible.**
   - `/tmp/opencode/iter26-exact-cmp.py` now normalizes paths, `__hip_cuid_*`, and objdump address/comment columns, and compares all device functions, notes metadata, and symbol sets.
   - `/tmp/opencode/iter26-exact-cmp.txt`:
     - MMA `32/16/8`: target `<128,128,n,2>` F16 kernels `target_kernel_diffs=0`; 39 device functions each, metadata diff none, symbol sets equal ignoring `__hip_cuid`.
     - Tile F16: 101/101 equal, target diff 0; Tile Q8: 98/98 equal, target diff 0.
     - `fattn.cu.o`: 69/69 device functions, 16 target `flash_attn_ext_f16` kernels diff 0, metadata diff none, symbol sets equal.
     - Object set 172 == 172 with identical names.
   - Residual non-target differences are explained as build-path artifacts: `.rodata` +20 B from the 20-byte longer source-root path, `.text` +256 B alignment in MMA32/16, shifted pc-relative `s_add_u32`/`s_mov_b64` immediates in non-target stubs/`no_device_code`/`__ockl_printf_append_string_n`. The controlled path-remap experiment exists under `/tmp/opencode/iter26-reprochk` and reports `map.text == probe.text` SHA256 `f653a24a…` while `map.text != base.text`; that supports the residual diffs being build-path only, not source/codegen changes. No blocker.
   - `/tmp/opencode/iter26-static.txt` independently confirms target kernel metadata/counter equality (including `<128,128,16,2>` 13/8 spills/56 B/34 scratch, `<128,128,8,2>` 0/0/0/0, tile F16/Q8 unchanged) and `fattn.cu` 66/66 device functions.

3. **Diff matches worktree.** `/tmp/opencode/iter26.diff` matches the inspected worktree: `fattn.cu` host-only gate/eligibility/tile support functions and call sites, plus the updated `nb=32` eval fixture and unchanged perf fixture in `attention.cpp`. No production device-kernel/config/template changes.

### Non-blocking notes

- Implementer-reported new `test-backend-ops` SHA256 `53cecd3020cc97ff3c7d366aec696891f8edcfe27a52a16213554a77514931ea`; `run.py`'s `summary.tsv` `sha` column is source-commit `bin_sha` (`98ab422e0df4+dirty`), not binary SHA — record actual binary SHA alongside evidence as planned.
- `Tier 3` floor contract remains: measured re-batching floor (mean KLD ≤ 0.0114, top-p ≥ 97.5 %, PPL relative drift ≤ 1.06 % without systematic sign) for winning arms 1–3 exact re-association; binary control floor for gate0-vs-gate0 null and decode guard; approximate work reduction rejected. For arm 3, Tier 2 `q8_0/q8_0` runs the Q8 tile while production mixed `q8_0/q5_1` uses the F16 tile — record F16 control and require e2e confirmation.
- Delivery hygiene remains Tier 5: remove the two Stage-0 fixtures and iteration wording, add patch/manifest/series entry, update docs and run `check_docs.py`/`ruff`, no upstream PR numbers in commit messages. Not a Stage-0 blocker.

**Conditions before tester Stage-0:** none blocking. Tester should (as planned) verify the exact printed perf rows before timing and use the approved `run.py` interleaved matrix and floor contract.

---

## Prior review round (revise) — resolved above

The first review returned **revise** because (1) the new D128 GQA6 eval fixture used `kv=512, nb=8`, below the gate's `Q > 32/ncols2 = 16` threshold, so it did not exercise arms 1/2/3; and (2) the original `iter26-exact-cmp.py` compared raw disassembly lines and unstripped `__hip_cuid` symbols, producing unresolved `len-diff`/symbol-set mismatch despite metadata/counter equality. Both findings were fixed and verified in the re-review above; no production code defect was found in either round.
