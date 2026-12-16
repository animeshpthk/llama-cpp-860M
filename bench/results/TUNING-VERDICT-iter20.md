# TUNING-VERDICT — iter20

Reviewer verdict on `iter20-fa-mask-bounds` commit `f9e1236d3` (base
`89504443d`): **accept** for GPU measurement. **Final outcome: owner rejected
after phase 1 (below 2 % d0 bar); branch/worktree deleted.**

## Conformance verified

- Scan kernel emits exact leading/trailing 256-block bounds; all-masked tile
  returns both bounds `0`; gate-off preserves trailing-only scan and existing
  path; threshold is `Q->ne[1] >= (gate ? 512 : 1024) || Q->ne[3] > 1 || kv_rows`.
- Tile, MMA (non-rotate only; original `kbc` progress and
  `needs_fixup`/`is_fixup` flags preserved; masked-dummy block handles empty
  ranges; rotation untouched), and vec leading skips are exact; sparse
  `KV_max_ptr` list semantics unchanged.
- New tests cover plan patterns; head-512 odd-`n_kv` omission is justified
  because ROCm dispatch rejects head 512 with non-multiple-of-256 KV.
  Commit message has no upstream `#<n>`.

## Should-fix (closed in follow-up commit `0b3736cf2`; 4583/4583 both gates)

1. Add a vec-kernel case with `KV_min > 0` (leading masked blocks).
2. Add a stream-K trailing-empty dummy-block case (`nb=513`, causal, head 256,
   GQA 2), plus a comment/assert for the MMA helper's paired `KV_max`.
3. Add `static_assert(FATTN_KQ_STRIDE % nbatch_fa == 0)` for tile/MMA configs.

## Residual risks carried into tester

- Gate-off codegen: new runtime `KV_min` parameter/compare remains in decode
  loops; verify gate-off VGPR/scratch and `tg128` no-regression at all depths;
  fallback is template specialization.
- Tester must re-run and persist the full `FLASH_ATTN_EXT --test` logs for both
  gate arms plus the plan's KLD/PPL, paired speed, `-ub` 256–4096 sweep, and
  trace removed-work evidence.
