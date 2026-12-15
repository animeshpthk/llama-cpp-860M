# TUNING-IMPLEMENT iter19 — RDNA3.5 prefill sparse-tile ratio

Status: implemented (2026-12-16); build only, no GPU runs (tester owns GPU).

## Change

- File: `ggml/src/ggml-cuda/fattn.cu` only (+12/-1).
- In `ggml_cuda_flash_attn_ext_tile_shall_use_sparse`, RDNA2/3 branch (after
  the existing `2*n_kv_max > n_kv` early return):
  - New process-static env read `GGML_CUDA_FA_TILE_PREFILL_RATIO` (same
    pattern as `GGML_CUDA_FA_TILE_DECODE`).
  - `prefill_rdna35 = GGML_CUDA_CC_IS_RDNA3_5(cc) && Q->ne[1] > 8`.
  - `ratio = prefill_rdna35 ? (env >= 2 ? env : 9) : 4`;
    return `ratio*n_kv_max > n_kv ? n_gather <= 4*n_kv : true`.
  - `env=4` reproduces the old `4*n_kv_max > n_kv` predicate exactly;
    `env=1000` forces dense on RDNA3.5 prefill. Decode (`Q->ne[1] <= 8`),
    non-RDNA3.5 archs, CDNA/RDNA4/GCN branches and all kernel code are
    byte-for-byte unchanged.

## Worktree / commit

- Worktree: `/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual`
  (deviation from plan's fresh `llama-iter19`: reused existing built worktree).
- Branch: `iter19-fa-sparse-prefill`, created from `fca76e14b`
  (`tools/kld-stream`, tool-only streaming perplexity commit preserved as a
  separate ancestor; `tools/perplexity/perplexity.cpp` untouched).
- Commit: `2c940ef80886f3a44222cfa97dc249753ac7dc73`
  ("fattn: raise RDNA3.5 prefill sparse-tile ratio to 9 via env").
- Base `89504443d` (`iter16-a1b`) remains ancestor; worktree clean, not pushed.

## Build

Container `steambox`, existing `build/` directory:

```bash
distrobox enter steambox -- bash -lc 'cd /var/home/fine/llama-swap/bench/direct/src/llama-fork-dual && ninja -C build llama-bench llama-perplexity test-backend-ops llama-server'
```

- rc: 0 (rebuilt `fattn.cu` into `libggml-hip.so.1.2.0` and relinked targets;
  only the pre-existing external-project CMP0225 CMake warning and ccache
  notice).

Binaries (all under `/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual/build/bin`):

- `libggml-hip.so.1.2.0` 2026-12-16 03:35:48.725 +0530
- `llama-bench` 2026-12-16 03:35:49.814 +0530
- `llama-perplexity` 2026-12-16 03:35:49.790 +0530
- `test-backend-ops` 2026-12-16 03:35:49.357 +0530
- `llama-server` 2026-12-16 03:35:50.005 +0530

## Deviations / risks for reviewer

- Reused `llama-fork-dual` instead of a new worktree to keep the existing
  build directory; branch `iter19-fa-sparse-prefill` is clean and leaves
  `tools/kld-stream` untouched.
- No GPU correctness/benchmark/KLD runs performed (tester owns GPU); ops and
  measurement matrix still pending per plan.
- Plan test commands reference `$BENCH_SRC/llama-iter19/build/bin`; the actual
  binaries for this iteration are in
  `/var/home/fine/llama-swap/bench/direct/src/llama-fork-dual/build/bin`.
