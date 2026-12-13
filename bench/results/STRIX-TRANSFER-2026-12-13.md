# strix-llama.cpp transfer test (gfx1151 -> gfx1152), 2026-12-13

Crude whole-tree test, as the prior-art rule asks: clone `halo-box/strix-llama.cpp`,
flip the gfx1151 guards, retune the VGPR-derived constant, build for gfx1152,
run the release shapes.

## What was changed in their tree

```bash
sed -i 's/__gfx1151__/__gfx1152__/g' \
  ggml/src/ggml-cuda/{fattn-mma-f16.cuh,fattn-tile.cuh,mmb.cu,wkv.cu}
sed -i 's|std::min(768/nthreads|std::min(512/nthreads|' ggml/src/ggml-cuda/fattn-mma-f16.cuh
```

`768/nthreads` is their 6-resident-wave LDS sizing (1536 VGPRs/SIMD on gfx1151);
gfx1152 has 1024, i.e. 4 waves, so it becomes `512/nthreads` (LDS per block
21 KiB -> 32 KiB). Everything else is their tree unchanged.

## Results (Qwen4 IQ4_XS, q8_0 KV, ROCm0, `-r 3`)

| shape | strix retuned | our `igpu-20261213` | delta |
|---|---:|---:|---:|
| prefill 16K `pp2048` | 224.81 +/- 2.58 | 274.2 | **-18.0 %** |
| prefill 64K `pp2048` | 216.76 +/- 1.07 | 221.5 | -2.1 % |
| decode 16K `tg128` | **18.70 +/- 0.02** | 15.95 | **+17.2 %** |

## Reading

- **Prefill does not transfer.** Their attention path is behind #32741's sparse
  tile on our shape, and the gfx1151 spill schedules do not map to a 1024-VGPR
  SIMD. Do not adopt their tree for prefill.
- **Decode transfers, +17 %**, at a noise level far outside the 3 % floor. Their
  carried work in this area is the plausible cause: MoE decode fusion (routing,
  weighted expert reduction, shared-expert gate), grouped single-column matvecs
  sharing one activation read, the fused GDN decode chain, and the Qwen4
  fixed-grid short-row matvec. Our tree has none of it.
- Next: bisect by area. Fetch their history (the clone is shallow), list the
  commits touching `mmvq.cu`, `mmid.cu`, `gated-delta-net*` and the Qwen4 decode
  graph, and apply them one area at a time on our base. Expect the MoE/matvec
  ones to matter most: MoE is ~50 % of what is left at 64K.

## Kept for mining (2026-12-13, later)

The retuned tree is preserved instead of thrown away, because its decode work is
still the best prior art we have even though the whole-tree prefill is behind:

- branch `gfx1152-retune` (`02958fb`) in the strix clone
  (`/var/home/fine/gitclones/strix`), worktree `src/llama-strix`
- the commit is exactly the retune above (guards + `512/nthreads`), on their
  `87a536b`; the clone's own `master` is left pristine
- the clone has `commit.gpgsign` configured without an available key, so commits
  there need `git -c commit.gpgsign=false commit`
- it needs its own HIP build (`GGML_HIP=ON -DAMDGPU_TARGETS=gfx1152`) before it
  can be benched, and it is **not** part of `bench/suite.json`

Bench it once built (HIP only, so `--host` is not used; the bundle runtime works):

```bash
bench/run.py b abs strix-16k src/llama-strix/build/bin/llama-bench 16384
bench/run.py b abs strix-64k src/llama-strix/build/bin/llama-bench 65536
bench/run.py b abs strix-tg  src/llama-strix/build/bin/llama-bench 16384 --pp 0 --tg 128
```

Mining target, per the reading above: their MoE decode fusion, grouped
single-column matvecs, fused GDN decode chain and the Qwen4 fixed-grid short-row
matvec. Bisect by area on our base rather than adopting the tree.
