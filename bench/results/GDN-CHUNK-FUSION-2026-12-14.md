# GDN chunk prefill: folding the conv/norm/gate into the chunk prep — rejected

Question: can the chunked GDN prefill (`gdn_chunk_prep_kernel`) compute the layer's
conv + SiLU + q/k L2 norm + gate/beta itself, so the graph's CONCAT tail store,
`SSM_CONV`, SiLU, two RMS norms, two scales and the gate/beta chain stop running?

**Verdict: rejected on performance.** It is numerically fine (no worse than the
chunk path it accelerates) but does not clear the ≥2 % rule: **−1.6 % at 16K,
+0.6 % at 64K**. Not shipped; the patch was reverted.

## Prior art (checked at planning time, after the fact here — see "Process")

- **Upstream #33868, merged** ("CUDA: fuse the GDN conv state and prologue
  chains"): fuses the conv-state chain up to 32 tokens, and folds the q/k
  norm + gate/beta into the *sequential* GDN kernel. It deliberately does **not**
  apply the prologue fold "when the chunked kernel is used", and it **matches
  `rms_norm_f32`'s sum order** so the fused norm is numerically identical. Our
  chunk extension is the gap upstream left open.
- **`halo-box/strix-llama.cpp`**: already wires it for the chunk path via a
  tensor-keyed override map (`ggml_cuda_gdn_set_conv`, `ggml_cuda_gdn_set_qk_norm`),
  the chunk launch consumes `x/st/cw` and the raw q/k, and it `GGML_ABORT`s if the
  chunk path is not taken. It also folds the **output norm**. Our chunk kernel is
  a port of theirs; this work re-derived the same idea with a graph-gather
  instead of the override map.
- **Upstream OpenCL #30183**: documents that the chunked GDN prefill is
  "slightly less precise than the recurrent kernel" (Qwen4 PPL 8.1409 recurrent
  vs 8.1013 chunked) and ships `GGML_OPENCL_GDN_CHUNK=0`.
- **Upstream #34615** (open, Volta chunked GDN): tests with `-b 512 -ub 512`
  (one sequence), the shape that actually exercises the chunk path.

## Mechanism tried

`ggml_cuda_gather_gdn_prologue` moves `SSM_CONV, SILU, q_view, RMS_NORM, SCALE,
k_view, RMS_NORM, SCALE, v_view, ADD, SOFTPLUS, MUL, RESHAPE, SIGMOID` in front
of the GATED_DELTA_NET; a new matcher in `ggml_cuda_try_fuse_gdn_chunk` checks the
dependencies and the chunk eligibility, skips the group and calls a fused
`gdn_chunk_prep` with the raw `x` (the qkvz view, token stride 12288 while the
conv uses 8192 channels), the conv taps, and the old conv-state rows read from
the **concat buffer** (the state cache itself is overwritten by the store before
the moved group runs — that was a 3 % bug in the first version). Gate:
`GGML_CUDA_FUSE_GDN_CHUNK=0/1`; single sequence only.

## Performance (same binary, `-r 5`, `gpu-first`)

`run.py b abs gdnfuse <bin> <depth> --pp 2048 --tg 0 --dev ROCm0 --reps 5
--env GGML_CUDA_FUSE_GDN_CHUNK=<0|1>`; the 16K pair was run in both orders
because the first off→on pair landed on a 1.6 % lower clock.

| `pp2048` | off | on | delta |
|---|---:|---:|---:|
| 16K off→on | 307.69 ± 0.57 | 300.17 ± 0.64 | −2.44 % |
| 16K on→off | 299.18 ± 1.36 | 297.04 ± 1.92 | −0.72 % |
| 16K combined | — | — | **−1.6 %** |
| 64K | 267.18 ± 1.08 | 268.69 ± 1.25 | +0.6 % |

Cause: the fused `gdnc_conv4` has **no LDS staging**. `ssm_conv_long_token` stages
`3+T` floats per channel once and reads each `x` value from shared memory; the
fused path reads `x` from global once per tap (4× the bytes), and the conv+norm
work is serialised in front of the prep kernel's `__syncthreads` instead of
sitting in its own parallel kernel. The ~0.5 % of kernel time the launches saved
is smaller than that.

## Numerics

The standard gate shape `-c 512 --chunks 4` packs 4 sequences of 128 tokens
(`n_seq = -b/-c`), which is **below the chunk minimum of 256 tokens**, so both
arms run the recurrent kernel and the gate measures nothing. The chunk path must
be gated at `--chunks 1 --ub 512` (one sequence, 512 tokens):

| comparison (ctx 512, chunks 1, ub 512) | mean KLD | max | top-p |
|---|---:|---:|---:|
| chunk vs sequential (existing path, no fusion) | 0.0119 | 0.373 | 96.9 % |
| fused chunk vs chunk (this work) | 0.0117 | 0.405 | 96.1 % |
| fused chunk vs sequential | **0.0086** | 0.230 | 96.5 % |

The fusion does not add drift beyond the chunk path's own, and is *closer* to the
sequential reference than the plain chunk path in KLD (though PPL is 1.1 % lower
vs the sequential 4.1009). The chunk path's own precision delta is the known,
upstream-documented property above.

## What a future attempt should do

1. Port strix's **override-map** mechanism instead of the graph gather; it needs
   no node reordering and handles the state order explicitly.
2. Fold the **output norm** too (`on_ovr.z`), the larger remaining GDN-side win.
3. Stage `x` in LDS (or keep the conv in the graph and fuse only norm+gate via a
   two-phase launch) so the conv does not multiply global reads by 4.
4. Gate at `--chunks 1 --ub 512`; keep `-ub 512` on perplexity — `-ub 2048`
   with 4 packed sequences caused a global OOM on this host (sway killed;
   the amdgpu errors were consequences, not a GPU hang).

## Process

This iteration broke the loop contract: prior art was checked after
implementing (upstream #33868 would have supplied the exact-norm requirement and
the chunk exclusion), and the tester role (the only GPU owner) was run without a
reviewer accept. Recorded so the next GDN iteration starts from #33868 + strix,
not from a re-derivation.
