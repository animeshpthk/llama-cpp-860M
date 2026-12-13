# Decode falls with depth on HIP only, and it is not the sparse patch

> **Resolved 2026-12-13** in `DECODE-FA-GATE-2026-12-13.md`: the cost was the
> **dense vector** FA kernel, which q8_0 KV takes because the sparse tile is
> gated off below GQA 12 (#32741); this model is GQA 8. The decode tile is the
> right kernel — "sparse ruled out" below refers to the prefill sparse patch.
> The fix is the 7th patch: 64K decode 8.58 -> 18.32 t/s.

Question: why does `tg128` collapse on HIP (18.2 → 15.4 → 8.6 t/s at 8K → 16K →
64K) while Vulkan stays flat (21.3 → 20.9 → 19.2)? Measured with
`run.py suite cfg1214r5 --only prefill,tg`, `-r 5`, `gpu-first` profile.

## Two components, separated by the 8K control

8K is below the sparse-attention threshold, so both backends run dense attention
there. That makes it the control for the "HIP is simply slower at tg" component:

| `tg128` | 8K (dense) | 16K | 64K | 8K → 64K |
|---|---:|---:|---:|---:|
| ours HIP | 18.16 | 15.36 | 8.57 | −53 % |
| upstream HIP | 18.05 | 15.85 | 8.55 | −53 % |
| ours Vulkan | 21.28 | 20.92 | 19.18 | −10 % |
| upstream Vulkan | 21.12 | 20.43 | 19.59 | −7 % |

- **Intrinsic**: ~15 % at 8K (18.1 vs 21.2), identical in both builds.
- **Depth**: +62 ms/token from 8K to 64K on HIP, +4 ms on Vulkan.

## The sparse patch is ruled out

`#32741` (our `hip-sparse-tile-rdna.patch`) is not in the upstream build, and
upstream HIP still lands at 8.55 t/s at 64K against our 8.57. The collapse exists
without the patch, so it cannot be caused by it. "Gate sparse on `n_tokens > 1`"
was the first hypothesis and it is dead.

Our patches in general do not move decode: every HIP and Vulkan decode row is
within 1-3 % of the upstream build, i.e. inside sd.

## What is left

A HIP-only cost that scales with KV and is present upstream: the per-token
indexer/top-k selection, the q8_0 KV dequant/gather path, or the dense FA kernel
at depth. Naming it needs the trace (`run.py p` at 16K, plus a Vulkan
`GGML_VK_PERF_LOGGER` decode run at the same depth), not another ladder. Tracked
as checklist section 1.

## Reusable facts

- The 8K control is what separates "backend slower" from "depth slower"; without
  it the 64K gap (2.2x) hides a 15 % intrinsic component.
- Decode is build-independent here, so any decode work is measured against
  upstream, not against our own previous tag.
