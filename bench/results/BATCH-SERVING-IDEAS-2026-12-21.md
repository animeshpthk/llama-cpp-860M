# Massively batched inference: vLLM vs llama.cpp and upstreamable ideas — 2026-12-21

Question: why is vLLM typically much faster than llama.cpp for many concurrent
small-model streams, what is upstreamable in llama.cpp, and what should we
optimize generally rather than per-model?

## Why vLLM wins at high concurrency

1. **PagedAttention / paged KV cache**: fixed-size KV blocks allocated on
   demand from a global pool with per-sequence block tables, prefix sharing,
   preemption/swap. Near-zero internal fragmentation; many sequences share
   capacity. llama.cpp preallocates contiguous per-slot or unified caches;
   fixed slots without `kvu`, or unified flat cells with dense-mask fallback
   until per-sequence row-list kernels are active on the backend.
2. **Iteration-level continuous batching**: vLLM schedules a token budget every
   iteration, mixing chunked prefill and decode from different requests and
   preempting/swapping under pressure. llama-server slots are simpler, with
   fixed `n_batch`/`n_ubatch` and equal-split/static rules.
3. **Batch-shaped kernels and graph capture**: vLLM turns many-sequence decode
   into large batched GEMM/PagedAttention kernels, fused ops and CUDA/HIP graph
   replay. GGML prioritizes portable single/few-stream kernels; at M=16–64 a
   small model pays per-layer launch/CPU gap and elementwise overhead.
4. **Prefix caching**: common system prompts share KV blocks automatically;
   llama.cpp prompt sharing is slot/cache-level and disabled with SWA unless
   `--swa-full`.
5. **Platform tradeoff**: vLLM depends on PyTorch/Triton/FlashAttention vendor
   stacks and supported datacenter GPUs. gfx1152 APU support is uncertain, so
   vLLM is not assumed faster here without measurement; model/quant support is
   narrower than GGUF/llama.cpp.

## What is generally fixable vs not upstreamable

- **Fixable/upstreamable, narrow**:
  - Backend per-sequence row-list attention (`ggml_flash_attn_ext_rows`) for
    HIP quantized/F16 KV shapes; llama.cpp already has row-list attention and
    unified/SWA cache plumbing, but ROCm disables it.
  - SWA cache cell recycling/segmenting under unified KV.
  - Work-conserving server scheduler: mixed prefill/decode token budget,
    chunked prefill, fewer equal-split restrictions.
  - Batch decode efficiency: tall-skinny GEMM paths at M=8–64, fused ops/HIP
    graph capture, lower CPU gap.
- **Large/cross-cutting, needs design and maintainer buy-in**:
  - Full PagedAttention-style block allocator and block-level prefix cache.
    It spans every model memory type (SWA/hybrid/GDN/MLA/DSA/MTP),
    save/restore/checkpointing and every backend; likely not a small upstream
    patch.
- **Not portable as-is**: PyTorch/Triton/CUDA-graph-specific kernels, vendor
  tensor-parallel stacks, datacenter-GPU tuning.

llama.cpp already has partial building blocks (parallel slots, continuous
batching, unified KV, SWA ring cache, prompt cache, row-list attention
plumbing), so the gap is backend coverage + scheduler/kernel/batch efficiency,
not a missing single algorithm.

## Proposed general batching sequence

1. Baseline `np=8/16/32/64` small-model short-context ladder through
   `bench/run.py server`; compare unified vs non-unified; separate prompt and
   decode, report GTT and p95 latency.
2. Enable/measure HIP `kv_rows` and SWA reuse; this is also the prerequisite
   for unified multi-slot throughput.
3. Profile where batch decode time goes at M=16–64 (GEMM vs attention vs
   launch/CPU gap); then scheduler token-budget experiments, fused ops/graph
   capture, batch GEMM shape work.
4. Scope paged block allocator + prefix cache only after 1–3; keep it separate
   from per-model kernel work.

Related result: `SERVING-KVU-2026-12-16.md` (4-arm E4B kvu matrix: kvu is a
capacity feature; per-slot was slightly faster at 4 slots, and unified
shared-prefix regressed due to partial cache hits).
