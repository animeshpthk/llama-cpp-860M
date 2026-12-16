#pragma once

#include "common.cuh"
#include "mm.cuh"

// RDNA3.5 fused-quantize MMVQ: the Q8_1 quantization of the activation that currently runs as its own kernel
// (quantize_row_q8_1_cuda) in front of every matvec is done inside the matvec kernel instead, into shared memory,
// so the separate launch and the q8_1 round trip through global memory disappear. Every output row is computed
// with the same arithmetic as quantize_q8_1 + mul_mat_vec_q<type, 1>.
//
// Enabled for decode on RDNA3.5 only: Q8_0 through the one-row-per-wave kernel, Q4_K/Q5_K/Q6_K through the
// K-quant wide-row kernel; other devices, types and shapes keep the existing two-launch path.

// True when this (src0, src1, ids, dst) decode matvec is served by the RDNA3.5 fused-quantize path.
bool ggml_cuda_mmvq_fq_ok(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
    const ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);

// Launches the fused-quantize matvec and returns true, or returns false (nothing launched) where
// ggml_cuda_mmvq_fq_ok declines.
bool ggml_cuda_mul_mat_vec_q_fq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
    const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);
