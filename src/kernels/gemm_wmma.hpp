// WMMA GEMMs (fast path). C = A * W^T, W row-major [N, K]. See gemm_wmma.hip.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace unholy::kernels {

using bf16 = uint16_t;

// Tests: 1 / 0 forces the skinny / tiled kernel for M <= 64, -1 restores the default (UNHOLY_GEMM_SKINNY=0: the
// tiles).
void gemm_force_skinny(int on);
// gfx11 + gfx12. bf16 x bf16 -> bf16 / fp32. On gfx12, M <= 64 takes a wave per (16 columns, 16 rows), bit-identical.
void gemm_bf16_wmma(const bf16* a, int lda, const bf16* w, bf16* c, int ldc, int M, int N, int K, hipStream_t st);
void gemm_bf16_f32out_wmma(const bf16* a, int lda, const bf16* w, float* c, int ldc, int M, int N, int K,
                           hipStream_t st);
// Grouped over heads: c [M, G, R] = a [M, G, K] . w[g]^T, w [G][R][K].
void gemm_grouped_bf16_wmma(const bf16* a, const bf16* w, bf16* c, int M, int G, int R, int K, hipStream_t st);

}  // namespace unholy::kernels
