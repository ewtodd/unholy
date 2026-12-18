// Skinny GEMMs for M <= 32 (decode). Same contracts as the WMMA GEMMs (gemm_wmma.hpp); K % 512 == 0.
// A row's result does not depend on M.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace unholy::kernels {

using bf16 = uint16_t;

// Dense layers use the GEMVs for steps of up to gemv_max_rows() rows: UNHOLY_GEMV_ROWS, default 8 (the
// 2026-10-12 build's threshold, so every step's rows come out as before). 16 is faster for 9-16-row steps
// (several streams' verify chunks; unholy-gemv-test) and gives those rows the single-stream values, but
// changes them against the default. The kernels take up to kGemvRowsCap rows.
constexpr int kGemvRowsCap = 32;
int gemv_max_rows();

// gemv_bf16 also takes K < 512 with K % 64 == 0. scale != 0 (K >= 512): each output rounded to bf16, then times scale.
void gemv_bf16(const bf16* a, int lda, const bf16* w, bf16* c, int ldc, int M, int N, int K, hipStream_t st,
               float scale = 0.0f);
void gemv_bf16_f32out(const bf16* a, int lda, const bf16* w, float* c, int ldc, int M, int N, int K, hipStream_t st);
// Tests: force the columns per wave (1, 2 or 4; 0 = by shape). Results do not depend on it.
void gemv_force_cols(int c);

}  // namespace unholy::kernels
