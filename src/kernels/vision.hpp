// Kernels of the vision towers: Hy4 flash's (model/hy4_vision) and NemoChonk Nano's Pixtral encoder
// (engine/nemochonk_model). Linear layers are WMMA GEMMs; these epilogues round to bf16 where the reference's bf16 ops
// do.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "kernels/ref.hpp"

namespace unholy::kernels {

// out = bf16(acc + bias) (an nn.Linear with bias); bias may be null.
void vit_bias(const float* acc, int M, int N, const bf16* bias, bf16* out, hipStream_t st);
// out = bf16(gelu_erf(bf16(acc + bias))).
void vit_bias_gelu(const float* acc, int M, int N, const bf16* bias, bf16* out, hipStream_t st);
// x = bf16(x + y).
void vit_add(bf16* x, const bf16* y, size_t n, hipStream_t st);
// Aligner unfold (F.pad to multiples of r, F.unfold r x r stride r): x [n_h * n_w, C] -> out
// [ceil(n_h / r) * ceil(n_w / r), C * r * r], column c * r * r + i * r + j.
void vit_unfold(const bf16* x, int n_h, int n_w, int C, int r, bf16* out, hipStream_t st);
// out = bf16(w * bf16(x * rsqrt(mean(x^2) + eps))), transformers' RMSNorm order.
void vit_rmsnorm_hf(const bf16* x, int M, int D, const bf16* w, float eps, bf16* out, hipStream_t st);
// Hy4: out = bf16((x - mean) * rstd * w + b), nn.LayerNorm in fp32.
void vit_layernorm(const bf16* x, int M, int D, const bf16* w, const bf16* b, float eps, bf16* out, hipStream_t st);
// Hy4: bidirectional attention for heads of D <= 80 dims padded to 80: qkv [N][3][H][80] (pad dims zero) ->
// out [N][H * D]; softmax(q k^T * scale) in fp32 with an online softmax, P rounded to bf16 for P V (WMMA).
void vit_attention_wmma80(const bf16* qkv, int N, int H, int D, float scale, bf16* out, hipStream_t st);
// NemoChonk (Pixtral): the same for heads of 128: qkv [N][3][H][128] (a row's q | k | v) -> out [N][H * 128].
void vit_attention_wmma128(const bf16* qkv, int N, int H, float scale, bf16* out, hipStream_t st);
// Hy4: x [gh * gw][C] += bf16(the learned grid table [edge * edge][C] resampled to gh x gw), F.interpolate's
// bilinear (align_corners false) with scale factors (g + 0.1) / edge as the PR passes them (sampling step
// float(1 / scale)); the sum rounded to bf16.
void vit_add_pos_bilinear(bf16* x, const bf16* table, int edge, int gh, int gw, int C, hipStream_t st);
// Image block rows: src[i] >= 0 -> aligned[src[i]], else params[-1 - src[i]] (the token type's learned
// row); out [n, D].
void vit_assemble(const bf16* aligned, const bf16* params, const int32_t* src, int n, int D, bf16* out,
                  hipStream_t st);

}  // namespace unholy::kernels
