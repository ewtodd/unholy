// Reference kernels, written for DeepSeek-V4-Flash (retired: tag deepseek-glm-final) to reproduce a PyTorch
// reference's arithmetic rather than to be fast, and kept for the ops Hy4 flash and NemoChonk Nano share with it
// (norms, RoPE, Hyper-Connection mixing, fp8 / MXFP4 quantization, MoE routing and combine, row stores). Every
// rounding to bf16 that torch performs between ops is performed here at the same point; accumulation is fp32.
//
// Conventions: bf16 = uint16_t, fp8 = uint8_t (e4m3fn), scales = uint8_t e8m0 exponents. Matrices
// are row-major. Linear weights are [out, in] (PyTorch layout); GEMMs compute C = A * W^T.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace unholy::kernels {

using bf16 = uint16_t;

// ---- quantization -------------------------------------------------------------------------------
// act_quant(x, block, ue8m0): x bf16 [rows, cols] -> q e4m3 [rows, cols], s e8m0 [rows, cols/block].
void act_quant_fp8(const bf16* x, int ldx, uint8_t* q, uint8_t* s, int rows, int cols, int block, hipStream_t st);

// fp8 activations x packed e2m1 weights [N, K/2] (low nibble first), per-32 partial sums scaled by
// sa[m][k/128] * sw[n][k/32]; bf16 out.
void gemm_a8w4(const uint8_t* a, const uint8_t* sa, const uint8_t* w, const uint8_t* sw, bf16* c, int ldc,
               int M, int N, int K, hipStream_t st);
// The same on weights in the tile-major layout of kernels/mx_moe.hpp.
void gemm_a8w4_tiled(const uint8_t* a, const uint8_t* sa, const uint8_t* w, const uint8_t* sw, bf16* c, int ldc,
                     int M, int N, int K, hipStream_t st);

// ---- elementwise / norms / rope / Hyper-Connections ---------------------------------------------
void cast_bf16_f32(const bf16* x, float* y, size_t n, hipStream_t st);
// out[t][h][:] = table[ids[t]][:] for h < hc.
// Ids >= vocab (> 0) embed as zeros (image tokens; their rows are written afterwards by put_rows_hc).
void embed_hc(const int32_t* ids, const bf16* table, bf16* out, int T, int dim, int hc, hipStream_t st, int vocab = 0);
// x[t0 + i][h][:] = rows[i][:] for every HC copy h (i < n): image-block rows into the residual.
void put_rows_hc(const bf16* rows, int n, bf16* x, int t0, int dim, int hc, hipStream_t st);
// RMSNorm with weight: y = bf16(w * (x * rsqrt(mean(x^2) + eps))). y may alias x.
void rmsnorm(const bf16* x, int ldx, const bf16* w, bf16* y, int ldy, int rows, int dim, float eps, hipStream_t st);
// Rotary on dims [off, off + 2*npair) of each head; pairs are adjacent (x[2i], x[2i+1]).
// freqs: [max_pos][npair] (cos, sin) fp32. inverse = conjugate.
void rope(bf16* x, int ld_row, int rows, int heads, int head_stride, int off, int npair, const int32_t* pos,
          const float2* freqs, bool inverse, hipStream_t st);
// hc_pre: x [T, hc, dim] bf16; fn [mix, hc*dim] f32; -> y [T, dim] bf16, post [T, hc], comb [T, hc, hc].
void hc_pre(const bf16* x, const float* fn, const float* scale, const float* base, bf16* y, float* post,
            float* comb, int T, int hc, int dim, int iters, float norm_eps, float hc_eps, hipStream_t st);
// hc_head: y [T, dim] = sum_i (sigmoid(mix_i * scale + base_i) + eps) * x_i.
void hc_head(const bf16* x, const float* fn, const float* scale, const float* base, bf16* y, int T, int hc,
             int dim, float norm_eps, float hc_eps, hipStream_t st);

// Byte copy by a kernel on the stream's device (16-byte vectors where src/dst/n allow). For staging
// through pinned host memory: the device pulls from it or pushes into it with ordinary loads and stores,
// ordered with the stream's kernels and event/flag packets like any kernel (no copy engine).
void copy_kernel(void* dst, const void* src, size_t bytes, hipStream_t st);

// Paged row access: row r of a sequence lives at pool + (table[r / rows_per_page] * rows_per_page +
// r % rows_per_page) * row_stride (elements).
struct PagedRows {
  bf16* pool = nullptr;
  const int32_t* table = nullptr;
  int rows_per_page = 0;
  int row_stride = 0;
};

// Sparse attention with sink. q [T, H, D] bf16 (row stride H*D). For query t: window positions
// [pos-127, pos] (from `chunk_kv` rows when >= s0, else `ring` slot pos % 128), then compressed rows:
// comp_idx [T, ncomp] (-1 = skip) if given, else all rows j < (pos+1)/ratio (HCA). o [T, H, D] bf16.
struct AttnKv {
  const bf16* chunk_kv = nullptr;  // [n_chunk, D] for positions [s0, s0 + n_chunk)
  const bf16* ring = nullptr;      // [128, D], slot = pos % 128
  int s0 = 0;
  PagedRows comp;  // compressed rows (comp.pool == nullptr: none)
  const int32_t* comp_idx = nullptr;
  int ncomp = 0;  // width of comp_idx, or 0 for "all visible"
  int ratio = 0;  // 0: window only
  // Image spans (model.py get_window_topk_idxs_visible): vis [n][2] per query of the call, the window
  // positions [lo, hi] it sees (the whole image, both ways, plus its 128-window); window entries are then
  // the positions from lo up, 512 of them (128 + 384) before the compressed rows. Null: [p - 127, p].
  const int32_t* vis = nullptr;
};

// SwiGLU with clamp: h = bf16(silu(min(g, lim)) * clamp(u, -lim, lim) * (w ? w[row] : 1)).
void swiglu(const bf16* gate, const bf16* up, const float* w, bf16* h, int rows, int dim, float limit,
            hipStream_t st);
void gather_rows(const bf16* src, const int32_t* rows_idx, bf16* dst, int n, int dim, hipStream_t st);
// out[j] = start + j * step.
void positions(int32_t* out, int n, int start, int step, hipStream_t st);

}  // namespace unholy::kernels
