// NemoChonk Nano (Mistral 5 Nano, docs/PLAN-nemochonk-nano.md): the kernels its forward adds to the shared ones
// (bf16 WMMA GEMMs, the MXFP4 grouped GEMM, the MoE dispatch, GLM's sigmoid router). Each follows the arithmetic of
// the oracle (tools/ref/nemochonk_oracle/run.py), which follows Mistral's reference: fp32 inside, bf16 where the
// reference rounds. gfx11 and gfx12 (no WMMA here).
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace unholy::kernels {

using bf16 = uint16_t;

// ---- wide residual (3 streams of dim) -----------------------------------------------------------------------------
// A branch's read: out[t] = bf16(rms(bf16(sum_k f[k] X[t][k])) * w) (eps), f the bf16-rounded sigmoids of the read
// logits; with out_fq also its MXFP8 fake quant (e4m3 per value, power-of-two scale per 32 rounded up) for an MXFP8
// linear. X [T][3][dim] bf16; out / out_fq [T][ldo]. dim % 32 == 0, dim <= 4096.
struct NcRead {
  float f[3];
};
void nc_wide_read(const bf16* X, int T, int dim, NcRead f, const bf16* w, float eps, bf16* out, int ldo, bf16* out_fq,
                  hipStream_t st);
// A branch's write: X[t][k] = bf16(fma(u, wr[k], X[t][k] * ret[k])), u = upd[t] (+ upd2[t] in fp32 when given).
struct NcWrite {
  float wr[3], ret[3];
};
void nc_wide_write(bf16* X, int T, int dim, const bf16* upd, int ldu, const bf16* upd2, int ldu2, NcWrite w,
                   hipStream_t st);

// ---- MXFP8 / activations ------------------------------------------------------------------------------------------
// Dynamic MXFP8 fake quant of rows [rows][cols] (stride ld in, ldo out; may alias): per 32 values, scale = amax / 448
// rounded up to a power of two (e8m0; 0 for an all-zero block), e4m3 round-to-nearest-even of x / scale, times scale.
void nc_fq32(const bf16* x, int ld, bf16* out, int ldo, int rows, int cols, hipStream_t st);
// A bf16 master weight [rows][cols] rounded to MXFP8 with its shipped power-of-two scales qs [rows][cols / 32]
// (f32), in place: bf16(e4m3(clamp(w / s, +-448)) * s) (exact).
void nc_mxfp8_round_weight(bf16* w, const float* qs, int rows, int cols, hipStream_t st);
// Rounded MXFP8 weights (nc_mxfp8_round_weight) for kernels::gemv_mxfp8: codes [rows][cols] e4m3, scales
// [rows][cols / 32] the qs' f32 exponent bytes; *bad += the weights not exactly code x scale (0 expected). cols % 512.
void nc_mxfp8_pack(const bf16* w, const float* qs, int rows, int cols, uint8_t* codes, uint8_t* scales, unsigned* bad,
                   hipStream_t st);
// Clamped squared ReLU, in place on rows [rows][cols] (stride ld): moe: bf16(relu(bf16(c * tanh(x / c)))^2) (the
// routed experts'); dense: bf16(relu(c * tanh(x / c))^2) (MLPs, shared experts). fq: then nc_fq32's quant.
void nc_relu2(bf16* x, int ld, int rows, int cols, float clamp, bool moe, bool fq, hipStream_t st);
// LayerNorm with bias (fp32 inside, bf16 out): out[r] = bf16((x - mean) * rsqrt(var + eps) * w + b).
void nc_layernorm(const bf16* x, int ldx, const bf16* w, const bf16* b, float eps, bf16* out, int ldo, int rows,
                  int dim, hipStream_t st);

// ---- GDP (gated DeltaProduct) -------------------------------------------------------------------------------------
// The step's chunks: rows [t0, t0 + n) are positions of the sequence in `slot`; fresh: the sequence starts here
// (zero conv and recurrent state).
struct NcChunk {
  int t0, n, slot;
  int fresh;
  int save = 0;  // a verify chunk: the state after each of its rows [0, save) goes to the slot's backups
};
// Per-row state backups of verify chunks: conv [slot][rows][3][C] bf16, recurrent [slot][rows][H][V][K] f32.
struct NcBackup {
  bf16* conv = nullptr;
  float* rec = nullptr;
  int rows = 0;
};
struct NcBatch {
  static constexpr int kMax = 64;
  int n = 0;
  NcChunk c[kMax];
};
// Causal conv (kernel 4) + silu over C channels: y[t][c] = bf16(silu(w[c][0..2] . history + w[c][3] x[t][c])), fp32
// inside; state [slot][3][C] bf16 holds each slot's last three inputs.
void nc_gdp_conv(const bf16* x, int ldx, bf16* state, const bf16* w, bf16* y, const NcBatch& b, int C, hipStream_t st,
                 const NcBackup& bak = {});
// From the conv output y [T][C] (q | k | v; k as [H][N][K], v as [H][N][V]) and the decay / beta projection db [T][H
// + H N]: qn [T][H][K] = q / sqrt(|q|^2 + 1e-6) * K^-0.5, kn [T][H][N][K] the keys normalized the same way (no
// scale), eg [T][H] = exp(-exp(A_log) softplus(decay + dt_bias)), beta [T][H][N] = sigmoid (all fp32).
void nc_gdp_prep(const bf16* y, int C, const bf16* db, const float* a_log, const float* dt_bias, float* qn, float* kn,
                 float* eg, float* beta, int T, int H, int N, int K, hipStream_t st);
// The recurrence per head, state [slot][H][V][K] fp32: per token S *= eg; for each of the N steps j,
// S += beta_j (v_j - S k_j) k_j^T; o = S qn (bf16 [T][H][V]). v from y's value columns (offset voff, stride C).
void nc_gdp_recurrent(const float* qn, const float* kn, const float* eg, const float* beta, const bf16* y, int C,
                      int voff, float* state, bf16* o, const NcBatch& b, int H, int N, hipStream_t st,
                      const NcBackup& bak = {});
// nc_gdp_conv + nc_gdp_prep + nc_gdp_recurrent in one kernel, from the projection's output x (the conv's C channels
// first, row stride ldx), then the conv state and its verify backups: the same arithmetic per token. One block per
// (head, 32 value rows); K = 128, V = 64, N <= 3.
void nc_gdp_fused(const bf16* x, int ldx, int C, int voff, bf16* conv_state, const bf16* conv_w, const bf16* db,
                  const float* a_log, const float* dt_bias, float* state, bf16* o, const NcBatch& b, int H, int N,
                  hipStream_t st, const NcBackup& bak = {});
// Gated RMSNorm per head of V values: out[t][h] = bf16(rms(o * silu(gate)) * w) (eps), gate [T][H V] at stride ldg.
void nc_gated_norm(const bf16* o, const bf16* gate, int ldg, const bf16* w, float eps, bf16* out, int T, int H,
                   int V, hipStream_t st);

// Vision encoder (Pixtral): RoPE-2D on the interleaved pairs of qkv [N][3][H][128]'s q and k parts, in place, with
// cs [N][64][2] the angles' (cos, sin) per patch (the complex product in fp32 without contractions, bf16 out); out =
// bf16(silu(g) u) of gu [N][2I] = (g | u); x = bf16(gelu_tanh(x)) in place.
void nc_vit_rope_pairs(bf16* qkv, int N, int H, const float* cs, hipStream_t st);
void nc_vit_silu_mul(const bf16* gu, int N, int I, bf16* out, hipStream_t st);
void nc_vit_gelu_tanh(bf16* x, size_t n, hipStream_t st);

// ---- sparse MQA (NoPE, one KV head of 256, fp8 cache) -------------------------------------------------------------
// Paged rows: row `pos` of the sequence in slot s is at pool + (table[s * width + pos / page] * page + pos % page) *
// row_bytes.
struct NcPaged {
  uint8_t* pool = nullptr;
  const int32_t* table = nullptr;
  int width = 0, page = 0, row_bytes = 0;
};
constexpr int kNcKvRowBytes = 528;   // [K e4m3 256][V e4m3 256][4 f32 scales: K0 K1 V0 V1]
constexpr int kNcKvRowBytesBf16 = 1024;  // the MTP layer's (no fp8 KV): [K bf16 256][V bf16 256]
constexpr int kNcIdxRowBytes = 132;  // [k e4m3 128][f32 scale]
// The rows' K and V (bf16, columns koff / voff of x, stride ldx) into the cache: per 128 values, scale = amax / 448
// rounded up to a power of two, e4m3 of x / scale.
// bf16_rows: [K bf16 256][V bf16 256] rows instead (kNcKvRowBytesBf16), the values as computed, or with fq8 their
// fp8 rounding (e4m3 times the power-of-two scale, exact in bf16): the fp8 cache's values without decoding them.
void nc_kv_write(const bf16* x, int ldx, int koff, int voff, const int32_t* row_slot, const int32_t* pos, NcPaged kv,
                 int T, hipStream_t st, bool bf16_rows = false, bool fq8 = false);
// The indexer's keys: LayerNorm(kw[t][0..127]; w, b, eps) rounded to bf16, then e4m3 with one power-of-two scale
// (rounded up from max(amax, 1e-10) / 448) per row, into the index cache.
void nc_idx_k_write(const bf16* kw, int ldk, const bf16* w, const bf16* b, float eps, const int32_t* row_slot,
                    const int32_t* pos, NcPaged idx, int T, hipStream_t st);
// The indexer's queries: qi [T][H][128] bf16 -> qf [T][H][128] (the e4m3 values, per head scale rounded up from
// max(amax, 1e-10) / 448) and wf [T][H] = bf16 weight (kw column 128 + h) x that scale x 128^-0.5 H^-0.5.
void nc_idx_q(const bf16* qi, const bf16* kw, int ldk, float* qf, float* wf, int T, int H, hipStream_t st);
// Scores of rows with pos >= topk: s[r][j] = sum_h wf[h] relu(qf[h] . k_j x scale_j) for keys j <= pos, -inf after
// (up to cols). Rows with pos < topk are skipped (they attend to every key).
void nc_idx_scores(const float* qf, const float* wf, const int32_t* row_slot, const int32_t* pos, NcPaged idx,
                   float* scores, int ld, int cols, int T, int H, int topk, hipStream_t st);
// The top `k` (<= 2048) keys of each row with pos >= k: idx [T][k], ties at the threshold by lowest index, in a fixed
// order (the same list every run): the keys above the k-th's 12-bit bin by index, then the picks from that bin by index.
void nc_topk(const float* scores, int ld, const int32_t* pos, int T, int k, int32_t* idx, hipStream_t st);
// out[t] = softmax(q_h . K_j / 16) V_j over row t's keys (all j <= pos when pos < k, else idx[t]), 16 heads of 256.
// Steps of <= kNcAttnSplitRows rows with `part` (nc_attn_part_bytes()) split each row's keys over kNcAttnSplits
// workgroups and merge their softmax states (decode: one row would otherwise run on one CU).
constexpr int kNcAttnSplits = 32, kNcAttnSplitRows = 16;
inline size_t nc_attn_part_bytes() { return size_t(kNcAttnSplitRows) * kNcAttnSplits * 16 * 258 * 4; }
void nc_sparse_attn(const bf16* q, int ldq, const int32_t* row_slot, const int32_t* pos, NcPaged kv,
                    const int32_t* idx, int k, bf16* out, int T, hipStream_t st, float* part = nullptr,
                    bool bf16_rows = false);

// ---- latent MoE -----------------------------------------------------------------------------------------------------
// xa[p] = nc_fq32(x[eidx[p]]) for the P pair rows (K values each).
void nc_moe_gather_fq(const bf16* x, int ldx, const int32_t* eidx, bf16* xa, int P, int K, hipStream_t st);
// out[t] = bf16(sum_j y[pidx[t K + j]] * ewt[pidx[..]]) in fp32, in pidx order.
void nc_moe_combine(const bf16* y, const int32_t* pidx, const float* ewt, bf16* out, int T, int K, int dim,
                    hipStream_t st);

// ---- dense GEMM ---------------------------------------------------------------------------------------------------
// C = A W^T, bf16 [M][K] x bf16 [N][K] -> bf16 or f32 [M][ldc], fp32 accumulation in 16-wide K steps (WMMA). gfx11:
// 128 x 128 tiles, 8 waves of 64 x 32, double-buffered LDS with the next K slab prefetched in registers; elsewhere
// gemm_bf16_wmma. K % 32 == 0.
void nc_gemm_bf16(const bf16* a, int lda, const bf16* w, bf16* c, int ldc, int M, int N, int K, hipStream_t st);
void nc_gemm_bf16_f32out(const bf16* a, int lda, const bf16* w, float* c, int ldc, int M, int N, int K,
                         hipStream_t st);

// out[i] = map[idx[i]] (a shortlist's positions to token ids).
void nc_map_ids(const int32_t* idx, const int32_t* map, int32_t* out, int n, hipStream_t st);
// rows[i] = x[sel[i]] (dim values).
void nc_gather_rows(const bf16* x, int ld, const int32_t* sel, bf16* rows, int n, int dim, hipStream_t st);

}  // namespace unholy::kernels
