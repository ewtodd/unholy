// NemoChonk Nano kernels (kernels/nemochonk.hpp). Correctness first: each mirrors the oracle's arithmetic
// (tools/ref/nemochonk_oracle/run.py); the fast versions come after the forward is at the oracle's floor.
#include "kernels/nemochonk.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "kernels/dev.hip.hpp"
#include "rt/hip.hpp"

namespace unholy::kernels {

using namespace unholy::dev;

namespace {

inline int cdiv(size_t a, int b) { return int((a + b - 1) / b); }

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigm(x); }

// torch.nn.functional.softplus (beta 1, threshold 20).
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// The smallest power of two >= v (v >= 0), 0 for 0: the reference's ((bits + 0x7FFFFF) & 0x7F800000).
__device__ __forceinline__ float pow2_up(float v) {
  return __uint_as_float((__float_as_uint(v) + 0x7fffffu) & 0x7f800000u);
}

// Dynamic MXFP8 of one 32-value block held one value per lane (every lane active): wide_residual.py's
// _rms_norm_store quantizer, dequantized.
__device__ __forceinline__ float mx_fq(float v) {
  const float amax = warp_max(fabsf(v));
  const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
  const uint32_t e = (bits >> 23) & 0xffu, m = bits & 0x7fffffu;
  const uint32_t up = (m != 0u && (e != 0u || m > 0x400000u)) ? 1u : 0u;
  const uint32_t e8 = min(e + up, 254u);
  if (e8 == 0u) return 0.0f;
  const float inv = __uint_as_float((254u - e8) << 23);
  const float q = fminf(fmaxf(v * inv, -448.0f), 448.0f);
  return e4m3_to_f32(f32_to_e4m3(q)) * __uint_as_float(e8 << 23);
}

// Block-wide max for blockDim.x <= 1024 (multiple of 32).
__device__ __forceinline__ float block_max(float v, float* red) {
  v = warp_max(v);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
  __syncthreads();
  if (lane == 0) red[warp] = v;
  __syncthreads();
  v = lane < nw ? red[lane] : -INFINITY;
  return warp_max(v);
}

// Max / sum over the 16 lanes of a half-wave (lanes 16-aligned).
__device__ __forceinline__ float half_max(float v) {
  v = fmaxf(v, xor_lane<8>(v));
  v = fmaxf(v, xor_lane<4>(v));
  v = fmaxf(v, xor_lane<2>(v));
  v = fmaxf(v, xor_lane<1>(v));
  return v;
}
__device__ __forceinline__ float half_sum(float v) {
  v += xor_lane<8>(v);
  v += xor_lane<4>(v);
  v += xor_lane<2>(v);
  v += xor_lane<1>(v);
  return v;
}

__device__ __forceinline__ uint8_t* paged_row(const NcPaged& p, int slot, int pos) {
  const int page = p.table[size_t(slot) * p.width + pos / p.page];
  return p.pool + (size_t(page) * p.page + pos % p.page) * p.row_bytes;
}

// ---- wide residual ------------------------------------------------------------------------------------------------

__global__ __launch_bounds__(256) void wide_read_kernel(const bf16* X, int dim, NcRead f, const bf16* w, float eps,
                                                        bf16* out, int ldo, bf16* out_fq) {
  __shared__ float buf[4096];
  __shared__ float red[32];
  const int t = blockIdx.x;
  const bf16* x = X + size_t(t) * 3 * dim;
  float ss = 0.0f;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    float m = f.f[0] * bf16_to_f32(x[d]);
    m = fmaf(f.f[1], bf16_to_f32(x[dim + d]), m);
    m = fmaf(f.f[2], bf16_to_f32(x[2 * dim + d]), m);
    m = round_bf16(m);
    buf[d] = m;
    ss = fmaf(m, m, ss);
  }
  const float r = rsqrtf(block_sum(ss, red) / float(dim) + eps);
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    const float o = round_bf16(buf[d] * r * bf16_to_f32(w[d]));
    buf[d] = o;
    out[size_t(t) * ldo + d] = f32_to_bf16(o);
  }
  if (!out_fq) return;
  __syncthreads();
  const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5, nw = blockDim.x >> 5;
  for (int b = wv; b < dim / 32; b += nw)
    out_fq[size_t(t) * ldo + b * 32 + lane] = f32_to_bf16(mx_fq(buf[b * 32 + lane]));
}

__global__ __launch_bounds__(256) void wide_write_kernel(bf16* X, int dim, const bf16* upd, int ldu, const bf16* upd2,
                                                         int ldu2, NcWrite w) {
  const int t = blockIdx.x;
  bf16* x = X + size_t(t) * 3 * dim;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    float u = bf16_to_f32(upd[size_t(t) * ldu + d]);
    if (upd2) u += bf16_to_f32(upd2[size_t(t) * ldu2 + d]);
#pragma unroll
    for (int k = 0; k < 3; ++k)
      x[k * dim + d] = f32_to_bf16(fmaf(u, w.wr[k], bf16_to_f32(x[k * dim + d]) * w.ret[k]));
  }
}

// ---- MXFP8 / activations ------------------------------------------------------------------------------------------

__global__ void fq32_kernel(const bf16* x, int ld, bf16* out, int ldo, int rows, int nb) {
  const size_t wid = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (wid >= size_t(rows) * nb) return;
  const int r = int(wid / nb), b = int(wid % nb), lane = threadIdx.x & 31;
  const float v = bf16_to_f32(x[size_t(r) * ld + b * 32 + lane]);
  out[size_t(r) * ldo + b * 32 + lane] = f32_to_bf16(mx_fq(v));
}

__global__ void mxfp8_round_kernel(bf16* w, const float* qs, int rows, int cols) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size_t(rows) * cols) return;
  const size_t r = i / cols, c = i % cols;
  const float s = qs[r * (cols / 32) + c / 32];
  const float v = fminf(fmaxf(bf16_to_f32(w[i]) / s, -448.0f), 448.0f);
  w[i] = f32_to_bf16(e4m3_to_f32(f32_to_e4m3(v)) * s);
}

__global__ void relu2_kernel(bf16* x, int ld, int rows, int nb, float clamp, bool moe, bool fq) {
  const size_t wid = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (wid >= size_t(rows) * nb) return;
  const int r = int(wid / nb), b = int(wid % nb), lane = threadIdx.x & 31;
  bf16* p = x + size_t(r) * ld + b * 32 + lane;
  const float v = bf16_to_f32(*p);
  float c = clamp * tanhf(v / clamp);
  if (moe) c = round_bf16(c);
  c = fmaxf(c, 0.0f);
  float y = round_bf16(c * c);
  if (fq) y = mx_fq(y);
  *p = f32_to_bf16(y);
}

__global__ __launch_bounds__(256) void layernorm_kernel(const bf16* x, int ldx, const bf16* w, const bf16* b,
                                                        float eps, bf16* out, int ldo, int dim) {
  __shared__ float red[32];
  const int r = blockIdx.x;
  float s = 0.0f;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) s += bf16_to_f32(x[size_t(r) * ldx + d]);
  const float mean = block_sum(s, red) / float(dim);
  float v = 0.0f;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    const float c = bf16_to_f32(x[size_t(r) * ldx + d]) - mean;
    v = fmaf(c, c, v);
  }
  const float rstd = rsqrtf(block_sum(v, red) / float(dim) + eps);
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    const float c = bf16_to_f32(x[size_t(r) * ldx + d]) - mean;
    out[size_t(r) * ldo + d] = f32_to_bf16(fmaf(c * rstd, bf16_to_f32(w[d]), bf16_to_f32(b[d])));
  }
}

// ---- GDP ----------------------------------------------------------------------------------------------------------

__global__ void gdp_conv_kernel(const bf16* x, int ldx, bf16* state, const bf16* w, bf16* y, NcBatch b, int C) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const NcChunk ch = b.c[blockIdx.y];
  bf16* sc = state + size_t(ch.slot) * 3 * C;
  float w4[4], h[3];
  for (int i = 0; i < 4; ++i) w4[i] = bf16_to_f32(w[size_t(c) * 4 + i]);
  for (int i = 0; i < 3; ++i) h[i] = ch.fresh ? 0.0f : bf16_to_f32(sc[size_t(i) * C + c]);
  for (int t = 0; t < ch.n; ++t) {
    const float xt = bf16_to_f32(x[size_t(ch.t0 + t) * ldx + c]);
    float acc = w4[0] * h[0];
    acc = fmaf(w4[1], h[1], acc);
    acc = fmaf(w4[2], h[2], acc);
    acc = fmaf(w4[3], xt, acc);
    y[size_t(ch.t0 + t) * C + c] = f32_to_bf16(silu(acc));
    h[0] = h[1];
    h[1] = h[2];
    h[2] = xt;
  }
  for (int i = 0; i < 3; ++i) sc[size_t(i) * C + c] = f32_to_bf16(h[i]);
}

// One block of K = 128 threads per (token, head).
__global__ __launch_bounds__(128) void gdp_prep_kernel(const bf16* y, int C, const bf16* db, const float* a_log,
                                                       const float* dt_bias, float* qn, float* kn, float* eg,
                                                       float* beta, int H, int N) {
  constexpr int K = 128;
  __shared__ float red[32];
  const int t = blockIdx.x / H, h = blockIdx.x % H, j = threadIdx.x;
  const bf16* yr = y + size_t(t) * C;
  const float q = bf16_to_f32(yr[h * K + j]);
  const float qs = block_sum(q * q, red);
  qn[(size_t(t) * H + h) * K + j] = q * rsqrtf(qs + 1e-6f) * 0.08838834764831845f;  // K^-0.5
  for (int n = 0; n < N; ++n) {
    const float k = bf16_to_f32(yr[H * K + (h * N + n) * K + j]);
    const float ks = block_sum(k * k, red);
    kn[((size_t(t) * H + h) * N + n) * K + j] = k * rsqrtf(ks + 1e-6f);
  }
  const int ldb = H + H * N;
  if (j == 0) {
    const float d = bf16_to_f32(db[size_t(t) * ldb + h]);
    eg[size_t(t) * H + h] = expf(-expf(a_log[h]) * softplus(d + dt_bias[h]));
  }
  if (j < N) beta[(size_t(t) * H + h) * N + j] = sigm(bf16_to_f32(db[size_t(t) * ldb + H + h * N + j]));
}

// One block per (head, chunk), thread j owns value row j of the head's state (K = 128 floats in registers); tokens TT
// at a time through LDS.
template <int K, int V>
__global__ __launch_bounds__(V) void gdp_recurrent_kernel(const float* qn, const float* kn, const float* eg,
                                                          const float* beta, const bf16* y, int C, int voff,
                                                          float* state, bf16* o, NcBatch b, int H, int N) {
  constexpr int TT = 8, NMAX = 4;
  __shared__ float sq[TT][K], sk[TT][NMAX][K], sb[TT][NMAX], se[TT];
  const int h = blockIdx.x, j = threadIdx.x;
  const NcChunk ch = b.c[blockIdx.y];
  float* sh = state + ((size_t(ch.slot) * H + h) * V + j) * K;
  float s[K];
#pragma unroll
  for (int d = 0; d < K; ++d) s[d] = ch.fresh ? 0.0f : sh[d];
  for (int t0 = 0; t0 < ch.n; t0 += TT) {
    const int m = min(TT, ch.n - t0);
    __syncthreads();
    for (int idx = j; idx < m * K; idx += V) {
      const int i = idx / K, d = idx % K;
      const size_t t = size_t(ch.t0 + t0 + i);
      sq[i][d] = qn[(t * H + h) * K + d];
      for (int n = 0; n < N; ++n) sk[i][n][d] = kn[((t * H + h) * N + n) * K + d];
    }
    if (j < m) {
      const size_t t = size_t(ch.t0 + t0 + j);
      se[j] = eg[t * H + h];
      for (int n = 0; n < N; ++n) sb[j][n] = beta[(t * H + h) * N + n];
    }
    __syncthreads();
    for (int i = 0; i < m; ++i) {
      const size_t t = size_t(ch.t0 + t0 + i);
      const float e = se[i];
#pragma unroll
      for (int d = 0; d < K; ++d) s[d] *= e;
      for (int n = 0; n < N; ++n) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
        for (int d = 0; d < K; d += 4) {
          a0 = fmaf(s[d], sk[i][n][d], a0);
          a1 = fmaf(s[d + 1], sk[i][n][d + 1], a1);
          a2 = fmaf(s[d + 2], sk[i][n][d + 2], a2);
          a3 = fmaf(s[d + 3], sk[i][n][d + 3], a3);
        }
        const float v = bf16_to_f32(y[t * C + voff + size_t(h * N + n) * V + j]);
        const float delta = (v - ((a0 + a1) + (a2 + a3))) * sb[i][n];
#pragma unroll
        for (int d = 0; d < K; ++d) s[d] = fmaf(sk[i][n][d], delta, s[d]);
      }
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
      for (int d = 0; d < K; d += 4) {
        a0 = fmaf(s[d], sq[i][d], a0);
        a1 = fmaf(s[d + 1], sq[i][d + 1], a1);
        a2 = fmaf(s[d + 2], sq[i][d + 2], a2);
        a3 = fmaf(s[d + 3], sq[i][d + 3], a3);
      }
      o[(t * H + h) * V + j] = f32_to_bf16((a0 + a1) + (a2 + a3));
    }
  }
#pragma unroll
  for (int d = 0; d < K; ++d) sh[d] = s[d];
}

// One block of V threads per (token, head).
__global__ void gated_norm_kernel(const bf16* o, const bf16* gate, int ldg, const bf16* w, float eps, bf16* out, int H,
                                  int V) {
  __shared__ float red[32];
  const int t = blockIdx.x / H, h = blockIdx.x % H, j = threadIdx.x;
  const float y = bf16_to_f32(o[(size_t(t) * H + h) * V + j]) * silu(bf16_to_f32(gate[size_t(t) * ldg + h * V + j]));
  const float r = rsqrtf(block_sum(y * y, red) / float(V) + eps);
  out[size_t(t) * H * V + h * V + j] = f32_to_bf16(y * r * bf16_to_f32(w[h * V + j]));
}

// ---- sparse MQA ---------------------------------------------------------------------------------------------------

// One block of 128 threads per row: wave w -> part w / 2 (K, V), group w % 2 (128 values), 4 values a lane.
__global__ __launch_bounds__(128) void kv_write_kernel(const bf16* x, int ldx, int koff, int voff,
                                                       const int32_t* row_slot, const int32_t* pos, NcPaged kv) {
  const int t = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int part = w >> 1, group = w & 1;
  const bf16* src = x + size_t(t) * ldx + (part ? voff : koff) + group * 128 + lane * 4;
  float v[4], amax = 0.0f;
  for (int i = 0; i < 4; ++i) {
    v[i] = bf16_to_f32(src[i]);
    amax = fmaxf(amax, fabsf(v[i]));
  }
  amax = warp_max(amax);
  const float scale = pow2_up(amax / 448.0f);
  const float inv = scale == 0.0f ? 0.0f : 1.0f / scale;
  uint8_t* row = paged_row(kv, row_slot[t], pos[t]);
  uint8_t* dst = row + part * 256 + group * 128 + lane * 4;
  for (int i = 0; i < 4; ++i) dst[i] = f32_to_e4m3(fminf(fmaxf(v[i] * inv, -448.0f), 448.0f));
  if (lane == 0) reinterpret_cast<float*>(row + 512)[part * 2 + group] = scale;
}

__global__ __launch_bounds__(128) void idx_k_write_kernel(const bf16* kw, int ldk, const bf16* w, const bf16* b,
                                                          float eps, const int32_t* row_slot, const int32_t* pos,
                                                          NcPaged idx) {
  __shared__ float red[32];
  const int t = blockIdx.x, j = threadIdx.x;
  const float x = bf16_to_f32(kw[size_t(t) * ldk + j]);
  const float mean = block_sum(x, red) * (1.0f / 128.0f);
  const float c = x - mean;
  const float rstd = rsqrtf(block_sum(c * c, red) * (1.0f / 128.0f) + eps);
  const float k = round_bf16(fmaf(c * rstd, bf16_to_f32(w[j]), bf16_to_f32(b[j])));
  const float amax = fmaxf(block_max(fabsf(k), red), 1e-10f);
  const float scale = pow2_up(amax / 448.0f);
  uint8_t* row = paged_row(idx, row_slot[t], pos[t]);
  row[j] = f32_to_e4m3(fminf(fmaxf(k * (1.0f / scale), -448.0f), 448.0f));
  if (j == 0) *reinterpret_cast<float*>(row + 128) = scale;
}

__global__ __launch_bounds__(128) void idx_q_kernel(const bf16* qi, const bf16* kw, int ldk, float* qf, float* wf,
                                                    int H, float wscale) {
  __shared__ float red[32];
  const int t = blockIdx.x / H, h = blockIdx.x % H, j = threadIdx.x;
  const float q = bf16_to_f32(qi[(size_t(t) * H + h) * 128 + j]);
  const float amax = fmaxf(block_max(fabsf(q), red), 1e-10f);
  const float scale = pow2_up(amax / 448.0f);
  qf[(size_t(t) * H + h) * 128 + j] = e4m3_to_f32(f32_to_e4m3(fminf(fmaxf(q * (1.0f / scale), -448.0f), 448.0f)));
  if (j == 0) wf[size_t(t) * H + h] = bf16_to_f32(kw[size_t(t) * ldk + 128 + h]) * scale * wscale;
}

__global__ __launch_bounds__(256) void idx_scores_kernel(const float* qf, const float* wf, const int32_t* row_slot,
                                                         const int32_t* pos, NcPaged idx, float* scores, int ld,
                                                         int cols, int H, int topk) {
  __shared__ float sq[8][128];
  __shared__ float sw[8];
  const int t = blockIdx.x, p = pos[t];
  if (p < topk) return;
  for (int i = threadIdx.x; i < H * 128; i += blockDim.x) sq[i / 128][i % 128] = qf[size_t(t) * H * 128 + i];
  if (threadIdx.x < H) sw[threadIdx.x] = wf[size_t(t) * H + threadIdx.x];
  __syncthreads();
  const int j = blockIdx.y * blockDim.x + threadIdx.x;
  if (j >= cols) return;
  float* out = scores + size_t(t) * ld;
  if (j > p) {
    out[j] = -INFINITY;
    return;
  }
  const uint8_t* row = paged_row(idx, row_slot[t], j);
  const float ks = *reinterpret_cast<const float*>(row + 128);
  float kv[128];
  for (int d = 0; d < 128; d += 4) e4m3x4_to_f32(*reinterpret_cast<const uint32_t*>(row + d), kv + d);
  float score = 0.0f;
  for (int h = 0; h < H; ++h) {
    float a = 0.0f;
    for (int d = 0; d < 128; ++d) a = fmaf(sq[h][d], kv[d], a);
    score = fmaf(fmaxf(a * ks, 0.0f), sw[h], score);
  }
  out[j] = score;
}

__device__ __forceinline__ uint32_t sort_key(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// One block per row: radix select of the k-th largest key (4 passes of 8 bits) over the row's valid scores
// [0, pos], then the keys above it and the ties at it by lowest index.
__global__ __launch_bounds__(256) void topk_kernel(const float* scores, int ld, const int32_t* pos, int k,
                                                   int32_t* idx) {
  __shared__ uint32_t hist[256];
  __shared__ uint32_t prefix_sel, need_sel, count_above;
  const int t = blockIdx.x, p = pos[t];
  if (p < k) return;
  const int n = p + 1;
  const float* row = scores + size_t(t) * ld;
  int32_t* out = idx + size_t(t) * k;
  uint32_t prefix = 0, need = uint32_t(k);
  for (int pass = 3; pass >= 0; --pass) {
    for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
    __syncthreads();
    const uint32_t mask_hi = pass == 3 ? 0u : (0xffffffffu << ((pass + 1) * 8));
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      const uint32_t key = sort_key(row[i]);
      if ((key & mask_hi) != (prefix & mask_hi)) continue;
      atomicAdd(&hist[(key >> (pass * 8)) & 0xffu], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      uint32_t cum = 0;
      int b = 255;
      for (; b > 0; --b) {
        if (cum + hist[b] >= need) break;
        cum += hist[b];
      }
      prefix_sel = prefix | (uint32_t(b) << (pass * 8));
      need_sel = need - cum;
    }
    __syncthreads();
    prefix = prefix_sel;
    need = need_sel;
    __syncthreads();
  }
  if (threadIdx.x == 0) count_above = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    if (sort_key(row[i]) > prefix) out[atomicAdd(&count_above, 1u)] = i;
  __syncthreads();
  if (threadIdx.x < 32) {
    const uint32_t base = count_above;
    uint32_t taken = 0;
    for (int i0 = 0; i0 < n && taken < need; i0 += 32) {
      const int i = i0 + int(threadIdx.x);
      const bool tie = i < n && sort_key(row[i]) == prefix;
      const uint64_t ballot = __ballot(tie);
      const uint32_t before = uint32_t(__popcll(ballot & ((1ull << threadIdx.x) - 1)));
      if (tie && taken + before < need) out[base + taken + before] = i;
      taken += uint32_t(__popcll(ballot));
    }
  }
}

// One block of 256 per row: thread (h = tid / 16, l = tid % 16). Keys 16 at a time: lane l scores key l of the tile
// for head h; then owns dims [16 l, 16 l + 16) of the head's output.
__global__ __launch_bounds__(256) void sparse_attn_kernel(const bf16* q, int ldq, const int32_t* row_slot,
                                                          const int32_t* pos, NcPaged kv, const int32_t* idx, int k,
                                                          bf16* out) {
  __shared__ float sq[16][256];
  __shared__ float sp[16][16];
  __shared__ const uint8_t* rows[16];
  const int t = blockIdx.x, tid = threadIdx.x, h = tid >> 4, l = tid & 15;
  const int p = pos[t], slot = row_slot[t];
  for (int i = tid; i < 16 * 256; i += 256) sq[i / 256][i % 256] = bf16_to_f32(q[size_t(t) * ldq + i]);
  const int nkeys = p < k ? p + 1 : k;
  const int32_t* kidx = idx + size_t(t) * k;
  float m = -INFINITY, lsum = 0.0f, acc[16];
  for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
  for (int k0 = 0; k0 < nkeys; k0 += 16) {
    __syncthreads();
    if (tid < 16) {
      const int kk = k0 + tid;
      rows[tid] = kk < nkeys ? paged_row(kv, slot, p < k ? kk : kidx[kk]) : nullptr;
    }
    __syncthreads();
    float s = -INFINITY;
    if (rows[l]) {
      const uint8_t* r = rows[l];
      const float* sc = reinterpret_cast<const float*>(r + 512);
      float a0 = 0.0f, a1 = 0.0f;
      for (int d = 0; d < 128; d += 4) {
        float kv4[4];
        e4m3x4_to_f32(*reinterpret_cast<const uint32_t*>(r + d), kv4);
        for (int i = 0; i < 4; ++i) a0 = fmaf(sq[h][d + i], kv4[i], a0);
        e4m3x4_to_f32(*reinterpret_cast<const uint32_t*>(r + 128 + d), kv4);
        for (int i = 0; i < 4; ++i) a1 = fmaf(sq[h][128 + d + i], kv4[i], a1);
      }
      s = (a0 * sc[0] + a1 * sc[1]) * 0.0625f;  // 256^-0.5
    }
    const float mt = half_max(s);
    const float mn = fmaxf(m, mt);
    const float corr = m == -INFINITY ? 0.0f : expf(m - mn);
    const float pr = s == -INFINITY ? 0.0f : expf(s - mn);
    lsum = lsum * corr + half_sum(pr);
    m = mn;
    sp[h][l] = pr;
    for (int i = 0; i < 16; ++i) acc[i] *= corr;
    __syncthreads();
    for (int kk = 0; kk < 16; ++kk) {
      const uint8_t* r = rows[kk];
      if (!r) break;
      const float pk = sp[h][kk];
      const float vs = reinterpret_cast<const float*>(r + 512)[2 + (l >= 8 ? 1 : 0)];
      for (int i = 0; i < 16; i += 4) {
        float v4[4];
        e4m3x4_to_f32(*reinterpret_cast<const uint32_t*>(r + 256 + l * 16 + i), v4);
        for (int c = 0; c < 4; ++c) acc[i + c] = fmaf(pk, v4[c] * vs, acc[i + c]);
      }
    }
  }
  const float inv = 1.0f / lsum;
  for (int i = 0; i < 16; ++i) out[size_t(t) * 4096 + h * 256 + l * 16 + i] = f32_to_bf16(acc[i] * inv);
}

// ---- MoE ----------------------------------------------------------------------------------------------------------

__global__ void moe_gather_fq_kernel(const bf16* x, int ldx, const int32_t* eidx, bf16* xa, int P, int K) {
  const int nb = K / 32;
  const size_t wid = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (wid >= size_t(P) * nb) return;
  const int p = int(wid / nb), b = int(wid % nb), lane = threadIdx.x & 31;
  const float v = bf16_to_f32(x[size_t(eidx[p]) * ldx + b * 32 + lane]);
  xa[size_t(p) * K + b * 32 + lane] = f32_to_bf16(mx_fq(v));
}

__global__ void moe_combine_kernel(const bf16* y, const int32_t* pidx, const float* ewt, bf16* out, int K, int dim) {
  const int t = blockIdx.x;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
      const int p = pidx[size_t(t) * K + j];
      acc += bf16_to_f32(y[size_t(p) * dim + d]) * ewt[p];
    }
    out[size_t(t) * dim + d] = f32_to_bf16(acc);
  }
}

__global__ void bf16_to_f32_kernel(const bf16* x, float* y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = bf16_to_f32(x[i]);
}

__global__ void gather_rows_kernel(const bf16* x, int ld, const int32_t* sel, bf16* rows, int dim) {
  const int i = blockIdx.x;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) rows[size_t(i) * dim + d] = x[size_t(sel[i]) * ld + d];
}

}  // namespace

void nc_wide_read(const bf16* X, int T, int dim, NcRead f, const bf16* w, float eps, bf16* out, int ldo, bf16* out_fq,
                  hipStream_t st) {
  if (dim > 4096 || dim % 32) throw std::runtime_error("nc_wide_read: dim");
  if (T <= 0) return;
  wide_read_kernel<<<T, 256, 0, st>>>(X, dim, f, w, eps, out, ldo, out_fq);
  UH_CHECK_LAUNCH();
}

void nc_wide_write(bf16* X, int T, int dim, const bf16* upd, int ldu, const bf16* upd2, int ldu2, NcWrite w,
                   hipStream_t st) {
  if (T <= 0) return;
  wide_write_kernel<<<T, 256, 0, st>>>(X, dim, upd, ldu, upd2, ldu2, w);
  UH_CHECK_LAUNCH();
}

void nc_fq32(const bf16* x, int ld, bf16* out, int ldo, int rows, int cols, hipStream_t st) {
  if (cols % 32) throw std::runtime_error("nc_fq32: cols % 32");
  const size_t waves = size_t(rows) * (cols / 32);
  if (!waves) return;
  fq32_kernel<<<cdiv(waves * 32, 256), 256, 0, st>>>(x, ld, out, ldo, rows, cols / 32);
  UH_CHECK_LAUNCH();
}

void nc_mxfp8_round_weight(bf16* w, const float* qs, int rows, int cols, hipStream_t st) {
  if (cols % 32) throw std::runtime_error("nc_mxfp8_round_weight: cols % 32");
  mxfp8_round_kernel<<<cdiv(size_t(rows) * cols, 256), 256, 0, st>>>(w, qs, rows, cols);
  UH_CHECK_LAUNCH();
}

void nc_relu2(bf16* x, int ld, int rows, int cols, float clamp, bool moe, bool fq, hipStream_t st) {
  if (cols % 32) throw std::runtime_error("nc_relu2: cols % 32");
  const size_t waves = size_t(rows) * (cols / 32);
  if (!waves) return;
  relu2_kernel<<<cdiv(waves * 32, 256), 256, 0, st>>>(x, ld, rows, cols / 32, clamp, moe, fq);
  UH_CHECK_LAUNCH();
}

void nc_layernorm(const bf16* x, int ldx, const bf16* w, const bf16* b, float eps, bf16* out, int ldo, int rows,
                  int dim, hipStream_t st) {
  if (rows <= 0) return;
  layernorm_kernel<<<rows, 256, 0, st>>>(x, ldx, w, b, eps, out, ldo, dim);
  UH_CHECK_LAUNCH();
}

void nc_gdp_conv(const bf16* x, int ldx, bf16* state, const bf16* w, bf16* y, const NcBatch& b, int C, hipStream_t st) {
  if (b.n <= 0) return;
  gdp_conv_kernel<<<dim3(cdiv(size_t(C), 256), b.n), 256, 0, st>>>(x, ldx, state, w, y, b, C);
  UH_CHECK_LAUNCH();
}

void nc_gdp_prep(const bf16* y, int C, const bf16* db, const float* a_log, const float* dt_bias, float* qn, float* kn,
                 float* eg, float* beta, int T, int H, int N, int K, hipStream_t st) {
  if (K != 128 || N > 4) throw std::runtime_error("nc_gdp_prep: K must be 128, N <= 4");
  if (T <= 0) return;
  gdp_prep_kernel<<<T * H, 128, 0, st>>>(y, C, db, a_log, dt_bias, qn, kn, eg, beta, H, N);
  UH_CHECK_LAUNCH();
}

void nc_gdp_recurrent(const float* qn, const float* kn, const float* eg, const float* beta, const bf16* y, int C,
                      int voff, float* state, bf16* o, const NcBatch& b, int H, int N, hipStream_t st) {
  if (N > 4) throw std::runtime_error("nc_gdp_recurrent: N <= 4");
  if (b.n <= 0) return;
  gdp_recurrent_kernel<128, 64><<<dim3(H, b.n), 64, 0, st>>>(qn, kn, eg, beta, y, C, voff, state, o, b, H, N);
  UH_CHECK_LAUNCH();
}

void nc_gated_norm(const bf16* o, const bf16* gate, int ldg, const bf16* w, float eps, bf16* out, int T, int H, int V,
                   hipStream_t st) {
  if (V % 32) throw std::runtime_error("nc_gated_norm: V % 32");
  if (T <= 0) return;
  gated_norm_kernel<<<T * H, V, 0, st>>>(o, gate, ldg, w, eps, out, H, V);
  UH_CHECK_LAUNCH();
}

void nc_kv_write(const bf16* x, int ldx, int koff, int voff, const int32_t* row_slot, const int32_t* pos, NcPaged kv,
                 int T, hipStream_t st) {
  if (T <= 0) return;
  kv_write_kernel<<<T, 128, 0, st>>>(x, ldx, koff, voff, row_slot, pos, kv);
  UH_CHECK_LAUNCH();
}

void nc_idx_k_write(const bf16* kw, int ldk, const bf16* w, const bf16* b, float eps, const int32_t* row_slot,
                    const int32_t* pos, NcPaged idx, int T, hipStream_t st) {
  if (T <= 0) return;
  idx_k_write_kernel<<<T, 128, 0, st>>>(kw, ldk, w, b, eps, row_slot, pos, idx);
  UH_CHECK_LAUNCH();
}

void nc_idx_q(const bf16* qi, const bf16* kw, int ldk, float* qf, float* wf, int T, int H, hipStream_t st) {
  if (T <= 0) return;
  const float wscale = float(1.0 / std::sqrt(128.0) / std::sqrt(double(H)));
  idx_q_kernel<<<T * H, 128, 0, st>>>(qi, kw, ldk, qf, wf, H, wscale);
  UH_CHECK_LAUNCH();
}

void nc_idx_scores(const float* qf, const float* wf, const int32_t* row_slot, const int32_t* pos, NcPaged idx,
                   float* scores, int ld, int cols, int T, int H, int topk, hipStream_t st) {
  if (H > 8) throw std::runtime_error("nc_idx_scores: H <= 8");
  if (T <= 0 || cols <= 0) return;
  idx_scores_kernel<<<dim3(T, cdiv(size_t(cols), 256)), 256, 0, st>>>(qf, wf, row_slot, pos, idx, scores, ld, cols, H,
                                                                      topk);
  UH_CHECK_LAUNCH();
}

void nc_topk(const float* scores, int ld, const int32_t* pos, int T, int k, int32_t* idx, hipStream_t st) {
  if (T <= 0) return;
  topk_kernel<<<T, 256, 0, st>>>(scores, ld, pos, k, idx);
  UH_CHECK_LAUNCH();
}

void nc_sparse_attn(const bf16* q, int ldq, const int32_t* row_slot, const int32_t* pos, NcPaged kv,
                    const int32_t* idx, int k, bf16* out, int T, hipStream_t st) {
  if (T <= 0) return;
  sparse_attn_kernel<<<T, 256, 0, st>>>(q, ldq, row_slot, pos, kv, idx, k, out);
  UH_CHECK_LAUNCH();
}

void nc_moe_gather_fq(const bf16* x, int ldx, const int32_t* eidx, bf16* xa, int P, int K, hipStream_t st) {
  const size_t waves = size_t(P) * (K / 32);
  if (!waves) return;
  moe_gather_fq_kernel<<<cdiv(waves * 32, 256), 256, 0, st>>>(x, ldx, eidx, xa, P, K);
  UH_CHECK_LAUNCH();
}

void nc_moe_combine(const bf16* y, const int32_t* pidx, const float* ewt, bf16* out, int T, int K, int dim,
                    hipStream_t st) {
  if (T <= 0) return;
  moe_combine_kernel<<<T, 256, 0, st>>>(y, pidx, ewt, out, K, dim);
  UH_CHECK_LAUNCH();
}

void nc_bf16_to_f32(const bf16* x, float* y, int n, hipStream_t st) {
  if (n <= 0) return;
  bf16_to_f32_kernel<<<cdiv(size_t(n), 256), 256, 0, st>>>(x, y, n);
  UH_CHECK_LAUNCH();
}

void nc_gather_rows(const bf16* x, int ld, const int32_t* sel, bf16* rows, int n, int dim, hipStream_t st) {
  if (n <= 0) return;
  gather_rows_kernel<<<n, 256, 0, st>>>(x, ld, sel, rows, dim);
  UH_CHECK_LAUNCH();
}

}  // namespace unholy::kernels
