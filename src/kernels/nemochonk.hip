// NemoChonk Nano kernels (kernels/nemochonk.hpp). Correctness first: each mirrors the oracle's arithmetic
// (tools/ref/nemochonk_oracle/run.py); the fast versions come after the forward is at the oracle's floor.
#include "kernels/nemochonk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "kernels/dev.hip.hpp"
#include "kernels/gemm_wmma.hpp"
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
__device__ __forceinline__ float mx_fq(float v) { return mxfp8_fq(v, mxfp8_scale_e8(warp_max(fabsf(v)))); }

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

// Vectorized versions for dim % 1024 == 0 (3072): 128 threads per row, thread i owning elements [8 (128 j + i), +8)
// for j < dim / 1024 (16-byte accesses; a 32-value block is 4 adjacent lanes). The same arithmetic per element.
__device__ __forceinline__ void unpack8(uint4 v, float* f) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) f[2 * i] = bf16_to_f32(uint16_t(w[i])), f[2 * i + 1] = bf16_to_f32(uint16_t(w[i] >> 16));
}
__device__ __forceinline__ uint4 pack8(const float* f) {
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) o[i] = uint32_t(f32_to_bf16(f[2 * i])) | (uint32_t(f32_to_bf16(f[2 * i + 1])) << 16);
  return uint4{o[0], o[1], o[2], o[3]};
}

template <int J>  // dim / 1024
__global__ __launch_bounds__(128) void wide_read_vec_kernel(const bf16* X, NcRead f, const bf16* w, float eps,
                                                            bf16* out, int ldo, bf16* out_fq) {
  constexpr int dim = J * 1024;
  __shared__ float red[32];
  const int t = blockIdx.x, tid = threadIdx.x;
  const bf16* x = X + size_t(t) * 3 * dim;
  float m[J][8], ss = 0.0f;
#pragma unroll
  for (int j = 0; j < J; ++j) {
    const int o = (128 * j + tid) * 8;
    float a[8], b[8], c[8];
    unpack8(*reinterpret_cast<const uint4*>(x + o), a);
    unpack8(*reinterpret_cast<const uint4*>(x + dim + o), b);
    unpack8(*reinterpret_cast<const uint4*>(x + 2 * dim + o), c);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = f.f[0] * a[i];
      v = fmaf(f.f[1], b[i], v);
      v = fmaf(f.f[2], c[i], v);
      v = round_bf16(v);
      m[j][i] = v;
      ss = fmaf(v, v, ss);
    }
  }
  const float r = rsqrtf(block_sum(ss, red) / float(dim) + eps);
#pragma unroll
  for (int j = 0; j < J; ++j) {
    const int o = (128 * j + tid) * 8;
    float wv[8], y[8];
    unpack8(*reinterpret_cast<const uint4*>(w + o), wv);
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      y[i] = round_bf16(m[j][i] * r * wv[i]);
      amax = fmaxf(amax, fabsf(y[i]));
    }
    *reinterpret_cast<uint4*>(out + size_t(t) * ldo + o) = pack8(y);
    if (out_fq) {
      amax = fmaxf(amax, xor_lane<1>(amax));
      amax = fmaxf(amax, xor_lane<2>(amax));
      const uint32_t e8 = mxfp8_scale_e8(amax);
#pragma unroll
      for (int i = 0; i < 8; ++i) y[i] = mxfp8_fq(y[i], e8);
      *reinterpret_cast<uint4*>(out_fq + size_t(t) * ldo + o) = pack8(y);
    }
  }
}

template <int J>
__global__ __launch_bounds__(128) void wide_write_vec_kernel(bf16* X, const bf16* upd, int ldu, const bf16* upd2,
                                                             int ldu2, NcWrite w) {
  constexpr int dim = J * 1024;
  const int t = blockIdx.x, tid = threadIdx.x;
  bf16* x = X + size_t(t) * 3 * dim;
#pragma unroll
  for (int j = 0; j < J; ++j) {
    const int o = (128 * j + tid) * 8;
    float u[8];
    unpack8(*reinterpret_cast<const uint4*>(upd + size_t(t) * ldu + o), u);
    if (upd2) {
      float u2[8];
      unpack8(*reinterpret_cast<const uint4*>(upd2 + size_t(t) * ldu2 + o), u2);
#pragma unroll
      for (int i = 0; i < 8; ++i) u[i] += u2[i];
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      uint4* px = reinterpret_cast<uint4*>(x + k * dim + o);
      float a[8];
      unpack8(*px, a);
#pragma unroll
      for (int i = 0; i < 8; ++i) a[i] = fmaf(u[i], w.wr[k], a[i] * w.ret[k]);
      *px = pack8(a);
    }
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

// The rounded weights (mxfp8_round_kernel) as e4m3 codes and their scales' f32 exponent bytes; bad counts the weights
// whose code x scale is not exactly the bf16 weight and the scales that are not normal powers of two.
__global__ void mxfp8_pack_kernel(const bf16* w, const float* qs, int rows, int cols, uint8_t* codes, uint8_t* scales,
                                  unsigned* bad) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size_t(rows) * cols) return;
  const size_t r = i / cols, c = i % cols;
  const float s = qs[r * (cols / 32) + c / 32], v = bf16_to_f32(w[i]);
  const uint32_t sb = __float_as_uint(s), e = sb >> 23;
  const uint8_t code = f32_to_e4m3(fminf(fmaxf(v / s, -448.0f), 448.0f));
  codes[i] = code;
  if (c % 32 == 0) scales[i / 32] = uint8_t(e);
  if ((sb & 0x807fffffu) != 0 || e == 0 || e == 255 || e4m3_to_f32(code) * s != v) atomicAdd(bad, 1u);
}

__global__ void relu2_kernel(bf16* x, int ld, int rows, int nb, float clamp, bool moe, bool fq) {
  const size_t wid = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (wid >= size_t(rows) * nb) return;
  const int r = int(wid / nb), b = int(wid % nb), lane = threadIdx.x & 31;
  bf16* p = x + size_t(r) * ld + b * 32 + lane;
  const float v = bf16_to_f32(*p);
  float c = clamp * fast_tanh(v / clamp);
  if (moe) c = round_bf16(c);
  c = fmaxf(c, 0.0f);
  float y = round_bf16(c * c);
  if (fq) y = mx_fq(y);
  *p = f32_to_bf16(y);
}

// The same, 8 values a lane (16-byte accesses): a 32-value block is 4 adjacent lanes, which share its maximum.
// Every lane of a wave runs (rows padded to whole waves read nothing and write nothing).
__global__ __launch_bounds__(256) void relu2_vec_kernel(bf16* x, int ld, int rows, int cols, float clamp, bool moe,
                                                        bool fq) {
  const int per_row = cols / 8;
  const size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const bool ok = g < size_t(rows) * per_row;
  const int r = ok ? int(g / per_row) : 0, c8 = ok ? int(g % per_row) * 8 : 0;
  uint4* p = reinterpret_cast<uint4*>(x + size_t(r) * ld + c8);
  const uint4 v = ok ? *p : uint4{0, 0, 0, 0};
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  float y[8], amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float xv = bf16_to_f32(uint16_t(w[i >> 1] >> ((i & 1) * 16)));
    float c = clamp * fast_tanh(xv / clamp);
    if (moe) c = round_bf16(c);
    c = fmaxf(c, 0.0f);
    y[i] = round_bf16(c * c);
    amax = fmaxf(amax, fabsf(y[i]));
  }
  if (fq) {
    amax = fmaxf(amax, xor_lane<1>(amax));
    amax = fmaxf(amax, xor_lane<2>(amax));
    const uint32_t e8 = mxfp8_scale_e8(amax);
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = mxfp8_fq(y[i], e8);
  }
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) o[i] = uint32_t(f32_to_bf16(y[2 * i])) | (uint32_t(f32_to_bf16(y[2 * i + 1])) << 16);
  if (ok) *p = uint4{o[0], o[1], o[2], o[3]};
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

__global__ void gdp_conv_kernel(const bf16* x, int ldx, bf16* state, const bf16* w, bf16* y, NcBatch b, int C,
                                NcBackup bak) {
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
    if (t < ch.save)
      for (int i = 0; i < 3; ++i)
        bak.conv[((size_t(ch.slot) * bak.rows + t) * 3 + i) * C + c] = f32_to_bf16(h[i]);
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

// One block per (head, 16 value rows, chunk): 4 lanes per value row, lane q holding state entries [32 q, 32 q + 32)
// of the row in registers (the delta rule updates each value row on its own); dot products are the 4 lanes'
// partial sums added over the quad. Tokens TT at a time through LDS, the next tile's q / k / v / gates loaded into
// registers while the current one is computed (the load latency would otherwise sit in every tile).
// LPR lanes per value row (4 or 8), each holding K / LPR of the row's state entries; a 64-thread block takes
// 64 / LPR value rows of one head.
template <int N, int LPR>
__global__ __launch_bounds__(64) void gdp_recurrent_kernel(const float* qn, const float* kn, const float* eg,
                                                           const float* beta, const bf16* y, int C, int voff,
                                                           float* state, bf16* o, NcBatch b, int H, NcBackup bak) {
  constexpr int K = 128, V = 64, ROWS = 64 / LPR, KQ = K / LPR, TT = 8;
  constexpr int QF4 = TT * K / 4 / 64, KF4 = TT * N * K / 4 / 64;  // float4 loads per thread and tile
  constexpr int NV = (TT * N * ROWS + 63) / 64;                   // value elements per thread and tile
  __shared__ float sq[TT][K], sk[TT][N][K], sb[TT][N], se[TT], sv[TT][N][ROWS];
  const int h = blockIdx.x / (V / ROWS), vg = blockIdx.x % (V / ROWS), tid = threadIdx.x;
  const int v = vg * ROWS + tid / LPR, q = tid % LPR;
  const NcChunk ch = b.c[blockIdx.y];
  float* sh = state + ((size_t(ch.slot) * H + h) * V + v) * K + q * KQ;
  float s[KQ];
#pragma unroll
  for (int d = 0; d < KQ; ++d) s[d] = ch.fresh ? 0.0f : sh[d];

  float4 rq[QF4], rk[KF4];
  float rv[NV], rg = 0.0f, rb[N];
  const auto load = [&](int t0) {
    const int m = min(TT, ch.n - t0);
#pragma unroll
    for (int j = 0; j < QF4; ++j) {
      const int f = tid + 64 * j, i = f / (K / 4), c = f % (K / 4);
      rq[j] = i < m ? reinterpret_cast<const float4*>(qn + (size_t(ch.t0 + t0 + i) * H + h) * K)[c] : float4{};
    }
#pragma unroll
    for (int j = 0; j < KF4; ++j) {
      const int f = tid + 64 * j, i = f / (N * K / 4), c = f % (N * K / 4);
      rk[j] = i < m ? reinterpret_cast<const float4*>(kn + (size_t(ch.t0 + t0 + i) * H + h) * N * K)[c] : float4{};
    }
#pragma unroll
    for (int j = 0; j < NV; ++j) {
      const int f = tid + 64 * j, i = f / (N * ROWS), n = (f / ROWS) % N, r = f % ROWS;
      rv[j] = f < TT * N * ROWS && i < m
                  ? bf16_to_f32(y[size_t(ch.t0 + t0 + i) * C + voff + size_t(h * N + n) * V + vg * ROWS + r])
                  : 0.0f;
    }
    if (tid < m) {
      const size_t t = size_t(ch.t0 + t0 + tid);
      rg = eg[t * H + h];
#pragma unroll
      for (int n = 0; n < N; ++n) rb[n] = beta[(t * H + h) * N + n];
    }
  };
  const auto store = [&]() {
#pragma unroll
    for (int j = 0; j < QF4; ++j) {
      const int f = tid + 64 * j;
      reinterpret_cast<float4*>(&sq[0][0])[f] = rq[j];
    }
#pragma unroll
    for (int j = 0; j < KF4; ++j) {
      const int f = tid + 64 * j;
      reinterpret_cast<float4*>(&sk[0][0][0])[f] = rk[j];
    }
#pragma unroll
    for (int j = 0; j < NV; ++j) {
      const int f = tid + 64 * j;
      if (f < TT * N * ROWS) (&sv[0][0][0])[f] = rv[j];
    }
    if (tid < TT) {
      se[tid] = rg;
#pragma unroll
      for (int n = 0; n < N; ++n) sb[tid][n] = rb[n];
    }
  };
  if (ch.n > 0) load(0);
  for (int t0 = 0; t0 < ch.n; t0 += TT) {
    const int m = min(TT, ch.n - t0);
    __syncthreads();
    store();
    __syncthreads();
    if (t0 + TT < ch.n) load(t0 + TT);
    for (int i = 0; i < m; ++i) {
      const size_t t = size_t(ch.t0 + t0 + i);
      const float e = se[i];
#pragma unroll
      for (int d = 0; d < KQ; ++d) s[d] *= e;
#pragma unroll
      for (int n = 0; n < N; ++n) {
        const float* kk = &sk[i][n][q * KQ];
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int d = 0; d < KQ; d += 2) {
          a0 = fmaf(s[d], kk[d], a0);
          a1 = fmaf(s[d + 1], kk[d + 1], a1);
        }
        float mem = a0 + a1;
        mem += xor_lane<1>(mem);
        mem += xor_lane<2>(mem);
        if constexpr (LPR == 8) mem += xor_lane<4>(mem);
        const float delta = (sv[i][n][tid / LPR] - mem) * sb[i][n];
#pragma unroll
        for (int d = 0; d < KQ; ++d) s[d] = fmaf(kk[d], delta, s[d]);
      }
      const float* qq = &sq[i][q * KQ];
      float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
      for (int d = 0; d < KQ; d += 2) {
        a0 = fmaf(s[d], qq[d], a0);
        a1 = fmaf(s[d + 1], qq[d + 1], a1);
      }
      float out = a0 + a1;
      out += xor_lane<1>(out);
      out += xor_lane<2>(out);
      if constexpr (LPR == 8) out += xor_lane<4>(out);
      if (q == 0) o[(t * H + h) * V + v] = f32_to_bf16(out);
      if (t0 + i < ch.save) {  // a verify chunk's state after this row
        float* bk = bak.rec + (((size_t(ch.slot) * bak.rows + t0 + i) * H + h) * V + v) * K + q * KQ;
#pragma unroll
        for (int d = 0; d < KQ; ++d) bk[d] = s[d];
      }
    }
  }
#pragma unroll
  for (int d = 0; d < KQ; ++d) sh[d] = s[d];
}

// The conv, the prep and the recurrence in one pass, from the projection's output x and the decay / beta logits: one
// block of 8 waves per (head, half of the 64 value rows). Waves 4-7 prepare tile k + 1 (TT tokens) while waves 0-3
// run tile k's recurrence, one barrier a tile, the LDS double-buffered. Preparing: wave w takes vector w (q, then the
// N keys), lane l its channels [4 l, 4 l + 4), and the value channel j of thread j < N x 32; the raw inputs load a tile
// ahead into registers and the conv's last 3 inputs stay there from tile to tile (from the conv state at the start);
// the conv (bf16(silu(.)), as nc_gdp_conv), then q / keys L2-normalized over the wave (fp32, eps 1e-6 inside the root;
// q times K^-0.5) and the gates (exp(-exp(A_log) softplus(d + dt_bias)), sigmoid(b)). The recurrence: 4 lanes a value
// row, gdp_recurrent_kernel's arithmetic. The conv state is not written here (gdp_conv_state_kernel, after: the two
// blocks of a head read the q / key part).
template <int N>
__global__ __launch_bounds__(256) void gdp_fused_kernel(const bf16* __restrict__ x, int ldx, int C, int voff,
                                                        const bf16* __restrict__ cstate, const bf16* __restrict__ cw,
                                                        const bf16* __restrict__ db, const float* __restrict__ a_log,
                                                        const float* __restrict__ dt_bias, float* state, bf16* o,
                                                        NcBatch b, int H, NcBackup bak) {
  constexpr int K = 128, V = 64, ROWS = 32, KQ = 32, TT = 8, NVEC = 1 + N;
  static_assert(NVEC <= 4 && N * ROWS <= 128, "gdp_fused_kernel: N <= 3");
  // [buffer][token][q, k_0 .. k_N-1][dim], normalized; dim e at (e % 32) * 4 + e / 32, so the 4 lanes of a value row
  // (each reading its own 32 dims) hit 4 different banks.
  __shared__ float sv4[2][TT][NVEC][K];
  __shared__ float sb[2][TT][N], se[2][TT], sv[2][TT][N][ROWS];
  const int h = blockIdx.x >> 1, vg = blockIdx.x & 1;
  const bool producer = threadIdx.x >= 128;
  const int tid = threadIdx.x & 127;
  const NcChunk ch = b.c[blockIdx.y];
  const int nt = (ch.n + TT - 1) / TT;

  // preparing waves
  const int qvec = tid >> 5, qd = (tid & 31) * 4;
  const int qcol = qvec == 0 ? h * K + qd : H * K + (h * N + qvec - 1) * K + qd;
  const int vn = tid / ROWS, vr = tid % ROWS;
  const int vcol = voff + (h * N + vn) * V + vg * ROWS + vr;
  const bool has_q = qvec < NVEC, has_v = tid < N * ROWS;
  float wq[4][4], wv[4], hq[3][4], hv[3];
  uint2 rq[TT];
  bf16 rv[TT];
  float rd = 0.0f, rb[N];
  const float al = -expf(a_log[h]), dtb = dt_bias[h];
  const int ldb = H + H * N;
  const auto load = [&](int k) {
    const int t0 = k * TT, m = min(TT, ch.n - t0);
#pragma unroll
    for (int i = 0; i < TT; ++i) {
      const bf16* row = x + size_t(ch.t0 + t0 + i) * ldx;
      rq[i] = has_q && i < m ? *reinterpret_cast<const uint2*>(row + qcol) : uint2{0, 0};
      rv[i] = has_v && i < m ? row[vcol] : bf16(0);
    }
    if (tid < m) {
      const size_t t = size_t(ch.t0 + t0 + tid);
      rd = bf16_to_f32(db[t * ldb + h]);
#pragma unroll
      for (int n = 0; n < N; ++n) rb[n] = bf16_to_f32(db[t * ldb + H + h * N + n]);
    }
  };
  const auto prepare = [&](int k) {
    const int buf = k & 1, m = min(TT, ch.n - k * TT);
#pragma unroll
    for (int i = 0; i < TT; ++i) {
      if (i >= m) break;
      if (has_q) {  // wave-uniform
        const float xt[4] = {bf16_to_f32(uint16_t(rq[i].x)), bf16_to_f32(uint16_t(rq[i].x >> 16)),
                             bf16_to_f32(uint16_t(rq[i].y)), bf16_to_f32(uint16_t(rq[i].y >> 16))};
        float y[4], ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float acc = wq[j][0] * hq[0][j];
          acc = fmaf(wq[j][1], hq[1][j], acc);
          acc = fmaf(wq[j][2], hq[2][j], acc);
          acc = fmaf(wq[j][3], xt[j], acc);
          y[j] = bf16_to_f32(f32_to_bf16(silu(acc)));
          ss = fmaf(y[j], y[j], ss);
          hq[0][j] = hq[1][j];
          hq[1][j] = hq[2][j];
          hq[2][j] = xt[j];
        }
        const float r = rsqrtf(warp_sum(ss) + 1e-6f) * (qvec == 0 ? 0.08838834764831845f : 1.0f);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int e = qd + j;
          sv4[buf][i][qvec][(e % 32) * 4 + e / 32] = y[j] * r;
        }
      }
      if (has_v) {
        const float xt = bf16_to_f32(rv[i]);
        float acc = wv[0] * hv[0];
        acc = fmaf(wv[1], hv[1], acc);
        acc = fmaf(wv[2], hv[2], acc);
        acc = fmaf(wv[3], xt, acc);
        sv[buf][i][vn][vr] = bf16_to_f32(f32_to_bf16(silu(acc)));
        hv[0] = hv[1];
        hv[1] = hv[2];
        hv[2] = xt;
      }
    }
    if (tid < m) {
      se[buf][tid] = expf(al * softplus(rd + dtb));
#pragma unroll
      for (int n = 0; n < N; ++n) sb[buf][tid][n] = sigm(rb[n]);
    }
  };

  // recurrence waves
  const int v = vg * ROWS + (tid >> 2), q = tid & 3;
  float* sh = state + ((size_t(ch.slot) * H + h) * V + v) * K + q * KQ;
  float s[KQ];
  const auto run = [&](int k) {
    const int buf = k & 1, t0 = k * TT, m = min(TT, ch.n - t0);
    for (int i = 0; i < m; ++i) {
      const size_t t = size_t(ch.t0 + t0 + i);
      const float e = se[buf][i];
#pragma unroll
      for (int d = 0; d < KQ; ++d) s[d] *= e;
#pragma unroll
      for (int n = 0; n < N; ++n) {
        const float* kk = &sv4[buf][i][1 + n][q];
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int d = 0; d < KQ; d += 2) {
          a0 = fmaf(s[d], kk[4 * d], a0);
          a1 = fmaf(s[d + 1], kk[4 * d + 4], a1);
        }
        float mem = a0 + a1;
        mem += xor_lane<1>(mem);
        mem += xor_lane<2>(mem);
        const float delta = (sv[buf][i][n][tid >> 2] - mem) * sb[buf][i][n];
#pragma unroll
        for (int d = 0; d < KQ; ++d) s[d] = fmaf(kk[4 * d], delta, s[d]);
      }
      const float* qq = &sv4[buf][i][0][q];
      float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
      for (int d = 0; d < KQ; d += 2) {
        a0 = fmaf(s[d], qq[4 * d], a0);
        a1 = fmaf(s[d + 1], qq[4 * d + 4], a1);
      }
      float out = a0 + a1;
      out += xor_lane<1>(out);
      out += xor_lane<2>(out);
      if (q == 0) o[(t * H + h) * V + v] = f32_to_bf16(out);
      if (t0 + i < ch.save) {
        float* bk = bak.rec + (((size_t(ch.slot) * bak.rows + t0 + i) * H + h) * V + v) * K + q * KQ;
#pragma unroll
        for (int d = 0; d < KQ; ++d) bk[d] = s[d];
      }
    }
  };

  if (producer) {
    const bf16* sc = cstate + size_t(ch.slot) * 3 * C;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int tap = 0; tap < 4; ++tap) wq[j][tap] = has_q ? bf16_to_f32(cw[size_t(qcol + j) * 4 + tap]) : 0.0f;
#pragma unroll
      for (int i = 0; i < 3; ++i) hq[i][j] = has_q && !ch.fresh ? bf16_to_f32(sc[size_t(i) * C + qcol + j]) : 0.0f;
    }
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) wv[tap] = has_v ? bf16_to_f32(cw[size_t(vcol) * 4 + tap]) : 0.0f;
#pragma unroll
    for (int i = 0; i < 3; ++i) hv[i] = has_v && !ch.fresh ? bf16_to_f32(sc[size_t(i) * C + vcol]) : 0.0f;
    if (nt > 0) {
      load(0);
      prepare(0);
      if (nt > 1) load(1);
    }
  } else {
#pragma unroll
    for (int d = 0; d < KQ; ++d) s[d] = ch.fresh ? 0.0f : sh[d];
  }
  __syncthreads();
  for (int k = 0; k < nt; ++k) {
    if (producer) {
      if (k + 1 < nt) {
        prepare(k + 1);
        if (k + 2 < nt) load(k + 2);
      }
    } else {
      run(k);
    }
    __syncthreads();
  }
  if (!producer)
#pragma unroll
    for (int d = 0; d < KQ; ++d) sh[d] = s[d];
}

// The conv state after a chunk (its last 3 inputs, with the old state when shorter) and the verify backups (the state
// after each of the first ch.save tokens), as gdp_conv_kernel leaves them: one thread per channel.
__global__ void gdp_conv_state_kernel(const bf16* x, int ldx, bf16* state, NcBatch b, int C, NcBackup bak) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const NcChunk ch = b.c[blockIdx.y];
  bf16* sc = state + size_t(ch.slot) * 3 * C;
  bf16 h[3];
  for (int i = 0; i < 3; ++i) h[i] = ch.fresh ? bf16(0) : sc[size_t(i) * C + c];
  const int sv = min(ch.save, ch.n);
  for (int t = 0; t < sv; ++t) {
    h[0] = h[1];
    h[1] = h[2];
    h[2] = x[size_t(ch.t0 + t) * ldx + c];
    for (int i = 0; i < 3; ++i) bak.conv[((size_t(ch.slot) * bak.rows + t) * 3 + i) * C + c] = h[i];
  }
  if (ch.n - sv >= 3) {
    for (int i = 0; i < 3; ++i) h[i] = x[size_t(ch.t0 + ch.n - 3 + i) * ldx + c];
  } else {
    for (int t = sv; t < ch.n; ++t) {
      h[0] = h[1];
      h[1] = h[2];
      h[2] = x[size_t(ch.t0 + t) * ldx + c];
    }
  }
  for (int i = 0; i < 3; ++i) sc[size_t(i) * C + c] = h[i];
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
                                                       const int32_t* row_slot, const int32_t* pos, NcPaged kv,
                                                       bool bf16_rows, bool fq8) {
  const int t = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int part = w >> 1, group = w & 1;
  const bf16* src = x + size_t(t) * ldx + (part ? voff : koff) + group * 128 + lane * 4;
  if (bf16_rows && !fq8) {  // [K bf16 256][V bf16 256], as computed
    bf16* dst = reinterpret_cast<bf16*>(paged_row(kv, row_slot[t], pos[t])) + part * 256 + group * 128 + lane * 4;
    for (int i = 0; i < 4; ++i) dst[i] = src[i];
    return;
  }
  float v[4], amax = 0.0f;
  for (int i = 0; i < 4; ++i) {
    v[i] = bf16_to_f32(src[i]);
    amax = fmaxf(amax, fabsf(v[i]));
  }
  amax = warp_max(amax);
  const float scale = pow2_up(amax / 448.0f);
  const float inv = scale == 0.0f ? 0.0f : 1.0f / scale;
  uint8_t* row = paged_row(kv, row_slot[t], pos[t]);
  if (bf16_rows) {  // the fp8 values (e4m3 times the power-of-two scale), stored exactly as bf16
    bf16* dst = reinterpret_cast<bf16*>(row) + part * 256 + group * 128 + lane * 4;
    for (int i = 0; i < 4; ++i)
      dst[i] = f32_to_bf16(e4m3_to_f32(f32_to_e4m3(fminf(fmaxf(v[i] * inv, -448.0f), 448.0f))) * scale);
    return;
  }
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
  if (int(threadIdx.x) < H) sw[threadIdx.x] = wf[size_t(t) * H + threadIdx.x];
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

typedef float float8_t __attribute__((ext_vector_type(8)));
typedef _Float16 nc_half16_t __attribute__((ext_vector_type(16)));
typedef _Float16 nc_half8_t __attribute__((ext_vector_type(8)));

// The indexer's scores on WMMA (gfx11), for prefill-sized row blocks: a block of 4 waves per (32 query rows, 512
// keys), wave w the 16-key tiles w, w + 4, .. of the block's keys up to its rows' last position. The rows' queries
// (e4m3 values, exact in fp16) in LDS [row group][head][row][dim]; each lane reads half its key's 128 fp8 codes,
// moves them into fp16 fields (code x 2^-8 exactly, subnormals included, as e4m3x4_to_f32) and takes the other half
// from the lane 16 away (permlanex16); per tile 2 row groups x H heads x 8 k steps of f16 WMMA (fp32 sums of exact
// products, in WMMA's order), then score = sum over heads of relu(a ks) w_h in head order as idx_scores_kernel.
// Only [0, pos] of a row is written (all nc_topk reads). A block whose rows are not all of one slot (a batch's
// chunk boundary) takes them one at a time, as idx_scores_kernel.
template <int H>
__global__ __launch_bounds__(128) void idx_scores_wmma_kernel(const float* qf, const float* wf, const int32_t* row_slot,
                                                              const int32_t* pos, NcPaged idx, float* scores, int ld,
                                                              int T, int topk) {
#if defined(UH_GFX11)
  constexpr int R = 32, G = R / 16, QS = 128 + 8, TPW = 8, KB = 4 * TPW * 16;
  __shared__ alignas(16) _Float16 sq[G][H][16][QS];
  __shared__ float sw[R][H];
  __shared__ int sp[R];
  __shared__ int info[2];  // the rows' last position needing scores (-1: none); 1 when the rows' slots differ
  const int r0 = blockIdx.y * R, kb0 = blockIdx.x * KB, tid = threadIdx.x;
  const int wave = tid >> 5, lane = tid & 31, bc = lane & 15, bh = lane >> 4;
  const int nr = min(R, T - r0);
  if (tid == 0) info[0] = -1, info[1] = 0;
  __syncthreads();
  if (tid < R) {
    const int p = tid < nr ? pos[r0 + tid] : -1;
    sp[tid] = p >= topk ? p : -1;
    if (p >= topk) atomicMax(&info[0], p);
    if (tid < nr && row_slot[r0 + tid] != row_slot[r0]) atomicOr(&info[1], 1);
  }
  __syncthreads();
  const int pmax = info[0];
  if (pmax < kb0) return;
  for (int i = tid; i < R * H * 32; i += 128) {
    const int r = i / (H * 32), h = (i / 32) % H, d4 = (i % 32) * 4;
    const float4 v = r < nr ? *reinterpret_cast<const float4*>(qf + (size_t(r0 + r) * H + h) * 128 + d4)
                            : float4{0.0f, 0.0f, 0.0f, 0.0f};
    _Float16* dst = &sq[r / 16][h][r % 16][d4];
    dst[0] = _Float16(v.x), dst[1] = _Float16(v.y), dst[2] = _Float16(v.z), dst[3] = _Float16(v.w);
  }
  for (int i = tid; i < R * H; i += 128) sw[i / H][i % H] = i / H < nr ? wf[size_t(r0) * H + i] : 0.0f;
  __syncthreads();
  if (info[1]) {  // mixed slots: per row, as idx_scores_kernel
    for (int r = 0; r < nr; ++r) {
      const int p = sp[r];
      for (int j = kb0 + tid; j < min(kb0 + KB, p + 1); j += 128) {
        const uint8_t* row = paged_row(idx, row_slot[r0 + r], j);
        const float ks = *reinterpret_cast<const float*>(row + 128);
        float kv[128];
        for (int d = 0; d < 128; d += 4) e4m3x4_to_f32(*reinterpret_cast<const uint32_t*>(row + d), kv + d);
        float score = 0.0f;
        for (int h = 0; h < H; ++h) {
          float a = 0.0f;
          for (int d = 0; d < 128; ++d) a = fmaf(float(sq[r / 16][h][r % 16][d]), kv[d], a);
          score = fmaf(fmaxf(a * ks, 0.0f), sw[r][h], score);
        }
        scores[size_t(r0 + r) * ld + j] = score;
      }
    }
    return;
  }
  const int slot = row_slot[r0];
  for (int tt = 0; tt < TPW; ++tt) {
    const int j0 = kb0 + (tt * 4 + wave) * 16;
    if (j0 > pmax) break;
    const int j = j0 + bc;
    uint4 kb[4] = {};
    float ks = 0.0f;
    if (j <= pmax) {
      const uint8_t* row = paged_row(idx, slot, j);
#pragma unroll
      for (int q = 0; q < 4; ++q) kb[q] = *reinterpret_cast<const uint4*>(row + 64 * bh + 16 * q);
      ks = *reinterpret_cast<const float*>(row + 128);
    }
    // the lane's half of the codes as fp16 pairs (code x 2^-8), then both halves: hv[0] dims 0-63, hv[1] 64-127
    uint32_t mine[32], hv[2][32];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t w4[4] = {kb[q].x, kb[q].y, kb[q].z, kb[q].w};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint32_t w = w4[c];
        const uint32_t lo = (w & 0xffu) | ((w & 0xff00u) << 8), hi = ((w >> 16) & 0xffu) | ((w >> 8) & 0xff0000u);
        mine[q * 8 + c * 2] = ((lo & 0x00800080u) << 8) | ((lo & 0x007f007fu) << 7);
        mine[q * 8 + c * 2 + 1] = ((hi & 0x00800080u) << 8) | ((hi & 0x007f007fu) << 7);
      }
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const uint32_t o = __builtin_amdgcn_permlanex16(mine[i], mine[i], 0x76543210u, 0xfedcba98u, false, false);
      hv[0][i] = bh ? o : mine[i];
      hv[1][i] = bh ? mine[i] : o;
    }
    float8_t acc[G][H];
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
      for (int h = 0; h < H; ++h)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[g][h][e] = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t* hb = &hv[k >> 2][(k & 3) * 8];
      const uint4 b0 = {hb[0], hb[1], hb[2], hb[3]}, b1 = {hb[4], hb[5], hb[6], hb[7]};
      const nc_half16_t bv = __builtin_shufflevector(__builtin_bit_cast(nc_half8_t, b0), __builtin_bit_cast(nc_half8_t, b1),
                                                     0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
#pragma unroll
      for (int g = 0; g < G; ++g)
#pragma unroll
        for (int h = 0; h < H; ++h) {
          const _Float16* pa = &sq[g][h][bc][k * 16];
          const nc_half8_t a0 = *reinterpret_cast<const nc_half8_t*>(pa), a1 = *reinterpret_cast<const nc_half8_t*>(pa + 8);
          const nc_half16_t av = __builtin_shufflevector(a0, a1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
          acc[g][h] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(av, bv, acc[g][h]);
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int r = g * 16 + 2 * e + bh, p = sp[r];
        if (j > p) continue;
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < H; ++h) score = fmaf(fmaxf(acc[g][h][e] * 256.0f * ks, 0.0f), sw[r][h], score);
        scores[size_t(r0 + r) * ld + j] = score;
      }
  }
#endif
}

__device__ __forceinline__ uint32_t sort_key(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Exclusive scan of v over the block's threads in thread order; total: the sum over the block. Two barriers (wsum
// reusable on return).
template <int NT>
__device__ __forceinline__ uint32_t block_exclusive_scan(uint32_t v, uint32_t* wsum, uint32_t& total) {
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  uint32_t incl = v;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t o = __shfl_up(incl, off);
    if (lane >= off) incl += o;
  }
  if (lane == 31) wsum[wave] = incl;
  __syncthreads();
  uint32_t before = 0;
  total = 0;
#pragma unroll
  for (int w = 0; w < NT / 32; ++w) {
    const uint32_t s = wsum[w];
    if (w < wave) before += s;
    total += s;
  }
  __syncthreads();
  return before + incl - v;
}

// The bin holding the need-th largest count of hist [NB] counted from the top: bin and the count above it, to every
// thread. Thread j sums bins [NB - (j + 1) NB / NT, NB - j NB / NT) (the top first), a scan finds the crossing.
template <int NT, int NB>
__device__ __forceinline__ void select_bin(const uint32_t* hist, uint32_t need, uint32_t* wsum, uint32_t* out,
                                           uint32_t& bin, uint32_t& above) {
  constexpr int PER = NB / NT;
  const int hi = NB - int(threadIdx.x) * PER;  // bins [hi - PER, hi)
  uint32_t s = 0;
#pragma unroll
  for (int j = 1; j <= PER; ++j) s += hist[hi - j];
  uint32_t total;
  const uint32_t before = block_exclusive_scan<NT>(s, wsum, total);
  if (before < need && before + s >= need) {
    uint32_t cum = before;
    for (int j = 1; j <= PER; ++j) {
      const uint32_t h = hist[hi - j];
      if (cum + h >= need) {
        out[0] = uint32_t(hi - j);
        out[1] = cum;
        break;
      }
      cum += h;
    }
  }
  __syncthreads();
  bin = out[0];
  above = out[1];
  __syncthreads();
}

// One block per row: the top k (<= 2048) of the row's valid scores [0, pos], ties at the k-th by lowest index, in a
// fixed order: the keys above the k-th's 12-bit bin in index order, then the picks from that bin in index order (so
// two runs give the same list, and attention sums in the same order).
// Pass 1: a histogram of the keys' top 12 bits. Pass 2: the keys above the k-th's bin straight to idx (an ordered
// compaction: per-thread counts, a block scan), the bin's own keys with their indices to LDS. Then the bin's k-th by
// two 10-bit radix passes over LDS and its picks. A bin too full for LDS (many equal or near-equal scores) takes those
// two passes and the picks over the row instead. Each thread reads 16 consecutive scores a turn (four 16-byte loads in
// flight): the row is read twice, at the memory's speed rather than its latency.
constexpr int kTopkThreads = 256, kTopkPerThread = 16, kTopkCap = 3072;

__global__ __launch_bounds__(kTopkThreads) void topk_kernel(const float* scores, int ld, const int32_t* pos, int k,
                                                            int32_t* idx) {
  constexpr int NT = kTopkThreads, V = kTopkPerThread, TILE = NT * V, CAP = kTopkCap;
  __shared__ union {
    uint32_t hist[4096];
    struct {
      uint32_t key[CAP];
      int32_t at[CAP];
    } cand;
  } sm;
  __shared__ uint32_t rh[1024];
  __shared__ uint32_t wsum[NT / 32];
  __shared__ uint32_t sel[2];
  const int t = blockIdx.x, p = pos[t], tid = threadIdx.x;
  if (p < k) return;
  const int n = p + 1;
  const float* row = scores + size_t(t) * ld;
  int32_t* out = idx + size_t(t) * k;
  // the thread's 16 scores of the tile at e0 (keys of invalid positions 0: never counted, never picked)
  const auto load = [&](int e0, uint32_t (&key)[V]) {
    const int e = e0 + tid * V;
#pragma unroll
    for (int u = 0; u < V / 4; ++u) {
      float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
      if (e + 4 * u < n) v = *reinterpret_cast<const float4*>(row + e + 4 * u);  // ld: a multiple of 64
      key[4 * u] = e + 4 * u < n ? sort_key(v.x) : 0u;
      key[4 * u + 1] = e + 4 * u + 1 < n ? sort_key(v.y) : 0u;
      key[4 * u + 2] = e + 4 * u + 2 < n ? sort_key(v.z) : 0u;
      key[4 * u + 3] = e + 4 * u + 3 < n ? sort_key(v.w) : 0u;
    }
  };
  for (int i = tid; i < 4096; i += NT) sm.hist[i] = 0;
  __syncthreads();
  for (int e0 = 0; e0 < n; e0 += TILE) {  // pass 1
    uint32_t key[V];
    load(e0, key);
#pragma unroll
    for (int j = 0; j < V; ++j)
      if (key[j]) atomicAdd(&sm.hist[key[j] >> 20], 1u);
  }
  __syncthreads();
  uint32_t b, above;
  select_bin<NT, 4096>(sm.hist, uint32_t(k), wsum, sel, b, above);
  const uint32_t in_bin = sm.hist[b];
  __syncthreads();  // hist read: its space becomes the candidates'
  const bool fits = in_bin <= uint32_t(CAP);
  // pass 2: above the bin -> out [0, above) in index order; the bin -> the candidates in index order (if they fit)
  uint32_t base_a = 0, base_c = 0;
  for (int e0 = 0; e0 < n; e0 += TILE) {
    uint32_t key[V];
    load(e0, key);
    uint32_t na = 0, nc = 0;
#pragma unroll
    for (int j = 0; j < V; ++j) {
      const uint32_t d = key[j] >> 20;
      na += key[j] && d > b;
      nc += key[j] && d == b;
    }
    uint32_t total;
    const uint32_t ex = block_exclusive_scan<NT>(na | (nc << 16), wsum, total);
    uint32_t oa = base_a + (ex & 0xffffu), oc = base_c + (ex >> 16);
    const int e = e0 + tid * V;
#pragma unroll
    for (int j = 0; j < V; ++j) {
      if (!key[j]) continue;
      const uint32_t d = key[j] >> 20;
      if (d > b) out[oa++] = e + j;
      else if (d == b) {
        if (fits) sm.cand.key[oc] = key[j], sm.cand.at[oc] = e + j;
        ++oc;
      }
    }
    base_a += total & 0xffffu;
    base_c += total >> 16;
  }
  __syncthreads();
  // the k-th within the bin: bits 19..10, then 9..0
  const uint32_t need = uint32_t(k) - above;
  uint32_t d1, above1, d2, above2;
  for (int i = tid; i < 1024; i += NT) rh[i] = 0;
  __syncthreads();
  if (fits) {
    for (uint32_t i = tid; i < in_bin; i += NT) atomicAdd(&rh[(sm.cand.key[i] >> 10) & 1023u], 1u);
  } else {
    for (int e0 = 0; e0 < n; e0 += TILE) {
      uint32_t key[V];
      load(e0, key);
#pragma unroll
      for (int j = 0; j < V; ++j)
        if (key[j] && (key[j] >> 20) == b) atomicAdd(&rh[(key[j] >> 10) & 1023u], 1u);
    }
  }
  __syncthreads();
  select_bin<NT, 1024>(rh, need, wsum, sel, d1, above1);
  for (int i = tid; i < 1024; i += NT) rh[i] = 0;
  __syncthreads();
  const uint32_t hi22 = (b << 10) | d1;
  if (fits) {
    for (uint32_t i = tid; i < in_bin; i += NT)
      if ((sm.cand.key[i] >> 10) == hi22) atomicAdd(&rh[sm.cand.key[i] & 1023u], 1u);
  } else {
    for (int e0 = 0; e0 < n; e0 += TILE) {
      uint32_t key[V];
      load(e0, key);
#pragma unroll
      for (int j = 0; j < V; ++j)
        if (key[j] && (key[j] >> 10) == hi22) atomicAdd(&rh[key[j] & 1023u], 1u);
    }
  }
  __syncthreads();
  select_bin<NT, 1024>(rh, need - above1, wsum, sel, d2, above2);
  const uint32_t kth = (hi22 << 10) | d2, ties = need - above1 - above2;  // take the first `ties` keys equal to kth
  // the bin's picks -> out [above, k) in index order: keys above kth, and the first `ties` equal to it
  uint32_t base_o = above, base_t = 0;
  const auto emit = [&](const uint32_t (&key)[V], const int32_t (&at)[V]) {
    uint32_t ng = 0, ne = 0;
#pragma unroll
    for (int j = 0; j < V; ++j) {
      ng += key[j] > kth && (key[j] >> 20) == b;
      ne += key[j] == kth;
    }
    uint32_t total;
    const uint32_t ex = block_exclusive_scan<NT>(ng | (ne << 16), wsum, total);
    const uint32_t tie_before = base_t + (ex >> 16);  // ties at lower indices
    uint32_t o = base_o + (ex & 0xffffu) + min(ex >> 16, ties > base_t ? ties - base_t : 0u), r = tie_before;
#pragma unroll
    for (int j = 0; j < V; ++j) {
      if (key[j] > kth && (key[j] >> 20) == b) out[o++] = at[j];
      else if (key[j] == kth) {
        if (r < ties) out[o++] = at[j];
        ++r;
      }
    }
    const uint32_t te = total >> 16;
    base_o += (total & 0xffffu) + min(te, ties > base_t ? ties - base_t : 0u);
    base_t += te;
  };
  if (fits) {
    for (uint32_t c0 = 0; c0 < in_bin; c0 += TILE) {
      uint32_t key[V];
      int32_t at[V];
#pragma unroll
      for (int j = 0; j < V; ++j) {
        const uint32_t i = c0 + uint32_t(tid * V + j);
        key[j] = i < in_bin ? sm.cand.key[i] : 0u;
        at[j] = i < in_bin ? sm.cand.at[i] : 0;
      }
      emit(key, at);
    }
  } else {
    for (int e0 = 0; e0 < n && base_o < uint32_t(k); e0 += TILE) {
      uint32_t key[V];
      int32_t at[V];
      load(e0, key);
#pragma unroll
      for (int j = 0; j < V; ++j) at[j] = e0 + tid * V + j;
      emit(key, at);
    }
  }
}

// One block of 256 per row: thread (h = tid / 16, l = tid % 16). Keys 16 at a time: lane l scores key l of the tile
// for head h; then owns dims [16 l, 16 l + 16) of the head's output.
// With gridDim.y = S > 1 (decode-sized steps), block (t, s) takes the s-th slice of the row's keys and writes its
// softmax state (max, sum, unnormalized output) to part; sparse_attn_combine_kernel merges the slices.
__global__ __launch_bounds__(256) void sparse_attn_kernel(const bf16* q, int ldq, const int32_t* row_slot,
                                                          const int32_t* pos, NcPaged kv, const int32_t* idx, int k,
                                                          bf16* out, float* part, bool bf16_rows) {
  __shared__ float sq[16][256];
  __shared__ float sp[16][16];
  __shared__ const uint8_t* rows[16];
  const int t = blockIdx.x, tid = threadIdx.x, h = tid >> 4, l = tid & 15;
  const int p = pos[t], slot = row_slot[t];
  for (int i = tid; i < 16 * 256; i += 256) sq[i / 256][i % 256] = bf16_to_f32(q[size_t(t) * ldq + i]);
  const int total = p < k ? p + 1 : k, S = gridDim.y, sl = blockIdx.y;
  const int per = (total + S - 1) / S, kbeg = min(total, sl * per), nkeys = min(total, kbeg + per);
  const int32_t* kidx = idx + size_t(t) * k;
  float m = -INFINITY, lsum = 0.0f, acc[16];
  for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
  for (int k0 = kbeg; k0 < nkeys; k0 += 16) {
    __syncthreads();
    if (tid < 16) {
      const int kk = k0 + tid;
      rows[tid] = kk < nkeys ? paged_row(kv, slot, p < k ? kk : kidx[kk]) : nullptr;
    }
    __syncthreads();
    float s = -INFINITY;
    if (rows[l] && bf16_rows) {
      const bf16* r = reinterpret_cast<const bf16*>(rows[l]);
      float a0 = 0.0f, a1 = 0.0f;
      for (int d = 0; d < 256; d += 2) {
        a0 = fmaf(sq[h][d], bf16_to_f32(r[d]), a0);
        a1 = fmaf(sq[h][d + 1], bf16_to_f32(r[d + 1]), a1);
      }
      s = (a0 + a1) * 0.0625f;
    } else if (rows[l]) {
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
      if (bf16_rows) {
        const bf16* vr = reinterpret_cast<const bf16*>(r) + 256 + l * 16;
        for (int i = 0; i < 16; ++i) acc[i] = fmaf(pk, bf16_to_f32(vr[i]), acc[i]);
        continue;
      }
      const float vs = reinterpret_cast<const float*>(r + 512)[2 + (l >= 8 ? 1 : 0)];
      for (int i = 0; i < 16; i += 4) {
        float v4[4];
        e4m3x4_to_f32(*reinterpret_cast<const uint32_t*>(r + 256 + l * 16 + i), v4);
        for (int c = 0; c < 4; ++c) acc[i + c] = fmaf(pk, v4[c] * vs, acc[i + c]);
      }
    }
  }
  if (S > 1) {  // [t][s][h]: max, sum, then 256 dims
    float* pp = part + ((size_t(t) * S + sl) * 16 + h) * 258;
    if (l == 0) pp[0] = m, pp[1] = lsum;
    for (int i = 0; i < 16; ++i) pp[2 + l * 16 + i] = acc[i];
    return;
  }
  const float inv = 1.0f / lsum;
  for (int i = 0; i < 16; ++i) out[size_t(t) * 4096 + h * 256 + l * 16 + i] = f32_to_bf16(acc[i] * inv);
}

// One block of 256 per (row, head): the S slices' softmax states merged.
__global__ __launch_bounds__(256) void sparse_attn_combine_kernel(const float* part, int S, bf16* out) {
  const int t = blockIdx.x / 16, h = blockIdx.x % 16, d = threadIdx.x;
  const float* pp = part + (size_t(t) * S * 16 + h) * 258;
  float mx = -INFINITY;
  for (int s = 0; s < S; ++s) mx = fmaxf(mx, pp[size_t(s) * 16 * 258]);
  float l = 0.0f, a = 0.0f;
  for (int s = 0; s < S; ++s) {
    const float* q = pp + size_t(s) * 16 * 258;
    if (q[0] == -INFINITY) continue;  // an empty slice
    const float c = expf(q[0] - mx);
    l = fmaf(q[1], c, l);
    a = fmaf(q[2 + d], c, a);
  }
  out[size_t(t) * 4096 + h * 256 + d] = f32_to_bf16(a / l);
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

__global__ __launch_bounds__(256) void moe_gather_fq_vec_kernel(const bf16* x, int ldx, const int32_t* eidx, bf16* xa,
                                                                int P, int K) {
  const size_t g = size_t(blockIdx.x) * blockDim.x + threadIdx.x;  // a lane per 8 values; 4 lanes a 32-block
  const int per = K / 8;
  const bool ok = g < size_t(P) * per;
  const int p = ok ? int(g / per) : 0, c8 = ok ? int(g % per) * 8 : 0;
  float v[8];
  unpack8(ok ? *reinterpret_cast<const uint4*>(x + size_t(eidx[p]) * ldx + c8) : uint4{0, 0, 0, 0}, v);
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
  amax = fmaxf(amax, xor_lane<1>(amax));
  amax = fmaxf(amax, xor_lane<2>(amax));
  const uint32_t e8 = mxfp8_scale_e8(amax);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = mxfp8_fq(v[i], e8);
  if (ok) *reinterpret_cast<uint4*>(xa + size_t(p) * K + c8) = pack8(v);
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

// ---- dense GEMM (gfx11) --------------------------------------------------------------------------------------------

typedef __bf16 bf16x8_t __attribute__((ext_vector_type(8)));
typedef __bf16 bf16x16_t __attribute__((ext_vector_type(16)));

// Block tile TM x TN, waves of WM x WN (WM / 16 x WN / 16 WMMA accumulators), K slabs of KS bf16 double-buffered in
// LDS with the next slab prefetched in registers, one barrier per slab. Every output is one WMMA chain over K in
// 16-wide steps from zero, whatever the tiling: every configuration gives the same bits.
template <typename TOut, int TM, int TN, int WM, int WN, int KS>
__global__ __launch_bounds__((TM / WM) * (TN / WN) * 32) void gemm_kernel(const bf16* __restrict__ A, int lda,
                                                                           const bf16* __restrict__ W,
                                                                           TOut* __restrict__ C, int ldc, int M, int N,
                                                                           int K, int GM) {
#if defined(UH_GFX11)
  constexpr int NW = (TM / WM) * (TN / WN), NT = NW * 32, STR = KS + 8, FM = WM / 16, FN = WN / 16;
  constexpr int CPR = KS / 8;                    // uint4 chunks per row of a slab
  constexpr int LA = TM * CPR / NT, LW = TN * CPR / NT;  // chunks per thread
  static_assert(LA * NT == TM * CPR && LW * NT == TN * CPR, "slab loads must divide evenly");
  __shared__ alignas(16) uint16_t sA[2][TM * STR];
  __shared__ alignas(16) uint16_t sW[2][TN * STR];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int wm = wave / (TN / WN), wn = wave % (TN / WN);
  // Block order: groups of GM M-tiles, the N tiles inside a group (gemm_group()).
  const int nm = (M + TM - 1) / TM, nn = (N + TN - 1) / TN, bid = blockIdx.x;
  const int first = bid / (GM * nn) * GM, gm = min(GM, nm - first), within = bid % (GM * nn);
  const int m0 = (first + within % gm) * TM, n0 = (within / gm) * TN;
  uint4 ra[LA], rw[LW];
  const auto gload = [&](int k0) {
#pragma unroll
    for (int j = 0; j < LA; ++j) {
      const int f = tid + NT * j, r = f / CPR, c = (f % CPR) * 8;
      ra[j] = m0 + r < M ? *reinterpret_cast<const uint4*>(A + size_t(m0 + r) * lda + k0 + c) : uint4{0, 0, 0, 0};
    }
#pragma unroll
    for (int j = 0; j < LW; ++j) {
      const int f = tid + NT * j, r = f / CPR, c = (f % CPR) * 8;
      rw[j] = n0 + r < N ? *reinterpret_cast<const uint4*>(W + size_t(n0 + r) * K + k0 + c) : uint4{0, 0, 0, 0};
    }
  };
  const auto sstore = [&](int b) {
#pragma unroll
    for (int j = 0; j < LA; ++j) {
      const int f = tid + NT * j;
      *reinterpret_cast<uint4*>(&sA[b][(f / CPR) * STR + (f % CPR) * 8]) = ra[j];
    }
#pragma unroll
    for (int j = 0; j < LW; ++j) {
      const int f = tid + NT * j;
      *reinterpret_cast<uint4*>(&sW[b][(f / CPR) * STR + (f % CPR) * 8]) = rw[j];
    }
  };
  float8_t acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;
  const int nk = K / KS;
  gload(0);
  sstore(0);
  __syncthreads();
  for (int kt = 0; kt < nk; ++kt) {
    const int b = kt & 1;
    if (kt + 1 < nk) gload((kt + 1) * KS);
#pragma unroll
    for (int kk = 0; kk < KS; kk += 16) {
      bf16x16_t bv[FN];
#pragma unroll
      for (int j = 0; j < FN; ++j) {
        const uint16_t* pb = &sW[b][(wn * WN + j * 16 + (lane & 15)) * STR + kk];
        const bf16x8_t b0 = *reinterpret_cast<const bf16x8_t*>(pb), b1 = *reinterpret_cast<const bf16x8_t*>(pb + 8);
        bv[j] = __builtin_shufflevector(b0, b1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
      }
#pragma unroll
      for (int i = 0; i < FM; ++i) {
        const uint16_t* pa = &sA[b][(wm * WM + i * 16 + (lane & 15)) * STR + kk];
        const bf16x8_t a0 = *reinterpret_cast<const bf16x8_t*>(pa), a1 = *reinterpret_cast<const bf16x8_t*>(pa + 8);
        const bf16x16_t av = __builtin_shufflevector(a0, a1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
#pragma unroll
        for (int j = 0; j < FN; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(av, bv[j], acc[i][j]);
      }
    }
    if (kt + 1 < nk) sstore(b ^ 1);
    __syncthreads();
  }
#pragma unroll
  for (int j = 0; j < FN; ++j) {
    const int n = n0 + wn * WN + j * 16 + (lane & 15);
    if (n >= N) continue;
#pragma unroll
    for (int i = 0; i < FM; ++i)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int m = m0 + wm * WM + i * 16 + 2 * e + (lane >> 4);
        if (m < M) {
          if constexpr (sizeof(TOut) == 2) C[size_t(m) * ldc + n] = f32_to_bf16(acc[i][j][e]);
          else C[size_t(m) * ldc + n] = acc[i][j][e];
        }
      }
  }
#endif
}

// Register-B tiles (mx_gemm_rb_kernel's design, bf16 weights): a block of 8 waves takes 128 rows x 128 columns, wave
// w the 16 columns [16 w, 16 w + 16) for all 128 rows. Per 64-wide K slab the rows' A goes through LDS (double-
// buffered); each wave loads its columns' weights straight into registers (half-wave h the K values [32 h, 32 h + 32),
// the halves swapped across with v_permlanex16), the next slab's A and B loading meanwhile. Each output is one WMMA
// chain over K in 16-wide steps from zero: the same bits as gemm_kernel.
template <typename TOut>
__global__ __launch_bounds__(256) void gemm_rb_kernel(const bf16* __restrict__ A, int lda, const bf16* __restrict__ W,
                                                      TOut* __restrict__ C, int ldc, int M, int N, int K, int GM) {
#if defined(UH_GFX11)
  constexpr int BM = 128, BN = 128, KS = 64, AS = KS + 8;
  __shared__ alignas(16) uint16_t sA[2][BM][AS];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, bc = lane & 15, bh = lane >> 4;
  const int nm = (M + BM - 1) / BM, nn = (N + BN - 1) / BN, bid = blockIdx.x;
  const int first = bid / (GM * nn) * GM, gm = min(GM, nm - first), within = bid % (GM * nn);
  const int m0 = (first + within % gm) * BM, n0 = (within / gm) * BN;
  const int n = n0 + wave * 16 + bc;
  uint4 ra[4], rw[4];
  const auto load = [&](int k0) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int idx = tid + q * 256, r = idx >> 3, c = (idx & 7) * 8;
      ra[q] = m0 + r < M ? *reinterpret_cast<const uint4*>(A + size_t(m0 + r) * lda + k0 + c) : uint4{0, 0, 0, 0};
    }
#pragma unroll
    for (int q = 0; q < 4; ++q)
      rw[q] = n < N ? *reinterpret_cast<const uint4*>(W + size_t(n) * K + k0 + 32 * bh + 8 * q) : uint4{0, 0, 0, 0};
  };
  const auto store_a = [&](int b) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int idx = tid + q * 256, r = idx >> 3, c = (idx & 7) * 8;
      *reinterpret_cast<uint4*>(&sA[b][r][c]) = ra[q];
    }
  };
  float8_t acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[i][e] = 0.0f;
  load(0);
  store_a(0);
  __syncthreads();
  const int nk = K / KS;
  for (int kt = 0; kt < nk; ++kt) {
    const int b = kt & 1;
    // this slab's B: h[0] = K values 0-31, h[1] = 32-63 of the lane's column (bf16 pairs)
    uint32_t h[2][16];
    {
      const uint32_t d[16] = {rw[0].x, rw[0].y, rw[0].z, rw[0].w, rw[1].x, rw[1].y, rw[1].z, rw[1].w,
                              rw[2].x, rw[2].y, rw[2].z, rw[2].w, rw[3].x, rw[3].y, rw[3].z, rw[3].w};
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const uint32_t o = __builtin_amdgcn_permlanex16(d[i], d[i], 0x76543210u, 0xfedcba98u, false, false);
        h[0][i] = bh ? o : d[i];
        h[1][i] = bh ? d[i] : o;
      }
    }
    if (kt + 1 < nk) load((kt + 1) * KS);
#pragma unroll
    for (int ks = 0; ks < KS / 16; ++ks) {
      const uint32_t* hb = &h[ks >> 1][(ks & 1) * 8];
      const uint4 b0 = {hb[0], hb[1], hb[2], hb[3]}, b1 = {hb[4], hb[5], hb[6], hb[7]};
      const bf16x16_t bv = __builtin_shufflevector(__builtin_bit_cast(bf16x8_t, b0), __builtin_bit_cast(bf16x8_t, b1), 0,
                                                   1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint16_t* pa = &sA[b][i * 16 + bc][ks * 16];
        const bf16x8_t a0 = *reinterpret_cast<const bf16x8_t*>(pa), a1 = *reinterpret_cast<const bf16x8_t*>(pa + 8);
        const bf16x16_t av = __builtin_shufflevector(a0, a1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(av, bv, acc[i]);
      }
    }
    if (kt + 1 < nk) {
      store_a(b ^ 1);
      __syncthreads();
    }
  }
  if (n >= N) return;
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int m = m0 + i * 16 + 2 * e + bh;
      if (m < M) {
        if constexpr (sizeof(TOut) == 2) C[size_t(m) * ldc + n] = f32_to_bf16(acc[i][e]);
        else C[size_t(m) * ldc + n] = acc[i][e];
      }
    }
#endif
}

// The tile configurations (UNHOLY_NC_GEMM_CFG picks one for experiments).
struct GemmCfg {
  int tm, tn, threads;
};
template <typename TOut>
GemmCfg launch_gemm(int cfg, const bf16* a, int lda, const bf16* w, TOut* c, int ldc, int M, int N, int K, int GM,
                    hipStream_t st) {
  const auto go = [&](auto kern, int tm, int tn, int nt) {
    const int blocks = ((N + tn - 1) / tn) * ((M + tm - 1) / tm);
    kern<<<blocks, nt, 0, st>>>(a, lda, w, c, ldc, M, N, K, GM);
    return GemmCfg{tm, tn, nt};
  };
  switch (cfg) {
    case 1: return go(gemm_kernel<TOut, 128, 64, 32, 32, 64>, 128, 64, 256);
    case 2: return go(gemm_kernel<TOut, 128, 256, 64, 64, 32>, 128, 256, 256);
    case 3: return go(gemm_kernel<TOut, 256, 128, 64, 64, 32>, 256, 128, 256);
    case 4: return go(gemm_kernel<TOut, 128, 128, 32, 64, 32>, 128, 128, 256);
    case 5: return go(gemm_kernel<TOut, 128, 128, 64, 64, 32>, 128, 128, 128);
    case 6: return go(gemm_kernel<TOut, 64, 128, 32, 32, 64>, 64, 128, 256);
    case 7: return go(gemm_kernel<TOut, 256, 64, 64, 32, 32>, 256, 64, 256);
    case 8: return go(gemm_rb_kernel<TOut>, 128, 128, 256);
    default: return go(gemm_kernel<TOut, 128, 128, 64, 32, 32>, 128, 128, 256);
  }
}
// 256 x 128 tiles (waves of 64 x 64) for prefill-sized M: the most work per slab between barriers, the load latency
// hidden best (unholy-nc-gemm-test: 21.6 vs 18.1 TFLOPS over the prefill shapes at M 2048, GPU ~2.0-2.3 GHz under
// its power limit); 128 x 128 below. UNHOLY_NC_GEMM_CFG forces one (tests).
int gemm_cfg(int M) {
  static const int v = [] {
    const char* e = std::getenv("UNHOLY_NC_GEMM_CFG");
    return e ? std::atoi(e) : -1;
  }();
  return v >= 0 ? v : M >= 512 ? 3 : 0;
}
// K % 64 == 0: the register-B kernel at every M (each wave's weights straight into registers, only A through LDS;
// unholy-nc-gemm-test over the model's shapes, the same bits: M 4096 26.5 -> 32.3 TFLOPS on the GDP projection,
// 14.5 -> 20.6 on the dense MLPs' K 12288 down projection; M 2048 21.4 -> 28.2 overall; M 64 4.5 -> 7.7; M 16
// 0.9 -> 2.0).
int gemm_cfg_for(int M, int K) {
  const int v = gemm_cfg(M);
  return K % 64 == 0 && std::getenv("UNHOLY_NC_GEMM_CFG") == nullptr ? 8 : v;
}
int gemm_tm(int cfg) { return cfg == 3 || cfg == 7 ? 256 : cfg == 6 ? 64 : 128; }

// Sparse MQA for prefill-sized steps on WMMA (gfx11): one block of 4 waves per query row, wave w owning output dims
// [64 w, 64 w + 64). Per 16-key tile: each wave's partial S = Q K^T over its 64 dims (A: the 16 heads' q from LDS,
// B: each lane's key slice from the cache, its bf16 rows as stored or the fp8 rows decoded, exact in bf16), summed
// over the waves through LDS; online softmax per head (every wave the same, the sums of fp32 P); O += P V for its dims
// with P rounded to bf16 (as flash attention does; UNHOLY_NC_ATTN_PSPLIT at build: P as bf16 hi + lo, two WMMAs, P to
// ~2^-16: code4096 KL 5.53 / 5.58e-3 at chunks 2048 / 1024 against 5.40 / 5.42e-3 in bf16, fp32-twin floor
// 5.40e-3, and 2003 against 1955 tok/s at 16k) and its V slice staged transposed in LDS. The next tile's row
// pointers and K / V slices load while the current one computes. Rows' keys as nc_sparse_attn (all j <= pos below k,
// else idx[t]).
#ifdef UNHOLY_NC_ATTN_PSPLIT
[[maybe_unused]] constexpr bool kPSplit = true;
#else
[[maybe_unused]] constexpr bool kPSplit = false;
#endif
__global__ __launch_bounds__(128) void sparse_attn_wmma_kernel(const bf16* __restrict__ q, int ldq,
                                                               const int32_t* __restrict__ row_slot,
                                                               const int32_t* __restrict__ pos, NcPaged kv,
                                                               const int32_t* __restrict__ idx, int k, bf16* out,
                                                               bool bf16_rows) {
#if defined(UH_GFX11)
  constexpr int VS = 16 + 8;     // vt row stride (halves)
  constexpr int QS = 256 + 8;    // sq row stride: the 16 lanes' rows in different banks
  constexpr int PS = 16 + 8;     // P row stride
  __shared__ alignas(16) uint16_t sq[16 * QS];
  __shared__ float ss[2][4][8][32];               // per wave: its partial S in C layout (double-buffered)
  __shared__ alignas(16) uint16_t vt[4][64 * VS];  // per wave: V^T of its 64 dims
  __shared__ alignas(16) uint16_t ph[4][16 * PS], pl[kPSplit ? 4 : 1][16 * PS];
  const int t = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, c = lane & 15, half = lane >> 4;
  const int p = pos[t], slot = row_slot[t];
  for (int i = tid; i < 16 * 256 / 8; i += 128)
    *reinterpret_cast<uint4*>(&sq[(i / 32) * QS + (i % 32) * 8]) = reinterpret_cast<const uint4*>(q + size_t(t) * ldq)[i];
  const int nkeys = p < k ? p + 1 : k;
  const int32_t* kidx = idx + size_t(t) * k;
  const int dk = 64 * w;  // this wave's dims
  const auto row_of = [&](int k0) -> const uint8_t* {
    const int kk = k0 + c;
    return kk < nkeys ? paged_row(kv, slot, p < k ? kk : kidx[kk]) : nullptr;
  };
  // A tile's slices for this lane: K dims [dk, dk + 64) of key c (16 bytes a step, 4 steps), V dims
  // [dk + 32 half, +32) of key c; bf16 rows: twice the bytes.
  uint4 kr[8], vr[4];
  float ks = 0.0f, vs = 0.0f;
  const auto load = [&](const uint8_t* r) {
    if (!r) return;
    if (bf16_rows) {
      const uint4* kp = reinterpret_cast<const uint4*>(r + dk * 2);
#pragma unroll
      for (int i = 0; i < 8; ++i) kr[i] = kp[i];
      const uint4* vp = reinterpret_cast<const uint4*>(r + 512 + (dk + 32 * half) * 2);
#pragma unroll
      for (int i = 0; i < 4; ++i) vr[i] = vp[i];
    } else {
      const uint4* kp = reinterpret_cast<const uint4*>(r + dk);
#pragma unroll
      for (int i = 0; i < 4; ++i) kr[i] = kp[i];
      const uint4* vp = reinterpret_cast<const uint4*>(r + 256 + dk + 32 * half);
#pragma unroll
      for (int i = 0; i < 2; ++i) vr[i] = vp[i];
      ks = reinterpret_cast<const float*>(r + 512)[dk / 128];
      vs = reinterpret_cast<const float*>(r + 512)[2 + dk / 128];
    }
  };
  float8_t o[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int e = 0; e < 8; ++e) o[j][e] = 0.0f;
  float m[8], l[8];  // element e: head 2e + half
#pragma unroll
  for (int e = 0; e < 8; ++e) m[e] = -INFINITY, l[e] = 0.0f;
  const uint8_t* cur = row_of(0);
  load(cur);
  __syncthreads();  // sq
  int sb = 0;  // the ss buffer of this tile
  for (int k0 = 0; k0 < nkeys; k0 += 16, sb ^= 1) {
    // the current tile's slices, as bf16
    bf16x16_t bk[4];
    uint16_t vh[32];
    if (!cur) {
#pragma unroll
      for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int i = 0; i < 16; ++i) bk[s][i] = __builtin_bit_cast(__bf16, uint16_t(0));
#pragma unroll
      for (int i = 0; i < 32; ++i) vh[i] = 0;
    } else if (bf16_rows) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const bf16x8_t a = __builtin_bit_cast(bf16x8_t, kr[2 * s]), b = __builtin_bit_cast(bf16x8_t, kr[2 * s + 1]);
        bk[s] = __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t wds[4] = {vr[i].x, vr[i].y, vr[i].z, vr[i].w};
#pragma unroll
        for (int x = 0; x < 4; ++x) vh[i * 8 + 2 * x] = uint16_t(wds[x]), vh[i * 8 + 2 * x + 1] = uint16_t(wds[x] >> 16);
      }
    } else {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t wds[4] = {kr[s].x, kr[s].y, kr[s].z, kr[s].w};
#pragma unroll
        for (int x = 0; x < 4; ++x) {
          float f[4];
          e4m3x4_to_f32(wds[x], f);
#pragma unroll
          for (int i = 0; i < 4; ++i) bk[s][4 * x + i] = __builtin_bit_cast(__bf16, f32_to_bf16(f[i] * ks));
        }
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint32_t wds[4] = {vr[i].x, vr[i].y, vr[i].z, vr[i].w};
#pragma unroll
        for (int x = 0; x < 4; ++x) {
          float f[4];
          e4m3x4_to_f32(wds[x], f);
#pragma unroll
          for (int y = 0; y < 4; ++y) vh[i * 16 + 4 * x + y] = f32_to_bf16(f[y] * vs);
        }
      }
    }
    // prefetch the next tile
    const uint8_t* nxt = k0 + 16 < nkeys ? row_of(k0 + 16) : nullptr;
    load(nxt);
    // partial S over this wave's dims
    float8_t sacc;
#pragma unroll
    for (int e = 0; e < 8; ++e) sacc[e] = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const bf16x8_t a0 = *reinterpret_cast<const bf16x8_t*>(&sq[c * QS + dk + 16 * s]);
      const bf16x8_t a1 = *reinterpret_cast<const bf16x8_t*>(&sq[c * QS + dk + 16 * s + 8]);
      const bf16x16_t aq = __builtin_shufflevector(a0, a1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
      sacc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aq, bk[s], sacc);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) ss[sb][w][e][lane] = sacc[e];
#pragma unroll
    for (int i = 0; i < 32; ++i) vt[w][(32 * half + i) * VS + c] = vh[i];
    // The only block barrier of the tile: the waves' partial S. A wave writes the other buffer next tile, and this
    // one again only after every wave has passed the next barrier, i.e. finished reading this one.
    __syncthreads();
    float corr[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float sum = (ss[sb][0][e][lane] + ss[sb][1][e][lane]) + (ss[sb][2][e][lane] + ss[sb][3][e][lane]);
      const float sv = cur ? sum * 0.0625f : -INFINITY;
      const float mn = fmaxf(m[e], half_max(sv));
      corr[e] = m[e] == -INFINITY ? 0.0f : expf(m[e] - mn);
      const float pv = sv == -INFINITY ? 0.0f : expf(sv - mn);
      l[e] = l[e] * corr[e] + half_sum(pv);
      m[e] = mn;
      const uint16_t hi = f32_to_bf16(pv);
      ph[w][(2 * e + half) * PS + c] = hi;
      if constexpr (kPSplit) pl[w][(2 * e + half) * PS + c] = f32_to_bf16(pv - bf16_to_f32(hi));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) o[j][e] *= corr[e];
    // P and V^T are this wave's own: its LDS writes are in order before its reads
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    const bf16x8_t h0 = *reinterpret_cast<const bf16x8_t*>(&ph[w][c * PS]);
    const bf16x8_t h1 = *reinterpret_cast<const bf16x8_t*>(&ph[w][c * PS + 8]);
    const bf16x16_t aph = __builtin_shufflevector(h0, h1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    bf16x16_t apl{};
    if constexpr (kPSplit) {
      const bf16x8_t l0 = *reinterpret_cast<const bf16x8_t*>(&pl[w][c * PS]);
      const bf16x8_t l1 = *reinterpret_cast<const bf16x8_t*>(&pl[w][c * PS + 8]);
      apl = __builtin_shufflevector(l0, l1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint16_t* pv = &vt[w][(16 * j + c) * VS];
      const bf16x8_t v0 = *reinterpret_cast<const bf16x8_t*>(pv), v1 = *reinterpret_cast<const bf16x8_t*>(pv + 8);
      const bf16x16_t bv = __builtin_shufflevector(v0, v1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
      o[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aph, bv, o[j]);
      if constexpr (kPSplit) o[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(apl, bv, o[j]);
    }
    // vt / P are rewritten next tile by this wave only, after its reads above
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    cur = nxt;
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float inv = 1.0f / l[e];
    const int h = 2 * e + half;
#pragma unroll
    for (int j = 0; j < 4; ++j) out[size_t(t) * 4096 + h * 256 + dk + 16 * j + c] = f32_to_bf16(o[j][e] * inv);
  }
#endif
}

// ---- vision encoder (Pixtral) ----------------------------------------------------------------------------------------

// RoPE-2D on interleaved pairs of the q and k parts of qkv [N][3][H][128], in place: pair i of a head turned by the
// row's angle cs [N][64][2] (cos, sin), the complex product in fp32, bf16 out.
__global__ void vit_rope_pairs_kernel(bf16* qkv, int H, const float* cs) {
  const int t = blockIdx.x;
  bf16* row = qkv + size_t(t) * 3 * H * 128;
  for (int j = threadIdx.x; j < 2 * H * 64; j += blockDim.x) {  // (q or k, head, pair)
    const int part = j / (H * 64), r = j % (H * 64), h = r / 64, i = r % 64;
    bf16* x = row + size_t(part) * H * 128 + size_t(h) * 128 + 2 * i;
    const float a = bf16_to_f32(x[0]), b = bf16_to_f32(x[1]);
    const float c = cs[(size_t(t) * 64 + i) * 2], sn = cs[(size_t(t) * 64 + i) * 2 + 1];
    const float re = __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, sn)), im = __fadd_rn(__fmul_rn(a, sn), __fmul_rn(b, c));
    x[0] = f32_to_bf16(re);
    x[1] = f32_to_bf16(im);
  }
}

// out [N][I] = bf16(silu(g) u) of gu [N][2I] = (g | u) (vLLM's SiluAndMul: fp32, one rounding).
__global__ void vit_silu_mul_bf16_kernel(const bf16* gu, int I, size_t total, bf16* out) {
  for (size_t e = size_t(blockIdx.x) * blockDim.x + threadIdx.x; e < total; e += size_t(gridDim.x) * blockDim.x) {
    const size_t n = e / size_t(I), i = e % size_t(I);
    const float g = bf16_to_f32(gu[n * 2 * size_t(I) + i]), u = bf16_to_f32(gu[n * 2 * size_t(I) + size_t(I) + i]);
    out[e] = f32_to_bf16(g / (1.0f + expf(-g)) * u);
  }
}

// x = bf16(gelu_tanh(x)) in place (torch's tanh approximation in fp32).
__global__ void vit_gelu_tanh_kernel(bf16* x, size_t n) {
  for (size_t e = size_t(blockIdx.x) * blockDim.x + threadIdx.x; e < n; e += size_t(gridDim.x) * blockDim.x) {
    const float v = bf16_to_f32(x[e]);
    const float inner = 0.7978845608028654f * (v + 0.044715f * (v * v * v));
    x[e] = f32_to_bf16(0.5f * v * (1.0f + tanhf(inner)));
  }
}

// The block order for one GEMM: W re-read per M tile while it fits the 32 MB last-level cache; else A re-read per
// W tile while A fits; else groups whose A rows (~8 MB) stay.
int gemm_group(int M, int N, int K, int tm = 128) {
  const double w = 2.0 * N * K, a = 2.0 * M * K;
  const int nm = (M + tm - 1) / tm;
  if (w <= 32e6) return 1;
  if (a <= 16e6) return nm;
  return std::clamp(int(8e6 / (2.0 * tm * K)), 1, nm);
}

bool current_gfx11() {
  int dev = 0;
  UH_CHECK(hipGetDevice(&dev));
  static int cached[64] = {};
  if (dev < 64 && cached[dev]) return cached[dev] > 0;
  hipDeviceProp_t p;
  UH_CHECK(hipGetDeviceProperties(&p, dev));
  const bool g11 = std::strncmp(p.gcnArchName, "gfx11", 5) == 0;
  if (dev < 64) cached[dev] = g11 ? 1 : -1;
  return g11;
}

__global__ void map_ids_kernel(const int32_t* idx, const int32_t* map, int32_t* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = map[idx[i]];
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
  if (dim == 3072 && ldo % 8 == 0) wide_read_vec_kernel<3><<<T, 128, 0, st>>>(X, f, w, eps, out, ldo, out_fq);
  else wide_read_kernel<<<T, 256, 0, st>>>(X, dim, f, w, eps, out, ldo, out_fq);
  UH_CHECK_LAUNCH();
}

void nc_wide_write(bf16* X, int T, int dim, const bf16* upd, int ldu, const bf16* upd2, int ldu2, NcWrite w,
                   hipStream_t st) {
  if (T <= 0) return;
  if (dim == 3072 && ldu % 8 == 0 && (!upd2 || ldu2 % 8 == 0))
    wide_write_vec_kernel<3><<<T, 128, 0, st>>>(X, upd, ldu, upd2, ldu2, w);
  else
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

void nc_mxfp8_pack(const bf16* w, const float* qs, int rows, int cols, uint8_t* codes, uint8_t* scales, unsigned* bad,
                   hipStream_t st) {
  if (cols % 512) throw std::runtime_error("nc_mxfp8_pack: cols % 512");
  mxfp8_pack_kernel<<<cdiv(size_t(rows) * cols, 256), 256, 0, st>>>(w, qs, rows, cols, codes, scales, bad);
  UH_CHECK_LAUNCH();
}

void nc_relu2(bf16* x, int ld, int rows, int cols, float clamp, bool moe, bool fq, hipStream_t st) {
  if (cols % 32) throw std::runtime_error("nc_relu2: cols % 32");
  const size_t waves = size_t(rows) * (cols / 32);
  if (!waves) return;
  if (ld % 8 == 0 && (reinterpret_cast<uintptr_t>(x) & 15) == 0) {  // 16-byte rows: 8 values a lane
    relu2_vec_kernel<<<cdiv(size_t(rows) * (cols / 8), 256), 256, 0, st>>>(x, ld, rows, cols, clamp, moe, fq);
  } else {
    relu2_kernel<<<cdiv(waves * 32, 256), 256, 0, st>>>(x, ld, rows, cols / 32, clamp, moe, fq);
  }
  UH_CHECK_LAUNCH();
}

void nc_layernorm(const bf16* x, int ldx, const bf16* w, const bf16* b, float eps, bf16* out, int ldo, int rows,
                  int dim, hipStream_t st) {
  if (rows <= 0) return;
  layernorm_kernel<<<rows, 256, 0, st>>>(x, ldx, w, b, eps, out, ldo, dim);
  UH_CHECK_LAUNCH();
}

void nc_gdp_conv(const bf16* x, int ldx, bf16* state, const bf16* w, bf16* y, const NcBatch& b, int C, hipStream_t st,
                 const NcBackup& bak) {
  if (b.n <= 0) return;
  // (8 channels a thread was slower: the tokens run in order, so channels are the only parallelism.)
  gdp_conv_kernel<<<dim3(cdiv(size_t(C), 256), b.n), 256, 0, st>>>(x, ldx, state, w, y, b, C, bak);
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
                      int voff, float* state, bf16* o, const NcBatch& b, int H, int N, hipStream_t st,
                      const NcBackup& bak) {
  if (N > 4) throw std::runtime_error("nc_gdp_recurrent: N <= 4");
  if (b.n <= 0) return;
  // 8 lanes a value row (UNHOLY_NC_GDP_LPR=4: 4): 192 blocks per chunk, half the per-token chain.
  static const int lpr = [] {
    const char* e = std::getenv("UNHOLY_NC_GDP_LPR");
    return e && std::atoi(e) == 4 ? 4 : 8;
  }();
  const dim3 grid(H * (lpr == 8 ? 8 : 4), b.n);
  const auto go = [&](auto kern) { kern<<<grid, 64, 0, st>>>(qn, kn, eg, beta, y, C, voff, state, o, b, H, bak); };
  if (lpr == 8) {
    switch (N) {
      case 1: go(gdp_recurrent_kernel<1, 8>); break;
      case 2: go(gdp_recurrent_kernel<2, 8>); break;
      case 3: go(gdp_recurrent_kernel<3, 8>); break;
      default: go(gdp_recurrent_kernel<4, 8>); break;
    }
  } else {
    switch (N) {
      case 1: go(gdp_recurrent_kernel<1, 4>); break;
      case 2: go(gdp_recurrent_kernel<2, 4>); break;
      case 3: go(gdp_recurrent_kernel<3, 4>); break;
      default: go(gdp_recurrent_kernel<4, 4>); break;
    }
  }
  UH_CHECK_LAUNCH();
}

void nc_gdp_fused(const bf16* x, int ldx, int C, int voff, bf16* conv_state, const bf16* conv_w, const bf16* db,
                  const float* a_log, const float* dt_bias, float* state, bf16* o, const NcBatch& b, int H, int N,
                  hipStream_t st, const NcBackup& bak) {
  if (N < 1 || N > 3) throw std::runtime_error("nc_gdp_fused: N 1..3");
  if (ldx % 4) throw std::runtime_error("nc_gdp_fused: ldx % 4");
  if (b.n <= 0) return;
  const dim3 grid(H * 2, b.n);
  const auto go = [&](auto kern) {
    kern<<<grid, 256, 0, st>>>(x, ldx, C, voff, conv_state, conv_w, db, a_log, dt_bias, state, o, b, H, bak);
  };
  switch (N) {
    case 1: go(gdp_fused_kernel<1>); break;
    case 2: go(gdp_fused_kernel<2>); break;
    default: go(gdp_fused_kernel<3>); break;
  }
  UH_CHECK_LAUNCH();
  gdp_conv_state_kernel<<<dim3(cdiv(size_t(C), 256), b.n), 256, 0, st>>>(x, ldx, conv_state, b, C, bak);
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
                 int T, hipStream_t st, bool bf16_rows, bool fq8) {
  if (T <= 0) return;
  kv_write_kernel<<<T, 128, 0, st>>>(x, ldx, koff, voff, row_slot, pos, kv, bf16_rows, fq8);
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

void nc_vit_rope_pairs(bf16* qkv, int N, int H, const float* cs, hipStream_t st) {
  if (N <= 0) return;
  vit_rope_pairs_kernel<<<N, 256, 0, st>>>(qkv, H, cs);
  UH_CHECK_LAUNCH();
}

void nc_vit_silu_mul(const bf16* gu, int N, int I, bf16* out, hipStream_t st) {
  const size_t total = size_t(N) * size_t(I);
  if (!total) return;
  vit_silu_mul_bf16_kernel<<<unsigned(std::min<size_t>(cdiv(total, 256), 65535)), 256, 0, st>>>(gu, I, total, out);
  UH_CHECK_LAUNCH();
}

void nc_vit_gelu_tanh(bf16* x, size_t n, hipStream_t st) {
  if (!n) return;
  vit_gelu_tanh_kernel<<<unsigned(std::min<size_t>(cdiv(n, 256), 65535)), 256, 0, st>>>(x, n);
  UH_CHECK_LAUNCH();
}

void nc_idx_scores(const float* qf, const float* wf, const int32_t* row_slot, const int32_t* pos, NcPaged idx,
                   float* scores, int ld, int cols, int T, int H, int topk, hipStream_t st) {
  if (H > 8) throw std::runtime_error("nc_idx_scores: H <= 8");
  if (T <= 0 || cols <= 0) return;
  static const bool scalar = std::getenv("UNHOLY_NC_IDX_SCALAR") != nullptr;
  if (H == 4 && T >= 32 && !scalar && current_gfx11()) {  // prefill-sized: WMMA (only [0, pos] of each row written)
    idx_scores_wmma_kernel<4><<<dim3(cdiv(size_t(cols), 512), cdiv(size_t(T), 32)), 128, 0, st>>>(
        qf, wf, row_slot, pos, idx, scores, ld, T, topk);
    UH_CHECK_LAUNCH();
    return;
  }
  idx_scores_kernel<<<dim3(T, cdiv(size_t(cols), 256)), 256, 0, st>>>(qf, wf, row_slot, pos, idx, scores, ld, cols, H,
                                                                      topk);
  UH_CHECK_LAUNCH();
}

void nc_topk(const float* scores, int ld, const int32_t* pos, int T, int k, int32_t* idx, hipStream_t st) {
  if (T <= 0) return;
  topk_kernel<<<T, kTopkThreads, 0, st>>>(scores, ld, pos, k, idx);
  UH_CHECK_LAUNCH();
}

void nc_sparse_attn(const bf16* q, int ldq, const int32_t* row_slot, const int32_t* pos, NcPaged kv,
                    const int32_t* idx, int k, bf16* out, int T, hipStream_t st, float* part, bool bf16_rows) {
  if (T <= 0) return;
  static const bool wmma_off = std::getenv("UNHOLY_NC_ATTN_SCALAR") != nullptr;
  if (T > kNcAttnSplitRows && current_gfx11() && !wmma_off) {  // prefill-sized steps: the WMMA kernel
    sparse_attn_wmma_kernel<<<T, 128, 0, st>>>(q, ldq, row_slot, pos, kv, idx, k, out, bf16_rows);
    UH_CHECK_LAUNCH();
    return;
  }
  const int S = part && T <= kNcAttnSplitRows ? kNcAttnSplits : 1;
  sparse_attn_kernel<<<dim3(T, S), 256, 0, st>>>(q, ldq, row_slot, pos, kv, idx, k, out, part, bf16_rows);
  UH_CHECK_LAUNCH();
  if (S > 1) {
    sparse_attn_combine_kernel<<<T * 16, 256, 0, st>>>(part, S, out);
    UH_CHECK_LAUNCH();
  }
}

void nc_moe_gather_fq(const bf16* x, int ldx, const int32_t* eidx, bf16* xa, int P, int K, hipStream_t st) {
  const size_t waves = size_t(P) * (K / 32);
  if (!waves) return;
  if (K % 32 == 0 && ldx % 8 == 0)
    moe_gather_fq_vec_kernel<<<cdiv(size_t(P) * (K / 8), 256), 256, 0, st>>>(x, ldx, eidx, xa, P, K);
  else
    moe_gather_fq_kernel<<<cdiv(waves * 32, 256), 256, 0, st>>>(x, ldx, eidx, xa, P, K);
  UH_CHECK_LAUNCH();
}

void nc_moe_combine(const bf16* y, const int32_t* pidx, const float* ewt, bf16* out, int T, int K, int dim,
                    hipStream_t st) {
  if (T <= 0) return;
  moe_combine_kernel<<<T, 256, 0, st>>>(y, pidx, ewt, out, K, dim);
  UH_CHECK_LAUNCH();
}

void nc_gemm_bf16(const bf16* a, int lda, const bf16* w, bf16* c, int ldc, int M, int N, int K, hipStream_t st) {
  if (K % 32) throw std::runtime_error("nc_gemm_bf16: K % 32");
  if (M <= 0 || N <= 0) return;
  if (!current_gfx11()) return gemm_bf16_wmma(a, lda, w, c, ldc, M, N, K, st);
  const int cfg = gemm_cfg_for(M, K);
  launch_gemm<bf16>(cfg, a, lda, w, c, ldc, M, N, K, gemm_group(M, N, K, gemm_tm(cfg)), st);
  UH_CHECK_LAUNCH();
}

void nc_gemm_bf16_f32out(const bf16* a, int lda, const bf16* w, float* c, int ldc, int M, int N, int K,
                         hipStream_t st) {
  if (K % 32) throw std::runtime_error("nc_gemm_bf16_f32out: K % 32");
  if (M <= 0 || N <= 0) return;
  if (!current_gfx11()) return gemm_bf16_f32out_wmma(a, lda, w, c, ldc, M, N, K, st);
  const int cfg = gemm_cfg_for(M, K);
  launch_gemm<float>(cfg, a, lda, w, c, ldc, M, N, K, gemm_group(M, N, K, gemm_tm(cfg)), st);
  UH_CHECK_LAUNCH();
}

void nc_map_ids(const int32_t* idx, const int32_t* map, int32_t* out, int n, hipStream_t st) {
  if (n <= 0) return;
  map_ids_kernel<<<cdiv(size_t(n), 256), 256, 0, st>>>(idx, map, out, n);
  UH_CHECK_LAUNCH();
}

void nc_gather_rows(const bf16* x, int ld, const int32_t* sel, bf16* rows, int n, int dim, hipStream_t st) {
  if (n <= 0) return;
  gather_rows_kernel<<<n, 256, 0, st>>>(x, ld, sel, rows, dim);
  UH_CHECK_LAUNCH();
}

}  // namespace unholy::kernels
