// Vision tower kernels (kernels/vision.hpp).
#include "kernels/dev.hip.hpp"
#include "kernels/vision.hpp"

#include <stdexcept>
#include "rt/hip.hpp"

namespace unholy::kernels {

using namespace unholy::dev;

namespace {

__global__ void vit_bias_kernel(const float* acc, int N, size_t total, const bf16* bias, bf16* out) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const float b = bias ? bf16_to_f32(bias[i % size_t(N)]) : 0.0f;
  out[i] = f32_to_bf16(acc[i] + b);
}

__global__ void vit_bias_gelu_kernel(const float* acc, int N, size_t total, const bf16* bias, bf16* out) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const float y = round_bf16(acc[i] + bf16_to_f32(bias[i % size_t(N)]));
  out[i] = f32_to_bf16(0.5f * y * (1.0f + erff(y * 0.70710678118654752f)));
}

// kHf: transformers' order, bf16(x * r) before the weight.
template <bool kHf>
__global__ void vit_rmsnorm_kernel(const bf16* x, int D, const bf16* w, float eps, bf16* out) {
  __shared__ float red[8];
  const bf16* xr = x + size_t(blockIdx.x) * D;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float v = bf16_to_f32(xr[i]);
    ss += v * v;
  }
  ss = warp_sum(ss);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int i = 0; i < int(blockDim.x / 32); ++i) t += red[i];
    red[0] = t;
  }
  __syncthreads();
  const float r = rsqrtf(red[0] / float(D) + eps);
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float y = bf16_to_f32(xr[i]) * r;
    out[size_t(blockIdx.x) * D + i] = f32_to_bf16(bf16_to_f32(w[i]) * (kHf ? round_bf16(y) : y));
  }
}

__global__ void vit_layernorm_kernel(const bf16* x, int D, const bf16* w, const bf16* b, float eps, bf16* out) {
  __shared__ float red[32];
  const bf16* xr = x + size_t(blockIdx.x) * D;
  float s = 0.0f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) s += bf16_to_f32(xr[i]);
  const float mean = block_sum(s, red) / float(D);
  float v = 0.0f;
  for (int i = threadIdx.x; i < D; i += blockDim.x) {
    const float d = bf16_to_f32(xr[i]) - mean;
    v += d * d;
  }
  const float rstd = rsqrtf(block_sum(v, red) / float(D) + eps);
  for (int i = threadIdx.x; i < D; i += blockDim.x)
    out[size_t(blockIdx.x) * D + i] =
        f32_to_bf16((bf16_to_f32(xr[i]) - mean) * rstd * bf16_to_f32(w[i]) + bf16_to_f32(b[i]));
}

// One block per output row (grid cell); upsample_bilinear2d's index and weight arithmetic in fp32.
__global__ void vit_add_pos_bilinear_kernel(bf16* x, const bf16* table, int edge, int gw, int C, float sh, float sw) {
  const int cell = blockIdx.x, i = cell / gw, j = cell % gw;
  const float hr = fmaxf(sh * (float(i) + 0.5f) - 0.5f, 0.0f), wr = fmaxf(sw * (float(j) + 0.5f) - 0.5f, 0.0f);
  const int h0 = min(int(hr), edge - 1), w0 = min(int(wr), edge - 1);
  const int hp = h0 < edge - 1 ? 1 : 0, wp = w0 < edge - 1 ? 1 : 0;
  const float h1l = hr - float(h0), h0l = 1.0f - h1l, w1l = wr - float(w0), w0l = 1.0f - w1l;
  const bf16* p00 = table + (size_t(h0) * edge + w0) * C;
  const bf16* p01 = p00 + size_t(wp) * C;
  const bf16* p10 = p00 + size_t(hp) * edge * C;
  const bf16* p11 = p10 + size_t(wp) * C;
  bf16* xr = x + size_t(cell) * C;
  for (int d = threadIdx.x; d < C; d += blockDim.x) {
    const float v = h0l * (w0l * bf16_to_f32(p00[d]) + w1l * bf16_to_f32(p01[d])) +
                    h1l * (w0l * bf16_to_f32(p10[d]) + w1l * bf16_to_f32(p11[d]));
    xr[d] = f32_to_bf16(bf16_to_f32(xr[d]) + round_bf16(v));
  }
}

__global__ void vit_add_kernel(bf16* x, const bf16* y, size_t n) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] = f32_to_bf16(bf16_to_f32(x[i]) + bf16_to_f32(y[i]));
}

// WMMA flash attention: a block of 8 waves takes 128 queries of one head, a wave 16 of them. Per 64-key tile (K
// as is and V transposed in LDS, so keys and V's columns are B fragments): S = Q K^T in fp32 (16 WMMAs), the online
// softmax per query row across the 16 lanes holding its keys, P to LDS as bf16 and back as A fragments, O += P V.
// Fragment layouts: see kernels/gemm_wmma.hip.
constexpr int kWQ = 128;  // queries per block
#if defined(UH_GFX12) || defined(UH_GFX11)
constexpr int kWK = 64;  // keys per tile
typedef float float8_t __attribute__((ext_vector_type(8)));
typedef __bf16 bf16x8_t __attribute__((ext_vector_type(8)));
typedef __bf16 bf16x16_t __attribute__((ext_vector_type(16)));
#if defined(UH_GFX12)
using frag_t = bf16x8_t;
#else
using frag_t = bf16x16_t;
#endif
// The A / B fragment of this lane, whose row (or column) starts at `row`, for k = k0 .. k0 + 15.
__device__ __forceinline__ frag_t frag_at(const uint16_t* row, int k0, int lane) {
#if defined(UH_GFX12)
  return *reinterpret_cast<const bf16x8_t*>(row + k0 + (lane >> 4) * 8);
#else
  const bf16x8_t a = *reinterpret_cast<const bf16x8_t*>(row + k0), b = *reinterpret_cast<const bf16x8_t*>(row + k0 + 8);
  return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
#endif
}
__device__ __forceinline__ float8_t wmma_bf16(frag_t a, frag_t b, float8_t c) {
#if defined(UH_GFX12)
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#endif
}
// Row of the 16 x 16 accumulator that element e of this lane holds (its column is lane % 16).
__device__ __forceinline__ int acc_row(int e, int lane) {
#if defined(UH_GFX12)
  return (lane >> 4) * 8 + e;
#else
  return 2 * e + (lane >> 4);
#endif
}
#endif

// Heads of up to W dims, zero-padded to W (Hy4's 72 in 80; NemoChonk's Pixtral heads of 128):
// vit_attention_wmma_kernel's scheme with W / 16 K steps.
constexpr int kW80 = 80;
template <int W>
__global__ __launch_bounds__(256) void vit_attention_wmma_w_kernel(const bf16* qkv, int N, int H, int D, float scale,
                                                                   bf16* out) {
#if defined(UH_GFX12) || defined(UH_GFX11)
  constexpr int kW80 = W, kW80KS = W + 8, kW80VS = 64 + 8;  // (keys per tile: 64, as kWK)
  constexpr int DF = kW80 / 16;
  __shared__ alignas(16) uint16_t sK[kWK * kW80KS];   // [key][dim]
  __shared__ alignas(16) uint16_t sVt[kW80 * kW80VS];  // [dim][key]
  __shared__ alignas(16) uint16_t sP[8][16 * kW80VS];  // per wave [query][key]
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, h = blockIdx.y;
  const int q0 = blockIdx.x * kWQ + wave * 16;
  const size_t ld = size_t(3) * H * kW80;
  frag_t qf[DF];
  {
    const bf16* row = qkv + size_t(min(q0 + (lane & 15), N - 1)) * ld + size_t(h) * kW80;
#pragma unroll
    for (int d = 0; d < DF; ++d) qf[d] = frag_at(row, d * 16, lane);
  }
  float8_t o[DF];
  float m[8], l[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    m[e] = -INFINITY;
    l[e] = 0.0f;
#pragma unroll
    for (int f = 0; f < DF; ++f) o[f][e] = 0.0f;
  }
  const float sc = scale * 1.4426950408889634f;  // log2 units
  uint16_t* P = sP[wave];
  for (int k0 = 0; k0 < N; k0 += kWK) {
    __syncthreads();
    for (int i = tid; i < kWK * (kW80 / 8); i += 256) {
      const int r = i / (kW80 / 8), c = (i % (kW80 / 8)) * 8;
      uint4 kv = {0, 0, 0, 0}, vv = {0, 0, 0, 0};
      if (k0 + r < N) {
        const bf16* row = qkv + size_t(k0 + r) * ld + size_t(h) * kW80 + c;
        kv = *reinterpret_cast<const uint4*>(row + size_t(H) * kW80);
        vv = *reinterpret_cast<const uint4*>(row + size_t(2) * H * kW80);
      }
      *reinterpret_cast<uint4*>(&sK[r * kW80KS + c]) = kv;
      const uint32_t w[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
      for (int j = 0; j < 8; ++j) sVt[(c + j) * kW80VS + r] = uint16_t(w[j >> 1] >> ((j & 1) * 16));
    }
    __syncthreads();
    float8_t s[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int e = 0; e < 8; ++e) s[j][e] = 0.0f;
#pragma unroll
      for (int d = 0; d < DF; ++d)
        s[j] = wmma_bf16(qf[d], frag_at(&sK[(j * 16 + (lane & 15)) * kW80KS], d * 16, lane), s[j]);
    }
    const int key = k0 + (lane & 15);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float mx = -INFINITY;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        s[j][e] = key + j * 16 < N ? s[j][e] * sc : -INFINITY;
        mx = fmaxf(mx, s[j][e]);
      }
#pragma unroll
      for (int x = 1; x < 16; x <<= 1) mx = fmaxf(mx, __shfl_xor(mx, x, 32));
      const float mn = fmaxf(m[e], mx), alpha = exp2f(m[e] - mn);
      float sum = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        s[j][e] = exp2f(s[j][e] - mn);
        sum += s[j][e];
        P[acc_row(e, lane) * kW80VS + j * 16 + (lane & 15)] = f32_to_bf16(s[j][e]);
      }
#pragma unroll
      for (int x = 1; x < 16; x <<= 1) sum += __shfl_xor(sum, x, 32);
      l[e] = l[e] * alpha + sum;
      m[e] = mn;
#pragma unroll
      for (int f = 0; f < DF; ++f) o[f][e] *= alpha;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const frag_t pf = frag_at(&P[(lane & 15) * kW80VS], kk * 16, lane);
#pragma unroll
      for (int f = 0; f < DF; ++f)
        o[f] = wmma_bf16(pf, frag_at(&sVt[(f * 16 + (lane & 15)) * kW80VS], kk * 16, lane), o[f]);
    }
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int q = q0 + acc_row(e, lane);
    if (q < N)
#pragma unroll
      for (int f = 0; f < DF; ++f) {
        const int d = f * 16 + (lane & 15);
        if (d < D) out[size_t(q) * H * D + size_t(h) * D + d] = f32_to_bf16(o[f][e] / l[e]);
      }
  }
#endif
}

__global__ void vit_unfold_kernel(const bf16* x, int n_h, int n_w, int C, int r, int lw, bf16* out) {
  const int l = blockIdx.x;
  const int R = l / lw, S = l % lw, K = C * r * r;
  for (int col = threadIdx.x; col < K; col += blockDim.x) {
    const int c = col / (r * r), ij = col % (r * r), i = ij / r, j = ij % r;
    const int y = R * r + i, xx = S * r + j;
    out[size_t(l) * K + col] = y < n_h && xx < n_w ? x[(size_t(y) * n_w + xx) * C + c] : bf16(0);
  }
}

__global__ void vit_assemble_kernel(const bf16* aligned, const bf16* params, const int32_t* src, int D, bf16* out) {
  const int i = blockIdx.x, s = src[i];
  const bf16* row = s >= 0 ? aligned + size_t(s) * D : params + size_t(-1 - s) * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) out[size_t(i) * D + d] = row[d];
}

unsigned blocks_for(size_t n) { return unsigned((n + 255) / 256); }

}  // namespace

void vit_bias(const float* acc, int M, int N, const bf16* bias, bf16* out, hipStream_t st) {
  const size_t n = size_t(M) * N;
  vit_bias_kernel<<<blocks_for(n), 256, 0, st>>>(acc, N, n, bias, out);
  UH_CHECK_LAUNCH();
}
void vit_bias_gelu(const float* acc, int M, int N, const bf16* bias, bf16* out, hipStream_t st) {
  const size_t n = size_t(M) * N;
  vit_bias_gelu_kernel<<<blocks_for(n), 256, 0, st>>>(acc, N, n, bias, out);
  UH_CHECK_LAUNCH();
}
void vit_rmsnorm_hf(const bf16* x, int M, int D, const bf16* w, float eps, bf16* out, hipStream_t st) {
  if (M <= 0) return;
  vit_rmsnorm_kernel<true><<<M, 256, 0, st>>>(x, D, w, eps, out);
  UH_CHECK_LAUNCH();
}
void vit_add(bf16* x, const bf16* y, size_t n, hipStream_t st) {
  vit_add_kernel<<<blocks_for(n), 256, 0, st>>>(x, y, n);
  UH_CHECK_LAUNCH();
}
void vit_layernorm(const bf16* x, int M, int D, const bf16* w, const bf16* b, float eps, bf16* out, hipStream_t st) {
  if (M <= 0) return;
  vit_layernorm_kernel<<<M, 256, 0, st>>>(x, D, w, b, eps, out);
  UH_CHECK_LAUNCH();
}
void vit_attention_wmma80(const bf16* qkv, int N, int H, int D, float scale, bf16* out, hipStream_t st) {
  if (N <= 0) return;
  if (D > kW80) throw std::runtime_error("vit_attention_wmma80: head dim over 80");
  vit_attention_wmma_w_kernel<80><<<dim3(unsigned((N + kWQ - 1) / kWQ), unsigned(H)), 256, 0, st>>>(qkv, N, H, D,
                                                                                                   scale, out);
  UH_CHECK_LAUNCH();
}
void vit_attention_wmma128(const bf16* qkv, int N, int H, float scale, bf16* out, hipStream_t st) {
  if (N <= 0) return;
  vit_attention_wmma_w_kernel<128><<<dim3(unsigned((N + kWQ - 1) / kWQ), unsigned(H)), 256, 0, st>>>(qkv, N, H, 128,
                                                                                                    scale, out);
  UH_CHECK_LAUNCH();
}
void vit_add_pos_bilinear(bf16* x, const bf16* table, int edge, int gh, int gw, int C, hipStream_t st) {
  if (gh <= 0 || gw <= 0) return;
  // F.interpolate(scale_factor=(g + 0.1) / edge): upsample_bilinear2d steps by float(1 / scale) (double math)
  const float sh = float(1.0 / ((double(gh) + 0.1) / double(edge))), sw = float(1.0 / ((double(gw) + 0.1) / double(edge)));
  vit_add_pos_bilinear_kernel<<<gh * gw, 256, 0, st>>>(x, table, edge, gw, C, sh, sw);
  UH_CHECK_LAUNCH();
}
void vit_unfold(const bf16* x, int n_h, int n_w, int C, int r, bf16* out, hipStream_t st) {
  const int lh = (n_h + r - 1) / r, lw = (n_w + r - 1) / r;
  vit_unfold_kernel<<<lh * lw, 256, 0, st>>>(x, n_h, n_w, C, r, lw, out);
  UH_CHECK_LAUNCH();
}
void vit_assemble(const bf16* aligned, const bf16* params, const int32_t* src, int n, int D, bf16* out,
                  hipStream_t st) {
  if (n <= 0) return;
  vit_assemble_kernel<<<n, 256, 0, st>>>(aligned, params, src, D, out);
  UH_CHECK_LAUNCH();
}

}  // namespace unholy::kernels
