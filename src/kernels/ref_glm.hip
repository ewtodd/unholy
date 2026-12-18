// Reference kernels kept from GLM-5.3-Flash (kernels/ref_glm.hpp).
#include <hip/hip_fp16.h>

#include <algorithm>
#include <stdexcept>

#include "kernels/dev.hip.hpp"
#include "kernels/ref_glm.hpp"
#include "rt/hip.hpp"

namespace unholy::kernels {

using namespace unholy::dev;

namespace {

inline int cdiv(size_t a, int b) { return int((a + b - 1) / b); }

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

// ---- norms / elementwise ----
__global__ void rmsnorm_hf_kernel(const bf16* x, int ldx, const bf16* w, bf16* y, int ldy, int dim, float eps) {
  __shared__ float red[32];
  const bf16* xr = x + size_t(blockIdx.x) * ldx;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = bf16_to_f32(xr[i]);
    ss += v * v;
  }
  ss = block_sum(ss, red);
  const float r = rsqrtf(ss / float(dim) + eps);
  bf16* yr = y + size_t(blockIdx.x) * ldy;
  for (int i = threadIdx.x; i < dim; i += blockDim.x)
    yr[i] = f32_to_bf16(bf16_to_f32(w[i]) * round_bf16(bf16_to_f32(xr[i]) * r));
}

// ---- indexer ----
__global__ void idx_pool_kernel(const bf16* k, const bf16* gs, const float* ape, bf16* out, int p0, int np, int pool,
                                int D) {
  const size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
  if (i >= size_t(np) * D) return;
  const int p = p0 + int(i / D), d = int(i % D);
  float l[8], mx = -INFINITY;
  for (int j = 0; j < pool; ++j) {
    l[j] = bf16_to_f32(gs[(size_t(p) * pool + j) * D + d]) + ape[size_t(j) * D + d];
    mx = fmaxf(mx, l[j]);
  }
  float sum = 0.0f;
  for (int j = 0; j < pool; ++j) {
    l[j] = expf(l[j] - mx);
    sum += l[j];
  }
  float acc = 0.0f;
  for (int j = 0; j < pool; ++j)
    acc += round_bf16(round_bf16(l[j] / sum) * bf16_to_f32(k[(size_t(p) * pool + j) * D + d]));
  out[size_t(p) * D + d] = f32_to_bf16(acc);
}

// ---- attention: one block per (query, head), online softmax; each thread owns r / 256 latent dims ----
template <int R>
__global__ __launch_bounds__(256) void mla_attn_kernel(const float* qa, const bf16* kv, const int32_t* idx, int w,
                                                       const int32_t* pos, float* ol, int H, float scale) {
  constexpr int P = R / 256;
  __shared__ float red[32];
  const int t = blockIdx.x / H, h = blockIdx.x % H;
  const float* qr = qa + (size_t(t) * H + h) * R;
  float qv[P], acc[P];
  for (int i = 0; i < P; ++i) {
    qv[i] = qr[threadIdx.x + 256 * i];
    acc[i] = 0.0f;
  }
  const int nk = idx ? w : pos[t] + 1;
  float m = -INFINITY, l = 0.0f;
  for (int jj = 0; jj < nk; ++jj) {
    const int j = idx ? idx[size_t(t) * w + jj] : jj;
    if (j < 0) continue;
    const bf16* kr = kv + size_t(j) * R;
    float kvv[P], dot = 0.0f;
    for (int i = 0; i < P; ++i) {
      kvv[i] = bf16_to_f32(kr[threadIdx.x + 256 * i]);
      dot = fmaf(qv[i], kvv[i], dot);
    }
    const float s = block_sum(dot, red) * scale;
    const float mn = fmaxf(m, s), corr = expf(m - mn), p = expf(s - mn);
    l = l * corr + p;
    for (int i = 0; i < P; ++i) acc[i] = fmaf(p, kvv[i], acc[i] * corr);
    m = mn;
  }
  float* orow = ol + (size_t(t) * H + h) * R;
  for (int i = 0; i < P; ++i) orow[threadIdx.x + 256 * i] = l > 0.0f ? acc[i] / l : 0.0f;
}

// ---- MoE ----
// One thread per token (E <= 512, K <= 16).
__global__ void route_sigmoid_kernel(const float* logits, const float* bias, int32_t* sel, float* weights, int T,
                                     int E, int K, float scale) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;
  const float* lr = logits + size_t(t) * E;
  int chosen[16];
  for (int k = 0; k < K; ++k) {
    int best = -1;
    float bv = -INFINITY;
    for (int e = 0; e < E; ++e) {
      bool taken = false;
      for (int i = 0; i < k; ++i) taken |= chosen[i] == e;
      if (taken) continue;
      const float v = sigmoidf(lr[e]) + bias[e];
      if (best < 0 || v > bv) best = e, bv = v;
    }
    chosen[k] = best;
  }
  for (int a = 1; a < K; ++a)  // ascending expert order
    for (int b = a; b > 0 && chosen[b - 1] > chosen[b]; --b) {
      const int x = chosen[b];
      chosen[b] = chosen[b - 1];
      chosen[b - 1] = x;
    }
  float s[16], sum = 0.0f;
  for (int k = 0; k < K; ++k) {
    s[k] = sigmoidf(lr[chosen[k]]);
    sum += s[k];
  }
  for (int k = 0; k < K; ++k) {
    sel[size_t(t) * K + k] = chosen[k];
    weights[size_t(t) * K + k] = s[k] / (sum + 1e-20f) * scale;
  }
}

}  // namespace

void rmsnorm_hf(const bf16* x, int ldx, const bf16* w, bf16* y, int ldy, int rows, int dim, float eps,
                hipStream_t st) {
  if (rows <= 0) return;
  rmsnorm_hf_kernel<<<rows, 256, 0, st>>>(x, ldx, w, y, ldy, dim, eps);
  UH_CHECK_LAUNCH();
}

void idx_pool(const bf16* k, const bf16* gs, const float* ape, bf16* out, int p0, int np, int pool, int D,
              hipStream_t st) {
  if (pool > 8) throw std::runtime_error("idx_pool: pool > 8");
  if (np <= 0) return;
  idx_pool_kernel<<<cdiv(size_t(np) * D, 256), 256, 0, st>>>(k, gs, ape, out, p0, np, pool, D);
  UH_CHECK_LAUNCH();
}

void route_sigmoid(const float* logits, const float* bias, int32_t* sel, float* weights, int T, int E, int K,
                   float scale, hipStream_t st) {
  if (K > 16) throw std::runtime_error("route_sigmoid: K > 16");
  if (T <= 0) return;
  route_sigmoid_kernel<<<cdiv(size_t(T), 64), 64, 0, st>>>(logits, bias, sel, weights, T, E, K, scale);
  UH_CHECK_LAUNCH();
}

}  // namespace unholy::kernels
