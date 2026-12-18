// Kernels kept from GLM-5.3-Flash (kernels/glm_fast.hpp).
#include "kernels/glm_fast.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

#include "kernels/dev.hip.hpp"
#include "rt/hip.hpp"

namespace unholy::kernels {

using namespace unholy::dev;

namespace {

inline int cdiv(size_t a, int b) { return int((a + b - 1) / b); }

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

// One block of 128 threads per token: K rounds of a block-wide argmax of sigmoid(logit) + bias (ties: lower index).
__global__ __launch_bounds__(128) void route_kernel(const float* logits, const float* bias, int32_t* sel,
                                                    float* weights, int E, int K, float scale) {
  __shared__ float sv[512];
  __shared__ float rv[4];
  __shared__ int ri[4];
  __shared__ int chosen[16];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* lr = logits + size_t(t) * E;
  for (int e = tid; e < E; e += 128) sv[e] = sigmoidf(lr[e]) + bias[e];
  __syncthreads();
  for (int k = 0; k < K; ++k) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int e = tid; e < E; e += 128)
      if (sv[e] > bv) bv = sv[e], bi = e;  // ascending e: the lowest index among equals
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor(bv, o, 32);
      const int oi = __shfl_xor(bi, o, 32);
      if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if (lane == 0) rv[warp] = bv, ri[warp] = bi;
    __syncthreads();
    if (tid == 0) {
      for (int w = 1; w < 4; ++w)
        if (rv[w] > rv[0] || (rv[w] == rv[0] && ri[w] < ri[0])) rv[0] = rv[w], ri[0] = ri[w];
      chosen[k] = ri[0];
      sv[ri[0]] = -INFINITY;
    }
    __syncthreads();
  }
  if (tid == 0) {
    for (int a = 1; a < K; ++a)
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
}

__global__ void add_bf16_kernel(bf16* x, const bf16* y, size_t n) {
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    x[i] = f32_to_bf16(bf16_to_f32(x[i]) + bf16_to_f32(y[i]));
}

// One block of 256 threads per row: argmax (lowest id among equals), then the softmax probability of it.
__global__ __launch_bounds__(256) void argmax_conf_kernel(const float* logits, int V, int32_t* tok, float* conf) {
  __shared__ float rv[8];
  __shared__ int ri[8];
  __shared__ float red[32];
  const float* row = logits + size_t(blockIdx.x) * V;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int v = tid; v < V; v += 256)
    if (row[v] > bv) bv = row[v], bi = v;
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor(bv, o, 32);
    const int oi = __shfl_xor(bi, o, 32);
    if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
  }
  if (lane == 0) rv[warp] = bv, ri[warp] = bi;
  __syncthreads();
  if (tid == 0)
    for (int w = 1; w < 8; ++w)
      if (rv[w] > rv[0] || (rv[w] == rv[0] && ri[w] < ri[0])) rv[0] = rv[w], ri[0] = ri[w];
  __syncthreads();
  const float mx = rv[0];
  float s = 0.0f;
  for (int v = tid; v < V; v += 256) s += expf(row[v] - mx);
  s = block_sum(s, red);
  if (tid == 0) {
    tok[blockIdx.x] = ri[0];
    conf[blockIdx.x] = 1.0f / s;
  }
}

// Order-preserving map of fp32 -> uint32 (larger float -> larger key).
__device__ __forceinline__ uint32_t sort_key(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// One block (256 threads) per segment: kernels::topk_rows' radix select (4 passes of 8 bits; keys above the
// threshold, then ties by lowest position; -inf never taken), sorted by (value desc, position asc). Segment `seg`
// of row r: vals + r * ld + seg * span, n entries; out_val / out_idx [k] at out_off; an entry's index is
// map[position] when map is given, else seg * span + position. A segment of <= kGlmTopkSeg entries is read once into
// LDS (the passes over it from L2 were most of the time); each pass's bin comes from suffix sums over the histogram
// (a wave scan per 32 bins) instead of one thread walking it.
__global__ __launch_bounds__(256) void topk_seg_kernel(const float* vals, size_t ld, int span, int ncols, int k,
                                                       const int32_t* map, size_t map_ld, float* out_val,
                                                       int32_t* out_idx, size_t out_ld) {
  __shared__ uint32_t hist[256], wsum[8];
  __shared__ uint32_t prefix_sel, need_sel, nvalid, count_above;
  __shared__ uint32_t skey[kGlmTopkSeg];
  __shared__ uint32_t sel_keys[1024];
  __shared__ int32_t sel_pos[1024];
  const int seg = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int c0 = seg * span, n = min(span, ncols - c0);
  const float* row = vals + size_t(r) * ld + c0;
  const uint32_t neg_inf_key = sort_key(-INFINITY);
  const bool cached = n <= kGlmTopkSeg;
  const auto key_at = [&](int i) { return cached ? skey[i] : sort_key(row[i]); };
  if (tid == 0) nvalid = 0;
  __syncthreads();
  uint32_t local = 0;
  for (int i = tid; i < n; i += 256) {
    const uint32_t key = sort_key(row[i]);
    if (cached) skey[i] = key;
    local += key > neg_inf_key;
  }
  atomicAdd(&nvalid, local);
  __syncthreads();
  const uint32_t want = min(uint32_t(k), nvalid);
  uint32_t prefix = 0, need = want;
  if (want > 0) {
    for (int pass = 3; pass >= 0; --pass) {
      hist[tid] = 0;
      __syncthreads();
      const uint32_t mask_hi = pass == 3 ? 0u : (0xffffffffu << ((pass + 1) * 8));
      for (int i = tid; i < n; i += 256) {
        const uint32_t key = key_at(i);
        if (key <= neg_inf_key || (key & mask_hi) != (prefix & mask_hi)) continue;
        atomicAdd(&hist[(key >> (pass * 8)) & 0xff], 1u);
      }
      __syncthreads();
      // The highest bin b whose suffix sum (bins >= b) reaches need (bin 0 if none): above = the bins past it.
      const uint32_t h = hist[tid];
      uint32_t sfx = h;
      for (int o = 1; o < 32; o <<= 1) {
        const uint32_t t = __shfl_down(sfx, o, 32);
        if (lane + o < 32) sfx += t;
      }
      if (lane == 0) wsum[wave] = sfx;
      __syncthreads();
      for (int w = wave + 1; w < 8; ++w) sfx += wsum[w];
      const uint32_t above = sfx - h;
      if (above < need && (sfx >= need || tid == 0)) {
        prefix_sel = prefix | (uint32_t(tid) << (pass * 8));
        need_sel = need - above;
      }
      __syncthreads();
      prefix = prefix_sel;
      need = need_sel;
    }
  }
  if (tid == 0) count_above = 0;
  __syncthreads();
  for (int i = tid; i < n && want > 0; i += 256) {
    const uint32_t key = key_at(i);
    if (key > prefix && key > neg_inf_key) {
      const uint32_t slot = atomicAdd(&count_above, 1u);
      sel_keys[slot] = key;
      sel_pos[slot] = i;
    }
  }
  __syncthreads();
  if (threadIdx.x < 32 && want > 0) {
    const uint32_t base = count_above;
    uint32_t taken = 0;
    for (int i0 = 0; i0 < n && taken < need; i0 += 32) {
      const int i = i0 + threadIdx.x;
      const bool tie = i < n && key_at(i) == prefix;
      const uint64_t ballot = __ballot(tie);
      const uint32_t before = __popcll(ballot & ((1ull << threadIdx.x) - 1));
      if (tie && taken + before < need) {
        sel_keys[base + taken + before] = prefix;
        sel_pos[base + taken + before] = i;
      }
      taken += __popcll(ballot);
    }
  }
  __syncthreads();
  int size = 1;
  while (size < k) size <<= 1;
  for (int i = threadIdx.x; i < size; i += blockDim.x)
    if (uint32_t(i) >= want) {
      sel_keys[i] = 0;
      sel_pos[i] = 0x7fffffff;
    }
  __syncthreads();
  for (int len = 2; len <= size; len <<= 1)
    for (int stride = len >> 1; stride > 0; stride >>= 1) {
      for (int i = threadIdx.x; i < size; i += blockDim.x) {
        const int j = i ^ stride;
        if (j > i) {
          const bool desc = (i & len) == 0;
          const bool i_first = sel_keys[i] > sel_keys[j] || (sel_keys[i] == sel_keys[j] && sel_pos[i] < sel_pos[j]);
          if (desc ? !i_first : i_first) {
            const uint32_t tk = sel_keys[i];
            sel_keys[i] = sel_keys[j];
            sel_keys[j] = tk;
            const int32_t tp = sel_pos[i];
            sel_pos[i] = sel_pos[j];
            sel_pos[j] = tp;
          }
        }
      }
      __syncthreads();
    }
  const size_t ob = size_t(r) * out_ld + size_t(seg) * k;
  for (int i = threadIdx.x; i < k; i += blockDim.x) {
    const bool ok = uint32_t(i) < want;
    const int p = sel_pos[i];
    if (out_val) out_val[ob + i] = ok ? row[p] : -INFINITY;
    out_idx[ob + i] = ok ? (map ? map[size_t(r) * map_ld + c0 + p] : c0 + p) : -1;
  }
}

// Block-stride over the compact tokens; each thread sums 8 columns (16-byte loads, two 16-byte stores).
__global__ __launch_bounds__(256) void remote_partial_kernel(const bf16* pair_out, const int32_t* u2p,
                                                             const int* n_tokens, float* dst, int K, int dim) {
  const int U = *n_tokens, cols = dim / 8;
  for (int u = blockIdx.x; u < U; u += gridDim.x)
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
      float acc[8] = {};
      for (int j = 0; j < K; ++j) {
        const int p = u2p[size_t(u) * K + j];
        if (p < 0) continue;
        const uint4 r = reinterpret_cast<const uint4*>(pair_out + size_t(p) * dim)[c];
        const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          acc[2 * k] += bf16_to_f32(uint16_t(w[k]));
          acc[2 * k + 1] += bf16_to_f32(uint16_t(w[k] >> 16));
        }
      }
      float4* d = reinterpret_cast<float4*>(dst + size_t(u) * dim + size_t(c) * 8);
      d[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
      d[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
  __threadfence_system();
}

}  // namespace

}  // namespace unholy::kernels

namespace unholy::kernels {

void glm_route(const float* logits, const float* bias, int32_t* sel, float* weights, int T, int E, int K, float scale,
               hipStream_t st) {
  if (E > 512 || K > 16) throw std::runtime_error("glm_route: E > 512 or K > 16");
  if (T <= 0) return;
  route_kernel<<<T, 128, 0, st>>>(logits, bias, sel, weights, E, K, scale);
  UH_CHECK_LAUNCH();
}

}  // namespace unholy::kernels

namespace unholy::kernels {

void glm_add_bf16(bf16* x, const bf16* y, size_t n, hipStream_t st) {
  if (n == 0) return;
  add_bf16_kernel<<<std::min(cdiv(n, 256), 4096), 256, 0, st>>>(x, y, n);
  UH_CHECK_LAUNCH();
}

void glm_argmax_conf(const float* logits, int rows, int V, int32_t* tok, float* conf, hipStream_t st) {
  if (rows <= 0) return;
  argmax_conf_kernel<<<rows, 256, 0, st>>>(logits, V, tok, conf);
  UH_CHECK_LAUNCH();
}

}  // namespace unholy::kernels

namespace unholy::kernels {

size_t glm_topk_cand_bytes(int rows, int cols, int k) {
  const size_t segs = size_t((cols + kGlmTopkSeg - 1) / kGlmTopkSeg);
  return size_t(rows) * segs * k * 8;
}

void glm_topk(const float* scores, int ld, int n, int cols, int k, int32_t* idx, void* cand, hipStream_t st) {
  if (n <= 0 || cols <= 0) return;
  if (k > 1024) throw std::runtime_error("glm_topk: k > 1024");
  // UNHOLY_GLM_TOPK_SEG (tests): a smaller segment, so short sequences take the two-stage path (cand must hold the
  // extra segments: Hy4's indexer scratch has room for 8).
  static const int seg_len = [] {
    const char* v = std::getenv("UNHOLY_GLM_TOPK_SEG");
    return v ? std::clamp(std::atoi(v), 1, kGlmTopkSeg) : kGlmTopkSeg;
  }();
  if (cols <= seg_len) {
    topk_seg_kernel<<<dim3(1, n), 256, 0, st>>>(scores, size_t(ld), cols, cols, k, nullptr, 0, nullptr, idx, size_t(k));
    UH_CHECK_LAUNCH();
    return;
  }
  const int segs = (cols + seg_len - 1) / seg_len;
  float* cv = static_cast<float*>(cand);
  int32_t* ci = reinterpret_cast<int32_t*>(cv + size_t(n) * segs * k);
  const size_t cl = size_t(segs) * k;
  topk_seg_kernel<<<dim3(segs, n), 256, 0, st>>>(scores, size_t(ld), seg_len, cols, k, nullptr, 0, cv, ci, cl);
  UH_CHECK_LAUNCH();
  topk_seg_kernel<<<dim3(1, n), 256, 0, st>>>(cv, cl, int(cl), int(cl), k, ci, cl, nullptr, idx, size_t(k));
  UH_CHECK_LAUNCH();
}

void glm_remote_partial(const bf16* pair_out, const int32_t* u2p, const int* n_tokens, float* dst, int K, int dim,
                        int max_tokens, hipStream_t st) {
  if (max_tokens <= 0) return;
  remote_partial_kernel<<<std::min(max_tokens, 1024), 256, 0, st>>>(pair_out, u2p, n_tokens, dst, K, dim);
  UH_CHECK_LAUNCH();
}

}  // namespace unholy::kernels

