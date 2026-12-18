// Skinny GEMMs (M <= 32 rows: decode, small batches): one wave per output column, K split across the
// 32 lanes in 16-element chunks, a wave reduction at the end. Bandwidth-bound on the weights, which
// is the right bound at small M (the 64-row WMMA tiles leave most of the GPU idle there).
//
// Numerics follow the WMMA/reference kernels: fp32 accumulation, in a different fp32 order.
#include <algorithm>
#include <cstdlib>
#include <type_traits>

#include "kernels/dev.hip.hpp"
#include "kernels/gemv.hpp"
#include "rt/hip.hpp"

namespace unholy::kernels {

using namespace unholy::dev;

namespace {

constexpr int WAVES = 8, NT = WAVES * 32, MAXM = 32;  // MAXM: rows supported (kernels templated on R <= MAXM)

__device__ __forceinline__ void load16_bf16(const bf16* p, float* v) {
  const uint4 q0 = *reinterpret_cast<const uint4*>(p), q1 = *reinterpret_cast<const uint4*>(p + 8);
  const uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[2 * i] = __uint_as_float(w[i] << 16);
    v[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}

// Weight loaders for bf16_cols: the 16 weights of column n from k (k % 16 == 0) as f32.
struct Bf16Weights {
  const bf16* w;
  __device__ __forceinline__ void load(int n, int k, int K, float* v) const { load16_bf16(w + size_t(n) * K + k, v); }
};
// MXFP8: e4m3 codes [N][K] and per 32 of a row a power-of-two scale as its f32 exponent byte [N][K / 32]. A lane's 16
// weights are inside one 32-block; each is code x 2^(e - 127), exactly the bf16 weight it was packed from.
struct Mxfp8Weights {
  const uint8_t* codes;
  const uint8_t* scales;
  __device__ __forceinline__ void load(int n, int k, int K, float* v) const {
    const uint4 q = *reinterpret_cast<const uint4*>(codes + size_t(n) * K + k);
    const float s = __uint_as_float(uint32_t(scales[(size_t(n) * K + k) / 32]) << 23);
    e4m3x4_scaled(q.x, s, v);
    e4m3x4_scaled(q.y, s, v + 4);
    e4m3x4_scaled(q.z, s, v + 8);
    e4m3x4_scaled(q.w, s, v + 12);
  }
};

template <typename TOut>
__device__ __forceinline__ void store(TOut* c, size_t i, float v) {
  if constexpr (sizeof(TOut) == 2) c[i] = f32_to_bf16(v);
  else c[i] = v;
}

// A wave computes C columns (n0 .. n0 + C - 1; C = 1 by default): per column, the lanes' K partition, the
// 16-element fma chains and the wave reduction do not depend on C. Rows are unrolled up to MAXM with uniform
// guards (m < M).

// bf16 weights x bf16 activations: the wave's columns n0 .. n0 + C - 1 (< N).
// scale != 0 (bf16 outputs): each output rounded to bf16, then times scale.
// bf16 activation rows for 512-input steps in LDS, staged a step ahead (bf16_cols' kLds path): row m at a + m * lda;
// each thread's 16-byte pieces of step s + 1 load while step s is computed (at 6 rows every wave loading them read
// ~6x the weights' bytes).
template <int R>
struct Bf16Stage {
  static constexpr int PF = (R * 64 + NT - 1) / NT;
  uint16_t (*s)[R][512];
  uint4 pa[PF];
  __device__ __forceinline__ void prefetch(const bf16* a, size_t lda, int M, int k0) {
#pragma unroll
    for (int i = 0; i < PF; ++i) {
      const int piece = int(threadIdx.x) + i * NT, m = piece >> 6;
      if (m < M) pa[i] = *reinterpret_cast<const uint4*>(a + size_t(m) * lda + k0 + (piece & 63) * 8);
    }
  }
  __device__ __forceinline__ void stage(int buf, int M) {
#pragma unroll
    for (int i = 0; i < PF; ++i) {
      const int piece = int(threadIdx.x) + i * NT, m = piece >> 6;
      if (m < M) *reinterpret_cast<uint4*>(&s[buf][m][(piece & 63) * 8]) = pa[i];
    }
  }
  __device__ __forceinline__ void load(int buf, int m, int lane, float* v) const {
    const uint4 q0 = *reinterpret_cast<const uint4*>(&s[buf][m][lane * 16]);
    const uint4 q1 = *reinterpret_cast<const uint4*>(&s[buf][m][lane * 16 + 8]);
    const uint32_t w[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[2 * i] = __uint_as_float(w[i] << 16);
      v[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
  }
};

// kLds (M >= 2, R <= 16; every wave of the block calls it, valid: the wave has columns): the activations through
// Bf16Stage. The same values and arithmetic.
// WL: the weights' loader (Bf16Weights, Mxfp8Weights): the same arithmetic on the values it gives.
template <int C, int R, typename TOut, bool kLds = false, typename WL = Bf16Weights>
__device__ __forceinline__ void bf16_cols(const bf16* a, int lda, WL wl, TOut* c, int ldc, int M, int N, int K,
                                          int n0, int lane, float scale = 0.0f, bool valid = true) {
  const int nc = valid ? min(C, N - n0) : 0;
  Bf16Stage<R> sg;
  if constexpr (kLds) {
    __shared__ alignas(16) uint16_t lds_a[2][R][512];
    sg.s = lds_a;
    sg.prefetch(a, lda, M, 0);
    sg.stage(0, M);
    lds_barrier();
  }
  float acc[C][R] = {};
  for (int k0 = 0, step = 0; k0 < K; k0 += 512, ++step) {
    const int k = k0 + lane * 16, buf = step & 1;
    float wv[C][16];
#pragma unroll
    for (int j = 0; j < C; ++j)
      if (j < nc) wl.load(n0 + j, k, K, wv[j]);
    if constexpr (kLds) {
      if (k0 + 512 < K) sg.prefetch(a, lda, M, k0 + 512);
    }
#pragma unroll
    for (int m = 0; m < R; ++m) {
      if (m >= M || nc == 0) break;
      float av[16];
      if constexpr (kLds) sg.load(buf, m, lane, av);
      else load16_bf16(a + size_t(m) * lda + k, av);
#pragma unroll
      for (int j = 0; j < C; ++j) {
        if (j >= nc) break;
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[j][m] = fmaf(av[i], wv[j][i], acc[j][m]);
      }
    }
    if constexpr (kLds) {
      if (k0 + 512 < K) {
        sg.stage(buf ^ 1, M);
        lds_barrier();
      }
    }
  }
  if (nc == 0) return;
#pragma unroll
  for (int j = 0; j < C; ++j)
#pragma unroll
    for (int m = 0; m < R; ++m) {
      if (j >= nc || m >= M) break;
      float v = warp_sum(acc[j][m]);
      if (lane != 0) continue;
      if constexpr (sizeof(TOut) == 2) {
        if (scale != 0.0f) v = bf16_to_f32(f32_to_bf16(v)) * scale;
      }
      store(c, size_t(m) * ldc + n0 + j, v);
    }
}
template <int C, int R, typename TOut, typename WL = Bf16Weights>
__global__ __launch_bounds__(NT) void gemv_bf16_kernel(const bf16* a, int lda, WL w, TOut* c, int ldc, int M, int N,
                                                       int K, float scale) {
  const int n0 = (blockIdx.x * WAVES + (threadIdx.x >> 5)) * C;
  if constexpr (R <= 16) {
    if (M >= 2 && N <= 65536) {  // not the LM head: its waves' activation reads hit in L1 already (5% slower staged)
      if (int(blockIdx.x) * WAVES * C < N)  // blocks with a column: all their waves take the staging's barriers
        bf16_cols<C, R, TOut, true, WL>(a, lda, w, c, ldc, M, N, K, n0, threadIdx.x & 31, scale, n0 < N);
      return;
    }
  }
  if (n0 < N) bf16_cols<C, R, TOut, false, WL>(a, lda, w, c, ldc, M, N, K, n0, threadIdx.x & 31, scale);
}
// K < 512 (K % 64 == 0): a wave per 8 columns, 4 lanes per column, each lane K / 4 consecutive values of it (the
// per-512 layout above would leave most lanes idle).
template <int R, typename TOut>
__device__ __forceinline__ void bf16_smallk_cols(const bf16* a, int lda, const bf16* w, TOut* c, int ldc, int M, int N,
                                                 int K, int block) {
  const int lane = threadIdx.x & 31, n = (block * WAVES + (threadIdx.x >> 5)) * 8 + (lane >> 2);
  const int kq = K / 4, k0 = (lane & 3) * kq;
  float acc[R] = {};
  if (n < N)
    for (int k = k0; k < k0 + kq; k += 16) {
      float wv[16];
      load16_bf16(w + size_t(n) * K + k, wv);
#pragma unroll
      for (int m = 0; m < R; ++m) {
        if (m >= M) break;
        float av[16];
        load16_bf16(a + size_t(m) * lda + k, av);
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[m] = fmaf(av[i], wv[i], acc[m]);
      }
    }
#pragma unroll
  for (int m = 0; m < R; ++m) {
    if (m >= M) break;
    float v = acc[m];
    v += xor_lane<1>(v);
    v += xor_lane<2>(v);
    if ((lane & 3) == 0 && n < N) store(c, size_t(m) * ldc + n, v);
  }
}
template <int R, typename TOut>
__global__ __launch_bounds__(NT) void gemv_bf16_smallk_kernel(const bf16* a, int lda, const bf16* w, TOut* c, int ldc,
                                                              int M, int N, int K) {
  bf16_smallk_cols<R, TOut>(a, lda, w, c, ldc, M, N, K, blockIdx.x);
}
int g_force_cols = 0;
// On gfx1201 a kernel whose grid fills every wave slot of the card exactly (2048 waves: 64 CUs at 16 per SIMD, e.g.
// 253-256 blocks of 8 waves; also 509-512) runs its blocks in ~6 us but takes ~22 us to complete; with LDS or
// registers limiting the blocks per CU it does not, and a kernel much longer than that hides most of it. For these
// 8-wave blocks one idle block per shader engine more (the GEMVs skip columns past N) avoids it (measured on retired
// models: two 8192-column small-K GEMVs, 256 blocks, 22 -> 9 us; a 512-block GEMV 37 -> 21 us).
int pad_grid(int blocks) { return blocks % 256 == 0 ? blocks + 4 : blocks; }

// Columns per wave: 1. With the weights streamed from DRAM (unholy-gemv-test) more columns per wave only
// cost occupancy; the template stays for tuning (gemv_force_cols).
int cols_per_wave(int) { return g_force_cols ? g_force_cols : 1; }
int blocks_for(int cols, int C) { return pad_grid((cols + WAVES * C - 1) / (WAVES * C)); }

// Calls f(std::integral_constant<int, R>) with the smallest row capacity R in {8, 16, 32} >= M.
template <typename F>
void by_rows(int M, F&& f) {
  if (M <= 8) f(std::integral_constant<int, 8>{});
  else if (M <= 16) f(std::integral_constant<int, 16>{});
  else f(std::integral_constant<int, 32>{});
}

}  // namespace

int gemv_max_rows() {
  static const int v = [] {
    const char* e = std::getenv("UNHOLY_GEMV_ROWS");
    return e ? std::clamp(std::atoi(e), 1, int(kGemvRowsCap)) : 8;
  }();
  return v;
}

void gemv_force_cols(int c) { g_force_cols = c == 1 || c == 2 || c == 4 ? c : 0; }

template <typename TOut>
void gemv_bf16_any(const bf16* a, int lda, const bf16* w, TOut* c, int ldc, int M, int N, int K, hipStream_t st,
                   float scale = 0.0f) {
  const Bf16Weights wl{w};
  if (M <= MAXM && K < 512 && K % 64 == 0) {
    if (scale != 0.0f) throw std::runtime_error("gemv_bf16: scale needs K >= 512");
    by_rows(M, [&](auto r) {
      gemv_bf16_smallk_kernel<decltype(r)::value, TOut>
          <<<pad_grid((N + WAVES * 8 - 1) / (WAVES * 8)), NT, 0, st>>>(a, lda, w, c, ldc, M, N, K);
    });
    UH_CHECK_LAUNCH();
    return;
  }
  if (M > MAXM || K % 512) throw std::runtime_error("gemv_bf16: M > 32, or K % 512 (K >= 512) or K % 64");
  const auto go = [&](auto r) {
    constexpr int R = decltype(r)::value;
    switch (cols_per_wave(N)) {
      case 4: gemv_bf16_kernel<4, R, TOut><<<blocks_for(N, 4), NT, 0, st>>>(a, lda, wl, c, ldc, M, N, K, scale); break;
      case 2: gemv_bf16_kernel<2, R, TOut><<<blocks_for(N, 2), NT, 0, st>>>(a, lda, wl, c, ldc, M, N, K, scale); break;
      default: gemv_bf16_kernel<1, R, TOut><<<blocks_for(N, 1), NT, 0, st>>>(a, lda, wl, c, ldc, M, N, K, scale);
    }
  };
  by_rows(M, go);
  UH_CHECK_LAUNCH();
}
void gemv_bf16(const bf16* a, int lda, const bf16* w, bf16* c, int ldc, int M, int N, int K, hipStream_t st,
               float scale) {
  gemv_bf16_any(a, lda, w, c, ldc, M, N, K, st, scale);
}
void gemv_bf16_f32out(const bf16* a, int lda, const bf16* w, float* c, int ldc, int M, int N, int K, hipStream_t st) {
  gemv_bf16_any(a, lda, w, c, ldc, M, N, K, st);
}
void gemv_mxfp8(const bf16* a, int lda, const uint8_t* codes, const uint8_t* scales, bf16* c, int ldc, int M, int N,
                int K, hipStream_t st) {
  if (M > MAXM || K % 512) throw std::runtime_error("gemv_mxfp8: M > 32 or K % 512");
  const Mxfp8Weights wl{codes, scales};
  by_rows(M, [&](auto r) {
    constexpr int R = decltype(r)::value;
    switch (cols_per_wave(N)) {
      case 4: gemv_bf16_kernel<4, R, bf16, Mxfp8Weights><<<blocks_for(N, 4), NT, 0, st>>>(a, lda, wl, c, ldc, M, N, K, 0.0f); break;
      case 2: gemv_bf16_kernel<2, R, bf16, Mxfp8Weights><<<blocks_for(N, 2), NT, 0, st>>>(a, lda, wl, c, ldc, M, N, K, 0.0f); break;
      default: gemv_bf16_kernel<1, R, bf16, Mxfp8Weights><<<blocks_for(N, 1), NT, 0, st>>>(a, lda, wl, c, ldc, M, N, K, 0.0f);
    }
  });
  UH_CHECK_LAUNCH();
}
}  // namespace unholy::kernels
