// WMMA GEMMs for the bf16 dense projections (fast path; references in kernels/ref_gemm.hip).
//
// gemm_bf16_wmma (gfx11 + gfx12): bf16 WMMA with fp32 accumulators, bf16 weights and activations. A
// reference's fp32 linears (router, head) that take x.float() of a bf16 tensor have products exact in bf16
// WMMA too; only the fp32 summation order differs.
//
// Tiles: 64 x 128 per 256-thread block, wave w owns columns [16w, 16w + 16) of the tile and all 4
// row fragments. Fragment layouts (wave32): gfx11 A/B lane l = row/col l%16 with all 16 k (halves
// replicated), C lane l holds C[2i + l/16][l%16]; gfx12 A/B lane l = row/col l%16 with k (l/16)*8..+7, C
// lane l holds C[(l/16)*8 + i][l%16].
//
// Steps of a few rows (multi-row verify steps: 9-64) take a skinny kernel with every output's arithmetic
// unchanged and far more workgroups streaming the weights: a wave per (16 columns, 16 rows).
// unholy-gemv-test checks it bit for bit against the tiles.
#include "kernels/gemm_wmma.hpp"

#include <cstdlib>
#include <string>

#include "kernels/dev.hip.hpp"
#include "rt/hip.hpp"

namespace unholy::kernels {

using namespace unholy::dev;

namespace {

typedef float float8_t __attribute__((ext_vector_type(8)));
typedef __bf16 bf16x8_t __attribute__((ext_vector_type(8)));
typedef __bf16 bf16x16_t __attribute__((ext_vector_type(16)));

constexpr int BM = 128, BN = 128, NT = 256, KS = 64, STR = KS + 8;

__device__ __forceinline__ int c_row(int i, int e, int lane) {
#if defined(UH_GFX12)
  return i * 16 + (lane >> 4) * 8 + e;
#else
  return i * 16 + 2 * e + (lane >> 4);
#endif
}

// ---- bf16 x bf16 ----
// Grouped (blockIdx.z = g): A row m of group g at A + (m * a_rows_stride + g * a_group_stride), W rows
// g * N + n, C at C + m * ldc + g * c_group_stride. Tiles of up to BM rows x BN columns, 64-K slabs with the next
// slab's loads in registers during the WMMAs (lds_barrier keeps gfx12's barrier from waiting on global loads), each
// thread staging one column's half of the slab. Same k order and per-element arithmetic as the 64 x 32 kernel.
template <typename TOut>
__global__ __launch_bounds__(NT) void bf16_kernel(const bf16* __restrict__ A, int lda, size_t a_group,
                                                  const bf16* __restrict__ W, TOut* __restrict__ C, int ldc,
                                                  size_t c_group, int M, int N, int K) {
#if defined(UH_GFX12) || defined(UH_GFX11)
  __shared__ alignas(16) uint16_t sA[BM * STR];
  __shared__ alignas(16) uint16_t sW[BN * STR];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN, g = blockIdx.z;
  const int mtiles = (min(BM, M - m0) + 15) >> 4;
  const bf16* Ag = A + size_t(g) * a_group + size_t(m0) * lda;
  const size_t wrow0 = size_t(g) * N + n0;
  float8_t acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[i][e] = 0.0f;
  const int wcol = tid & 127, whalf = tid >> 7;
  uint4 ra[4], rw[4];
  const auto load_slab = [&](int k0) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int idx = tid + q * NT, r = idx >> 3, c = (idx & 7) * 8;
      ra[q] = m0 + r < M && k0 + c < K ? *reinterpret_cast<const uint4*>(Ag + size_t(r) * lda + k0 + c)
                                       : uint4{0, 0, 0, 0};
    }
    const int c0 = k0 + whalf * 32;
#pragma unroll
    for (int q = 0; q < 4; ++q)
      rw[q] = n0 + wcol < N && c0 + q * 8 < K ? *reinterpret_cast<const uint4*>(W + (wrow0 + wcol) * K + c0 + q * 8)
                                               : uint4{0, 0, 0, 0};
  };
  load_slab(0);
  for (int k0 = 0; k0 < K; k0 += KS) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int idx = tid + q * NT, r = idx >> 3, c = (idx & 7) * 8;
      *reinterpret_cast<uint4*>(&sA[r * STR + c]) = ra[q];
    }
    uint16_t* dst = &sW[wcol * STR + whalf * 32];
#pragma unroll
    for (int q = 0; q < 4; ++q) *reinterpret_cast<uint4*>(dst + q * 8) = rw[q];
    if (k0 + KS < K) load_slab(k0 + KS);
    lds_barrier();
#pragma unroll
    for (int kk = 0; kk < KS; kk += 16) {
#if defined(UH_GFX12)
      const int ko = kk + (lane >> 4) * 8;
      const bf16x8_t bfv = *reinterpret_cast<const bf16x8_t*>(&sW[(wave * 16 + (lane & 15)) * STR + ko]);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (i < mtiles) {
          const bf16x8_t afv = *reinterpret_cast<const bf16x8_t*>(&sA[(i * 16 + (lane & 15)) * STR + ko]);
          acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(afv, bfv, acc[i]);
        }
#else
      const uint16_t* pb = &sW[(wave * 16 + (lane & 15)) * STR + kk];
      const bf16x8_t b0 = *reinterpret_cast<const bf16x8_t*>(pb), b1 = *reinterpret_cast<const bf16x8_t*>(pb + 8);
      const bf16x16_t bfv = __builtin_shufflevector(b0, b1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (i < mtiles) {
          const uint16_t* pa = &sA[(i * 16 + (lane & 15)) * STR + kk];
          const bf16x8_t a0 = *reinterpret_cast<const bf16x8_t*>(pa), a1 = *reinterpret_cast<const bf16x8_t*>(pa + 8);
          const bf16x16_t afv = __builtin_shufflevector(a0, a1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
          acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(afv, bfv, acc[i]);
        }
#endif
    }
    lds_barrier();
  }
  const int n = n0 + wave * 16 + (lane & 15);
  TOut* Cg = C + size_t(g) * c_group;
  if (n < N)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i >= mtiles) break;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int m = m0 + c_row(i, e, lane);
        if (m < M) {
          if constexpr (sizeof(TOut) == 2) Cg[size_t(m) * ldc + n] = f32_to_bf16(acc[i][e]);
          else Cg[size_t(m) * ldc + n] = acc[i][e];
        }
      }
    }
#endif
}

// ---- bf16 x bf16, M <= 64, gfx12 ----
// bf16_kernel's arithmetic per element (one WMMA chain over all of K, 16 at a time, from zero), a wave per
// (16-column tile, 16-row fragment): its fragments loaded
// straight from global memory (zero rows past M). The waves of one column tile are neighbours in a block,
// so the weights come from DRAM once; N / 16 x fragments chains run at once instead of N / 128 blocks.
template <typename TOut>
__global__ __launch_bounds__(128) void bf16_skinny_kernel(const bf16* __restrict__ A, int lda, size_t a_group,
                                                          const bf16* __restrict__ W, TOut* __restrict__ C, int ldc,
                                                          size_t c_group, int M, int N, int K, int frags) {
#if defined(UH_GFX12)
  const int lane = threadIdx.x & 31, g = blockIdx.z;
  const int p = int(blockIdx.x) * 4 + (threadIdx.x >> 5), fi = p % frags, nw = p / frags * 16;
  if (nw >= N) return;
  const int n = nw + (lane & 15), ko = (lane >> 4) * 8, m = fi * 16 + (lane & 15);
  const size_t row = size_t(g) * N + min(n, N - 1);  // columns past N read a valid row, never stored
  const bf16* Am = A + size_t(g) * a_group + size_t(m) * lda + ko;
  float8_t acc;
  for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
#pragma unroll 8
  for (int k0 = 0; k0 < K; k0 += 16) {
    const bf16x8_t bfv = *reinterpret_cast<const bf16x8_t*>(W + row * K + k0 + ko);
    uint4 av = {0, 0, 0, 0};
    if (m < M) av = *reinterpret_cast<const uint4*>(Am + k0);
    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(*reinterpret_cast<const bf16x8_t*>(&av), bfv, acc);
  }
  if (n >= N) return;
  TOut* Cg = C + size_t(g) * c_group;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int r = c_row(fi, e, lane);
    if (r < M) {
      if constexpr (sizeof(TOut) == 2) Cg[size_t(r) * ldc + n] = f32_to_bf16(acc[e]);
      else Cg[size_t(r) * ldc + n] = acc[e];
    }
  }
#endif
}

dim3 grid_for(int M, int N, int groups = 1) { return dim3((N + BN - 1) / BN, (M + BM - 1) / BM, groups); }

// gfx12 on the current device (the skinny kernels are gfx12-only).
bool dev_gfx12() {
  static int by_dev[64] = {};
  int dev = 0;
  UH_CHECK(hipGetDevice(&dev));
  if (!by_dev[dev]) {
    hipDeviceProp_t p{};
    UH_CHECK(hipGetDeviceProperties(&p, dev));
    by_dev[dev] = std::string(p.gcnArchName).rfind("gfx12", 0) == 0 ? 2 : 1;
  }
  return by_dev[dev] == 2;
}

// bf16_kernel or, on gfx12, bf16_skinny_kernel for M <= 64 and N <= 16384 (not the vocabulary head, where
// the tiles are as fast).
template <typename TOut>
void launch_bf16(const bf16* a, int lda, size_t a_group, const bf16* w, TOut* c, int ldc, size_t c_group, int M,
                 int N, int K, int G, bool skinny, hipStream_t st) {
  if (skinny && M <= 64 && N <= 16384 && K % 128 == 0 && dev_gfx12()) {
    const int frags = (M + 15) / 16, pairs = (N + 15) / 16 * frags;
    bf16_skinny_kernel<TOut><<<dim3((pairs + 3) / 4, 1, G), 128, 0, st>>>(a, lda, a_group, w, c, ldc, c_group, M, N,
                                                                          K, frags);
  } else {
    bf16_kernel<TOut><<<grid_for(M, N, G), NT, 0, st>>>(a, lda, a_group, w, c, ldc, c_group, M, N, K);
  }
  UH_CHECK_LAUNCH();
}

}  // namespace

namespace {
int g_skinny = -1;
bool use_skinny(int M) {
  static const bool env = [] {
    const char* v = std::getenv("UNHOLY_GEMM_SKINNY");
    return !v || std::string(v) != "0";
  }();
  return M <= 64 && (g_skinny < 0 ? env : g_skinny > 0);
}
}  // namespace

void gemm_force_skinny(int on) { g_skinny = on; }

void gemm_bf16_wmma(const bf16* a, int lda, const bf16* w, bf16* c, int ldc, int M, int N, int K, hipStream_t st) {
  if (K % 32) throw std::runtime_error("gemm_bf16_wmma: K % 32");
  launch_bf16<bf16>(a, lda, 0, w, c, ldc, 0, M, N, K, 1, use_skinny(M), st);
}

void gemm_bf16_f32out_wmma(const bf16* a, int lda, const bf16* w, float* c, int ldc, int M, int N, int K,
                           hipStream_t st) {
  if (K % 32) throw std::runtime_error("gemm_bf16_f32out_wmma: K % 32");
  launch_bf16<float>(a, lda, 0, w, c, ldc, 0, M, N, K, 1, use_skinny(M), st);
}

void gemm_grouped_bf16_wmma(const bf16* a, const bf16* w, bf16* c, int M, int G, int R, int K, hipStream_t st) {
  if (K % 32) throw std::runtime_error("gemm_grouped_bf16_wmma: K % 32");
  launch_bf16<bf16>(a, G * K, size_t(K), w, c, G * R, size_t(R), M, R, K, G, use_skinny(M), st);
}

}  // namespace unholy::kernels
