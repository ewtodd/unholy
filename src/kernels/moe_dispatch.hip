// Device-side MoE dispatch: everything the host used to do between the router and the expert GEMMs.
//
//   moe_count     sel [T, K] -> count [E]
//   moe_plan      count + resident mask -> pair offsets (resident experts first, then remote, each in
//                 ascending expert order), remote0, and the <= kMoeTileRows-row tile lists of both groups
//   moe_scatter   per token: its K picks sorted by expert id; each pick gets a pair row
//                 (off[e] + atomic fill): eidx (token), ewt (weight), row_expert, pidx[t][j]
//
// The row order inside an expert's block depends on atomic arrival order; every expert kernel is
// row-independent and the combine follows pidx (ascending expert per token), so results do not.
#include <algorithm>
#include <stdexcept>

#include "kernels/dev.hip.hpp"
#include "kernels/ref.hpp"
#include "kernels/moe_dispatch.hpp"
#include "rt/hip.hpp"

namespace unholy::kernels {

using namespace unholy::dev;

namespace {

__global__ void moe_count_kernel(const int32_t* sel, int n, int32_t* count, uint32_t* hist) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  atomicAdd(&count[sel[i]], 1);
  if (hist) atomicAdd(&hist[sel[i]], 1u);
}

// One block of NE threads (256 or 512), thread e for expert e (E <= NE): block-wide scans of the pair rows and
// tiles of the resident group and the remote group give the same offsets and tile order as walking the experts
// in order, resident ones first.
template <int NE>
__global__ __launch_bounds__(NE) void moe_plan_kernel(int32_t* count, const uint8_t* resident, int E, int P,
                                                       MoePlan* plan, MoeTile* local_tiles, MoeTile* remote_tiles,
                                                       int32_t* off, int32_t* fill, int max_tiles, int tile_rows) {
  __shared__ int sc[4][NE];  // inclusive scans: local rows, remote rows, local tiles, remote tiles
  const int e = threadIdx.x;
  const bool in = e < E, loc = in && resident[e] != 0;
  const int c = in ? count[e] : 0, nt = (c + tile_rows - 1) / tile_rows;
  const int v[4] = {loc ? c : 0, in && !loc ? c : 0, loc ? nt : 0, in && !loc ? nt : 0};
#pragma unroll
  for (int k = 0; k < 4; ++k) sc[k][e] = v[k];
  __syncthreads();
  for (int d = 1; d < NE; d <<= 1) {
    int add[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) add[k] = e >= d ? sc[k][e - d] : 0;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 4; ++k) sc[k][e] += add[k];
    __syncthreads();
  }
  const int remote0 = sc[0][NE - 1];
  if (in) {
    const int row = loc ? sc[0][e] - v[0] : remote0 + sc[1][e] - v[1];
    const int tile = loc ? sc[2][e] - v[2] : sc[3][e] - v[3];
    MoeTile* dst = loc ? local_tiles : remote_tiles;
    off[e] = row;
    for (int i = 0; i < nt && tile + i < max_tiles; ++i)
      dst[tile + i] = MoeTile{e, row + i * tile_rows, min(tile_rows, c - i * tile_rows)};
    fill[e] = 0;
    count[e] = 0;  // for the next moe_count (saves a memset launch per layer)
  }
  if (e == 0) {
    plan->P = P;
    plan->remote0 = remote0;
    plan->n_local_tiles = min(sc[2][NE - 1], max_tiles);
    plan->n_remote_tiles = min(sc[3][NE - 1], max_tiles);
    plan->n_remote_tokens = 0;
  }
}

__global__ void moe_scatter_kernel(const int32_t* sel, const float* wt, int T, int K, const int32_t* off, int32_t* fill,
                                   int32_t* eidx, float* ewt, int32_t* row_expert, int32_t* pidx) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;
  int es[16];  // K <= 16 (Hy4 flash routes to 16 experts)
  float ws[16];
  for (int j = 0; j < K; ++j) {
    es[j] = sel[size_t(t) * K + j];
    ws[j] = wt[size_t(t) * K + j];
  }
  for (int a = 1; a < K; ++a)  // insertion sort by expert id
    for (int b = a; b > 0 && es[b - 1] > es[b]; --b) {
      const int te = es[b];
      es[b] = es[b - 1];
      es[b - 1] = te;
      const float tw = ws[b];
      ws[b] = ws[b - 1];
      ws[b - 1] = tw;
    }
  for (int j = 0; j < K; ++j) {
    const int e = es[j];
    const int p = off[e] + atomicAdd(&fill[e], 1);
    eidx[p] = t;
    ewt[p] = ws[j];
    row_expert[p] = e;
    pidx[size_t(t) * K + j] = p;
  }
}

// Everything the remote side needs for one layer, written by one kernel (so it is ordered with the
// stream's flag packets like any kernel): the plan, the remote tiles, and the routing weight and expert
// of the remote rows [remote0, P).
__global__ void stage_remote_kernel(const MoePlan* plan, const MoeTile* rtiles, const float* ewt,
                                    const int32_t* row_expert, MoePlan* plan_dst, MoeTile* tiles_dst, float* w_dst,
                                    int32_t* e_dst) {
  const MoePlan p = *plan;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x, n = gridDim.x * blockDim.x;
  if (tid == 0) *plan_dst = p;
  for (int i = tid; i < p.n_remote_tiles; i += n) tiles_dst[i] = rtiles[i];
  for (int i = p.remote0 + tid; i < p.P; i += n) {
    w_dst[i] = ewt[i];
    e_dst[i] = row_expert[i];
  }
  __threadfence_system();
}

// One block of 1024 threads: an exclusive scan of "has a remote pair" over the tokens, 1024 at a time.
__global__ __launch_bounds__(1024) void remote_tokens_kernel(const int32_t* pidx, const int32_t* eidx, int T, int K,
                                                             MoePlan* plan, int32_t* tok2u, int32_t* u2t,
                                                             int32_t* p2u, int32_t* u2p) {
  __shared__ int wsum[32];
  __shared__ int carry;
  const int r0 = plan->remote0, P = plan->P;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, nw = blockDim.x >> 5;
  if (tid == 0) carry = 0;
  __syncthreads();
  for (int base = 0; base < T; base += blockDim.x) {
    const int t = base + tid;
    int f = 0;
    if (t < T)
      for (int j = 0; j < K; ++j) f |= pidx[size_t(t) * K + j] >= r0;
    int v = f;  // inclusive scan within the wave
    for (int o = 1; o < 32; o <<= 1) {
      const int n = __shfl_up(v, o, 32);
      if (lane >= o) v += n;
    }
    if (lane == 31) wsum[wave] = v;
    __syncthreads();
    if (wave == 0) {
      int s = lane < nw ? wsum[lane] : 0;
      for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up(s, o, 32);
        if (lane >= o) s += n;
      }
      if (lane < nw) wsum[lane] = s;
    }
    __syncthreads();
    const int excl = carry + (wave ? wsum[wave - 1] : 0) + v - f;
    if (t < T) {
      tok2u[t] = f ? excl : -1;
      if (f) u2t[excl] = t;
      if (f && u2p)
        for (int j = 0; j < K; ++j) {
          const int p = pidx[size_t(t) * K + j];
          u2p[size_t(excl) * K + j] = p >= r0 ? p : -1;
        }
    }
    __syncthreads();
    if (tid == int(blockDim.x) - 1) carry = excl + f;
    __syncthreads();
  }
  if (tid == 0) plan->n_remote_tokens = carry;
  for (int p = r0 + tid; p < P; p += blockDim.x) p2u[p] = tok2u[eidx[p]];
  __threadfence_system();
}

__global__ void copy_remote_tokens_kernel(const uint16_t* x, int dim, const int32_t* u2t, const MoePlan* plan,
                                          uint16_t* dst) {
  const int cols = dim / 8;  // uint4 units per row
  const size_t n = size_t(plan->n_remote_tokens) * cols;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const size_t u = i / cols, c = i % cols;
    reinterpret_cast<uint4*>(dst + u * dim)[c] = reinterpret_cast<const uint4*>(x + size_t(u2t[u]) * dim)[c];
  }
  __threadfence_system();
}

__device__ __forceinline__ float route_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// glm_fast's route_kernel for token t on one wave: the same scores (sigmoid + bias), the same top K (the largest, the
// lowest index among equals: the reduction order does not matter) and the same weights.
__device__ void route_token_wave(const MoeSmallArgs& a, int t, int lane) {
  constexpr int MAXV = 16;  // E <= 512
  const int E = a.E, K = a.K;
  const float* lr = a.route_logits + size_t(t) * E;
  float sv[MAXV];
#pragma unroll
  for (int i = 0; i < MAXV; ++i) {
    const int e = lane + 32 * i;
    sv[i] = e < E ? route_sigmoid(lr[e]) + a.route_bias[e] : -INFINITY;
  }
  int chosen[16];  // K <= 16 (Hy4 flash)
  for (int k = 0; k < K; ++k) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
#pragma unroll
    for (int i = 0; i < MAXV; ++i)
      if (lane + 32 * i < E && sv[i] > bv) bv = sv[i], bi = lane + 32 * i;
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor(bv, o, 32);
      const int oi = __shfl_xor(bi, o, 32);
      if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    chosen[k] = bi;
#pragma unroll
    for (int i = 0; i < MAXV; ++i)
      if (lane + 32 * i == bi) sv[i] = -INFINITY;
  }
  if (lane == 0) {
    for (int x = 1; x < K; ++x)
      for (int y = x; y > 0 && chosen[y - 1] > chosen[y]; --y) {
        const int c = chosen[y];
        chosen[y] = chosen[y - 1];
        chosen[y - 1] = c;
      }
    float s[16], sum = 0.0f;
    for (int k = 0; k < K; ++k) {
      s[k] = route_sigmoid(lr[chosen[k]]);
      sum += s[k];
    }
    for (int k = 0; k < K; ++k) {
      const_cast<int32_t*>(a.sel)[size_t(t) * K + k] = chosen[k];
      const_cast<float*>(a.wt)[size_t(t) * K + k] = s[k] / (sum + 1e-20f) * a.route_scale;
    }
  }
}

// moe_count + moe_plan + moe_scatter + remote_tokens + stage_remote for a step of <= 32 tokens, in one
// block of NE threads (256 or 512, NE >= E); with route_logits the routing first, with x_dst the remote rows' copy
// last: the counts, offsets and fill counters live in LDS (count / off /
// fill are left untouched), every output is what the five kernels write (the rows within an expert in another
// arrival order, as with their atomics).
template <int NE>
__global__ __launch_bounds__(NE) void moe_dispatch_small_kernel(MoeSmallArgs a) {
  __shared__ int scnt[NE], soff[NE], sfill[NE];
  __shared__ int sc[4][NE];
  __shared__ int stok[32];
  const int tid = threadIdx.x, lane = tid & 31;
  const int E = a.E, K = a.K, T = a.T;
  if (a.route_logits) {
    for (int t = tid >> 5; t < T; t += NE / 32) route_token_wave(a, t, lane);
    __syncthreads();
  }
  scnt[tid] = 0;
  __syncthreads();
  for (int i = tid; i < T * K; i += NE) {
    const int e = a.sel[i];
    atomicAdd(&scnt[e], 1);
    if (a.hist) atomicAdd(&a.hist[e], 1u);
  }
  __syncthreads();
  // moe_plan_kernel
  const int e = tid;
  const bool in = e < E, loc = in && a.resident[e] != 0;
  const int c = in ? scnt[e] : 0, nt = (c + a.tile_rows - 1) / a.tile_rows;
  const int v[4] = {loc ? c : 0, in && !loc ? c : 0, loc ? nt : 0, in && !loc ? nt : 0};
#pragma unroll
  for (int k = 0; k < 4; ++k) sc[k][e] = v[k];
  __syncthreads();
  for (int d = 1; d < NE; d <<= 1) {
    int add[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) add[k] = e >= d ? sc[k][e - d] : 0;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 4; ++k) sc[k][e] += add[k];
    __syncthreads();
  }
  const int remote0 = sc[0][NE - 1];
  if (in) {
    const int row = loc ? sc[0][e] - v[0] : remote0 + sc[1][e] - v[1];
    const int tile = loc ? sc[2][e] - v[2] : sc[3][e] - v[3];
    MoeTile* dst = loc ? a.lt : a.rtl;
    soff[e] = row;
    for (int i = 0; i < nt && tile + i < a.max_tiles; ++i)
      dst[tile + i] = MoeTile{e, row + i * a.tile_rows, min(a.tile_rows, c - i * a.tile_rows)};
  }
  sfill[tid] = 0;
  if (tid == 0) {
    a.plan->P = a.P;
    a.plan->remote0 = remote0;
    a.plan->n_local_tiles = min(sc[2][NE - 1], a.max_tiles);
    a.plan->n_remote_tiles = min(sc[3][NE - 1], a.max_tiles);
    a.plan->n_remote_tokens = 0;
  }
  __syncthreads();
  // moe_scatter_kernel
  if (tid < T) {
    const int t = tid;
    int es[16];
    float ws[16];
    for (int j = 0; j < K; ++j) {
      es[j] = a.sel[size_t(t) * K + j];
      ws[j] = a.wt[size_t(t) * K + j];
    }
    for (int x = 1; x < K; ++x)
      for (int y = x; y > 0 && es[y - 1] > es[y]; --y) {
        const int te = es[y];
        es[y] = es[y - 1];
        es[y - 1] = te;
        const float tw = ws[y];
        ws[y] = ws[y - 1];
        ws[y - 1] = tw;
      }
    for (int j = 0; j < K; ++j) {
      const int ej = es[j];
      const int p = soff[ej] + atomicAdd(&sfill[ej], 1);
      a.eidx[p] = t;
      a.ewt[p] = ws[j];
      a.row_expert[p] = ej;
      a.pidx[size_t(t) * K + j] = p;
    }
  }
  __syncthreads();
  if (!a.remote) return;
  // remote_tokens_kernel (one wave: T <= 32)
  if (a.qin && tid < 32) {
    const int t = lane;
    int f = 0;
    if (t < T)
      for (int j = 0; j < K; ++j) f |= a.pidx[size_t(t) * K + j] >= remote0;
    int incl = f;
    for (int o = 1; o < 32; o <<= 1) {
      const int n = __shfl_up(incl, o, 32);
      if (lane >= o) incl += n;
    }
    const int excl = incl - f;
    if (t < T) {
      a.tok2u[t] = f ? excl : -1;
      stok[t] = f ? excl : -1;
      if (f) a.u2t[excl] = t;
      if (f && a.u2p_dst)
        for (int j = 0; j < K; ++j) {
          const int p = a.pidx[size_t(t) * K + j];
          a.u2p_dst[size_t(excl) * K + j] = p >= remote0 ? p : -1;
        }
    }
    if (lane == 31) a.plan->n_remote_tokens = incl;
  }
  __syncthreads();
  if (a.qin)
    for (int p = remote0 + tid; p < a.P; p += NE) a.p2u_dst[p] = stok[a.eidx[p]];
  // stage_remote_kernel
  const MoePlan pl = *a.plan;
  if (tid == 0) *a.plan_dst = pl;
  for (int i = tid; i < pl.n_remote_tiles; i += NE) a.tiles_dst[i] = a.rtl[i];
  for (int p = pl.remote0 + tid; p < pl.P; p += NE) {
    a.w_dst[p] = a.ewt[p];
    a.e_dst[p] = a.row_expert[p];
  }
  if (a.x_dst) {  // copy_remote_tokens_kernel
    const int cols = a.dim / 8;
    for (int i = tid; i < pl.n_remote_tokens * cols; i += NE) {
      const int u = i / cols, c = i % cols;
      reinterpret_cast<uint4*>(a.x_dst + size_t(u) * a.dim)[c] =
          reinterpret_cast<const uint4*>(a.x + size_t(a.u2t[u]) * a.dim)[c];
    }
  }
  __threadfence_system();
}

}  // namespace

void remote_tokens(const int32_t* pidx, const int32_t* eidx, int T, int K, MoePlan* plan, int32_t* tok2u,
                   int32_t* u2t, int32_t* p2u_dst, int32_t* u2p_dst, hipStream_t st) {
  remote_tokens_kernel<<<1, 1024, 0, st>>>(pidx, eidx, T, K, plan, tok2u, u2t, p2u_dst, u2p_dst);
  UH_CHECK_LAUNCH();
}

void stage_remote(const MoePlan* plan, const MoeTile* rtiles, const float* ewt, const int32_t* row_expert,
                  MoePlan* plan_dst, MoeTile* tiles_dst, float* w_dst, int32_t* e_dst, int max_rows, hipStream_t st) {
  stage_remote_kernel<<<std::max(1, std::min((max_rows + 255) / 256, 64)), 256, 0, st>>>(plan, rtiles, ewt, row_expert,
                                                                                       plan_dst, tiles_dst, w_dst, e_dst);
  UH_CHECK_LAUNCH();
}

void moe_dispatch_small(const MoeSmallArgs& a, hipStream_t st) {
  if (a.T > kMoeSmallMaxTokens || a.K > 16 || a.E > 512)
    throw std::runtime_error("moe_dispatch_small: shape");
  if (a.E <= 256) moe_dispatch_small_kernel<256><<<1, 256, 0, st>>>(a);
  else moe_dispatch_small_kernel<512><<<1, 512, 0, st>>>(a);
  UH_CHECK_LAUNCH();
}

void moe_count(const int32_t* sel, int T, int K, int32_t* count, int E, hipStream_t st, uint32_t* hist) {
  const int n = T * K;
  moe_count_kernel<<<(n + 255) / 256, 256, 0, st>>>(sel, n, count, hist);
  UH_CHECK_LAUNCH();
}

void moe_plan(int32_t* count, const uint8_t* resident, int E, int P, MoePlan* plan, MoeTile* local_tiles,
              MoeTile* remote_tiles, int32_t* off, int32_t* fill, int max_tiles, hipStream_t st, int tile_rows) {
  if (E > 512) throw std::runtime_error("moe_plan: more than 512 experts");
  if (tile_rows < 1 || tile_rows > kMoeTileRows) throw std::runtime_error("moe_plan: tile rows");
  if (E <= 256)
    moe_plan_kernel<256><<<1, 256, 0, st>>>(count, resident, E, P, plan, local_tiles, remote_tiles, off, fill,
                                            max_tiles, tile_rows);
  else
    moe_plan_kernel<512><<<1, 512, 0, st>>>(count, resident, E, P, plan, local_tiles, remote_tiles, off, fill,
                                            max_tiles, tile_rows);
  UH_CHECK_LAUNCH();
}

void moe_scatter(const int32_t* sel, const float* wt, int T, int K, const int32_t* off, int32_t* fill, int32_t* eidx,
                 float* ewt, int32_t* row_expert, int32_t* pidx, hipStream_t st) {
  if (K > 16) throw std::runtime_error("moe_scatter: K > 16");
  moe_scatter_kernel<<<(T + 63) / 64, 64, 0, st>>>(sel, wt, T, K, off, fill, eidx, ewt, row_expert, pidx);
  UH_CHECK_LAUNCH();
}

void copy_remote_tokens(const uint16_t* x, int dim, const int32_t* u2t, const MoePlan* plan, uint16_t* dst,
                        int max_tokens, hipStream_t st) {
  const size_t units = size_t(max_tokens) * dim / 8;
  const int blocks = int(std::min<size_t>((units + 255) / 256, 1024));
  copy_remote_tokens_kernel<<<std::max(blocks, 1), 256, 0, st>>>(x, dim, u2t, plan, dst);
  UH_CHECK_LAUNCH();
}

}  // namespace unholy::kernels
