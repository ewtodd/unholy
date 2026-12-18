// Device-side MoE dispatch (see moe_dispatch.hip). All sizes that depend on routing stay on the device;
// consumers launch for the maximum and read the real extents from MoePlan.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "kernels/ref.hpp"

namespace unholy::kernels {

using bf16 = uint16_t;

// A run of up to kMoeTileRows pair rows of one expert.
constexpr int kMoeTileRows = 128;
struct MoeTile {
  int expert, row0, rows;
};

// Per token of a step, the fp32 sum of its pair rows of an expert GEMV's output (glm_remote_partial's arithmetic):
// dst[u] = sum over j of out[u2p[u * K + j]] (j ascending, -1 skipped), u < *n_tokens; dst [tokens][N].
struct MoeTokenSums {
  const int32_t* u2p = nullptr;
  const int* n_tokens = nullptr;
  float* dst = nullptr;
  int K = 0;
};

struct MoePlan {
  int P;               // pair rows (T * K)
  int remote0;         // first row of the remote block
  int n_local_tiles;   // tiles in local_tiles
  int n_remote_tiles;  // tiles in remote_tiles
  int n_remote_tokens; // tokens with >= 1 remote pair (remote_tokens; 0 otherwise)
};

void moe_count(const int32_t* sel, int T, int K, int32_t* count, int E, hipStream_t st, uint32_t* hist = nullptr);
// `resident` [E]: 1 = this device holds the expert. Clears `fill`, and `count` for the next moe_count.
// Tiles hold <= tile_rows rows.
void moe_plan(int32_t* count, const uint8_t* resident, int E, int P, MoePlan* plan, MoeTile* local_tiles,
              MoeTile* remote_tiles, int32_t* off, int32_t* fill, int max_tiles, hipStream_t st,
              int tile_rows = kMoeTileRows);
void moe_scatter(const int32_t* sel, const float* wt, int T, int K, const int32_t* off, int32_t* fill, int32_t* eidx,
                 float* ewt, int32_t* row_expert, int32_t* pidx, hipStream_t st);
// Rows [remote0, P) (and their weights / experts) between two buffers with the same row indexing,
// e.g. device pair rows -> pinned host staging; grids sized for max_rows.
// The remote side's per-layer inputs (plan, remote tiles, rows' routing weights and experts) into its
// staging, by a kernel: stream-ordered with the flag packets around it.
void stage_remote(const MoePlan* plan, const MoeTile* rtiles, const float* ewt, const int32_t* row_expert,
                  MoePlan* plan_dst, MoeTile* tiles_dst, float* w_dst, int32_t* e_dst, int max_rows, hipStream_t st);
// Compact remote inputs (native MXFP4 experts): the tokens with at least one remote pair, in token
// order. tok2u [T] (-1: none), u2t [T] (compact -> token), plan->n_remote_tokens, and p2u_dst[p] = the
// compact index of pair row p's token for the remote rows [remote0, P). One block.
// With u2p_dst (combined outputs): u2p_dst[u * K + j] = token u's j-th pair row if remote, else -1.
void remote_tokens(const int32_t* pidx, const int32_t* eidx, int T, int K, MoePlan* plan, int32_t* tok2u,
                   int32_t* u2t, int32_t* p2u_dst, int32_t* u2p_dst, hipStream_t st);
// Card side, compact bf16 inputs: dst[u] = x[u2t[u]] (rows of dim values) for u < plan->n_remote_tokens: each
// token's row crosses the host link once instead of once per remote pair (the remote side reads pair row p from
// row p2u[p]). Grid sized for max_tokens.
void copy_remote_tokens(const uint16_t* x, int dim, const int32_t* u2t, const MoePlan* plan, uint16_t* dst,
                        int max_tokens, hipStream_t st);
// moe_count + moe_plan + moe_scatter (+ remote_tokens + stage_remote with a remote side) for steps of up to
// kMoeSmallMaxTokens tokens in one single-block launch; the same outputs (count / off / fill are not used).
constexpr int kMoeSmallMaxTokens = 32;
struct MoeSmallArgs {
  const int32_t* sel;
  const float* wt;
  int T, K;
  uint32_t* hist;  // or null
  const uint8_t* resident;
  int E, P, max_tiles, tile_rows;
  MoePlan* plan;
  MoeTile *lt, *rtl;
  int32_t* eidx;
  float* ewt;
  int32_t *row_expert, *pidx;
  bool remote, qin;              // experts elsewhere; their inputs go as compact fp8 tokens (remote_tokens)
  int32_t *tok2u, *u2t, *p2u_dst, *u2p_dst;  // remote_tokens (u2p_dst: null without combined outputs)
  MoePlan* plan_dst;             // stage_remote
  MoeTile* tiles_dst;
  float* w_dst;
  int32_t* e_dst;
  // The routing in the same launch (null: sel / wt are inputs): glm_route's sigmoid(logits) + bias, its top K and
  // weights, written to sel / wt (the same values, a wave per token).
  const float* route_logits = nullptr;
  const float* route_bias = nullptr;
  float route_scale = 0.0f;
  // copy_remote_tokens in the same launch (null x_dst: not here): the remote tokens' rows of x [T][dim] -> x_dst.
  const uint16_t* x = nullptr;
  int dim = 0;
  uint16_t* x_dst = nullptr;
};
void moe_dispatch_small(const MoeSmallArgs& a, hipStream_t st);

}  // namespace unholy::kernels
