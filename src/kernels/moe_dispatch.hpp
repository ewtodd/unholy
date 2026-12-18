// Device-side MoE dispatch (see moe_dispatch.hip). All sizes that depend on routing stay on the device;
// consumers launch for the maximum and read the real extents from MoePlan.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "kernels/elem_fast.hpp"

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

// count[e] += pairs routed to e (count is zero on entry: zeroed at allocation, then by moe_plan); also
// accumulated into hist[e] (a running routing histogram) if given.
// dst[i] = sel[i] as a byte, i < n (dst: pinned host memory; the routing trace).
void moe_trace(const int32_t* sel, int n, uint8_t* dst, hipStream_t st);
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
void copy_remote_rows(const uint16_t* src, uint16_t* dst, const MoePlan* plan, int dim, int max_rows, hipStream_t st);
// Compact remote inputs (native MXFP4 experts): the tokens with at least one remote pair, in token
// order. tok2u [T] (-1: none), u2t [T] (compact -> token), plan->n_remote_tokens, and p2u_dst[p] = the
// compact index of pair row p's token for the remote rows [remote0, P). One block.
// With u2p_dst (combined outputs): u2p_dst[u * K + j] = token u's j-th pair row if remote, else -1.
void remote_tokens(const int32_t* pidx, const int32_t* eidx, int T, int K, MoePlan* plan, int32_t* tok2u,
                   int32_t* u2t, int32_t* p2u_dst, int32_t* u2p_dst, hipStream_t st);
// Remote side, combined outputs: dst[u] = bf16(sum over token u's remote pair rows of pair_out, in fp32,
// in ascending expert order) for u < plan->n_remote_tokens. One bf16 row per token crosses the host
// link instead of one per remote pair; the remote share is rounded to bf16 once (the reference model
// accumulates every expert's output in bf16).
void remote_combine(const uint16_t* pair_out, const int32_t* u2p, const MoePlan* plan, uint16_t* dst, int K, int dim,
                    int max_tokens, hipStream_t st);
// Card side, compact bf16 inputs: dst[u] = x[u2t[u]] (rows of dim values) for u < plan->n_remote_tokens: each
// token's row crosses the host link once instead of once per remote pair (the remote side reads pair row p from
// row p2u[p]). Grid sized for max_tokens.
void copy_remote_tokens(const uint16_t* x, int dim, const int32_t* u2t, const MoePlan* plan, uint16_t* dst,
                        int max_tokens, hipStream_t st);
// Card side: those rows (dst of remote_combine, in host memory) -> rows [remote0, remote0 + U) of dst.
void copy_remote_partial(const uint16_t* src, uint16_t* dst, const MoePlan* plan, int dim, int max_tokens,
                         hipStream_t st);
// out[t] = bf16(sum of token t's local pair rows (pidx order) + its remote partial row (pair_out row
// remote0 + tok2u[t]) + shared[t]), fp32 accumulation.
void moe_combine_partial(const uint16_t* pair_out, const int32_t* pidx, const MoePlan* plan, const int32_t* tok2u,
                         const uint16_t* shared, uint16_t* out, int T, int K, int dim, hipStream_t st);
// The same sums with token t's remote partial read from remote row tok2u[t] (remote_combine's dst, across the link)
// instead of copied into pair_out first (copy_remote_partial), over (token, 256-column) workgroups; hp.x set: also
// the mHC post-mix of the combined row into the token's streams (hc_post_slices' arithmetic).
void moe_combine_partial_link(const uint16_t* pair_out, const int32_t* pidx, const MoePlan* plan, const int32_t* tok2u,
                              const uint16_t* remote, const uint16_t* shared, uint16_t* out, int T, int K, int dim,
                              hipStream_t st, const HcPostArgs& hp = {});
// Those tokens' rows of x [T, dim] as the experts' input transform fake-quantizes them (mx_xform_in:
// e4m3 per value, e8m0 scale per 128) -> codes [U, dim] + scale exponents [U, dim / 128]. The remote side
// rebuilds exactly the bf16 values it would have computed from the pair rows, from 1 + 1/128 bytes per
// value of one row per token instead of 2 bytes per value of one row per remote pair.
void quant_remote_tokens(const uint16_t* x, int dim, const int32_t* u2t, const MoePlan* plan, uint8_t* q_dst,
                         uint8_t* s_dst, int max_tokens, hipStream_t st);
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
  // GLM's routing in the same launch (null: sel / wt are inputs): glm_route's sigmoid(logits) + bias, its top K and
  // weights, written to sel / wt (the same values, a wave per token).
  const float* route_logits = nullptr;
  const float* route_bias = nullptr;
  float route_scale = 0.0f;
  // copy_remote_tokens in the same launch (null x_dst: not here): the remote tokens' rows of x [T][dim] -> x_dst.
  const uint16_t* x = nullptr;
  int dim = 0;
  uint16_t* x_dst = nullptr;
  // DSV4's routing in the same launch (null: sel / wt are inputs): route_fast's sqrt-softplus scores plus bias
  // (ds_bias_vl for image tokens, ids >= vocab), its top K in selection order (a hash layer: its tid2eid row) and
  // weights, the same values, a wave per token. route_scale as above.
  const float* ds_logits = nullptr;
  const float* ds_bias = nullptr;
  const float* ds_bias_vl = nullptr;
  const int32_t* ds_tid2eid = nullptr;
  const int32_t* ids = nullptr;
  int vocab = 0;
  // quant_remote_tokens in the same launch (null q_dst: not here): the remote tokens' rows of x -> q_dst / qs_dst.
  uint8_t* q_dst = nullptr;
  uint8_t* qs_dst = nullptr;
  // The remote side's request flag, stored (system scope) after every write above, instead of the card stream's
  // hipStreamWriteValue32 (RemoteExperts::enqueue_flagged). Null: not here.
  uint32_t* req_flag = nullptr;
  uint32_t req_value = 0;
};
void moe_dispatch_small(const MoeSmallArgs& a, hipStream_t st);
void copy_remote_meta(const float* ewt, const int32_t* row_expert, float* w_dst, int32_t* e_dst, const MoePlan* plan,
                      int max_rows, hipStream_t st);

}  // namespace unholy::kernels
