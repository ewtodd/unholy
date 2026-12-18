// Kernels first written for GLM-5.3-Flash (retired: tag deepseek-glm-final) and kept for what Hy4 flash and
// NemoChonk Nano use: the sigmoid router (both), bf16 residual adds and argmax confidences (NemoChonk's MTP drafts,
// Hy4's draft picks), the indexer's top-k over long rows (Hy4) and the remote experts' partial sums (Hy4's APU
// experts). References in kernels/ref_glm.hpp.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "kernels/ref.hpp"

namespace unholy::kernels {

using bf16 = uint16_t;

// The sigmoid router (kernels::route_sigmoid's selection and weights), one block per token.
void glm_route(const float* logits, const float* bias, int32_t* sel, float* weights, int T, int E, int K, float scale,
               hipStream_t st);

// x = bf16(x + y) (plain residual adds of the MTP layer).
void glm_add_bf16(bf16* x, const bf16* y, size_t n, hipStream_t st);
// Per row of logits [rows][V]: the argmax (ties: lower id) and its softmax probability.
void glm_argmax_conf(const float* logits, int rows, int V, int32_t* tok, float* conf, hipStream_t st);

// Top-k (desc, ties: lower index, -1 padded) of each of the n rows of scores [n][ld] over cols [0, cols): one block per
// row when cols <= kGlmTopkSeg, else two stages (each 4096-column segment's top k, then their candidates') through
// cand ([n][ceil(cols / seg)][k] values and indices; glm_topk_cand_bytes). k <= 1024. idx [n][k].
constexpr int kGlmTopkSeg = 4096;
size_t glm_topk_cand_bytes(int rows, int cols, int k);
void glm_topk(const float* scores, int ld, int n, int cols, int k, int32_t* idx, void* cand, hipStream_t st);
// Combined remote outputs (the APU's share of a step's MoE in one fp32 row per token instead of a bf16 row per pair
// over the host link), on the remote side: dst[u] = sum over j of pair_out[u2p[u * K + j]] (bf16 rows, fp32, j
// ascending, -1 skipped) for u < *n_tokens. The card side reads dst across the link.
void glm_remote_partial(const bf16* pair_out, const int32_t* u2p, const int* n_tokens, float* dst, int K, int dim,
                        int max_tokens, hipStream_t st);

}  // namespace unholy::kernels
