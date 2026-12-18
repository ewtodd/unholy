// Reference kernels written for GLM-5.3-Flash (retired: tag deepseek-glm-final), kept for what Hy4 flash and
// NemoChonk Nano use: transformers' RMSNorm rounding, the pooled indexer's key pool and the sigmoid router. Wherever
// transformers holds a bf16 tensor between ops, these kernels round to bf16 at the same point.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace unholy::kernels {

using bf16 = uint16_t;

// ---- norms / elementwise -----------------------------------------------------------------------------
// transformers' RMSNorm order: y = bf16(w * bf16(x * rsqrt(mean(x^2) + eps))). y may alias x.
void rmsnorm_hf(const bf16* x, int ldx, const bf16* w, bf16* y, int ldy, int rows, int dim, float eps,
                hipStream_t st);

// ---- DSA indexer (pooled keys) -----------------------------------------------------------------------
// Pooled keys of pools [p0, p0 + np) of one sequence, from its key rows k [*, D] and gate rows gs [*, D]
// (bf16): per dimension d, prob_i = bf16(softmax_i(gs[4p+i][d] + ape[i][d])) over the pool's `pool` tokens,
// out[p][d] = bf16(sum_i bf16(prob_i * k[4p+i][d])). ape f32 [pool, D].
void idx_pool(const bf16* k, const bf16* gs, const float* ape, bf16* out, int p0, int np, int pool, int D,
              hipStream_t st);

// ---- MoE ---------------------------------------------------------------------------------------------
// Sigmoid router (noaux_tc, one group): s = sigmoid(logits); the K largest s + bias (ties: lower index)
// are selected (ascending expert order); weights = s / (sum s + 1e-20) * scale.
void route_sigmoid(const float* logits, const float* bias, int32_t* sel, float* weights, int T, int E, int K,
                   float scale, hipStream_t st);

}  // namespace unholy::kernels
