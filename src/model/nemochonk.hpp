// NemoChonk Nano (mistralai/NemoChonk-Nano-95B-A7B-Preview, Mistral 5 Nano): configuration from Mistral's
// params.json (docs/PLAN-nemochonk-nano.md). The forward lives in engine/nemochonk_model.hpp.
//
// 72 sublayers in params.json's hybrid_layer_pattern make 40 blocks of one mixer (M: gated DeltaProduct, *: sparse
// MQA) and at most one feed-forward after it (-: dense squared-ReLU MLP, E: latent shortcut MoE). The checkpoint names
// tensors by sublayer (layers.N.*); a block's tensors sit under any of its sublayers.
#pragma once

#include <string>
#include <vector>

#include "gufo/json.hpp"

namespace unholy::model {

struct NemoChonkBlock {
  bool attention = false;  // mixer: sparse MQA (else GDP)
  int ffn = 0;             // 0 none, 1 dense MLP, 2 latent MoE
  std::vector<int> subs;   // the checkpoint's sublayer indices
  int gdp = -1, attn = -1, moe = -1;  // index among the GDP / attention / MoE blocks
};

struct NemoChonkConfig {
  int vocab = 0, dim = 0, streams = 3;
  float eps = 1e-5f, max_forget = 0.1f;
  // sparse MQA
  int heads = 16, head_dim = 256;
  int idx_topk = 2048, idx_heads = 4, idx_dim = 128;
  float idx_eps = 1e-6f;
  // GDP
  int gdp_heads = 24, gdp_k = 128, gdp_v = 64, gdp_n = 3, conv = 4;
  // feed-forwards
  int inter = 12288, moe_inter = 4096, latent = 768, n_experts = 512, n_active = 10;
  float route_scale = 3.16f, clamp = 16.0f;
  int bos = 1, eos = 2;
  // vision encoder (Pixtral; params.json vision_encoder, vit_layers 0 when absent): patch conv, RoPE-2D blocks of
  // vit_dim with vit_heads heads of 128 and a SwiGLU of vit_inter, the vit_merge x vit_merge patch merger and the
  // adapter to dim; images up to vit_image_size pixels a side.
  int vit_layers = 0, vit_dim = 0, vit_heads = 0, vit_inter = 0, vit_patch = 14, vit_merge = 2, vit_image_size = 0;
  float vit_theta = 10000.0f;
  int image_token = 10, image_break = 12, image_end = 13;
  std::vector<NemoChonkBlock> blocks;
  int n_gdp = 0, n_attn = 0, n_moe = 0;

  static NemoChonkConfig from_params(const gufo::json::Value& params);
  // GDP widths: q | k | v | output gate, and the conv's q | k | v.
  int gdp_qd() const { return gdp_heads * gdp_k; }
  int gdp_kd() const { return gdp_heads * gdp_n * gdp_k; }
  int gdp_vd() const { return gdp_heads * gdp_n * gdp_v; }
  int gdp_od() const { return gdp_heads * gdp_v; }
  int gdp_conv_dim() const { return gdp_qd() + gdp_kd() + gdp_vd(); }
  int gdp_qkvg() const { return gdp_conv_dim() + gdp_od(); }
  int gdp_db() const { return gdp_heads * (1 + gdp_n); }
  int attn_qkv() const { return heads * head_dim + 2 * head_dim; }
};

// params.json of a NemoChonk / Mistral Large 5 checkpoint (hybrid_layer_pattern and gdp present).
bool is_nemochonk_params(const gufo::json::Value& params);

}  // namespace unholy::model
