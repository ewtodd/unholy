#include "model/nemochonk.hpp"

#include <stdexcept>

namespace unholy::model {

namespace {

const gufo::json::Value& member(const gufo::json::Value& o, const char* key) {
  const auto* v = o.find(key);
  if (!v) throw std::runtime_error(std::string("params.json: missing ") + key);
  return *v;
}
double num(const gufo::json::Value& o, const char* key) {
  const auto& v = member(o, key);
  if (!v.is_number()) throw std::runtime_error(std::string("params.json: not a number: ") + key);
  return v.as_double();
}

}  // namespace

bool is_nemochonk_params(const gufo::json::Value& p) {
  const auto* pat = p.find("hybrid_layer_pattern");
  const auto* gdp = p.find("gdp");
  return pat && pat->is_string() && gdp && gdp->is_object();
}

NemoChonkConfig NemoChonkConfig::from_params(const gufo::json::Value& p) {
  NemoChonkConfig c;
  c.vocab = int(num(p, "vocab_size"));
  c.dim = int(num(p, "dim"));
  c.eps = float(num(p, "norm_eps"));
  c.heads = int(num(p, "n_heads"));
  c.head_dim = int(num(p, "head_dim"));
  if (int(num(p, "n_kv_heads")) != 1 || c.head_dim != 256 || c.heads != 16)
    throw std::runtime_error("NemoChonk: sparse MQA is implemented for 16 heads of 256 over one KV head");

  const auto& res = member(member(p, "residual"), "wide_residual");
  c.streams = int(num(res, "num_residuals"));
  c.max_forget = float(num(member(res, "retention"), "max_forget"));
  if (c.streams != 3) throw std::runtime_error("NemoChonk: 3 residual streams expected");

  const auto& dsa = member(p, "dsa");
  c.idx_topk = int(num(dsa, "topk"));
  c.idx_heads = int(num(dsa, "n_heads"));
  c.idx_dim = int(num(dsa, "head_dim"));
  c.idx_eps = float(num(dsa, "norm_eps"));
  if (c.idx_dim != 128 || c.idx_topk > 2048) throw std::runtime_error("NemoChonk: indexer head 128, top-k <= 2048");

  const auto& g = member(p, "gdp");
  c.gdp_heads = int(num(g, "n_qk_heads"));
  c.gdp_k = int(num(g, "qk_head_dim"));
  c.gdp_v = int(num(g, "v_head_dim"));
  c.gdp_n = int(num(g, "num_householder"));
  c.conv = int(num(g, "conv_kernel_size"));
  if (int(num(g, "n_v_heads")) != c.gdp_heads || c.gdp_k != 128 || c.gdp_v != 64 || c.conv != 4 || c.gdp_n > 4)
    throw std::runtime_error("NemoChonk: GDP is implemented for key 128, value 64, conv 4, <= 4 Householder steps");

  const auto& moe = member(p, "moe");
  c.n_experts = int(num(moe, "num_experts"));
  c.n_active = int(num(moe, "num_experts_per_tok"));
  c.route_scale = float(num(moe, "routed_scale"));
  c.moe_inter = int(num(moe, "expert_hidden_dim"));
  c.latent = int(num(moe, "expert_latent_dim"));
  if (member(moe, "router_bias_space").get_str() != "score" ||
      member(moe, "renorm_strategy").get_str() != "NORMALIZED_SIGMOID" || int(num(moe, "num_shared_experts")) != 1)
    throw std::runtime_error("NemoChonk: sigmoid routing with a score-space bias and one shared expert expected");
  if (c.n_active > 16 || c.n_experts > 512) throw std::runtime_error("NemoChonk: <= 512 experts, top <= 16");
  c.inter = int(num(p, "hidden_dim"));
  c.clamp = float(num(p, "squared_relu_tanh_clamp_scale"));

  const std::string pat = member(p, "hybrid_layer_pattern").get_str();
  for (int i = 0; i < int(pat.size()); ++i) {
    const char ch = pat[size_t(i)];
    if (ch == 'M' || ch == '*') {
      NemoChonkBlock b;
      b.attention = ch == '*';
      b.subs.push_back(i);
      if (b.attention) b.attn = c.n_attn++;
      else b.gdp = c.n_gdp++;
      c.blocks.push_back(b);
    } else if ((ch == '-' || ch == 'E') && !c.blocks.empty() && c.blocks.back().ffn == 0) {
      auto& b = c.blocks.back();
      b.ffn = ch == '-' ? 1 : 2;
      b.subs.push_back(i);
      if (b.ffn == 2) b.moe = c.n_moe++;
    } else {
      throw std::runtime_error("NemoChonk: unexpected '" + std::string(1, ch) + "' in hybrid_layer_pattern");
    }
  }
  return c;
}

}  // namespace unholy::model
