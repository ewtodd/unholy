#include "engine/nemochonk_model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "kernels/gemm_wmma.hpp"
#include "kernels/gemv.hpp"
#include "kernels/glm_fast.hpp"
#include "kernels/mx_moe.hpp"
#include "kernels/nemochonk.hpp"
#include "kernels/ref.hpp"
#include "model/loader.hpp"

namespace unholy::engine {

using model::Checkpoint;
using model::DType;
using model::TensorInfo;
using model::Uploader;
namespace k = kernels;

namespace {

float bf16_host(uint16_t v) {
  const uint32_t u = uint32_t(v) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
float round_bf16_host(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  u &= 0xffff0000u;
  std::memcpy(&f, &u, 4);
  return f;
}
float sigmoid_host(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// A block's tensor under any of its sublayers.
const TensorInfo* find_in(const Checkpoint& ck, const std::vector<int>& subs, const std::string& rest) {
  for (int i : subs)
    if (const TensorInfo* t = ck.find("layers." + std::to_string(i) + "." + rest)) return t;
  return nullptr;
}
const TensorInfo& at_in(const Checkpoint& ck, const std::vector<int>& subs, const std::string& rest) {
  const TensorInfo* t = find_in(ck, subs, rest);
  if (!t) throw std::runtime_error("NemoChonk checkpoint: no " + rest + " in block of sublayer " +
                                   std::to_string(subs.front()));
  return *t;
}

void logits3(const Checkpoint& ck, const TensorInfo& t, float out[3]) {
  if (t.dtype != DType::BF16 || t.numel() != 3) throw std::runtime_error(t.name + ": expected bf16 [3]");
  const auto v = ck.as<uint16_t>(t);
  for (int i = 0; i < 3; ++i) out[i] = bf16_host(v[size_t(i)]);
}

struct Loader {
  const Checkpoint& ck;
  int dev;
  size_t& bytes;
  std::vector<Uploader::Item> items;
  struct Round {  // an MXFP8 rounding after the upload: rows x cols bf16 at w, the f32 scales staged in qs
    uint16_t* w;
    rt::DeviceBuffer qs;
    int rows, cols;
  };
  std::vector<Round> rounds;
  struct Repack {  // MXFP4 experts to the tile-major layout after the upload
    uint8_t *w, *s;
    int N, K;
  };
  std::vector<Repack> repacks;

  rt::DeviceBuffer alloc(size_t n) {
    bytes += n;
    return rt::DeviceBuffer(dev, n);
  }
  // bf16 matrices with one column count stacked row-wise into one buffer.
  rt::DeviceBuffer stack(const std::vector<const TensorInfo*>& ts, int* rows_out = nullptr) {
    size_t total = 0;
    int rows = 0, cols = -1;
    for (const TensorInfo* t : ts) {
      if (t->dtype != DType::BF16 || t->shape.size() != 2) throw std::runtime_error(t->name + ": expected bf16 matrix");
      if (cols >= 0 && cols != int(t->shape[1])) throw std::runtime_error(t->name + ": column count differs");
      cols = int(t->shape[1]);
      rows += int(t->shape[0]);
      total += t->nbytes;
    }
    rt::DeviceBuffer b = alloc(total);
    size_t off = 0;
    for (const TensorInfo* t : ts) {
      items.push_back({t, b.as<uint8_t>() + off});
      off += t->nbytes;
    }
    if (rows_out) *rows_out = rows;
    return b;
  }
  rt::DeviceBuffer one(const TensorInfo& t) {
    rt::DeviceBuffer b = alloc(t.nbytes);
    items.push_back({&t, b.data()});
    return b;
  }
  // A bf16 vector as f32 (small parameter vectors).
  rt::DeviceBuffer f32_of_bf16(const TensorInfo& t, hipStream_t st) {
    if (t.dtype != DType::BF16) throw std::runtime_error(t.name + ": expected bf16");
    const auto v = ck.as<uint16_t>(t);
    std::vector<float> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) h[i] = bf16_host(v[i]);
    rt::DeviceBuffer b = alloc(h.size() * 4);
    UH_CHECK(hipMemcpyAsync(b.data(), h.data(), h.size() * 4, hipMemcpyHostToDevice, st));
    UH_CHECK(hipStreamSynchronize(st));
    return b;
  }
  // MXFP8 linears stacked row-wise: each bf16 master with its f32 qscale [rows][cols / 32], rounded after upload.
  rt::DeviceBuffer mxfp8(const std::vector<std::pair<const TensorInfo*, const TensorInfo*>>& ws) {
    std::vector<const TensorInfo*> w;
    size_t qbytes = 0;
    for (const auto& [t, s] : ws) {
      w.push_back(t);
      if (s->dtype != DType::F32 || s->shape.size() != 2 || s->shape[0] != t->shape[0] ||
          s->shape[1] * 32 != t->shape[1])
        throw std::runtime_error(s->name + ": expected f32 [rows][cols / 32]");
      qbytes += s->nbytes;
    }
    int rows = 0;
    rt::DeviceBuffer b = stack(w, &rows);
    Round r{b.as<uint16_t>(), rt::DeviceBuffer(dev, qbytes), rows, int(ws.front().first->shape[1])};
    size_t off = 0;
    for (const auto& [t, s] : ws) {
      items.push_back({s, r.qs.as<uint8_t>() + off});
      off += s->nbytes;
    }
    rounds.push_back(std::move(r));
    return b;
  }
  void run(Uploader& up, hipStream_t st) {
    up.upload_many(std::move(items), st);
    up.sync();
    items.clear();
    for (auto& r : rounds) k::nc_mxfp8_round_weight(r.w, r.qs.as<float>(), r.rows, r.cols, st);
    if (!repacks.empty()) {
      size_t tmp_bytes = 0;
      for (const auto& r : repacks) tmp_bytes = std::max(tmp_bytes, size_t(r.N) * r.K / 2 + size_t(r.N) * r.K / 32);
      rt::DeviceBuffer tmp(dev, tmp_bytes);
      for (const auto& r : repacks) k::mx_repack(r.w, r.s, r.N, r.K, tmp.as<uint8_t>(), st);
      UH_CHECK(hipStreamSynchronize(st));
    }
    UH_CHECK(hipStreamSynchronize(st));
    rounds.clear();
    repacks.clear();
  }
};

std::pair<const TensorInfo*, const TensorInfo*> wq(const Checkpoint& ck, const std::vector<int>& subs,
                                                   const std::string& prefix) {
  return {&at_in(ck, subs, prefix + ".weight"), &at_in(ck, subs, prefix + ".qscale_weight")};
}

void conn(const Checkpoint& ck, const std::vector<int>& subs, const std::string& name, float max_forget, float* read,
          float* write, float* ret) {
  float r[3], w[3], d[3];
  logits3(ck, at_in(ck, subs, name + ".reader.read_logit"), r);
  logits3(ck, at_in(ck, subs, name + ".writer.write_logit"), w);
  logits3(ck, at_in(ck, subs, name + ".writer.discount.retention_logit"), d);
  for (int i = 0; i < 3; ++i) {
    read[i] = round_bf16_host(sigmoid_host(r[i]));
    write[i] = sigmoid_host(w[i]) * 2.0f;
    ret[i] = std::fma(sigmoid_host(-d[i]), -max_forget, 1.0f);
  }
}

template <typename T>
T* ptr(const rt::DeviceBuffer& b) {
  return b.as<T>();
}

// C = A W^T for bf16 weights: the GEMV for decode-sized steps where its K fits, else the WMMA GEMM.
bool gemv_fits(int M, int K) { return M <= k::gemv_max_rows() && (K % 512 == 0 || (K < 512 && K % 64 == 0)); }
void lin(const uint16_t* a, int lda, const uint16_t* w, uint16_t* c, int ldc, int M, int N, int K, hipStream_t st) {
  if (gemv_fits(M, K)) k::gemv_bf16(a, lda, w, c, ldc, M, N, K, st);
  else k::nc_gemm_bf16(a, lda, w, c, ldc, M, N, K, st);
}
void lin_f32(const uint16_t* a, int lda, const uint16_t* w, float* c, int ldc, int M, int N, int K, hipStream_t st) {
  if (gemv_fits(M, K)) k::gemv_bf16_f32out(a, lda, w, c, ldc, M, N, K, st);
  else k::nc_gemm_bf16_f32out(a, lda, w, c, ldc, M, N, K, st);
}

int* tiles_count(kernels::MoePlan* plan) {
  return reinterpret_cast<int*>(reinterpret_cast<char*>(plan) + offsetof(kernels::MoePlan, n_local_tiles));
}

}  // namespace

int nemochonk_find_apu() {
  int n = 0;
  UH_CHECK(hipGetDeviceCount(&n));
  for (int d = 0; d < n; ++d) {
    hipDeviceProp_t p;
    UH_CHECK(hipGetDeviceProperties(&p, d));
    if (std::strncmp(p.gcnArchName, "gfx1151", 7) == 0) return d;
  }
  throw std::runtime_error("NemoChonk: no gfx1151 device visible");
}

NemoChonkModel::NemoChonkModel(const model::NemoChonkConfig& c, const Checkpoint& ck, const NemoChonkGeometry& g,
                               int device)
    : c_(c), g_(g), dev_(device) {
  rt::DeviceGuard guard(dev_);
  UH_CHECK(hipStreamCreateWithFlags(&st_, hipStreamNonBlocking));
  if (g_.max_seq > max_pages_per_seq() * g_.page_tokens) throw std::runtime_error("NemoChonk: geometry");
  if (g_.max_logit_rows > g_.max_tokens) g_.max_logit_rows = g_.max_tokens;
  load(ck);

  const size_t T = size_t(g_.max_tokens), D = size_t(c_.dim), S = size_t(g_.max_slots), L = size_t(g_.max_logit_rows);
  const size_t P = T * c_.n_active, E = size_t(c_.n_experts);
  auto buf = [&](size_t bytes) { return rt::DeviceBuffer(dev_, std::max<size_t>(bytes, 16)); };
  // state and caches
  const size_t C = size_t(c_.gdp_conv_dim());
  for (int i = 0; i < c_.n_gdp; ++i) {
    conv_state_.push_back(buf(S * 3 * C * 2));
    gdp_state_.push_back(buf(S * c_.gdp_heads * c_.gdp_v * c_.gdp_k * 4));
  }
  const size_t rows = size_t(g_.num_pages) * g_.page_tokens;
  for (int i = 0; i < c_.n_attn; ++i) {
    kv_pool_.push_back(buf(rows * k::kNcKvRowBytes));
    idx_pool_.push_back(buf(rows * k::kNcIdxRowBytes));
  }
  tables_ = buf(S * max_pages_per_seq() * 4);
  snap_bytes_ = size_t(c_.n_gdp) * (3 * C * 2 + size_t(c_.gdp_heads) * c_.gdp_v * c_.gdp_k * 4);
  if (g_.snapshots > 0) snaps_ = buf(size_t(g_.snapshots) * snap_bytes_);
  // step buffers
  ids_ = buf(T * 4);
  pos_ = buf(T * 4);
  row_slot_ = buf(T * 4);
  logit_rows_ = buf(L * 4);
  X_ = buf(T * 3 * D * 2);
  for (auto* b : {&xn_, &xq_, &sc_, &fn_, &fq_, &y_, &routed_, &shared_}) *b = buf(T * D * 2);
  qkvg_ = buf(T * c_.gdp_qkvg() * 2);
  dbo_ = buf(T * c_.gdp_db() * 2);
  ycv_ = buf(T * C * 2);
  qn_ = buf(T * c_.gdp_heads * c_.gdp_k * 4);
  kn_ = buf(T * c_.gdp_heads * c_.gdp_n * c_.gdp_k * 4);
  eg_ = buf(T * c_.gdp_heads * 4);
  beta_ = buf(T * c_.gdp_heads * c_.gdp_n * 4);
  go_ = buf(T * c_.gdp_od() * 2);
  gn_ = buf(T * c_.gdp_od() * 2);
  qkv_ = buf(T * c_.attn_qkv() * 2);
  ln_ = buf(T * D * 2);
  qi_ = buf(T * c_.idx_heads * c_.idx_dim * 2);
  kwo_ = buf(T * (c_.idx_dim + c_.idx_heads) * 2);
  qf_ = buf(T * c_.idx_heads * c_.idx_dim * 4);
  wf_ = buf(T * c_.idx_heads * 4);
  scores_ = buf(size_t(std::min(g_.max_tokens, kIdxRows)) * size_t(g_.max_seq) * 4);
  topidx_ = buf(T * c_.idx_topk * 4);
  ao_ = buf(T * c_.heads * c_.head_dim * 2);
  apart_ = buf(k::nc_attn_part_bytes());
  rlogits_ = buf(T * E * 4);
  sel_ = buf(P * 4);
  wt_ = buf(P * 4);
  count_ = buf(E * 4);
  UH_CHECK(hipMemset(count_.data(), 0, E * 4));
  off_ = buf(E * 4);
  fill_ = buf(E * 4);
  UH_CHECK(hipMemset(fill_.data(), 0, E * 4));
  plan_ = buf(sizeof(k::MoePlan));
  max_tiles_ = int((P + k::kExl3TileRows - 1) / k::kExl3TileRows + E);
  tiles_ = buf(size_t(max_tiles_) * sizeof(k::Exl3Tile));
  rtiles_ = buf(size_t(max_tiles_) * sizeof(k::Exl3Tile));
  eidx_ = buf(P * 4);
  ewt_ = buf(P * 4);
  row_expert_ = buf(P * 4);
  pidx_ = buf(P * 4);
  rin_ = buf(T * c_.latent * 2);
  xa_ = buf(P * c_.latent * 2);
  eh_ = buf(P * c_.moe_inter * 2);
  ey_ = buf(P * c_.latent * 2);
  racc_ = buf(T * c_.latent * 2);
  rn_ = buf(T * c_.latent * 2);
  sh_ = buf(T * c_.moe_inter * 2);
  dh_ = buf(T * c_.inter * 2);
  xl_ = buf(L * 3 * D * 2);
  hl_ = buf(L * D * 2);
  logits_ = buf(L * size_t(c_.vocab) * 4);
  {
    std::vector<uint8_t> ones(E, 1);
    resident_ = buf(E);
    UH_CHECK(hipMemcpy(resident_.data(), ones.data(), E, hipMemcpyHostToDevice));
  }
  std::vector<int32_t> ident(S * max_pages_per_seq());
  for (size_t i = 0; i < ident.size(); ++i) ident[i] = int32_t(i % size_t(g_.num_pages));
  set_block_tables(ident);
}

NemoChonkModel::~NemoChonkModel() {
  if (st_) {
    rt::DeviceGuard guard(dev_);
    (void)hipStreamSynchronize(st_);
    (void)hipStreamDestroy(st_);
  }
}

void NemoChonkModel::load(const Checkpoint& ck) {
  const auto t0 = std::chrono::steady_clock::now();
  Uploader up(ck);
  Loader ld{ck, dev_, weight_bytes_, {}, {}, {}};
  embed_ = ld.one(ck.at("tok_embeddings.weight"));
  out_w_ = ld.one(ck.at("output.weight"));
  final_norm_ = ld.one(ck.at("norm.weight"));
  {
    float r[3];
    logits3(ck, ck.at("wide_residual_readout.read_logit"), r);
    for (int i = 0; i < 3; ++i) readout_[i] = round_bf16_host(sigmoid_host(r[i]));
  }
  ld.run(up, st_);

  const int E = c_.n_experts;
  blocks_.resize(c_.blocks.size());
  for (size_t bi = 0; bi < c_.blocks.size(); ++bi) {
    const auto& cb = c_.blocks[bi];
    const auto& s = cb.subs;
    Block& b = blocks_[bi];
    conn(ck, s, "attention_connection", c_.max_forget, b.attn.read, b.attn.write, b.attn.ret);
    b.attn_norm = ld.one(at_in(ck, s, "attention_norm.weight"));
    if (!cb.attention) {
      std::vector<const TensorInfo*> qkvg;
      for (const char* n : {"wq", "wk", "wv", "wo_gate"}) qkvg.push_back(&at_in(ck, s, std::string("attention.") + n + ".weight"));
      b.qkvg = ld.stack(qkvg);
      b.db = ld.stack({&at_in(ck, s, "attention.w_decay.weight"), &at_in(ck, s, "attention.w_beta.weight")});
      std::vector<const TensorInfo*> conv;
      for (const char* n : {"q", "k", "v"}) conv.push_back(&at_in(ck, s, std::string("attention.") + n + "_conv1d.weight"));
      b.conv_w = ld.stack(conv);
      b.a_log = ld.f32_of_bf16(at_in(ck, s, "attention.decay.A_log"), st_);
      b.dt_bias = ld.f32_of_bf16(at_in(ck, s, "attention.decay.dt_bias"), st_);
      b.o_norm = ld.one(at_in(ck, s, "attention.o_norm.weight"));
      b.wo = ld.one(at_in(ck, s, "attention.wo.weight"));
    } else {
      b.qkv = ld.mxfp8({wq(ck, s, "attention.wq"), wq(ck, s, "attention.wk"), wq(ck, s, "attention.wv")});
      b.attn_o = ld.mxfp8({wq(ck, s, "attention.wo")});
      b.q_in_w = ld.one(at_in(ck, s, "attention.indexer.q_input_norm.weight"));
      b.q_in_b = ld.one(at_in(ck, s, "attention.indexer.q_input_norm.bias"));
      b.wq_b = ld.mxfp8({wq(ck, s, "attention.indexer.wq_b")});
      b.kw = ld.stack({&at_in(ck, s, "attention.indexer.wk.weight"), &at_in(ck, s, "attention.indexer.weights_proj.weight")});
      b.k_norm_w = ld.one(at_in(ck, s, "attention.indexer.k_norm.weight"));
      b.k_norm_b = ld.one(at_in(ck, s, "attention.indexer.k_norm.bias"));
    }
    if (cb.ffn) {
      conn(ck, s, "ffn_connection", c_.max_forget, b.ffn.read, b.ffn.write, b.ffn.ret);
      b.ffn_norm = ld.one(at_in(ck, s, "ffn_norm.weight"));
    }
    if (cb.ffn == 1) {
      b.w1 = ld.mxfp8({wq(ck, s, "ffn.ffn.w1")});
      b.w2 = ld.mxfp8({wq(ck, s, "ffn.ffn.w2")});
    } else if (cb.ffn == 2) {
      float r[3];
      logits3(ck, at_in(ck, s, "shortcut_moe_reader.read_logit"), r);
      for (int i = 0; i < 3; ++i) b.shortcut_read[i] = round_bf16_host(sigmoid_host(r[i]));
      b.shortcut_norm = ld.one(at_in(ck, s, "shortcut_moe_pre_norm.weight"));
      b.gate = ld.one(at_in(ck, s, "gate.weight"));
      b.router_bias = ld.one(at_in(ck, s, "router_biases"));
      b.down = ld.one(at_in(ck, s, "routed_expert_down_proj.weight"));
      b.routed_norm = ld.one(at_in(ck, s, "routed_expert_norm.weight"));
      b.up = ld.one(at_in(ck, s, "routed_expert_up_proj.weight"));
      b.w1 = ld.mxfp8({wq(ck, s, "shared_experts.w1")});
      b.w2 = ld.mxfp8({wq(ck, s, "shared_experts.w2")});
      // routed experts: [w1 codes E][w1 scales E][w2 codes E][w2 scales E]
      const size_t I = size_t(c_.moe_inter), Lt = size_t(c_.latent);
      const size_t w1c = I * Lt / 2, w1s = I * Lt / 32, w2c = Lt * I / 2, w2s = Lt * I / 32;
      b.experts = ld.alloc(size_t(E) * (w1c + w1s + w2c + w2s));
      uint8_t* base = b.experts.as<uint8_t>();
      uint8_t *p1c = base, *p1s = p1c + E * w1c, *p2c = p1s + E * w1s, *p2s = p2c + E * w2c;
      std::vector<const uint8_t*> tab(size_t(4) * E);
      const std::string pre = std::string("experts.");
      for (int e = 0; e < E; ++e) {
        const std::string n = pre + std::to_string(e);
        const TensorInfo* ts[4] = {&at_in(ck, s, n + ".w1.weight"), &at_in(ck, s, n + ".w1.weight_scale"),
                                   &at_in(ck, s, n + ".w2.weight"), &at_in(ck, s, n + ".w2.weight_scale")};
        uint8_t* dst[4] = {p1c + e * w1c, p1s + e * w1s, p2c + e * w2c, p2s + e * w2s};
        const size_t want[4] = {w1c, w1s, w2c, w2s};
        for (int i = 0; i < 4; ++i) {
          if (ts[i]->nbytes != want[i]) throw std::runtime_error(ts[i]->name + ": unexpected size");
          ld.items.push_back({ts[i], dst[i]});
          tab[size_t(i) * E + e] = dst[i];
        }
        ld.repacks.push_back({dst[0], dst[1], int(I), int(Lt)});
        ld.repacks.push_back({dst[2], dst[3], int(Lt), int(I)});
      }
      b.tabs = ld.alloc(tab.size() * sizeof(void*));
      UH_CHECK(hipMemcpy(b.tabs.data(), tab.data(), tab.size() * sizeof(void*), hipMemcpyHostToDevice));
    }
    ld.run(up, st_);
    if (bi % 8 == 7 || bi + 1 == c_.blocks.size())
      std::printf("nemochonk: %zu of %zu blocks loaded, %.1f GB, %.0f s\n", bi + 1, c_.blocks.size(),
                  double(weight_bytes_) / 1e9,
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
}

void NemoChonkModel::copy_state(int slot, int snap, bool to_snapshot) {
  if (snap < 0 || snap >= g_.snapshots) throw std::runtime_error("NemoChonk: snapshot id");
  const size_t C = size_t(c_.gdp_conv_dim()), conv = 3 * C * 2,
               rec = size_t(c_.gdp_heads) * c_.gdp_v * c_.gdp_k * 4;
  uint8_t* base = ptr<uint8_t>(snaps_) + size_t(snap) * snap_bytes_;
  for (int gi = 0; gi < c_.n_gdp; ++gi) {
    uint8_t* sc = base + size_t(gi) * (conv + rec);
    uint8_t* sr = sc + conv;
    uint8_t* cs = ptr<uint8_t>(conv_state_[size_t(gi)]) + size_t(slot) * conv;
    uint8_t* rs = ptr<uint8_t>(gdp_state_[size_t(gi)]) + size_t(slot) * rec;
    UH_CHECK(hipMemcpyAsync(to_snapshot ? sc : cs, to_snapshot ? cs : sc, conv, hipMemcpyDeviceToDevice, st_));
    UH_CHECK(hipMemcpyAsync(to_snapshot ? sr : rs, to_snapshot ? rs : sr, rec, hipMemcpyDeviceToDevice, st_));
  }
}

void NemoChonkModel::set_block_tables(const std::vector<int32_t>& tables) {
  rt::DeviceGuard guard(dev_);
  const size_t n = size_t(g_.max_slots) * max_pages_per_seq();
  if (tables.size() != n) throw std::runtime_error("NemoChonk: block tables size");
  UH_CHECK(hipMemcpy(tables_.data(), tables.data(), n * 4, hipMemcpyHostToDevice));
}

uint64_t NemoChonkModel::submit(const StepInput& in) {
  rt::DeviceGuard guard(dev_);
  forward(in);
  return ++ticket_;
}

void NemoChonkModel::wait(uint64_t ticket, std::vector<float>& logits) {
  (void)ticket;
  rt::DeviceGuard guard(dev_);
  logits.resize(size_t(last_rows_) * c_.vocab);
  if (last_rows_)
    UH_CHECK(hipMemcpyAsync(logits.data(), logits_.data(), logits.size() * 4, hipMemcpyDeviceToHost, st_));
  UH_CHECK(hipStreamSynchronize(st_));
}

void NemoChonkModel::forward(const StepInput& in) {
  const int T = int(in.ids.size()), D = c_.dim, L = int(in.logit_rows.size());
  if (T <= 0 || T > g_.max_tokens || L > g_.max_logit_rows) throw std::runtime_error("NemoChonk: step size");
  std::vector<int32_t> slot(size_t(T), 0);
  int max_pos = 0;
  for (const Chunk& ch : in.chunks) {
    for (int i = 0; i < ch.n; ++i) slot[size_t(ch.t0 + i)] = ch.slot;
    if (ch.s0 + ch.n > g_.max_seq) throw std::runtime_error("NemoChonk: sequence longer than max_seq");
    max_pos = std::max(max_pos, ch.s0 + ch.n - 1);
  }
  if (in.chunks.size() > size_t(k::NcBatch::kMax)) throw std::runtime_error("NemoChonk: too many chunks");
  k::NcBatch batch;
  for (const Chunk& ch : in.chunks) batch.c[batch.n++] = k::NcChunk{ch.t0, ch.n, ch.slot, ch.s0 == 0 ? 1 : 0};
  UH_CHECK(hipMemcpyAsync(ids_.data(), in.ids.data(), size_t(T) * 4, hipMemcpyHostToDevice, st_));
  UH_CHECK(hipMemcpyAsync(pos_.data(), in.pos.data(), size_t(T) * 4, hipMemcpyHostToDevice, st_));
  UH_CHECK(hipMemcpyAsync(row_slot_.data(), slot.data(), size_t(T) * 4, hipMemcpyHostToDevice, st_));
  if (L) UH_CHECK(hipMemcpyAsync(logit_rows_.data(), in.logit_rows.data(), size_t(L) * 4, hipMemcpyHostToDevice, st_));

  for (const StateOp& op : in.restore) copy_state(op.slot, op.snapshot, false);
  bf16* X = ptr<bf16>(X_);
  k::embed_hc(ptr<int32_t>(ids_), ptr<bf16>(embed_), X, T, D, 3, st_);
  for (size_t bi = 0; bi < blocks_.size(); ++bi) {
    const auto& cb = c_.blocks[bi];
    const Block& b = blocks_[bi];
    k::nc_wide_read(X, T, D, k::NcRead{{b.attn.read[0], b.attn.read[1], b.attn.read[2]}}, ptr<bf16>(b.attn_norm),
                    c_.eps, ptr<bf16>(xn_), D, cb.attention ? ptr<bf16>(xq_) : nullptr, st_);
    if (cb.ffn == 2)
      k::nc_wide_read(X, T, D, k::NcRead{{b.shortcut_read[0], b.shortcut_read[1], b.shortcut_read[2]}},
                      ptr<bf16>(b.shortcut_norm), c_.eps, ptr<bf16>(sc_), D, nullptr, st_);
    if (cb.attention) attn_mixer(b, cb.attn, T, max_pos);  // the mixer's output -> y_
    else gdp_mixer(b, cb.gdp, T, batch);
    k::nc_wide_write(X, T, D, ptr<bf16>(y_), D, nullptr, 0,
                     k::NcWrite{{b.attn.write[0], b.attn.write[1], b.attn.write[2]},
                                {b.attn.ret[0], b.attn.ret[1], b.attn.ret[2]}},
                     st_);
    if (!cb.ffn) continue;
    k::nc_wide_read(X, T, D, k::NcRead{{b.ffn.read[0], b.ffn.read[1], b.ffn.read[2]}}, ptr<bf16>(b.ffn_norm), c_.eps,
                    ptr<bf16>(fn_), D, ptr<bf16>(fq_), st_);
    const k::NcWrite fw{{b.ffn.write[0], b.ffn.write[1], b.ffn.write[2]}, {b.ffn.ret[0], b.ffn.ret[1], b.ffn.ret[2]}};
    if (cb.ffn == 1) {
      dense_mlp(b, T);
      k::nc_wide_write(X, T, D, ptr<bf16>(y_), D, nullptr, 0, fw, st_);
    } else {
      moe(b, T);
      k::nc_wide_write(X, T, D, ptr<bf16>(routed_), D, ptr<bf16>(shared_), D, fw, st_);
    }
  }
  for (const StateOp& op : in.save) copy_state(op.slot, op.snapshot, true);
  last_rows_ = L;
  if (L) {
    k::nc_gather_rows(X, 3 * D, ptr<int32_t>(logit_rows_), ptr<bf16>(xl_), L, 3 * D, st_);
    k::nc_wide_read(ptr<bf16>(xl_), L, D, k::NcRead{{readout_[0], readout_[1], readout_[2]}}, ptr<bf16>(final_norm_),
                    c_.eps, ptr<bf16>(hl_), D, nullptr, st_);
    lin_f32(ptr<bf16>(hl_), D, ptr<bf16>(out_w_), ptr<float>(logits_), c_.vocab, L, c_.vocab, D,
                             st_);
  }
}

void NemoChonkModel::gdp_mixer(const Block& b, int gi, int T, const kernels::NcBatch& batch) {
  const int D = c_.dim, C = c_.gdp_conv_dim(), H = c_.gdp_heads, N = c_.gdp_n, QG = c_.gdp_qkvg();
  lin(ptr<bf16>(xn_), D, ptr<bf16>(b.qkvg), ptr<bf16>(qkvg_), QG, T, QG, D, st_);
  lin(ptr<bf16>(xn_), D, ptr<bf16>(b.db), ptr<bf16>(dbo_), c_.gdp_db(), T, c_.gdp_db(), D, st_);
  k::nc_gdp_conv(ptr<bf16>(qkvg_), QG, ptr<bf16>(conv_state_[size_t(gi)]), ptr<bf16>(b.conv_w), ptr<bf16>(ycv_), batch,
                 C, st_);
  k::nc_gdp_prep(ptr<bf16>(ycv_), C, ptr<bf16>(dbo_), ptr<float>(b.a_log), ptr<float>(b.dt_bias), ptr<float>(qn_),
                 ptr<float>(kn_), ptr<float>(eg_), ptr<float>(beta_), T, H, N, c_.gdp_k, st_);
  k::nc_gdp_recurrent(ptr<float>(qn_), ptr<float>(kn_), ptr<float>(eg_), ptr<float>(beta_), ptr<bf16>(ycv_), C,
                      c_.gdp_qd() + c_.gdp_kd(), ptr<float>(gdp_state_[size_t(gi)]), ptr<bf16>(go_), batch, H, N, st_);
  k::nc_gated_norm(ptr<bf16>(go_), ptr<bf16>(qkvg_) + C, QG, ptr<bf16>(b.o_norm), c_.eps, ptr<bf16>(gn_), T, H,
                   c_.gdp_v, st_);
  lin(ptr<bf16>(gn_), c_.gdp_od(), ptr<bf16>(b.wo), ptr<bf16>(y_), D, T, D, c_.gdp_od(), st_);
}

void NemoChonkModel::attn_mixer(const Block& b, int ai, int T, int max_pos) {
  const int D = c_.dim, Q = c_.attn_qkv(), KW = c_.idx_dim + c_.idx_heads;
  const k::NcPaged kv{ptr<uint8_t>(kv_pool_[size_t(ai)]), ptr<int32_t>(tables_), max_pages_per_seq(), g_.page_tokens,
                      k::kNcKvRowBytes};
  const k::NcPaged ix{ptr<uint8_t>(idx_pool_[size_t(ai)]), ptr<int32_t>(tables_), max_pages_per_seq(),
                      g_.page_tokens, k::kNcIdxRowBytes};
  lin(ptr<bf16>(xq_), D, ptr<bf16>(b.qkv), ptr<bf16>(qkv_), Q, T, Q, D, st_);
  const int koff = c_.heads * c_.head_dim, voff = koff + c_.head_dim;
  k::nc_kv_write(ptr<bf16>(qkv_), Q, koff, voff, ptr<int32_t>(row_slot_), ptr<int32_t>(pos_), kv, T, st_);
  // indexer keys (every row), queries and selection (rows past the top-k only)
  lin(ptr<bf16>(xn_), D, ptr<bf16>(b.kw), ptr<bf16>(kwo_), KW, T, KW, D, st_);
  k::nc_idx_k_write(ptr<bf16>(kwo_), KW, ptr<bf16>(b.k_norm_w), ptr<bf16>(b.k_norm_b), c_.idx_eps,
                    ptr<int32_t>(row_slot_), ptr<int32_t>(pos_), ix, T, st_);
  if (max_pos >= c_.idx_topk) {
    k::nc_layernorm(ptr<bf16>(xn_), D, ptr<bf16>(b.q_in_w), ptr<bf16>(b.q_in_b), c_.idx_eps, ptr<bf16>(ln_), D, T, D,
                    st_);
    k::nc_fq32(ptr<bf16>(ln_), D, ptr<bf16>(ln_), D, T, D, st_);
    const int QI = c_.idx_heads * c_.idx_dim;
    lin(ptr<bf16>(ln_), D, ptr<bf16>(b.wq_b), ptr<bf16>(qi_), QI, T, QI, D, st_);
    const int H = c_.idx_heads, K = c_.idx_topk;
    k::nc_idx_q(ptr<bf16>(qi_), ptr<bf16>(kwo_), KW, ptr<float>(qf_), ptr<float>(wf_), T, H, st_);
    for (int r0 = 0; r0 < T; r0 += kIdxRows) {  // scores [rows][max_seq] for a block of rows at a time
      const int n = std::min(kIdxRows, T - r0);
      k::nc_idx_scores(ptr<float>(qf_) + size_t(r0) * H * c_.idx_dim, ptr<float>(wf_) + size_t(r0) * H,
                       ptr<int32_t>(row_slot_) + r0, ptr<int32_t>(pos_) + r0, ix, ptr<float>(scores_), g_.max_seq,
                       max_pos + 1, n, H, K, st_);
      k::nc_topk(ptr<float>(scores_), g_.max_seq, ptr<int32_t>(pos_) + r0, n, K, ptr<int32_t>(topidx_) + size_t(r0) * K,
                 st_);
    }
  }
  k::nc_sparse_attn(ptr<bf16>(qkv_), Q, ptr<int32_t>(row_slot_), ptr<int32_t>(pos_), kv, ptr<int32_t>(topidx_),
                    c_.idx_topk, ptr<bf16>(ao_), T, st_, ptr<float>(apart_));
  const int AO = c_.heads * c_.head_dim;
  k::nc_fq32(ptr<bf16>(ao_), AO, ptr<bf16>(ao_), AO, T, AO, st_);
  lin(ptr<bf16>(ao_), AO, ptr<bf16>(b.attn_o), ptr<bf16>(y_), D, T, D, AO, st_);
}

void NemoChonkModel::dense_mlp(const Block& b, int T) {
  const int D = c_.dim, I = c_.inter;
  lin(ptr<bf16>(fq_), D, ptr<bf16>(b.w1), ptr<bf16>(dh_), I, T, I, D, st_);
  k::nc_relu2(ptr<bf16>(dh_), I, T, I, c_.clamp, false, true, st_);
  lin(ptr<bf16>(dh_), I, ptr<bf16>(b.w2), ptr<bf16>(y_), D, T, D, I, st_);
}

void NemoChonkModel::moe(const Block& b, int T) {
  const int D = c_.dim, E = c_.n_experts, K = c_.n_active, Lt = c_.latent, I = c_.moe_inter;
  const int P = T * K;
  // router (fp32 logits of the shortcut read) and the dispatch
  lin_f32(ptr<bf16>(sc_), D, ptr<bf16>(b.gate), ptr<float>(rlogits_), E, T, E, D, st_);
  k::glm_route(ptr<float>(rlogits_), ptr<float>(b.router_bias), ptr<int32_t>(sel_), ptr<float>(wt_), T, E, K,
               c_.route_scale, st_);
  auto* plan = ptr<k::MoePlan>(plan_);
  k::moe_count(ptr<int32_t>(sel_), T, K, ptr<int32_t>(count_), E, st_);
  const bool gv = k::mx_use_gemv(T);  // decode-sized steps: 8-row tiles through the grouped GEMV
  k::moe_plan(ptr<int32_t>(count_), ptr<uint8_t>(resident_), E, P, plan, ptr<k::Exl3Tile>(tiles_),
              ptr<k::Exl3Tile>(rtiles_), ptr<int32_t>(off_), ptr<int32_t>(fill_), max_tiles_, st_,
              gv ? k::kMxGemvTileRows : k::kExl3TileRows);
  k::moe_scatter(ptr<int32_t>(sel_), ptr<float>(wt_), T, K, ptr<int32_t>(off_), ptr<int32_t>(fill_),
                 ptr<int32_t>(eidx_), ptr<float>(ewt_), ptr<int32_t>(row_expert_), ptr<int32_t>(pidx_), st_);
  // routed: latent down, experts, combine, norm, up
  lin(ptr<bf16>(sc_), D, ptr<bf16>(b.down), ptr<bf16>(rin_), Lt, T, Lt, D, st_);
  k::nc_moe_gather_fq(ptr<bf16>(rin_), Lt, ptr<int32_t>(eidx_), ptr<bf16>(xa_), P, Lt, st_);
  const auto* tab = ptr<const uint8_t* const>(b.tabs);
  const int nt = gv ? std::min(max_tiles_, P + E) : max_tiles_;
  // w1 (K = 768, below the GEMV's K % 512) always through the GEMM; its tiles are the plan's either way.
  k::mx_grouped_gemm(ptr<bf16>(xa_), Lt, ptr<k::Exl3Tile>(tiles_), nt, tab, tab + E, ptr<bf16>(eh_), I, I, st_,
                     tiles_count(plan));
  k::nc_relu2(ptr<bf16>(eh_), I, P, I, c_.clamp, true, true, st_);
  if (gv) k::mx_grouped_gemv(ptr<bf16>(eh_), I, ptr<k::Exl3Tile>(tiles_), nt, tab + 2 * E, tab + 3 * E,
                             ptr<bf16>(ey_), Lt, Lt, st_, tiles_count(plan));
  else k::mx_grouped_gemm(ptr<bf16>(eh_), I, ptr<k::Exl3Tile>(tiles_), nt, tab + 2 * E, tab + 3 * E, ptr<bf16>(ey_),
                          Lt, Lt, st_, tiles_count(plan));
  k::nc_moe_combine(ptr<bf16>(ey_), ptr<int32_t>(pidx_), ptr<float>(ewt_), ptr<bf16>(racc_), T, K, Lt, st_);
  k::rmsnorm(ptr<bf16>(racc_), Lt, ptr<bf16>(b.routed_norm), ptr<bf16>(rn_), Lt, T, Lt, c_.eps, st_);
  lin(ptr<bf16>(rn_), Lt, ptr<bf16>(b.up), ptr<bf16>(routed_), D, T, D, Lt, st_);
  // shared expert on the ffn read
  lin(ptr<bf16>(fq_), D, ptr<bf16>(b.w1), ptr<bf16>(sh_), I, T, I, D, st_);
  k::nc_relu2(ptr<bf16>(sh_), I, T, I, c_.clamp, false, true, st_);
  lin(ptr<bf16>(sh_), I, ptr<bf16>(b.w2), ptr<bf16>(shared_), D, T, D, I, st_);
}

}  // namespace unholy::engine
