#include "engine/nemochonk_model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>

#include "kernels/gemm_wmma.hpp"
#include "kernels/gemv.hpp"
#include "kernels/glm_fast.hpp"
#include "kernels/mx_moe.hpp"
#include "kernels/nemochonk.hpp"
#include "kernels/ref.hpp"
#include "kernels/vision.hpp"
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

// A block's tensors: under any of its name prefixes ("layers.<sublayer>." for each sublayer, or "mtp_layers.0.").
struct Names {
  const Checkpoint& ck;
  std::vector<std::string> pre;
  const TensorInfo* find(const std::string& rest) const {
    for (const auto& p : pre)
      if (const TensorInfo* t = ck.find(p + rest)) return t;
    return nullptr;
  }
  const TensorInfo& at(const std::string& rest) const {
    const TensorInfo* t = find(rest);
    if (!t) throw std::runtime_error("NemoChonk checkpoint: no " + pre.front() + rest);
    return *t;
  }
  std::pair<const TensorInfo*, const TensorInfo*> mx(const std::string& prefix) const {
    return {&at(prefix + ".weight"), &at(prefix + ".qscale_weight")};
  }
};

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
    rt::DeviceBuffer *codes = nullptr, *scales = nullptr;  // then packed to these (gemv_mxfp8's layout), if set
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
  // MXFP8 linears stacked row-wise: each bf16 master with its f32 qscale [rows][cols / 32], rounded after upload;
  // codes / scales: also packed as e4m3 codes and scale exponents there (unless UNHOLY_NC_BF16_LINEARS=1).
  rt::DeviceBuffer mxfp8(const std::vector<std::pair<const TensorInfo*, const TensorInfo*>>& ws,
                         rt::DeviceBuffer* codes = nullptr, rt::DeviceBuffer* scales = nullptr) {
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
    static const bool bf16_only = std::getenv("UNHOLY_NC_BF16_LINEARS") != nullptr;
    Round r{b.as<uint16_t>(), rt::DeviceBuffer(dev, qbytes), rows, int(ws.front().first->shape[1])};
    if (!bf16_only && r.cols % 512 == 0) r.codes = codes, r.scales = scales;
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
    rt::DeviceBuffer bad(dev, sizeof(unsigned));
    UH_CHECK(hipMemsetAsync(bad.data(), 0, sizeof(unsigned), st));
    for (auto& r : rounds) {
      if (!r.codes) continue;
      *r.codes = alloc(size_t(r.rows) * r.cols);
      *r.scales = alloc(size_t(r.rows) * r.cols / 32);
      k::nc_mxfp8_pack(r.w, r.qs.as<float>(), r.rows, r.cols, r.codes->as<uint8_t>(), r.scales->as<uint8_t>(),
                       bad.as<unsigned>(), st);
    }
    unsigned nbad = 0;
    UH_CHECK(hipMemcpyAsync(&nbad, bad.data(), sizeof nbad, hipMemcpyDeviceToHost, st));
    UH_CHECK(hipStreamSynchronize(st));
    if (nbad) throw std::runtime_error("NemoChonk: " + std::to_string(nbad) + " MXFP8 weights not exact as e4m3 codes");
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

void conn(const Names& nm, const std::string& name, float max_forget, float* read, float* write, float* ret) {
  float r[3], w[3], d[3];
  logits3(nm.ck, nm.at(name + ".reader.read_logit"), r);
  logits3(nm.ck, nm.at(name + ".writer.write_logit"), w);
  logits3(nm.ck, nm.at(name + ".writer.discount.retention_logit"), d);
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
// An MXFP8 linear: its fp8 copy for GEMV-sized steps (bit-identical to the bf16 GEMV, half the bytes), else bf16.
void lin_mx(const uint16_t* a, int lda, const rt::DeviceBuffer& w, const rt::DeviceBuffer& codes,
            const rt::DeviceBuffer& scales, uint16_t* c, int ldc, int M, int N, int K, hipStream_t st) {
  if (codes.data() && gemv_fits(M, K) && K % 512 == 0)
    k::gemv_mxfp8(a, lda, codes.as<uint8_t>(), scales.as<uint8_t>(), c, ldc, M, N, K, st);
  else
    lin(a, lda, w.as<uint16_t>(), c, ldc, M, N, K, st);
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
    kv_pool_.push_back(buf(rows * k::kNcKvRowBytesBf16));  // the fp8 values, stored as bf16 (no decode on reads)
    idx_pool_.push_back(buf(rows * k::kNcIdxRowBytes));
  }
  tables_ = buf(S * max_pages_per_seq() * 4);
  const int MD = g_.mtp_drafts;
  if (MD > 0) {
    mtp_kv_ = buf(rows * k::kNcKvRowBytesBf16);
    mtp_idx_ = buf(rows * k::kNcIdxRowBytes);
    for (int i = 0; i < c_.n_gdp; ++i) {
      conv_bak_.push_back(buf(S * MD * 3 * C * 2));
      gdp_bak_.push_back(buf(S * MD * c_.gdp_heads * c_.gdp_v * c_.gdp_k * 4));
    }
    hbuf_ = buf(S * kHold * D * 2);
    hbase_.assign(S, 0);
    hcnt_.assign(S, 0);
    vs0_.assign(S, -1);
    vn_.assign(S, 0);
    mids_ = buf(T * 4);
    mpos_ = buf(T * 4);
    mslot_ = buf(T * 4);
    mh_ = buf(T * D * 2);
    mx_ = buf(T * D * 2);
    mcat_ = buf(T * 2 * D * 2);
    mout_ = buf(T * D * 2);
    dlog_ = buf(S * size_t(c_.vocab) * 4);
    dtok_ = buf(size_t(MD) * S * 8);
    didx_ = buf(S * 4);
    if (!g_.draft_shortlist.empty()) {  // the drafts' head: the listed rows of the LM head
      std::ifstream f(g_.draft_shortlist);
      if (!f) throw std::runtime_error("NemoChonk: cannot open the draft shortlist " + g_.draft_shortlist);
      std::vector<int32_t> ids;
      for (std::string line; std::getline(f, line);) {
        if (line.empty() || line[0] == '#') continue;
        const int v = std::stoi(line);
        if (v < 0 || v >= c_.vocab) throw std::runtime_error("NemoChonk: draft shortlist id out of range");
        ids.push_back(v);
      }
      n_sl_ = int(ids.size());
      map_sl_ = buf(ids.size() * 4);
      head_sl_ = buf(ids.size() * D * 2);
      UH_CHECK(hipMemcpy(map_sl_.data(), ids.data(), ids.size() * 4, hipMemcpyHostToDevice));
      k::nc_gather_rows(ptr<bf16>(out_w_), int(D), ptr<int32_t>(map_sl_), ptr<bf16>(head_sl_), n_sl_, int(D), st_);
      UH_CHECK(hipStreamSynchronize(st_));
    }
  }
  snap_bytes_ = size_t(c_.n_gdp) * (3 * C * 2 + size_t(c_.gdp_heads) * c_.gdp_v * c_.gdp_k * 4);
  snap_stride_ = (snap_bytes_ + 4095) / 4096 * 4096;
  if (g_.snapshots > 0)
    UH_CHECK(hipHostMalloc(reinterpret_cast<void**>(&snaps_), size_t(g_.snapshots) * snap_stride_, hipHostMallocDefault));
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
  // the indexer's scores: [rows][the step's keys], as many rows at a time as fit (at least kIdxRows at max_seq)
  scores_elems_ = std::min(size_t(g_.max_tokens) * size_t(g_.max_seq),
                           std::max(size_t(kIdxRows) * size_t(g_.max_seq), size_t(16) << 20));
  scores_ = buf(scores_elems_ * 4);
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
  max_tiles_ = int((P + k::kMoeTileRows - 1) / k::kMoeTileRows + E);
  tiles_ = buf(size_t(max_tiles_) * sizeof(k::MoeTile));
  rtiles_ = buf(size_t(max_tiles_) * sizeof(k::MoeTile));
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
  hall_ = buf(T * D * 2);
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
  rt::DeviceGuard guard(dev_);
  if (st_) {
    (void)hipStreamSynchronize(st_);
    (void)hipStreamDestroy(st_);
  }
  if (io_st_) (void)hipStreamDestroy(io_st_);
  if (snaps_) (void)hipHostFree(snaps_);
  if (vst_) {
    (void)hipStreamSynchronize(vst_);
    (void)hipStreamDestroy(vst_);
  }
  if (img_host_) (void)hipHostFree(img_host_);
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
  // One block's weights; wide: the trunk's wide-residual connections (the MTP layer has a plain residual).
  const auto load_block = [&](const Names& nm, Block& b, bool attention, int ffn, bool wide) {
    if (wide) conn(nm, "attention_connection", c_.max_forget, b.attn.read, b.attn.write, b.attn.ret);
    b.attn_norm = ld.one(nm.at("attention_norm.weight"));
    if (!attention) {
      std::vector<const TensorInfo*> qkvg;
      for (const char* n : {"wq", "wk", "wv", "wo_gate"}) qkvg.push_back(&nm.at(std::string("attention.") + n + ".weight"));
      b.qkvg = ld.stack(qkvg);
      b.db = ld.stack({&nm.at("attention.w_decay.weight"), &nm.at("attention.w_beta.weight")});
      std::vector<const TensorInfo*> conv;
      for (const char* n : {"q", "k", "v"}) conv.push_back(&nm.at(std::string("attention.") + n + "_conv1d.weight"));
      b.conv_w = ld.stack(conv);
      b.a_log = ld.f32_of_bf16(nm.at("attention.decay.A_log"), st_);
      b.dt_bias = ld.f32_of_bf16(nm.at("attention.decay.dt_bias"), st_);
      b.o_norm = ld.one(nm.at("attention.o_norm.weight"));
      b.wo = ld.one(nm.at("attention.wo.weight"));
    } else {
      b.qkv = ld.mxfp8({nm.mx("attention.wq"), nm.mx("attention.wk"), nm.mx("attention.wv")}, &b.qkv_fp8.codes,
                       &b.qkv_fp8.scales);
      b.attn_o = ld.mxfp8({nm.mx("attention.wo")}, &b.attn_o_fp8.codes, &b.attn_o_fp8.scales);
      b.q_in_w = ld.one(nm.at("attention.indexer.q_input_norm.weight"));
      b.q_in_b = ld.one(nm.at("attention.indexer.q_input_norm.bias"));
      b.wq_b = ld.mxfp8({nm.mx("attention.indexer.wq_b")}, &b.wq_b_fp8.codes, &b.wq_b_fp8.scales);
      b.kw = ld.stack({&nm.at("attention.indexer.wk.weight"), &nm.at("attention.indexer.weights_proj.weight")});
      b.k_norm_w = ld.one(nm.at("attention.indexer.k_norm.weight"));
      b.k_norm_b = ld.one(nm.at("attention.indexer.k_norm.bias"));
    }
    if (ffn) {
      if (wide) conn(nm, "ffn_connection", c_.max_forget, b.ffn.read, b.ffn.write, b.ffn.ret);
      b.ffn_norm = ld.one(nm.at("ffn_norm.weight"));
    }
    if (ffn == 1) {
      b.w1 = ld.mxfp8({nm.mx("ffn.ffn.w1")}, &b.w1_fp8.codes, &b.w1_fp8.scales);
      b.w2 = ld.mxfp8({nm.mx("ffn.ffn.w2")}, &b.w2_fp8.codes, &b.w2_fp8.scales);
    } else if (ffn == 2) {
      if (wide) {
        float r[3];
        logits3(ck, nm.at("shortcut_moe_reader.read_logit"), r);
        for (int i = 0; i < 3; ++i) b.shortcut_read[i] = round_bf16_host(sigmoid_host(r[i]));
      }
      b.shortcut_norm = ld.one(nm.at("shortcut_moe_pre_norm.weight"));
      b.gate = ld.one(nm.at("gate.weight"));
      b.router_bias = ld.one(nm.at("router_biases"));
      b.down = ld.one(nm.at("routed_expert_down_proj.weight"));
      b.routed_norm = ld.one(nm.at("routed_expert_norm.weight"));
      b.up = ld.one(nm.at("routed_expert_up_proj.weight"));
      b.w1 = ld.mxfp8({nm.mx("shared_experts.w1")}, &b.w1_fp8.codes, &b.w1_fp8.scales);
      b.w2 = ld.mxfp8({nm.mx("shared_experts.w2")}, &b.w2_fp8.codes, &b.w2_fp8.scales);
      // routed experts: [w1 codes E][w1 scales E][w2 codes E][w2 scales E]
      const size_t I = size_t(c_.moe_inter), Lt = size_t(c_.latent);
      const size_t w1c = I * Lt / 2, w1s = I * Lt / 32, w2c = Lt * I / 2, w2s = Lt * I / 32;
      b.experts = ld.alloc(size_t(E) * (w1c + w1s + w2c + w2s));
      uint8_t* base = b.experts.as<uint8_t>();
      uint8_t *p1c = base, *p1s = p1c + E * w1c, *p2c = p1s + E * w1s, *p2s = p2c + E * w2c;
      std::vector<const uint8_t*> tab(size_t(4) * E);
      for (int e = 0; e < E; ++e) {
        const std::string n = "experts." + std::to_string(e);
        const TensorInfo* ts[4] = {&nm.at(n + ".w1.weight"), &nm.at(n + ".w1.weight_scale"), &nm.at(n + ".w2.weight"),
                                   &nm.at(n + ".w2.weight_scale")};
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
  };
  blocks_.resize(c_.blocks.size());
  for (size_t bi = 0; bi < c_.blocks.size(); ++bi) {
    const auto& cb = c_.blocks[bi];
    Names nm{ck, {}};
    for (int i : cb.subs) nm.pre.push_back("layers." + std::to_string(i) + ".");
    load_block(nm, blocks_[bi], cb.attention, cb.ffn, true);
    if (bi % 8 == 7 || bi + 1 == c_.blocks.size())
      std::printf("nemochonk: %zu of %zu blocks loaded, %.1f GB, %.0f s\n", bi + 1, c_.blocks.size(),
                  double(weight_bytes_) / 1e9,
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  if (g_.mtp_drafts > 0) {
    load_block(Names{ck, {"mtp_layers.0."}}, mtp_, true, 2, false);
    mtp_linear_ = ld.mxfp8({{&ck.at("mtp_linear.weight"), &ck.at("mtp_linear.qscale_weight")}},
                           &mtp_linear_fp8_.codes, &mtp_linear_fp8_.scales);
    mtp_norm_ = ld.one(ck.at("mtp_norm.weight"));
    mtp_norm_e_ = ld.one(ck.at("mtp_norm_e.weight"));
    mtp_norm_h_ = ld.one(ck.at("mtp_norm_h.weight"));
    ld.run(up, st_);
    std::printf("nemochonk: MTP layer loaded, %.1f GB in all\n", double(weight_bytes_) / 1e9);
  }
  if (g_.vision && c_.vit_layers > 0) load_vision(ck);
}

void NemoChonkModel::load_vision(const Checkpoint& ck) {
  const auto t0 = std::chrono::steady_clock::now();
  const size_t before = weight_bytes_;
  Uploader up(ck);
  Loader ld{ck, dev_, weight_bytes_, {}, {}, {}};
  const int VD = c_.vit_dim, P = c_.vit_patch, D = c_.dim, I = c_.vit_inter, PV = 3 * P * P;
  if (PV > kVitK) throw std::runtime_error("NemoChonk: vision patch too large");
  {  // the patch conv [VD][3][P][P] as [VD][kVitK], zero-padded columns
    const TensorInfo& t = ck.at("vision_encoder.patch_conv.weight");
    if (t.dtype != model::DType::BF16 || t.nbytes != size_t(VD) * PV * 2)
      throw std::runtime_error("NemoChonk: vision_encoder.patch_conv.weight shape");
    const auto v = ck.as<uint16_t>(t);
    std::vector<uint16_t> h(size_t(VD) * kVitK, 0);
    for (int r = 0; r < VD; ++r) std::memcpy(&h[size_t(r) * kVitK], &v[size_t(r) * PV], size_t(PV) * 2);
    vit_patch_w_ = ld.alloc(h.size() * 2);
    UH_CHECK(hipMemcpy(vit_patch_w_.data(), h.data(), h.size() * 2, hipMemcpyHostToDevice));
  }
  vit_ln_pre_ = ld.one(ck.at("vision_encoder.ln_pre.weight"));
  vit_pre_norm_ = ld.one(ck.at("pre_mm_projector_norm.weight"));
  vit_.resize(size_t(c_.vit_layers));
  for (int i = 0; i < c_.vit_layers; ++i) {
    const std::string pre = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
    VitBlock& b = vit_[size_t(i)];
    b.attn_norm = ld.one(ck.at(pre + "attention_norm.weight"));
    b.ffn_norm = ld.one(ck.at(pre + "ffn_norm.weight"));
    b.qkv = ld.stack({&ck.at(pre + "attention.wq.weight"), &ck.at(pre + "attention.wk.weight"),
                      &ck.at(pre + "attention.wv.weight")});
    b.wo = ld.one(ck.at(pre + "attention.wo.weight"));
    b.w13 = ld.stack({&ck.at(pre + "feed_forward.w1.weight"), &ck.at(pre + "feed_forward.w3.weight")});
    b.w2 = ld.one(ck.at(pre + "feed_forward.w2.weight"));
  }
  vit_merge_w_ = ld.one(ck.at("patch_merger.merging_layer.weight"));
  vit_w_in_ = ld.one(ck.at("vision_language_adapter.w_in.weight"));
  vit_w_out_ = ld.one(ck.at("vision_language_adapter.w_out.weight"));
  ld.run(up, st_);
  vit_special_ = ld.alloc(size_t(2) * D * 2);
  for (int k = 0; k < 2; ++k)
    UH_CHECK(hipMemcpy(ptr<uint8_t>(vit_special_) + size_t(k) * D * 2,
                       ptr<uint8_t>(embed_) + size_t(k ? c_.image_end : c_.image_break) * D * 2, size_t(D) * 2,
                       hipMemcpyDeviceToDevice));
  const int side = c_.vit_image_size / P;
  vit_max_patches_ = side * side;
  const size_t N = size_t(vit_max_patches_), Q = N / size_t(c_.vit_merge * c_.vit_merge);
  auto buf = [&](size_t bytes) { return rt::DeviceBuffer(dev_, std::max<size_t>(bytes, 16)); };
  vit_patches_ = buf(N * kVitK * 2);
  for (auto* b : {&vit_x_, &vit_h_, &vit_att_, &vit_r_}) *b = buf(N * VD * 2);
  vit_big_ = buf(N * std::max(3 * VD, 2 * I) * 2);  // qkv, then the gate | up
  vit_a_ = buf(N * I * 2);
  vit_cs_ = buf(N * 64 * 2 * 4);
  vit_unf_ = buf(Q * 4 * VD * 2);
  vit_z_ = buf(Q * VD * 2);
  vit_t_ = buf(Q * D * 2);
  vit_o_ = buf(Q * D * 2);
  const size_t rows = Q + size_t(side / c_.vit_merge);  // the block: rows of w tokens + a break / end each
  vit_rows_ = buf(rows * D * 2);
  vit_src_ = buf(rows * 4);
  UH_CHECK(hipHostMalloc(reinterpret_cast<void**>(&img_host_), size_t(g_.max_tokens) * D * 2, hipHostMallocDefault));
  img_dev_ = buf(size_t(g_.max_tokens) * D * 2);
  UH_CHECK(hipStreamCreateWithFlags(&vst_, hipStreamNonBlocking));
  vit_loaded_ = true;
  std::printf("nemochonk: vision encoder loaded, %.1f GB (+%.1f GB scratch for %d x %d px), %.1f s\n",
              double(weight_bytes_ - before) / 1e9,
              double(N * (kVitK + 4 * VD + std::max(3 * VD, 2 * I) + I + 256) * 2 + Q * (4 * VD + VD + 2 * D) * 2) / 1e9,
              c_.vit_image_size, c_.vit_image_size,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

void NemoChonkModel::encode_image(const vision::NemoChonkPixels& px, std::vector<uint16_t>& rows) {
  if (!vit_loaded_) throw std::runtime_error("NemoChonk: no vision encoder loaded");
  std::lock_guard<std::mutex> lock(vit_mu_);
  rt::DeviceGuard guard(dev_);
  const int VD = c_.vit_dim, H = c_.vit_heads, I = c_.vit_inter, D = c_.dim, P = c_.vit_patch, PV = 3 * P * P;
  const int gh = px.grid_h, gw = px.grid_w, N = gh * gw, m = c_.vit_merge;
  if (N <= 0 || N > vit_max_patches_ || gh % m || gw % m || px.patches.size() != size_t(N) * PV)
    throw std::runtime_error("NemoChonk: image grid");
  const int wt = gw / m, ht = gh / m, Q = wt * ht, nrows = ht * (wt + 1);
  hipStream_t st = vst_;
  {  // patches, padded
    std::vector<uint16_t> pp(size_t(N) * kVitK, 0);
    for (int n = 0; n < N; ++n) std::memcpy(&pp[size_t(n) * kVitK], &px.patches[size_t(n) * PV], size_t(PV) * 2);
    UH_CHECK(hipMemcpyAsync(vit_patches_.data(), pp.data(), pp.size() * 2, hipMemcpyHostToDevice, st));
    // RoPE-2D angles (precompute_freqs_cis_2d): pair i < 32 turns by row * f[2i], else by col * f[2(i - 32) + 1],
    // f[j] = 1 / theta^(2j / 128) in fp32
    float f[64];
    for (int j = 0; j < 64; ++j) f[j] = 1.0f / std::pow(c_.vit_theta, float(2 * j) / 128.0f);
    std::vector<float> cs(size_t(N) * 128);
    for (int n = 0; n < N; ++n)
      for (int i = 0; i < 64; ++i) {
        const float a = i < 32 ? float(n / gw) * f[2 * i] : float(n % gw) * f[2 * (i - 32) + 1];
        cs[(size_t(n) * 64 + i) * 2] = float(std::cos(double(a)));
        cs[(size_t(n) * 64 + i) * 2 + 1] = float(std::sin(double(a)));
      }
    UH_CHECK(hipMemcpyAsync(vit_cs_.data(), cs.data(), cs.size() * 4, hipMemcpyHostToDevice, st));
    std::vector<int32_t> src(static_cast<size_t>(nrows));
    for (int r = 0, k = 0; r < ht; ++r) {
      for (int c = 0; c < wt; ++c) src[size_t(k++)] = r * wt + c;
      src[size_t(k++)] = r + 1 < ht ? -1 : -2;  // [IMG_BREAK] / [IMG_END]: vit_special_ rows 0 / 1
    }
    UH_CHECK(hipMemcpyAsync(vit_src_.data(), src.data(), src.size() * 4, hipMemcpyHostToDevice, st));
    bf16 *x = ptr<bf16>(vit_x_), *h = ptr<bf16>(vit_h_), *big = ptr<bf16>(vit_big_);
    k::nc_gemm_bf16(ptr<bf16>(vit_patches_), kVitK, ptr<bf16>(vit_patch_w_), h, VD, N, VD, kVitK, st);
    k::vit_rmsnorm_hf(h, N, VD, ptr<bf16>(vit_ln_pre_), 1e-5f, x, st);
    const float scale = 1.0f / std::sqrt(128.0f);
    for (const VitBlock& b : vit_) {
      k::vit_rmsnorm_hf(x, N, VD, ptr<bf16>(b.attn_norm), 1e-5f, h, st);
      k::nc_gemm_bf16(h, VD, ptr<bf16>(b.qkv), big, 3 * VD, N, 3 * VD, VD, st);
      k::nc_vit_rope_pairs(big, N, H, ptr<float>(vit_cs_), st);
      k::vit_attention_wmma128(big, N, H, scale, ptr<bf16>(vit_att_), st);
      k::nc_gemm_bf16(ptr<bf16>(vit_att_), VD, ptr<bf16>(b.wo), ptr<bf16>(vit_r_), VD, N, VD, VD, st);
      k::vit_add(x, ptr<bf16>(vit_r_), size_t(N) * VD, st);
      k::vit_rmsnorm_hf(x, N, VD, ptr<bf16>(b.ffn_norm), 1e-5f, h, st);
      k::nc_gemm_bf16(h, VD, ptr<bf16>(b.w13), big, 2 * I, N, 2 * I, VD, st);
      k::nc_vit_silu_mul(big, N, I, ptr<bf16>(vit_a_), st);
      k::nc_gemm_bf16(ptr<bf16>(vit_a_), I, ptr<bf16>(b.w2), ptr<bf16>(vit_r_), VD, N, VD, I, st);
      k::vit_add(x, ptr<bf16>(vit_r_), size_t(N) * VD, st);
    }
    k::vit_rmsnorm_hf(x, N, VD, ptr<bf16>(vit_pre_norm_), c_.eps, h, st);
    k::vit_unfold(h, gh, gw, VD, m, ptr<bf16>(vit_unf_), st);
    k::nc_gemm_bf16(ptr<bf16>(vit_unf_), m * m * VD, ptr<bf16>(vit_merge_w_), ptr<bf16>(vit_z_), VD, Q, VD,
                    m * m * VD, st);
    k::nc_gemm_bf16(ptr<bf16>(vit_z_), VD, ptr<bf16>(vit_w_in_), ptr<bf16>(vit_t_), D, Q, D, VD, st);
    k::nc_vit_gelu_tanh(ptr<bf16>(vit_t_), size_t(Q) * D, st);
    k::nc_gemm_bf16(ptr<bf16>(vit_t_), D, ptr<bf16>(vit_w_out_), ptr<bf16>(vit_o_), D, Q, D, D, st);
    k::vit_assemble(ptr<bf16>(vit_o_), ptr<bf16>(vit_special_), ptr<int32_t>(vit_src_), nrows, D, ptr<bf16>(vit_rows_),
                    st);
    rows.resize(size_t(nrows) * D);
    UH_CHECK(hipMemcpyAsync(rows.data(), vit_rows_.data(), rows.size() * 2, hipMemcpyDeviceToHost, st));
    UH_CHECK(hipStreamSynchronize(st));
  }
}

void NemoChonkModel::copy_state(int slot, int snap, bool to_snapshot) {
  if (snap < 0 || snap >= g_.snapshots) throw std::runtime_error("NemoChonk: snapshot id");
  const size_t C = size_t(c_.gdp_conv_dim()), conv = 3 * C * 2,
               rec = size_t(c_.gdp_heads) * c_.gdp_v * c_.gdp_k * 4;
  uint8_t* base = snaps_ + size_t(snap) * snap_stride_;
  for (int gi = 0; gi < c_.n_gdp; ++gi) {
    uint8_t* sc = base + size_t(gi) * (conv + rec);
    uint8_t* sr = sc + conv;
    uint8_t* cs = ptr<uint8_t>(conv_state_[size_t(gi)]) + size_t(slot) * conv;
    uint8_t* rs = ptr<uint8_t>(gdp_state_[size_t(gi)]) + size_t(slot) * rec;
    UH_CHECK(hipMemcpyAsync(to_snapshot ? sc : cs, to_snapshot ? cs : sc, conv, hipMemcpyDefault, st_));
    UH_CHECK(hipMemcpyAsync(to_snapshot ? sr : rs, to_snapshot ? rs : sr, rec, hipMemcpyDefault, st_));
  }
}

void NemoChonkModel::snapshot_host(int id, std::vector<std::pair<uint8_t*, size_t>>& segs) const {
  if (snaps_ && id >= 0 && id < g_.snapshots) segs.emplace_back(snaps_ + size_t(id) * snap_stride_, snap_stride_);
}

size_t NemoChonkModel::page_bytes() const {
  const size_t layers = size_t(c_.n_attn) + (g_.mtp_drafts > 0 ? 1 : 0);
  return layers * size_t(g_.page_tokens) * (k::kNcKvRowBytesBf16 + k::kNcIdxRowBytes);
}

// Per page: each attention layer's K / V rows then its indexer keys, then the MTP layer's (the pools are [rows][row
// bytes], a page's rows contiguous). Full cache pages no step writes, or pages no step reads yet (step.hpp).
void NemoChonkModel::copy_pages(bool to_host, const std::vector<int32_t>& pages, const std::vector<uint8_t*>& host) {
  rt::DeviceGuard guard(dev_);
  if (!io_st_) UH_CHECK(hipStreamCreateWithFlags(&io_st_, hipStreamNonBlocking));
  const size_t pt = size_t(g_.page_tokens), kvb = pt * k::kNcKvRowBytesBf16, ixb = pt * k::kNcIdxRowBytes;
  for (size_t i = 0; i < pages.size(); ++i) {
    if (pages[i] < 0 || pages[i] >= g_.num_pages) throw std::runtime_error("NemoChonk: copy of a bad page");
    const size_t p = size_t(pages[i]);
    uint8_t* h = host[i];
    const auto one = [&](const rt::DeviceBuffer& pool, size_t bytes) {
      uint8_t* d = ptr<uint8_t>(pool) + p * bytes;
      UH_CHECK(hipMemcpyAsync(to_host ? h : d, to_host ? d : h, bytes, hipMemcpyDefault, io_st_));
      h += bytes;
    };
    for (int a = 0; a < c_.n_attn; ++a) {
      one(kv_pool_[size_t(a)], kvb);
      one(idx_pool_[size_t(a)], ixb);
    }
    if (g_.mtp_drafts > 0) {
      one(mtp_kv_, kvb);
      one(mtp_idx_, ixb);
    }
  }
  UH_CHECK(hipStreamSynchronize(io_st_));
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
  if (!in.backup.empty() && g_.mtp_drafts <= 0) throw std::runtime_error("NemoChonk: verify chunks without a drafter");
  for (const RingBackup& bk : in.backup) {  // a verify chunk: its state after each row but the last is kept
    if (bk.n > g_.mtp_drafts + 1) throw std::runtime_error("NemoChonk: verify chunk longer than the drafts");
    for (int i = 0; i < batch.n; ++i)
      if (batch.c[i].slot == bk.slot && in.chunks[size_t(i)].s0 == bk.s0) batch.c[i].save = bk.n - 1;
    vs0_[size_t(bk.slot)] = bk.s0;
    vn_[size_t(bk.slot)] = bk.n;
  }
  UH_CHECK(hipMemcpyAsync(ids_.data(), in.ids.data(), size_t(T) * 4, hipMemcpyHostToDevice, st_));
  UH_CHECK(hipMemcpyAsync(pos_.data(), in.pos.data(), size_t(T) * 4, hipMemcpyHostToDevice, st_));
  UH_CHECK(hipMemcpyAsync(row_slot_.data(), slot.data(), size_t(T) * 4, hipMemcpyHostToDevice, st_));
  if (L) UH_CHECK(hipMemcpyAsync(logit_rows_.data(), in.logit_rows.data(), size_t(L) * 4, hipMemcpyHostToDevice, st_));

  for (const StateOp& op : in.restore) {
    copy_state(op.slot, op.snapshot, false);
    if (!hcnt_.empty()) hcnt_[size_t(op.slot)] = 0;  // the slot's held hidden rows belong to another sequence
  }
  bf16* X = ptr<bf16>(X_);
  k::embed_hc(ptr<int32_t>(ids_), ptr<bf16>(embed_), X, T, D, 3, st_);
  std::vector<int> img_off;  // each image range's first row in img_dev_
  if (!in.image_rows.empty()) {  // image rows over their tokens' embeddings, every stream
    if (!img_host_) throw std::runtime_error("NemoChonk: image rows without a vision encoder");
    size_t off = 0;
    for (const ImageRows& im : in.image_rows) {
      if (im.t0 < 0 || im.n <= 0 || im.t0 + im.n > T || off + size_t(im.n) > size_t(T))
        throw std::runtime_error("NemoChonk: image rows outside the batch");
      std::memcpy(img_host_ + off * D, im.rows, size_t(im.n) * D * 2);
      img_off.push_back(int(off));
      off += size_t(im.n);
    }
    UH_CHECK(hipMemcpyAsync(img_dev_.data(), img_host_, off * D * 2, hipMemcpyHostToDevice, st_));
    for (size_t i = 0; i < in.image_rows.size(); ++i)
      k::put_rows_hc(ptr<bf16>(img_dev_) + size_t(img_off[i]) * D, in.image_rows[i].n, X, in.image_rows[i].t0, D, 3,
                     st_);
  }
  for (size_t bi = 0; bi < blocks_.size(); ++bi) {
    const auto& cb = c_.blocks[bi];
    const Block& b = blocks_[bi];
    k::nc_wide_read(X, T, D, k::NcRead{{b.attn.read[0], b.attn.read[1], b.attn.read[2]}}, ptr<bf16>(b.attn_norm),
                    c_.eps, ptr<bf16>(xn_), D, cb.attention ? ptr<bf16>(xq_) : nullptr, st_);
    if (cb.ffn == 2)
      k::nc_wide_read(X, T, D, k::NcRead{{b.shortcut_read[0], b.shortcut_read[1], b.shortcut_read[2]}},
                      ptr<bf16>(b.shortcut_norm), c_.eps, ptr<bf16>(sc_), D, nullptr, st_);
    if (cb.attention)  // the mixer's output -> y_
      attn_mixer(b,
                 k::NcPaged{ptr<uint8_t>(kv_pool_[size_t(cb.attn)]), ptr<int32_t>(tables_), max_pages_per_seq(),
                            g_.page_tokens, k::kNcKvRowBytesBf16},
                 k::NcPaged{ptr<uint8_t>(idx_pool_[size_t(cb.attn)]), ptr<int32_t>(tables_), max_pages_per_seq(),
                            g_.page_tokens, k::kNcIdxRowBytes},
                 true, T, max_pos, ptr<int32_t>(row_slot_), ptr<int32_t>(pos_), true);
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
  const k::NcRead ro{{readout_[0], readout_[1], readout_[2]}};
  if (g_.mtp_drafts > 0) {
    // Every row's final-normed hidden state: the MTP layer reads them (and the logit rows come from them).
    k::nc_wide_read(X, T, D, ro, ptr<bf16>(final_norm_), c_.eps, ptr<bf16>(hall_), D, nullptr, st_);
    // The MTP layer's cache rows of the step: position p from the hidden state at p and the token at p + 1, for p in
    // [s0 - 1, s0 + n - 2] (s0 - 1 from the slot's held rows, when it has them).
    std::vector<int32_t> mid, mpos, msl;
    std::vector<ImgPut> mimg;
    // batch rows [t, t + n) give MTP rows [m, m + n) their token: image rows go there too
    const auto img_run = [&](int t, int mrow, int n) {
      for (size_t i = 0; i < in.image_rows.size(); ++i) {
        const ImageRows& im = in.image_rows[i];
        const int lo = std::max(t, im.t0), hi = std::min(t + n, im.t0 + im.n);
        if (lo < hi) mimg.push_back({mrow + (lo - t), hi - lo, img_off[i] + (lo - im.t0)});
      }
    };
    int M = 0, mmax = 0;
    const size_t row = size_t(D) * 2;
    for (const Chunk& ch : in.chunks) {
      const size_t sl = size_t(ch.slot);
      if (ch.s0 > 0 && hcnt_[sl] > 0 && ch.s0 - 1 >= hbase_[sl] && ch.s0 - 1 < hbase_[sl] + hcnt_[sl]) {
        UH_CHECK(hipMemcpyAsync(ptr<uint8_t>(mh_) + size_t(M) * row,
                                ptr<uint8_t>(hbuf_) + (sl * kHold + size_t(ch.s0 - 1 - hbase_[sl])) * row, row,
                                hipMemcpyDeviceToDevice, st_));
        mid.push_back(in.ids[size_t(ch.t0)]);
        mpos.push_back(ch.s0 - 1);
        msl.push_back(ch.slot);
        img_run(ch.t0, M, 1);
        ++M;
      }
      if (ch.n > 1) {
        UH_CHECK(hipMemcpyAsync(ptr<uint8_t>(mh_) + size_t(M) * row, ptr<uint8_t>(hall_) + size_t(ch.t0) * row,
                                size_t(ch.n - 1) * row, hipMemcpyDeviceToDevice, st_));
        for (int i = 0; i + 1 < ch.n; ++i) {
          mid.push_back(in.ids[size_t(ch.t0 + i + 1)]);
          mpos.push_back(ch.s0 + i);
          msl.push_back(ch.slot);
        }
        img_run(ch.t0 + 1, M, ch.n - 1);
        M += ch.n - 1;
      }
      mmax = std::max(mmax, ch.s0 + ch.n - 2);
    }
    if (M > 0) {
      UH_CHECK(hipMemcpyAsync(mids_.data(), mid.data(), size_t(M) * 4, hipMemcpyHostToDevice, st_));
      UH_CHECK(hipMemcpyAsync(mpos_.data(), mpos.data(), size_t(M) * 4, hipMemcpyHostToDevice, st_));
      UH_CHECK(hipMemcpyAsync(mslot_.data(), msl.data(), size_t(M) * 4, hipMemcpyHostToDevice, st_));
      mtp_rows(M, mmax, ptr<int32_t>(mids_), ptr<int32_t>(mpos_), ptr<int32_t>(mslot_), ptr<uint16_t>(mh_), mimg);
    }
    for (const Chunk& ch : in.chunks) {  // hold each chunk's last rows for the next step and draft()
      const size_t sl = size_t(ch.slot);
      const int cnt = std::min(ch.n, kHold);
      UH_CHECK(hipMemcpyAsync(ptr<uint8_t>(hbuf_) + sl * kHold * row,
                              ptr<uint8_t>(hall_) + size_t(ch.t0 + ch.n - cnt) * row, size_t(cnt) * row,
                              hipMemcpyDeviceToDevice, st_));
      hbase_[sl] = ch.s0 + ch.n - cnt;
      hcnt_[sl] = cnt;
    }
    if (L) {
      k::nc_gather_rows(ptr<bf16>(hall_), D, ptr<int32_t>(logit_rows_), ptr<bf16>(hl_), L, D, st_);
      lin_f32(ptr<bf16>(hl_), D, ptr<bf16>(out_w_), ptr<float>(logits_), c_.vocab, L, c_.vocab, D, st_);
    }
    return;
  }
  if (L) {
    k::nc_gather_rows(X, 3 * D, ptr<int32_t>(logit_rows_), ptr<bf16>(xl_), L, 3 * D, st_);
    k::nc_wide_read(ptr<bf16>(xl_), L, D, ro, ptr<bf16>(final_norm_), c_.eps, ptr<bf16>(hl_), D, nullptr, st_);
    lin_f32(ptr<bf16>(hl_), D, ptr<bf16>(out_w_), ptr<float>(logits_), c_.vocab, L, c_.vocab, D, st_);
  }
}

void NemoChonkModel::mtp_rows(int M, int max_pos, const int32_t* ids, const int32_t* pos, const int32_t* slot,
                              const uint16_t* h, const std::vector<ImgPut>& img) {
  const int D = c_.dim;
  const float eps = c_.eps;
  bf16 *x = ptr<bf16>(mx_), *cat = ptr<bf16>(mcat_);
  // the input: [rms(embedding) * norm_e, rms(h) * norm_h] through mtp_linear (MXFP8)
  k::embed_hc(ids, ptr<bf16>(embed_), x, M, D, 1, st_);
  for (const ImgPut& p : img) k::put_rows_hc(ptr<bf16>(img_dev_) + size_t(p.off) * D, p.n, x, p.row, D, 1, st_);
  k::rmsnorm(x, D, ptr<bf16>(mtp_norm_e_), cat, 2 * D, M, D, eps, st_);
  k::rmsnorm(h, D, ptr<bf16>(mtp_norm_h_), cat + D, 2 * D, M, D, eps, st_);
  k::nc_fq32(cat, 2 * D, cat, 2 * D, M, 2 * D, st_);
  lin_mx(cat, 2 * D, mtp_linear_, mtp_linear_fp8_.codes, mtp_linear_fp8_.scales, x, D, M, D, 2 * D, st_);
  // the block: pre-norm sparse MQA, then the latent MoE (routed on the block input, shared on the post-attention norm)
  k::rmsnorm(x, D, ptr<bf16>(mtp_.attn_norm), ptr<bf16>(xn_), D, M, D, eps, st_);
  k::nc_fq32(ptr<bf16>(xn_), D, ptr<bf16>(xq_), D, M, D, st_);
  k::rmsnorm(x, D, ptr<bf16>(mtp_.shortcut_norm), ptr<bf16>(sc_), D, M, D, eps, st_);
  attn_mixer(mtp_,
             k::NcPaged{ptr<uint8_t>(mtp_kv_), ptr<int32_t>(tables_), max_pages_per_seq(), g_.page_tokens,
                        k::kNcKvRowBytesBf16},
             k::NcPaged{ptr<uint8_t>(mtp_idx_), ptr<int32_t>(tables_), max_pages_per_seq(), g_.page_tokens,
                        k::kNcIdxRowBytes},
             true, M, max_pos, slot, pos);
  k::glm_add_bf16(x, ptr<bf16>(y_), size_t(M) * D, st_);  // residual = x + attention
  k::rmsnorm(x, D, ptr<bf16>(mtp_.ffn_norm), ptr<bf16>(fn_), D, M, D, eps, st_);
  k::nc_fq32(ptr<bf16>(fn_), D, ptr<bf16>(fq_), D, M, D, st_);
  moe(mtp_, M);
  k::glm_add_bf16(ptr<bf16>(routed_), ptr<bf16>(shared_), size_t(M) * D, st_);  // the feed-forward's output
  k::glm_add_bf16(ptr<bf16>(routed_), x, size_t(M) * D, st_);                    // + residual
  k::rmsnorm(ptr<bf16>(routed_), D, ptr<bf16>(mtp_norm_), ptr<bf16>(mout_), D, M, D, eps, st_);
}

void NemoChonkModel::draft(const std::vector<RingRestore>& restore, const std::vector<DraftReq>& reqs,
                           std::vector<int32_t>& tokens, std::vector<float>& conf) {
  rt::DeviceGuard guard(dev_);
  tokens.clear();
  conf.clear();
  const int MD = g_.mtp_drafts, D = c_.dim, V = c_.vocab;
  if (MD <= 0) throw std::runtime_error("draft: NemoChonk without its MTP layer");
  const size_t C = size_t(c_.gdp_conv_dim()), conv = 3 * C * 2,
               rec = size_t(c_.gdp_heads) * c_.gdp_v * c_.gdp_k * 4;
  for (const RingRestore& r : restore) {  // the state after the last accepted row of the slot's verify chunk
    const size_t sl = size_t(r.slot);
    const int j = r.from - 1 - r.s0;
    if (r.slot < 0 || r.slot >= g_.max_slots || vs0_[sl] != r.s0 || j < 0 || j >= vn_[sl] - 1)
      throw std::runtime_error("draft: restore without its verify chunk");
    for (int gi = 0; gi < c_.n_gdp; ++gi) {
      UH_CHECK(hipMemcpyAsync(ptr<uint8_t>(conv_state_[size_t(gi)]) + sl * conv,
                              ptr<uint8_t>(conv_bak_[size_t(gi)]) + (sl * MD + size_t(j)) * conv, conv,
                              hipMemcpyDeviceToDevice, st_));
      UH_CHECK(hipMemcpyAsync(ptr<uint8_t>(gdp_state_[size_t(gi)]) + sl * rec,
                              ptr<uint8_t>(gdp_bak_[size_t(gi)]) + (sl * MD + size_t(j)) * rec, rec,
                              hipMemcpyDeviceToDevice, st_));
    }
  }
  const int R = int(reqs.size());
  if (R == 0) {
    UH_CHECK(hipStreamSynchronize(st_));
    return;
  }
  if (R > g_.max_slots) throw std::runtime_error("draft: more requests than slots");
  const size_t row = size_t(D) * 2;
  std::vector<int32_t> ids(static_cast<size_t>(R)), pos(static_cast<size_t>(R)), sl(static_cast<size_t>(R));
  for (int r = 0; r < R; ++r) {
    const DraftReq& q = reqs[size_t(r)];
    const size_t s = size_t(q.slot);
    if (q.token < 0 || q.token >= V) throw std::runtime_error("draft: token id outside the vocabulary");
    if (hcnt_[s] <= 0 || q.start < hbase_[s] || q.start >= hbase_[s] + hcnt_[s])
      throw std::runtime_error("draft: no hidden state held for the request's position");
    ids[size_t(r)] = q.token;
    sl[size_t(r)] = q.slot;
    UH_CHECK(hipMemcpyAsync(ptr<uint8_t>(mh_) + size_t(r) * row,
                            ptr<uint8_t>(hbuf_) + (s * kHold + size_t(q.start - hbase_[s])) * row, row,
                            hipMemcpyDeviceToDevice, st_));
  }
  UH_CHECK(hipMemcpyAsync(mslot_.data(), sl.data(), size_t(R) * 4, hipMemcpyHostToDevice, st_));
  UH_CHECK(hipMemcpyAsync(mids_.data(), ids.data(), size_t(R) * 4, hipMemcpyHostToDevice, st_));
  int32_t* dt = ptr<int32_t>(dtok_);  // per pass: R tokens, then R confidences
  for (int p = 0; p < MD; ++p) {
    int mmax = 0;
    for (int r = 0; r < R; ++r) {
      pos[size_t(r)] = std::min(reqs[size_t(r)].start + p, g_.max_seq - 1);
      mmax = std::max(mmax, pos[size_t(r)]);
    }
    UH_CHECK(hipMemcpyAsync(mpos_.data(), pos.data(), size_t(R) * 4, hipMemcpyHostToDevice, st_));
    const int32_t* pid = p == 0 ? ptr<int32_t>(mids_) : dt + size_t(p - 1) * 2 * R;
    mtp_rows(R, mmax, pid, ptr<int32_t>(mpos_), ptr<int32_t>(mslot_), p == 0 ? ptr<uint16_t>(mh_) : ptr<uint16_t>(mout_));
    if (n_sl_ > 0) {  // the shortlist's logits; its argmax mapped back to a token id
      lin_f32(ptr<bf16>(mout_), D, ptr<bf16>(head_sl_), ptr<float>(dlog_), n_sl_, R, n_sl_, D, st_);
      k::glm_argmax_conf(ptr<float>(dlog_), R, n_sl_, ptr<int32_t>(didx_),
                         reinterpret_cast<float*>(dt + size_t(p) * 2 * R + R), st_);
      k::nc_map_ids(ptr<int32_t>(didx_), ptr<int32_t>(map_sl_), dt + size_t(p) * 2 * R, R, st_);
    } else {
      lin_f32(ptr<bf16>(mout_), D, ptr<bf16>(out_w_), ptr<float>(dlog_), V, R, V, D, st_);
      k::glm_argmax_conf(ptr<float>(dlog_), R, V, dt + size_t(p) * 2 * R,
                         reinterpret_cast<float*>(dt + size_t(p) * 2 * R + R), st_);
    }
  }
  std::vector<int32_t> host(size_t(MD) * 2 * R);
  UH_CHECK(hipMemcpyAsync(host.data(), dt, host.size() * 4, hipMemcpyDeviceToHost, st_));
  UH_CHECK(hipStreamSynchronize(st_));
  tokens.resize(size_t(R) * MD);
  conf.resize(tokens.size());
  for (int r = 0; r < R; ++r) {
    float run = 1.0f;
    for (int p = 0; p < MD; ++p) {
      tokens[size_t(r) * MD + p] = host[size_t(p) * 2 * R + r];
      float c;
      std::memcpy(&c, &host[size_t(p) * 2 * R + R + r], 4);
      run *= c;
      conf[size_t(r) * MD + p] = run;
    }
  }
}

void NemoChonkModel::gdp_mixer(const Block& b, int gi, int T, const kernels::NcBatch& batch) {
  const int D = c_.dim, C = c_.gdp_conv_dim(), H = c_.gdp_heads, N = c_.gdp_n, QG = c_.gdp_qkvg();
  lin(ptr<bf16>(xn_), D, ptr<bf16>(b.qkvg), ptr<bf16>(qkvg_), QG, T, QG, D, st_);
  lin(ptr<bf16>(xn_), D, ptr<bf16>(b.db), ptr<bf16>(dbo_), c_.gdp_db(), T, c_.gdp_db(), D, st_);
  k::NcBackup bak;
  if (g_.mtp_drafts > 0)
    bak = k::NcBackup{ptr<bf16>(conv_bak_[size_t(gi)]), ptr<float>(gdp_bak_[size_t(gi)]), g_.mtp_drafts};
  static const bool unfused = std::getenv("UNHOLY_NC_GDP_UNFUSED") != nullptr;
  if (unfused) {
    k::nc_gdp_conv(ptr<bf16>(qkvg_), QG, ptr<bf16>(conv_state_[size_t(gi)]), ptr<bf16>(b.conv_w), ptr<bf16>(ycv_),
                   batch, C, st_, bak);
    k::nc_gdp_prep(ptr<bf16>(ycv_), C, ptr<bf16>(dbo_), ptr<float>(b.a_log), ptr<float>(b.dt_bias), ptr<float>(qn_),
                   ptr<float>(kn_), ptr<float>(eg_), ptr<float>(beta_), T, H, N, c_.gdp_k, st_);
    k::nc_gdp_recurrent(ptr<float>(qn_), ptr<float>(kn_), ptr<float>(eg_), ptr<float>(beta_), ptr<bf16>(ycv_), C,
                        c_.gdp_qd() + c_.gdp_kd(), ptr<float>(gdp_state_[size_t(gi)]), ptr<bf16>(go_), batch, H, N,
                        st_, bak);
  } else {
    k::nc_gdp_fused(ptr<bf16>(qkvg_), QG, C, c_.gdp_qd() + c_.gdp_kd(), ptr<bf16>(conv_state_[size_t(gi)]),
                    ptr<bf16>(b.conv_w), ptr<bf16>(dbo_), ptr<float>(b.a_log), ptr<float>(b.dt_bias),
                    ptr<float>(gdp_state_[size_t(gi)]), ptr<bf16>(go_), batch, H, N, st_, bak);
  }
  k::nc_gated_norm(ptr<bf16>(go_), ptr<bf16>(qkvg_) + C, QG, ptr<bf16>(b.o_norm), c_.eps, ptr<bf16>(gn_), T, H,
                   c_.gdp_v, st_);
  lin(ptr<bf16>(gn_), c_.gdp_od(), ptr<bf16>(b.wo), ptr<bf16>(y_), D, T, D, c_.gdp_od(), st_);
}

void NemoChonkModel::attn_mixer(const Block& b, const kernels::NcPaged& kv, const kernels::NcPaged& ix, bool bf16_kv,
                                int T, int max_pos, const int32_t* rslot, const int32_t* rpos, bool fq8_kv) {
  const int D = c_.dim, Q = c_.attn_qkv(), KW = c_.idx_dim + c_.idx_heads;
  lin_mx(ptr<bf16>(xq_), D, b.qkv, b.qkv_fp8.codes, b.qkv_fp8.scales, ptr<bf16>(qkv_), Q, T, Q, D, st_);
  const int koff = c_.heads * c_.head_dim, voff = koff + c_.head_dim;
  k::nc_kv_write(ptr<bf16>(qkv_), Q, koff, voff, rslot, rpos, kv, T, st_, bf16_kv, fq8_kv);
  // indexer keys (every row), queries and selection (rows past the top-k only)
  lin(ptr<bf16>(xn_), D, ptr<bf16>(b.kw), ptr<bf16>(kwo_), KW, T, KW, D, st_);
  k::nc_idx_k_write(ptr<bf16>(kwo_), KW, ptr<bf16>(b.k_norm_w), ptr<bf16>(b.k_norm_b), c_.idx_eps, rslot, rpos, ix, T,
                    st_);
  if (max_pos >= c_.idx_topk) {
    k::nc_layernorm(ptr<bf16>(xn_), D, ptr<bf16>(b.q_in_w), ptr<bf16>(b.q_in_b), c_.idx_eps, ptr<bf16>(ln_), D, T, D,
                    st_);
    k::nc_fq32(ptr<bf16>(ln_), D, ptr<bf16>(ln_), D, T, D, st_);
    const int QI = c_.idx_heads * c_.idx_dim;
    lin_mx(ptr<bf16>(ln_), D, b.wq_b, b.wq_b_fp8.codes, b.wq_b_fp8.scales, ptr<bf16>(qi_), QI, T, QI, D, st_);
    const int H = c_.idx_heads, K = c_.idx_topk;
    k::nc_idx_q(ptr<bf16>(qi_), ptr<bf16>(kwo_), KW, ptr<float>(qf_), ptr<float>(wf_), T, H, st_);
    // scores [rows][ld] for as many rows at a time as the buffer holds (ld: the step's keys, rounded up)
    const int ld = (max_pos + 1 + 63) / 64 * 64;
    const int rows = int(std::min<size_t>(size_t(T), scores_elems_ / size_t(ld) / 32 * 32));  // >= 64
    for (int r0 = 0; r0 < T; r0 += rows) {
      const int n = std::min(rows, T - r0);
      k::nc_idx_scores(ptr<float>(qf_) + size_t(r0) * H * c_.idx_dim, ptr<float>(wf_) + size_t(r0) * H,
                       rslot + r0, rpos + r0, ix, ptr<float>(scores_), ld, max_pos + 1, n, H, K, st_);
      k::nc_topk(ptr<float>(scores_), ld, rpos + r0, n, K, ptr<int32_t>(topidx_) + size_t(r0) * K, st_);
    }
  }
  k::nc_sparse_attn(ptr<bf16>(qkv_), Q, rslot, rpos, kv, ptr<int32_t>(topidx_), c_.idx_topk, ptr<bf16>(ao_), T, st_,
                    ptr<float>(apart_), bf16_kv);
  const int AO = c_.heads * c_.head_dim;
  k::nc_fq32(ptr<bf16>(ao_), AO, ptr<bf16>(ao_), AO, T, AO, st_);
  lin_mx(ptr<bf16>(ao_), AO, b.attn_o, b.attn_o_fp8.codes, b.attn_o_fp8.scales, ptr<bf16>(y_), D, T, D, AO, st_);
}

void NemoChonkModel::dense_mlp(const Block& b, int T) {
  const int D = c_.dim, I = c_.inter;
  lin_mx(ptr<bf16>(fq_), D, b.w1, b.w1_fp8.codes, b.w1_fp8.scales, ptr<bf16>(dh_), I, T, I, D, st_);
  k::nc_relu2(ptr<bf16>(dh_), I, T, I, c_.clamp, false, true, st_);
  lin_mx(ptr<bf16>(dh_), I, b.w2, b.w2_fp8.codes, b.w2_fp8.scales, ptr<bf16>(y_), D, T, D, I, st_);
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
  k::moe_plan(ptr<int32_t>(count_), ptr<uint8_t>(resident_), E, P, plan, ptr<k::MoeTile>(tiles_),
              ptr<k::MoeTile>(rtiles_), ptr<int32_t>(off_), ptr<int32_t>(fill_), max_tiles_, st_,
              gv ? k::kMxGemvTileRows : k::kMoeTileRows);
  k::moe_scatter(ptr<int32_t>(sel_), ptr<float>(wt_), T, K, ptr<int32_t>(off_), ptr<int32_t>(fill_),
                 ptr<int32_t>(eidx_), ptr<float>(ewt_), ptr<int32_t>(row_expert_), ptr<int32_t>(pidx_), st_);
  // routed: latent down, experts, combine, norm, up
  lin(ptr<bf16>(sc_), D, ptr<bf16>(b.down), ptr<bf16>(rin_), Lt, T, Lt, D, st_);
  k::nc_moe_gather_fq(ptr<bf16>(rin_), Lt, ptr<int32_t>(eidx_), ptr<bf16>(xa_), P, Lt, st_);
  const auto* tab = ptr<const uint8_t* const>(b.tabs);
  const int nt = gv ? std::min(max_tiles_, P + E) : max_tiles_;
  // w1 (K = 768, below the GEMV's K % 512) always through the GEMM; its tiles are the plan's either way.
  k::mx_grouped_gemm(ptr<bf16>(xa_), Lt, ptr<k::MoeTile>(tiles_), nt, tab, tab + E, ptr<bf16>(eh_), I, I, st_,
                     tiles_count(plan));
  if (gv) {
    k::nc_relu2(ptr<bf16>(eh_), I, P, I, c_.clamp, true, true, st_);
    k::mx_grouped_gemv(ptr<bf16>(eh_), I, ptr<k::MoeTile>(tiles_), nt, tab + 2 * E, tab + 3 * E, ptr<bf16>(ey_), Lt,
                       Lt, st_, tiles_count(plan));
  } else {  // (fused into w2's input tiles it was slower: w2's 6 column blocks each redo the activation)
    k::nc_relu2(ptr<bf16>(eh_), I, P, I, c_.clamp, true, true, st_);
    k::mx_grouped_gemm(ptr<bf16>(eh_), I, ptr<k::MoeTile>(tiles_), nt, tab + 2 * E, tab + 3 * E, ptr<bf16>(ey_), Lt,
                       Lt, st_, tiles_count(plan));
  }
  k::nc_moe_combine(ptr<bf16>(ey_), ptr<int32_t>(pidx_), ptr<float>(ewt_), ptr<bf16>(racc_), T, K, Lt, st_);
  k::rmsnorm(ptr<bf16>(racc_), Lt, ptr<bf16>(b.routed_norm), ptr<bf16>(rn_), Lt, T, Lt, c_.eps, st_);
  lin(ptr<bf16>(rn_), Lt, ptr<bf16>(b.up), ptr<bf16>(routed_), D, T, D, Lt, st_);
  // shared expert on the ffn read
  lin_mx(ptr<bf16>(fq_), D, b.w1, b.w1_fp8.codes, b.w1_fp8.scales, ptr<bf16>(sh_), I, T, I, D, st_);
  k::nc_relu2(ptr<bf16>(sh_), I, T, I, c_.clamp, false, true, st_);
  lin_mx(ptr<bf16>(sh_), I, b.w2, b.w2_fp8.codes, b.w2_fp8.scales, ptr<bf16>(shared_), D, T, D, I, st_);
}

}  // namespace unholy::engine
