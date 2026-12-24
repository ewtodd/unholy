#include "engine/hy4_resident.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#include "kernels/glm_fast.hpp"
#include "kernels/hy4.hpp"
#include "kernels/ref.hpp"
#include "model/loader.hpp"
#include "rt/hip.hpp"

namespace unholy::engine {

namespace k = unholy::kernels;

// ---------------------------------------------------------------------------------------------------
// Hy4ApuExperts

size_t Hy4ApuExperts::work_bytes(const model::Hy4Config& c, size_t cap) {
  const size_t Lt = c.latent, I = c.moe_inter;
  return cap * Lt * 2 + cap * 2 * I * 2 + cap * I * 2 + cap * Lt * 2;
}

size_t Hy4ApuExperts::staging_bytes(const model::Hy4Config& c, size_t cap) {
  const size_t tokens = cap / size_t(c.n_active), Lt = c.latent;
  return tokens * Lt * (2 + 4) + cap * 4 * 4 + sizeof(k::MoePlan) +
         size_t(model::hy4_max_tiles(c, int(tokens))) * sizeof(k::MoeTile);
}

Hy4ApuExperts::Hy4ApuExperts(const model::Hy4Config& c, int dev, size_t capacity_rows, std::shared_ptr<Layers> layers)
    : c_(c), dev_(dev), layers_(std::move(layers)) {
  rt::DeviceGuard g(dev);
  this->capacity_rows = capacity_rows;
  const size_t Lt = c.latent, I = c.moe_inter, cap = capacity_rows, tokens = cap / size_t(c.n_active);
  max_tiles = model::hy4_max_tiles(c, int(tokens));
  const unsigned flags = hipHostMallocPortable | hipHostMallocMapped;
  const auto pinned = [&](auto** host, auto** dev_ptr, size_t bytes) {
    UH_CHECK(hipHostMalloc(reinterpret_cast<void**>(host), bytes, flags));
    if (dev_ptr) UH_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(dev_ptr), *host, 0));
  };
  pinned(&in_host, &in_dev_, tokens * Lt * 2);    // compact token latent rows (bf16)
  pinned(&out_host, &out_dev_, tokens * Lt * 4);  // per-token partial sums (fp32)
  pinned(&w_host, &w_dev_, cap * 4);
  pinned(&e_host, &e_dev_, cap * 4);
  pinned(&p2u_host, &p2u_dev_, cap * 4);
  pinned(&u2p_host, &u2p_dev_, cap * 4);
  pinned(&plan_host, &plan_dev_, sizeof(k::MoePlan));
  pinned(&tiles_host, &tiles_dev_, size_t(max_tiles) * sizeof(k::MoeTile));
  UH_CHECK(hipHostMalloc(reinterpret_cast<void**>(&req_flag_), 64, flags | hipHostMallocCoherent));
  UH_CHECK(hipHostMalloc(reinterpret_cast<void**>(&done_flag_), 64, flags | hipHostMallocCoherent));
  *req_flag_ = 0;
  *done_flag_ = 0;
  UH_CHECK(hipStreamCreateWithFlags(&st_, hipStreamNonBlocking));
  xa_ = rt::DeviceBuffer(dev, cap * Lt * 2);
  gu_ = rt::DeviceBuffer(dev, cap * 2 * I * 2);
  eh_ = rt::DeviceBuffer(dev, cap * I * 2);
  pout_ = rt::DeviceBuffer(dev, cap * Lt * 2);
  if (layers_->size() < size_t(c.n_layers)) layers_->resize(size_t(c.n_layers));
}

Hy4ApuExperts::~Hy4ApuExperts() {
  rt::DeviceGuard g(dev_);
  if (st_) (void)hipStreamSynchronize(st_);
  if (stats_ && stats_[0])
    std::fprintf(stderr, "hy4 APU experts: %llu layer calls; per call %.2f local tiles, %.2f remote tiles, %.2f local "
                 "pairs, %.2f remote pairs\n", stats_[0], double(stats_[1]) / double(stats_[0]),
                 double(stats_[2]) / double(stats_[0]), double(stats_[3]) / double(stats_[0]),
                 double(stats_[4]) / double(stats_[0]));
  if (stats_) {
    std::fprintf(stderr, "hy4 APU experts: layer calls by rows:");
    for (int r = 0; r < 64; ++r)
      if (stats_[8 + r]) std::fprintf(stderr, " %d:%llu", r, stats_[8 + r]);
    std::fprintf(stderr, "\n");
    (void)hipHostFree(stats_);
  }
  if (st_) (void)hipStreamDestroy(st_);
  for (void* p : {static_cast<void*>(in_host), static_cast<void*>(out_host), static_cast<void*>(w_host),
                  static_cast<void*>(e_host), static_cast<void*>(plan_host), static_cast<void*>(tiles_host),
                  static_cast<void*>(p2u_host), static_cast<void*>(u2p_host), static_cast<void*>(req_flag_),
                  static_cast<void*>(done_flag_)})
    if (p) (void)hipHostFree(p);
}

void Hy4ApuExperts::add_layer(model::Hy4LayerWeights w) {
  const int L = w.layer;
  if (layers_->size() <= size_t(L)) layers_->resize(size_t(L) + 1);
  layers_->at(size_t(L)) = std::make_unique<model::Hy4LayerWeights>(std::move(w));
}

void Hy4ApuExperts::run(int, const std::vector<Job>&) {
  throw std::runtime_error("Hy4ApuExperts: host-synchronous jobs are not supported");
}

// The card stream raises req after staging; the APU stream waits for it, expands the compact token rows into its pair
// rows, runs the remote tiles (gate / up, clamped SwiGLU, down, routing weights), sums each token's pair rows into one
// fp32 row of out_host and raises done; join() makes the card stream wait for done.
void Hy4ApuExperts::enqueue(int layer, hipStream_t card_st, int P) {
  const auto* w = layers_->at(size_t(layer)).get();
  if (!w) throw std::runtime_error("Hy4ApuExperts: no experts of layer " + std::to_string(layer) + " on the APU");
  ++seq_;
  UH_CHECK(hipStreamWriteValue32(card_st, req_flag_, seq_, 0));
  rt::DeviceGuard g(dev_);
  UH_CHECK(hipStreamWaitValue32(st_, req_flag_, seq_, hipStreamWaitValueGte, 0xffffffffu));
  const int Lt = c_.latent;
  uint16_t* xa = xa_.as<uint16_t>();
  uint16_t* pout = pout_.as<uint16_t>();
  k::hy4_gather_remote(in_dev_, p2u_dev_, plan_dev_, xa, Lt, P, st_);
  model::hy4_experts_dev(c_, *w, xa, w_dev_, tiles_dev_, max_tiles, &plan_dev_->n_remote_tiles, P, gu_.as<uint16_t>(),
                         eh_.as<uint16_t>(), pout, st_, &plan_dev_->remote0, nullptr);
  k::glm_remote_partial(pout, u2p_dev_, &plan_dev_->n_remote_tokens, reinterpret_cast<float*>(out_dev_),
                        c_.n_active, Lt, P / c_.n_active, st_);
  static const bool stats = std::getenv("UNHOLY_HY4_REMOTE_STATS") != nullptr;
  if (stats) {
    if (!stats_) {
      UH_CHECK(hipHostMalloc(reinterpret_cast<void**>(&stats_), 72 * sizeof(unsigned long long),
                             hipHostMallocPortable | hipHostMallocMapped));
      std::memset(stats_, 0, 72 * sizeof(unsigned long long));
    }
    k::hy4_plan_stats(plan_dev_, stats_, st_);
  }
  UH_CHECK(hipStreamWriteValue32(st_, done_flag_, seq_, 0));
}

void Hy4ApuExperts::join(hipStream_t card_st) {
  UH_CHECK(hipStreamWaitValue32(card_st, done_flag_, seq_, hipStreamWaitValueGte, 0xffffffffu));
}

// ---------------------------------------------------------------------------------------------------
// Plan

Plan make_hy4_plan(const Hy4PlanInput& in) {
  const auto& c = *in.cfg;
  const auto& ck = *in.ck;
  const auto devs = query_devices();
  Plan pl;
  int ncard = 0;
  for (const auto& d : devs) {
    if (d.integrated) pl.apu = d.id;
    else if (ncard < 2) pl.card[ncard++] = d.id;
  }
  if (ncard < 2 || pl.apu < 0) throw std::runtime_error("plan: need two discrete cards and the APU");
  const auto info = [&](int id) -> const DeviceInfo& { return devs[size_t(id)]; };

  std::vector<size_t> dense(size_t(c.n_layers)), cache(size_t(c.n_layers));
  size_t total = 0;
  for (int L = 0; L < c.n_layers; ++L) {
    dense[size_t(L)] = model::hy4_dense_layer_bytes(ck, c, L, true);
    cache[size_t(L)] = model::hy4_cache_bytes(c, c.is_sparse(L), in.geo.max_slots, in.geo.num_pages, in.dfly);
    total += dense[size_t(L)] + cache[size_t(L)];
  }
  if (in.tp2) {  // both cards hold every layer: their halves of it, its whole KV; layer_card: who sends its APU half
    pl.tp2 = true;
    pl.layer_card.resize(size_t(c.n_layers));
    for (int L = 0; L < c.n_layers; ++L) {
      pl.layer_card[size_t(L)] = L % 2;
      const size_t half = model::hy4_dense_layer_bytes(ck, c, L, true, true);
      for (int kc = 0; kc < 2; ++kc) {
        pl.dense[kc] += half;
        pl.cache[kc] += cache[size_t(L)];
      }
    }
    pl.dense[0] += ck.at("model.embed_tokens.weight").nbytes;
    pl.dense[1] += ck.at("model.embed_tokens.weight").nbytes;  // card 1 embeds its own copy of the step's rows
  } else {
    pl.layer_card.assign(size_t(c.n_layers), 1);
    size_t acc = 0;
    for (int L = 0; L < c.n_layers; ++L) {
      const size_t b = dense[size_t(L)] + cache[size_t(L)];
      if (acc + b / 2 > total / 2) break;
      pl.layer_card[size_t(L)] = 0;
      acc += b;
    }
    if (const char* e = std::getenv("UNHOLY_HY4_CARD1_FIRST")) {  // experiments: card 1's first layer
      const int first = std::atoi(e);
      if (first < 1 || first >= c.n_layers) throw std::runtime_error("UNHOLY_HY4_CARD1_FIRST: out of range");
      for (int L = 0; L < c.n_layers; ++L) pl.layer_card[size_t(L)] = L < first ? 0 : 1;
    }
    for (int L = 0; L < c.n_layers; ++L) {
      const int kc = pl.layer_card[size_t(L)];
      pl.dense[kc] += dense[size_t(L)];
      pl.cache[kc] += cache[size_t(L)];
    }
    pl.dense[0] += ck.at("model.embed_tokens.weight").nbytes;
  }
  pl.dense[1] += ck.at("lm_head.weight").nbytes + ck.at("model.norm.weight").nbytes;
  if (in.dfly) {  // the drafter on card 1: weights + the embedding table, scratch, hidden-state rings, head rows
    const int reqs = std::max(in.geo.max_slots, 1);
    pl.dense[1] += model::hy4_dfly_bytes(ck) + model::hy4_dfly_scratch_bytes(c, reqs) +
                   size_t(in.geo.max_slots) * model::kHy4MaxVerify * c.dim * 2 +
                   size_t(in.max_logit_rows > 0 ? in.max_logit_rows : in.max_tokens) * c.dim * 2;
  }
  const int logit_rows = in.max_logit_rows > 0 ? in.max_logit_rows : in.max_tokens;
  for (int kc = 0; kc < 2; ++kc) {
    pl.scratch[kc] = model::hy4_scratch_bytes(c, in.max_tokens, in.max_seq) +
                     size_t(in.max_tokens) * c.hc * c.dim * 2 + size_t(in.max_tokens) * 16 +
                     size_t(in.geo.max_slots) * in.geo.max_pages_per_seq * 4 +
                     (kc == 1 ? size_t(logit_rows) * (c.vocab * 4 + size_t(c.hc) * c.dim * 2) : 0) +
                     (in.tp2 ? 2 * size_t(in.max_tokens) * c.dim * 2 : 0);  // TP2: the two exchange buffers
    const size_t used = pl.dense[kc] + pl.cache[kc] + pl.scratch[kc] + in.card_margin;
    const size_t free = info(pl.card[kc]).free_bytes;
    if (used > free) throw std::runtime_error("plan: card " + std::to_string(kc) + " cannot hold its dense layers");
    pl.budget[kc] = free - used;
  }

  struct Cand {
    double share;
    int layer, expert;
  };
  const auto format = [&](bool apu) {
    return in.nvfp4 && (apu || !in.nvfp4_apu_only) ? model::Hy4ExpertFormat::Nvfp4
           : in.mxfp4                              ? model::Hy4ExpertFormat::Mxfp4
                                                   : model::Hy4ExpertFormat::Fp8;
  };
  const size_t eb = model::hy4_expert_bytes(c, format(false)), apu_eb = model::hy4_expert_bytes(c, format(true));
  if (in.expert_cache_spares > 0) {  // the cache's spare slots come out of the hot experts' room
    if (!in.nvfp4 || !in.nvfp4_apu_only) throw std::runtime_error("plan: the expert cache needs NVFP4 on the APU only");
    for (int kc = 0; kc < 2; ++kc) {
      const size_t spare = size_t(in.expert_cache_spares) * eb;
      if (spare > pl.budget[kc]) throw std::runtime_error("plan: no room for the expert cache's spare slots");
      pl.experts[kc] += spare;  // the hot experts fill the budget's rest
    }
  }
  std::vector<Cand> cands[2];
  double layers_moe = 0;
  for (int L = 0; L < c.n_layers; ++L) {
    if (c.is_dense(L)) continue;
    double sum = 0;
    for (double v : in.usage[size_t(L)]) sum += v;
    for (int e = 0; e < c.n_experts; ++e)
      cands[in.tp2 ? 0 : pl.layer_card[size_t(L)]].push_back({in.usage[size_t(L)][size_t(e)] / sum, L, e});
    layers_moe += 1.0;
  }
  pl.on_card.assign(size_t(c.n_layers), std::vector<uint8_t>(size_t(c.n_experts), 0));
  double mass_cards = 0;
  if (in.tp2) {  // one pool over all layers; each pick to the card with fewer of its layer's (even expert work)
    pl.expert_card.assign(size_t(c.n_layers), std::vector<int8_t>(size_t(c.n_experts), -1));
    std::vector<int> count[2] = {std::vector<int>(size_t(c.n_layers), 0), std::vector<int>(size_t(c.n_layers), 0)};
    std::stable_sort(cands[0].begin(), cands[0].end(), [](const Cand& a, const Cand& b) { return a.share > b.share; });
    for (const auto& cd : cands[0]) {
      const size_t L = size_t(cd.layer);
      int kc = count[0][L] <= count[1][L] ? 0 : 1;
      if (pl.experts[kc] + eb > pl.budget[kc]) kc = 1 - kc;
      if (pl.experts[kc] + eb > pl.budget[kc]) continue;
      pl.experts[kc] += eb;
      ++count[kc][L];
      pl.on_card[L][size_t(cd.expert)] = 1;
      pl.expert_card[L][size_t(cd.expert)] = int8_t(kc);
      mass_cards += cd.share;
    }
  }
  for (int kc = 0; kc < 2 && !in.tp2; ++kc) {
    std::stable_sort(cands[kc].begin(), cands[kc].end(), [](const Cand& a, const Cand& b) { return a.share > b.share; });
    for (const auto& cd : cands[kc]) {
      if (pl.experts[kc] + eb > pl.budget[kc]) continue;
      pl.experts[kc] += eb;
      pl.on_card[size_t(cd.layer)][size_t(cd.expert)] = 1;
      mass_cards += cd.share;
    }
  }
  for (int kc = 0; kc < 2; ++kc)
    for (const auto& cd : cands[kc])
      if (in.expert_cache_spares > 0 || !pl.on_card[size_t(cd.layer)][size_t(cd.expert)]) pl.apu_experts += apu_eb;
  pl.routed_on_cards = mass_cards / std::max(layers_moe, 1.0);
  pl.apu_free = info(pl.apu).free_bytes;
  const size_t cap = size_t(in.max_tokens) * c.n_active;
  size_t apu_work = 2 * (Hy4ApuExperts::work_bytes(c, cap) + Hy4ApuExperts::staging_bytes(c, cap));
  if (in.vision) {  // the vision tower: weights, a scratch for the largest image, its rows
    const auto vc = model::Hy4VisionConfig::from_hf(ck.config());
    apu_work += model::hy4_vision_weight_bytes(ck) + model::hy4_vision_scratch_bytes(vc, vc.max_patches) +
                size_t(vc.max_patches) * vc.out_dim * 2;
  }
  const size_t apu_need = pl.apu_experts + apu_work + in.apu_margin;
  if (apu_need > pl.apu_free) {
    char msg[256];
    std::snprintf(msg, sizeof msg, "plan: the APU cannot hold the cold experts (%.2f GB + %.2f GB working + %.2f GB "
                  "margin > %.2f GB free)", pl.apu_experts / 1e9, apu_work / 1e9, in.apu_margin / 1e9,
                  pl.apu_free / 1e9);
    throw std::runtime_error(msg);
  }
  if (in.snapshots > 0) {
    pl.snapshot_bytes = hy4_snapshot_bytes(c, pl, 0) + hy4_snapshot_bytes(c, pl, 1) + 4096;
    const size_t left = pl.apu_free - apu_need;
    pl.snapshots = int(std::min<size_t>(size_t(in.snapshots), left / pl.snapshot_bytes));
  }
  return pl;
}

size_t hy4_snapshot_bytes(const model::Hy4Config& c, const Plan& p, int kc) {
  size_t b = 0;
  for (int L = 0; L < c.n_layers; ++L)
    if (p.tp2 || p.layer_card[size_t(L)] == kc) b += c.is_sparse(L) ? size_t(c.idx_pool) * c.idx_dim * 2
                                                           : size_t(k::kHy4Window) * k::kHy4Row * 2;
  return (b + 4095) / 4096 * 4096;
}

// ---------------------------------------------------------------------------------------------------
// Hy4ResidentModel

struct Hy4ResidentModel::Vision {
  int dev = 0;
  hipStream_t st = nullptr;
  std::mutex mu;
  model::Hy4VisionConfig c;
  model::Hy4VisionWeights w;
  model::Hy4VisionScratch s;
  rt::DeviceBuffer out;
  ~Vision() {
    rt::DeviceGuard g(dev);
    if (st) (void)hipStreamDestroy(st);
  }
};

// ---------------------------------------------------------------------------------------------------
// The per-conversation expert cache (engine/expert_cache.hpp holds the policy)

namespace {

// One change to a layer's expert table on a card: admit (the expert's four parts at the slot's addresses, resident)
// or evict (not resident; its table entries are left, unused).
struct Hy4CacheOp {
  void** tab;          // the layer's table [4][E]: gate_up codes, gate_up scales, down codes, down scales
  uint8_t* resident;   // the layer's residency [E]
  void* part[4];
  int expert, n_experts, admit;
};

__global__ void hy4_cache_apply_kernel(const Hy4CacheOp* ops, int n) {
  for (int i = int(threadIdx.x); i < n; i += int(blockDim.x)) {
    const Hy4CacheOp o = ops[i];
    if (o.admit && o.tab)  // (no table: a TP2 union mask)
      for (int j = 0; j < 4; ++j) o.tab[size_t(j) * size_t(o.n_experts) + size_t(o.expert)] = o.part[j];
    o.resident[o.expert] = uint8_t(o.admit);
  }
}

// The release's fp8 expert, as its four slices of the layer's checkpoint tensors (model/hy4.hip's loader).
struct Hy4ExpertParts {
  size_t bytes[4];
  static Hy4ExpertParts of(const model::Hy4Config& c) {
    const size_t I = c.moe_inter, Lt = c.latent;
    return {{2 * I * Lt, (2 * I / 128) * (Lt / 128) * 2, Lt * I, (Lt / 128) * (I / 128) * 2}};
  }
  size_t slot_bytes() const {
    size_t b = 0;
    for (size_t x : bytes) b += (x + 255) / 256 * 256;
    return b;
  }
};

}  // namespace

struct Hy4ResidentModel::Cache {
  static constexpr int kMaxOps = 256;  // per card and step: admits + evictions
  struct Slot {
    void* part[4];
  };
  Hy4ExpertParts parts{};
  const model::Checkpoint* ck = nullptr;  // the release: the fp8 slices the fillers read
  int spares = 0;                         // per card
  std::vector<Slot> slots[2];       // [card]: the policy's slot ids (the load's hot experts, then the spares)
  rt::DeviceBuffer spare[2];
  std::vector<int> layer_index;     // [layer]: its index in its card's w (-1: dense)
  Hy4CacheOp* ops[2][2] = {};       // [card][flight]: pinned, mapped
  Hy4CacheOp* ops_dev[2][2] = {};
  hipStream_t copy_st[2] = {};
  std::unique_ptr<model::Uploader> up[2];
  mutable std::mutex mu;            // everything below
  std::condition_variable cv;
  std::unique_ptr<ExpertCachePolicy> policy;
  std::deque<ExpertCachePolicy::Swap> todo[2];
  std::deque<ExpertCachePolicy::Swap> ready[2];
  bool stop = false;
  uint64_t failed = 0;
  std::thread manager, filler[2];
};

void Hy4ResidentModel::start_expert_cache(const std::vector<std::vector<double>>& prior, const ExpertCacheOptions& o,
                                          int tick_ms) {
  if (!cache_) throw std::runtime_error("hy4: the expert cache needs spare slots at load");
  if (cache_->policy) throw std::runtime_error("hy4: the expert cache runs already");
  std::vector<int> layer_card(size_t(c_.n_layers), -1);
  std::vector<uint8_t> moe(size_t(c_.n_layers), 0);
  std::vector<std::vector<int>> resident_card(size_t(c_.n_layers));
  for (int L = 0; L < c_.n_layers; ++L) {
    resident_card[size_t(L)].assign(plan_.on_card[size_t(L)].size(), -1);
    if (c_.is_dense(L)) continue;
    moe[size_t(L)] = 1;
    layer_card[size_t(L)] = plan_.layer_card[size_t(L)];
    for (size_t e = 0; e < plan_.on_card[size_t(L)].size(); ++e)
      if (plan_.tp2) resident_card[size_t(L)][e] = plan_.expert_card[size_t(L)][e];
      else if (plan_.on_card[size_t(L)][e]) resident_card[size_t(L)][e] = layer_card[size_t(L)];
  }
  const std::vector<int> spare_slots{cache_->spares, cache_->spares};
  cache_->policy = std::make_unique<ExpertCachePolicy>(resident_card, moe, prior, spare_slots, c_.n_active,
                                                       /*every_card=*/plan_.tp2, o, layer_card);
  for (int kc = 0; kc < 2; ++kc)
    if (cache_->policy->total_slots(kc) != int(cache_->slots[kc].size()))
      throw std::logic_error("hy4: the expert cache's slots and the policy's differ");
  Cache& ch = *cache_;
  for (int kc = 0; kc < 2; ++kc) {  // its loaders now, not at load: each keeps two descriptors per checkpoint shard
    rt::DeviceGuard g(card_[kc].dev);
    ch.up[kc] = std::make_unique<model::Uploader>(*ch.ck, size_t(8) << 20);
  }
  for (int kc = 0; kc < 2; ++kc)
    ch.filler[kc] = std::thread([this, kc] {
      Cache& ch = *cache_;
      rt::DeviceGuard g(card_[kc].dev);
      int probe = -1;
      for (int L = 0; L < c_.n_layers; ++L)
        if (!c_.is_dense(L)) {
          probe = L;
          break;
        }
      const bool bf16_src =
          probe >= 0 &&
          ch.ck->at("model.layers." + std::to_string(probe) + ".mlp.experts.gate_up_proj").dtype == model::DType::BF16;
      rt::DeviceBuffer bfstage(card_[kc].dev, bf16_src ? 2 * (ch.parts.bytes[0] + ch.parts.bytes[2]) : 16);
      for (;;) {
        ExpertCachePolicy::Swap s;
        {
          std::unique_lock lk(ch.mu);
          ch.cv.wait(lk, [&] { return ch.stop || !ch.todo[kc].empty(); });
          if (ch.stop) return;
          s = ch.todo[kc].front();
          ch.todo[kc].pop_front();
        }
        bool ok = true;
        try {
          const std::string m = "model.layers." + std::to_string(s.layer) + ".mlp.experts.";
          const uint8_t* sp = bfstage.as<uint8_t>();
          if (bf16_src) {  // Hy4.1's BF16 release has no scale_inv; quantize the slot as the model loader does
            const size_t gu_bf = 2 * ch.parts.bytes[0], dn_bf = 2 * ch.parts.bytes[2];
            model::TensorInfo tg = ch.ck->at(m + "gate_up_proj");
            tg.offset += size_t(s.expert) * gu_bf;
            tg.nbytes = gu_bf;
            model::TensorInfo td = ch.ck->at(m + "down_proj");
            td.offset += size_t(s.expert) * dn_bf;
            td.nbytes = dn_bf;
            std::vector<model::Uploader::Item> items{{&tg, const_cast<uint8_t*>(sp)},
                                                     {&td, const_cast<uint8_t*>(sp) + gu_bf}};
            ch.up[kc]->upload_many(std::move(items), ch.copy_st[kc]);
            ch.up[kc]->sync();
            UH_CHECK(hipStreamSynchronize(ch.copy_st[kc]));
            auto& slot = ch.slots[kc][size_t(s.slot)];
            k::hy4_bf16_block_fp8(reinterpret_cast<const kernels::bf16*>(sp), static_cast<uint8_t*>(slot.part[0]),
                                  static_cast<kernels::bf16*>(slot.part[1]), int(2 * c_.moe_inter), int(c_.latent),
                                  ch.copy_st[kc]);
            k::hy4_bf16_block_fp8(reinterpret_cast<const kernels::bf16*>(sp + gu_bf),
                                  static_cast<uint8_t*>(slot.part[2]), static_cast<kernels::bf16*>(slot.part[3]),
                                  int(c_.latent), int(c_.moe_inter), ch.copy_st[kc]);
            UH_CHECK(hipStreamSynchronize(ch.copy_st[kc]));
          } else {
            const char* names[4] = {"gate_up_proj", "gate_up_proj_scale_inv", "down_proj", "down_proj_scale_inv"};
            model::TensorInfo t[4];
            std::vector<model::Uploader::Item> items;
            for (int j = 0; j < 4; ++j) {
              t[j] = ch.ck->at(m + names[j]);
              t[j].offset += size_t(s.expert) * ch.parts.bytes[j];
              t[j].nbytes = ch.parts.bytes[j];
              items.push_back({&t[j], ch.slots[kc][size_t(s.slot)].part[j]});
            }
            ch.up[kc]->upload_many(std::move(items), ch.copy_st[kc]);
            ch.up[kc]->sync();
            UH_CHECK(hipStreamSynchronize(ch.copy_st[kc]));
          }
        } catch (const std::exception& e) {
          ok = false;
          std::fprintf(stderr, "expert cache: filling layer %d expert %d failed: %s\n", s.layer, s.expert, e.what());
        }
        std::lock_guard lk(ch.mu);
        if (ok) ch.ready[kc].push_back(s);
        else {
          ch.policy->cancelled(s);
          ++ch.failed;
        }
      }
    });
  ch.manager = std::thread([this, tick_ms] {
    Cache& ch = *cache_;
    auto last_log = std::chrono::steady_clock::now();
    uint64_t logged_picks = 0, logged_cards = 0, logged_swaps = 0;
    for (;;) {
      {
        std::unique_lock lk(ch.mu);
        if (ch.cv.wait_for(lk, std::chrono::milliseconds(tick_ms), [&] { return ch.stop; })) return;
      }
      std::vector<std::vector<uint64_t>> decode, prefill;
      try {
        decode = routing_histogram(1);
        prefill = routing_histogram(2);
      } catch (const std::exception& e) {
        std::fprintf(stderr, "expert cache: reading the routing histogram failed: %s\n", e.what());
        continue;
      }
      {
        std::lock_guard lk(ch.mu);
        for (const auto& s : ch.policy->tick(decode, &prefill)) ch.todo[size_t(s.card)].push_back(s);
      }
      ch.cv.notify_all();
      const auto now = std::chrono::steady_clock::now();
      if (now - last_log >= std::chrono::seconds(60)) {
        std::lock_guard lk(ch.mu);
        const uint64_t picks = ch.policy->picks() - logged_picks, cards = ch.policy->picks_on_cards() - logged_cards,
                       swaps = ch.policy->swaps_published() - logged_swaps;
        if (picks > 0 || swaps > 0)
          std::printf("expert cache: last %.0f s %llu swaps, %.1f%% of %llu picks on the cards\n",
                      std::chrono::duration<double>(now - last_log).count(), static_cast<unsigned long long>(swaps),
                      picks ? 100.0 * double(cards) / double(picks) : 0.0, static_cast<unsigned long long>(picks));
        std::fflush(stdout);
        logged_picks = ch.policy->picks();
        logged_cards = ch.policy->picks_on_cards();
        logged_swaps = ch.policy->swaps_published();
        last_log = now;
      }
    }
  });
}

std::string Hy4ResidentModel::expert_cache_stats() const {
  if (!cache_ || !cache_->policy) return "";
  std::lock_guard lk(cache_->mu);
  const auto& p = *cache_->policy;
  char buf[256];
  std::snprintf(buf, sizeof buf, "expert cache: %.4f of %llu picks on the cards since start, %llu swaps, %llu failed\n",
                p.picks() ? double(p.picks_on_cards()) / double(p.picks()) : 0.0,
                static_cast<unsigned long long>(p.picks()), static_cast<unsigned long long>(p.swaps_published()),
                static_cast<unsigned long long>(cache_->failed));
  return buf;
}

// The filled swaps, at the start of card kc's part of step `ticket`: the candidate's table entries and residency on,
// the victim's residency off, in one kernel on the card's stream (the steps already enqueued keep the old table; the
// victim's slot is free once this step is waited).
void Hy4ResidentModel::publish_cache_swaps(int kc, uint64_t ticket) {
  Cache& ch = *cache_;
  Card& cd = card_[kc];
  Hy4CacheOp* ops = ch.ops[kc][ticket % 2];
  int n = 0;
  {
    std::lock_guard lk(ch.mu);
    while (!ch.ready[kc].empty() && n + 2 <= Cache::kMaxOps) {
      const ExpertCachePolicy::Swap s = ch.ready[kc].front();
      ch.ready[kc].pop_front();
      ch.policy->published(s, ticket);
      auto& win = cd.w[size_t(ch.layer_index[size_t(s.layer)])];
      auto& wout = cd.w[size_t(ch.layer_index[size_t(s.out_layer)])];
      Hy4CacheOp& a = ops[n++];
      a.tab = win.tab.as<void*>();
      a.resident = win.resident.as<uint8_t>();
      for (int j = 0; j < 4; ++j) a.part[j] = ch.slots[kc][size_t(s.slot)].part[j];
      a.expert = s.expert;
      a.n_experts = c_.n_experts;
      a.admit = 1;
      Hy4CacheOp& v = ops[n++];
      v = Hy4CacheOp{};
      v.tab = wout.tab.as<void*>();
      v.resident = wout.resident.as<uint8_t>();
      v.expert = s.out_expert;
      v.n_experts = c_.n_experts;
      v.admit = 0;
      ++win.n_resident;
      --wout.n_resident;
    }
  }
  if (n == 0) return;
  hy4_cache_apply_kernel<<<1, 256, 0, cd.st>>>(ch.ops_dev[kc][ticket % 2], n);
  UH_CHECK_LAUNCH();
}

// TP2: both cards' filled swaps at once, at the start of step `ticket`: on the swapping card the candidate's table and
// residency, the victim's residency; on both cards the union of experts the APU-sending card dispatches by (so the
// candidate stops going to the APU and the victim starts, at the same step as the swapping card's change).
void Hy4ResidentModel::publish_cache_swaps_tp2(uint64_t ticket) {
  Cache& ch = *cache_;
  Hy4CacheOp* ops[2] = {ch.ops[0][ticket % 2], ch.ops[1][ticket % 2]};
  int n[2] = {0, 0};
  const auto op = [&](int kc, model::Hy4LayerWeights& w, uint8_t* mask, int expert, int admit,
                      const void* const* part) {
    Hy4CacheOp& o = ops[kc][n[kc]++];
    o = Hy4CacheOp{};
    o.tab = part ? w.tab.as<void*>() : nullptr;
    o.resident = mask;
    if (part)
      for (int j = 0; j < 4; ++j) o.part[j] = const_cast<void*>(part[j]);
    o.expert = expert;
    o.n_experts = c_.n_experts;
    o.admit = admit;
  };
  {
    std::lock_guard lk(ch.mu);
    for (int kc = 0; kc < 2; ++kc)
      while (!ch.ready[kc].empty() && std::max(n[0], n[1]) + 4 <= Cache::kMaxOps) {
        const ExpertCachePolicy::Swap s = ch.ready[kc].front();
        ch.ready[kc].pop_front();
        ch.policy->published(s, ticket);
        const size_t li = size_t(ch.layer_index[size_t(s.layer)]), lo = size_t(ch.layer_index[size_t(s.out_layer)]);
        model::Hy4LayerWeights& win = card_[kc].w[li];
        model::Hy4LayerWeights& wout = card_[kc].w[lo];
        op(kc, win, win.resident.as<uint8_t>(), s.expert, 1, ch.slots[kc][size_t(s.slot)].part);
        op(kc, wout, wout.resident.as<uint8_t>(), s.out_expert, 0, nullptr);
        ++win.n_resident;
        --wout.n_resident;
        for (int j = 0; j < 2; ++j) {
          model::Hy4LayerWeights& uin = card_[j].w[li];
          model::Hy4LayerWeights& uout = card_[j].w[lo];
          op(j, uin, uin.resident_union.as<uint8_t>(), s.expert, 1, nullptr);
          op(j, uout, uout.resident_union.as<uint8_t>(), s.out_expert, 0, nullptr);
          ++uin.n_union;
          --uout.n_union;
        }
      }
  }
  for (int kc = 0; kc < 2; ++kc) {
    if (n[kc] == 0) continue;
    rt::DeviceGuard g(card_[kc].dev);
    hy4_cache_apply_kernel<<<1, 256, 0, card_[kc].st>>>(ch.ops_dev[kc][ticket % 2], n[kc]);
    UH_CHECK_LAUNCH();
  }
}

Hy4ResidentModel::Hy4ResidentModel(const model::Hy4Config& c, const model::Checkpoint& ck,
                                   const std::string& engram_dir, const Plan& plan, const model::CacheGeometry& geo,
                                   int max_tokens, int max_seq, int max_logit_rows, int snapshots, bool mxfp4,
                                   const model::Checkpoint* experts_gguf, bool dfly, bool vision,
                                   bool nvfp4_apu_only, int expert_cache_spares)
    : c_(c), plan_(plan), geo_(geo), max_tokens_(max_tokens),
      max_logit_rows_(max_logit_rows > 0 ? std::min(max_logit_rows, max_tokens) : max_tokens),
      snapshots_(snapshots) {
  if (geo.max_pages_per_seq * k::kHy4PageRows < max_seq) throw std::runtime_error("hy4: block table too narrow");
  if (nvfp4_apu_only && !experts_gguf) throw std::runtime_error("hy4: NVFP4 on the APU needs the GGUF build");
  if (expert_cache_spares > 0 && !nvfp4_apu_only)
    throw std::runtime_error("hy4: the expert cache needs NVFP4 on the APU only");
  engram_ = std::make_unique<model::Hy4Engram>(engram_dir, c);
  last2_.assign(size_t(geo.max_slots) * 2, -1);
  dfly_ = dfly;
  std::vector<uint8_t> dfly_layer(size_t(c.n_layers), 0);
  if (dfly_) {
    if (!model::hy4_has_dfly(ck)) throw std::runtime_error("hy4: the checkpoint has no DFly2 drafter");
    const auto* tl = ck.config().find("dfly_target_kv_layers");
    if (!tl) throw std::runtime_error("hy4: config has no dfly_target_kv_layers");
    for (const auto& e : tl->items()) {
      const int L = int(e.as_double());
      if (L < 0 || L >= c.n_layers || (!plan.tp2 && plan.layer_card[size_t(L)] != 1))
        throw std::runtime_error("hy4: DFly2's target layers must be on card 1");
      dfly_layer[size_t(L)] = 1;
    }
    vs0_.assign(size_t(geo.max_slots), -1);
    vids_.assign(size_t(geo.max_slots), {});
    vprev_.assign(size_t(geo.max_slots) * 2, -1);
  }
  model::Uploader up(ck);
  std::unique_ptr<model::Uploader> gup;
  if (experts_gguf) gup = std::make_unique<model::Uploader>(*experts_gguf);
  {
    auto layers = std::make_shared<Hy4ApuExperts::Layers>();
    for (auto& ch : chan_) ch = std::make_unique<Hy4ApuExperts>(c, plan.apu, size_t(max_tokens) * c.n_active, layers);
  }
  for (int kc = 0; kc < 2; ++kc) {
    Card& cd = card_[kc];
    cd.dev = plan.card[kc];
    rt::DeviceGuard g(cd.dev);
    UH_CHECK(hipStreamCreateWithFlags(&cd.st, hipStreamNonBlocking));
    cd.scratch = model::make_hy4_scratch(c, cd.dev, max_tokens, max_seq);
    cd.x = rt::DeviceBuffer(cd.dev, size_t(max_tokens) * c.hc * c.dim * 2);
    cd.ids = rt::DeviceBuffer(cd.dev, size_t(max_tokens) * 4);
    cd.pos = rt::DeviceBuffer(cd.dev, size_t(max_tokens) * 4);
    cd.pos3 = rt::DeviceBuffer(cd.dev, size_t(max_tokens) * 3 * 4);
    cd.tables = rt::DeviceBuffer(cd.dev, size_t(geo.max_slots) * geo.max_pages_per_seq * 4);
  }
  if (plan.tp2)  // the cards pull each other's partials (kernels/tp.hpp)
    for (int kc = 0; kc < 2; ++kc) {
      rt::DeviceGuard g(card_[kc].dev);
      const hipError_t e = hipDeviceEnablePeerAccess(card_[1 - kc].dev, 0);
      if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) UH_CHECK(e);
      (void)hipGetLastError();
    }
  for (int L = 0; L < c.n_layers; ++L) {
    // The layer split: the layer on its card; TP2: on both, each with its half and its own hot experts.
    for (int kc = 0; kc < 2; ++kc) {
      if (!plan.tp2 && kc != plan.layer_card[size_t(L)]) continue;
      Card& cd = card_[kc];
      rt::DeviceGuard g(cd.dev);
      std::vector<uint8_t> mine;
      if (plan.tp2) {
        mine.resize(size_t(c.n_experts));
        for (int e = 0; e < c.n_experts; ++e) mine[size_t(e)] = plan.expert_card[size_t(L)][size_t(e)] == kc;
      }
      model::Hy4LoadOptions lo;
      lo.expert_mask = plan.tp2 ? &mine : &plan.on_card[size_t(L)];
      lo.mxfp4 = mxfp4;
      if (!nvfp4_apu_only) {  // else the release's e4m3 experts on the cards
        lo.experts_gguf = experts_gguf;
        lo.experts_up = gup.get();
      }
      lo.up = &up;
      lo.tp_shard = plan.tp2 ? kc : -1;
      cd.w.push_back(model::load_hy4_layer(ck, c, L, cd.dev, cd.st, lo));
      if (plan.tp2 && !c.is_dense(L)) {  // the experts on either card: what the APU-sending card does not send
        model::Hy4LayerWeights& lw = cd.w.back();
        std::vector<uint8_t> either(size_t(c.n_experts));
        lw.n_union = 0;
        for (int e = 0; e < c.n_experts; ++e) lw.n_union += either[size_t(e)] = plan.on_card[size_t(L)][size_t(e)];
        lw.resident_union = rt::DeviceBuffer(cd.dev, either.size());
        UH_CHECK(hipMemcpy(lw.resident_union.data(), either.data(), either.size(), hipMemcpyHostToDevice));
      }
      cd.cache.push_back(model::make_hy4_cache(c, L, geo.max_slots, geo.num_pages, cd.dev, cd.st,
                                               kc == 1 && dfly_layer[size_t(L)] != 0));
    }
    if (c.is_dense(L)) continue;
    std::vector<uint8_t> cold(size_t(c.n_experts));
    bool any = false;
    for (int e = 0; e < c.n_experts; ++e)  // with the expert cache: every expert, a card's copies come and go
      any |= (cold[size_t(e)] = expert_cache_spares > 0 || !plan.on_card[size_t(L)][size_t(e)]) != 0;
    if (!any) continue;
    rt::DeviceGuard ga(plan.apu);
    model::Hy4LoadOptions la;
    la.load_dense = false;
    la.expert_mask = &cold;
    la.mxfp4 = mxfp4;
    la.experts_gguf = experts_gguf;
    la.experts_up = gup.get();
    la.up = &up;
    chan_[0]->add_layer(model::load_hy4_layer(ck, c, L, plan.apu, chan_[0]->stream(), la));
  }
  {
    rt::DeviceGuard g(card_[0].dev);
    embed_ = model::load_hy4_head(ck, c, card_[0].dev, card_[0].st, true, false);
  }
  if (plan.tp2) {  // card 1 embeds the step's rows itself; the exchanges (kernels/tp.hpp)
    {
      rt::DeviceGuard g(card_[1].dev);
      embed_tp_ = model::load_hy4_head(ck, c, card_[1].dev, card_[1].st, true, false);
    }
    UH_CHECK(hipHostMalloc(reinterpret_cast<void**>(&tp_error_), 64,
                           hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent));
    std::memset(tp_error_, 0, 64);
    const size_t vals = size_t(max_tokens) * c.dim;
    for (int kc = 0; kc < 2; ++kc) {
      rt::DeviceGuard g(card_[kc].dev);
      for (void*& p : tpc_[kc].buf) UH_CHECK(hipExtMallocWithFlags(&p, vals * 2, hipDeviceMallocFinegrained));
      UH_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&tpc_[kc].flag), 64, hipDeviceMallocFinegrained));
      UH_CHECK(hipMalloc(&tpc_[kc].done, 64));
      UH_CHECK(hipMemset(tpc_[kc].flag, 0, 64));
      UH_CHECK(hipMemset(tpc_[kc].done, 0, 64));
      UH_CHECK(hipDeviceSynchronize());
    }
    int khz = 0;
    UH_CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, card_[0].dev));
    for (int kc = 0; kc < 2; ++kc) {
      k::TpExchange& e = tp_[kc].ex;
      for (int b = 0; b < 2; ++b) {
        e.mine[b] = static_cast<uint16_t*>(tpc_[kc].buf[b]);
        e.theirs[b] = static_cast<const uint16_t*>(tpc_[1 - kc].buf[b]);
      }
      e.own_flag = tpc_[kc].flag;
      e.peer_flag = tpc_[1 - kc].flag;
      e.done = tpc_[kc].done;
      e.error = tp_error_;
      e.timeout_ticks = (unsigned long long)khz * 2000;  // 2 s
      e.capacity = vals;
    }
  }
  {
    Card& cd = card_[1];
    rt::DeviceGuard g(cd.dev);
    head_ = model::load_hy4_head(ck, c, cd.dev, cd.st, false, true);
    hrows_ = rt::DeviceBuffer(cd.dev, size_t(max_logit_rows_) * c.hc * c.dim * 2);
    logits_ = rt::DeviceBuffer(cd.dev, size_t(max_logit_rows_) * c.vocab * 4);
    rows_idx_ = rt::DeviceBuffer(cd.dev, size_t(max_logit_rows_) * 4);
    if (dfly_) {
      dw_ = model::load_hy4_dfly(ck, c, cd.dev, cd.st);
      dscr_ = model::make_hy4_dfly_scratch(c, cd.dev, geo.max_slots);
      UH_CHECK(hipStreamCreateWithFlags(&dst_, hipStreamNonBlocking));
      UH_CHECK(hipEventCreateWithFlags(&drafted_, hipEventDisableTiming));
      hidden_ = rt::DeviceBuffer(cd.dev, size_t(geo.max_slots) * model::kHy4MaxVerify * c.dim * 2);
      UH_CHECK(hipMemset(hidden_.data(), 0, hidden_.size()));
      hn_rows_ = rt::DeviceBuffer(cd.dev, size_t(max_logit_rows_) * c.dim * 2);
      dtok_ = rt::DeviceBuffer(cd.dev, size_t(c_.draft_tokens()) * geo.max_slots * 8);  // tokens, then conf
      UH_CHECK(hipHostMalloc(reinterpret_cast<void**>(&dtok_host_),
                             size_t(c_.draft_tokens()) * geo.max_slots * 8, hipHostMallocPortable));
      for (auto& hc : cd.cache)
        if (hc.dsel.data()) dtarget_.push_back(&hc);
      if (dtarget_.size() != dw_.target.size()) throw std::runtime_error("hy4: DFly2 target caches");
      // in the drafter's layer order
      std::sort(dtarget_.begin(), dtarget_.end(), [](auto* a, auto* b) { return a->layer < b->layer; });
      for (size_t i = 0; i < dtarget_.size(); ++i)
        if (dtarget_[i]->layer != dw_.target[i]) throw std::runtime_error("hy4: DFly2 target layer order");
    }
  }
  if (expert_cache_spares > 0) {  // the slots: each card's hot experts as loaded (layer, expert order), then spares
    cache_ = std::make_unique<Cache>();
    Cache& ch = *cache_;
    ch.parts = Hy4ExpertParts::of(c);
    ch.ck = &ck;
    ch.spares = expert_cache_spares;
    ch.layer_index.assign(size_t(c.n_layers), -1);
    const size_t E = size_t(c.n_experts);
    for (int kc = 0; kc < 2; ++kc) {
      Card& cd = card_[kc];
      rt::DeviceGuard g(cd.dev);
      for (size_t i = 0; i < cd.w.size(); ++i) {
        const int L = cd.w[i].layer;
        ch.layer_index[size_t(L)] = int(i);
        if (c.is_dense(L)) continue;
        std::vector<void*> tab(4 * E, nullptr);
        if (cd.w[i].tab.data())
          UH_CHECK(hipMemcpy(tab.data(), cd.w[i].tab.data(), tab.size() * sizeof(void*), hipMemcpyDeviceToHost));
        for (size_t e = 0; e < E; ++e)
          if (plan.tp2 ? plan.expert_card[size_t(L)][e] == kc : plan.on_card[size_t(L)][e] != 0) {
            if (!tab[e]) throw std::runtime_error("hy4: a hot expert without a table entry");
            ch.slots[kc].push_back({{tab[e], tab[E + e], tab[2 * E + e], tab[3 * E + e]}});
          }
        if (!cd.w[i].tab.data()) {  // no hot expert in this layer: the tables the cache will fill
          cd.w[i].tab = rt::DeviceBuffer(cd.dev, 4 * E * sizeof(void*));
          cd.w[i].resident = rt::DeviceBuffer(cd.dev, E);
          UH_CHECK(hipMemset(cd.w[i].tab.data(), 0, cd.w[i].tab.size()));
          UH_CHECK(hipMemset(cd.w[i].resident.data(), 0, E));
        }
      }
      const size_t sb = ch.parts.slot_bytes();
      ch.spare[kc] = rt::DeviceBuffer(cd.dev, size_t(expert_cache_spares) * sb);
      for (int s = 0; s < expert_cache_spares; ++s) {
        uint8_t* p = ch.spare[kc].as<uint8_t>() + size_t(s) * sb;
        Cache::Slot slot{};
        for (int j = 0; j < 4; ++j) {
          slot.part[j] = p;
          p += (ch.parts.bytes[j] + 255) / 256 * 256;
        }
        ch.slots[kc].push_back(slot);
      }
      for (int f = 0; f < 2; ++f) {
        UH_CHECK(hipHostMalloc(reinterpret_cast<void**>(&ch.ops[kc][f]), Cache::kMaxOps * sizeof(Hy4CacheOp),
                               hipHostMallocPortable | hipHostMallocMapped));
        UH_CHECK(hipHostGetDevicePointer(reinterpret_cast<void**>(&ch.ops_dev[kc][f]), ch.ops[kc][f], 0));
      }
      UH_CHECK(hipStreamCreateWithFlags(&ch.copy_st[kc], hipStreamNonBlocking));
    }
  }
  if (vision) {
    vision_ = std::make_unique<Vision>();
    Vision& v = *vision_;
    v.dev = plan.apu;
    v.c = model::Hy4VisionConfig::from_hf(ck.config());
    if (v.c.depth <= 0) throw std::runtime_error("hy4: the config has no vision tower");
    if (v.c.out_dim != c.dim) throw std::runtime_error("hy4: the vision tower's output width is not the model's");
    rt::DeviceGuard g(v.dev);
    UH_CHECK(hipStreamCreateWithFlags(&v.st, hipStreamNonBlocking));
    v.w = model::load_hy4_vision(ck, v.c, v.dev, v.st);
    v.s = model::make_hy4_vision_scratch(v.c, v.c.max_patches, v.dev);
    v.out = rt::DeviceBuffer(v.dev, size_t(v.c.max_patches) * v.c.out_dim * 2);
  }
  const auto pinned = [](auto** p, size_t bytes) {
    UH_CHECK(hipHostMalloc(reinterpret_cast<void**>(p), std::max<size_t>(bytes, 64),
                           hipHostMallocPortable | hipHostMallocMapped));
  };
  for (Flight& f : flight_) {
    pinned(&f.x_host, size_t(max_tokens) * c.hc * c.dim * 2);
    pinned(&f.logits_host, size_t(max_logit_rows_) * c.vocab * 4);
    pinned(&f.io_host, size_t(max_tokens) * 3 * 4);
    pinned(&f.pos3_host, size_t(max_tokens) * 3 * 4);
    if (vision) pinned(&f.img_host, size_t(max_tokens) * c.dim * 2);
    pinned(&f.tables_host, size_t(geo.max_slots) * geo.max_pages_per_seq * 4);
    for (int m = 0; m < engram_->memories(); ++m) {
      pinned(&f.eng_q[m], size_t(max_tokens) * 16 * 96);
      pinned(&f.eng_s[m], size_t(max_tokens) * 16 * 2);
    }
    pinned(&f.eng_mask, size_t(max_tokens));
    UH_CHECK(hipHostMalloc(reinterpret_cast<void**>(&f.eng_flag), 64,
                           hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent));
    std::memset(f.eng_flag, 0, 64);
    {
      rt::DeviceGuard g(card_[0].dev);
      UH_CHECK(hipEventCreateWithFlags(&f.handoff, hipEventDisableTiming));
      UH_CHECK(hipEventCreateWithFlags(&f.saved, hipEventDisableTiming));
    }
    rt::DeviceGuard g(card_[1].dev);
    UH_CHECK(hipEventCreateWithFlags(&f.consumed, hipEventDisableTiming));
    UH_CHECK(hipEventCreateWithFlags(&f.done, hipEventDisableTiming));
  }
  if (snapshots_ > 0) {  // at a page boundary the indexer tails hold no partial group; the rings the last 512 rows
    for (int kc = 0; kc < 2; ++kc) {
      size_t off = 0;
      for (const model::Hy4Cache& hc : card_[kc].cache) {
        const rt::DeviceBuffer& b = hc.sparse ? hc.tail : hc.ring;
        const size_t per = b.size() / size_t(geo.max_slots);
        snap_segs_[kc].push_back({static_cast<uint8_t*>(const_cast<void*>(b.data())), per, off});
        off += per;
      }
      snap_bytes_[kc] = (off + 4095) / 4096 * 4096;
      pinned(&snap_host_[kc], snap_bytes_[kc] * size_t(snapshots_));
    }
    pinned(&snap_tok_host_, size_t(snapshots_) * 4096);
  }
}

Hy4ResidentModel::~Hy4ResidentModel() {
  for (int kc = 0; kc < 2; ++kc)
    if (io_st_[kc]) {
      rt::DeviceGuard g(card_[kc].dev);
      (void)hipStreamDestroy(io_st_[kc]);
    }
  if (cache_) {  // its threads first: they read the cards' histograms and fill their slots
    {
      std::lock_guard lk(cache_->mu);
      cache_->stop = true;
    }
    cache_->cv.notify_all();
    for (auto* t : {&cache_->manager, &cache_->filler[0], &cache_->filler[1]})
      if (t->joinable()) t->join();
    for (int kc = 0; kc < 2; ++kc) {
      rt::DeviceGuard g(card_[kc].dev);
      if (cache_->copy_st[kc]) (void)hipStreamDestroy(cache_->copy_st[kc]);
      for (auto* p : cache_->ops[kc])
        if (p) (void)hipHostFree(p);
      cache_->up[kc].reset();
    }
  }
  if (dst_) {
    rt::DeviceGuard g(card_[1].dev);
    (void)hipStreamDestroy(dst_);
  }
  for (int kc = 0; kc < 2; ++kc) {  // TP2's exchange buffers
    rt::DeviceGuard g(card_[kc].dev);
    for (void* p :
         {tpc_[kc].buf[0], tpc_[kc].buf[1], static_cast<void*>(tpc_[kc].flag), static_cast<void*>(tpc_[kc].done)})
      if (p) (void)hipFree(p);
  }
  if (tp_error_) (void)hipHostFree(tp_error_);
  if (drafted_) (void)hipEventDestroy(drafted_);
  if (dtok_host_) (void)hipHostFree(dtok_host_);
  for (uint8_t* p : snap_host_)
    if (p) (void)hipHostFree(p);
  if (snap_tok_host_) (void)hipHostFree(snap_tok_host_);
  for (auto& cd : card_)
    if (cd.st) {
      rt::DeviceGuard g(cd.dev);
      (void)hipStreamDestroy(cd.st);
    }
  for (Flight& f : flight_) {
    for (void* p : {static_cast<void*>(f.x_host), static_cast<void*>(f.logits_host), static_cast<void*>(f.io_host),
                    static_cast<void*>(f.tables_host), static_cast<void*>(f.eng_mask), static_cast<void*>(f.pos3_host),
                    static_cast<void*>(f.eng_flag),
                    static_cast<void*>(f.img_host)})
      if (p) (void)hipHostFree(p);
    for (int m = 0; m < 4; ++m) {
      if (f.eng_q[m]) (void)hipHostFree(f.eng_q[m]);
      if (f.eng_s[m]) (void)hipHostFree(f.eng_s[m]);
    }
    for (hipEvent_t e : {f.handoff, f.saved, f.consumed, f.done})
      if (e) (void)hipEventDestroy(e);
  }
}

size_t Hy4ResidentModel::page_bytes() const {
  const size_t rows = size_t(k::kHy4PageRows) * k::kHy4Row * 2, pooled = size_t(k::kHy4PageRows) / c_.idx_pool * c_.idx_dim * 2;
  size_t n = 0;
  for (int L = 0; L < c_.n_layers; ++L)
    if (c_.is_sparse(L)) n += rows + pooled;
  return n;
}

// Full cache pages no step writes, or pages no step reads yet (step.hpp): copies beside the steps.
void Hy4ResidentModel::copy_pages(bool to_host, const std::vector<int32_t>& pages, const std::vector<uint8_t*>& host) {
  const size_t rows = size_t(k::kHy4PageRows) * k::kHy4Row * 2, pooled = size_t(k::kHy4PageRows) / c_.idx_pool * c_.idx_dim * 2;
  for (int kc = 0; kc < 2; ++kc)
    if (!io_st_[kc]) {
      rt::DeviceGuard g(card_[kc].dev);
      UH_CHECK(hipStreamCreateWithFlags(&io_st_[kc], hipStreamNonBlocking));
    }
  for (size_t i = 0; i < pages.size(); ++i) {
    if (pages[i] < 0 || pages[i] >= geo_.num_pages) throw std::runtime_error("hy4: copy of a bad page");
    const size_t p = size_t(pages[i]);
    uint8_t* h = host[i];
    for (int L = 0; L < c_.n_layers; ++L) {
      if (!c_.is_sparse(L)) continue;
      bool done = false;
      for (int kc = 0; kc < 2 && !(to_host && done); ++kc)
        for (const model::Hy4Cache& ca : card_[kc].cache) {
          if (ca.layer != L) continue;
          rt::DeviceGuard g(card_[kc].dev);
          uint8_t* r = ca.rows.as<uint8_t>() + p * rows;
          uint8_t* q = ca.pooled.as<uint8_t>() + p * pooled;
          UH_CHECK(hipMemcpyAsync(to_host ? h : r, to_host ? r : h, rows, hipMemcpyDefault, io_st_[kc]));
          UH_CHECK(hipMemcpyAsync(to_host ? h + rows : q, to_host ? q : h + rows, pooled, hipMemcpyDefault, io_st_[kc]));
          done = true;
        }
      if (!done) throw std::runtime_error("hy4: no card holds sparse layer " + std::to_string(L));
      h += rows + pooled;
    }
  }
  for (int kc = 0; kc < 2; ++kc) {
    rt::DeviceGuard g(card_[kc].dev);
    UH_CHECK(hipStreamSynchronize(io_st_[kc]));
  }
}

void Hy4ResidentModel::snapshot_host(int id, std::vector<std::pair<uint8_t*, size_t>>& segs) const {
  for (int kc = 0; kc < 2; ++kc)
    if (snap_bytes_[kc] > 0) segs.emplace_back(snap_host_[kc] + size_t(id) * snap_bytes_[kc], snap_bytes_[kc]);
  if (snap_tok_host_) segs.emplace_back(snap_tok_host_ + size_t(id) * 4096, size_t(4096));
}

std::vector<std::vector<uint64_t>> Hy4ResidentModel::routing_histogram(int part) const {
  std::vector<std::vector<uint64_t>> h(size_t(c_.n_layers), std::vector<uint64_t>(size_t(c_.n_experts), 0));
  std::vector<uint32_t> buf(size_t(c_.n_layers) * c_.n_experts);
  for (const auto& cd : card_) {
    if (plan_.tp2 && &cd != &card_[0]) continue;  // TP2: both cards count every pick; card 0's counts suffice
    rt::DeviceGuard g(cd.dev);
    for (int b : {model::kBufRouteHist, model::kBufRouteHistDecode}) {
      if ((part == 1 && b != model::kBufRouteHistDecode) || (part == 2 && b != model::kBufRouteHist)) continue;
      UH_CHECK(hipMemcpy(buf.data(), cd.scratch.get(b), buf.size() * 4, hipMemcpyDeviceToHost));
      for (size_t L = 0; L < h.size(); ++L)
        for (size_t e = 0; e < h[L].size(); ++e) h[L][e] += buf[L * c_.n_experts + e];
    }
  }
  return h;
}

std::string Hy4ResidentModel::routing_share() const {
  const auto h = routing_histogram();
  uint64_t card = 0, all = 0;
  std::string lines;
  char buf[64];
  for (int L = 0; L < c_.n_layers; ++L) {
    if (c_.is_dense(L)) continue;
    uint64_t lc = 0, la = 0;
    for (int e = 0; e < c_.n_experts; ++e) {
      la += h[size_t(L)][size_t(e)];
      if (plan_.on_card[size_t(L)][size_t(e)]) lc += h[size_t(L)][size_t(e)];
    }
    std::snprintf(buf, sizeof buf, "L%d %.4f\n", L, la ? double(lc) / double(la) : 0.0);
    lines += buf;
    card += lc;
    all += la;
  }
  std::snprintf(buf, sizeof buf, "total %.4f (%llu pairs)\n", all ? double(card) / double(all) : 0.0,
                static_cast<unsigned long long>(all));
  return expert_cache_stats() + buf + lines;
}

void Hy4ResidentModel::reset_routing_histogram() {
  for (auto& cd : card_) {
    rt::DeviceGuard g(cd.dev);
    for (int b : {model::kBufRouteHist, model::kBufRouteHistDecode})
      UH_CHECK(hipMemset(cd.scratch.get(b), 0, cd.scratch.bufs[size_t(b)].size()));
  }
}

void Hy4ResidentModel::set_block_tables(const std::vector<int32_t>& tables) {
  if (tables.size() != size_t(geo_.max_slots) * geo_.max_pages_per_seq)
    throw std::runtime_error("set_block_tables: wrong size");
  tables_ = tables;
  tables_dirty_ = true;
}

void Hy4ResidentModel::state_copies(int kc, const std::vector<StateOp>& ops, bool save) {
  Card& cd = card_[kc];
  for (const StateOp& op : ops) {
    uint8_t* snap = snap_host_[kc] + size_t(op.snapshot) * snap_bytes_[kc];
    for (const SnapSeg& s : snap_segs_[kc]) {
      uint8_t* slot = s.dev + size_t(op.slot) * s.bytes;
      if (save) k::copy_kernel(snap + s.off, slot, s.bytes, cd.st);
      else k::copy_kernel(slot, snap + s.off, s.bytes, cd.st);
    }
  }
}

// UNHOLY_HY4_HOST_TIMING=1: the host's time per step on stderr every 100 steps (submit before the first kernel, the
// enqueueing, the wait for the logits, their copy; and the gap from wait's return to the next submit).
namespace {
struct HostTiming {
  bool on = std::getenv("UNHOLY_HY4_HOST_TIMING") != nullptr;
  using clock = std::chrono::steady_clock;
  clock::time_point last_wait_end;
  double pre = 0, enq = 0, sync = 0, copy = 0, between = 0;
  int n = 0;
  static double ms(clock::time_point a, clock::time_point b) { return std::chrono::duration<double>(b - a).count() * 1e3; }
  void report() {
    if (++n < 100) return;
    std::fprintf(stderr, "hy4 host per step (%d steps): submit before kernels %.3f ms, enqueue %.3f, wait %.3f, "
                 "logits copy %.3f, wait -> next submit %.3f\n", n, pre / n, enq / n, sync / n, copy / n, between / n);
    pre = enq = sync = copy = between = 0;
    n = 0;
  }
};
HostTiming g_host_timing;
}  // namespace

uint64_t Hy4ResidentModel::submit(const StepInput& in) {
  HostTiming& ht = g_host_timing;
  const auto t_submit = HostTiming::clock::now();
  if (ht.on && ht.last_wait_end.time_since_epoch().count() != 0) ht.between += HostTiming::ms(ht.last_wait_end, t_submit);
  const int T = int(in.ids.size()), R = int(in.logit_rows.size()), D = c_.dim;
  if (T == 0 || T > max_tokens_) throw std::runtime_error("step: bad token count");
  if (R > max_logit_rows_) throw std::runtime_error("step: too many logit rows");
  if (!in.image_spans.empty()) throw std::runtime_error("step: Hy4 image tokens are causal (no spans)");
  if (!in.image_rows.empty() && !vision_) throw std::runtime_error("step: image rows without a vision tower");
  if (!in.backup.empty() && !dfly_) throw std::runtime_error("step: verify chunks without a drafter");
  for (const auto* ops : {&in.restore, &in.save})
    for (const StateOp& op : *ops)
      if (op.snapshot < 0 || op.snapshot >= snapshots_ || op.slot < 0 || op.slot >= geo_.max_slots)
        throw std::runtime_error("step: bad state op");
  const uint64_t ticket = next_ticket_;
  Flight& f = flight_[ticket % 2];
  if (f.busy) throw std::runtime_error("step: too many steps in flight");
  const size_t row = size_t(c_.hc) * D;

  // Engram inputs: each row's n-gram (the slot's last two tokens before its chunk), looked up into this flight's rows.
  for (const StateOp& op : in.restore)
    std::memcpy(&last2_[size_t(op.slot) * 2], snap_tok_host_ + size_t(op.snapshot) * 4096, 8);
  std::vector<int32_t> ngram(size_t(T) * 3);
  const auto is_verify = [&](const Chunk& ch) {
    for (const RingBackup& bk : in.backup)
      if (bk.slot == ch.slot && bk.s0 == ch.s0) return true;
    return false;
  };
  for (const Chunk& ch : in.chunks) {
    if (ch.s0 == 0) last2_[size_t(ch.slot) * 2] = last2_[size_t(ch.slot) * 2 + 1] = -1;
    if (dfly_ && is_verify(ch)) {  // for rolling the Engram history back past rejected drafts
      vs0_[size_t(ch.slot)] = ch.s0;
      vids_[size_t(ch.slot)].assign(in.ids.begin() + ch.t0, in.ids.begin() + ch.t0 + ch.n);
      vprev_[size_t(ch.slot) * 2] = last2_[size_t(ch.slot) * 2];
      vprev_[size_t(ch.slot) * 2 + 1] = last2_[size_t(ch.slot) * 2 + 1];
    }
    int32_t p1 = last2_[size_t(ch.slot) * 2], p2 = last2_[size_t(ch.slot) * 2 + 1];  // tokens at s0 - 1, s0 - 2
    for (int i = 0; i < ch.n; ++i) {
      const int t = ch.t0 + i;
      const int32_t id = in.ids[size_t(t)];
      ngram[size_t(t) * 3] = id;
      ngram[size_t(t) * 3 + 1] = p1 >= 0 ? p1 : c_.engram_pad;
      ngram[size_t(t) * 3 + 2] = p2 >= 0 ? p2 : c_.engram_pad;
      f.eng_mask[t] = id != c_.image_token && id != c_.video_token && id != c_.engram_pad;
      p2 = p1;
      p1 = id;
    }
    last2_[size_t(ch.slot) * 2] = p1;
    last2_[size_t(ch.slot) * 2 + 1] = p2;
  }
  for (const StateOp& op : in.save)
    std::memcpy(snap_tok_host_ + size_t(op.snapshot) * 4096, &last2_[size_t(op.slot) * 2], 8);
  // The Engram reads run while the cards start: each Engram layer waits for its memory's flag.
  uint32_t* flags[4] = {f.eng_flag, f.eng_flag + 1, f.eng_flag + 2, f.eng_flag + 3};
  engram_->lookup_async(ngram.data(), f.eng_mask, T, f.eng_q, f.eng_s, flags, uint32_t(ticket));
  engram_->rethrow_pending();  // a failed read of the step before (its rows were zeros)

  // Image rows into this flight's pinned buffer, in order.
  {
    size_t off = 0;
    for (const ImageRows& im : in.image_rows) {
      if (im.t0 < 0 || im.n <= 0 || im.t0 + im.n > T || off + size_t(im.n) > size_t(T))
        throw std::runtime_error("step: image rows outside the batch");
      std::memcpy(f.img_host + off * D, im.rows, size_t(im.n) * D * 2);
      off += size_t(im.n);
    }
  }
  // M-RoPE: when a chunk's sequence has images, every row's three planes (text rows: their slot, shifted past images)
  bool mrope = false;
  for (const Chunk& ch : in.chunks) mrope |= ch.mrope != nullptr;
  if (mrope)
    for (const Chunk& ch : in.chunks)
      for (int i = 0; i < ch.n; ++i) mrope_position(ch.mrope, ch.s0 + i, f.pos3_host + size_t(ch.t0 + i) * 3);
  std::memcpy(f.io_host, in.ids.data(), size_t(T) * 4);
  std::memcpy(f.io_host + max_tokens_, in.pos.data(), size_t(T) * 4);
  std::memcpy(f.io_host + 2 * max_tokens_, in.logit_rows.data(), size_t(R) * 4);
  const bool tables = tables_dirty_;
  if (tables) std::memcpy(f.tables_host, tables_.data(), tables_.size() * 4);
  tables_dirty_ = false;
  model::Hy4Batch b;
  for (const Chunk& ch : in.chunks) {
    b.chunks.push_back({ch.slot, ch.s0, ch.n, ch.t0, is_verify(ch)});
    if (mrope) mrope_position(ch.mrope, ch.s0 / c_.idx_pool * c_.idx_pool, b.chunks.back().g0);
  }
  b.T = T;
  b.max_pages = geo_.max_pages_per_seq;
  b.pos_host = in.pos.data();
  for (int m = 0; m < engram_->memories(); ++m) {
    b.eng_q[m] = f.eng_q[m];
    b.eng_s[m] = f.eng_s[m];
  }
  b.eng_mask = f.eng_mask;
  for (int m = 0; m < engram_->memories(); ++m) b.eng_flag[m] = f.eng_flag + m;
  b.eng_ticket = uint32_t(ticket);
  const auto t_enqueue = HostTiming::clock::now();
  if (ht.on) ht.pre += HostTiming::ms(t_submit, t_enqueue);
  if (plan_.tp2) submit_tp2(in, f, b, mrope, tables, ticket);
  for (int kc = 0; kc < 2 && !plan_.tp2; ++kc) {
    Card& cd = card_[kc];
    rt::DeviceGuard g(cd.dev);
    if (cache_ && cache_->policy) publish_cache_swaps(kc, ticket);  // ahead of this step's kernels on the card
    if (kc == 0) k::copy_kernel(cd.ids.data(), f.io_host, size_t(T) * 4, cd.st);
    k::copy_kernel(cd.pos.data(), f.io_host + max_tokens_, size_t(T) * 4, cd.st);
    if (mrope) k::copy_kernel(cd.pos3.data(), f.pos3_host, size_t(T) * 3 * 4, cd.st);
    if (tables) k::copy_kernel(cd.tables.data(), f.tables_host, tables_.size() * 4, cd.st);
    b.pos = cd.pos.as<int32_t>();
    b.pos3 = mrope ? cd.pos3.as<int32_t>() : nullptr;
    b.tables = cd.tables.as<int32_t>();
    if (kc == 0) {
      model::hy4_embed(c_, embed_, cd.ids.as<int32_t>(), cd.x.as<uint16_t>(), T, cd.st);
      size_t off = 0;  // image rows over their pad tokens' embeddings (every iHC stream), from the pinned buffer
      for (const ImageRows& im : in.image_rows) {
        k::put_rows_hc(f.img_host + off * D, im.n, cd.x.as<uint16_t>(), im.t0, D, c_.hc, cd.st);
        off += size_t(im.n);
      }
    } else {
      if (dfly_) UH_CHECK(hipStreamWaitEvent(cd.st, drafted_, 0));  // the last draft()'s restores and reads
      UH_CHECK(hipStreamWaitEvent(cd.st, f.handoff, 0));
      k::copy_kernel(cd.x.data(), f.x_host, size_t(T) * row * 2, cd.st);
      UH_CHECK(hipEventRecord(f.consumed, cd.st));
    }
    state_copies(kc, in.restore, false);
    // Each layer's last stream add goes into the next one's first kernel (not across the cards, nor into an Engram
    // layer, which reads the streams first).
    bool deferred = false;
    for (size_t i = 0; i < cd.w.size(); ++i) {
      const bool defer = i + 1 < cd.w.size() && cd.w[i + 1].engram < 0;
      model::hy4_layer_forward(c_, cd.w[i], cd.cache[i], cd.scratch, cd.x.as<uint16_t>(), b, cd.st, chan_[kc].get(),
                               deferred ? &cd.w[i - 1] : nullptr, defer);
      deferred = defer;
    }
    if (kc == 0) {
      UH_CHECK(hipStreamWaitEvent(cd.st, f.consumed, 0));
      k::copy_kernel(f.x_host, cd.x.data(), size_t(T) * row * 2, cd.st);
      UH_CHECK(hipEventRecord(f.handoff, cd.st));
      state_copies(0, in.save, true);
      f.saved_wait = in.sync_saves && !in.save.empty();
      if (f.saved_wait) UH_CHECK(hipEventRecord(f.saved, cd.st));
    }
  }
  Card& cd = card_[1];
  rt::DeviceGuard g(cd.dev);
  state_copies(1, in.save, true);
  if (R > 0) {
    k::copy_kernel(rows_idx_.data(), f.io_host + 2 * max_tokens_, size_t(R) * 4, cd.st);
    k::gather_rows(cd.x.as<uint16_t>(), rows_idx_.as<int32_t>(), hrows_.as<uint16_t>(), R, int(row), cd.st);
    model::hy4_head_forward(c_, head_, cd.scratch, hrows_.as<uint16_t>(), R, logits_.as<float>(), cd.st,
                            dfly_ ? hn_rows_.as<uint16_t>() : nullptr);
    if (dfly_)  // each logit row's final hidden state into its slot's ring (row pos % 6): DFly2's input
      for (int i = 0; i < R; ++i) {
        const int t = in.logit_rows[size_t(i)];
        for (const Chunk& ch : in.chunks)
          if (t >= ch.t0 && t < ch.t0 + ch.n) {
            const int pos = ch.s0 + t - ch.t0;
            UH_CHECK(hipMemcpyAsync(hidden_.as<uint16_t>() + (size_t(ch.slot) * model::kHy4MaxVerify +
                                                              pos % model::kHy4MaxVerify) * D,
                                    hn_rows_.as<uint16_t>() + size_t(i) * D, size_t(D) * 2, hipMemcpyDeviceToDevice,
                                    cd.st));
            break;
          }
      }
    k::copy_kernel(f.logits_host, logits_.data(), size_t(R) * c_.vocab * 4, cd.st);
  }
  UH_CHECK(hipEventRecord(f.done, cd.st));
  f.busy = true;
  f.ticket = ticket;
  f.rows = R;
  f.tokens = T;
  if (ht.on) ht.enq += HostTiming::ms(t_enqueue, HostTiming::clock::now());
  return next_ticket_++;
}

// TP2: both cards run every layer, the host enqueueing them layer by layer in turn (so neither card waits long at an
// exchange for the other's kernels to be queued); each card embeds the step itself and restores its own copy of the
// slots' state; card 0 saves its snapshots after its last layer (card 1 then goes on to the head in submit()).
void Hy4ResidentModel::submit_tp2(const StepInput& in, Flight& f, const model::Hy4Batch& base, bool mrope,
                                  bool tables, uint64_t ticket) {
  const int T = int(in.ids.size()), D = c_.dim;
  model::Hy4Batch b[2] = {base, base};
  if (cache_ && cache_->policy) publish_cache_swaps_tp2(ticket);  // ahead of this step's kernels on both cards
  for (int kc = 0; kc < 2; ++kc) {
    Card& cd = card_[kc];
    rt::DeviceGuard g(cd.dev);
    k::copy_kernel(cd.ids.data(), f.io_host, size_t(T) * 4, cd.st);
    k::copy_kernel(cd.pos.data(), f.io_host + max_tokens_, size_t(T) * 4, cd.st);
    if (mrope) k::copy_kernel(cd.pos3.data(), f.pos3_host, size_t(T) * 3 * 4, cd.st);
    if (tables) k::copy_kernel(cd.tables.data(), f.tables_host, tables_.size() * 4, cd.st);
    b[kc].pos = cd.pos.as<int32_t>();
    b[kc].pos3 = mrope ? cd.pos3.as<int32_t>() : nullptr;
    b[kc].tables = cd.tables.as<int32_t>();
    model::hy4_embed(c_, kc == 0 ? embed_ : embed_tp_, cd.ids.as<int32_t>(), cd.x.as<uint16_t>(), T, cd.st);
    size_t off = 0;  // image rows over their pad tokens' embeddings (every iHC stream), from the pinned buffer
    for (const ImageRows& im : in.image_rows) {
      k::put_rows_hc(f.img_host + off * D, im.n, cd.x.as<uint16_t>(), im.t0, D, c_.hc, cd.st);
      off += size_t(im.n);
    }
    if (kc == 1 && dfly_) UH_CHECK(hipStreamWaitEvent(cd.st, drafted_, 0));  // the last draft()'s restores and reads
    state_copies(kc, in.restore, false);
  }
  const size_t n = card_[0].w.size();
  bool deferred = false;
  for (size_t i = 0; i < n; ++i) {
    const bool defer = i + 1 < n && card_[0].w[i + 1].engram < 0;
    const int sender = plan_.layer_card[size_t(card_[0].w[i].layer)];  // sends the experts on neither card
    for (int kc = 0; kc < 2; ++kc) {
      Card& cd = card_[kc];
      rt::DeviceGuard g(cd.dev);
      model::hy4_layer_forward(c_, cd.w[i], cd.cache[i], cd.scratch, cd.x.as<uint16_t>(), b[kc], cd.st,
                               kc == sender ? chan_[kc].get() : nullptr, deferred ? &cd.w[i - 1] : nullptr, defer,
                               &tp_[kc]);
    }
    deferred = defer;
  }
  Card& c0 = card_[0];
  rt::DeviceGuard g(c0.dev);
  state_copies(0, in.save, true);
  f.saved_wait = in.sync_saves && !in.save.empty();
  if (f.saved_wait) UH_CHECK(hipEventRecord(f.saved, c0.st));
}

// Restores first (card 0's caches on its stream, ahead of its next step; card 1's on the draft stream, which card 1's
// next step waits for; the Engram history on the host), then the drafts on the draft stream.
void Hy4ResidentModel::draft(const std::vector<RingRestore>& restore, const std::vector<DraftReq>& reqs,
                             std::vector<int32_t>& tokens, std::vector<float>& conf) {
  tokens.clear();
  conf.clear();
  if (!dfly_) throw std::runtime_error("draft: no DFly2 drafter loaded");
  for (const RingRestore& r : restore) {
    if (r.slot < 0 || r.slot >= geo_.max_slots || r.from <= r.s0 || r.to <= r.from ||
        r.to - r.s0 > model::kHy4MaxVerify)
      throw std::runtime_error("draft: bad restore");
    {
      Card& c0 = card_[0];
      rt::DeviceGuard g(c0.dev);
      for (auto& cache : c0.cache) model::hy4_restore_slot(cache, r.slot, r.s0, r.from, r.to, c0.st);
    }
    {
      rt::DeviceGuard g(card_[1].dev);
      for (auto& cache : card_[1].cache) model::hy4_restore_slot(cache, r.slot, r.s0, r.from, r.to, dst_);
    }
    const auto& ids = vids_[size_t(r.slot)];
    if (vs0_[size_t(r.slot)] != r.s0 || int(ids.size()) < r.from - r.s0)
      throw std::runtime_error("draft: restore without its verify chunk");
    const auto tok_at = [&](int p) {
      return p >= r.s0 ? ids[size_t(p - r.s0)] : vprev_[size_t(r.slot) * 2 + (r.s0 - 1 - p)];
    };
    last2_[size_t(r.slot) * 2] = tok_at(r.from - 1);
    last2_[size_t(r.slot) * 2 + 1] = r.from - 2 >= 0 ? tok_at(r.from - 2) : -1;
  }
  Card& cd = card_[1];
  rt::DeviceGuard g(cd.dev);
  const int R = int(reqs.size());
  if (R > 0) {
    std::vector<model::Hy4DflyReq> dr;
    for (const DraftReq& q : reqs) {
      if (q.token < 0 || q.token >= c_.vocab) throw std::runtime_error("draft: token id outside the vocabulary");
      int32_t rp[3];
      mrope_position(q.mrope, q.start + 1, rp);  // text after any images: the three planes are equal
      dr.push_back({q.slot, q.start + 1, q.token, rp[0]});
    }
    model::hy4_dfly_draft(c_, dw_, head_, dtarget_, cd.tables.as<int32_t>(), geo_.max_pages_per_seq,
                          hidden_.as<uint16_t>(), dscr_, dr, dtok_.as<int32_t>(), dst_,
                          reinterpret_cast<float*>(dtok_.as<int32_t>() + size_t(c_.draft_tokens()) * R));
    UH_CHECK(hipMemcpyAsync(dtok_host_, dtok_.data(), size_t(c_.draft_tokens()) * R * 8, hipMemcpyDeviceToHost,
                            dst_));
  }
  UH_CHECK(hipEventRecord(drafted_, dst_));
  UH_CHECK(hipStreamSynchronize(dst_));
  // Confidence: the running product of the drafter's probabilities (DFly2's softmax probability, or DFly2.1's
  // confidence head), so the engine's threshold is a cumulative one. UNHOLY_HY4_DFLY_CONF=each: each draft's own.
  static const bool product = [] {
    const char* e = std::getenv("UNHOLY_HY4_DFLY_CONF");
    return !(e && std::string(e) == "each");
  }();
  tokens.resize(size_t(R) * c_.draft_tokens());
  conf.resize(tokens.size());
  const float* cf = reinterpret_cast<const float*>(dtok_host_ + size_t(c_.draft_tokens()) * R);
  for (int r = 0; r < R; ++r) {
    float run = 1.0f;
    for (int t = 0; t < c_.draft_tokens(); ++t) {
      tokens[size_t(r) * c_.draft_tokens() + t] = dtok_host_[size_t(t) * R + r];
      run = product ? run * cf[size_t(t) * R + r] : cf[size_t(t) * R + r];
      conf[size_t(r) * c_.draft_tokens() + t] = run;
    }
  }
}

void Hy4ResidentModel::encode_image(const vision::Hy4Patches& p, std::vector<uint16_t>& rows) {
  if (!vision_) throw std::runtime_error("no vision tower loaded");
  Vision& v = *vision_;
  const int n = (p.grid_h / v.c.merge) * (p.grid_w / v.c.merge + 1);
  if (p.grid_h * p.grid_w > v.c.max_patches) throw std::runtime_error("image of more patches than the vision tower takes");
  std::lock_guard lk(v.mu);
  rt::DeviceGuard g(v.dev);
  model::hy4_vision_encode(v.c, v.w, v.s, p.grid_h, p.grid_w, p.data, v.out.as<uint16_t>(), v.st);
  rows.resize(size_t(n) * v.c.out_dim);
  UH_CHECK(hipMemcpyAsync(rows.data(), v.out.data(), rows.size() * 2, hipMemcpyDeviceToHost, v.st));
  UH_CHECK(hipStreamSynchronize(v.st));
}

void Hy4ResidentModel::wait(uint64_t ticket, std::vector<float>& out) {
  Flight& f = flight_[ticket % 2];
  if (!f.busy || f.ticket != ticket) throw std::runtime_error("step: wait for an unknown ticket");
  HostTiming& ht = g_host_timing;
  const auto t0 = HostTiming::clock::now();
  {
    rt::DeviceGuard g(card_[1].dev);
    UH_CHECK(hipEventSynchronize(f.done));
  }
  if (f.saved_wait) {
    rt::DeviceGuard g(card_[0].dev);
    UH_CHECK(hipEventSynchronize(f.saved));
    f.saved_wait = false;
  }
  if (cache_ && cache_->policy) {  // the slots this step's swaps evicted are free
    std::lock_guard lk(cache_->mu);
    cache_->policy->waited(ticket);
  }
  // UNHOLY_HY4_TP2_CHECK=1: the two cards' streams after the step must be the same bits (every replicated kernel is
  // deterministic and the all-reduce gives both the same sums); a difference is printed once per step.
  static const bool tp2_check = std::getenv("UNHOLY_HY4_TP2_CHECK") != nullptr;
  if (plan_.tp2 && tp2_check) {
    const size_t n = size_t(f.tokens) * c_.hc * c_.dim;
    std::vector<uint16_t> x[2];
    for (int kc = 0; kc < 2; ++kc) {
      rt::DeviceGuard g(card_[kc].dev);
      UH_CHECK(hipStreamSynchronize(card_[kc].st));
      x[kc].resize(n);
      UH_CHECK(hipMemcpy(x[kc].data(), card_[kc].x.data(), n * 2, hipMemcpyDeviceToHost));
    }
    size_t diff = 0;
    for (size_t i = 0; i < n; ++i) diff += x[0][i] != x[1][i];
    if (diff) std::fprintf(stderr, "hy4 TP2 check: step %llu, %zu of %zu stream values differ between the cards\n",
                           static_cast<unsigned long long>(ticket), diff, n);
  }
  if (tp_error_ && __atomic_load_n(tp_error_, __ATOMIC_ACQUIRE)) {  // an exchange waited past its timeout
    *tp_error_ = 0;
    throw std::runtime_error("hy4 TP2: a card waited 2 s for the other at an exchange; this step's outputs are wrong");
  }
  const auto t1 = HostTiming::clock::now();
  out.resize(size_t(f.rows) * c_.vocab);
  std::memcpy(out.data(), f.logits_host, out.size() * 4);
  f.busy = false;
  if (ht.on) {
    ht.last_wait_end = HostTiming::clock::now();
    ht.sync += HostTiming::ms(t0, t1);
    ht.copy += HostTiming::ms(t1, ht.last_wait_end);
    ht.report();
  }
}

}  // namespace unholy::engine
