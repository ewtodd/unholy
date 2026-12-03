#include "engine/expert_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace unholy::engine {

ExpertCachePolicy::ExpertCachePolicy(const std::vector<std::vector<int>>& resident_card,
                                     const std::vector<uint8_t>& moe, const std::vector<std::vector<double>>& prior,
                                     const std::vector<int>& spare_slots, int top_k, bool every_card,
                                     ExpertCacheOptions o, const std::vector<int>& layer_card)
    : o_(o), top_k_(top_k), n_layers_(int(resident_card.size())), every_card_(every_card), moe_(moe) {
  if (moe.size() != resident_card.size() || prior.size() != resident_card.size() || resident_card.empty() ||
      (!layer_card.empty() && layer_card.size() != resident_card.size()))
    throw std::invalid_argument("expert cache: per-layer tables of different lengths");
  n_experts_ = int(resident_card[0].size());
  if (top_k_ <= 0 || n_experts_ <= 0) throw std::invalid_argument("expert cache: no experts");
  const int cards = int(spare_slots.size());
  state_.assign(size_t(n_layers_), std::vector<uint8_t>(size_t(n_experts_), 0));
  slot_.assign(size_t(n_layers_), std::vector<int>(size_t(n_experts_), -1));
  card_.assign(size_t(n_layers_), std::vector<int>(size_t(n_experts_), -1));
  prior_.assign(size_t(n_layers_), std::vector<double>(size_t(n_experts_), 0.0));
  recent_.assign(size_t(n_layers_), std::vector<double>(size_t(n_experts_), 0.0));
  slots_.assign(size_t(cards), 0);
  free_.assign(size_t(cards), {});
  layer_card_.assign(size_t(n_layers_), -1);
  for (int L = 0; L < n_layers_; ++L) {
    if (resident_card[size_t(L)].size() != size_t(n_experts_) || prior[size_t(L)].size() != size_t(n_experts_))
      throw std::invalid_argument("expert cache: a layer with a different expert count");
    int owner = layer_card.empty() ? -1 : layer_card[size_t(L)];
    if (owner >= cards) throw std::invalid_argument("expert cache: layer on an unknown card");
    for (int e = 0; e < n_experts_; ++e) {
      const int k = resident_card[size_t(L)][size_t(e)];
      if (k < -1 || k >= cards) throw std::invalid_argument("expert cache: resident on an unknown card");
      if (k < 0) continue;
      if (!moe_[size_t(L)]) throw std::invalid_argument("expert cache: a dense layer with residents");
      if (!every_card_) {
        if (owner < 0) owner = k;
        if (owner != k) throw std::invalid_argument("expert cache: a layer with residents on two cards");
      }
    }
    if (!moe_[size_t(L)]) continue;
    if (!every_card_) {
      if (owner < 0) throw std::invalid_argument("expert cache: a layer on no card");
      layer_card_[size_t(L)] = owner;
    }
    double sum = 0;
    for (double v : prior[size_t(L)]) sum += std::max(v, 0.0);
    for (int e = 0; e < n_experts_; ++e) {
      prior_[size_t(L)][size_t(e)] = sum > 0 ? std::max(prior[size_t(L)][size_t(e)], 0.0) / sum : 1.0 / n_experts_;
      const int k = resident_card[size_t(L)][size_t(e)];
      if (k >= 0) {
        state_[size_t(L)][size_t(e)] = kResident;
        slot_[size_t(L)][size_t(e)] = slots_[size_t(k)]++;
        card_[size_t(L)][size_t(e)] = k;
      }
    }
  }
  for (int k = 0; k < cards; ++k) {
    if (spare_slots[size_t(k)] < 0) throw std::invalid_argument("expert cache: negative spare slots");
    for (int i = 0; i < spare_slots[size_t(k)]; ++i) free_[size_t(k)].push_back(slots_[size_t(k)]++);
    std::reverse(free_[size_t(k)].begin(), free_[size_t(k)].end());  // lowest slot first
  }
}

double ExpertCachePolicy::demand(int layer, int expert) const {
  return recent_[size_t(layer)][size_t(expert)] + o_.prior_tokens * top_k_ * prior_[size_t(layer)][size_t(expert)];
}

std::vector<ExpertCachePolicy::Swap> ExpertCachePolicy::tick(const std::vector<std::vector<uint64_t>>& counts,
                                                             const std::vector<std::vector<uint64_t>>* other) {
  for (const auto* h : {&counts, other}) {
    if (!h) continue;
    if (h->size() != size_t(n_layers_)) throw std::invalid_argument("expert cache: histogram of another model");
    for (const auto& row : *h)
      if (row.size() != size_t(n_experts_)) throw std::invalid_argument("expert cache: histogram width");
  }
  if (!have_last_) {
    last_ = counts;
    if (other) last_other_ = *other;
    have_last_ = true;
    return {};
  }
  if (other && last_other_.empty()) last_other_ = *other;
  const auto grew = [](uint64_t now, uint64_t before) { return now >= before ? now - before : now; };  // a reset
  double weighted = 0;
  int moe_layers = 0;
  std::vector<std::vector<double>> delta(static_cast<size_t>(n_layers_));
  for (int L = 0; L < n_layers_; ++L) {
    if (!moe_[size_t(L)]) continue;
    ++moe_layers;
    auto& d = delta[size_t(L)];
    d.resize(size_t(n_experts_));
    for (int e = 0; e < n_experts_; ++e) {
      const uint64_t g = grew(counts[size_t(L)][size_t(e)], last_[size_t(L)][size_t(e)]);
      picks_ += g;
      if (state_[size_t(L)][size_t(e)] & kResident) picks_cards_ += g;
      d[size_t(e)] = double(g);
      if (other)
        d[size_t(e)] +=
            o_.other_weight * double(grew((*other)[size_t(L)][size_t(e)], last_other_[size_t(L)][size_t(e)]));
      weighted += d[size_t(e)];
    }
  }
  last_ = counts;
  if (other) last_other_ = *other;
  const double tokens = moe_layers ? weighted / (double(top_k_) * moe_layers) : 0.0;
  const double decay = std::pow(0.5, tokens / o_.half_life_tokens);
  for (int L = 0; L < n_layers_; ++L)
    if (moe_[size_t(L)])
      for (int e = 0; e < n_experts_; ++e)
        recent_[size_t(L)][size_t(e)] = recent_[size_t(L)][size_t(e)] * decay + delta[size_t(L)][size_t(e)];

  std::vector<Swap> out;
  struct Entry {
    double d;
    int layer, expert;
  };
  for (int k = 0; k < int(free_.size()); ++k) {
    const int m = std::min<int>(o_.max_swaps_per_tick, int(free_[size_t(k)].size()));
    if (m <= 0) continue;
    std::vector<Entry> in, res;
    for (int L = 0; L < n_layers_; ++L) {
      if (!moe_[size_t(L)] || (!every_card_ && layer_card_[size_t(L)] != k)) continue;
      for (int e = 0; e < n_experts_; ++e) {
        // A candidate an earlier card took in this tick is incoming already, so no other card sees it as free.
        const uint8_t s = state_[size_t(L)][size_t(e)];
        if (s == 0) in.push_back({demand(L, e), L, e});
        else if (s == kResident && card_[size_t(L)][size_t(e)] == k) res.push_back({demand(L, e), L, e});
      }
    }
    const int n = std::min({m, int(in.size()), int(res.size())});
    if (n <= 0) continue;
    const auto more = [](const Entry& a, const Entry& b) { return a.d > b.d; };
    const auto less = [](const Entry& a, const Entry& b) { return a.d < b.d; };
    std::partial_sort(in.begin(), in.begin() + n, in.end(), more);
    std::partial_sort(res.begin(), res.begin() + n, res.end(), less);
    for (int i = 0; i < n; ++i) {
      const Entry& c = in[size_t(i)];
      const Entry& v = res[size_t(i)];
      if (!(c.d > o_.margin * v.d + o_.min_picks)) break;  // both sorted: the later pairs are closer still
      Swap s;
      s.card = k;
      s.slot = free_[size_t(k)].back();
      free_[size_t(k)].pop_back();
      s.layer = c.layer;
      s.expert = c.expert;
      s.out_layer = v.layer;
      s.out_expert = v.expert;
      state_[size_t(c.layer)][size_t(c.expert)] |= kIncoming;
      state_[size_t(v.layer)][size_t(v.expert)] |= kOutgoing;
      out.push_back(s);
    }
  }
  return out;
}

void ExpertCachePolicy::published(const Swap& s, uint64_t ticket) {
  auto& in = state_[size_t(s.layer)][size_t(s.expert)];
  auto& vs = state_[size_t(s.out_layer)][size_t(s.out_expert)];
  if (in != kIncoming || vs != (kResident | kOutgoing)) throw std::logic_error("expert cache: publishing a stale swap");
  releasing_.push_back({ticket, s.card, slot_[size_t(s.out_layer)][size_t(s.out_expert)]});
  slot_[size_t(s.out_layer)][size_t(s.out_expert)] = -1;
  card_[size_t(s.out_layer)][size_t(s.out_expert)] = -1;
  vs = 0;
  slot_[size_t(s.layer)][size_t(s.expert)] = s.slot;
  card_[size_t(s.layer)][size_t(s.expert)] = s.card;
  in = kResident;
  ++published_;
}

void ExpertCachePolicy::cancelled(const Swap& s) {
  state_[size_t(s.layer)][size_t(s.expert)] &= uint8_t(~kIncoming);
  state_[size_t(s.out_layer)][size_t(s.out_expert)] &= uint8_t(~kOutgoing);
  free_[size_t(s.card)].push_back(s.slot);
}

void ExpertCachePolicy::waited(uint64_t ticket) {
  auto it = std::stable_partition(releasing_.begin(), releasing_.end(),
                                  [&](const Releasing& r) { return r.ticket > ticket; });
  for (auto r = it; r != releasing_.end(); ++r) free_[size_t(r->card)].push_back(r->slot);
  releasing_.erase(it, releasing_.end());
}

}  // namespace unholy::engine

namespace unholy::engine {

ExpertCacheOptions expert_cache_options_from_env(int& tick_ms) {
  const auto env = [](const char* name, double def) {
    const char* v = std::getenv(name);
    return v && *v ? std::atof(v) : def;
  };
  ExpertCacheOptions o;
  o.half_life_tokens = env("UNHOLY_HY4_CACHE_HALF_LIFE", o.half_life_tokens);
  o.prior_tokens = env("UNHOLY_HY4_CACHE_PRIOR", o.prior_tokens);
  o.margin = env("UNHOLY_HY4_CACHE_MARGIN", o.margin);
  o.min_picks = env("UNHOLY_HY4_CACHE_MIN_PICKS", o.min_picks);
  o.other_weight = env("UNHOLY_HY4_CACHE_PREFILL_WEIGHT", o.other_weight);
  tick_ms = std::max(1, int(env("UNHOLY_HY4_CACHE_TICK_MS", 100)));
  const double rate = env("UNHOLY_HY4_CACHE_RATE", 150);
  o.max_swaps_per_tick = std::max(1, int(rate * tick_ms / 1000.0 + 0.5));
  return o;
}

}  // namespace unholy::engine
