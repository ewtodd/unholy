// unholy-expert-cache-test: the per-conversation expert cache policy against synthetic routing, on the CPU.
//
// A driver routes top_k distinct experts per token from a fixed per-layer distribution into cumulative histograms,
// ticks the policy, publishes every swap at one step ticket and waits for it (so victim slots are released before the
// next tick). After each tick it checks the slot ledger: per card, residents + free + unpublished + releasing equals
// the slot count; slots are unique, in range and on the resident's layer's card; dense layers own nothing. The cases
// cover the initial layout, convergence to a new hot set, the uniform-traffic margin, per-card rate limits, release
// timing, cancellation, histogram resets, pick accounting, error handling and the effect of the demand half-life.
// All random choices use fixed seeds, and every check prints one ok / FAIL line; the exit code is 1 if any failed.
//
//   unholy-expert-cache-test
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "engine/expert_cache.hpp"

using namespace unholy::engine;
using Swap = ExpertCachePolicy::Swap;

namespace {

int failures = 0;

void check(const std::string& name, bool ok, const std::string& detail = {}) {
  if (!ok) ++failures;
  std::printf("%-32s %s%s%s\n", name.c_str(), ok ? "ok" : "FAIL", detail.empty() ? "" : " ", detail.c_str());
}

struct Config {
  std::vector<int> card;
  int experts = 0, top_k = 0;
  std::vector<std::vector<uint8_t>> resident;
  std::vector<std::vector<double>> prior;
  std::vector<int> spare;
  ExpertCacheOptions o;
  // TP2 (every_card): card[L] only tells MoE (>= 0) from dense (-1) layers, and resident_card (when set) says where
  // each expert starts; otherwise resident marks the experts on their layer's card.
  bool every_card = false;
  std::vector<std::vector<int>> resident_card;
  ExpertCachePolicy make() const {
    std::vector<std::vector<int>> start = resident_card;
    if (start.empty()) {
      start.assign(card.size(), std::vector<int>(size_t(experts), -1));
      for (size_t L = 0; L < card.size(); ++L)
        for (int e = 0; e < experts; ++e)
          if (resident[L][size_t(e)]) start[L][size_t(e)] = card[L];
    }
    std::vector<uint8_t> moe(card.size(), 0);
    for (size_t L = 0; L < card.size(); ++L) moe[L] = card[L] >= 0;
    // The one-card-per-layer behaviour is given each layer's card explicitly, as the engine does.
    return every_card ? ExpertCachePolicy(start, moe, prior, spare, top_k, true, o)
                      : ExpertCachePolicy(start, moe, prior, spare, top_k, false, o, card);
  }
};

std::vector<double> uniform_weights(int n) { return std::vector<double>(size_t(n), 1.0); }

std::vector<double> set_weights(int n, const std::vector<int>& hot) {
  std::vector<double> w(size_t(n), 0.0);
  for (int e : hot) w[size_t(e)] = 1.0;
  return w;
}

// The layout of the task: a dense layer, three layers on card 0 and four on card 1, sixteen experts resident per MoE
// layer (experts 0..15), with 3 / 5 spare slots. The prior marks the same 0..15 as the placement profile's hot set.
Config standard_config() {
  Config c;
  c.card = {-1, 0, 0, 0, 1, 1, 1, 1};
  c.experts = 64;
  c.top_k = 4;
  c.spare = {3, 5};
  c.o.half_life_tokens = 256;
  c.o.prior_tokens = 64;
  const int n = int(c.card.size());
  c.resident.assign(size_t(n), std::vector<uint8_t>(size_t(c.experts), 0));
  c.prior.assign(size_t(n), std::vector<double>(size_t(c.experts), 1.0 / c.experts));
  for (int L = 1; L < n; ++L) {
    for (int e = 0; e < c.experts; ++e) c.prior[size_t(L)][size_t(e)] = e < 16 ? 0.875 / 16 : 0.125 / 48;
    for (int e = 0; e < 16; ++e) c.resident[size_t(L)][size_t(e)] = 1;
  }
  return c;
}

std::vector<int> experts(int lo, int hi) {
  std::vector<int> v;
  for (int e = lo; e <= hi; ++e) v.push_back(e);
  return v;
}

bool in_set(int x, const std::vector<int>& s) { return std::find(s.begin(), s.end(), x) != s.end(); }

std::vector<int> draw_top_k(const std::vector<double>& w, int k, std::mt19937_64& rng) {
  std::vector<double> cdf(w.size());
  double sum = 0;
  for (size_t i = 0; i < w.size(); ++i) {
    sum += std::max(0.0, w[i]);
    cdf[i] = sum;
  }
  if (sum <= 0) {
    for (size_t i = 0; i < cdf.size(); ++i) cdf[i] = double(i + 1);
    sum = double(w.size());
  }
  std::uniform_real_distribution<double> u(0.0, sum);
  std::vector<int> out;
  out.reserve(size_t(k));
  while (int(out.size()) < k) {
    const int e = int(std::upper_bound(cdf.begin(), cdf.end(), u(rng)) - cdf.begin());
    const int expert = std::min(e, int(w.size()) - 1);
    if (std::find(out.begin(), out.end(), expert) == out.end()) out.push_back(expert);
  }
  return out;
}

// Step tickets, and the victim slots waiting for their release, are tracked independently of the policy so that the
// ledger check cannot be satisfied by reading back the same count it is checking.
struct Driver {
  Config cfg;
  ExpertCachePolicy p;
  std::vector<std::vector<uint64_t>> counts;
  std::vector<std::vector<double>> weights;
  std::mt19937_64 rng;
  uint64_t ticket = 1000;
  std::vector<std::tuple<uint64_t, int, int>> releasing;  // ticket, card, victim slot
  bool last_swaps_ok = true;

  Driver(Config c, std::vector<std::vector<double>> w)
      : cfg(std::move(c)), p(cfg.make()), weights(std::move(w)), rng(0x5eed5eed5eed5eedull) {
    counts.assign(size_t(cfg.card.size()), std::vector<uint64_t>(size_t(cfg.experts), 0));
  }
  void add_tokens(int tokens_per_layer) {
    for (size_t L = 0; L < weights.size(); ++L) {
      if (cfg.card[size_t(L)] < 0) continue;
      for (int t = 0; t < tokens_per_layer; ++t)
        for (int e : draw_top_k(weights[size_t(L)], cfg.top_k, rng)) ++counts[size_t(L)][size_t(e)];
    }
  }
  void publish(const std::vector<Swap>& swaps, uint64_t t) {
    for (const Swap& s : swaps) {
      const int victim_slot = p.slot_of(s.out_layer, s.out_expert);
      if (victim_slot < 0) std::printf("  publishing swap with a victim in no slot\n");
      releasing.emplace_back(t, s.card, victim_slot);
      p.published(s, t);
    }
    p.waited(t);
    releasing.erase(std::remove_if(releasing.begin(), releasing.end(),
                                   [t](const std::tuple<uint64_t, int, int>& r) { return std::get<0>(r) <= t; }),
                    releasing.end());
  }
  std::vector<Swap> step(int tokens_per_layer, bool publish_now = true) {
    add_tokens(tokens_per_layer);
    std::vector<Swap> swaps = p.tick(counts);
    last_swaps_ok = swaps_ok(swaps);  // before publication changes the candidates' and victims' state
    if (publish_now) publish(swaps, ticket++);
    return swaps;
  }
  bool ledger_ok(const std::vector<Swap>* pending = nullptr) const {
    const int cards = int(cfg.spare.size());
    std::vector<int> residents(size_t(cards), 0), held(size_t(cards), 0), releasing_n(size_t(cards), 0);
    std::vector<std::set<int>> used = std::vector<std::set<int>>(size_t(cards));
    for (const auto& r : releasing) ++releasing_n[size_t(std::get<1>(r))];
    if (pending)
      for (const Swap& s : *pending) ++held[size_t(s.card)];
    for (int L = 0; L < int(cfg.card.size()); ++L) {
      for (int e = 0; e < cfg.experts; ++e) {
        const bool res = p.resident(L, e);
        const int slot = p.slot_of(L, e);
        const int k = cfg.every_card && res ? p.card_of(L, e) : cfg.card[size_t(L)];
        if (cfg.card[size_t(L)] < 0) {
          if (res || slot != -1) {
            std::printf("  dense layer %d expert %d has state/slot %d/%d\n", L, e, int(res), slot);
            return false;
          }
          continue;
        }
        if (res && (k < 0 || p.card_of(L, e) != k)) {
          std::printf("  layer %d expert %d resident on card %d, want %d\n", L, e, p.card_of(L, e), k);
          return false;
        }
        if (!res && p.card_of(L, e) != -1) {
          std::printf("  layer %d expert %d not resident but on card %d\n", L, e, p.card_of(L, e));
          return false;
        }
        if (k >= 0 && slot >= p.total_slots(k)) {
          std::printf("  layer %d expert %d slot %d outside card %d's %d slots\n", L, e, slot, k, p.total_slots(k));
          return false;
        }
        if (res && !used[size_t(k)].insert(slot).second) {
          std::printf("  card %d slot %d held by two residents\n", k, slot);
          return false;
        }
        if (res) ++residents[size_t(k)];
      }
    }
    for (int k = 0; k < cards; ++k) {
      const int sum = residents[size_t(k)] + held[size_t(k)] + releasing_n[size_t(k)] + p.free_slots(k);
      if (sum != p.total_slots(k)) {
        std::printf("  card %d ledger: %d residents + %d held + %d releasing + %d free = %d, want %d\n", k,
                    residents[size_t(k)], held[size_t(k)], releasing_n[size_t(k)], p.free_slots(k), sum,
                    p.total_slots(k));
        return false;
      }
    }
    return true;
  }
  bool swaps_ok(const std::vector<Swap>& swaps) const {
    std::set<std::pair<int, int>> candidates, victims;
    for (const Swap& s : swaps) {
      // One tick must not take a candidate twice (the two cards), nor evict one victim twice.
      if (!candidates.insert({s.layer, s.expert}).second || !victims.insert({s.out_layer, s.out_expert}).second) {
        std::printf("  swap taken twice in one tick: %d:%d for %d:%d\n", s.layer, s.expert, s.out_layer, s.out_expert);
        return false;
      }
      const bool cards_ok = cfg.every_card ? cfg.card[size_t(s.layer)] >= 0 && cfg.card[size_t(s.out_layer)] >= 0 &&
                                                 p.card_of(s.out_layer, s.out_expert) == s.card
                                           : cfg.card[size_t(s.layer)] == s.card &&
                                                 cfg.card[size_t(s.out_layer)] == s.card;
      if (s.card < 0 || s.card >= int(cfg.spare.size()) || !cards_ok || p.card_of(s.layer, s.expert) != -1 ||
          s.slot < 0 || s.slot >= p.total_slots(s.card) || p.resident(s.layer, s.expert) || !p.resident(s.out_layer, s.out_expert) || p.slot_of(s.layer, s.expert) != -1 ||
          p.slot_of(s.out_layer, s.out_expert) < 0) {
        std::printf("  invalid swap: card %d (layer cards %d/%d) slot %d, %d:%d (res %d slot %d) for %d:%d (res %d slot %d)\n",
                    s.card, cfg.card[size_t(s.layer)], cfg.card[size_t(s.out_layer)], s.slot, s.layer, s.expert,
                    int(p.resident(s.layer, s.expert)), p.slot_of(s.layer, s.expert), s.out_layer, s.out_expert,
                    int(p.resident(s.out_layer, s.out_expert)), p.slot_of(s.out_layer, s.out_expert));
        return false;
      }
    }
    return true;
  }
};

bool residents_in(int L, const ExpertCachePolicy& p, const std::vector<int>& set, int experts) {
  for (int e = 0; e < experts; ++e)
    if (p.resident(L, e) && !in_set(e, set)) return false;
  return true;
}

int count_residents(int L, const ExpertCachePolicy& p, int experts) {
  int n = 0;
  for (int e = 0; e < experts; ++e) n += p.resident(L, e);
  return n;
}

void layout_case() {
  Config c = standard_config();
  ExpertCachePolicy p = c.make();
  bool ok = true;
  std::vector<int> next(size_t(c.spare.size()), 0);
  for (int L = 0; L < int(c.card.size()); ++L) {
    for (int e = 0; e < c.experts; ++e) {
      const bool resident = c.resident[size_t(L)][size_t(e)] != 0;
      ok = ok && p.resident(L, e) == resident;
      if (c.card[size_t(L)] < 0) {
        ok = ok && p.slot_of(L, e) == -1;
      } else if (resident) {
        const int k = c.card[size_t(L)];
        ok = ok && p.slot_of(L, e) == next[size_t(k)]++;
      } else {
        ok = ok && p.slot_of(L, e) == -1;
      }
    }
  }
  for (int k = 0; k < int(c.spare.size()); ++k)
    ok = ok && p.total_slots(k) == next[size_t(k)] + c.spare[size_t(k)] && p.free_slots(k) == c.spare[size_t(k)];
  check("layout: slots and residents", ok);
  Driver d(c, std::vector<std::vector<double>>(size_t(c.card.size()), uniform_weights(c.experts)));
  d.add_tokens(32);
  const auto swaps = d.p.tick(d.counts);
  check("layout: first tick idle", swaps.empty());
}

void convergence_case() {
  Config c = standard_config();
  const std::vector<int> hot = experts(40, 55);
  std::vector<std::vector<double>> w(size_t(c.card.size()), set_weights(c.experts, hot));
  Driver d(c, w);
  d.add_tokens(128);
  d.p.tick(d.counts);
  const uint64_t p0 = d.p.picks(), c0 = d.p.picks_on_cards();
  bool ok = d.ledger_ok();
  int ticks = 0;
  for (; ticks < 120; ++ticks) {
    const auto swaps = d.step(128);
    ok = ok && d.last_swaps_ok && d.ledger_ok();
    bool settled = true;
    for (int L = 1; L < int(c.card.size()); ++L)
      if (!residents_in(L, d.p, hot, c.experts) || count_residents(L, d.p, c.experts) != 16) settled = false;
    if (settled) break;
  }
  const double first = c0 ? double(c0) / p0 : 0.0;
  // The ledger is cumulative from the first tick, so keep routing after convergence to let its average climb.
  for (int i = 0; i < 120; ++i) {
    const auto swaps = d.step(128);
    ok = ok && d.last_swaps_ok && d.ledger_ok();
  }
  const double last = d.p.picks() ? double(d.p.picks_on_cards()) / d.p.picks() : 0.0;
  check("convergence: residents follow traffic", ticks < 120 && ok,
        std::to_string(ticks + 1) + " ticks, " + std::to_string(d.p.swaps_published()) + " swaps");
  check("convergence: on-card share rises", last > 0.9 && last > first + 0.5,
        std::to_string(int(100 * first)) + "% -> " + std::to_string(int(100 * last)) + "%");
}

void no_thrash_case() {
  Config c = standard_config();
  for (auto& pr : c.prior) std::fill(pr.begin(), pr.end(), 1.0);
  Driver d(c, std::vector<std::vector<double>>(size_t(c.card.size()), uniform_weights(c.experts)));
  d.add_tokens(64);  // baseline: exactly the same number of picks for every expert
  d.p.tick(d.counts);
  bool ok = true;
  int swaps = 0, max_after_warmup = 0;
  for (int i = 0; i < 12; ++i) {
    for (size_t L = 0; L < d.counts.size(); ++L)
      if (c.card[size_t(L)] >= 0)
        for (int e = 0; e < c.experts; ++e) d.counts[size_t(L)][size_t(e)] += 64;
    auto s = d.p.tick(d.counts);
    d.last_swaps_ok = d.swaps_ok(s);
    swaps += int(s.size());
    ok = ok && d.last_swaps_ok && d.ledger_ok();
    if (i >= 2) max_after_warmup = std::max(max_after_warmup, int(s.size()));
  }
  check("uniform traffic: no thrash", ok && swaps == 0 && max_after_warmup == 0,
        std::to_string(swaps) + " swaps in 12 ticks");
}

void rate_case() {
  struct Scenario {
    std::vector<int> cards, spare;
    int limit;
    const char* name;
  };
  const std::vector<Scenario> scenarios = {{{0}, {10}, 3, "limit 3"}, {{0}, {2}, 9, "free slots"},
                                           {{0, 1}, {2, 6}, 4, "two cards"}};
  for (const Scenario& sc : scenarios) {
    Config c;
    c.card = sc.cards;
    c.experts = 8;
    c.top_k = 2;
    c.spare = sc.spare;
    c.o.max_swaps_per_tick = sc.limit;
    c.o.prior_tokens = 8;
    c.resident.assign(size_t(c.card.size()), std::vector<uint8_t>(size_t(c.experts), 0));
    c.prior.assign(size_t(c.card.size()), std::vector<double>(size_t(c.experts), 0.125));
    // Two residents per layer, both cold; traffic hot on 4..7.
    for (size_t L = 0; L < c.resident.size(); ++L)
      for (int e = 0; e < c.experts; ++e) c.resident[size_t(L)][size_t(e)] = e < 2;
    Driver d(c, std::vector<std::vector<double>>(size_t(c.card.size()), set_weights(c.experts, experts(4, 7))));
    d.add_tokens(64);
    d.p.tick(d.counts);
    bool ok = d.ledger_ok();
    std::vector<int> worst(size_t(c.spare.size()), 0), bound(size_t(c.spare.size()), 0);
    bool saw_swaps = false;
    for (int i = 0; i < 8; ++i) {
      std::vector<int> free_before(size_t(c.spare.size()));
      for (int k = 0; k < int(c.spare.size()); ++k) free_before[size_t(k)] = d.p.free_slots(k);
      const auto swaps = d.step(64);
      ok = ok && d.last_swaps_ok && d.ledger_ok();
      saw_swaps = saw_swaps || !swaps.empty();
      std::vector<int> per_tick(size_t(c.spare.size()), 0);
      for (int k = 0; k < int(c.spare.size()); ++k) bound[size_t(k)] = std::min(sc.limit, free_before[size_t(k)]);
      for (const Swap& s : swaps) {
        ok = ok && s.card >= 0 && s.card < int(c.spare.size());
        if (s.card < 0 || s.card >= int(c.spare.size())) continue;
        ++per_tick[size_t(s.card)];
        worst[size_t(s.card)] = std::max(worst[size_t(s.card)], per_tick[size_t(s.card)]);
      }
      for (int k = 0; k < int(c.spare.size()); ++k) ok = ok && per_tick[size_t(k)] <= bound[size_t(k)];
    }
    std::string detail;
    for (int k = 0; k < int(c.spare.size()); ++k)
      detail += "card " + std::to_string(k) + " " + std::to_string(worst[size_t(k)]) + "/" +
                std::to_string(bound[size_t(k)]) + " ";
    check(std::string("rate: ") + sc.name, ok && saw_swaps, detail);
  }
}

// One card, two layers, two residents each, two spare slots; traffic concentrated on experts 4..7.
Config small_config() {
  Config c;
  c.card = {0, 0};
  c.experts = 8;
  c.top_k = 2;
  c.spare = {2};
  c.o.half_life_tokens = 128;
  c.o.prior_tokens = 16;
  c.resident.assign(size_t(c.card.size()), std::vector<uint8_t>(size_t(c.experts), 0));
  c.prior.assign(size_t(c.card.size()), std::vector<double>(size_t(c.experts), 0.125));
  for (auto& r : c.resident) {
    r[0] = r[1] = 1;
  }
  for (auto& pr : c.prior)
    for (int e = 4; e < 8; ++e) pr[size_t(e)] = 0.2;
  return c;
}

void release_case() {
  Config c = small_config();
  Driver d(c, std::vector<std::vector<double>>(size_t(c.card.size()), set_weights(c.experts, experts(4, 7))));
  d.add_tokens(32);
  const auto first = d.p.tick(d.counts);
  if (!first.empty()) {
    check("release: first tick idle", false);
    return;
  }
  d.add_tokens(32);
  const auto swaps = d.p.tick(d.counts);
  if (swaps.empty() || !d.swaps_ok(swaps)) {
    check("release: a swap to publish", false);
    return;
  }
  const int free_before = d.p.free_slots(0);
  bool ok = d.swaps_ok(swaps) && d.ledger_ok(&swaps);  // the swaps hold the free slots until published
  for (const Swap& s : swaps) {
    d.releasing.emplace_back(77, s.card, d.p.slot_of(s.out_layer, s.out_expert));
    d.p.published(s, 77);
  }
  ok = ok && d.p.free_slots(0) == free_before && d.ledger_ok();
  for (const Swap& s : swaps) ok = ok && d.p.slot_of(s.layer, s.expert) == s.slot && d.p.slot_of(s.out_layer, s.out_expert) == -1;
  d.p.waited(76);
  ok = ok && d.p.free_slots(0) == free_before && d.ledger_ok();
  d.p.waited(77);
  d.releasing.clear();  // the driver's ledger knows these slots were released now
  ok = ok && d.p.free_slots(0) == free_before + int(swaps.size()) && d.ledger_ok();
  for (const Swap& s : swaps) ok = ok && d.p.resident(s.layer, s.expert) && !d.p.resident(s.out_layer, s.out_expert);
  check("release: victim slot after ticket", ok, std::to_string(swaps.size()) + " swaps");
}

void cancel_case() {
  Config c = small_config();
  Driver d(c, std::vector<std::vector<double>>(size_t(c.card.size()), set_weights(c.experts, experts(4, 7))));
  d.add_tokens(32);
  d.p.tick(d.counts);
  d.add_tokens(32);
  const auto swaps = d.p.tick(d.counts);
  if (swaps.empty()) {
    check("cancel: a swap to cancel", false);
    return;
  }
  const int free_before = d.p.free_slots(0);
  const Swap s = swaps[0];
  const int victim_slot = d.p.slot_of(s.out_layer, s.out_expert);
  d.p.cancelled(s);
  bool ok = d.p.free_slots(0) == free_before + 1 && !d.p.resident(s.layer, s.expert) &&
            d.p.resident(s.out_layer, s.out_expert) && d.p.slot_of(s.layer, s.expert) == -1 &&
            d.p.slot_of(s.out_layer, s.out_expert) == victim_slot;
  d.add_tokens(32);
  const auto again = d.p.tick(d.counts);
  ok = ok && !again.empty() && d.swaps_ok(again);
  if (!again.empty()) ok = ok && again[0].layer == s.layer && again[0].expert == s.expert;
  check("cancel: slot reusable, candidate returns", ok);
}

void reset_case() {
  Config c = standard_config();
  const std::vector<int> hot = experts(40, 55);
  Driver d(c, std::vector<std::vector<double>>(size_t(c.card.size()), set_weights(c.experts, hot)));
  bool ok = true;
  for (int i = 0; i < 8; ++i) {
    const auto swaps = d.step(96);
    ok = ok && d.last_swaps_ok && d.ledger_ok();
  }
  const uint64_t before = d.p.picks();
  for (auto& layer : d.counts) std::fill(layer.begin(), layer.end(), 0);
  for (int i = 0; i < 5; ++i) {
    const auto swaps = d.step(96);  // counts just restarted: a histogram smaller than last tick's
    ok = ok && d.last_swaps_ok && d.ledger_ok();
  }
  check("reset: no underflow, picks keep growing", ok && d.p.picks() > before && d.p.picks() >= d.p.picks_on_cards(),
        std::to_string(before) + " -> " + std::to_string(d.p.picks()) + " picks");
}

void accounting_case() {
  Config c;
  c.card = {0, -1, 0};
  c.experts = 4;
  c.top_k = 2;
  c.spare = {1};
  c.resident.assign(size_t(c.card.size()), std::vector<uint8_t>(size_t(c.experts), 0));
  c.prior.assign(size_t(c.card.size()), std::vector<double>(size_t(c.experts), 0.25));
  c.resident[0][0] = c.resident[0][1] = c.resident[2][2] = c.resident[2][3] = 1;
  ExpertCachePolicy p = c.make();
  auto base = std::vector<std::vector<uint64_t>>(size_t(c.card.size()), std::vector<uint64_t>(4, 0));
  base[0] = {10, 20, 30, 40};
  base[2] = {0, 1, 2, 3};
  p.tick(base);
  // MoE deltas: layer 0 = 2+2+1+5 = 10 (4 on its residents 0,1), layer 2 = 1+1+0+1 = 3 (1 on its resident 3);
  // the dense layer's 20 picks are not routed to a card.
  auto counts = base;
  counts[0] = {12, 22, 31, 45};
  counts[1] = {20, 20, 20, 20};
  counts[2] = {1, 2, 2, 4};
  p.tick(counts);
  check("accounting: picks and on-cards", p.picks() == 13 && p.picks_on_cards() == 5,
        std::to_string(p.picks()) + " picks, " + std::to_string(p.picks_on_cards()) + " on cards");
}

void errors_case() {
  Config c = small_config();
  Driver d(c, std::vector<std::vector<double>>(size_t(c.card.size()), set_weights(c.experts, experts(4, 7))));
  d.add_tokens(32);
  d.p.tick(d.counts);
  d.add_tokens(32);
  const auto swaps = d.p.tick(d.counts);
  bool threw_twice = false, threw_layers = false;
  if (!swaps.empty()) {
    d.p.published(swaps[0], 42);
    try {
      d.p.published(swaps[0], 43);
    } catch (const std::logic_error&) {
      threw_twice = true;
    }
  }
  auto wrong = d.counts;
  wrong.pop_back();
  try {
    d.p.tick(wrong);
  } catch (const std::invalid_argument&) {
    threw_layers = true;
  }
  check("errors: double publish throws", threw_twice);
  check("errors: wrong layer count throws", threw_layers);
}

int follow_ticks(const Config& base, double half_life, const std::vector<int>& hot, int max_ticks, bool& ok) {
  Config c = base;
  c.o.half_life_tokens = half_life;
  const std::vector<int> old = experts(0, 15);
  Driver d(c, std::vector<std::vector<double>>(size_t(c.card.size()), set_weights(c.experts, old)));
  for (int i = 0; i < 12; ++i) {  // settle on set A with this very policy: recent demand is part of its state
    const auto s = d.step(64);
    ok = ok && d.last_swaps_ok && d.ledger_ok();
  }
  d.weights.assign(size_t(c.card.size()), set_weights(c.experts, hot));  // traffic moves to set B
  d.p.tick(d.counts);  // baseline for the new conversation
  for (int t = 0; t < max_ticks; ++t) {
    const auto swaps = d.step(64);
    ok = ok && d.last_swaps_ok && d.ledger_ok();
    bool all_hot = true;
    for (int L = 0; L < int(c.card.size()); ++L)
      if (c.card[size_t(L)] >= 0 && !residents_in(L, d.p, hot, c.experts)) all_hot = false;
    if (all_hot) return t + 1;
  }
  return max_ticks + 1;
}

void following_case() {
  Config c = standard_config();
  for (auto& pr : c.prior) std::fill(pr.begin(), pr.end(), 1.0 / c.experts);
  const std::vector<int> hot = experts(40, 55);
  bool ok = true;
  const int fast = follow_ticks(c, 128, hot, 60, ok);
  const int slow = follow_ticks(c, 32768, hot, 400, ok);
  check("following: short half-life follows B", ok && fast <= 25, std::to_string(fast) + " ticks");
  check("following: long half-life is slower", ok && slow > fast && slow <= 400,
        std::to_string(fast) + " vs " + std::to_string(slow) + " ticks");
}

// TP2: a dense layer and four MoE layers, 32 experts each. Experts 0..7 of every MoE layer start on card 0 and 8..15 on
// card 1 (32 residents per card), with 3 / 5 spare slots. The prior marks the same 0..15 as the placement profile.
Config tp2_config() {
  Config c;
  c.every_card = true;
  c.card = {-1, 0, 0, 0, 0};  // only MoE (>= 0) against dense: every layer is on both cards
  c.experts = 32;
  c.top_k = 4;
  c.spare = {3, 5};
  c.o.half_life_tokens = 256;
  c.o.prior_tokens = 64;
  const int n = int(c.card.size());
  c.resident_card.assign(size_t(n), std::vector<int>(size_t(c.experts), -1));
  c.prior.assign(size_t(n), std::vector<double>(size_t(c.experts), 1.0 / c.experts));
  for (int L = 1; L < n; ++L) {
    for (int e = 0; e < c.experts; ++e) c.prior[size_t(L)][size_t(e)] = e < 16 ? 0.875 / 16 : 0.125 / 16;
    for (int e = 0; e < 16; ++e) c.resident_card[size_t(L)][size_t(e)] = e / 8;
  }
  return c;
}

// The hot set of a TP2 layer: sixteen experts, shifted per layer so that the hot sets differ between layers.
std::vector<int> tp2_hot(int layer) {
  std::vector<int> hot;
  for (int i = 0; i < 16; ++i) hot.push_back((16 + 3 * layer + i) % 32);
  return hot;
}

int residents_on_card(const ExpertCachePolicy& p, int card, int layers, int experts) {
  int n = 0;
  for (int L = 0; L < layers; ++L)
    for (int e = 0; e < experts; ++e) n += p.card_of(L, e) == card;
  return n;
}

void tp2_layout_case() {
  Config c = tp2_config();
  ExpertCachePolicy p = c.make();
  bool ok = true;
  std::vector<int> next(2, 0);
  for (int L = 0; L < int(c.card.size()); ++L)
    for (int e = 0; e < c.experts; ++e) {
      const int k = c.resident_card[size_t(L)][size_t(e)];
      ok = ok && p.card_of(L, e) == k && p.resident(L, e) == (k >= 0);
      ok = ok && p.slot_of(L, e) == (k >= 0 ? next[size_t(k)]++ : -1);
    }
  for (int k = 0; k < 2; ++k)
    ok = ok && p.total_slots(k) == next[size_t(k)] + c.spare[size_t(k)] && p.free_slots(k) == c.spare[size_t(k)];
  // Both cards hold residents of the same layers, 8 per layer each.
  for (int L = 1; L < 5; ++L) {
    int on[2] = {0, 0};
    for (int e = 0; e < c.experts; ++e)
      if (p.card_of(L, e) >= 0) ++on[p.card_of(L, e)];
    ok = ok && on[0] == 8 && on[1] == 8;
  }
  check("tp2 layout: both cards, every layer", ok && next[0] == 32 && next[1] == 32);
  Driver d(c, std::vector<std::vector<double>>(size_t(c.card.size()), uniform_weights(c.experts)));
  d.add_tokens(32);
  check("tp2 layout: first tick idle", d.p.tick(d.counts).empty() && d.ledger_ok());
  bool threw = false;
  try {  // a dense layer cannot hold residents
    Config bad = tp2_config();
    bad.resident_card[0][0] = 0;
    bad.make();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check("tp2 layout: dense residents throw", threw);
}

void tp2_convergence_case() {
  Config c = tp2_config();
  const int layers = int(c.card.size());
  std::vector<std::vector<double>> w(size_t(layers), uniform_weights(c.experts));
  for (int L = 1; L < layers; ++L) w[size_t(L)] = set_weights(c.experts, tp2_hot(L));
  Driver d(c, w);
  d.add_tokens(128);
  d.p.tick(d.counts);
  const uint64_t p0 = d.p.picks(), c0 = d.p.picks_on_cards();
  bool ok = d.ledger_ok(), constant = true;
  int ticks = 0;
  bool settled = false;
  for (; ticks < 200 && !settled; ++ticks) {
    d.step(128);
    ok = ok && d.last_swaps_ok && d.ledger_ok();  // swaps_ok also checks that no tick takes a candidate twice
    for (int k = 0; k < 2; ++k) constant = constant && residents_on_card(d.p, k, layers, c.experts) == 32;
    settled = true;
    for (int L = 1; L < layers; ++L) {
      if (!residents_in(L, d.p, tp2_hot(L), c.experts)) settled = false;
      if (count_residents(L, d.p, c.experts) != 16) settled = false;  // 4 layers x 16 = both cards' 64 slots
    }
  }
  const double first = c0 ? double(c0) / p0 : 0.0;
  for (int i = 0; i < 120; ++i) {
    d.step(128);
    ok = ok && d.last_swaps_ok && d.ledger_ok();
    for (int k = 0; k < 2; ++k) constant = constant && residents_on_card(d.p, k, layers, c.experts) == 32;
  }
  const double last = d.p.picks() ? double(d.p.picks_on_cards()) / d.p.picks() : 0.0;
  // Residency of each expert is on exactly one card by construction of card_of; the ledger counts every resident once,
  // so two cards cannot hold one expert and the totals still match.
  check("tp2 convergence: residency follows", settled && ok, std::to_string(ticks) + " ticks, " +
                                                                  std::to_string(d.p.swaps_published()) + " swaps");
  check("tp2 convergence: card counts constant", constant);
  check("tp2 convergence: on-card share rises", last > 0.9 && last > first + 0.4,
        std::to_string(int(100 * first)) + "% -> " + std::to_string(int(100 * last)) + "%");
  bool both = false;
  int seen[2] = {0, 0};
  for (int L = 1; L < layers; ++L)
    for (int e = 0; e < c.experts; ++e)
      if (d.p.card_of(L, e) >= 0) ++seen[d.p.card_of(L, e)];
  both = seen[0] == 32 && seen[1] == 32;
  check("tp2 convergence: both cards full", both, std::to_string(seen[0]) + " / " + std::to_string(seen[1]));
}

void tp2_distinct_case() {
  // Both cards have free slots and want the same few hot experts: their swaps of one tick must differ, and each
  // card's swap count stays within its own limit.
  Config c = tp2_config();
  c.spare = {6, 6};
  c.o.max_swaps_per_tick = 4;
  const int layers = int(c.card.size());
  std::vector<std::vector<double>> w(size_t(layers), uniform_weights(c.experts));
  for (int L = 1; L < layers; ++L) w[size_t(L)] = set_weights(c.experts, tp2_hot(L));
  Driver d(c, w);
  d.add_tokens(64);
  d.p.tick(d.counts);
  bool ok = true, both_cards = false;
  std::set<std::pair<int, int>> taken;
  for (int i = 0; i < 6; ++i) {
    d.add_tokens(64);
    const auto swaps = d.p.tick(d.counts);
    ok = ok && d.swaps_ok(swaps) && d.ledger_ok(&swaps);
    int per_card[2] = {0, 0};
    for (const Swap& s : swaps) {
      ++per_card[s.card];
      ok = ok && taken.insert({s.layer, s.expert}).second;  // also never again once resident
    }
    ok = ok && per_card[0] <= 4 && per_card[1] <= 4;
    both_cards = both_cards || (per_card[0] > 0 && per_card[1] > 0);
    d.publish(swaps, d.ticket++);
  }
  check("tp2 distinct: no shared candidate", ok && both_cards);
}

void tp2_ledger_case() {
  // The ledger holds with swaps pending, partly cancelled, published at a later ticket and released late.
  Config c = tp2_config();
  const int layers = int(c.card.size());
  std::vector<std::vector<double>> w(size_t(layers), uniform_weights(c.experts));
  for (int L = 1; L < layers; ++L) w[size_t(L)] = set_weights(c.experts, tp2_hot(L));
  Driver d(c, w);
  d.add_tokens(64);
  d.p.tick(d.counts);
  d.add_tokens(64);
  auto swaps = d.p.tick(d.counts);
  bool ok = !swaps.empty() && d.swaps_ok(swaps) && d.ledger_ok(&swaps);
  std::vector<Swap> kept;
  for (size_t i = 0; i < swaps.size(); ++i) {
    if (i % 2) {
      d.p.cancelled(swaps[i]);
    } else {
      kept.push_back(swaps[i]);
    }
  }
  ok = ok && d.ledger_ok(&kept);
  for (const Swap& s : kept) {
    d.releasing.emplace_back(500, s.card, d.p.slot_of(s.out_layer, s.out_expert));
    d.p.published(s, 500);
  }
  ok = ok && d.ledger_ok();
  d.p.waited(499);
  ok = ok && d.ledger_ok();
  d.p.waited(500);
  d.releasing.clear();
  ok = ok && d.ledger_ok();
  for (const Swap& s : kept)
    ok = ok && d.p.card_of(s.layer, s.expert) == s.card && d.p.card_of(s.out_layer, s.out_expert) == -1;
  check("tp2 ledger: pending, cancelled, released", ok, std::to_string(kept.size()) + " of " +
                                                            std::to_string(swaps.size()) + " kept");
}

}  // namespace

int main() {
  layout_case();
  convergence_case();
  no_thrash_case();
  rate_case();
  release_case();
  cancel_case();
  reset_case();
  accounting_case();
  errors_case();
  following_case();
  tp2_layout_case();
  tp2_convergence_case();
  tp2_distinct_case();
  tp2_ledger_case();
  std::printf("%s\n", failures ? "FAILED" : "all ok");
  return failures ? 1 : 0;
}
