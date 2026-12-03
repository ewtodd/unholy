// Which routed experts the cards hold, following the conversations being served: the policy of the per-conversation
// expert cache (Hy4 flash, engine/hy4_resident.hpp; DECISIONS 2026-12-02). Host-only, no devices.
//
// Every expert of a layer lives on the APU; its layer's card (with every_card, TP2: either card) holds copies of
// some of them in slots. A card's slots are interchangeable between its layers (every layer's experts have the same
// size): the experts resident at load, plus a few spare slots. A swap fills a free slot with a candidate expert, then
// (at a step boundary) makes the candidate resident and its victim not; the victim's slot is free again once that
// step has finished.
//
// Demand: the routing histogram's growth since the last tick (Hy4: decode-sized steps; prefill-sized ones weigh
// other_weight, as the cache serves decode), decayed by routed tokens (half every half_life_tokens), plus the
// placement profile worth prior_tokens tokens of picks. A candidate replaces a victim when its demand beats the
// victim's by the margin factor plus min_picks picks.
#pragma once

#include <cstdint>
#include <vector>

#include <cstddef>

namespace unholy::engine {

struct ExpertCacheOptions {
  double half_life_tokens = 2048;  // recent demand halves every this many routed tokens
  double prior_tokens = 256;       // the placement profile counts as this many tokens of picks
  double margin = 1.5;             // a candidate's demand must exceed margin x its victim's ...
  double min_picks = 2;            // ... plus this many picks
  int max_swaps_per_tick = 16;     // swaps started per card per tick
  double other_weight = 0.1;       // tick's second histogram (prefill-sized steps): a pick counts this much
};

// Defaults, overridden by UNHOLY_HY4_CACHE_{HALF_LIFE,PRIOR,MARGIN,MIN_PICKS,PREFILL_WEIGHT} (other_weight) and
// UNHOLY_HY4_CACHE_RATE (swaps per second per card, default 150) with UNHOLY_HY4_CACHE_TICK_MS (default 100), which
// also sets tick_ms.
ExpertCacheOptions expert_cache_options_from_env(int& tick_ms);

class ExpertCachePolicy {
 public:
  // resident_card[L][e]: where the expert starts: -1 = on no card, k = in a slot of card k (slots 0.. of each card in
  // (layer, expert) order, then the card's spares); moe[L]: 1 = an MoE layer, 0 = dense (no residents, never a
  // candidate); prior: the placement profile; spare_slots[k]: card k's slots beyond the residents; top_k: experts
  // routed per token. every_card (TP2): both cards run every layer, so a card's slots take an expert of any MoE layer
  // and an expert is resident on at most one card. Without it each MoE layer belongs to one card, the only one its
  // experts go to: layer_card[L] names it and may be left empty when every MoE layer starts with at least one
  // resident, which then gives its card (residents of one layer on two cards throw).
  ExpertCachePolicy(const std::vector<std::vector<int>>& resident_card, const std::vector<uint8_t>& moe,
                    const std::vector<std::vector<double>>& prior, const std::vector<int>& spare_slots, int top_k,
                    bool every_card, ExpertCacheOptions o = {}, const std::vector<int>& layer_card = {});

  struct Swap {
    int card = -1, slot = -1;          // the slot the candidate goes into
    int layer = -1, expert = -1;       // the candidate
    int out_layer = -1, out_expert = -1;  // the victim
  };
  // counts: the cumulative routing histogram [layer][expert] (a smaller count than the last tick's: a reset); other
  // (optional): a second one whose picks weigh other_weight each (Hy4: prefill-sized steps, counts the decode-sized
  // ones), not in picks(). Returns the swaps to start: each holds a free slot until published or cancelled.
  std::vector<Swap> tick(const std::vector<std::vector<uint64_t>>& counts,
                         const std::vector<std::vector<uint64_t>>* other = nullptr);
  // The candidate is in its slot and the step `ticket` makes it resident (and the victim not): the victim's slot is
  // free once waited(ticket') for some ticket' >= ticket.
  void published(const Swap& s, uint64_t ticket);
  // A swap that could not be filled: its slot is free again, nothing changes.
  void cancelled(const Swap& s);
  void waited(uint64_t ticket);

  bool resident(int layer, int expert) const { return state_[size_t(layer)][size_t(expert)] & kResident; }
  // The card holding the expert in a slot, -1 if none.
  int card_of(int layer, int expert) const { return card_[size_t(layer)][size_t(expert)]; }
  int slot_of(int layer, int expert) const { return slot_[size_t(layer)][size_t(expert)]; }
  int free_slots(int card) const { return int(free_[size_t(card)].size()); }
  int total_slots(int card) const { return slots_[size_t(card)]; }
  // Picks routed since the first tick, and those whose expert was resident on its card at that tick.
  uint64_t picks() const { return picks_; }
  uint64_t picks_on_cards() const { return picks_cards_; }
  uint64_t swaps_published() const { return published_; }

 private:
  static constexpr uint8_t kResident = 1, kIncoming = 2, kOutgoing = 4;
  ExpertCacheOptions o_;
  int top_k_, n_layers_, n_experts_;
  bool every_card_;
  std::vector<int> layer_card_;  // without every_card: the card of each MoE layer's experts, -1 for dense layers
  std::vector<uint8_t> moe_;
  std::vector<std::vector<int>> card_;  // the card of each resident expert, -1 otherwise
  std::vector<std::vector<uint8_t>> state_;
  std::vector<std::vector<int>> slot_;
  std::vector<std::vector<double>> prior_;   // per layer, sums to 1 over the experts
  std::vector<std::vector<double>> recent_;  // decayed picks
  std::vector<std::vector<uint64_t>> last_, last_other_;  // the histograms at the last tick
  bool have_last_ = false;
  std::vector<int> slots_;
  std::vector<std::vector<int>> free_;
  struct Releasing {
    uint64_t ticket;
    int card, slot;
  };
  std::vector<Releasing> releasing_;
  uint64_t picks_ = 0, picks_cards_ = 0, published_ = 0;
  double demand(int layer, int expert) const;
};

}  // namespace unholy::engine
