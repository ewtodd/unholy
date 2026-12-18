// Placement: which device holds what (Hy4 flash's planner, engine/hy4_resident.hpp make_hy4_plan, fills a Plan).
//
// Layers are split across the two cards (pipeline); every layer's dense weights, caches and the
// layer's hot routed experts live on its card; the remaining (cold) experts live on the APU, which
// computes them. Hot experts are chosen greedily by measured routing frequency, which maximises the
// routing mass served from VRAM for the bytes available. Here: the devices, the routing profiles, the Plan.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "model/safetensors.hpp"
#include "model/types.hpp"

namespace unholy::engine {

struct DeviceInfo {
  int id = 0;
  std::string arch;
  bool integrated = false;
  size_t free_bytes = 0, total_bytes = 0;
};
std::vector<DeviceInfo> query_devices();

// Routing frequency per [layer][expert] (any scale; normalised per layer by the planner).
using UsageProfile = std::vector<std::vector<double>>;
// "L<n> c0 c1 ... c255" lines (dsv4-engine's expert_profile.txt format, and ours).
UsageProfile load_usage_profile(const std::string& path, int n_layers, int n_experts);
// Counts [layer][expert] in that format.
std::string format_usage_profile(const std::vector<std::vector<uint64_t>>& counts);
// Routing counts saved in that format (a served model's histogram, --routing-log); empty when the file is missing.
std::vector<std::vector<uint64_t>> load_routing_counts(const std::string& path, int n_layers, int n_experts);
// (1 - w) * u + w * counts, each normalised per layer (layers without counts keep u).
UsageProfile mix_usage(const UsageProfile& u, const std::vector<std::vector<uint64_t>>& counts, double w);

struct Plan {
  int card[2] = {-1, -1};
  int apu = -1;
  std::vector<int> layer_card;               // [layer] -> 0 / 1 (TP2: the card that sends the layer's APU half)
  std::vector<std::vector<uint8_t>> on_card;  // [layer][expert] 1 = on the layer's card (TP2: on either card)
  bool tp2 = false;                           // Hy4 TP2: every layer on both cards (docs/PLAN-hy4-tp2.md)
  std::vector<std::vector<int8_t>> expert_card;  // TP2: [layer][expert] the card holding it, -1 none
  size_t dense[2] = {0, 0}, cache[2] = {0, 0}, scratch[2] = {0, 0}, experts[2] = {0, 0}, budget[2] = {0, 0};
  size_t apu_experts = 0, apu_free = 0;
  double routed_on_cards = 0;  // predicted share of routing served by card-resident experts
  int snapshots = 0;           // prefix snapshots that fit beside the APU's share (of those asked for)
  size_t snapshot_bytes = 0;   // pinned host bytes of each
  std::string summary() const;
};

}  // namespace unholy::engine
