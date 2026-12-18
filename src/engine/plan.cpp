#include "engine/plan.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "rt/hip.hpp"

namespace unholy::engine {

std::vector<DeviceInfo> query_devices() {
  int n = 0;
  UH_CHECK(hipGetDeviceCount(&n));
  std::vector<DeviceInfo> out;
  for (int i = 0; i < n; ++i) {
    hipDeviceProp_t p{};
    UH_CHECK(hipGetDeviceProperties(&p, i));
    DeviceInfo d;
    d.id = i;
    d.arch = p.gcnArchName;
    if (auto c = d.arch.find(':'); c != std::string::npos) d.arch.resize(c);
    d.integrated = p.integrated != 0;
    rt::DeviceGuard g(i);
    UH_CHECK(hipMemGetInfo(&d.free_bytes, &d.total_bytes));
    out.push_back(d);
  }
  return out;
}

UsageProfile load_usage_profile(const std::string& path, int n_layers, int n_experts) {
  UsageProfile u(size_t(n_layers), std::vector<double>(size_t(n_experts), 1.0));
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open usage profile " + path);
  std::string line;
  while (std::getline(f, line)) {
    if (line.size() < 2 || line[0] != 'L') continue;
    std::istringstream ss(line.substr(1));
    int layer = -1;
    ss >> layer;
    if (layer < 0 || layer >= n_layers) continue;
    for (int e = 0; e < n_experts; ++e) {
      double v = 0;
      if (!(ss >> v)) break;
      u[size_t(layer)][size_t(e)] = v + 1.0;  // +1: never-seen experts keep a tiny non-zero weight
    }
  }
  return u;
}

std::vector<std::vector<uint64_t>> load_routing_counts(const std::string& path, int n_layers, int n_experts) {
  std::ifstream f(path);
  if (!f) return {};
  std::vector<std::vector<uint64_t>> c(size_t(n_layers), std::vector<uint64_t>(size_t(n_experts), 0));
  std::string line;
  while (std::getline(f, line)) {
    if (line.size() < 2 || line[0] != 'L') continue;
    std::istringstream ss(line.substr(1));
    int layer = -1;
    ss >> layer;
    if (layer < 0 || layer >= n_layers) continue;
    for (int e = 0; e < n_experts; ++e) {
      uint64_t v = 0;
      if (!(ss >> v)) break;
      c[size_t(layer)][size_t(e)] = v;
    }
  }
  return c;
}

UsageProfile mix_usage(const UsageProfile& u, const std::vector<std::vector<uint64_t>>& counts, double w) {
  UsageProfile out = u;
  for (size_t L = 0; L < out.size() && L < counts.size(); ++L) {
    double su = 0, sc = 0;
    for (double v : u[L]) su += v;
    for (uint64_t v : counts[L]) sc += double(v);
    if (su <= 0 || sc <= 0) continue;
    for (size_t e = 0; e < out[L].size() && e < counts[L].size(); ++e)
      out[L][e] = 1e6 * ((1 - w) * u[L][e] / su + w * double(counts[L][e]) / sc);
  }
  return out;
}

std::string format_usage_profile(const std::vector<std::vector<uint64_t>>& counts) {
  std::string s;
  for (size_t L = 0; L < counts.size(); ++L) {
    s += "L" + std::to_string(L);
    for (const uint64_t v : counts[L]) s += " " + std::to_string(v);
    s += "\n";
  }
  return s;
}

std::string Plan::summary() const {
  auto gb = [](size_t b) { return double(b) / 1e9; };
  std::ostringstream s;
  int first[2] = {-1, -1}, last[2] = {-1, -1};
  for (size_t L = 0; L < layer_card.size(); ++L) {
    const int k = layer_card[L];
    if (first[k] < 0) first[k] = int(L);
    last[k] = int(L);
  }
  char buf[512];
  for (int k = 0; k < 2; ++k) {
    size_t hot = 0;
    for (size_t L = 0; L < on_card.size(); ++L)
      for (size_t e = 0; e < on_card[L].size(); ++e)
        hot += tp2 ? expert_card[L][e] == k : layer_card[L] == k && on_card[L][e];
    char layers[64];
    if (tp2) std::snprintf(layers, sizeof layers, "every layer (TP2 half)");
    else std::snprintf(layers, sizeof layers, "layers %d-%d", first[k], last[k]);
    std::snprintf(buf, sizeof buf,
                  "card %d (dev %d): %s  dense %.2f GB  cache %.2f GB  scratch %.2f GB  hot experts %zu "
                  "(%.2f GB of %.2f GB budget)\n",
                  k, card[k], layers, gb(dense[k]), gb(cache[k]), gb(scratch[k]), hot, gb(experts[k]), gb(budget[k]));
    s << buf;
  }
  std::snprintf(buf, sizeof buf, "apu (dev %d): cold experts %.2f GB of %.2f GB free; predicted routing on cards %.1f%%\n",
                apu, gb(apu_experts), gb(apu_free), 100.0 * routed_on_cards);
  s << buf;
  if (snapshots > 0) {
    std::snprintf(buf, sizeof buf, "prefix snapshots: %d x %.3f GB pinned host (%.2f GB)\n", snapshots,
                  gb(snapshot_bytes), gb(snapshot_bytes * size_t(snapshots)));
    s << buf;
  }
  return s.str();
}

}  // namespace unholy::engine
