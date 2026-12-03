// unholy-curve: prefill and decode rates as a function of context depth, one sequence.
//
// Prefills --ctx tokens in --chunk-token steps (up to the model's in-flight depth submitted ahead) and
// prints each chunk's marginal rate: chunk tokens / (its completion time - the previous chunk's). At
// each --probe depth it drains the pipeline and times --decode-steps teacher-forced decode steps that
// continue the sequence, then resumes the prefill. Token ids cycle through --ids (raw int32 file).
//
//   unholy-curve --model DIR [--exl3 DIR] --profile FILE --ids FILE [--ctx 524288] [--chunk 4096]
//                [--probes 4096,32768,131072,524288] [--decode-steps 8] [--every 8] [--out FILE]
//                [--decode-tokens 1,2,4,8]
//   Hy4 flash also: [--engram DIR] [--experts-gguf F | --apu-experts-gguf F [--expert-cache N]] [--routing-log F]
//                   [--card-margin-gb G] [--tp2 0|1]
//
// --out FILE: every decode step's logits (fp32, in order), for comparing builds.
// --decode-tokens: the probes' steps take K consecutive tokens each (logits for all K: what a speculative verify
// step costs, without the drafter), one set of --decode-steps steps per K (default 1).
// Hy4 flash: --apu-experts-gguf / --experts-gguf, --routing-log (mixed into --profile as serve does) and
// --card-margin-gb (11.8: the cards' expert room beside serve's 1M-token pool) place the experts as production does;
// --expert-cache N runs the per-conversation expert cache through the curve (its stats at the end).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <deque>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "engine/glm5_resident.hpp"
#include "engine/hy4_resident.hpp"
#include "engine/plan.hpp"
#include "engine/resident.hpp"
#include "model/dsv4.hpp"
#include "model/family.hpp"
#include "model/glm5.hpp"
#include "model/hy4.hpp"
#include "model/safetensors.hpp"

using namespace unholy;
using clk = std::chrono::steady_clock;

int main(int argc, char** argv) {
  std::string model_dir = "/scratch/dsv4-ve", exl3_dir, profile, ids_path, out_path;
  std::string engram_dir, experts_gguf, apu_experts_gguf, routing_log;  // Hy4 flash
  int expert_cache = 0;
  double card_margin_gb = 2.0;
  bool tp2 = false;
  std::vector<int> probes = {4096, 32768, 131072, 524288}, step_tokens = {1};
  int ctx = 524288, chunk = 4096, dsteps = 8, every = 8;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--model") model_dir = v;
    else if (a == "--exl3") exl3_dir = v;
    else if (a == "--profile") profile = v;
    else if (a == "--ids") ids_path = v;
    else if (a == "--ctx") ctx = std::stoi(v);
    else if (a == "--chunk") chunk = std::stoi(v);
    else if (a == "--decode-steps") dsteps = std::stoi(v);
    else if (a == "--out") out_path = v;
    else if (a == "--every") every = std::stoi(v);  // print every N-th chunk (and all probes)
    else if (a == "--engram") engram_dir = v;
    else if (a == "--experts-gguf") experts_gguf = v;
    else if (a == "--apu-experts-gguf") apu_experts_gguf = v;
    else if (a == "--routing-log") routing_log = v;
    else if (a == "--expert-cache") expert_cache = std::stoi(v);
    else if (a == "--card-margin-gb") card_margin_gb = std::stod(v);
    else if (a == "--tp2") tp2 = v != "0";
    else if (a == "--probes" || a == "--decode-tokens") {
      auto& list = a == "--probes" ? probes : step_tokens;
      list.clear();
      std::stringstream ss(v);
      for (std::string t; std::getline(ss, t, ',');) list.push_back(std::stoi(t));
    } else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 2;
    }
  }
  try {
    auto ck = model::Checkpoint::open(model_dir);
    std::unique_ptr<model::Checkpoint> xck;
    if (!exl3_dir.empty()) xck = model::Checkpoint::open(exl3_dir);
    int per_probe = 0;
    for (const int k : step_tokens) per_probe += k * dsteps;
    const int extra = int(probes.size()) * per_probe + 16;
    const int max_seq = (ctx + extra + model::kPageTokens - 1) / model::kPageTokens * model::kPageTokens;
    model::CacheGeometry geo{1, max_seq / model::kPageTokens, max_seq / model::kPageTokens};
    // The model by checkpoint family (configs outlive the model: it keeps a reference).
    std::unique_ptr<model::Dsv4Config> dc;
    std::unique_ptr<model::Glm5Config> gc;
    std::unique_ptr<model::Hy4Config> hc;
    std::unique_ptr<model::Checkpoint> gguf;
    engine::Hy4ResidentModel* hy4 = nullptr;  // owned by model_ptr
    std::unique_ptr<engine::StepModel> model_ptr;
    const auto t_load = clk::now();
    const model::Family family = model::detect_family(ck->config());
    if (family == model::Family::Hy4Flash) {
      hc = std::make_unique<model::Hy4Config>(model::Hy4Config::from_hf(ck->config()));
      if (!experts_gguf.empty() && !apu_experts_gguf.empty())
        throw std::runtime_error("--experts-gguf or --apu-experts-gguf, not both");
      const bool apu_only = !apu_experts_gguf.empty();
      const std::string& gguf_path = apu_only ? apu_experts_gguf : experts_gguf;
      if (!gguf_path.empty()) gguf = model::Checkpoint::open_gguf({gguf_path});
      if (engram_dir.empty()) {  // serve's default: the model directory's sibling
        std::string d = model_dir;
        while (d.size() > 1 && d.back() == '/') d.pop_back();
        engram_dir = d.substr(0, d.find_last_of('/') + 1) + "hy4-flash-engram";
      }
      engine::Hy4PlanInput pin;
      pin.cfg = hc.get();
      pin.ck = ck.get();
      pin.usage = engine::load_usage_profile(profile, hc->n_layers, hc->n_experts);
      if (!routing_log.empty())
        pin.usage =
            engine::mix_usage(pin.usage, engine::load_routing_counts(routing_log, hc->n_layers, hc->n_experts), 0.5);
      pin.geo = geo;
      pin.max_tokens = chunk;
      pin.max_seq = max_seq;
      pin.max_logit_rows = 8;
      pin.card_margin = size_t(card_margin_gb * double(1ull << 30));
      pin.nvfp4 = bool(gguf);
      pin.nvfp4_apu_only = apu_only;
      pin.expert_cache_spares = expert_cache;
      pin.tp2 = tp2;
      const auto plan = engine::make_hy4_plan(pin);
      std::printf("%s", plan.summary().c_str());
      auto hm = std::make_unique<engine::Hy4ResidentModel>(*hc, *ck, engram_dir, plan, geo, chunk, max_seq, 8, 0, false,
                                                           gguf.get(), false, false, apu_only, expert_cache);
      hy4 = hm.get();
      model_ptr = std::move(hm);
      if (expert_cache > 0) {
        int tick_ms = 100;
        hy4->start_expert_cache(pin.usage, engine::expert_cache_options_from_env(tick_ms), tick_ms);
      }
      std::printf("Hy4 flash: experts %s%s\n",
                  !gguf ? "fp8" : apu_only ? "fp8 on the cards, NVFP4 on the APU" : "NVFP4",
                  expert_cache > 0 ? ", expert cache on" : "");
    } else if (family == model::Family::Glm5Next) {
      gc = std::make_unique<model::Glm5Config>(model::Glm5Config::from_hf(ck->config()));
      engine::Glm5PlanInput pin;
      pin.cfg = gc.get();
      pin.ck = ck.get();
      pin.usage = engine::load_usage_profile(profile, gc->n_layers, gc->n_experts);
      pin.geo = geo;
      pin.max_tokens = chunk;
      pin.max_seq = max_seq;
      pin.max_logit_rows = 8;
      const auto plan = engine::make_glm5_plan(pin);
      std::printf("%s", plan.summary().c_str());
      model_ptr = std::make_unique<engine::Glm5ResidentModel>(*gc, *ck, plan, geo, chunk, max_seq, 8);
    } else {
      dc = std::make_unique<model::Dsv4Config>(model::Dsv4Config::from_hf(ck->config()));
      const auto& c = *dc;
      engine::PlanInput pin;
      pin.cfg = &c;
      pin.dense = ck.get();
      pin.exl3 = xck.get();
      pin.usage = engine::load_usage_profile(profile, c.n_layers, c.n_experts);
      pin.geo = geo;
      pin.max_tokens = chunk;
      pin.max_seq = max_seq;
      pin.max_logit_rows = 8;
      const auto plan = engine::make_plan(pin);
      std::printf("%s", plan.summary().c_str());
      model_ptr = std::make_unique<engine::ResidentModel>(c, *ck, xck.get(), plan, geo, chunk, max_seq, 8);
    }
    engine::StepModel& m = *model_ptr;
    std::printf("experts %s; loaded in %.1f s; in-flight depth %d\n",
                hy4 ? "as above" : gc || xck ? "EXL3" : "native MXFP4",
                std::chrono::duration<double>(clk::now() - t_load).count(), m.max_inflight());
    std::fflush(stdout);
    std::vector<int32_t> tables(static_cast<size_t>(geo.max_pages_per_seq));
    for (size_t i = 0; i < tables.size(); ++i) tables[i] = int32_t(i);
    m.set_block_tables(tables);

    std::vector<int32_t> pool;
    {
      std::ifstream f(ids_path, std::ios::binary);
      int32_t x;
      while (f.read(reinterpret_cast<char*>(&x), 4)) pool.push_back(x);
      if (pool.empty()) throw std::runtime_error("no token ids in " + ids_path);
    }
    std::vector<float> logits;
    std::ofstream out;
    if (!out_path.empty()) out.open(out_path, std::ios::binary);
    std::deque<std::pair<uint64_t, int>> flying;  // (ticket, chunk end depth)
    int pos = 0, chunks_done = 0, depth_done = 0;
    clk::time_point last = clk::now();
    size_t next_probe = 0;
    double step1_ms = 0;  // the probe's median one-token step (ratios for multi-token steps)
    const auto t_start = last;
    double prefill_s = 0;
    int prefill_tokens = 0;
    std::printf("%10s %10s %12s\n", "depth", "chunk_ms", "prefill_tok/s");
    const auto complete = [&]() {
      m.wait(flying.front().first, logits);
      const auto now = clk::now();
      const double s = std::chrono::duration<double>(now - last).count();
      const int end = flying.front().second, n = end - depth_done;
      prefill_s += s;
      prefill_tokens += n;
      last = now;
      depth_done = end;
      flying.pop_front();
      if (++chunks_done % every == 0 || end >= ctx)
        std::printf("%10d %10.0f %12.0f\n", end, s * 1e3, n / s), std::fflush(stdout);
    };
    while (pos < ctx) {
      const int n = std::min(chunk, ctx - pos);
      engine::StepInput in;
      in.chunks = {{0, pos, n, 0}};
      for (int k = 0; k < n; ++k) {
        in.ids.push_back(pool[size_t(pos + k) % pool.size()]);
        in.pos.push_back(pos + k);
      }
      in.logit_rows = {n - 1};
      if (int(flying.size()) >= m.max_inflight()) complete();
      flying.push_back({m.submit(in), pos + n});
      pos += n;
      if (next_probe < probes.size() && pos >= probes[next_probe]) {
        while (!flying.empty()) complete();
        for (const int K : step_tokens) {
          std::vector<double> ts, subs;  // step times; the host's share submitting them
          for (int st = 0; st < dsteps; ++st) {
            engine::StepInput d;
            d.chunks = {{0, pos, K, 0}};
            for (int k = 0; k < K; ++k) {
              d.ids.push_back(pool[size_t(pos + k) % pool.size()]);
              d.pos.push_back(pos + k);
              d.logit_rows.push_back(k);
            }
            const auto t0 = clk::now();
            const uint64_t ticket = m.submit(d);
            subs.push_back(std::chrono::duration<double, std::milli>(clk::now() - t0).count());
            m.wait(ticket, logits);
            if (out) out.write(reinterpret_cast<const char*>(logits.data()), std::streamsize(logits.size() * 4));
            ts.push_back(std::chrono::duration<double, std::milli>(clk::now() - t0).count());
            pos += K;
          }
          std::sort(ts.begin(), ts.end());
          std::sort(subs.begin(), subs.end());
          if (K == 1)
            std::printf("decode at depth %d: median %.1f ms/token (%.1f tok/s), min %.1f, max %.1f; submit %.1f ms\n",
                        pos, ts[ts.size() / 2], 1e3 / ts[ts.size() / 2], ts.front(), ts.back(), subs[subs.size() / 2]);
          else
            std::printf("decode at depth %d, %d tokens per step: median %.1f ms/step (%.2fx one token's step), "
                        "min %.1f, max %.1f; submit %.1f ms\n",
                        pos, K, ts[ts.size() / 2], ts[ts.size() / 2] / std::max(step1_ms, 1e-9), ts.front(), ts.back(),
                        subs[subs.size() / 2]);
          if (K == 1) step1_ms = ts[ts.size() / 2];
          std::fflush(stdout);
        }
        depth_done = pos;
        last = clk::now();
        ++next_probe;
      }
    }
    while (!flying.empty()) complete();
    std::printf("prefill %d tokens in %.1f s: %.0f tok/s average (wall %.1f s incl. decode probes)\n", prefill_tokens,
                prefill_s, prefill_tokens / prefill_s, std::chrono::duration<double>(clk::now() - t_start).count());
    if (hy4) std::printf("%s", hy4->expert_cache_stats().c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
