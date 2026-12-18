// unholy: the serving binary.
//
//   unholy plan  ...the same options: print the placement for the geometry without loading anything
//   unholy serve --model DIR [--exl3 DIR] [--profile FILE] [--host H] [--port P]
//                [--served-model-name NAME] [--max-num-seqs N] [--max-model-len N] [--kv-tokens N]
//                [--max-batch-tokens N] [--api-key KEY] [--http-threads N] [--max-tokens-default N]
//                [--snapshot-dir DIR --disk-snapshots N]
//
// The KV cache is one pool of --kv-tokens positions (pages of 256) shared by all requests, as in vLLM:
// a request takes pages as it grows, up to --max-model-len; --max-num-seqs caps the requests running at
// once (each holds ~17 MB of fixed state: the attention window and compressor rings). When the pool
// runs dry the newest request is preempted and recomputed later. Default pool: 2 x --max-model-len.
// (--max-slots, --max-seq and --num-pages are the older names of the same three settings.)
//
// Prefix caching keeps finished requests' pages in the pool until they are needed and --prefix-snapshots
// (default 128, ~7 MB of pinned host memory each; GLM: 32 of ~148 MB, as many as fit beside the APU's experts;
// 0 turns prefix caching off) slot-state snapshots at page boundaries, so a request that repeats an earlier
// one's prefix (the next turn of a chat, a shared system prompt) starts from the deepest matching boundary
// instead of position 0.
//
// --snapshot-dir DIR --disk-snapshots N (both or neither; off by default) add a disk tier for those snapshots: a
// preallocated file DIR/snapshots.bin of N snapshot slots (O_DIRECT; use the SATA array, not the NVMe; created and
// truncated at start, removed at exit). When fewer than two RAM snapshots are free the least recently used ones are
// written there and their RAM slots freed, so --prefix-snapshots can be small (the pinned RAM) and N large; a request
// whose deepest match is on disk reads it back (a few hundred ms for GLM's 148 MB) while the others keep running. An
// I/O error logs once and turns the tier off.
//
// --spec-drafts N (default 0: off) turns on speculative decoding with the checkpoint's DSpark drafter
// (its mtp.* stages: dense parts on card 1, ~10 GB of routed experts on the APU): each decode step
// verifies up to N drafted tokens (N <= 5) and keeps the ones the model would have produced.
// --spec-min-conf C: verify only the leading drafts whose confidence-head score is >= C (default 0.5: on
// short-context code and prose, 5 drafts at 0.5 gave 33.6 / 23.9 tok/s vs 30.0 / 19.1 verifying all).
// Hy4 flash: its DFly2 drafter (5 tokens per step; card 1); a draft's confidence is the product of the drafter's
// probabilities of it and the drafts before it, default 0.2 with NVFP4 experts and 0.4 with fp8 ones on the cards
// (2026-11-20, averaged over code, prose and reasoning prompts; NVFP4: product >= 0.15 / 0.3 / 0.4 45.7 / 45.6 / 43.1
// tok/s, each draft's own probability >= 0.7 / 0.5 / 0.3 / 0 ~44 / 42.7 / 42.6 / 42.4; fp8: product >= 0.2 / 0.4
// 31.6 / 34.9; 2026-12-02, fp8 on the cards and NVFP4 on the APU: 0.2 / 0.3 / 0.4 45.2 / 45.5 / 47.6).
//
// Prefill scheduling: decodes always go first; prefill chunks fill the rest of the step's token budget
// (--max-batch-tokens) in --prefill-order: `shortest` (default) packs the least remaining prompt first,
// so a continuation with a few hundred uncached tokens is not queued behind a long prefill (the oldest
// prefill keeps a quarter of each step); `fcfs` is arrival order, vLLM's default.
// --long-prefill-token-threshold N / --long-prefill-token-threshold-adaptive 1: vLLM's per-request cap
// (when more than one request is running or waiting; adaptive: never below budget / requests). Off.
// --decode-split 1: decoding requests go in two alternating steps, so the two cards work on different
// halves at once (default 0: every decoder in every step, as the 2026-10-12 build forms its steps; the
// split changes which rows share a step and with it their values).
// --exact 1: the 2026-10-12 build's outputs for the same steps (bit for bit). By default serve trades that
// for speed, with changes at the noise level (DECISIONS 2026-10-15): --reclaim-scratch 1 (plan the hot
// experts with the scratch this build allocates, ~0.9 GB more per card for experts, instead of that build's
// count), UNHOLY_MX_GEMV_TOKENS=64 (the experts' GEMVs for steps of up to 64 tokens: verify steps of several
// streams) and UNHOLY_DSPARK_WMMA_ATTN=1 (the drafter's attention on the WMMA kernel). Each can be set on its
// own (--reclaim-scratch 0, UNHOLY_MX_GEMV_TOKENS=8, UNHOLY_DSPARK_WMMA_ATTN=0). Other options with the same
// trade, off: --decode-split 1, UNHOLY_GEMV_ROWS=16 (slower than this build's GEMMs at 9-16 rows).
//
// Logging (stdout, so journald under systemd): a line per finished request (its tokens, queue time, time
// to first token, prefill and decode tok/s, draft acceptance) and, every --log-interval seconds (default
// 10; 0: off) while there is traffic, the engine's throughput, queue, KV pool use, prefix-cache hit rate
// and draft acceptance (rate, mean tokens per verify step, by draft position) over the interval.
//
// Sampling: a request's temperature / top_p / top_k / min_p / repetition_penalty, and for the ones it leaves out
// the --model directory's generation_config.json values, as vLLM's default --generation-config auto does (GLM-5.3-Flash:
// top_p 0.95; DSV4: temperature 1, top_p 1, the same as no file). Logged once at start.
//
// --model is the native checkpoint directory (config, tokenizer, dense weights); --exl3 the EXL3
// quant whose routed experts are used instead of the native MXFP4 ones. Placement comes from the
// planner (src/engine/plan.hpp) for the requested cache geometry.
#include <chrono>
#include <fstream>
#include <condition_variable>
#include <stop_token>
#include <csignal>
#include <sys/resource.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "engine/engine.hpp"
#include "engine/glm5_resident.hpp"
#include "engine/hy4_resident.hpp"
#include "engine/nemochonk_model.hpp"
#include "engine/plan.hpp"
#include "engine/resident.hpp"
#include "model/dsv4.hpp"
#include "model/family.hpp"
#include "model/nemochonk.hpp"
#include "model/safetensors.hpp"
#include "server/openai.hpp"
#include "text/chat.hpp"
#include "text/glm_chat.hpp"
#include "text/hy4_chat.hpp"
#include "text/nemochonk_chat.hpp"
#include "text/tokenizer.hpp"

#ifndef UNHOLY_DATA_DIR
#define UNHOLY_DATA_DIR "data"
#endif

using namespace unholy;

namespace {

int usage() {
  std::fprintf(stderr,
               "usage: unholy serve --model DIR [--exl3 DIR] [--profile FILE] [--host H] [--port P]\n"
               "                    [--served-model-name NAME] [--max-num-seqs N] [--max-model-len N] [--kv-tokens N]\n"
               "                    [--max-batch-tokens N] [--api-key KEY] [--http-threads N]\n"
               "                    [--max-tokens-default N] [--card-margin-gb G] [--prefix-snapshots N]\n"
               "                    [--snapshot-dir DIR --disk-snapshots N]\n"
               "                    [--spec-drafts N] [--spec-min-conf C] [--log-interval S]\n"
               "                    [--prefill-order shortest|fcfs] [--long-prefill-token-threshold N]\n"
               "                    [--long-prefill-token-threshold-adaptive 0|1] [--decode-split 0|1]\n"
               "                    [--reclaim-scratch 0|1] [--exact 0|1] [--engram DIR]\n"
               "                    [--experts-gguf FILE | --apu-experts-gguf FILE [--expert-cache N]] [--tp2 0|1]\n");
  return 2;
}

// Log lines are written whole under one lock, each prefixed with the local time.
std::mutex g_log_mu;

void log_line(const std::string& line) {
  const std::time_t t = std::time(nullptr);
  std::tm tm{};
  localtime_r(&t, &tm);
  char ts[16];
  std::strftime(ts, sizeof(ts), "%H:%M:%S", &tm);
  std::lock_guard lk(g_log_mu);
  std::printf("%s %s\n", ts, line.c_str());
  std::fflush(stdout);
}

std::string fmt(const char* f, auto... a) {
  char buf[256];
  std::snprintf(buf, sizeof(buf), f, a...);
  return buf;
}

std::string request_line(const engine::RequestLog& l) {
  std::string out = "request " + (l.tag.empty() ? std::to_string(l.id) : l.tag) + ": " +
                    engine::finish_reason_name(l.reason);
  if (!l.error.empty()) out += " (" + l.error + ")";
  out += fmt(" | prompt %d", l.prompt_tokens);
  if (l.cached_tokens > 0) out += fmt(" (%d cached)", l.cached_tokens);
  if (l.images > 0) out += fmt(", %d image%s", l.images, l.images > 1 ? "s" : "");
  out += fmt(", completion %d | queue %.2f s", l.completion_tokens, l.queue_s);
  if (l.ttft_s >= 0) {
    out += fmt(", ttft %.2f s", l.ttft_s);
    const int computed = l.prompt_tokens - l.cached_tokens;
    if (l.prefill_s > 0) out += fmt(", prefill %.1f tok/s", computed / l.prefill_s);
    if (l.completion_tokens > 1 && l.decode_s > 0)
      out += fmt(", decode %.1f tok/s", (l.completion_tokens - 1) / l.decode_s);
  }
  if (l.spec_drafted > 0)
    out += fmt(" | drafts %d/%d accepted (%.1f%%), %.2f tok/step", l.spec_accepted, l.spec_drafted,
               100.0 * l.spec_accepted / l.spec_drafted, 1.0 + double(l.spec_accepted) / l.spec_steps);
  if (l.preemptions > 0) out += fmt(" | preempted %d", l.preemptions);
  return out;
}

// The engine over the interval since `a` (vLLM's periodic stats line).
std::string engine_line(const engine::EngineStats& a, const engine::EngineStats& b, double dt, bool spec) {
  const auto d = [](uint64_t x, uint64_t y) { return double(y - x); };
  std::string out = fmt("engine: prompt %.1f tok/s, generation %.1f tok/s | running %d, waiting %d",
                        d(a.prefill_tokens, b.prefill_tokens) / dt, d(a.decode_tokens, b.decode_tokens) / dt,
                        b.running, b.waiting);
  const int used = b.total_pages - b.free_pages;
  out += fmt(" | kv %.1f%% (%d/%d pages, %d cached)", 100.0 * used / std::max(b.total_pages, 1), used, b.total_pages,
             b.cached_pages);
  if (b.prompt_tokens > a.prompt_tokens)
    out += fmt(" | prefix hit %.1f%%", 100.0 * d(a.cached_tokens, b.cached_tokens) / d(a.prompt_tokens, b.prompt_tokens));
  if (b.disk_slots > 0)
    out += fmt(" | snapshots %d unreferenced in RAM, %d/%d on disk, spilled %llu, disk hits %llu, read %.0f MB, written %.0f MB",
               b.free_snapshots, b.disk_snapshots, b.disk_slots, (unsigned long long)(b.spills - a.spills),
               (unsigned long long)(b.disk_hits - a.disk_hits), d(a.disk_read_bytes, b.disk_read_bytes) / 1e6,
               d(a.disk_write_bytes, b.disk_write_bytes) / 1e6);
  if (b.preemptions > a.preemptions) out += fmt(" | preempted %llu", (unsigned long long)(b.preemptions - a.preemptions));
  if (spec && b.spec_steps > a.spec_steps) {
    const double drafted = d(a.spec_drafted, b.spec_drafted), accepted = d(a.spec_accepted, b.spec_accepted);
    out += fmt(" | drafts accepted %.1f%%, %.2f tok/step, by position", drafted > 0 ? 100.0 * accepted / drafted : 0.0,
               1.0 + accepted / d(a.spec_steps, b.spec_steps));
    for (size_t j = 0; j < b.spec_pos_drafted.size(); ++j) {
      const double n = d(a.spec_pos_drafted[j], b.spec_pos_drafted[j]);
      if (n <= 0) break;
      out += fmt(" %.2f", d(a.spec_pos_accepted[j], b.spec_pos_accepted[j]) / n);
    }
  }
  return out;
}

// Everything the command line sets.
struct Options {
  std::string model_dir, exl3_dir, engram_dir, experts_gguf, apu_experts_gguf;
  std::string profile = std::string(UNHOLY_DATA_DIR) + "/expert_profile_unholy_mixed.txt";
  bool profile_set = false;  // --profile given (otherwise each family has its default)
  std::string routing_log;   // Hy4: --routing-log FILE (served routing counts, mixed into the placement)
  server::ServerConfig scfg;
  int max_slots = 8, max_seq = 65536, num_pages = 0, max_batch = 2048;
  bool max_batch_set = false;
  long long kv_tokens = 0;
  int prefix_snapshots = -1;  // -1: the model's default (DSV4 128, GLM 32)
  int expert_cache = 0;       // Hy4: --expert-cache N spare fp8 slots per card for the per-conversation expert cache
  bool tp2 = false;           // Hy4: --tp2 1, both cards on every layer (docs/PLAN-hy4-tp2.md)
  std::string snapshot_dir;
  int disk_snapshots = 0;
  int spec_drafts = 0;
  bool vision = true;
  float spec_min_conf = 0.5f;
  bool spec_min_conf_set = false, model_name_set = false;
  double card_margin_gb = 2.0;
  double log_interval = 10;
  engine::PrefillOrder prefill_order = engine::PrefillOrder::Shortest;
  int long_prefill_threshold = 0;
  bool long_prefill_adaptive = false;
  bool decode_split = false;
  int reclaim_scratch = -1;  // -1: !exact
  bool exact = false;
};

// The serving loop every model family shares: the engine over `model`, the periodic stats line, the OpenAI
// server (`extras` adds the family's server settings once the engine exists) and the signal thread.
// eos: the end-of-sequence tokens (empty: the tokenizer's EOS).
int run_server(engine::StepModel& model, const text::Tokenizer& tok, const text::ChatFormat& chat, Options& o,
               int max_seq, sigset_t sigs, const std::function<void(server::ServerConfig&)>& extras,
               const std::vector<int32_t>& eos = {}) {
  engine::EngineConfig ecfg;
  ecfg.max_batch_tokens = o.max_batch;
  ecfg.eos_id = eos.empty() ? tok.eos_id() : eos[0];
  if (eos.size() > 1) ecfg.eos_ids.assign(eos.begin() + 1, eos.end());
  ecfg.max_context = max_seq;
  ecfg.spec_drafts = o.spec_drafts;
  ecfg.spec_min_conf = o.spec_min_conf;
  ecfg.seed = uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
  ecfg.on_finish = [](const engine::RequestLog& l) { log_line(request_line(l)); };
  ecfg.prefill_order = o.prefill_order;
  ecfg.long_prefill_threshold = o.long_prefill_threshold;
  ecfg.long_prefill_adaptive = o.long_prefill_adaptive;
  ecfg.decode_split = o.decode_split;
  ecfg.snapshot_dir = o.snapshot_dir;
  ecfg.disk_snapshots = o.disk_snapshots;
  engine::Engine eng(model, ecfg);
  // Logs while there is traffic, plus the interval after it ends (throughput back to zero). A jthread
  // declared after the engine: stopped and joined before the engine goes away.
  std::jthread stats_thread;
  if (o.log_interval > 0) {
    stats_thread = std::jthread([&eng, log_interval = o.log_interval, spec = o.spec_drafts > 0](std::stop_token stop) {
      std::mutex m;
      std::condition_variable_any cv;
      auto prev = eng.stats();
      auto t_prev = std::chrono::steady_clock::now();
      bool was_active = false;
      for (;;) {
        {
          std::unique_lock lk(m);
          cv.wait_for(lk, stop, std::chrono::duration<double>(log_interval), [] { return false; });
        }
        if (stop.stop_requested()) return;
        const auto cur = eng.stats();
        const auto now = std::chrono::steady_clock::now();
        const bool active = cur.steps != prev.steps || cur.running > 0 || cur.waiting > 0;
        if (active || was_active)
          log_line(engine_line(prev, cur, std::chrono::duration<double>(now - t_prev).count(), spec));
        was_active = active;
        prev = cur;
        t_prev = now;
      }
    });
  }
  extras(o.scfg);
  server::OpenAIServer srv(eng, tok, chat, o.scfg);

  std::thread sig([&] {
    int s = 0;
    sigwait(&sigs, &s);
    std::printf("signal %d: stopping\n", s);
    std::fflush(stdout);
    srv.stop();
  });
  sig.detach();
  std::printf("serving %s on http://%s:%d\n", o.scfg.model_name.c_str(), o.scfg.host.c_str(), o.scfg.port);
  std::fflush(stdout);
  srv.run();
  return 0;
}

// DeepSeek-V4: the planner places the layers and experts, ResidentModel runs them, text::dsv4_chat_format().
int serve_dsv4(Options& o, std::unique_ptr<model::Checkpoint> ck, bool plan_only, sigset_t sigs) {
  const auto tok = text::Tokenizer::load(o.model_dir + "/tokenizer.json");
  std::unique_ptr<model::Checkpoint> xck;
  if (!o.exl3_dir.empty()) xck = model::Checkpoint::open(o.exl3_dir);
  const auto c = model::Dsv4Config::from_hf(ck->config());

  const int max_seq = (o.max_seq + model::kPageTokens - 1) / model::kPageTokens * model::kPageTokens;
  model::CacheGeometry geo;
  geo.max_slots = o.max_slots;
  geo.max_pages_per_seq = max_seq / model::kPageTokens;
  long long kv_tokens = o.kv_tokens;
  if (kv_tokens <= 0) kv_tokens = o.num_pages > 0 ? (long long)(o.num_pages) * model::kPageTokens : 2LL * max_seq;
  geo.num_pages = int((kv_tokens + model::kPageTokens - 1) / model::kPageTokens);

  engine::PlanInput pin;
  pin.cfg = &c;
  pin.dense = ck.get();
  pin.exl3 = xck.get();
  pin.usage = engine::load_usage_profile(o.profile, c.n_layers, c.n_experts);
  pin.geo = geo;
  pin.max_tokens = o.max_batch;
  pin.max_seq = max_seq;
  pin.dspark = o.spec_drafts > 0;
  const bool vision = o.vision && c.vision_layers > 0;
  pin.vision = vision;
  pin.reclaim_scratch = o.reclaim_scratch < 0 ? !o.exact : o.reclaim_scratch > 0;
  // A verify chunk wants logits for its token and every draft.
  pin.max_logit_rows = std::max(o.max_slots * (o.spec_drafts > 0 ? c.dspark_block + 1 : 1), 8);
  // VRAM left free on each card for the HIP runtime (kernel scratch, kernarg pools, staging). 2 GB: the
  // faults once blamed on headroom were c7 under the 230 W power cap (DECISIONS 2026-10-12); 2 GB moves
  // ~2 GB of experts off the APU, which three 512k requests + DSpark + the vision tower need.
  pin.card_margin = size_t(o.card_margin_gb * double(1ull << 30));
  if (plan_only) {
    std::printf("geometry: kv pool %lld tokens (%d pages), up to %d tokens per request, %d requests at once; step %d "
                "tokens; experts %s\n",
                (long long)(geo.num_pages) * model::kPageTokens, geo.num_pages, max_seq, o.max_slots, o.max_batch,
                xck ? "EXL3" : "native (MXFP4)");
    try {
      std::printf("%s", engine::make_plan(pin).summary().c_str());
    } catch (const std::exception& e) {
      std::printf("does not fit: %s\n", e.what());
      return 1;
    }
    return 0;
  }
  const auto plan = engine::make_plan(pin);
  std::printf("%s", plan.summary().c_str());
  std::fflush(stdout);

  const auto t0 = std::chrono::steady_clock::now();
  engine::ResidentModel model(c, *ck, xck.get(), plan, geo, o.max_batch, max_seq, pin.max_logit_rows,
                              o.prefix_snapshots < 0 ? 128 : o.prefix_snapshots, o.spec_drafts > 0, vision);
  std::printf("loaded in %.1f s; kv pool %lld tokens, up to %d per request, %d requests at once\n",
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
              (long long)(geo.num_pages) * model::kPageTokens, max_seq, o.max_slots);

  return run_server(model, tok, text::dsv4_chat_format(), o, max_seq, sigs, [&](server::ServerConfig& scfg) {
    if (model.has_vision()) {
      scfg.encode_image = [&model](const vision::Patches& p, const vision::ImageBlock& b, std::vector<uint16_t>& rows) {
        model.encode_image(p, b, rows);
      };
      scfg.image_token = tok.token_id("<｜deepseek_image｜>");
      scfg.vocab = c.vocab;
      scfg.vision = vision::VisionConfig{c.vision_patch, c.vision_downsample, c.vision_max_tokens, c.vision_min_pixels,
                                         c.vision_max_wh_ratio};
      if (scfg.image_token < 0) throw std::runtime_error("the tokenizer has no image placeholder token");
    }
    // Routing histogram of the traffic served so far, in the --profile format (for re-planning).
    scfg.extra_get.emplace_back("/unholy/routing_profile",
                                [&model] { return engine::format_usage_profile(model.routing_histogram()); });
    scfg.extra_post.emplace_back("/unholy/routing_profile/reset", [&model] {
      model.reset_routing_histogram();
      return std::string("ok\n");
    });
  });
}

// GLM-5.3-Flash, an EXL3 quant (build B, docs/PLAN-glm-dsv41.md): make_glm5_plan places the layers and experts,
// Glm5ResidentModel runs them, text::glm5_chat_format(). Prefix snapshots hold a slot's KDA states (~148 MB each,
// pinned host memory beside the APU's experts: as many of --prefix-snapshots as fit, default 32). Images when the
// checkpoint has its vision tower (vision.safetensors beside the quant) and --vision is on: up to the processor's
// 8000 tokens each.
int serve_glm5(Options& o, std::unique_ptr<model::Checkpoint> ck, bool plan_only, sigset_t sigs) {
  const auto tok = text::Tokenizer::load(o.model_dir + "/tokenizer.json");
  const auto c = model::Glm5Config::from_hf(ck->config());
  // MTP drafting proposes one token per step (--spec-drafts > 0: 1).
  const bool mtp = o.spec_drafts > 0 && c.n_mtp > 0;
  o.spec_drafts = mtp ? 1 : 0;
  if (o.prefix_snapshots < 0) o.prefix_snapshots = 32;
  if (!o.profile_set) o.profile = std::string(UNHOLY_DATA_DIR) + "/expert_profile_glm53_broad.txt";
  const auto vc = model::Glm5VisionConfig::from_hf(ck->config());
  const bool has_tower = ck->find("vision.patch_embed.proj.weight") != nullptr;
  if (o.vision && vc.depth > 0 && !has_tower)
    std::printf("no vision.safetensors beside the quant (tools/box/extract-glm-vision.py): images are refused\n");
  const int vision_tokens = o.vision && vc.depth > 0 && has_tower ? vision::GlmVisionConfig{}.max_tokens : 0;

  const int max_seq = (o.max_seq + model::kPageTokens - 1) / model::kPageTokens * model::kPageTokens;
  model::CacheGeometry geo;
  geo.max_slots = o.max_slots;
  geo.max_pages_per_seq = max_seq / model::kPageTokens;
  long long kv_tokens = o.kv_tokens;
  if (kv_tokens <= 0) kv_tokens = o.num_pages > 0 ? (long long)(o.num_pages) * model::kPageTokens : 2LL * max_seq;
  geo.num_pages = int((kv_tokens + model::kPageTokens - 1) / model::kPageTokens);

  engine::Glm5PlanInput pin;
  pin.cfg = &c;
  pin.ck = ck.get();
  pin.usage = engine::load_usage_profile(o.profile, c.n_layers, c.n_experts);
  pin.geo = geo;
  pin.max_tokens = o.max_batch;
  pin.max_seq = max_seq;
  pin.max_logit_rows = std::max(o.max_slots * (mtp ? 2 : 1), 8);  // a verify chunk wants its token's and its draft's
  pin.card_margin = size_t(o.card_margin_gb * double(1ull << 30));
  pin.mtp = mtp;
  pin.snapshots = o.prefix_snapshots;
  pin.vision = &vc;
  pin.vision_tokens = vision_tokens;
  if (plan_only) {
    std::printf("geometry: kv pool %lld tokens (%d pages), up to %d tokens per request, %d requests at once; step %d "
                "tokens; GLM-5.3-Flash EXL3%s%s\n",
                (long long)(geo.num_pages) * model::kPageTokens, geo.num_pages, max_seq, o.max_slots, o.max_batch,
                mtp ? ", MTP drafts" : "", vision_tokens > 0 ? ", vision" : "");
    try {
      std::printf("%s", engine::make_glm5_plan(pin).summary().c_str());
    } catch (const std::exception& e) {
      std::printf("does not fit: %s\n", e.what());
      return 1;
    }
    return 0;
  }
  const auto plan = engine::make_glm5_plan(pin);
  std::printf("%s", plan.summary().c_str());
  if (plan.snapshots < o.prefix_snapshots)
    std::printf("prefix snapshots: %d of %d fit beside the APU's experts\n", plan.snapshots,
                o.prefix_snapshots);
  std::fflush(stdout);
  const auto t0 = std::chrono::steady_clock::now();
  engine::Glm5ResidentModel model(c, *ck, plan, geo, o.max_batch, max_seq, pin.max_logit_rows, mtp, plan.snapshots,
                                  vision_tokens);
  std::printf("loaded in %.1f s; kv pool %lld tokens, up to %d per request, %d requests at once\n",
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
              (long long)(geo.num_pages) * model::kPageTokens, max_seq, o.max_slots);
  std::vector<int32_t> eos;
  for (const char* t : {"<|endoftext|>", "<|user|>", "<|observation|>"}) {
    const int32_t id = tok.token_id(t);
    if (id < 0) throw std::runtime_error(std::string("GLM tokenizer: no ") + t);
    eos.push_back(id);
  }
  return run_server(
      model, tok, text::glm5_chat_format(), o, max_seq, sigs,
      [&](server::ServerConfig& scfg) {
        scfg.extra_get.emplace_back("/unholy/routing_profile",
                                    [&model] { return engine::format_usage_profile(model.routing_histogram()); });
        scfg.extra_get.emplace_back("/unholy/routing_share", [&model] { return model.routing_share(); });
        if (model.has_vision()) {
          scfg.encode_glm_image = [&model](const vision::GlmPatches& p, std::vector<uint16_t>& rows) {
            model.encode_image(p, rows);
          };
          scfg.image_token = tok.token_id("<|image|>");
          if (scfg.image_token < 0) throw std::runtime_error("GLM tokenizer: no <|image|>");
          scfg.glm_vision = model.vision_config().preprocess(model.vision_tokens());
        }
        scfg.extra_post.emplace_back("/unholy/routing_profile/reset", [&model] {
          model.reset_routing_histogram();
          return std::string("ok\n");
        });
      },
      eos);
}

// Hy4 flash, the FP8 release (DESIGN.md, "Hy4 flash"): make_hy4_plan places the layers and experts, Hy4ResidentModel
// runs them, text::hy4_chat_format(). The Engram pack (tools/ref/hy4_engram_pack.py) from --engram (default: the
// model directory's sibling hy4-flash-engram). Prefix snapshots hold a slot's window rings (~18 MB). --experts-gguf
// FILE: the routed experts in NVFP4 from AngelSlim's SPARK-4Bit GGUF; --apu-experts-gguf FILE: only the APU's cold
// experts from it, the cards keeping the release's fp8 for theirs; with it, --expert-cache N: the per-conversation
// expert cache (N spare slots per card; engine/expert_cache.hpp), the cards' fp8 copies following the conversations
// served. --tp2 1: both cards on every layer, each with its half (docs/PLAN-hy4-tp2.md). --spec-drafts N: the DFly2
// drafter. Images
// (--vision, on by default): the vision tower on the APU, transformers' HYV4Flash processor layout. --routing-log FILE:
// the expert picks of the runs that used it are half of the placement (the other half --profile's), and this run
// adds its own every 10 minutes and at exit, so the hot experts follow the traffic over restarts.
// NemoChonk Nano (Mistral 5 Nano, docs/PLAN-nemochonk-nano.md) on the Strix Halo's GPU alone: the first gfx1151 device
// visible (run with HIP_VISIBLE_DEVICES limited to it beside radiance), the tekken tokenizer, Mistral's v15 chat format.
// Prefix snapshots hold a slot's GDP and conv state (~28 MB each, default 32).
int serve_nemochonk(Options& o, std::unique_ptr<model::Checkpoint> ck, bool plan_only, sigset_t sigs) {
  const auto tok = text::Tokenizer::load_tekken(o.model_dir + "/tekken.json");
  const auto c = model::NemoChonkConfig::from_params(ck->config());
  if (!o.model_name_set) o.scfg.model_name = "nemochonk-nano";
  // Prefill steps of 4096 tokens: twice the rows per routed expert (16k prompt: 1211 -> 1321 tok/s against 2048).
  if (!o.max_batch_set) o.max_batch = 4096;
  if (o.prefix_snapshots < 0) o.prefix_snapshots = 32;
  // MTP drafts: the checkpoint's one layer applied up to 3 deep (--spec-drafts N verifies up to N of them).
  const bool mtp = o.spec_drafts > 0 && ck->find("mtp_linear.weight") != nullptr;
  o.spec_drafts = mtp ? std::min(o.spec_drafts, 3) : 0;
  if (!o.spec_min_conf_set) o.spec_min_conf = 0.3f;
  if (o.disk_snapshots > 0) {
    std::printf("NemoChonk: no disk tier for its snapshots yet; --disk-snapshots ignored\n");
    o.disk_snapshots = 0;
  }
  engine::NemoChonkGeometry geo;
  geo.page_tokens = model::kPageTokens;
  geo.max_seq = (o.max_seq + geo.page_tokens - 1) / geo.page_tokens * geo.page_tokens;
  geo.max_slots = o.max_slots;
  geo.max_tokens = o.max_batch;
  geo.max_logit_rows = std::max(o.max_slots * (mtp ? 4 : 1), 8);
  geo.snapshots = o.prefix_snapshots;
  geo.mtp_drafts = mtp ? 3 : 0;
  geo.vision = o.vision;  // --vision (on by default): the Pixtral encoder on the APU when the checkpoint has one
  if (mtp) geo.draft_shortlist = std::string(UNHOLY_DATA_DIR) + "/nemochonk_draft_shortlist.txt";
  if (const char* e = std::getenv("UNHOLY_NEMOCHONK_SHORTLIST")) geo.draft_shortlist = e;  // "": the full head
  long long kv_tokens = o.kv_tokens;
  if (kv_tokens <= 0) kv_tokens = o.num_pages > 0 ? (long long)(o.num_pages) * geo.page_tokens : 2LL * geo.max_seq;
  geo.num_pages = int((kv_tokens + geo.page_tokens - 1) / geo.page_tokens);
  const double kv_gb = double(geo.num_pages) * geo.page_tokens * c.n_attn *
                       (kernels::kNcKvRowBytesBf16 + kernels::kNcIdxRowBytes) / 1e9;
  std::printf("geometry: kv pool %lld tokens (%d pages, %.1f GB), up to %d tokens per request, %d requests at once; "
              "step %d tokens; %d prefix snapshots\n",
              (long long)(geo.num_pages) * geo.page_tokens, geo.num_pages, kv_gb, geo.max_seq, o.max_slots,
              o.max_batch, geo.snapshots);
  if (plan_only) return 0;
  const auto t0 = std::chrono::steady_clock::now();
  engine::NemoChonkModel model(c, *ck, geo, engine::nemochonk_find_apu());
  std::printf("loaded %.1f GB of weights in %.1f s\n", double(model.weight_bytes()) / 1e9,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  if (mtp) std::printf("MTP drafts: up to %d per step verified (cumulative confidence >= %.2f)\n", o.spec_drafts,
                       o.spec_min_conf);
  std::fflush(stdout);
  if (model.has_vision())
    std::printf("images: up to %d x %d px (larger ones are scaled down)\n", c.vit_image_size, c.vit_image_size);
  std::fflush(stdout);
  return run_server(
      model, tok, text::nemochonk_chat_format(), o, geo.max_seq, sigs,
      [&model, &c](server::ServerConfig& scfg) {
        if (!model.has_vision()) return;
        scfg.encode_nemochonk_image = [&model](const vision::NemoChonkPixels& p, std::vector<uint16_t>& rows) {
          model.encode_image(p, rows);
        };
        scfg.image_token = c.image_token;
        scfg.image_break = c.image_break;
        scfg.image_end = c.image_end;
        scfg.nemochonk_vision = vision::NemoChonkVisionConfig{c.vit_patch, c.vit_merge, c.vit_image_size};
      },
      {c.eos});
}

int serve_hy4(Options& o, std::unique_ptr<model::Checkpoint> ck, bool plan_only, sigset_t sigs) {
  const auto tok = text::Tokenizer::load(o.model_dir + "/tokenizer.json");
  const auto c = model::Hy4Config::from_hf(ck->config());
  // DFly2 drafts 5 tokens per step (--spec-drafts N verifies up to N of them).
  const bool dfly = o.spec_drafts > 0 && model::hy4_has_dfly(*ck);
  o.spec_drafts = dfly ? std::min(o.spec_drafts, model::kHy4DraftTokens) : 0;
  if (!o.experts_gguf.empty() && !o.apu_experts_gguf.empty())
    throw std::runtime_error("--experts-gguf (every routed expert) or --apu-experts-gguf (the APU's), not both");
  const bool apu_only = !o.apu_experts_gguf.empty();
  const std::string& gguf = apu_only ? o.apu_experts_gguf : o.experts_gguf;
  // The drafts' cumulative probability (see the header): verifying a row costs more with fp8 experts on the cards
  // (fewer fit, more of the routing goes to the APU), so they verify fewer; with NVFP4 only on the APU as well.
  if (!o.spec_min_conf_set) o.spec_min_conf = o.experts_gguf.empty() ? 0.4f : 0.2f;
  if (!o.model_name_set) o.scfg.model_name = "hy4-flash";
  if (o.prefix_snapshots < 0) o.prefix_snapshots = 64;
  if (!o.profile_set) o.profile = std::string(UNHOLY_DATA_DIR) + "/expert_profile_hy4_mixed.txt";
  if (o.engram_dir.empty()) {
    std::string m = o.model_dir;
    while (m.size() > 1 && m.back() == '/') m.pop_back();
    o.engram_dir = m.substr(0, m.find_last_of('/') + 1) + "hy4-flash-engram";
  }
  const int max_seq = (o.max_seq + model::kPageTokens - 1) / model::kPageTokens * model::kPageTokens;
  model::CacheGeometry geo;
  geo.max_slots = o.max_slots;
  geo.max_pages_per_seq = max_seq / model::kPageTokens;
  long long kv_tokens = o.kv_tokens;
  if (kv_tokens <= 0) kv_tokens = o.num_pages > 0 ? (long long)(o.num_pages) * model::kPageTokens : 2LL * max_seq;
  geo.num_pages = int((kv_tokens + model::kPageTokens - 1) / model::kPageTokens);

  std::unique_ptr<model::Checkpoint> gk;  // NVFP4 experts from a GGUF build (AngelSlim's SPARK-4Bit)
  if (!gguf.empty()) gk = model::Checkpoint::open_gguf({gguf});
  engine::Hy4PlanInput pin;
  pin.cfg = &c;
  pin.ck = ck.get();
  pin.nvfp4 = bool(gk);
  pin.nvfp4_apu_only = apu_only;
  if (o.expert_cache > 0 && !apu_only) throw std::runtime_error("--expert-cache needs --apu-experts-gguf");
  pin.expert_cache_spares = o.expert_cache;
  pin.tp2 = o.tp2;
  const char* formats = !gk ? "FP8" : apu_only ? "FP8 on the cards, NVFP4 (GGUF) on the APU" : "NVFP4 (GGUF)";
  pin.usage = engine::load_usage_profile(o.profile, c.n_layers, c.n_experts);
  // --routing-log: the counts earlier runs saved, half of the placement; this run adds its own to the file.
  const auto logged = o.routing_log.empty() ? std::vector<std::vector<uint64_t>>{}
                                            : engine::load_routing_counts(o.routing_log, c.n_layers, c.n_experts);
  if (!logged.empty()) {
    pin.usage = engine::mix_usage(pin.usage, logged, 0.5);
    std::printf("routing log %s: half of the expert placement\n", o.routing_log.c_str());
  }
  pin.geo = geo;
  pin.max_tokens = o.max_batch;
  pin.max_seq = max_seq;
  pin.max_logit_rows = std::max(o.max_slots * (dfly ? model::kHy4DraftRows : 1), 8);
  pin.card_margin = size_t(o.card_margin_gb * double(1ull << 30));
  pin.snapshots = o.prefix_snapshots;
  pin.dfly = dfly;
  const bool vision = o.vision && model::Hy4VisionConfig::from_hf(ck->config()).depth > 0 &&
                      ck->find("vit.embeddings.patch_embedding.weight") != nullptr;
  pin.vision = vision;
  if (plan_only) {
    std::printf("geometry: kv pool %lld tokens (%d pages), up to %d tokens per request, %d requests at once; step %d "
                "tokens; Hy4 flash, %s experts\n",
                (long long)(geo.num_pages) * model::kPageTokens, geo.num_pages, max_seq, o.max_slots, o.max_batch,
                formats);
    try {
      std::printf("%s", engine::make_hy4_plan(pin).summary().c_str());
    } catch (const std::exception& e) {
      std::printf("does not fit: %s\n", e.what());
      return 1;
    }
    return 0;
  }
  const auto plan = engine::make_hy4_plan(pin);
  std::printf("%s", plan.summary().c_str());
  if (plan.snapshots < o.prefix_snapshots)
    std::printf("prefix snapshots: %d of %d fit beside the APU's experts\n", plan.snapshots, o.prefix_snapshots);
  std::printf("engram pack: %s\n", o.engram_dir.c_str());
  std::fflush(stdout);
  const auto t0 = std::chrono::steady_clock::now();
  if (gk) std::printf("routed experts: %s, NVFP4 from %s\n", formats, gguf.c_str());
  engine::Hy4ResidentModel model(c, *ck, o.engram_dir, plan, geo, o.max_batch, max_seq, pin.max_logit_rows,
                                 plan.snapshots, false, gk.get(), dfly, vision, apu_only, pin.expert_cache_spares);
  if (pin.expert_cache_spares > 0) {  // tuning: engine/expert_cache.hpp's UNHOLY_HY4_CACHE_* variables
    int tick_ms = 100;
    const auto co = engine::expert_cache_options_from_env(tick_ms);
    model.start_expert_cache(pin.usage, co, tick_ms);
    std::printf("expert cache: %d spare slots per card, up to %d swaps per card every %d ms, half-life %.0f tokens, "
                "prior %.0f tokens, margin %.2f + %.1f picks\n", pin.expert_cache_spares, co.max_swaps_per_tick,
                tick_ms, co.half_life_tokens, co.prior_tokens, co.margin, co.min_picks);
  }
  if (vision) std::printf("vision tower on the APU\n");
  if (dfly) std::printf("DFly2 drafts: %d per step verified\n", o.spec_drafts);
  std::printf("loaded in %.1f s; kv pool %lld tokens, up to %d per request, %d requests at once\n",
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
              (long long)(geo.num_pages) * model::kPageTokens, max_seq, o.max_slots);
  std::vector<int32_t> eos;
  const int32_t end = tok.token_id("<｜hy_end:opensource｜>");
  if (end < 0) throw std::runtime_error("Hy4 tokenizer: no <｜hy_end:opensource｜>");
  eos.push_back(end);
  if (c.eos != end) eos.push_back(c.eos);
  // --routing-log: the counts loaded at start plus this run's, saved every 10 minutes and at exit (atomically).
  std::mutex log_mu;
  const auto write_log = [&] {
    std::lock_guard lk(log_mu);
    auto h = model.routing_histogram();
    for (size_t L = 0; L < h.size() && L < logged.size(); ++L)
      for (size_t e = 0; e < h[L].size() && e < logged[L].size(); ++e) h[L][e] += logged[L][e];
    const std::string tmp = o.routing_log + ".tmp";
    {
      std::ofstream f(tmp, std::ios::trunc);
      f << "# unholy serve --routing-log: Hy4 flash expert picks per layer, summed over the runs that used this file\n"
        << engine::format_usage_profile(h);
      if (!f) return;
    }
    if (std::rename(tmp.c_str(), o.routing_log.c_str()) != 0) std::remove(tmp.c_str());
  };
  std::jthread logger;
  if (!o.routing_log.empty())
    logger = std::jthread([&](std::stop_token stop) {
      std::mutex m;
      std::condition_variable_any cv;
      std::unique_lock lk(m);
      for (;;) {  // (wait_for returns the predicate's false on a stop request too: test the token itself)
        cv.wait_for(lk, stop, std::chrono::minutes(10), [] { return false; });
        if (stop.stop_requested()) break;
        write_log();
      }
    });
  const int rc = run_server(
      model, tok, text::hy4_chat_format(), o, max_seq, sigs,
      [&](server::ServerConfig& scfg) {
        scfg.extra_get.emplace_back("/unholy/routing_profile",
                                    [&model] { return engine::format_usage_profile(model.routing_histogram()); });
        scfg.extra_get.emplace_back("/unholy/routing_share", [&model] { return model.routing_share(); });
        scfg.extra_post.emplace_back("/unholy/routing_profile/reset", [&model] {
          model.reset_routing_histogram();
          return std::string("ok\n");
        });
        if (model.has_vision()) {
          scfg.encode_hy4_image = [&model](const vision::Hy4Patches& p, std::vector<uint16_t>& rows) {
            model.encode_image(p, rows);
          };
          scfg.image_token = c.image_token;
          if (scfg.image_token < 0) throw std::runtime_error("Hy4 config: no image_token_id");
        }
      },
      eos);
  if (logger.joinable()) {
    logger.request_stop();
    logger.join();
  }
  if (!o.routing_log.empty()) write_log();
  return rc;
}

int serve(int argc, char** argv, bool plan_only) {
  Options o;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (i + 1 >= argc) return usage();
    const std::string v = argv[++i];
    if (a == "--model") o.model_dir = v;
    else if (a == "--exl3") o.exl3_dir = v;
    else if (a == "--engram") o.engram_dir = v;
    else if (a == "--experts-gguf") o.experts_gguf = v;
    else if (a == "--apu-experts-gguf") o.apu_experts_gguf = v;
    else if (a == "--expert-cache") o.expert_cache = std::stoi(v);
    else if (a == "--tp2") o.tp2 = v != "0" && v != "off" && v != "false";
    else if (a == "--profile") o.profile = v, o.profile_set = true;
    else if (a == "--routing-log") o.routing_log = v;
    else if (a == "--host") o.scfg.host = v;
    else if (a == "--port") o.scfg.port = std::stoi(v);
    else if (a == "--served-model-name") o.scfg.model_name = v, o.model_name_set = true;
    else if (a == "--api-key") o.scfg.api_key = v;
    else if (a == "--http-threads") o.scfg.threads = std::stoi(v);
    else if (a == "--max-tokens-default") o.scfg.default_max_tokens = std::stoi(v);
    else if (a == "--max-num-seqs" || a == "--max-slots") o.max_slots = std::stoi(v);
    else if (a == "--max-model-len" || a == "--max-seq") o.max_seq = std::stoi(v);
    else if (a == "--kv-tokens") o.kv_tokens = std::stoll(v);
    else if (a == "--prefix-snapshots") o.prefix_snapshots = std::stoi(v);
    else if (a == "--snapshot-dir") o.snapshot_dir = v;
    else if (a == "--disk-snapshots") o.disk_snapshots = std::stoi(v);
    else if (a == "--spec-drafts") o.spec_drafts = std::stoi(v);
    else if (a == "--vision") o.vision = v != "0" && v != "off" && v != "false";
    else if (a == "--spec-min-conf") o.spec_min_conf = std::stof(v), o.spec_min_conf_set = true;
    else if (a == "--num-pages") o.num_pages = std::stoi(v);
    else if (a == "--max-batch-tokens") o.max_batch = std::stoi(v), o.max_batch_set = true;
    else if (a == "--card-margin-gb") o.card_margin_gb = std::stod(v);
    else if (a == "--log-interval") o.log_interval = std::stod(v);
    else if (a == "--prefill-order") {
      if (v == "shortest") o.prefill_order = engine::PrefillOrder::Shortest;
      else if (v == "fcfs") o.prefill_order = engine::PrefillOrder::Fcfs;
      else return usage();
    } else if (a == "--long-prefill-token-threshold") o.long_prefill_threshold = std::stoi(v);
    else if (a == "--long-prefill-token-threshold-adaptive") o.long_prefill_adaptive = v != "0" && v != "off" && v != "false";
    else if (a == "--decode-split") o.decode_split = v != "0" && v != "off" && v != "false";
    else if (a == "--reclaim-scratch") o.reclaim_scratch = v != "0" && v != "off" && v != "false";
    else if (a == "--exact") o.exact = v != "0" && v != "off" && v != "false";
    else return usage();
  }
  if (o.model_dir.empty() || o.snapshot_dir.empty() != (o.disk_snapshots <= 0)) return usage();
  // The kernel options of the default (not --exact) trade; an explicit environment setting wins. Before
  // anything reads them (they are read once).
  if (!o.exact) {
    setenv("UNHOLY_MX_GEMV_TOKENS", "64", 0);
    setenv("UNHOLY_DSPARK_WMMA_ATTN", "1", 0);
  }
  if (o.scfg.api_key.empty())
    if (const char* k = std::getenv("UNHOLY_API_KEY")) o.scfg.api_key = k;

  // Block SIGINT/SIGTERM in every thread; one thread waits for them and stops the server.
  sigset_t sigs;
  sigemptyset(&sigs);
  sigaddset(&sigs, SIGINT);
  sigaddset(&sigs, SIGTERM);
  pthread_sigmask(SIG_BLOCK, &sigs, nullptr);

  // Side files of GLM quants: exllamav3 keeps the MTP layer in mtp.safetensors; vision.safetensors holds the release's
  // bf16 vision tower (tools/box/extract-glm-vision.py).
  auto ck = model::Checkpoint::open(o.model_dir, {"mtp.safetensors", "vision.safetensors"});
  if (!plan_only) {
    std::string taken;
    o.scfg.sampling = server::generation_config_defaults(o.model_dir, taken);
    std::printf("sampling defaults for requests that omit them: %s\n",
                taken.empty() ? "temperature 1, top_p 1 (no generation_config.json values)"
                              : (taken + " (generation_config.json)").c_str());
  }
  switch (model::detect_family(ck->config())) {
    case model::Family::Dsv4:
      return serve_dsv4(o, std::move(ck), plan_only, sigs);
    case model::Family::Glm5Next:
      return serve_glm5(o, std::move(ck), plan_only, sigs);
    case model::Family::Hy4Flash:
      return serve_hy4(o, std::move(ck), plan_only, sigs);
    case model::Family::NemoChonk:
      return serve_nemochonk(o, std::move(ck), plan_only, sigs);
  }
  return 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return usage();
  {  // every file descriptor the hard limit allows: each loader keeps two per checkpoint shard open (Hy4: 148 shards;
     // the expert cache's fillers add two loaders), past the soft limit's usual 1024
    rlimit r{};
    if (getrlimit(RLIMIT_NOFILE, &r) == 0 && r.rlim_cur < r.rlim_max) {
      r.rlim_cur = r.rlim_max;
      (void)setrlimit(RLIMIT_NOFILE, &r);
    }
  }
  try {
    if (!std::strcmp(argv[1], "serve")) return serve(argc, argv, false);
    if (!std::strcmp(argv[1], "plan")) return serve(argc, argv, true);  // placement only, nothing loaded
    return usage();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
