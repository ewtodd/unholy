// unholy-nemochonk-test: NemoChonk Nano on one device (engine/nemochonk_model.hpp) against the oracle
// (tools/ref/nemochonk_oracle/run.py): the oracle's ids as prefill steps of --chunk tokens, the last --decode of them
// as one-token steps, every position's logits compared with the oracle's by KL and top-1 (streamed, one step at a
// time), plus the model's own NLL and top-1 against the next id.
//
//   unholy-nemochonk-test --model DIR --oracle DIR [--chunk 512] [--decode 8] [--slots N] [--device D] [--out F]
//
// --slots N runs the sequence in slot N - 1 (its pages after the earlier slots'). --device: a HIP device id; default
// the first gfx1151 (the Strix Halo's GPU). Run with HIP_VISIBLE_DEVICES limited to it when the cards are serving.
//
// --spec G: MTP drafting: the oracle's prompt, then G tokens of greedy decoding twice, one token per step and with
// the 3 drafts verified in one chunk (the rejected ones rolled back); the two continuations should agree (up to
// near-ties flipped by the different step shapes). Reports the accepted drafts per step and both speeds.
//
// --bench N: a timing run instead, as serving steps it: the first N of the oracle's ids file as prefill chunks of
// --chunk tokens with logits for each chunk's last row only (prefill tok/s per chunk), then --decode greedy
// one-token steps (ms per token). No comparison.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "engine/nemochonk_model.hpp"
#include "gufo/json.hpp"
#include "model/nemochonk.hpp"
#include "model/safetensors.hpp"
#include "rt/hip.hpp"

using namespace unholy;

namespace {

std::string read_text(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + p);
  std::ostringstream s;
  s << f.rdbuf();
  return s.str();
}

int find_apu() {
  int n = 0;
  UH_CHECK(hipGetDeviceCount(&n));
  for (int d = 0; d < n; ++d) {
    hipDeviceProp_t p;
    UH_CHECK(hipGetDeviceProperties(&p, d));
    if (std::strncmp(p.gcnArchName, "gfx1151", 7) == 0) return d;
  }
  throw std::runtime_error("no gfx1151 device (pass --device)");
}

struct Row {  // log-softmax helpers over one row
  double max = -1e300, lse = 0;
  int arg = 0;
  void of(const float* x, int V) {
    max = -1e300;
    for (int v = 0; v < V; ++v)
      if (x[v] > max) max = x[v], arg = v;
    double z = 0;
    for (int v = 0; v < V; ++v) z += std::exp(double(x[v]) - max);
    lse = std::log(z) + max;
  }
};

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir = "/scratch/models/nemochonk-nano-95b-a7b-preview", oracle, out_path,
              shortlist = "data/nemochonk_draft_shortlist.txt";
  int chunk = 512, decode = 8, slots = 1, device = -1, bench = 0, spec = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
      return argv[++i];
    };
    if (a == "--model") model_dir = next();
    else if (a == "--oracle") oracle = next();
    else if (a == "--chunk") chunk = std::stoi(next());
    else if (a == "--decode") decode = std::stoi(next());
    else if (a == "--slots") slots = std::stoi(next());
    else if (a == "--device") device = std::stoi(next());
    else if (a == "--out") out_path = next();
    else if (a == "--bench") bench = std::stoi(next());
    else if (a == "--spec") spec = std::stoi(next());
    else if (a == "--shortlist") shortlist = next();  // "": the full head
    else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 2;
    }
  }
  try {
    if (oracle.empty()) throw std::runtime_error("--oracle DIR");
    const auto meta = gufo::json::parse(read_text(oracle + "/meta.json"));
    const int S = bench > 0 ? bench : int(meta.find("S")->as_double());
    std::vector<int32_t> ids;
    {
      std::ifstream f(meta.find("ids")->get_str(), std::ios::binary);
      std::vector<uint32_t> raw(size_t(S) + 1);
      f.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size() * 4));
      if (f.gcount() < std::streamsize(size_t(S) * 4)) throw std::runtime_error("ids file shorter than S");
      ids.assign(raw.begin(), raw.end());
    }
    if (bench <= 0) decode = std::clamp(decode, 0, S - 1);
    const int P = bench > 0 ? S : S - decode;

    auto ck = model::Checkpoint::open(model_dir);
    const auto c = model::NemoChonkConfig::from_params(ck->config());
    if (device < 0) device = find_apu();
    engine::NemoChonkGeometry geo;
    geo.max_tokens = chunk;
    geo.max_logit_rows = bench > 0 || spec > 0 ? 8 : chunk;
    geo.mtp_drafts = spec > 0 ? 3 : 0;
    if (spec > 0) geo.draft_shortlist = shortlist;
    geo.max_slots = slots;
    geo.page_tokens = 64;
    geo.max_seq = (S + (bench > 0 ? decode : 0) + (spec > 0 ? spec + 8 : 0) + 63) / 64 * 64;
    const int pps = geo.max_seq / geo.page_tokens;
    geo.num_pages = pps * slots;
    const auto tl = std::chrono::steady_clock::now();
    engine::NemoChonkModel m(c, *ck, geo, device);
    std::printf("loaded %.1f GB of weights in %.0f s (device %d)\n", double(m.weight_bytes()) / 1e9,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - tl).count(), device);
    const int slot = slots - 1;
    std::vector<int32_t> tables(size_t(slots) * pps);
    for (size_t i = 0; i < tables.size(); ++i) tables[i] = int32_t(i);
    m.set_block_tables(tables);

    const int V = c.vocab;
    const auto argmax = [&](const float* l) { return int32_t(std::max_element(l, l + V) - l); };
    if (spec > 0) {
      std::vector<float> lg;
      const auto prefill = [&]() {
        for (int s0 = 0; s0 < S; s0 += chunk) {
          const int n = std::min(chunk, S - s0);
          engine::StepInput in;
          in.chunks.push_back({slot, s0, n, 0});
          for (int i = 0; i < n; ++i) in.ids.push_back(ids[size_t(s0 + i)]), in.pos.push_back(s0 + i);
          in.logit_rows.push_back(n - 1);
          m.step(in, lg);
        }
        return argmax(lg.data());
      };
      std::vector<int32_t> plain{prefill()};
      auto ts = std::chrono::steady_clock::now();
      while (int(plain.size()) < spec) {
        engine::StepInput in;
        const int p = S + int(plain.size()) - 1;
        in.chunks.push_back({slot, p, 1, 0});
        in.ids.push_back(plain.back());
        in.pos.push_back(p);
        in.logit_rows.push_back(0);
        m.step(in, lg);
        plain.push_back(argmax(lg.data()));
      }
      const double t_plain = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
      // drafted: the last token at position S + g - 1 (g generated so far), drafts after it, verified in one chunk
      std::vector<int32_t> gen{prefill()};
      std::vector<int> hist(4, 0);
      std::vector<engine::RingRestore> restore;
      std::vector<int32_t> dt;
      std::vector<float> dc;
      int steps = 0;
      ts = std::chrono::steady_clock::now();
      double t_draft = 0;
      while (int(gen.size()) < spec) {
        const int p = S + int(gen.size()) - 1;  // the last token's position
        const auto td = std::chrono::steady_clock::now();
        m.draft(restore, {engine::DraftReq{slot, p - 1, gen.back(), nullptr}}, dt, dc);
        t_draft += std::chrono::duration<double>(std::chrono::steady_clock::now() - td).count();
        restore.clear();
        engine::StepInput in;
        const int n = 1 + int(dt.size());
        in.chunks.push_back({slot, p, n, 0});
        in.backup.push_back({slot, p, n});
        in.ids.push_back(gen.back());
        in.pos.push_back(p);
        for (int i = 0; i < int(dt.size()); ++i) in.ids.push_back(dt[size_t(i)]), in.pos.push_back(p + 1 + i);
        for (int i = 0; i < n; ++i) in.logit_rows.push_back(i);
        m.step(in, lg);
        int acc = 0;
        while (acc < n - 1 && dt[size_t(acc)] == argmax(lg.data() + size_t(acc) * V)) ++acc;
        for (int i = 0; i < acc; ++i) gen.push_back(dt[size_t(i)]);
        gen.push_back(argmax(lg.data() + size_t(acc) * V));
        if (acc < n - 1) restore.push_back({slot, p, p + 1 + acc, p + n});
        ++hist[size_t(acc)];
        ++steps;
      }
      const double t_spec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
      int same = 0;
      while (same < spec && same < int(gen.size()) && plain[size_t(same)] == gen[size_t(same)]) ++same;
      std::printf("plain: %d tokens in %.2f s (%.1f tok/s)\n", spec, t_plain, (spec - 1) / t_plain);
      std::printf("drafted: %d steps, accepted drafts per step 0/1/2/3: %d/%d/%d/%d (%.2f tokens a step), "
                  "%.2f s (%.1f tok/s; drafting %.2f s)\n", steps, hist[0], hist[1], hist[2], hist[3],
                  double(gen.size() - 1) / steps, t_spec, double(gen.size() - 1) / t_spec, t_draft);
      std::printf("the continuations agree on the first %d of %d tokens\n", same, spec);
      return 0;
    }
    if (bench > 0) {
      std::vector<float> lg;
      double total = 0;
      for (int s0 = 0; s0 < P; s0 += chunk) {
        const int n = std::min(chunk, P - s0);
        engine::StepInput in;
        in.chunks.push_back({slot, s0, n, 0});
        for (int i = 0; i < n; ++i) in.ids.push_back(ids[size_t(s0 + i)]), in.pos.push_back(s0 + i);
        in.logit_rows.push_back(n - 1);
        const auto ts = std::chrono::steady_clock::now();
        m.step(in, lg);
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
        total += dt;
        std::printf("prefill [%6d, %6d): %.3f s, %.0f tok/s\n", s0, s0 + n, dt, n / dt);
      }
      std::printf("prefill: %d tokens in %.2f s, %.0f tok/s\n", P, total, P / total);
      int32_t tok = int32_t(std::max_element(lg.begin(), lg.end()) - lg.begin());
      const auto td = std::chrono::steady_clock::now();
      for (int t = 0; t < decode; ++t) {
        engine::StepInput in;
        in.chunks.push_back({slot, P + t, 1, 0});
        in.ids.push_back(tok);
        in.pos.push_back(P + t);
        in.logit_rows.push_back(0);
        m.step(in, lg);
        tok = int32_t(std::max_element(lg.begin(), lg.end()) - lg.begin());
      }
      if (decode)
        std::printf("decode: %.1f ms/token over %d tokens at %d context\n",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - td).count() * 1e3 / decode,
                    decode, P);
      return 0;
    }
    std::ifstream orc(oracle + "/logits.bin", std::ios::binary);
    std::ofstream out;
    if (!out_path.empty()) out.open(out_path, std::ios::binary);
    std::vector<float> step, ref(size_t(chunk) * V);
    std::vector<double> kls;
    int agree = 0, hits = 0, counted = 0;
    double nll = 0, t_pre = 0, t_dec = 0;
    const auto run = [&](int s0, int n) {
      engine::StepInput in;
      in.chunks.push_back({slot, s0, n, 0});
      for (int i = 0; i < n; ++i) {
        in.ids.push_back(ids[size_t(s0 + i)]);
        in.pos.push_back(s0 + i);
        in.logit_rows.push_back(i);
      }
      const auto ts = std::chrono::steady_clock::now();
      m.step(in, step);
      (n > 1 ? t_pre : t_dec) += std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
      if (out) out.write(reinterpret_cast<const char*>(step.data()), std::streamsize(step.size() * 4));
      const bool have_ref = orc && orc.read(reinterpret_cast<char*>(ref.data()), std::streamsize(size_t(n) * V * 4));
      for (int i = 0; i < n; ++i) {
        const float* b = step.data() + size_t(i) * V;
        Row rb;
        rb.of(b, V);
        if (s0 + i + 1 < int(ids.size())) {
          nll += rb.lse - b[ids[size_t(s0 + i + 1)]];
          hits += rb.arg == ids[size_t(s0 + i + 1)];
          ++counted;
        }
        if (!have_ref) continue;
        const float* a = ref.data() + size_t(i) * V;
        Row ra;
        ra.of(a, V);
        double kl = 0;
        for (int v = 0; v < V; ++v) {
          const double lpa = a[v] - ra.lse, lpb = b[v] - rb.lse;
          kl += std::exp(lpa) * (lpa - lpb);
        }
        kls.push_back(kl);
        agree += ra.arg == rb.arg;
      }
    };
    for (int s0 = 0; s0 < P; s0 += chunk) run(s0, std::min(chunk, P - s0));
    for (int t = P; t < S; ++t) run(t, 1);
    std::printf("steps: prefill %.2f s for %d tokens (%.0f tok/s), decode %.1f ms/token (%d tokens)\n", t_pre, P,
                P / std::max(t_pre, 1e-9), decode ? t_dec * 1e3 / decode : 0.0, decode);
    std::printf("model: mean NLL %.4f, top-1 vs next id %.2f%% (%d positions)\n", nll / std::max(counted, 1),
                100.0 * hits / std::max(counted, 1), counted);
    if (kls.empty()) {
      std::printf("no oracle logits: no comparison\n");
      return 0;
    }
    double sum = 0;
    for (double k : kls) sum += k;
    std::vector<double> sorted = kls;
    std::sort(sorted.begin(), sorted.end());
    std::printf("vs oracle, slot %d of %d, %zu positions: mean KL %.3e  median %.3e  p99 %.3e  max %.3e  "
                "top-1 agreement %.2f%%\n",
                slot, slots, kls.size(), sum / double(kls.size()), sorted[sorted.size() / 2],
                sorted[sorted.size() * 99 / 100], sorted.back(), 100.0 * agree / double(kls.size()));
    if (decode) {
      double ds = 0;
      for (int i = P; i < S; ++i) ds += kls[size_t(i)];
      std::printf("decode positions: mean KL %.3e\n", ds / decode);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
