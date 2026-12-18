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
// --images CASE (tools/ref/nemochonk_vision_case.py; the oracle run with --images CASE): CASE/request.json through the
// chat format, the tokenizer and vision::nemochonk_expand_images must give the case's prompt ids; each image through
// the encoder (rows compared with the oracle's image_rows.bin, and the oracle's against its -fp32 twin's when that run
// exists); the rows go into the steps (KL and --spec runs).
//
// --roundtrip B [--mtp]: the prefix store's copies instead. The oracle's ids to the page boundary B in slot 0 (its state
// saved into snapshot 0 there); those pages and that snapshot copied out (copy_pages, snapshot_host, as the store writes
// them) and into slot 1's own pages and snapshot 1 (as the store reads them back); then the rest of the sequence, chunk
// for chunk, in slot 0 as it is and in slot 1 restored from snapshot 1. The logits must be bit-identical. --mtp: with the
// MTP layer's caches allocated (and copied), as when serving with drafts.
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
#include "text/json.hpp"
#include "text/nemochonk_chat.hpp"
#include "text/tokenizer.hpp"
#include "vision/image.hpp"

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
              shortlist = "data/nemochonk_draft_shortlist.txt", images;
  int chunk = 512, decode = 8, slots = 1, device = -1, bench = 0, spec = 0, roundtrip = 0;
  bool mtp = false;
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
    else if (a == "--roundtrip") roundtrip = std::stoi(next());
    else if (a == "--mtp") mtp = true;
    else if (a == "--shortlist") shortlist = next();  // "": the full head
    else if (a == "--images") images = next();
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
    geo.mtp_drafts = spec > 0 || mtp ? 3 : 0;
    if (spec > 0 || mtp) geo.draft_shortlist = shortlist;
    if (roundtrip > 0) {
      slots = 2;
      geo.snapshots = 2;
    }
    geo.max_slots = slots;
    geo.page_tokens = 64;
    geo.max_seq = (S + (bench > 0 ? decode : 0) + (spec > 0 ? spec + 8 : 0) + 63) / 64 * 64;
    const int pps = geo.max_seq / geo.page_tokens;
    geo.num_pages = pps * slots;
    geo.vision = !images.empty();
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

    struct Img {
      int start = 0, n = 0;
      std::vector<uint16_t> rows;  // the block's rows [n][dim]
    };
    std::vector<Img> imgs;
    if (!images.empty()) {
      const auto tok = text::Tokenizer::load_tekken(model_dir + "/tekken.json");
      const text::RenderedChat rc = text::nemochonk_render_request(json::parse(read_text(images + "/request.json")));
      std::vector<int32_t> pids = tok.encode(rc.prompt);
      const auto ins = vision::nemochonk_expand_images(pids, c.image_token, c.image_break, c.image_end, rc.images,
                                                       vision::NemoChonkVisionConfig{c.vit_patch, c.vit_merge,
                                                                                     c.vit_image_size});
      const int np = std::stoi(read_text(images + "/prompt_tokens.txt"));
      int same = 0;
      while (same < int(pids.size()) && same < np && pids[size_t(same)] == ids[size_t(same)]) ++same;
      std::printf("prompt ids: %d of ours, %d of the case's; the first %d agree%s\n", int(pids.size()), np, same,
                  same == np && int(pids.size()) == np ? " (identical)" : " (DIFFERENT)");
      const int D = c.dim;
      std::vector<uint16_t> img_only;  // the [IMG] rows, for the oracle's image_rows.bin
      for (const auto& in : ins) {
        Img im;
        im.start = in.start;
        im.n = in.tokens;
        const auto te = std::chrono::steady_clock::now();
        m.encode_image(in.pixels, im.rows);
        std::printf("image at %d: %d x %d px, %d x %d tokens, encoded in %.0f ms\n", in.start, in.pixels.width,
                    in.pixels.height, in.pixels.w_tokens, in.pixels.h_tokens,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - te).count() * 1e3);
        for (int r = 0; r < in.pixels.h_tokens; ++r)
          for (int k = 0; k < in.pixels.w_tokens; ++k) {
            const uint16_t* src = im.rows.data() + size_t(r * (in.pixels.w_tokens + 1) + k) * D;
            img_only.insert(img_only.end(), src, src + D);
          }
        imgs.push_back(std::move(im));
      }
      const auto read_f32 = [](const std::string& path, std::vector<float>& v) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return false;
        v.resize(size_t(f.tellg()) / 4);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * 4));
        return bool(f);
      };
      const auto compare = [&](const char* what, const std::vector<float>& a, const auto& b_at) {
        double num = 0, den = 0, dot = 0, na = 0, nb = 0, mx = 0;
        for (size_t i = 0; i < a.size(); ++i) {
          const double x = b_at(i), y = a[i];
          num += (x - y) * (x - y), den += y * y, mx = std::max(mx, std::abs(x - y));
          dot += x * y, na += x * x, nb += y * y;
        }
        std::printf("%s: relative RMS error %.3e, cosine %.6f, max |d| %.3e\n", what, std::sqrt(num / den),
                    dot / std::sqrt(na * nb), mx);
      };
      std::vector<float> ref, twin;
      if (read_f32(oracle + "/image_rows.bin", ref) && ref.size() == img_only.size()) {
        compare("image rows vs the oracle", ref, [&](size_t i) {
          uint32_t u = uint32_t(img_only[i]) << 16;
          float f;
          std::memcpy(&f, &u, 4);
          return double(f);
        });
        if (read_f32(oracle + "-fp32/image_rows.bin", twin) && twin.size() == ref.size())
          compare("the oracle's rows vs its fp32 twin (the floor)", twin, [&](size_t i) { return double(ref[i]); });
      } else {
        std::printf("no comparable image_rows.bin in %s\n", oracle.c_str());
      }
    }
    // the image rows of steps covering positions [s0, s0 + n)
    const auto add_images = [&](engine::StepInput& in, int s0, int n) {
      for (const Img& im : imgs) {
        const int lo = std::max(s0, im.start), hi = std::min(s0 + n, im.start + im.n);
        if (lo < hi) in.image_rows.push_back({lo - s0, hi - lo, im.rows.data() + size_t(lo - im.start) * c.dim});
      }
    };
    if (spec > 0) {
      std::vector<float> lg;
      const auto prefill = [&]() {
        for (int s0 = 0; s0 < S; s0 += chunk) {
          const int n = std::min(chunk, S - s0);
          engine::StepInput in;
          in.chunks.push_back({slot, s0, n, 0});
          for (int i = 0; i < n; ++i) in.ids.push_back(ids[size_t(s0 + i)]), in.pos.push_back(s0 + i);
          in.logit_rows.push_back(n - 1);
          add_images(in, s0, n);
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
    if (roundtrip > 0) {
      const int pt = geo.page_tokens, nb = roundtrip / pt;
      std::vector<float> step;
      if (roundtrip % pt || roundtrip >= P) throw std::runtime_error("--roundtrip: a page boundary before the decode");
      const auto chunk_in = [&](int sl, int s0, int n) {
        engine::StepInput in;
        in.chunks.push_back({sl, s0, n, 0});
        for (int i = 0; i < n; ++i) {
          in.ids.push_back(ids[size_t(s0 + i)]);
          in.pos.push_back(s0 + i);
          in.logit_rows.push_back(i);
        }
        return in;
      };
      for (int s0 = 0; s0 < roundtrip; s0 += chunk) {  // slot 0 to the boundary, saving its state there
        const int n = std::min(chunk, roundtrip - s0);
        engine::StepInput in = chunk_in(0, s0, n);
        if (s0 + n == roundtrip) in.save.push_back({0, 0});
        m.step(in, step);
      }
      const size_t pb = m.page_bytes(), pbuf = (pb + 4095) / 4096 * 4096;
      if (pb == 0) throw std::runtime_error("the model cannot copy its pages");
      uint8_t* buf = static_cast<uint8_t*>(std::aligned_alloc(4096, pbuf * size_t(nb)));
      std::vector<int32_t> src(static_cast<size_t>(nb)), dst(static_cast<size_t>(nb));
      std::vector<uint8_t*> host(static_cast<size_t>(nb));
      for (int i = 0; i < nb; ++i) {
        src[size_t(i)] = tables[size_t(i)];
        dst[size_t(i)] = tables[size_t(pps + i)];
        host[size_t(i)] = buf + size_t(i) * pbuf;
      }
      const auto t0 = std::chrono::steady_clock::now();
      m.copy_pages(true, src, host);
      const double t_out = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      m.copy_pages(false, dst, host);
      const double t_in = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() - t_out;
      std::vector<std::pair<uint8_t*, size_t>> s0segs, s1segs;
      m.snapshot_host(0, s0segs);
      m.snapshot_host(1, s1segs);
      if (s0segs.size() != s1segs.size()) throw std::runtime_error("snapshot segments");
      for (size_t k = 0; k < s0segs.size(); ++k) std::memcpy(s1segs[k].first, s0segs[k].first, s0segs[k].second);
      std::free(buf);
      // UNHOLY_ROUNDTRIP_SAME=1: the second pass in slot 0 again, restored from snapshot 0 over its own pages (the RAM
      // prefix cache's path, no copies), to tell a restore problem from a copy problem.
      const bool same = std::getenv("UNHOLY_ROUNDTRIP_SAME") != nullptr;
      // UNHOLY_ROUNDTRIP_FRESH=1: the second pass computes the whole sequence from position 0 (no snapshot, no copies), in
      // slot 1 or (SAME) slot 0 again: whether two passes compute the same at all.
      const bool fresh = std::getenv("UNHOLY_ROUNDTRIP_FRESH") != nullptr;
      std::vector<float> l[2];
      for (int pass = 0; pass < 2; ++pass) {  // the rest, chunk for chunk, in each slot
        const int sl = same ? 0 : pass;
        if (pass == 1 && fresh)  // the whole sequence again from position 0 in that slot (after the first pass)
          for (int s0 = 0; s0 < roundtrip; s0 += chunk) {
            engine::StepInput in = chunk_in(sl, s0, std::min(chunk, roundtrip - s0));
            m.step(in, step);
          }
        bool first = true;
        const auto go = [&](int s0, int n) {
          engine::StepInput in = chunk_in(sl, s0, n);
          if (pass == 1 && first && !fresh) in.restore.push_back({sl, sl});
          first = false;
          m.step(in, step);
          l[pass].insert(l[pass].end(), step.begin(), step.end());
        };
        for (int s0 = roundtrip; s0 < P; s0 += chunk) go(s0, std::min(chunk, P - s0));
        for (int t = P; t < S; ++t) go(t, 1);
      }
      size_t differ = 0;
      float maxd = 0;
      for (size_t i = 0; i < l[0].size(); ++i)
        if (std::memcmp(&l[0][i], &l[1][i], 4) != 0) ++differ, maxd = std::max(maxd, std::fabs(l[0][i] - l[1][i]));
      std::printf("roundtrip at %d (%d pages of %.2f MB: out %.3f s, in %.3f s; snapshot %.1f MB): %zu logits after it, "
                  "%zu differ (max %.3g): %s\n",
                  roundtrip, nb, double(pb) / 1e6, t_out, t_in, double(s0segs.empty() ? 0 : s0segs[0].second) / 1e6,
                  l[0].size(), differ, double(maxd), differ == 0 && l[0].size() == l[1].size() ? "bit-identical" : "DIFFERENT");
      if (differ) {  // how far apart: KL of the second pass's distributions from the first's, per position
        const size_t rows = l[0].size() / size_t(V);
        double ksum = 0, kmax = 0;
        int same_top = 0;
        for (size_t r = 0; r < rows; ++r) {
          Row ra, rb;
          ra.of(l[0].data() + r * V, V);
          rb.of(l[1].data() + r * V, V);
          double kl = 0;
          for (int v = 0; v < V; ++v) {
            const double lpa = l[0][r * V + size_t(v)] - ra.lse, lpb = l[1][r * V + size_t(v)] - rb.lse;
            kl += std::exp(lpa) * (lpa - lpb);
          }
          ksum += kl;
          kmax = std::max(kmax, kl);
          same_top += ra.arg == rb.arg;
        }
        std::printf("  between the passes: mean KL %.3e, max %.3e, top-1 agreement %.2f%% (%zu positions)\n",
                    ksum / double(rows), kmax, 100.0 * same_top / double(rows), rows);
        // Each pass against the oracle (its logits.bin rows for the positions after the boundary), when there is one.
        std::ifstream orl(oracle + "/logits.bin", std::ios::binary);
        orl.seekg(std::streamoff(size_t(roundtrip) * V * 4));
        std::vector<float> ref(static_cast<size_t>(V));
        double ko[2] = {0, 0};
        int top[2] = {0, 0}, n = 0;
        for (size_t r = 0; r < rows && orl.read(reinterpret_cast<char*>(ref.data()), std::streamsize(size_t(V) * 4)); ++r, ++n) {
          Row ro;
          ro.of(ref.data(), V);
          for (int k = 0; k < 2; ++k) {
            Row rp;
            rp.of(l[k].data() + r * V, V);
            double kl = 0;
            for (int v = 0; v < V; ++v) {
              const double lpa = ref[size_t(v)] - ro.lse, lpb = l[k][r * V + size_t(v)] - rp.lse;
              kl += std::exp(lpa) * (lpa - lpb);
            }
            ko[k] += kl;
            top[k] += ro.arg == rp.arg;
          }
        }
        if (n > 0)
          std::printf("  vs the oracle over %d positions: first pass KL %.3e (top-1 %.2f%%), second pass KL %.3e (top-1 %.2f%%)\n",
                      n, ko[0] / n, 100.0 * top[0] / n, ko[1] / n, 100.0 * top[1] / n);
      }
      return differ == 0 ? 0 : 1;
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
      add_images(in, s0, n);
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
