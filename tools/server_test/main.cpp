// unholy-server-test: the OpenAI frontend and its engine over a fake model, on the CPU.
//
// The fake model takes ~20 ms per step and always samples one fixed ordinary (non-EOS) token, so an
// unlimited request keeps decoding. The checks cover a normal completion, aborting an abandoned
// non-streaming and streaming request, and 400s for malformed fields instead of silent defaults or 500s.
//
//   unholy-server-test <tokenizer.json> [--port N]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <httplib.h>

#include "engine/engine.hpp"
#include "server/openai.hpp"
#include "text/chat_format.hpp"
#include "text/hy4_chat.hpp"
#include "text/json.hpp"
#include "text/tokenizer.hpp"

using namespace unholy;

namespace {

constexpr int kStepMs = 20, kRows = 256, kPagesPerSeq = 4096, kPageTokens = 32, kSlots = 4;

// A step takes 20 ms and emits the same ordinary token for every logit row.
class FakeModel final : public engine::StepModel {
 public:
  FakeModel(int vocab, int pick) : vocab_(vocab), pick_(pick) {}
  int vocab() const override { return vocab_; }
  int max_tokens() const override { return kRows; }
  int max_logit_rows() const override { return kRows; }
  int max_slots() const override { return kSlots; }
  int max_pages_per_seq() const override { return kPagesPerSeq; }
  int num_pages() const override { return kSlots * kPagesPerSeq; }
  int page_tokens() const override { return kPageTokens; }
  void set_block_tables(const std::vector<int32_t>&) override {}
  uint64_t submit(const engine::StepInput& in) override {
    pending_.push_back({next_, in.logit_rows});
    return next_++;
  }
  void wait(uint64_t ticket, std::vector<float>& logits) override {
    std::this_thread::sleep_for(std::chrono::milliseconds(kStepMs));
    if (pending_.empty() || pending_.front().first != ticket) throw std::runtime_error("fake: out-of-order wait");
    const auto rows = std::move(pending_.front().second);
    pending_.pop_front();
    logits.assign(rows.size() * size_t(vocab_), -10.0f);
    for (size_t r = 0; r < rows.size(); ++r) logits[r * size_t(vocab_) + size_t(pick_)] = 10.0f;
  }

 private:
  int vocab_, pick_;
  uint64_t next_ = 1;
  std::deque<std::pair<uint64_t, std::vector<int32_t>>> pending_;
};

// A token with text, so streaming produces chunks; not special and not the tokenizer's EOS.
int ordinary_token(const text::Tokenizer& tok) {
  const int32_t eos = tok.eos_id();
  for (int32_t id = 2; id < tok.vocab_size(); ++id)
    if (id != eos && !tok.is_special(id) && !tok.piece(id).empty() && tok.piece(id)[0] != '\0') return id;
  throw std::runtime_error("no ordinary token in the tokenizer");
}

bool check(bool ok, const char* name) {
  std::printf("%-44s %s\n", name, ok ? "ok" : "FAIL");
  return ok;
}

bool is_error_400(const httplib::Result& res) {
  if (!res || res->status != 400) return false;
  try {
    const json::Value body = json::parse(res->body);
    const json::Value* e = body.find("error");
    return e && e->is_object() && e->contains("message");
  } catch (const std::exception&) {
    return false;
  }
}

// Cleanup so even a failing run can stop the server: the ids are in the engine's diagnostic dump.
void abort_leftovers(engine::Engine& eng) {
  const std::string state = eng.debug_state();
  size_t pos = 0;
  while ((pos = state.find("seq ", pos)) != std::string::npos) {
    pos += 4;
    if (state[pos] < '0' || state[pos] > '9') continue;
    eng.abort(std::strtoull(state.c_str() + pos, nullptr, 10));
  }
}

// True once the engine has no requests left; polls up to 1.5 s from the client's give-up.
bool aborted(engine::Engine& eng) {
  const auto t0 = std::chrono::steady_clock::now();
  while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(1500)) {
    const auto s = eng.stats();
    if (s.running == 0 && s.waiting == 0) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: unholy-server-test <tokenizer.json> [--port N]\n");
    return 1;
  }
  int port = 18391;
  for (int i = 2; i < argc; ++i)
    if (!std::strcmp(argv[i], "--port") && i + 1 < argc) port = std::atoi(argv[++i]);

  int failures = 0;
  try {
    const auto tok = text::Tokenizer::load(argv[1]);
    FakeModel model(tok.vocab_size(), ordinary_token(tok));
    engine::EngineConfig ec;
    ec.max_batch_tokens = kRows;
    ec.eos_id = tok.eos_id();
    ec.max_context = kPagesPerSeq * kPageTokens;
    ec.seed = 1;
    engine::Engine eng(model, ec);

    server::ServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = port;
    scfg.model_name = "hy4-flash";
    scfg.threads = 8;
    scfg.default_max_tokens = 8;
    {  // A stop that comes before run() (a signal while the model loads): run() returns at once, stop() then too.
      server::ServerConfig early_cfg = scfg;
      early_cfg.port = port + 1;
      server::OpenAIServer early(eng, tok, text::hy4_chat_format(), early_cfg);
      std::thread stopper([&] { early.stop(); });
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      const auto t0 = std::chrono::steady_clock::now();
      early.run();
      stopper.join();
      const bool ok = std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1);
      std::printf("%-44s %s\n", "stop before run", ok ? "ok" : "FAIL");
      failures += !ok;
    }
    server::OpenAIServer srv(eng, tok, text::hy4_chat_format(), scfg);
    std::thread server_thread([&] { srv.run(); });
    struct Stopper {
      engine::Engine& eng;
      server::OpenAIServer& srv;
      std::thread& thread;
      ~Stopper() {
        abort_leftovers(eng);
        srv.stop();
        thread.join();
      }
    } stopper{eng, srv, server_thread};

    httplib::Client ready(scfg.host, port);
    bool up = false;
    for (int i = 0; i < 100; ++i) {
      auto r = ready.Get("/health");
      if (r && r->status == 200) {
        up = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    if (!check(up, "server is up")) return 1;

    {
      httplib::Client cli(scfg.host, port);
      const auto res = cli.Post("/v1/completions", R"({"prompt":"hello","max_tokens":8})", "application/json");
      bool ok = res && res->status == 200;
      int completion = -1;
      if (ok) {
        try {
          const json::Value body = json::parse(res->body);
          const json::Value* usage = body.find("usage");
          const json::Value* n = usage ? usage->find("completion_tokens") : nullptr;
          if (n && n->is_number()) completion = int(n->as_int());
        } catch (const std::exception&) {
        }
      }
      failures += !check(ok && completion == 8, "completions: 8 tokens, 200");
    }
    {
      // The client's read timeout expires, then the client is destroyed: the connection is closed.
      bool gave_up = false;
      {
        httplib::Client cli(scfg.host, port);
        cli.set_read_timeout(1, 0);
        const auto res = cli.Post("/v1/completions", R"({"prompt":"hello","max_tokens":100000})", "application/json");
        gave_up = !res || res->status < 0;
      }
      failures += !check(gave_up && aborted(eng), "non-streaming disconnect aborts");
    }
    // A failing non-streaming check leaves its request running: clear it so the stream check is independent.
    abort_leftovers(eng);
    {
      int chunks = 0;
      bool gave_up = false;
      {
        httplib::Client cli(scfg.host, port);
        const httplib::ContentReceiver receiver = [&](const char* data, size_t len) {
          const std::string s(data, len);
          if (s.find("data: ") != std::string::npos) ++chunks;
          return chunks < 3;  // close the stream after a few chunks
        };
        const auto res = cli.Post("/v1/completions", httplib::Headers{},
                                  R"({"prompt":"hello","max_tokens":100000,"stream":true})",
                                  "application/json", receiver);
        gave_up = chunks >= 3 && (!res || res->status < 0);
      }
      failures += !check(gave_up && aborted(eng), "streaming disconnect aborts");
    }

    struct Bad {
      const char* name;
      const char* path;
      const char* body;
    };
    const Bad bad[] = {
        {"stop_token_ids [\"a\"]", "/v1/completions", R"({"prompt":"hello","stop_token_ids":["a"]})"},
        {"stop_token_ids [1.5]", "/v1/completions", R"({"prompt":"hello","stop_token_ids":[1.5]})"},
        {"stop_token_ids [-1]", "/v1/completions", R"({"prompt":"hello","stop_token_ids":[-1]})"},
        {"stop [1]", "/v1/completions", R"({"prompt":"hello","stop":[1]})"},
        {"prompt [1, \"x\"]", "/v1/completions", R"({"prompt":[1,"x"]})"},
        {"prompt [1, 2.5]", "/v1/completions", R"({"prompt":[1,2.5]})"},
        {"completions without prompt", "/v1/completions", R"({"max_tokens":2})"},
        {"detokenize tokens [\"x\"]", "/detokenize", R"({"tokens":["x"]})"},
        {"detokenize tokens 5", "/detokenize", R"({"tokens":5})"},
        {"detokenize without tokens", "/detokenize", R"({})"},
        {"chat without messages", "/v1/chat/completions", R"({"max_tokens":2})"},
    };
    for (const Bad& b : bad) {
      httplib::Client cli(scfg.host, port);
      const auto res = cli.Post(b.path, b.body, "application/json");
      failures += !check(is_error_400(res), b.name);
    }
  } catch (const std::exception& e) {
    std::printf("exception: %s\n", e.what());
    ++failures;
  }
  std::printf("%s (%d failed)\n", failures ? "FAILED" : "all ok", failures);
  return failures ? 1 : 0;
}
