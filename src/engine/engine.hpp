// Continuous-batching engine: requests in, token streams out.
//
// One thread owns the model. Every iteration it builds a step from the running requests — every
// request that is decoding contributes its next token, then prefills are packed in arrival order into
// the remaining token budget as chunks — runs it, samples the requests whose chunk reached their end,
// and delivers the new tokens. Requests take a slot (per-sequence model state) and pages
// (page_tokens positions of paged cache each) from a shared pool as their positions advance; when the
// pool runs dry the most recently admitted request is preempted (its cache dropped, recomputed later
// from prompt + generated tokens, as vLLM's recompute preemption).
//
// Prefix caching (when the model keeps snapshots): every full page is named by a hash chained over the
// tokens up to its end, and a finished request's pages stay in the pool, unreferenced, until they are
// needed (least recently used first, the tail of a sequence before its head). The models also keep unpaged
// per-slot state (Hy4's attention window and indexer rings, NemoChonk's recurrent state), so a prefix is
// reusable only up to a page boundary where that state was saved: prefill chunks that end on a page
// boundary save it (every chunk up to 64k tokens, then sparser), the last full page of the prompt always
// does, and decoding saves at every page it completes (each superseding the last). A new request takes the deepest
// boundary its tokens match, restores the snapshot into its slot and computes the rest.
//
// The persistent prefix store (cfg.snapshot_dir; engine/prefix_store.hpp) keeps prefixes beyond the pool and the RAM
// snapshots, and beyond the engine: as a request finishes, its pages up to its deepest saved boundary and that snapshot
// are written there (pages the store has are only touched), and at shutdown whatever is still queued is written. A
// request whose deepest match needs pages or a snapshot only the store has gets pool pages and a RAM slot for them and
// waits (loading) until they are read back and copied in; then they are cached like any other. One I/O thread does the
// copies, reads, writes and sweeps; the engine loop only polls for completions. A cached RAM snapshot the store has is
// dropped first when a RAM slot is needed.
//
// Token-level stops (EOS, stop token ids, max_tokens, the context limit) are decided here; text-level
// stop strings belong to the frontend, which aborts the request when it sees one.
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "engine/prefix_store.hpp"
#include "engine/sampler.hpp"
#include "engine/step.hpp"

namespace unholy::engine {

enum class FinishReason { None, Stop, Length, Abort, Error };
const char* finish_reason_name(FinishReason r);

// An image of the prompt: its token block [start, start + len) (ids vocab + type), the span whose tokens
// see each other ([span_start, span_end]: IMAGE_START .. IMAGE_END), a hash of the image (prefix caching
// keys on it) and the block's embedding rows [len][dim] bf16 from the vision tower.
struct GenImage {
  int start = 0, len = 0, span_start = 0, span_end = 0;
  int mrope_rows = 0, mrope_cols = 0;  // Hy4: the block's layout for M-RoPE positions (rows x cols == len; 0: none)
  uint64_t hash = 0;
  std::shared_ptr<const std::vector<uint16_t>> rows;
};

struct GenRequest {
  std::vector<int32_t> prompt;
  std::vector<GenImage> images;  // in position order
  SamplingParams sampling;
  int max_tokens = 0;  // completion tokens; <= 0: until the context limit
  std::vector<int32_t> stop_token_ids;
  bool ignore_eos = false;
  std::string tag;  // names the request in the request log (the API's completion id)
};

// Delivered incrementally: the tokens generated since the previous delivery.
struct GenOutput {
  std::vector<int32_t> tokens;
  std::vector<Sampled> samples;  // parallel to tokens (logprobs when asked for)
  bool finished = false;
  FinishReason reason = FinishReason::None;
  int32_t stop_token = -1;  // the token that stopped it (not included in `tokens` when it is EOS)
  std::string error;
  int prompt_tokens = 0, completion_tokens = 0;
  int cached_tokens = 0;  // prompt tokens served from the prefix cache
};

// One finished request, for the request log: token counts, where its time went (queue: submitted ->
// admitted; ttft: submitted -> first token; prefill: admitted -> first token; decode: first token ->
// end; negative when it never got there) and how its drafts fared.
struct RequestLog {
  uint64_t id = 0;
  std::string tag;
  FinishReason reason = FinishReason::None;
  std::string error;
  int prompt_tokens = 0, cached_tokens = 0, completion_tokens = 0, images = 0, preemptions = 0;
  double queue_s = -1, ttft_s = -1, prefill_s = -1, decode_s = -1;
  int spec_steps = 0, spec_drafted = 0, spec_accepted = 0;
};

// Order in which prefill chunks are packed into a step's token budget (decodes always go first).
//   Shortest: least remaining prompt first, so a continuation with a few hundred uncached tokens is not
//             queued behind a 160k-token prefill; the oldest prefill keeps a quarter of each step.
//   Fcfs:     arrival order (vLLM's default: a long prefill takes the whole budget until it is done).
enum class PrefillOrder { Shortest, Fcfs };

struct EngineConfig {
  int max_batch_tokens = 2048;  // rows per step (<= the model's max_tokens)
  int max_running = 0;          // concurrent sequences (<= the model's slots); 0 = all slots
  int eos_id = 1;
  std::vector<int32_t> eos_ids;  // more end-of-sequence tokens
  int max_context = 0;          // positions per sequence; 0 = the block table's reach
  uint64_t seed = 0;            // base for requests without a seed
  bool prefix_cache = true;      // when the model keeps snapshots
  int spec_drafts = 0;           // speculative decoding: drafts verified per step (0: off; model's drafter)
  float spec_min_conf = -1e30f;  // verify only the leading drafts whose drafter confidence is at least this
  std::function<void(const RequestLog&)> on_finish;  // every request that ends; on the engine thread
  PrefillOrder prefill_order = PrefillOrder::Shortest;
  // vLLM's --long-prefill-token-threshold: with more than one request running or waiting, no request
  // takes more than this many tokens of a step (0: off). Adaptive: never below budget / requests.
  int long_prefill_threshold = 0;
  bool long_prefill_adaptive = false;
  // While requests decode beside long prefill steps (each at least decode_share_min_s), up to this share of the time
  // goes to steps of the decodes alone between them (0: off: decodes ride in the prefill steps only, vLLM's way: one
  // token a prefill step, which deep in a long context is one every few seconds). Time is counted from the steps'
  // completions while both compete and forgotten when they stop; the prefills lose that share of their speed.
  double decode_share = 0.0;
  double decode_share_min_s = 0.25;
  // Two decode micro-batches: a step submitted with nothing in flight takes half of the decoding
  // sequences, the other half go into the next step, so with two steps in flight (the resident model) the
  // cards work on different halves at once instead of taking turns on the whole batch. Off by default: it
  // changes which rows share a step, and a row's values depend on its step's size (GEMVs up to 8 rows, WMMA
  // GEMMs above), so the tokens differ from the original engine's for the same requests.
  bool decode_split = false;
  // The persistent prefix store in snapshot_dir, its entries under store_key (what computed them: another key is
  // another store). Off when snapshot_dir is empty, or the model cannot copy its pages and snapshots to host memory;
  // an I/O error logs and turns it off.
  std::string snapshot_dir;
  std::string store_key = "default";
  uint64_t store_budget_bytes = 150ull << 30;  // the whole directory (all keys); least recently used entries go
  int store_max_age_days = 30;                 // entries unused this long go
  int store_flush_ms = 60000;                  // at shutdown, how long the writes still queued may take
  int store_sweep_s = 3600;                    // between sweeps of the directory (and one at start)
  int store_keep_s = 600;                      // entries used this recently are never swept for the budget
  int save_wait_ms = 1000;  // a save at a prompt's last boundary waits this long for a RAM slot that loses nothing, then is skipped
  std::function<void(bool write)> io_hook;  // tests: runs on the I/O thread before each job (write: a persist)
};

struct EngineStats {
  uint64_t steps = 0, prefill_tokens = 0, decode_tokens = 0, preemptions = 0;
  uint64_t prompt_tokens = 0, cached_tokens = 0;  // admitted prompt tokens, those served from the cache
  int running = 0, waiting = 0, free_pages = 0, total_pages = 0;  // free: unused or cached-unreferenced
  int cached_pages = 0, snapshots = 0;
  int free_snapshots = 0, snapshot_io = 0;  // RAM snapshots unused or cached-unreferenced; store jobs in flight
  bool store_on = false;
  int store_pages = 0, store_snaps = 0;     // the store's entries under this key
  uint64_t store_bytes = 0;                 // its directory, all keys
  uint64_t store_hits = 0;                  // requests that read a prefix back from it
  uint64_t store_read_bytes = 0, store_write_bytes = 0, store_pages_written = 0, store_snaps_written = 0;
  uint64_t spec_steps = 0, spec_drafted = 0, spec_accepted = 0;  // verify chunks, drafts in them, accepted
  uint64_t decode_share_steps = 0;  // steps of decodes alone that decode_share put between prefill steps
  std::array<uint64_t, 8> spec_pos_drafted{}, spec_pos_accepted{};  // by draft position
  double busy_seconds = 0;
  // Observability for llmtop (counters only; nothing here feeds back into scheduling).
  // Sum over sequences of the wall seconds of the engine iterations in which a step carrying that
  // sequence completed, by the phase the sequence contributed to that step (see iterate()).
  double prefill_seq_seconds = 0, decode_seq_seconds = 0;
  // Requests whose first generated token reached the sink, and the sum of (that moment - submit()).
  double first_token_seconds = 0;
  uint64_t first_tokens = 0;
  int slots = 0;  // sequences run at once (the model slots, capped by max_running)
};

class Engine {
 public:
  using Sink = std::function<void(GenOutput&&)>;  // called on the engine thread; must not block

  Engine(StepModel& model, EngineConfig cfg);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // Thread-safe. Requests that can never fit (prompt longer than the context) finish with Error.
  uint64_t submit(GenRequest req, Sink sink);
  // `why` is the reason the request log gives (Stop when the frontend matched a stop string).
  void abort(uint64_t id, FinishReason why = FinishReason::Abort);
  EngineStats stats() const;
  // Diagnostics (tests): one line per running request (positions, flags, drafts, images).
  std::string debug_state() const;
  int max_context() const { return max_context_; }

  // Runs one scheduling iteration on the calling thread (tests drive the engine this way when it is
  // constructed with start = false). Returns false when there was nothing to do.
  bool iterate();
  Engine(StepModel& model, EngineConfig cfg, bool start);

 private:
  struct Seq;
  void loop();
  void intake();
  bool alloc_pages(Seq& s, int upto);  // pages for positions [0, upto)
  int available_pages() const { return int(free_pages_.size() + evictable_.size()); }
  int32_t take_page();
  void write_table(const Seq& s);
  uint64_t token_key(const Seq& s, int p) const;
  void hash_pages(Seq& s, int npages);
  void match_prefix(Seq& s);
  void register_pages(Seq& s);
  bool droppable(int id) const;
  int take_snapshot();
  void put_snapshot(int id);
  void settle_snapshot(int id);
  void set_cut(Seq& s);
  void drop_prefix(Seq& s);
  void unref_pages(Seq& s);
  void unref_page(int32_t p);
  bool snapshot_available() const;  // take_snapshot() would succeed
  // The persistent prefix store.
  struct StorePage {
    int32_t page = 0;  // physical page
    uint64_t hash = 0, parent = 0;
    int index = 0;
    std::vector<uint64_t> keys;  // its positions' token keys
  };
  struct IoJob {
    enum Kind { Persist, Load, Sweep } kind = Persist;
    uint64_t id = 0;               // Load: the sequence's load_id
    std::vector<StorePage> pages;  // Persist: write (or touch) these; Load: read them into their pages
    int snap = -1;                 // the RAM snapshot to write / read into (-1: none)
    uint64_t snap_hash = 0, snap_check = 0;
    int snap_pages = 0;            // the boundary: pages before it
    bool snap_ref = false;         // Persist: holds a reference on snap (released when done)
  };
  struct IoDone {
    IoJob job;
    bool ok = true;
    bool fatal = false;  // the store failed (a write, a copy): it turns off; a bad record only costs its prefix
    std::string err;
    uint64_t read_bytes = 0, write_bytes = 0;
    int pages_written = 0, snaps_written = 0;
  };
  void init_store();
  void store_fail(const std::string& why);
  uint64_t boundary_check(const Seq& s, int npages) const;
  std::vector<uint64_t> page_keys(const Seq& s, int index) const;
  void persist(Seq& s);
  void start_load(Seq& s);
  void queue_job(IoJob job);
  bool poll_io();  // true if any job finished
  void io_loop();
  void run_job(IoDone& d);
  void commit_snapshot(Seq& s, int id, int end);
  void clear_cache();
  bool save_at(const Seq& s, int end, bool decode) const;
  void release(Seq& s);
  void preempt(Seq& s);
  void finish(Seq& s, FinishReason r, const std::string& err = "");
  bool submit_step(int budget);
  void complete_step();
  void note_first_token(Seq& s);  // before a sink call: counts the request first delivered token once
  void fail_all(const std::string& why);

  struct InFlight {
    struct Item {
      Seq* s;
      int n;
      bool logits;
      int row;  // logit row, -1 if none
      int restore = -1, save = -1;  // snapshots loaded before / saved after the chunk
      int end = 0;                  // the chunk's end position
      int ndraft = 0;               // a verify chunk: the fed token, then this many drafts
    };
    uint64_t ticket = 0;
    std::vector<Item> items;
    bool share = false;    // decodes alone, for decode_share
    bool compete = false;  // submitted while requests decoded beside prefills
    std::chrono::steady_clock::time_point t_submit{};
  };

  StepModel& model_;
  EngineConfig cfg_;
  int max_context_ = 0, page_tokens_ = 0, slots_ = 0;

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::vector<std::unique_ptr<Seq>> incoming_;
  std::vector<std::pair<uint64_t, FinishReason>> aborts_;
  bool stop_ = false;
  uint64_t next_id_ = 1;

  // Engine-thread state.
  // decode_share: seconds of long prefill steps that carried decodes, and of the decode-only steps given them, while
  // requests decode beside prefills; the last step's completion
  double share_prefill_s_ = 0, share_decode_s_ = 0;
  std::chrono::steady_clock::time_point last_done_{};
  std::deque<std::unique_ptr<Seq>> waiting_;
  std::vector<std::unique_ptr<Seq>> running_;  // admission order
  std::deque<InFlight> inflight_;              // submitted steps, oldest first
  std::vector<int32_t> free_pages_, free_slots_;
  // Prefix cache. A page is free (in free_pages_), referenced by running sequences, or cached and
  // unreferenced (in evictable_, oldest first). Snapshots likewise (free_snaps_, snap_lru_).
  struct PageInfo {
    uint64_t hash = 0;
    int refs = 0;
    bool cached = false;
    std::list<int32_t>::iterator lru;
  };
  struct SnapInfo {
    uint64_t hash = 0;
    int refs = 0;
    bool cached = false;
    bool io = false;     // being read from the store: not evictable, not takeable
    bool stale = false;  // a rolling decode snapshot a later one superseded: dropped first
    std::list<int>::iterator lru;
  };
  bool cache_on_ = false;
  bool spec_on_ = false;  // speculative decoding with the model's drafter
  int spec_max_ = 0;      // drafts verified per step at most
  std::vector<PageInfo> page_info_;
  std::list<int32_t> evictable_;
  std::unordered_map<uint64_t, int32_t> page_by_hash_;
  std::vector<SnapInfo> snap_info_;
  std::vector<int> free_snaps_;
  std::list<int> snap_lru_;
  std::unordered_map<uint64_t, int> snap_by_hash_;
  bool store_on_ = false;
  std::unique_ptr<PrefixStore> store_;
  int io_pending_ = 0;
  uint8_t* stage_ = nullptr;  // the I/O thread's page buffer
  std::chrono::steady_clock::time_point next_sweep_;
  uint64_t io_ids_ = 0;
  std::mutex io_mu_;  // the queue and the completions; never held while taking mu_
  std::condition_variable io_cv_;
  std::deque<IoJob> io_q_;
  std::vector<IoDone> io_done_;
  bool io_stop_ = false;
  std::atomic<bool> io_abandon_{false};  // shutdown past store_flush_ms: the job in progress stops at its next page
  std::atomic<bool> io_ready_{false};  // a completion is waiting (set under mu_, so the loop cannot miss it)
  std::thread io_thread_;
  std::vector<int32_t> tables_;
  bool tables_dirty_ = true;
  std::vector<float> logits_;
  uint64_t admit_counter_ = 0;

  mutable std::mutex stats_mu_;
  EngineStats stats_;
  int iter_prefill_seqs_ = 0, iter_decode_seqs_ = 0;  // sequences of the step completed in this iterate()
  std::thread thread_;
};

}  // namespace unholy::engine
