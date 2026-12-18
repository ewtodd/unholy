#include "engine/engine.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace unholy::engine {

const char* finish_reason_name(FinishReason r) {
  switch (r) {
    case FinishReason::None: return "";
    case FinishReason::Stop: return "stop";
    case FinishReason::Length: return "length";
    case FinishReason::Abort: return "abort";
    case FinishReason::Error: return "error";
  }
  return "";
}

struct Engine::Seq {
  uint64_t id = 0;
  GenRequest req;
  Sink sink;
  Sampler sampler;
  std::vector<int32_t> tokens;  // prompt + generated
  std::vector<MropeBlock> mrope;  // the images' M-RoPE layouts (Hy4), in slot order
  int n_prompt = 0;
  int computed = 0;             // positions submitted to the model (cache valid once their steps complete)
  int slot = -1;
  std::vector<int32_t> pages;   // logical page -> physical page
  uint64_t admitted = 0;
  GenOutput out;                // pending delivery
  bool done = false;
  int inflight = 0;             // submitted steps that include this sequence and have not completed
  bool awaiting_logits = false; // one of them samples its next token
  bool abort_pending = false;   // aborted while in flight: finished when the last such step completes
  bool admitted_once = false;
  FinishReason abort_reason = FinishReason::Abort;
  // Request log.
  std::chrono::steady_clock::time_point t_submit, t_admit, t_first;
  bool first_token = false;
  bool first_token_counted = false;  // its first delivered token is in the first_token_seconds counter
  int preemptions = 0, spec_steps = 0, spec_drafted = 0, spec_accepted = 0;
  // Prefix cache.
  std::vector<uint64_t> hashes;  // chained hash of each full page of `tokens`, computed as needed
  int registered = 0;            // leading pages entered in the cache (or found there)
  int done_pos = 0;              // positions whose steps have completed
  int restore = -1;              // snapshot to load into the slot with the next chunk
  bool loading = false;          // its prefix is being read from the store (load_id): not scheduled until done
  bool load_pending = false;     // match_prefix planned that read (load_job); admission starts it
  IoJob load_job;
  uint64_t load_id = 0;
  bool cached_by_load = false;   // its first admission counted the stored prefix as cached tokens
  int saved_pages = 0;           // its deepest boundary with a snapshot (saved or matched), in pages: what persist() writes
  uint64_t saved_hash = 0;
  int cut_pages = 0;             // the prompt's last boundary, once saved (persist() writes it too)
  uint64_t cut_hash = 0;
  int prefill_prev = -1;         // its last prefill save short of that boundary, superseded by the next
  uint64_t prefill_prev_hash = 0;
  bool waiting_slot = false;       // its save at the prompt's last boundary waits for a RAM slot (since slot_wait)
  std::chrono::steady_clock::time_point slot_wait;
  int cut = 0;                   // the prompt's last page boundary: a prefill chunk ends there to save state
  int last_save = 0;             // position of the last state save
  int rolling = -1;              // the snapshot decoding saved last, superseded by the next
  uint64_t rolling_hash = 0;
  int cached = 0;                // prompt tokens served from the cache at the first admission
  // Speculative decoding: the drafter's proposals for the tokens after the last sampled one.
  std::vector<int32_t> drafts;
  std::vector<float> draft_conf;

  Seq(uint64_t id_, GenRequest r, Sink s, uint64_t seed)
      : id(id_), req(std::move(r)), sink(std::move(s)), sampler(req.sampling, seed) {
    for (const GenImage& im : req.images)
      if (im.mrope_rows > 0) mrope.push_back({im.start, im.mrope_rows, im.mrope_cols});
  }
  int generated() const { return int(tokens.size()) - n_prompt; }
};

Engine::Engine(StepModel& model, EngineConfig cfg) : Engine(model, cfg, true) {}

Engine::Engine(StepModel& model, EngineConfig cfg, bool start) : model_(model), cfg_(cfg) {
  page_tokens_ = model_.page_tokens();
  max_context_ = model_.max_pages_per_seq() * page_tokens_;
  if (cfg_.max_context > 0) max_context_ = std::min(max_context_, cfg_.max_context);
  cfg_.max_batch_tokens = std::min(cfg_.max_batch_tokens > 0 ? cfg_.max_batch_tokens : model_.max_tokens(),
                                   model_.max_tokens());
  cache_on_ = cfg_.prefix_cache && model_.num_snapshots() > 0;
  spec_max_ = std::min({cfg_.spec_drafts, model_.draft_block(), model_.max_verify() - 1});
  spec_on_ = spec_max_ > 0;
  page_info_.resize(size_t(model_.num_pages()));
  if (cache_on_) {
    snap_info_.resize(size_t(model_.num_snapshots()));
    for (int s = model_.num_snapshots() - 1; s >= 0; --s) free_snaps_.push_back(s);
  }
  if (cache_on_) init_store();
  slots_ = model_.max_slots();
  if (cfg_.max_running > 0) slots_ = std::min(slots_, cfg_.max_running);
  for (int s = slots_ - 1; s >= 0; --s) free_slots_.push_back(s);
  for (int p = model_.num_pages() - 1; p >= 0; --p) free_pages_.push_back(p);
  tables_.assign(size_t(model_.max_slots()) * model_.max_pages_per_seq(), 0);
  stats_.total_pages = stats_.free_pages = model_.num_pages();
  stats_.slots = slots_;
  stats_.store_on = store_on_;
  if (start) thread_ = std::thread([this] { loop(); });
}

Engine::~Engine() {
  {
    std::lock_guard lk(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
  while (!inflight_.empty()) {
    try {
      model_.wait(inflight_.front().ticket, logits_);
    } catch (const std::exception&) {
    }
    inflight_.pop_front();
  }
  for (auto& s : incoming_) finish(*s, FinishReason::Abort);
  for (auto& s : waiting_) finish(*s, FinishReason::Abort);
  for (auto& s : running_) finish(*s, FinishReason::Abort);  // (persisting what they computed)
  if (io_thread_.joinable()) {
    // The store's queued writes get store_flush_ms (the model copies the pages; no step is needed).
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(cfg_.store_flush_ms);
    while (io_pending_ > 0 && std::chrono::steady_clock::now() < deadline)
      if (!poll_io()) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    if (io_pending_ > 0) std::fprintf(stderr, "engine: prefix store: %d jobs left unwritten at shutdown\n", io_pending_);
    io_abandon_ = true;
    {
      std::lock_guard lk(io_mu_);
      io_stop_ = true;
    }
    io_cv_.notify_all();
    io_thread_.join();
  }
  std::free(stage_);
}

uint64_t Engine::submit(GenRequest req, Sink sink) {
  std::lock_guard lk(mu_);
  const uint64_t id = next_id_++;
  auto s = std::make_unique<Seq>(id, std::move(req), std::move(sink), cfg_.seed * 0x9e3779b97f4a7c15ull + id);
  s->tokens = s->req.prompt;
  s->n_prompt = int(s->tokens.size());
  s->out.prompt_tokens = s->n_prompt;
  s->sampler.set_prompt(s->tokens);
  s->t_submit = std::chrono::steady_clock::now();
  incoming_.push_back(std::move(s));
  cv_.notify_all();
  return id;
}

void Engine::abort(uint64_t id, FinishReason why) {
  std::lock_guard lk(mu_);
  aborts_.emplace_back(id, why);
  cv_.notify_all();
}

EngineStats Engine::stats() const {
  std::lock_guard lk(stats_mu_);
  return stats_;
}

void Engine::finish(Seq& s, FinishReason r, const std::string& err) {
  if (s.done) return;
  s.done = true;
  if (r != FinishReason::Error) persist(s);
  release(s);
  s.out.finished = true;
  s.out.reason = r;
  s.out.error = err;
  s.out.completion_tokens = s.generated();
  if (cfg_.on_finish) {
    const auto now = std::chrono::steady_clock::now();
    const auto sec = [](auto d) { return std::chrono::duration<double>(d).count(); };
    RequestLog l;
    l.id = s.id;
    l.tag = s.req.tag;
    l.reason = r;
    l.error = err;
    l.prompt_tokens = s.n_prompt;
    l.cached_tokens = s.cached;
    l.completion_tokens = s.out.completion_tokens;
    l.images = int(s.req.images.size());
    l.preemptions = s.preemptions;
    l.queue_s = sec((s.admitted_once ? s.t_admit : now) - s.t_submit);
    if (s.first_token) {
      l.ttft_s = sec(s.t_first - s.t_submit);
      l.prefill_s = sec(s.t_first - s.t_admit);
      l.decode_s = sec(now - s.t_first);
    }
    l.spec_steps = s.spec_steps;
    l.spec_drafted = s.spec_drafted;
    l.spec_accepted = s.spec_accepted;
    cfg_.on_finish(l);
  }
  if (s.sink) {
    note_first_token(s);
    s.sink(std::move(s.out));
  }
  s.out = GenOutput{};
}

void Engine::note_first_token(Seq& s) {
  if (s.first_token_counted || s.out.tokens.empty()) return;
  s.first_token_counted = true;
  const double d = std::chrono::duration<double>(std::chrono::steady_clock::now() - s.t_submit).count();
  std::lock_guard lk(stats_mu_);
  stats_.first_token_seconds += d;
  ++stats_.first_tokens;
}

void Engine::unref_page(int32_t p) {
  PageInfo& pi = page_info_[size_t(p)];
  if (--pi.refs > 0) return;
  if (pi.cached) pi.lru = evictable_.insert(evictable_.end(), p);
  else free_pages_.push_back(p);
}

void Engine::unref_pages(Seq& s) {
  // Tail first: a sequence's last pages become evictable before its first ones.
  for (auto it = s.pages.rbegin(); it != s.pages.rend(); ++it) unref_page(*it);
  s.pages.clear();
}

void Engine::release(Seq& s) {
  unref_pages(s);
  // A started read holds its own references on its pages and keeps its RAM snapshot (io) until it completes (poll_io);
  // one not started gives them back here.
  s.loading = s.load_pending = false;
  s.load_job = IoJob{};
  if (s.restore >= 0) put_snapshot(s.restore);
  s.restore = -1;
  if (s.slot >= 0) free_slots_.push_back(s.slot);
  s.slot = -1;
  s.computed = s.done_pos = s.registered = s.cut = s.last_save = s.saved_pages = s.cut_pages = 0;
  s.saved_hash = s.cut_hash = 0;
  s.prefill_prev = -1;
  s.rolling = -1;
  s.drafts.clear();
}

int32_t Engine::take_page() {
  int32_t p;
  if (!free_pages_.empty()) {
    p = free_pages_.back();
    free_pages_.pop_back();
  } else {
    p = evictable_.front();
    evictable_.pop_front();
    PageInfo& pi = page_info_[size_t(p)];
    page_by_hash_.erase(pi.hash);
    pi.cached = false;
  }
  page_info_[size_t(p)].refs = 1;
  return p;
}

void Engine::write_table(const Seq& s) {
  const size_t w = size_t(model_.max_pages_per_seq());
  std::copy(s.pages.begin(), s.pages.end(), tables_.begin() + ptrdiff_t(size_t(s.slot) * w));
  tables_dirty_ = true;
}

namespace {
uint64_t mix64(uint64_t x) {  // splitmix64 finalizer
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}
}  // namespace

// What a page hash takes for position p: the token, or for an image block's positions the image's hash
// and the offset in the block (every image block's ids are the same few type ids).
uint64_t Engine::token_key(const Seq& s, int p) const {
  for (const GenImage& im : s.req.images)
    if (p >= im.start && p < im.start + im.len) return mix64(im.hash + uint64_t(p - im.start));
  return uint32_t(s.tokens[size_t(p)]);
}

void Engine::hash_pages(Seq& s, int npages) {
  while (int(s.hashes.size()) < npages) {
    const size_t i = s.hashes.size();
    uint64_t h = i ? s.hashes.back() : 0x243f6a8885a308d3ull;
    for (int k = 0; k < page_tokens_; ++k)
      h = mix64(h + 0x9e3779b97f4a7c15ull + token_key(s, int(i) * page_tokens_ + k));
    s.hashes.push_back(h);
  }
}

// The deepest page boundary (short of the last token, which must be computed for its logits) whose pages are all
// cached and whose state was saved: take the pages and the snapshot. With the store, pages and snapshots it has count
// too, when the pool and the RAM snapshots have room to read them back (the sequence then waits for that, loading).
void Engine::match_prefix(Seq& s) {
  const int limit = (int(s.tokens.size()) - 1) / page_tokens_;
  if (!cache_on_ || limit <= 0) return;
  hash_pages(s, limit);
  int ram = 0, any = 0;  // deepest boundary in memory only; deepest with the store's pages and snapshots too
  bool pool_run = true, any_ram_snap = false;
  for (int i = 0; i < limit; ++i) {
    const uint64_t h = s.hashes[size_t(i)];
    if (!page_by_hash_.count(h)) {
      pool_run = false;
      if (!store_on_ || !store_->has_page(h)) break;
    }
    // Never resume inside a whole image block: its tokens see the whole block.
    const int boundary = (i + 1) * page_tokens_;
    bool inside = false;
    if (model_.whole_image_blocks())
      for (const GenImage& im : s.req.images) inside |= boundary > im.start && boundary < im.start + im.len;
    if (inside) continue;
    const bool ram_snap = snap_by_hash_.count(h) > 0;
    if (ram_snap && pool_run) ram = i + 1;
    if (ram_snap || (store_on_ && store_->has_snap(h))) any = i + 1, any_ram_snap = ram_snap;
  }
  int best = ram;
  if (any > ram) {
    // Room to read it back: pool pages for the stored ones (beside the first chunk's and the running sequences'
    // headroom, as admission asks, and not counting this prefix's own evictable pages), and a RAM slot for a stored
    // snapshot. Otherwise the memory-only match.
    int missing = 0, own_evictable = 0;
    for (int i = 0; i < any; ++i) {
      const auto it = page_by_hash_.find(s.hashes[size_t(i)]);
      if (it == page_by_hash_.end()) ++missing;
      else own_evictable += page_info_[size_t(it->second)].refs == 0;
    }
    const int first = std::min(int(s.tokens.size()) - any * page_tokens_, cfg_.max_batch_tokens);
    const int after = (any * page_tokens_ + first + page_tokens_ - 1) / page_tokens_ - any;
    if (missing + after + int(running_.size()) <= available_pages() - own_evictable && (any_ram_snap || snapshot_available()))
      best = any;
  }
  if (best == 0) return;
  // The pool's pages first (referenced, so taking pages for the stored ones cannot evict them), then the stored ones.
  s.pages.assign(size_t(best), -1);
  for (int i = 0; i < best; ++i)
    if (const auto it = page_by_hash_.find(s.hashes[size_t(i)]); it != page_by_hash_.end()) {
      PageInfo& pi = page_info_[size_t(it->second)];
      if (pi.refs++ == 0) evictable_.erase(pi.lru);
      s.pages[size_t(i)] = it->second;
    }
  IoJob job;
  job.kind = IoJob::Load;
  for (int i = 0; i < best; ++i) {
    if (s.pages[size_t(i)] >= 0) continue;
    const int32_t p = take_page();
    s.pages[size_t(i)] = p;
    job.pages.push_back({p, s.hashes[size_t(i)], i ? s.hashes[size_t(i - 1)] : 0, i, page_keys(s, i)});
  }
  const uint64_t hb = s.hashes[size_t(best - 1)];
  if (const auto it = snap_by_hash_.find(hb); it != snap_by_hash_.end()) {
    SnapInfo& si = snap_info_[size_t(it->second)];
    if (si.refs++ == 0 && !si.io) snap_lru_.erase(si.lru);  // (a snapshot being read is not in the LRU)
    si.stale = false;
    s.restore = it->second;
  } else {
    s.restore = take_snapshot();
    job.snap = s.restore;
    job.snap_hash = hb;
    job.snap_check = boundary_check(s, best);
    job.snap_pages = best;
  }
  if (!job.pages.empty() || job.snap >= 0) {
    s.load_pending = true;
    s.load_job = std::move(job);
  }
  s.computed = s.done_pos = s.last_save = best * page_tokens_;
  s.registered = best;  // (the stored pages are entered when their read completes)
  s.saved_pages = best;
  s.saved_hash = hb;
}

// Enters the sequence's completed full pages into the cache (a page whose hash is already there stays
// private to the sequence and is freed with it).
void Engine::register_pages(Seq& s) {
  const int full = std::min(s.done_pos / page_tokens_, int(s.pages.size()));
  if (full <= s.registered) return;
  hash_pages(s, full);
  for (int i = s.registered; i < full; ++i) {
    const int32_t p = s.pages[size_t(i)];
    PageInfo& pi = page_info_[size_t(p)];
    if (!pi.cached && page_by_hash_.emplace(s.hashes[size_t(i)], p).second) {
      pi.hash = s.hashes[size_t(i)];
      pi.cached = true;
    }
  }
  s.registered = full;
}

// A cached snapshot that can be discarded without losing the prefix (it is superseded, or the store has it).
bool Engine::droppable(int id) const {
  const SnapInfo& si = snap_info_[size_t(id)];
  return si.stale || (store_on_ && store_->has_snap(si.hash));
}

bool Engine::snapshot_available() const { return !free_snaps_.empty() || !snap_lru_.empty(); }

// A free RAM snapshot, else a cached one: first one that loses nothing (superseded, or the store has it), else the least
// recently used.
int Engine::take_snapshot() {
  int id;
  if (!free_snaps_.empty()) {
    id = free_snaps_.back();
    free_snaps_.pop_back();
  } else if (!snap_lru_.empty()) {
    auto it = snap_lru_.begin();
    if (store_on_) {
      const auto d = std::find_if(snap_lru_.begin(), snap_lru_.end(), [&](int i) { return droppable(i); });
      if (d != snap_lru_.end()) it = d;
    }
    id = *it;
    snap_lru_.erase(it);
    snap_by_hash_.erase(snap_info_[size_t(id)].hash);
    snap_info_[size_t(id)].cached = false;
    snap_info_[size_t(id)].stale = false;
  } else {
    return -1;
  }
  snap_info_[size_t(id)].refs = 1;
  return id;
}

void Engine::put_snapshot(int id) {
  SnapInfo& si = snap_info_[size_t(id)];
  if (--si.refs > 0 || si.io) return;  // an I/O in flight settles it when it completes
  settle_snapshot(id);
}

// An unreferenced snapshot with no I/O in flight: cached (evictable) or free.
void Engine::settle_snapshot(int id) {
  SnapInfo& si = snap_info_[size_t(id)];
  if (si.cached) si.lru = snap_lru_.insert(snap_lru_.end(), id);
  else free_snaps_.push_back(id);
}

// Whether a chunk ending at `end` saves the slot's state: on page boundaries, at the prompt's last one,
// at every one decoding completes, and every 16 pages of prefill up to 256 pages (64 to 1024, then 256;
// with 256-token pages: every 4k tokens up to 64k, 16k up to 256k, then 64k).
bool Engine::save_at(const Seq& s, int end, bool decode) const {
  if (end % page_tokens_ != 0) return false;
  if (decode || end == s.cut) return true;
  const int pages = end / page_tokens_;
  const int stride = page_tokens_ * (pages <= 256 ? 16 : pages <= 1024 ? 64 : 256);
  return end - s.last_save >= stride;
}

// The prompt's last page boundary, where a prefill chunk ends to save state (0: none past the cached prefix).
void Engine::set_cut(Seq& s) {
  s.cut = (int(s.tokens.size()) - 1) / page_tokens_ * page_tokens_;
  for (const GenImage& im : s.req.images)  // not inside a whole image block
    if (model_.whole_image_blocks() && s.cut > im.start && s.cut < im.start + im.len) s.cut = im.start / page_tokens_ * page_tokens_;
  if (s.cut <= s.computed) s.cut = 0;
}

// A prefix whose snapshot could not be read: the sequence starts over from position 0 in its slot.
void Engine::drop_prefix(Seq& s) {
  unref_pages(s);
  if (s.restore >= 0) put_snapshot(s.restore);
  s.restore = -1;
  s.computed = s.done_pos = s.registered = s.last_save = s.saved_pages = s.cut_pages = 0;
  s.saved_hash = s.cut_hash = 0;
  s.prefill_prev = -1;
  set_cut(s);
}

void Engine::preempt(Seq& s) {
  release(s);
  ++s.preemptions;
  {
    std::lock_guard lk(stats_mu_);
    ++stats_.preemptions;
  }
}

bool Engine::alloc_pages(Seq& s, int upto) {
  const size_t need = size_t((upto + page_tokens_ - 1) / page_tokens_);
  if (need <= s.pages.size()) return true;
  if (need - s.pages.size() > size_t(available_pages())) return false;
  while (s.pages.size() < need) s.pages.push_back(take_page());
  write_table(s);
  return true;
}

void Engine::intake() {
  std::vector<std::unique_ptr<Seq>> in;
  std::vector<std::pair<uint64_t, FinishReason>> aborts;
  {
    std::lock_guard lk(mu_);
    in.swap(incoming_);
    aborts.swap(aborts_);
  }
  for (auto& s : in) {
    if (s->n_prompt == 0) finish(*s, FinishReason::Error, "empty prompt");
    else if (s->n_prompt >= max_context_)
      finish(*s, FinishReason::Error,
             "prompt of " + std::to_string(s->n_prompt) + " tokens does not fit the context of " +
                 std::to_string(max_context_));
    else if (std::any_of(s->req.images.begin(), s->req.images.end(), [&](const GenImage& im) {
               return (model_.whole_image_blocks() && im.len > cfg_.max_batch_tokens - slots_) || im.start < 0 ||
                      im.start + im.len > s->n_prompt || !im.rows;
             }))
      finish(*s, FinishReason::Error, "an image block does not fit one step (or lies outside the prompt)");
    else waiting_.push_back(std::move(s));
  }
  for (const auto& [id, why] : aborts) {
    for (auto it = waiting_.begin(); it != waiting_.end(); ++it)
      if ((*it)->id == id) {
        finish(**it, why);
        waiting_.erase(it);
        break;
      }
    for (auto it = running_.begin(); it != running_.end(); ++it)
      if ((*it)->id == id) {
        if ((*it)->inflight > 0) {
          (*it)->abort_pending = true;  // its step still uses the slot's state; finish on completion
          (*it)->abort_reason = why;
        } else {
          finish(**it, why);
          running_.erase(it);
        }
        break;
      }
  }
}

bool Engine::iterate() {
  intake();
  const bool polled = poll_io();
  const auto t_start = std::chrono::steady_clock::now();
  iter_prefill_seqs_ = iter_decode_seqs_ = 0;
  const int budget0 = cfg_.max_batch_tokens;

  // Admission: a free slot, pages for the request's first chunk (after any cached prefix), and a page of
  // headroom for every running sequence (so decoders crossing a page boundary do not immediately
  // preempt the newcomer).
  while (!waiting_.empty() && !free_slots_.empty()) {
    Seq& s = *waiting_.front();
    match_prefix(s);
    const int first = std::min(int(s.tokens.size()) - s.computed, budget0);
    const int need =
        (s.computed + first + page_tokens_ - 1) / page_tokens_ - int(s.pages.size()) + int(running_.size());
    if (need > available_pages()) {
      release(s);  // gives the matched prefix back
      break;
    }
    s.slot = free_slots_.back();
    free_slots_.pop_back();
    write_table(s);
    s.admitted = ++admit_counter_;
    if (cache_on_) set_cut(s);
    if (!s.admitted_once) {
      s.admitted_once = true;
      s.t_admit = std::chrono::steady_clock::now();
      s.cached = s.computed;
      s.cached_by_load = s.load_pending;
      s.out.cached_tokens = s.cached;
      std::lock_guard lk(stats_mu_);
      stats_.prompt_tokens += uint64_t(s.n_prompt);
      stats_.cached_tokens += uint64_t(s.cached);
    }
    if (s.load_pending) start_load(s);
    running_.push_back(std::move(waiting_.front()));
    waiting_.pop_front();
  }
  bool submitted = false, completed = false;
  if (running_.empty() && inflight_.empty()) {
    if (!waiting_.empty()) {
      // Nothing runs and the head does not fit an empty pool: it never will.
      finish(*waiting_.front(), FinishReason::Error, "request does not fit the page pool");
      waiting_.pop_front();
      completed = true;
    }
  } else {
    submitted = int(inflight_.size()) < model_.max_inflight() && submit_step(budget0);
    if (!inflight_.empty() && (int(inflight_.size()) >= model_.max_inflight() || !submitted)) {
      complete_step();
      completed = true;
    }
  }
  if (store_on_ && std::chrono::steady_clock::now() >= next_sweep_) {
    next_sweep_ = std::chrono::steady_clock::now() + std::chrono::seconds(cfg_.store_sweep_s);
    IoJob sw;
    sw.kind = IoJob::Sweep;
    queue_job(std::move(sw));
  }
  // Counts refreshed on every path (an abort during intake can empty the running set).
  const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  std::lock_guard lk(stats_mu_);
  if (submitted || completed) stats_.busy_seconds += dt;
  // Sequence-seconds, paired with the token counters complete_step() bumps in this same iteration: the
  // step that completed here carried iter_prefill_seqs_ sequences contributing prefill tokens and
  // iter_decode_seqs_ contributing decode tokens, and this iteration's dt is the time the engine spent to
  // retire it. With max_inflight > 1 a step is submitted in one iteration and completes in a later one, so
  // charging the running sequences at submit time would pair time with tokens that arrive later; charging
  // the completing step's own sequences keeps delta decode_tokens / delta decode_seq_seconds equal to the
  // tokens per sequence per second (each iteration retires one step, so dt is one step interval). A
  // sequence counts toward decode only when the step fed it exactly its decode row(s) with logits (the
  // same split as prefill_tokens / decode_tokens). Waiting sequences are in no step: neither phase.
  stats_.prefill_seq_seconds += dt * iter_prefill_seqs_;
  stats_.decode_seq_seconds += dt * iter_decode_seqs_;
  stats_.running = int(running_.size());
  stats_.waiting = int(waiting_.size());
  stats_.free_pages = available_pages();
  stats_.cached_pages = int(page_by_hash_.size());
  stats_.snapshots = int(snap_by_hash_.size());
  stats_.free_snapshots = int(free_snaps_.size() + snap_lru_.size());
  stats_.snapshot_io = io_pending_;
  stats_.store_on = store_on_;
  if (store_) {
    const PrefixStore::Stats st = store_->stats();
    stats_.store_pages = st.pages;
    stats_.store_snaps = st.snaps;
    stats_.store_bytes = st.bytes;
  }
  return submitted || completed || polled;
}

// Plans and submits one step over the sequences that are not waiting for logits: decoding sequences
// first (one token each), then prefill chunks in admission order. Returns false if nothing was
// submitted.
bool Engine::submit_step(int budget0) {
  std::vector<InFlight::Item> plan;
  // decode_share: requests decoding beside others' prefills take a step of their own while they have had less than
  // their share of the time; the counts start over when they stop competing.
  bool compete = false, share_only = false;
  {
    int prefilling = 0, decoding = 0;
    for (const auto& sp : running_) {
      const Seq& s = *sp;
      if (s.done || s.abort_pending || s.loading) continue;
      ++(int(s.tokens.size()) - s.computed > 1 ? prefilling : decoding);
    }
    compete = prefilling > 0 && decoding > 0;
  }
  if (!compete) share_prefill_s_ = share_decode_s_ = 0;
  const double share = cfg_.decode_share, ratio = share > 0 && share < 1 ? share / (1 - share) : 0;
  const bool share_turn = compete && ratio > 0 && share_decode_s_ < ratio * share_prefill_s_;
  const auto build = [&]() {
    plan.clear();
    share_only = false;
    int musts = 0, snap_budget = 0;  // saves at a prompt's last boundary planned; RAM slots they can take
    if (store_on_) {
      snap_budget = int(free_snaps_.size());
      for (const int id : snap_lru_) snap_budget += droppable(id);
    }
    int budget = budget0, logit_rows = model_.max_logit_rows();
    const auto rem = [](const Seq* s) { return int(s->tokens.size()) - s->computed; };
    // Plans up to `cap` (<= budget) tokens of s.
    const auto take = [&](Seq& s, int cap, bool decode) {
      const int remaining = rem(&s);
      int n = std::min(remaining, cap);
      // A prefill chunk that stops short of the prompt ends on a page boundary when that leaves it any
      // tokens (state is saved for the prefix cache only there).
      if (!decode && n < remaining) {
        const int aligned = (s.computed + n) / page_tokens_ * page_tokens_ - s.computed;
        if (aligned > 0) n = aligned;
      }
      if (s.cut > s.computed && s.computed + n > s.cut) n = s.cut - s.computed;
      // An image block goes into one chunk whole: stop before it, or take all of it when the step
      // has room (even past the request's cap), else wait for a step that does.
      for (const GenImage& im : s.req.images) {
        if (!model_.whole_image_blocks()) break;
        const int a = im.start, e = im.start + im.len;
        if (n <= 0 || s.computed >= e || s.computed + n <= a || s.computed + n >= e) continue;
        if (a > s.computed) n = a - s.computed;
        else n = e - s.computed <= budget ? e - s.computed : 0;
      }
      if (n <= 0) return;
      const bool logits = n == remaining;
      if (logits && logit_rows == 0) return;
      // With the store a save at the prompt's last boundary should take a RAM slot that loses nothing (a free one, or a
      // droppable one): when there is none while store writes are out (they make snapshots droppable), wait for them.
      if (store_on_ && !decode && s.cut > 0 && s.computed + n == s.cut) {
        if (musts >= snap_budget && io_pending_ > 0) {
          // (not for long: a stalled disk must not hold a request back; the save is then skipped)
          const auto t = std::chrono::steady_clock::now();
          if (!s.waiting_slot) s.waiting_slot = true, s.slot_wait = t;
          if (t - s.slot_wait < std::chrono::milliseconds(cfg_.save_wait_ms)) return;
        }
        ++musts;
      }
      s.waiting_slot = false;
      // Decoding with drafts: verify as many as the step, the context and max_tokens allow.
      int k = 0;
      if (decode && spec_on_ && !s.drafts.empty()) {
        int confident = 0;
        while (confident < int(s.drafts.size()) && s.draft_conf[size_t(confident)] >= cfg_.spec_min_conf) ++confident;
        k = std::min({confident, spec_max_, budget - 1, logit_rows - 1, max_context_ - 1 - s.computed});
        if (s.req.max_tokens > 0) k = std::min(k, s.req.max_tokens - s.generated() - 1);
        k = std::max(k, 0);
      }
      plan.push_back({&s, n + k, logits, -1, -1, -1, s.computed + n + k, k});
      budget -= n + k;
      logit_rows -= logits ? 1 + k : 0;
    };
    // Decodes first (admission order), then prefill chunks in the configured order.
    std::vector<Seq*> prefills, decodes;
    for (auto& sp : running_) {
      Seq& s = *sp;
      if (s.awaiting_logits || s.abort_pending || s.done || s.loading || rem(&s) <= 0) continue;
      (rem(&s) > 1 ? prefills : decodes).push_back(&s);
    }
    // Two micro-batches (cfg_.decode_split): a step takes half of the decoders, counting those of the step
    // in flight; the ones held back are not awaiting logits, so the next step takes them. Two halves that
    // alternate (each submitted when the other's predecessor completes) keep both cards busy; groups that
    // arrive unbalanced (one request, then seven) even out within a few steps.
    size_t ndec = decodes.size();
    if (cfg_.decode_split && model_.max_inflight() > 1 && ndec >= 2) {
      size_t fly = 0;
      for (const auto& f : inflight_)
        for (const auto& it : f.items) fly += it.logits && it.n == 1 + it.ndraft;
      ndec = std::min(ndec, std::max<size_t>(1, (fly + ndec + 1) / 2));
    }
    for (size_t i = 0; i < ndec && budget > 0; ++i) take(*decodes[i], budget, true);
    // The decodes alone this step; with theirs in flight, no prefill meanwhile (wait for it) unless nothing is.
    if (share_turn && (!plan.empty() || !inflight_.empty())) {
      share_only = !plan.empty();
      return;
    }
    if (prefills.empty() || budget == 0) return;
    const bool shortest = cfg_.prefill_order == PrefillOrder::Shortest;
    if (shortest)  // stable: admission order among equals
      std::stable_sort(prefills.begin(), prefills.end(), [&](const Seq* a, const Seq* b) { return rem(a) < rem(b); });
    const int eligible = int(running_.size() + waiting_.size());
    int thr = eligible > 1 ? cfg_.long_prefill_threshold : 0;
    if (thr > 0 && cfg_.long_prefill_adaptive) thr = std::max(thr, cfg_.max_batch_tokens / eligible);
    // Shortest first: the earliest-submitted prefill keeps a quarter of the step (at least a page), so a
    // stream of short prompts slows it but cannot stall it.
    Seq* oldest = nullptr;
    int reserve = 0;
    if (shortest && prefills.size() > 1) {
      for (Seq* s : prefills)
        if (!oldest || s->id < oldest->id) oldest = s;
      reserve = std::min({rem(oldest), budget, std::max(page_tokens_, budget / 4 / page_tokens_ * page_tokens_)});
    }
    for (Seq* s : prefills) {
      if (budget == 0) break;
      int cap = s == oldest ? budget : budget - reserve;
      if (thr > 0) cap = std::min(cap, thr);
      if (cap > 0) take(*s, cap, false);
      if (s == oldest) reserve = 0;
    }
  };
  for (;;) {
    build();
    size_t need = 0;
    for (const auto& it : plan) {
      const size_t want = size_t((it.s->computed + it.n + page_tokens_ - 1) / page_tokens_);
      need += want > it.s->pages.size() ? want - it.s->pages.size() : 0;
    }
    if (need <= size_t(available_pages())) break;
    // Preempt the most recently admitted request with nothing in flight and plan again; if every
    // candidate is in flight, let those steps complete first.
    auto victim = running_.end();
    for (auto it = running_.begin(); it != running_.end(); ++it)
      if ((*it)->inflight == 0 && (victim == running_.end() || (*it)->admitted > (*victim)->admitted)) victim = it;
    if (victim == running_.end()) return false;
    if (running_.size() == 1 && inflight_.empty()) {
      finish(**victim, FinishReason::Error, "request does not fit the page pool");
      running_.clear();
      return false;
    }
    if (inflight_.empty() || running_.size() > 1) {
      preempt(**victim);
      waiting_.push_front(std::move(*victim));
      running_.erase(victim);
    } else {
      return false;
    }
  }
  if (plan.empty()) return false;

  StepInput in;
  in.sync_saves = store_on_;  // the store reads the saves from host memory
  if (store_on_)  // the saves at a prompt's last boundary take their slots before the others do
    for (auto& it : plan)
      if (cache_on_ && it.end == it.s->cut && save_at(*it.s, it.end, it.n == 1 || it.ndraft > 0)) it.save = take_snapshot();
  for (auto& it : plan) {
    Seq& s = *it.s;
    if (!alloc_pages(s, s.computed + it.n)) throw std::logic_error("engine: page accounting");
    const int t0 = int(in.ids.size());
    if (s.restore >= 0) {
      in.restore.push_back({s.slot, s.restore});
      it.restore = s.restore;
      s.restore = -1;
    }
    if (cache_on_ && save_at(s, it.end, it.n == 1 || it.ndraft > 0)) {
      if (it.save < 0) it.save = take_snapshot();
      if (it.save >= 0) {
        in.save.push_back({s.slot, it.save});
        s.last_save = it.end;
      }
    }
    if (it.end == s.cut) s.cut = 0;
    in.chunks.push_back({s.slot, s.computed, it.n, t0, s.id,
                         uint8_t(it.ndraft > 0 ? Chunk::Verify : it.n == 1 && it.logits ? Chunk::Decode : Chunk::Prefill),
                         s.mrope.empty() ? nullptr : &s.mrope});
    for (const GenImage& im : s.req.images) {  // whole blocks lie wholly inside chunks (planning above)
      const int a = std::max(im.start, s.computed), e = std::min(im.start + im.len, s.computed + it.n - it.ndraft);
      if (a >= e) continue;
      const size_t dim = im.rows->size() / size_t(im.len);
      in.image_rows.push_back({t0 + a - s.computed, e - a, im.rows->data() + size_t(a - im.start) * dim});
      if (model_.whole_image_blocks()) in.image_spans.push_back({s.slot, im.span_start, im.span_end});
    }
    const int fed = it.n - it.ndraft;  // tokens of the sequence; the rest are drafts
    for (int k = 0; k < it.n; ++k) {
      in.ids.push_back(k < fed ? s.tokens[size_t(s.computed + k)] : s.drafts[size_t(k - fed)]);
      in.pos.push_back(s.computed + k);
    }
    if (it.ndraft > 0) in.backup.push_back({s.slot, s.computed, it.n});
    if (it.logits) {  // a verify chunk wants every row (its token and each draft are judged)
      it.row = int(in.logit_rows.size());
      for (int k = it.ndraft > 0 ? 0 : it.n - 1; k < it.n; ++k) in.logit_rows.push_back(t0 + k);
    }
  }
  if (tables_dirty_) {
    model_.set_block_tables(tables_);
    tables_dirty_ = false;
  }
  uint64_t ticket = 0;
  try {
    ticket = model_.submit(in);
  } catch (const std::exception& e) {
    fail_all(std::string("step failed: ") + e.what());
    return false;
  }
  for (auto& it : plan) {
    it.s->computed += it.n;
    ++it.s->inflight;
    it.s->awaiting_logits |= it.logits;
  }
  inflight_.push_back({ticket, std::move(plan), share_only, compete, std::chrono::steady_clock::now()});
  return true;
}

// Waits for the oldest submitted step, samples the sequences it ends, delivers their tokens.
void Engine::complete_step() {
  InFlight f = std::move(inflight_.front());
  inflight_.pop_front();
  try {
    model_.wait(f.ticket, logits_);
  } catch (const std::exception& e) {
    fail_all(std::string("step failed: ") + e.what());
    return;
  }
  {  // decode_share's time: the step's, from its submission or the previous completion (steps in flight overlap)
    const auto t = std::chrono::steady_clock::now();
    const double dur = std::chrono::duration<double>(t - std::max(f.t_submit, last_done_)).count();
    last_done_ = t;
    bool has_prefill = false;
    for (const auto& it : f.items) has_prefill |= !(it.logits && it.n == 1 + it.ndraft);
    if (f.share) share_decode_s_ += dur;
    else if (has_prefill && f.compete && dur >= cfg_.decode_share_min_s) share_prefill_s_ += dur;
  }
  int prefill = 0, decode = 0;
  const int V = model_.vocab();
  // Appends a sampled token; true when it ends the sequence.
  const auto emit = [&](Seq& s, const Sampled& smp) {
    const int32_t tok = smp.token;
    s.tokens.push_back(tok);
    s.sampler.accept(tok);
    if (!s.first_token) {
      s.first_token = true;
      s.t_first = std::chrono::steady_clock::now();
    }
    const auto& ends = cfg_.eos_ids;
    const bool eos = (tok == cfg_.eos_id || std::find(ends.begin(), ends.end(), tok) != ends.end()) && !s.req.ignore_eos;
    const bool stop_id = std::find(s.req.stop_token_ids.begin(), s.req.stop_token_ids.end(), tok) !=
                         s.req.stop_token_ids.end();
    if (eos || stop_id) {
      s.out.stop_token = tok;
      s.done = true;  // finished below, once nothing of it is in flight
      s.out.reason = FinishReason::Stop;
      return true;
    }
    s.out.tokens.push_back(tok);
    s.out.samples.push_back(smp);
    if ((s.req.max_tokens > 0 && s.generated() >= s.req.max_tokens) || int(s.tokens.size()) >= max_context_) {
      s.done = true;
      s.out.reason = FinishReason::Length;
      return true;
    }
    return false;
  };
  std::vector<RingRestore> restores;
  std::vector<Seq*> sampled;
  for (const auto& it : f.items) {
    Seq& s = *it.s;
    --s.inflight;
    if (it.restore >= 0) put_snapshot(it.restore);
    const int s0 = it.end - it.n;
    // A verify chunk: the fed token, then drafts while the target agrees (speculative sampling), then
    // the target's own token (a replacement, or the bonus after the last draft).
    int valid_end = it.end, accepted = 0;
    if (it.ndraft > 0 && !s.abort_pending && !s.done) {
      bool stopped = false;
      for (int j = 0; j <= it.ndraft && !stopped; ++j) {
        const float* row = logits_.data() + size_t(it.row + j) * V;
        bool ok = false;
        const Sampled smp = j < it.ndraft ? s.sampler.verify(row, V, s.drafts[size_t(j)], ok) : s.sampler.sample(row, V);
        stopped = emit(s, smp);
        if (!ok) break;
        ++accepted;
      }
      valid_end = s0 + 1 + accepted;
      s.computed = valid_end;
      if (valid_end < it.end && !s.done) restores.push_back({s.slot, s0, valid_end, it.end});
      ++s.spec_steps;
      s.spec_drafted += it.ndraft;
      s.spec_accepted += accepted;
      std::lock_guard lk(stats_mu_);
      ++stats_.spec_steps;
      stats_.spec_drafted += uint64_t(it.ndraft);
      stats_.spec_accepted += uint64_t(accepted);
      for (int j = 0; j < std::min(it.ndraft, int(stats_.spec_pos_drafted.size())); ++j) {
        ++stats_.spec_pos_drafted[size_t(j)];
        stats_.spec_pos_accepted[size_t(j)] += j < accepted;
      }
    }
    if (cache_on_) {
      s.done_pos = std::max(s.done_pos, valid_end);
      register_pages(s);
      if (it.save >= 0) {
        if (valid_end == it.end) commit_snapshot(s, it.save, it.end);
        else put_snapshot(it.save);  // saved past a rejected draft: not the sequence's state
      }
    }
    const bool is_decode = it.n == 1 + it.ndraft && it.logits;
    (is_decode ? decode : prefill) += it.ndraft ? 1 + accepted : it.n;
    ++(is_decode ? iter_decode_seqs_ : iter_prefill_seqs_);
    if (!it.logits) continue;
    s.awaiting_logits = false;
    s.drafts.clear();
    if (s.abort_pending || s.done) continue;
    if (it.ndraft == 0) emit(s, s.sampler.sample(logits_.data() + size_t(it.row) * V, V));
    if (!s.done) sampled.push_back(&s);
  }
  // Drafts for the sequences that just sampled (and the restores of rejected positions first).
  if (spec_on_ && (!sampled.empty() || !restores.empty())) {
    std::vector<DraftReq> reqs;
    for (Seq* s : sampled)
      if (int(s->tokens.size()) - s->computed == 1 && s->computed + 1 < max_context_)
        reqs.push_back({s->slot, s->computed - 1, s->tokens.back(), s->mrope.empty() ? nullptr : &s->mrope});
    std::vector<int32_t> toks;
    std::vector<float> conf;
    try {
      model_.draft(restores, reqs, toks, conf);
    } catch (const std::exception& e) {
      fail_all(std::string("draft failed: ") + e.what());
      return;
    }
    const size_t Bd = size_t(model_.draft_block());
    size_t r = 0;
    for (Seq* s : sampled) {
      if (int(s->tokens.size()) - s->computed != 1 || s->computed + 1 >= max_context_) continue;
      s->drafts.assign(toks.begin() + ptrdiff_t(r * Bd), toks.begin() + ptrdiff_t((r + 1) * Bd));
      s->draft_conf.assign(conf.begin() + ptrdiff_t(r * Bd), conf.begin() + ptrdiff_t((r + 1) * Bd));
      ++r;
    }
  }
  for (auto& s : running_) {
    if (s->inflight > 0) continue;
    if (s->abort_pending) {
      finish(*s, s->abort_reason);
    } else if (s->done && !s->out.finished) {
      const FinishReason r = s->out.reason;
      s->done = false;  // finish() sets it again
      finish(*s, r);
    } else if (!s->done && !s->out.tokens.empty()) {
      s->out.completion_tokens = s->generated();
      note_first_token(*s);
      s->sink(std::move(s->out));
      s->out = GenOutput{};
      s->out.prompt_tokens = s->n_prompt;
      s->out.cached_tokens = s->cached;
    }
  }
  running_.erase(std::remove_if(running_.begin(), running_.end(),
                                [](const auto& s) { return s->done && s->inflight == 0; }),
                 running_.end());
  std::lock_guard lk(stats_mu_);
  ++stats_.steps;
  stats_.decode_share_steps += f.share;
  stats_.prefill_tokens += uint64_t(prefill);
  stats_.decode_tokens += uint64_t(decode);
}

// A failed step leaves the device state unknown: everything running or in flight fails.
void Engine::fail_all(const std::string& why) {
  inflight_.clear();
  for (auto& s : running_) {
    s->inflight = 0;
    finish(*s, FinishReason::Error, why);
  }
  running_.clear();
  clear_cache();
}

// Forgets every cached page and snapshot (after a failed step the device contents are unknown).
void Engine::clear_cache() {
  // Disk reads and writes in flight finish first (an error path: blocking here is fine).
  while (io_pending_ > 0) {
    if (!poll_io()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  for (const int32_t p : evictable_) {
    page_info_[size_t(p)].cached = false;
    free_pages_.push_back(p);
  }
  evictable_.clear();
  for (auto& pi : page_info_) pi.cached = false;
  page_by_hash_.clear();
  snap_by_hash_.clear();
  snap_lru_.clear();
  free_snaps_.clear();
  for (size_t i = snap_info_.size(); i-- > 0;) {
    snap_info_[i] = SnapInfo{};
    free_snaps_.push_back(int(i));
  }
}

// A state save completed: the snapshot names the boundary `end` of the sequence's tokens. Decoding saves
// at every page it completes; the save it supersedes is moved to the front of the eviction order.
void Engine::commit_snapshot(Seq& s, int id, int end) {
  hash_pages(s, end / page_tokens_);
  const uint64_t h = s.hashes[size_t(end / page_tokens_ - 1)];
  SnapInfo& si = snap_info_[size_t(id)];
  if (snap_by_hash_.emplace(h, id).second) {
    si.hash = h;
    si.cached = true;
  }
  if (end / page_tokens_ > s.saved_pages) {  // (an equal one, cached already, names the same state)
    s.saved_pages = end / page_tokens_;
    s.saved_hash = h;
  }
  const bool prompt_end = end == (s.n_prompt - 1) / page_tokens_ * page_tokens_;  // the prompt's last boundary
  if (prompt_end) {
    s.cut_pages = end / page_tokens_;
    s.cut_hash = h;
  }
  put_snapshot(id);
  // A prefill save supersedes the sequence's previous one (dropped first when a RAM slot is needed; the prompt's last
  // boundary is never superseded this way: a request repeating the prompt resumes there).
  if (si.cached && end <= s.n_prompt) {
    if (s.prefill_prev >= 0 && s.prefill_prev != id) {
      const auto f = snap_by_hash_.find(s.prefill_prev_hash);
      SnapInfo& old = snap_info_[size_t(s.prefill_prev)];
      if (f != snap_by_hash_.end() && f->second == s.prefill_prev && old.refs == 0 && !old.io && !old.stale) {
        snap_lru_.erase(old.lru);
        old.lru = snap_lru_.insert(snap_lru_.begin(), s.prefill_prev);
        old.stale = true;
      }
    }
    s.prefill_prev = prompt_end ? -1 : id;
    s.prefill_prev_hash = h;
  }
  if (!si.cached || end <= s.n_prompt) return;
  if (s.rolling >= 0 && s.rolling != id) {
    const auto f = snap_by_hash_.find(s.rolling_hash);
    SnapInfo& old = snap_info_[size_t(s.rolling)];
    if (f != snap_by_hash_.end() && f->second == s.rolling && old.refs == 0 && !old.io) {
      snap_lru_.erase(old.lru);
      old.lru = snap_lru_.insert(snap_lru_.begin(), s.rolling);
      old.stale = true;
    }
  }
  s.rolling = id;
  s.rolling_hash = h;
}

void Engine::loop() {
  for (;;) {
    {
      std::unique_lock lk(mu_);
      cv_.wait(lk, [&] {
        return stop_ || !incoming_.empty() || !aborts_.empty() || !running_.empty() || !waiting_.empty() ||
               !inflight_.empty() || io_ready_;
      });
      if (stop_) return;
    }
    // Nothing to do but wait for the disk (sequences loading): sleep until a read finishes or work arrives.
    if (!iterate() && io_pending_ > 0) {
      std::unique_lock lk(mu_);
      cv_.wait_for(lk, std::chrono::milliseconds(2),
                   [&] { return stop_ || !incoming_.empty() || !aborts_.empty() || io_ready_; });
    }
  }
}

// ---- The persistent prefix store -------------------------------------------------------------------------------

void Engine::store_fail(const std::string& why) {
  if (!store_on_) return;
  store_on_ = false;
  std::fprintf(stderr, "engine: prefix store off: %s\n", why.c_str());
}

// Opens the store and starts the I/O thread; any failure leaves it off.
void Engine::init_store() {
  if (cfg_.snapshot_dir.empty()) return;
  const size_t pb = model_.page_bytes();
  std::vector<std::pair<uint8_t*, size_t>> segs;
  model_.snapshot_host(0, segs);
  if (pb == 0 || segs.empty()) {
    std::fprintf(stderr, "engine: prefix store off: the model cannot copy its %s to host memory\n",
                 pb == 0 ? "pages" : "snapshots");
    return;
  }
  PrefixStoreConfig sc;
  sc.dir = cfg_.snapshot_dir;
  sc.key = cfg_.store_key;
  sc.budget_bytes = cfg_.store_budget_bytes;
  sc.max_age_days = cfg_.store_max_age_days;
  sc.page_tokens = page_tokens_;
  sc.page_bytes = pb;
  for (const auto& sg : segs) sc.snap_segs.push_back(sg.second);
  auto store = std::make_unique<PrefixStore>();
  std::string err;
  if (!store->open(sc, err)) {
    std::fprintf(stderr, "engine: prefix store off: %s\n", err.c_str());
    return;
  }
  stage_ = static_cast<uint8_t*>(std::aligned_alloc(4096, store->page_buffer_bytes()));
  if (!stage_) {
    std::fprintf(stderr, "engine: prefix store off: out of memory\n");
    return;
  }
  std::memset(stage_, 0, store->page_buffer_bytes());
  store_ = std::move(store);
  store_on_ = true;
  next_sweep_ = std::chrono::steady_clock::now();  // a sweep first
  const PrefixStore::Stats st = store_->stats();
  std::fprintf(stderr,
               "engine: prefix store %s: %d pages, %d snapshots (%.1f GB in %s; budget %.0f GB, entries unused %d days "
               "go); pages %.2f MB\n",
               store_->path().c_str(), st.pages, st.snaps, double(st.bytes) / 1e9, cfg_.snapshot_dir.c_str(),
               double(cfg_.store_budget_bytes) / 1e9, cfg_.store_max_age_days, double(pb) / 1e6);
  io_thread_ = std::thread([this] { io_loop(); });
}

// A second hash of the tokens before a boundary (a different function from the page chain's), stored with a snapshot.
uint64_t Engine::boundary_check(const Seq& s, int npages) const {
  uint64_t h = 0x6a09e667f3bcc909ull;
  for (int p = 0; p < npages * page_tokens_; ++p) h = mix64(h ^ (token_key(s, p) * 0xff51afd7ed558ccdull + uint64_t(p)));
  return h;
}

std::vector<uint64_t> Engine::page_keys(const Seq& s, int index) const {
  std::vector<uint64_t> k(static_cast<size_t>(page_tokens_));
  for (int j = 0; j < page_tokens_; ++j) k[size_t(j)] = token_key(s, index * page_tokens_ + j);
  return k;
}

// A finishing sequence's prefix up to its deepest snapshot into the store: pages it lacks (referenced until written),
// then the snapshot (the store's entries are touched instead). In jobs of 64 pages, the snapshot with the last.
void Engine::persist(Seq& s) {
  // (not while its prefix is being read back: those pages are still being filled, and the store has them anyway)
  if (!store_on_ || s.loading || s.load_pending || s.saved_pages <= 0 || int(s.pages.size()) < s.saved_pages) return;
  const auto rs = snap_by_hash_.find(s.saved_hash);
  if (rs == snap_by_hash_.end() && !store_->has_snap(s.saved_hash)) return;  // its state is gone
  hash_pages(s, s.saved_pages);
  IoJob job;
  for (int i = 0; i < s.saved_pages; ++i) {
    StorePage sp{-1, s.hashes[size_t(i)], i ? s.hashes[size_t(i - 1)] : 0, i, {}};
    if (!store_->has_page(sp.hash)) {
      sp.page = s.pages[size_t(i)];
      sp.keys = page_keys(s, i);
      ++page_info_[size_t(sp.page)].refs;
    }
    job.pages.push_back(std::move(sp));
    if (job.pages.size() == 64) {
      queue_job(std::move(job));
      job = IoJob{};
    }
  }
  if (rs != snap_by_hash_.end()) {
    SnapInfo& si = snap_info_[size_t(rs->second)];
    if (si.refs++ == 0 && !si.io) snap_lru_.erase(si.lru);
    job.snap = rs->second;
    job.snap_ref = true;
  }
  job.snap_hash = s.saved_hash;
  job.snap_check = boundary_check(s, s.saved_pages);
  job.snap_pages = s.saved_pages;
  queue_job(std::move(job));
  // The prompt's last boundary too, when it is not the deepest (a request repeating the prompt resumes there; its pages
  // are among the ones above).
  if (s.cut_pages > 0 && s.cut_pages < s.saved_pages) {
    IoJob cj;
    if (const auto rc = snap_by_hash_.find(s.cut_hash); rc != snap_by_hash_.end()) {
      SnapInfo& si = snap_info_[size_t(rc->second)];
      if (si.refs++ == 0 && !si.io) snap_lru_.erase(si.lru);
      cj.snap = rc->second;
      cj.snap_ref = true;
    } else if (!store_->has_snap(s.cut_hash)) {
      return;
    }
    cj.snap_hash = s.cut_hash;
    cj.snap_check = boundary_check(s, s.cut_pages);
    cj.snap_pages = s.cut_pages;
    queue_job(std::move(cj));
  }
}

// Starts the read match_prefix planned; the sequence waits (loading). The job holds its own references on the pages it
// fills, and the RAM snapshot it fills is not takeable (io), until it completes, whatever happens to the sequence.
void Engine::start_load(Seq& s) {
  IoJob job = std::move(s.load_job);
  s.load_job = IoJob{};
  s.load_pending = false;
  for (const StorePage& sp : job.pages) ++page_info_[size_t(sp.page)].refs;
  if (job.snap >= 0) snap_info_[size_t(job.snap)].io = true;
  s.loading = true;
  s.load_id = job.id = ++io_ids_;
  queue_job(std::move(job));
  std::lock_guard lk(stats_mu_);
  ++stats_.store_hits;
}

void Engine::queue_job(IoJob job) {
  ++io_pending_;
  {
    std::lock_guard lk(io_mu_);
    io_q_.push_back(std::move(job));
  }
  io_cv_.notify_one();
}

// The I/O thread: one job at a time, in queue order.
void Engine::io_loop() {
  for (;;) {
    IoDone d;
    {
      std::unique_lock lk(io_mu_);
      io_cv_.wait(lk, [&] { return io_stop_ || !io_q_.empty(); });
      if (io_stop_) return;
      d.job = std::move(io_q_.front());
      io_q_.pop_front();
    }
    if (cfg_.io_hook && d.job.kind != IoJob::Sweep) cfg_.io_hook(d.job.kind == IoJob::Persist);
    try {
      run_job(d);
    } catch (const std::exception& e) {
      d.ok = false;
      d.fatal = true;
      d.err = e.what();
    }
    {
      std::lock_guard lk(io_mu_);
      io_done_.push_back(std::move(d));
    }
    {
      std::lock_guard lk(mu_);
      io_ready_ = true;
    }
    cv_.notify_all();
  }
}

void Engine::run_job(IoDone& d) {
  IoJob& j = d.job;
  if (j.kind == IoJob::Sweep) {
    const int64_t now = std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::system_clock::now().time_since_epoch()).count();
    const PrefixStore::SweepResult r = store_->sweep(now - cfg_.store_keep_s);
    if (r.files > 0)
      std::fprintf(stderr, "engine: prefix store: swept %d files, %.2f GB\n", r.files, double(r.bytes) / 1e9);
    return;
  }
  const size_t pbuf = store_->page_buffer_bytes();
  if (j.kind == IoJob::Persist) {
    for (const StorePage& sp : j.pages) {
      if (io_abandon_) {
        d.ok = false;
        d.err = "abandoned at shutdown";
        return;
      }
      if (store_->has_page(sp.hash)) {
        store_->touch_page(sp.hash);
        continue;
      }
      if (sp.page < 0) continue;  // was stored when queued, swept since: the chain stays incomplete
      model_.copy_pages(true, {sp.page}, {stage_});
      if (!store_->write_page(sp.hash, sp.parent, sp.index, sp.keys.data(), stage_, d.err)) {
        d.ok = false;
        d.fatal = true;
        return;
      }
      d.write_bytes += pbuf;
      ++d.pages_written;
    }
    if (j.snap_hash == 0) return;
    if (store_->has_snap(j.snap_hash)) {
      store_->touch_snap(j.snap_hash);
    } else if (j.snap >= 0) {
      std::vector<std::pair<uint8_t*, size_t>> segs;
      model_.snapshot_host(j.snap, segs);
      if (!store_->write_snap(j.snap_hash, j.snap_check, j.snap_pages, segs, d.err)) {
        d.ok = false;
        d.fatal = true;
        return;
      }
      for (const auto& sg : segs) d.write_bytes += sg.second;
      ++d.snaps_written;
    }
    return;
  }
  // Load. A record that is missing, damaged or not the one asked for costs the prefix (recomputed) and is removed.
  for (const StorePage& sp : j.pages) {
    if (!store_->read_page(sp.hash, sp.parent, sp.index, sp.keys.data(), stage_, d.err)) {
      d.ok = false;
      store_->remove_page(sp.hash);
      return;
    }
    model_.copy_pages(false, {sp.page}, {stage_});
    d.read_bytes += pbuf;
  }
  if (j.snap >= 0) {
    std::vector<std::pair<uint8_t*, size_t>> segs;
    model_.snapshot_host(j.snap, segs);
    if (!store_->read_snap(j.snap_hash, j.snap_check, j.snap_pages, segs, d.err)) {
      d.ok = false;
      store_->remove_snap(j.snap_hash);
      return;
    }
    for (const auto& sg : segs) d.read_bytes += sg.second;
  }
}

// Handles the finished store jobs; true if there were any.
bool Engine::poll_io() {
  io_ready_ = false;  // before taking the completions: one that lands after sets it again
  if (io_pending_ == 0) return false;
  std::vector<IoDone> done;
  {
    std::lock_guard lk(io_mu_);
    done.swap(io_done_);
  }
  for (IoDone& d : done) {
    --io_pending_;
    IoJob& j = d.job;
    if (d.fatal) store_fail(d.err);
    {
      std::lock_guard lk(stats_mu_);
      stats_.store_read_bytes += d.read_bytes;
      stats_.store_write_bytes += d.write_bytes;
      stats_.store_pages_written += uint64_t(d.pages_written);
      stats_.store_snaps_written += uint64_t(d.snaps_written);
    }
    if (j.kind == IoJob::Persist) {
      for (const StorePage& sp : j.pages)
        if (sp.page >= 0) unref_page(sp.page);
      if (j.snap_ref) put_snapshot(j.snap);
      continue;
    }
    if (j.kind != IoJob::Load) continue;
    Seq* seq = nullptr;  // none if it was preempted, aborted or finished meanwhile
    for (auto& r : running_)
      if (r->loading && r->load_id == j.id) seq = r.get();
    // The pages read are cached like any other (also when their sequence is gone); a failed read's are not.
    for (const StorePage& sp : j.pages) {
      PageInfo& pi = page_info_[size_t(sp.page)];
      if (d.ok && !pi.cached && page_by_hash_.emplace(sp.hash, sp.page).second) {
        pi.hash = sp.hash;
        pi.cached = true;
      }
      unref_page(sp.page);
    }
    if (j.snap >= 0) {
      SnapInfo& si = snap_info_[size_t(j.snap)];
      si.io = false;
      if (d.ok) {
        si.hash = j.snap_hash;
        if (snap_by_hash_.emplace(j.snap_hash, j.snap).second) si.cached = true;
      }
      if (!seq && si.refs == 0) settle_snapshot(j.snap);
    }
    if (!d.ok && !d.fatal)
      std::fprintf(stderr, "engine: prefix store: a stored prefix could not be read back (%s); recomputing it\n",
                   d.err.c_str());
    if (seq) {
      seq->loading = false;
      seq->load_id = 0;
      if (!d.ok) {  // recomputed from the start
        drop_prefix(*seq);
        if (seq->cached_by_load) {
          std::lock_guard lk(stats_mu_);
          stats_.cached_tokens -= uint64_t(seq->cached);
          seq->cached = seq->out.cached_tokens = 0;
          seq->cached_by_load = false;
        }
      }
    }
  }
  return !done.empty();
}

}  // namespace unholy::engine

namespace unholy::engine {

std::string Engine::debug_state() const {
  std::string out = "waiting " + std::to_string(waiting_.size()) + ", running " + std::to_string(running_.size()) +
                    ", inflight " + std::to_string(inflight_.size()) + ", free slots " +
                    std::to_string(free_slots_.size()) + ", available pages " + std::to_string(available_pages()) +
                    ", cached pages " + std::to_string(page_by_hash_.size()) + "\n";
  for (const auto& s : waiting_)
    out += "waiting seq " + std::to_string(s->id) + ": tokens " + std::to_string(s->tokens.size()) + " computed " +
           std::to_string(s->computed) + " pages " + std::to_string(s->pages.size()) + "\n";
  for (const auto& s : running_) {
    out += "seq " + std::to_string(s->id) + ": tokens " + std::to_string(s->tokens.size()) + " prompt " +
           std::to_string(s->n_prompt) + " computed " + std::to_string(s->computed) + " inflight " +
           std::to_string(s->inflight) + " awaiting " + std::to_string(s->awaiting_logits) + " done " +
           std::to_string(s->done) + " abort " + std::to_string(s->abort_pending) + " drafts " +
           std::to_string(s->drafts.size()) + " cut " + std::to_string(s->cut) + " pages " +
           std::to_string(s->pages.size()) + " images";
    for (const auto& im : s->req.images) out += " [" + std::to_string(im.start) + "," + std::to_string(im.start + im.len) + ")";
    out += "\n";
  }
  return out;
}

}  // namespace unholy::engine
