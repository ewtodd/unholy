// The interface between the scheduler and a model: batched steps over chunks of sequences.
//
// A chunk feeds positions [s0, s0 + n) of the sequence in `slot` from batch rows [t0, t0 + n). Each
// slot's chunks arrive in position order; a chunk with s0 == 0 starts a new sequence in that slot. Per
// slot state that is not paged (window ring, compressor rings) belongs to the slot; paged state (the
// compressed rows) lives in physical pages named by the slot's row of the block table.
//
// Steps are asynchronous: submit() enqueues one and returns a ticket, wait() blocks until its logits
// are ready. Up to max_inflight() steps may be outstanding (the resident model overlaps one step's
// second card with the next step's first); they execute in submission order, so a step sees every
// cache write of the steps submitted before it, and tickets are waited for in that order.
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace unholy::engine {

// Hy4's M-RoPE (three rotary planes t, h, w; transformers HYV4FlashModel.get_rope_index): an image block of
// rows x cols pad slots from slot `start` (cols counts each merged row's newline slot). Block slot (r, c) is at
// (S, S + r, S + c), S the block's first position; the positions after it continue from S + max(rows, cols); text
// has the three planes equal.
struct MropeBlock {
  int start = 0, rows = 0, cols = 0;
};
// The (t, h, w) rotary positions of a sequence's `slot` (blocks in slot order; null: plain text).
inline void mrope_position(const std::vector<MropeBlock>* blocks, int slot, int32_t out[3]) {
  int delta = 0;
  if (blocks)
    for (const MropeBlock& b : *blocks) {
      const int len = b.rows * b.cols;
      if (slot < b.start) break;
      if (slot < b.start + len) {
        const int k = slot - b.start, S = b.start + delta;
        out[0] = S;
        out[1] = S + k / b.cols;
        out[2] = S + k % b.cols;
        return;
      }
      delta += (b.rows > b.cols ? b.rows : b.cols) - len;
    }
  out[0] = out[1] = out[2] = slot + delta;
}

struct Chunk {
  int slot = 0, s0 = 0, n = 0, t0 = 0;
  // Only for the routing trace (UNHOLY_ROUTING_TRACE): the request's id and what the chunk is.
  enum Kind : uint8_t { Prefill = 0, Decode = 1, Verify = 2 };
  uint64_t seq = 0;
  uint8_t kind = Prefill;
  const std::vector<MropeBlock>* mrope = nullptr;  // the sequence's image blocks (models with M-RoPE)
};

// Prefix reuse: a snapshot holds a slot's unpaged state (window ring, compressor rings) as it was at a
// page boundary. `restore` loads one into a slot before the step's chunks run (the slot then continues
// its sequence at the snapshot's position, over pages it shares with the sequence that saved it);
// `save` copies a slot's state into one after them.
struct StateOp {
  int slot = 0, snapshot = 0;
};

// Speculative decoding. A verify chunk feeds a sequence's next token followed by drafted tokens, with
// logits for every row. Before it runs, `backup` copies the ring entries (attention windows, compressor
// and drafter rings) that its positions overwrite; once the drafts are judged, a RingRestore puts back
// the entries of the rejected positions [from, to) (s0: the backed-up chunk's first position).
struct RingBackup {
  int slot = 0, s0 = 0, n = 0;
};
struct RingRestore {
  int slot = 0, s0 = 0, from = 0, to = 0;
};
// A draft block: the sequence's token at position start + 1 (the last one sampled), drafting the
// following draft_block() tokens from the target's state at positions <= start.
struct DraftReq {
  int slot = 0, start = 0;
  int32_t token = 0;
  const std::vector<MropeBlock>* mrope = nullptr;  // as Chunk::mrope
};

// Images: an image block's embedding rows replace its tokens' embeddings (rows [n][dim] bf16 in host memory
// that outlives the step, for batch rows [t0, t0 + n)). Models with whole_image_blocks() (DeepSeek-V4-Flash's
// vision; Hy4 flash and NemoChonk Nano are not) get whole blocks and their spans: within [start, end] (IMAGE_START ..
// IMAGE_END positions of the slot's sequence) tokens see each other both ways. Otherwise image tokens are causal like
// text: a step may hold any part of a block, no spans.
struct ImageRows {
  int t0 = 0, n = 0;
  const uint16_t* rows = nullptr;
};
struct ImageSpan {
  int slot = 0, start = 0, end = 0;
};

struct StepInput {
  std::vector<Chunk> chunks;
  std::vector<int32_t> ids, pos;     // [T]
  std::vector<int32_t> logit_rows;   // batch rows whose logits are wanted
  std::vector<StateOp> restore, save;
  bool sync_saves = false;  // wait() returns only once the saves are complete in host memory (the engine reads them)
  std::vector<RingBackup> backup;
  std::vector<ImageRows> image_rows;
  std::vector<ImageSpan> image_spans;
};

class StepModel {
 public:
  virtual ~StepModel() = default;
  virtual int vocab() const = 0;
  virtual int max_tokens() const = 0;         // rows per step
  virtual int max_logit_rows() const = 0;
  virtual int max_slots() const = 0;
  virtual int max_pages_per_seq() const = 0;  // block-table width
  virtual int num_pages() const = 0;          // physical pages
  virtual int page_tokens() const = 0;
  virtual int max_inflight() const { return 1; }
  virtual int num_snapshots() const { return 0; }  // 0: no prefix reuse
  // The pinned host regions holding snapshot `id`, in a fixed order, each 4096-byte aligned and a multiple of 4096
  // long (the engine moves them to and from disk). None: the snapshots cannot go to disk.
  virtual void snapshot_host(int id, std::vector<std::pair<uint8_t*, size_t>>& segs) const { (void)id, (void)segs; }
  // The persistent prefix store (engine/prefix_store.hpp): a physical page's paged state on every device as
  // page_bytes() bytes of host memory (0: pages cannot be stored). copy_pages copies pages[i] to or from host[i]
  // (4096-byte aligned, page_bytes() rounded up to 4096) and returns when done. It runs on the engine's I/O thread
  // while steps run, so it uses its own streams and touches only the pages it is given: full pages of the cache,
  // which no step writes again (to the host), or pages taken for a sequence that is not scheduled until they are in
  // (from the host).
  virtual size_t page_bytes() const { return 0; }
  virtual void copy_pages(bool to_host, const std::vector<int32_t>& pages, const std::vector<uint8_t*>& host) {
    (void)to_host, (void)pages, (void)host;
  }
  virtual int draft_block() const { return 0; }    // tokens one draft proposes; 0: no drafter
  virtual int max_verify() const { return 0; }     // longest verify chunk (1 + drafts) backups cover
  virtual bool whole_image_blocks() const { return true; }  // see ImageRows
  // Applies `restore` (both cards' rings), then drafts for each request: tokens [reqs][draft_block()]
  // and their confidences. Runs after every submitted step that wrote these slots has completed.
  virtual void draft(const std::vector<RingRestore>& restore, const std::vector<DraftReq>& reqs,
                     std::vector<int32_t>& tokens, std::vector<float>& conf) {
    (void)restore, (void)reqs, (void)tokens, (void)conf;
  }
  // Block tables [max_slots][max_pages_per_seq] of physical page ids, for steps submitted from now on.
  virtual void set_block_tables(const std::vector<int32_t>& tables) = 0;
  virtual uint64_t submit(const StepInput& in) = 0;
  // Logits [logit_rows.size()][vocab] fp32 of the step `ticket` (the oldest outstanding one).
  virtual void wait(uint64_t ticket, std::vector<float>& logits) = 0;
  void step(const StepInput& in, std::vector<float>& logits) { wait(submit(in), logits); }
};

}  // namespace unholy::engine
