// The persistent prefix store: the KV pages and slot-state snapshots of finished requests on disk, so a prefix
// outlives the engine (restarts, llm-mode switches, redeploys) and the RAM snapshots it could not keep.
//
// One file per page and one per snapshot, named by the chained page hash the prefix cache already uses (a snapshot by
// its boundary's last page): <dir>/<key>/p/<hh>/<hash>.pg and <dir>/<key>/s/<hh>/<hash>.sn. A record is a 4096-byte
// aligned header, then the payload. A page's header holds the hash of the page before it, its index in the chain and
// the keys of its positions (what its hash was computed from), so a read checks that the record is exactly the page
// asked for and a 64-bit hash collision cannot load the wrong state; payloads carry a checksum. Files are written to a
// temporary name and renamed, so a crash leaves no partial record under a real name.
//
// `key` names what computed the entries (the model, its cache format, the flags that change cached values); entries
// under another key are never read, only swept. A file's modification time is its last use (a read or a repeated
// write touches it), so nothing else has to survive a restart. sweep() deletes every record in the directory (any key)
// unused for max_age_days, then the least recently used ones until the records are under 90% of the budget. Files that
// are not records (a routing log beside the store) are never counted or deleted.
//
// Lookups (has_page, has_snap, stats) are thread-safe; the rest is for one I/O thread.
#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace unholy::engine {

struct PrefixStoreConfig {
  std::string dir;               // the store's root (an instance's directory); entries in dir/key
  std::string key;               // what computed the entries; other keys' entries are only swept
  uint64_t budget_bytes = 0;     // every entry under dir, all keys
  int max_age_days = 30;         // unused this long: deleted
  int page_tokens = 0;
  size_t page_bytes = 0;         // a page's paged state
  std::vector<size_t> snap_segs; // a snapshot's host segments, in order
};

// 64 bits over a buffer (8 independent lanes).
uint64_t store_checksum(const uint8_t* p, size_t n);

class PrefixStore {
 public:
  using Segs = std::vector<std::pair<uint8_t*, size_t>>;
  struct Stats {
    int pages = 0, snaps = 0;  // this key's entries
    uint64_t bytes = 0;        // every entry under dir
  };
  struct SweepResult {
    int files = 0;
    uint64_t bytes = 0;
  };

  PrefixStore() = default;
  ~PrefixStore();
  PrefixStore(const PrefixStore&) = delete;
  PrefixStore& operator=(const PrefixStore&) = delete;

  // Creates the directories and indexes the entries (removing leftover temporary files); false with a reason on failure.
  bool open(const PrefixStoreConfig& cfg, std::string& err);
  const std::string& path() const { return root_; }
  size_t page_bytes() const { return cfg_.page_bytes; }
  // Payload buffers: 4096-byte aligned, padded to a multiple of 4096 (O_DIRECT).
  size_t page_buffer_bytes() const { return padded(cfg_.page_bytes); }

  bool has_page(uint64_t h) const;
  bool has_snap(uint64_t h) const;
  Stats stats() const;

  // A page: its chain hash, the previous page's (0 for the first), its index in the chain and the keys of its
  // page_tokens positions, then page_bytes of payload (from a page_buffer_bytes() buffer).
  bool write_page(uint64_t h, uint64_t parent, int index, const uint64_t* keys, const uint8_t* payload, std::string& err);
  // Reads the page into `payload` and checks it is exactly this page (hash, parent, index, keys, payload checksum).
  bool read_page(uint64_t h, uint64_t parent, int index, const uint64_t* keys, uint8_t* payload, std::string& err);
  // A snapshot at the boundary after `npages` pages: h is the last page's hash, `check` a second hash of the
  // boundary's tokens (a different function), so a collision of h alone cannot match.
  bool write_snap(uint64_t h, uint64_t check, int npages, const Segs& segs, std::string& err);
  bool read_snap(uint64_t h, uint64_t check, int npages, const Segs& segs, std::string& err);
  void touch_page(uint64_t h);
  void touch_snap(uint64_t h);
  void remove_page(uint64_t h);
  void remove_snap(uint64_t h);
  // Age, then budget (see the top). `keep_after`: entries used at or after this time (seconds since the epoch) are
  // never deleted for the budget (the ones the engine is reading or has just written).
  SweepResult sweep(int64_t keep_after);

 private:
  static size_t padded(size_t n) { return (n + 4095) / 4096 * 4096; }
  std::string page_path(uint64_t h) const;
  std::string snap_path(uint64_t h) const;
  size_t header_bytes(bool page) const;
  bool write_record(const std::string& path, const uint8_t* header, size_t hbytes, const Segs& payload, std::string& err);
  bool read_record(const std::string& path, uint8_t* header, size_t hbytes, const Segs& payload, std::string& err);
  void add(bool page, uint64_t h, uint64_t bytes, int64_t mtime);
  void forget(bool page, uint64_t h);

  PrefixStoreConfig cfg_;
  std::string root_;  // dir/key
  struct Entry {
    uint64_t bytes = 0;
    int64_t mtime = 0;
  };
  mutable std::mutex mu_;
  std::unordered_map<uint64_t, Entry> pages_, snaps_;
  uint64_t key_bytes_ = 0;    // this key's entries
  uint64_t other_bytes_ = 0;  // other keys' (as of the last sweep or open)
  uint8_t* hdr_ = nullptr;    // header scratch (the I/O thread's)
  size_t hdr_cap_ = 0;
};

}  // namespace unholy::engine
