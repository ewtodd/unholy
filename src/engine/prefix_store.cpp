#include "engine/prefix_store.hpp"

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

namespace unholy::engine {

namespace fs = std::filesystem;

namespace {

constexpr uint32_t kFormat = 1;
constexpr char kPageMagic[8] = {'U', 'H', 'P', 'F', 'X', 'P', 'G', '1'};
constexpr char kSnapMagic[8] = {'U', 'H', 'P', 'F', 'X', 'S', 'N', '1'};
constexpr size_t kKeysOffset = 128;  // a page header's keys start here

uint64_t mix64(uint64_t x) {  // splitmix64 finalizer
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

struct RecordHeader {
  char magic[8];
  uint32_t version;
  uint32_t page_tokens;
  uint64_t hash;
  uint64_t aux;    // a page: the previous page's hash; a snapshot: the boundary's check hash
  int64_t index;   // a page: its index in the chain; a snapshot: the pages before its boundary
  uint64_t payload_bytes;
  uint64_t payload_sum;
  uint64_t keys_sum;     // a page: of its keys
  uint64_t header_sum;   // of the fields above
};
static_assert(sizeof(RecordHeader) <= kKeysOffset);

uint64_t header_sum(const RecordHeader& h) {
  return store_checksum(reinterpret_cast<const uint8_t*>(&h), offsetof(RecordHeader, header_sum));
}

int64_t now_s() {
  return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

bool aligned(const PrefixStore::Segs& segs) {
  for (const auto& [p, n] : segs)
    if (uintptr_t(p) % 4096 != 0 || n % 4096 != 0) return false;
  return true;
}

// open(2) with O_DIRECT when the buffers allow it and the file system takes it.
int open_file(const std::string& path, int flags, bool direct) {
  if (direct) {
    const int fd = ::open(path.c_str(), flags | O_DIRECT, 0644);
    if (fd >= 0 || errno != EINVAL) return fd;
  }
  return ::open(path.c_str(), flags, 0644);
}

bool io_all(int fd, bool write, uint8_t* p, size_t n, off_t off, std::string& err, const std::string& path) {
  for (size_t done = 0; done < n;) {
    const ssize_t r = write ? ::pwrite(fd, p + done, n - done, off + off_t(done)) : ::pread(fd, p + done, n - done, off + off_t(done));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) {
      err = std::string(write ? "write " : "read ") + path + ": " + (r < 0 ? std::strerror(errno) : "short file");
      return false;
    }
    done += size_t(r);
  }
  return true;
}

uint64_t segs_sum(const PrefixStore::Segs& segs, uint64_t exact) {
  uint64_t sum = 0, left = exact;
  for (const auto& [p, n] : segs) {
    const size_t k = size_t(std::min<uint64_t>(left, n));
    sum = mix64(sum ^ store_checksum(p, k));
    left -= k;
  }
  return sum;
}

// A store record anywhere under the directory: <key>/p/<hh>/<hash>.pg or <key>/s/<hh>/<hash>.sn (1: page, 2: snapshot);
// 0: some other file, which the store neither counts nor deletes.
int record_kind(const fs::path& p) {
  const std::string name = p.filename().string(), kind = p.parent_path().parent_path().filename().string();
  if (name.size() != 19) return 0;
  if (kind == "p" && name.compare(16, 3, ".pg") == 0) return 1;
  if (kind == "s" && name.compare(16, 3, ".sn") == 0) return 2;
  return 0;
}

bool parse_name(const std::string& name, const char* ext, uint64_t& h) {
  if (name.size() != 16 + 3 || name.compare(16, 3, ext) != 0) return false;
  char* end = nullptr;
  h = std::strtoull(name.substr(0, 16).c_str(), &end, 16);
  return end && *end == '\0';
}

}  // namespace

uint64_t store_checksum(const uint8_t* p, size_t n) {
  uint64_t h[8];
  for (int l = 0; l < 8; ++l) h[l] = 0x9e3779b97f4a7c15ull * uint64_t(l + 1);
  size_t i = 0;
  for (; i + 64 <= n; i += 64)
    for (int l = 0; l < 8; ++l) {
      uint64_t w;
      std::memcpy(&w, p + i + size_t(l) * 8, 8);
      h[l] = (h[l] ^ w) * 0xff51afd7ed558ccdull;
      h[l] ^= h[l] >> 32;
    }
  uint64_t t = n;
  for (int l = 0; l < 8; ++l) t = mix64(t + h[l]);
  for (; i < n; ++i) t = mix64(t + p[i]);
  return t;
}

PrefixStore::~PrefixStore() { std::free(hdr_); }

size_t PrefixStore::header_bytes(bool page) const {
  return page ? padded(kKeysOffset + 8 * size_t(cfg_.page_tokens)) : 4096;
}

std::string PrefixStore::page_path(uint64_t h) const {
  char b[48];
  std::snprintf(b, sizeof b, "/p/%02x/%016llx.pg", unsigned(h >> 56), (unsigned long long)h);
  return root_ + b;
}

std::string PrefixStore::snap_path(uint64_t h) const {
  char b[48];
  std::snprintf(b, sizeof b, "/s/%02x/%016llx.sn", unsigned(h >> 56), (unsigned long long)h);
  return root_ + b;
}

void PrefixStore::add(bool page, uint64_t h, uint64_t bytes, int64_t mtime) {
  std::lock_guard lk(mu_);
  auto& m = page ? pages_ : snaps_;
  const auto [it, fresh] = m.try_emplace(h, Entry{bytes, mtime});
  if (!fresh) {
    key_bytes_ -= it->second.bytes;
    it->second = {bytes, mtime};
  }
  key_bytes_ += bytes;
}

void PrefixStore::forget(bool page, uint64_t h) {
  std::lock_guard lk(mu_);
  auto& m = page ? pages_ : snaps_;
  if (const auto it = m.find(h); it != m.end()) {
    key_bytes_ -= it->second.bytes;
    m.erase(it);
  }
}

bool PrefixStore::open(const PrefixStoreConfig& cfg, std::string& err) {
  cfg_ = cfg;
  if (cfg_.dir.empty() || cfg_.key.empty() || cfg_.page_tokens <= 0 || cfg_.page_bytes == 0) {
    err = "prefix store: needs a directory, a key and the page geometry";
    return false;
  }
  root_ = cfg_.dir + "/" + cfg_.key;
  std::error_code ec;
  fs::create_directories(root_ + "/p", ec);
  if (!ec) fs::create_directories(root_ + "/s", ec);
  if (ec) {
    err = "prefix store: creating " + root_ + ": " + ec.message();
    return false;
  }
  hdr_cap_ = std::max(header_bytes(true), header_bytes(false));
  hdr_ = static_cast<uint8_t*>(std::aligned_alloc(4096, hdr_cap_));
  if (!hdr_) {
    err = "prefix store: out of memory";
    return false;
  }
  // The index: this key's entries; other keys' bytes count toward the budget; leftover temporary files go.
  const fs::path own(root_);
  for (auto it = fs::recursive_directory_iterator(cfg_.dir, fs::directory_options::skip_permission_denied, ec);
       !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
    if (!it->is_regular_file(ec)) continue;
    const fs::path& p = it->path();
    const std::string name = p.filename().string();
    if (name.size() > 4 && name.compare(name.size() - 4, 4, ".tmp") == 0 && record_kind(p.parent_path() / name.substr(0, name.size() - 4))) {
      fs::remove(p, ec);  // a record's write the last run did not finish
      ec.clear();
      continue;
    }
    if (record_kind(p) == 0) continue;  // not the store's
    struct stat st{};
    if (::stat(p.c_str(), &st) != 0) continue;
    const uint64_t bytes = uint64_t(st.st_size);
    const std::string parent = p.parent_path().parent_path().string();
    uint64_t h = 0;
    if (parent == root_ + "/p" && parse_name(name, ".pg", h)) add(true, h, bytes, st.st_mtim.tv_sec);
    else if (parent == root_ + "/s" && parse_name(name, ".sn", h)) add(false, h, bytes, st.st_mtim.tv_sec);
    else other_bytes_ += bytes;
  }
  if (ec) {
    err = "prefix store: indexing " + cfg_.dir + ": " + ec.message();
    return false;
  }
  return true;
}

bool PrefixStore::has_page(uint64_t h) const {
  std::lock_guard lk(mu_);
  return pages_.count(h) > 0;
}

bool PrefixStore::has_snap(uint64_t h) const {
  std::lock_guard lk(mu_);
  return snaps_.count(h) > 0;
}

PrefixStore::Stats PrefixStore::stats() const {
  std::lock_guard lk(mu_);
  return {int(pages_.size()), int(snaps_.size()), key_bytes_ + other_bytes_};
}

bool PrefixStore::write_record(const std::string& path, const uint8_t* header, size_t hbytes, const Segs& payload,
                               std::string& err) {
  std::error_code ec;
  fs::create_directories(fs::path(path).parent_path(), ec);
  const std::string tmp = path + ".tmp";
  const int fd = open_file(tmp, O_WRONLY | O_CREAT | O_TRUNC, aligned(payload));
  if (fd < 0) {
    err = "open " + tmp + ": " + std::strerror(errno);
    return false;
  }
  bool ok = io_all(fd, true, const_cast<uint8_t*>(header), hbytes, 0, err, tmp);
  off_t off = off_t(hbytes);
  for (const auto& [p, n] : payload) {
    if (!ok) break;
    ok = io_all(fd, true, p, n, off, err, tmp);
    off += off_t(n);
  }
  if (::close(fd) != 0 && ok) {
    err = "close " + tmp + ": " + std::strerror(errno);
    ok = false;
  }
  if (ok && ::rename(tmp.c_str(), path.c_str()) != 0) {
    err = "rename " + tmp + ": " + std::strerror(errno);
    ok = false;
  }
  if (!ok) ::unlink(tmp.c_str());
  return ok;
}

bool PrefixStore::read_record(const std::string& path, uint8_t* header, size_t hbytes, const Segs& payload,
                              std::string& err) {
  const int fd = open_file(path, O_RDONLY, aligned(payload));
  if (fd < 0) {
    err = "open " + path + ": " + std::strerror(errno);
    return false;
  }
  bool ok = io_all(fd, false, header, hbytes, 0, err, path);
  off_t off = off_t(hbytes);
  for (const auto& [p, n] : payload) {
    if (!ok) break;
    ok = io_all(fd, false, p, n, off, err, path);
    off += off_t(n);
  }
  ::close(fd);
  return ok;
}

bool PrefixStore::write_page(uint64_t h, uint64_t parent, int index, const uint64_t* keys, const uint8_t* payload,
                             std::string& err) {
  const size_t hb = header_bytes(true);
  std::memset(hdr_, 0, hb);
  RecordHeader rh{};
  std::memcpy(rh.magic, kPageMagic, 8);
  rh.version = kFormat;
  rh.page_tokens = uint32_t(cfg_.page_tokens);
  rh.hash = h;
  rh.aux = parent;
  rh.index = index;
  rh.payload_bytes = cfg_.page_bytes;
  rh.payload_sum = store_checksum(payload, cfg_.page_bytes);
  rh.keys_sum = store_checksum(reinterpret_cast<const uint8_t*>(keys), 8 * size_t(cfg_.page_tokens));
  rh.header_sum = header_sum(rh);
  std::memcpy(hdr_, &rh, sizeof rh);
  std::memcpy(hdr_ + kKeysOffset, keys, 8 * size_t(cfg_.page_tokens));
  const Segs body{{const_cast<uint8_t*>(payload), page_buffer_bytes()}};
  if (!write_record(page_path(h), hdr_, hb, body, err)) return false;
  add(true, h, hb + page_buffer_bytes(), now_s());
  return true;
}

bool PrefixStore::read_page(uint64_t h, uint64_t parent, int index, const uint64_t* keys, uint8_t* payload,
                            std::string& err) {
  const size_t hb = header_bytes(true);
  const std::string path = page_path(h);
  const Segs body{{payload, page_buffer_bytes()}};
  if (!read_record(path, hdr_, hb, body, err)) return false;
  RecordHeader rh;
  std::memcpy(&rh, hdr_, sizeof rh);
  const bool same = std::memcmp(rh.magic, kPageMagic, 8) == 0 && rh.version == kFormat &&
                    rh.header_sum == header_sum(rh) && rh.page_tokens == uint32_t(cfg_.page_tokens) && rh.hash == h &&
                    rh.aux == parent && rh.index == index && rh.payload_bytes == cfg_.page_bytes &&
                    std::memcmp(hdr_ + kKeysOffset, keys, 8 * size_t(cfg_.page_tokens)) == 0;
  if (!same) {
    err = path + ": not this page (header, chain or tokens differ)";
    return false;
  }
  if (store_checksum(payload, cfg_.page_bytes) != rh.payload_sum) {
    err = path + ": payload checksum differs";
    return false;
  }
  touch_page(h);
  return true;
}

bool PrefixStore::write_snap(uint64_t h, uint64_t check, int npages, const Segs& segs, std::string& err) {
  uint64_t bytes = 0;
  for (const auto& s : segs) bytes += s.second;
  RecordHeader rh{};
  std::memcpy(rh.magic, kSnapMagic, 8);
  rh.version = kFormat;
  rh.page_tokens = uint32_t(cfg_.page_tokens);
  rh.hash = h;
  rh.aux = check;
  rh.index = npages;
  rh.payload_bytes = bytes;
  rh.payload_sum = segs_sum(segs, bytes);
  rh.header_sum = header_sum(rh);
  std::memset(hdr_, 0, 4096);
  std::memcpy(hdr_, &rh, sizeof rh);
  if (!write_record(snap_path(h), hdr_, 4096, segs, err)) return false;
  add(false, h, 4096 + bytes, now_s());
  return true;
}

bool PrefixStore::read_snap(uint64_t h, uint64_t check, int npages, const Segs& segs, std::string& err) {
  uint64_t bytes = 0;
  for (const auto& s : segs) bytes += s.second;
  const std::string path = snap_path(h);
  if (!read_record(path, hdr_, 4096, segs, err)) return false;
  RecordHeader rh;
  std::memcpy(&rh, hdr_, sizeof rh);
  const bool same = std::memcmp(rh.magic, kSnapMagic, 8) == 0 && rh.version == kFormat &&
                    rh.header_sum == header_sum(rh) && rh.page_tokens == uint32_t(cfg_.page_tokens) && rh.hash == h &&
                    rh.aux == check && rh.index == npages && rh.payload_bytes == bytes;
  if (!same) {
    err = path + ": not this snapshot (header or boundary differs)";
    return false;
  }
  if (segs_sum(segs, bytes) != rh.payload_sum) {
    err = path + ": payload checksum differs";
    return false;
  }
  touch_snap(h);
  return true;
}

void PrefixStore::touch_page(uint64_t h) {
  const int64_t t = now_s();
  if (::utimensat(AT_FDCWD, page_path(h).c_str(), nullptr, 0) != 0) return;
  std::lock_guard lk(mu_);
  if (const auto it = pages_.find(h); it != pages_.end()) it->second.mtime = t;
}

void PrefixStore::touch_snap(uint64_t h) {
  const int64_t t = now_s();
  if (::utimensat(AT_FDCWD, snap_path(h).c_str(), nullptr, 0) != 0) return;
  std::lock_guard lk(mu_);
  if (const auto it = snaps_.find(h); it != snaps_.end()) it->second.mtime = t;
}

void PrefixStore::remove_page(uint64_t h) {
  ::unlink(page_path(h).c_str());
  forget(true, h);
}

void PrefixStore::remove_snap(uint64_t h) {
  ::unlink(snap_path(h).c_str());
  forget(false, h);
}

PrefixStore::SweepResult PrefixStore::sweep(int64_t keep_after) {
  struct File {
    std::string path;
    uint64_t bytes;
    int64_t mtime;
    int own;  // 1: this key's page, 2: its snapshot, 0: other
    uint64_t hash;
  };
  std::vector<File> files;
  std::error_code ec;
  for (auto it = fs::recursive_directory_iterator(cfg_.dir, fs::directory_options::skip_permission_denied, ec);
       !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
    if (!it->is_regular_file(ec)) continue;
    const fs::path& p = it->path();
    const std::string name = p.filename().string();
    if (name.size() > 4 && name.compare(name.size() - 4, 4, ".tmp") == 0) continue;  // a write in progress
    if (record_kind(p) == 0) continue;  // not the store's: never counted, never deleted
    struct stat st{};
    if (::stat(p.c_str(), &st) != 0) continue;
    const std::string parent = p.parent_path().parent_path().string();
    uint64_t h = 0;
    int own = 0;
    if (parent == root_ + "/p" && parse_name(name, ".pg", h)) own = 1;
    else if (parent == root_ + "/s" && parse_name(name, ".sn", h)) own = 2;
    files.push_back({p.string(), uint64_t(st.st_size), int64_t(st.st_mtim.tv_sec), own, h});
  }
  SweepResult r;
  const auto drop = [&](const File& f) {
    if (::unlink(f.path.c_str()) != 0) return false;
    if (f.own) forget(f.own == 1, f.hash);
    ++r.files;
    r.bytes += f.bytes;
    return true;
  };
  const int64_t oldest = now_s() - int64_t(cfg_.max_age_days) * 86400;
  uint64_t total = 0;
  std::vector<const File*> live;
  for (const File& f : files) {
    if (cfg_.max_age_days > 0 && f.mtime < oldest && drop(f)) continue;
    total += f.bytes;
    live.push_back(&f);
  }
  if (cfg_.budget_bytes > 0 && total > cfg_.budget_bytes) {
    std::sort(live.begin(), live.end(), [](const File* a, const File* b) { return a->mtime < b->mtime; });
    const uint64_t target = cfg_.budget_bytes / 10 * 9;
    for (const File* f : live) {
      if (total <= target || f->mtime >= keep_after) break;
      if (drop(*f)) total -= f->bytes;
    }
  }
  std::lock_guard lk(mu_);
  other_bytes_ = total >= key_bytes_ ? total - key_bytes_ : 0;
  return r;
}

}  // namespace unholy::engine
