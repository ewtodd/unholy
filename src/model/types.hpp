// Types the engines share: the paged cache's geometry, routed experts computed on another device, and a device copy
// of a checkpoint tensor.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "kernels/moe_dispatch.hpp"
#include "model/safetensors.hpp"
#include "rt/hip.hpp"

namespace unholy::model {

// Positions a KV page covers.
constexpr int kPageTokens = 256;

struct CacheGeometry {
  int max_slots = 0;          // concurrent sequences
  int max_pages_per_seq = 0;  // block-table width
  int num_pages = 0;          // physical pages per pool
};

// A device copy of one checkpoint tensor (raw bytes, optional dtype conversion): owns its buffer, or
// points into an Arena that outlives it.
struct DevTensor {
  rt::DeviceBuffer buf;
  void* ptr = nullptr;
  DType dtype = DType::Unknown;
  std::vector<int64_t> shape;
  template <typename T>
  T* p() const {
    return static_cast<T*>(ptr);
  }
  explicit operator bool() const { return ptr != nullptr; }
};

// Routed experts of a layer that live on another device. The MoE half writes the inputs of all
// (token, expert) pairs, expert-major in ascending expert order, to `in_host` (row = pair index) and
// their routing weights to `w_host`; run() computes the listed jobs into `out_host` at the same rows.
// The buffers are pinned host memory owned by the implementation (src/engine).
class RemoteExperts {
 public:
  struct Job {
    int expert, row0, cnt;
  };
  virtual ~RemoteExperts() = default;
  virtual void run(int layer, const std::vector<Job>& jobs) = 0;
  // Device-dispatch mode. Before enqueue() the card's stream has written plan_host, tiles_host (remote
  // tiles), in_host / w_host / e_host. enqueue() orders the remote computation after the card stream's
  // preceding work; join() orders the card stream's following work after it. No host waits.
  virtual bool can_enqueue() const { return false; }
  virtual void enqueue(int layer, hipStream_t card_st, int P) { throw std::runtime_error("enqueue unsupported"); }
  // enqueue() for when a card kernel already stored next_req() to req_flag() (system scope, after its writes),
  // instead of the card stream's write. Null req_flag(): unsupported.
  virtual uint32_t* req_flag() { return nullptr; }
  virtual uint32_t next_req() const { return 0; }
  virtual void enqueue_flagged(int layer, hipStream_t card_st, int P) { throw std::runtime_error("enqueue unsupported"); }
  virtual void join(hipStream_t card_st) { throw std::runtime_error("join unsupported"); }
  kernels::MoePlan* plan_host = nullptr;
  kernels::MoeTile* tiles_host = nullptr;
  int max_tiles = 0;
  uint16_t* in_host = nullptr;
  float* w_host = nullptr;
  uint16_t* out_host = nullptr;
  int32_t* e_host = nullptr;  // expert of each pair row
  size_t capacity_rows = 0;
  // Compact fp8 inputs instead of in_host (native MXFP4 experts, when quant_in()): codes [tokens, dim]
  // and e8m0 scale exponents [tokens, dim / 128] of the tokens with remote pairs, and each remote pair
  // row's index into them (p2u_host [capacity_rows]).
  virtual bool quant_in() const { return false; }
  // Combined outputs (with quant_in()): one bf16 row per token with remote pairs in out_host (the
  // remote pairs' sum, kernels::remote_combine), u2p_host [tokens, K] says which pair rows to sum.
  virtual bool combine_out() const { return false; }
  int32_t* u2p_host = nullptr;
  uint8_t* inq_host = nullptr;
  uint8_t* ins_host = nullptr;
  int32_t* p2u_host = nullptr;
};

}  // namespace unholy::model
