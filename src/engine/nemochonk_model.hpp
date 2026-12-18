// NemoChonk Nano on one device (the Strix Halo's GPU, docs/PLAN-nemochonk-nano.md): weights, the per-slot state, the
// paged fp8 caches and the step forward behind the scheduler's StepModel interface.
//
// Phase N2 (correctness): the reference's numerics with simple kernels (kernels/nemochonk.hpp) and the shared bf16
// WMMA GEMMs / MXFP4 grouped GEMM. MXFP8 linears are rounded to MXFP8 at load and kept as bf16 (exact), their inputs
// fake-quantized per 32; routed experts stay MXFP4 (tile-major, kernels/mx_moe.hpp). Steps run synchronously.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <vector>

#include "engine/step.hpp"
#include "kernels/exl3_moe.hpp"
#include "kernels/moe_dispatch.hpp"
#include "kernels/nemochonk.hpp"
#include "model/nemochonk.hpp"
#include "model/safetensors.hpp"
#include "rt/hip.hpp"

namespace unholy::engine {

struct NemoChonkGeometry {
  int max_tokens = 512;      // rows per step
  int max_logit_rows = 512;  // rows whose logits a step returns
  int max_slots = 1;
  int max_seq = 4096;        // longest sequence (the indexer's score rows are this wide)
  int page_tokens = 256;
  int num_pages = 16;
  int snapshots = 0;         // prefix snapshots (a slot's GDP and conv state at a page boundary, ~28 MB each)
};

// The first gfx1151 device (the Strix Halo's GPU) among the visible ones.
int nemochonk_find_apu();

class NemoChonkModel : public StepModel {
 public:
  // device: a HIP device id (the APU).
  NemoChonkModel(const model::NemoChonkConfig& c, const model::Checkpoint& ck, const NemoChonkGeometry& g, int device);
  ~NemoChonkModel() override;

  int vocab() const override { return c_.vocab; }
  int max_tokens() const override { return g_.max_tokens; }
  int max_logit_rows() const override { return g_.max_logit_rows; }
  int max_slots() const override { return g_.max_slots; }
  int max_pages_per_seq() const override { return (g_.max_seq + g_.page_tokens - 1) / g_.page_tokens; }
  int num_pages() const override { return g_.num_pages; }
  int page_tokens() const override { return g_.page_tokens; }
  int num_snapshots() const override { return g_.snapshots; }
  size_t snapshot_bytes() const { return snap_bytes_; }
  void set_block_tables(const std::vector<int32_t>& tables) override;
  uint64_t submit(const StepInput& in) override;
  void wait(uint64_t ticket, std::vector<float>& logits) override;

  size_t weight_bytes() const { return weight_bytes_; }

 private:
  using bf16 = uint16_t;
  struct Conn {  // a wide-residual connection's factors (host fp32, computed at load)
    float read[3] = {}, write[3] = {}, ret[3] = {};
  };
  struct Block {
    Conn attn, ffn;
    float shortcut_read[3] = {};
    rt::DeviceBuffer attn_norm, ffn_norm, shortcut_norm;
    // GDP
    rt::DeviceBuffer qkvg, db, conv_w, a_log, dt_bias, o_norm, wo;
    // sparse MQA
    rt::DeviceBuffer qkv, attn_o, q_in_w, q_in_b, wq_b, kw, k_norm_w, k_norm_b;
    // dense MLP / shared expert (MXFP8 rounded, bf16)
    rt::DeviceBuffer w1, w2;
    // MoE
    rt::DeviceBuffer gate, router_bias, down, routed_norm, up;
    rt::DeviceBuffer experts;  // [w1 codes | w1 scales | w2 codes | w2 scales] x E, tile-major
    rt::DeviceBuffer tabs;     // device pointer tables: w1 codes, w1 scales, w2 codes, w2 scales (E each)
  };

  void load(const model::Checkpoint& ck);
  void copy_state(int slot, int snap, bool to_snapshot);
  void forward(const StepInput& in);
  void gdp_mixer(const Block& b, int gi, int T, const kernels::NcBatch& batch);
  void attn_mixer(const Block& b, int ai, int T, int max_pos);
  void moe(const Block& b, int T);
  void dense_mlp(const Block& b, int T);

  model::NemoChonkConfig c_;
  NemoChonkGeometry g_;
  int dev_;
  hipStream_t st_ = nullptr;
  size_t weight_bytes_ = 0;

  std::vector<Block> blocks_;
  rt::DeviceBuffer embed_, out_w_, final_norm_;
  float readout_[3] = {};
  rt::DeviceBuffer resident_;  // uint8 [E], all 1

  // per-slot state and caches
  std::vector<rt::DeviceBuffer> conv_state_, gdp_state_, kv_pool_, idx_pool_;
  rt::DeviceBuffer tables_;
  rt::DeviceBuffer snaps_;  // [snapshots][per GDP layer: conv state, recurrent state]
  size_t snap_bytes_ = 0;
  static constexpr int kIdxRows = 64;  // the indexer selects for this many rows at a time (scores [rows][max_seq])

  // step buffers
  rt::DeviceBuffer ids_, pos_, row_slot_, logit_rows_;
  rt::DeviceBuffer X_, xn_, xq_, sc_, fn_, fq_, y_, routed_, shared_;
  rt::DeviceBuffer qkvg_, dbo_, ycv_, qn_, kn_, eg_, beta_, go_, gn_;
  rt::DeviceBuffer qkv_, ln_, qi_, kwo_, qf_, wf_, scores_, topidx_, ao_, apart_;
  rt::DeviceBuffer rlogits_, sel_, wt_, count_, off_, fill_, plan_, tiles_, rtiles_, eidx_, ewt_, row_expert_, pidx_;
  rt::DeviceBuffer rin_, xa_, eh_, ey_, racc_, rn_, sh_, dh_;
  rt::DeviceBuffer xl_, hl_, logits_;
  int max_tiles_ = 0;
  int last_rows_ = 0;
  uint64_t ticket_ = 0;
};

}  // namespace unholy::engine
