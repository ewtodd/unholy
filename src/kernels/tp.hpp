// Two cards on one layer (TP2, docs/PLAN-hy4-tp2.md): the all-reduce of a partial sum between them.
//
// Each card writes its partial into one of two fine-grained exchange buffers of its own and raises a flag in the other
// card's fine-grained memory; the other card's next kernel spins on that flag, then pulls the partial (the reader pulls:
// a kernel's writes into another card's coarse-grained memory are not seen reliably, DECISIONS 2026-10-11). Exchange
// seq uses buffer seq % 2: a card overwrites a buffer only after its own wait for the exchange after the one that last
// used it, which the other card signalled after it had finished pulling. unholy-allreduce-bench measured the protocol:
// ~9 us per exchange for one row of 3072 values.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace unholy::kernels {

using bf16 = uint16_t;

struct TpExchange {
  bf16* mine[2] = {nullptr, nullptr};          // this card's exchange buffers (fine-grained, here)
  const bf16* theirs[2] = {nullptr, nullptr};  // the other card's (pulled over the switch)
  uint32_t* own_flag = nullptr;                // fine-grained, here: the other card's last published exchange
  uint32_t* peer_flag = nullptr;               // fine-grained, on the other card: this card's
  uint32_t* done = nullptr;                    // the publish kernel's block counter (here)
  uint32_t* error = nullptr;                   // mapped host memory: set to 1 when a wait timed out
  unsigned long long timeout_ticks = 0;        // wall-clock ticks a wait gives up after
  size_t capacity = 0;                         // values per buffer
};

// x [n] (this card's partial of exchange seq) becomes the sum of both cards' partials: x goes to mine[seq % 2] and the
// other card's flag is raised; once this card's flag reaches seq, x = bf16(x + theirs[seq % 2]) in fp32 (the same
// bits on both cards, as a + b = b + a). seq: the same on both cards for the same exchange, increasing by one each.
void tp_allreduce(const TpExchange& e, bf16* x, size_t n, uint32_t seq, hipStream_t st);

}  // namespace unholy::kernels
