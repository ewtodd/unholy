// unholy-allreduce-bench: what a tensor-parallel split of the cards' layers would pay per token for its all-reduces.
//
// The two R9700s (behind the PEX switch) exchange a partial sum of ROWS rows x 3072 fp32 values (one layer's
// attention or MoE output), EXCHANGES times per token (Hy4 flash: 42 layers x 2), each exchange a dependency: a
// producer kernel writes this card's partial, the next kernel needs both cards' sum. Per variant, the same chain is
// timed with the exchange and without it (the local chain: the same kernels, reading this card's partial twice), and
// the difference per exchange and per token is printed:
//   peer-flags   the partial in the producer's fine-grained memory; its last block raises a flag in the peer's
//                fine-grained memory (a remote system-scope store); the consumer's kernel spins on its own flag, then
//                pulls the peer's partial (the transport rule: the reader pulls; DECISIONS 2026-10-11)
//   stream-ops   hipStreamWriteValue32 / hipStreamWaitValue32 on coherent host flags between the two kernels, the
//                partial pulled from the peer's (coarse-grained) memory
// Every sum is checked against the expected values at the end.
//
//   unholy-allreduce-bench [--rows 1,8,64] [--tokens 200] [--exchanges 84]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#define CHECK(x)                                                                                   \
  do {                                                                                             \
    hipError_t e_ = (x);                                                                           \
    if (e_ != hipSuccess) {                                                                        \
      std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));     \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

namespace {

constexpr int kWidth = 3072;

__device__ inline uint32_t sys_load(const uint32_t* p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ inline void sys_store(uint32_t* p, uint32_t v) {
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ inline float value(uint32_t seq, int card, int i) {
  return float((seq * 7u + uint32_t(card) * 13u + uint32_t(i)) % 1000u);
}

// This card's partial for exchange `seq`; with peer_flag, the last block to finish raises it (after a system fence).
__global__ void produce_kernel(float* part, int n, uint32_t seq, int card, uint32_t* done, uint32_t* peer_flag) {
  for (int i = int(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += int(gridDim.x * blockDim.x))
    part[i] = value(seq, card, i);
  if (!peer_flag) return;
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint32_t prev = atomicAdd(done, 1u);
    if (prev + 1 == gridDim.x) {  // the last block: every block's partial is out
      __threadfence_system();
      atomicExch(done, 0u);
      sys_store(peer_flag, seq);
    }
  }
}

// sum = mine + other once own_flag (raised by the peer) reaches seq; with own_flag null, no wait.
__global__ void reduce_kernel(const float* mine, const float* other, float* sum, int n, const uint32_t* own_flag,
                              uint32_t seq, unsigned long long timeout, uint32_t* error) {
  if (own_flag) {
    if (threadIdx.x == 0) {
      const uint64_t t0 = wall_clock64();
      while (sys_load(own_flag) < seq)
        if (wall_clock64() - t0 > timeout) {
          atomicExch(error, 1u);
          break;
        }
    }
    __syncthreads();
  }
  for (int i = int(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += int(gridDim.x * blockDim.x))
    sum[i] = mine[i] + other[i];
}

struct Card {
  int dev = 0;
  hipStream_t st = nullptr;
  float* part_fine = nullptr;    // fine-grained: written by this card, pulled by the peer
  float* part_coarse = nullptr;  // coarse-grained: the stream-ops variant's partial
  float* sum = nullptr;
  uint32_t* flag = nullptr;      // fine-grained, polled here, written by the peer
  uint32_t* done = nullptr;      // produce_kernel's block counter
  uint32_t* error = nullptr;
};

}  // namespace

int main(int argc, char** argv) {
  std::vector<int> rows_list = {1, 8, 64};
  int tokens = 200, exchanges = 84;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--rows") {
      rows_list.clear();
      std::stringstream ss(v);
      for (std::string t; std::getline(ss, t, ',');) rows_list.push_back(std::stoi(t));
    } else if (a == "--tokens") tokens = std::stoi(v);
    else if (a == "--exchanges") exchanges = std::stoi(v);
    else {
      std::fprintf(stderr, "usage: unholy-allreduce-bench [--rows 1,8,64] [--tokens 200] [--exchanges 84]\n");
      return 2;
    }
  }
  int count = 0;
  CHECK(hipGetDeviceCount(&count));
  std::vector<int> cards;
  int khz = 0;
  for (int d = 0; d < count; ++d) {
    hipDeviceProp_t p;
    CHECK(hipGetDeviceProperties(&p, d));
    if (!p.integrated) cards.push_back(d);
  }
  if (cards.size() < 2) {
    std::fprintf(stderr, "needs two discrete cards\n");
    return 1;
  }
  CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, cards[0]));
  const int max_rows = *std::max_element(rows_list.begin(), rows_list.end());
  const size_t max_n = size_t(max_rows) * kWidth;
  Card c[2];
  for (int k = 0; k < 2; ++k) {
    c[k].dev = cards[size_t(k)];
    CHECK(hipSetDevice(c[k].dev));
    hipError_t e = hipDeviceEnablePeerAccess(cards[size_t(1 - k)], 0);
    if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) CHECK(e);
    (void)hipGetLastError();
    CHECK(hipStreamCreateWithFlags(&c[k].st, hipStreamNonBlocking));
    CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&c[k].part_fine), max_n * 4, hipDeviceMallocFinegrained));
    CHECK(hipMalloc(&c[k].part_coarse, max_n * 4));
    CHECK(hipMalloc(&c[k].sum, max_n * 4));
    CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&c[k].flag), 64, hipDeviceMallocFinegrained));
    CHECK(hipMalloc(&c[k].done, 64));
    CHECK(hipMalloc(&c[k].error, 64));
    CHECK(hipMemset(c[k].flag, 0, 64));
    CHECK(hipMemset(c[k].done, 0, 64));
    CHECK(hipMemset(c[k].error, 0, 64));
    CHECK(hipDeviceSynchronize());
  }
  uint32_t* host_flags = nullptr;  // stream-ops: [card] written by that card's stream, waited on by the other's
  CHECK(hipHostMalloc(&host_flags, 256, hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent));
  std::memset(host_flags, 0, 256);
  const unsigned long long timeout = (unsigned long long)khz * 2000;  // 2 s
  uint32_t seq = 0;
  std::printf("cards %d and %d; %d exchanges per token, %d tokens per run\n", c[0].dev, c[1].dev, exchanges, tokens);
  for (const int rows : rows_list) {
    const int n = rows * kWidth;
    const int blocks = std::max(1, std::min(64, (n + 2047) / 2048));
    const auto run = [&](int variant) {  // 0: local chain, 1: peer-flags, 2: stream-ops
      for (int k = 0; k < 2; ++k) {
        CHECK(hipSetDevice(c[k].dev));
        CHECK(hipDeviceSynchronize());
      }
      const auto t0 = std::chrono::steady_clock::now();
      for (int it = 0; it < tokens * exchanges; ++it) {
        ++seq;
        for (int k = 0; k < 2; ++k) {
          Card& me = c[k];
          Card& peer = c[1 - k];
          CHECK(hipSetDevice(me.dev));
          if (variant == 1) {
            produce_kernel<<<blocks, 256, 0, me.st>>>(me.part_fine, n, seq, k, me.done, peer.flag);
            reduce_kernel<<<blocks, 256, 0, me.st>>>(me.part_fine, peer.part_fine, me.sum, n, me.flag, seq, timeout,
                                                     me.error);
          } else if (variant == 2) {
            produce_kernel<<<blocks, 256, 0, me.st>>>(me.part_coarse, n, seq, k, me.done, nullptr);
            CHECK(hipStreamWriteValue32(me.st, host_flags + 16 * k, seq, 0));
            CHECK(hipStreamWaitValue32(me.st, host_flags + 16 * (1 - k), seq, hipStreamWaitValueGte, 0xffffffffu));
            reduce_kernel<<<blocks, 256, 0, me.st>>>(me.part_coarse, peer.part_coarse, me.sum, n, nullptr, seq, timeout,
                                                     me.error);
          } else {
            produce_kernel<<<blocks, 256, 0, me.st>>>(me.part_coarse, n, seq, k, me.done, nullptr);
            reduce_kernel<<<blocks, 256, 0, me.st>>>(me.part_coarse, me.part_coarse, me.sum, n, nullptr, seq, timeout,
                                                     me.error);
          }
        }
      }
      for (int k = 0; k < 2; ++k) {
        CHECK(hipSetDevice(c[k].dev));
        CHECK(hipStreamSynchronize(c[k].st));
      }
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      // Check the last exchange's sums (and errors) on both cards.
      bool ok = true;
      std::vector<float> h(static_cast<size_t>(n));
      for (int k = 0; k < 2; ++k) {
        uint32_t err = 0;
        CHECK(hipSetDevice(c[k].dev));
        CHECK(hipMemcpy(&err, c[k].error, 4, hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(h.data(), c[k].sum, size_t(n) * 4, hipMemcpyDeviceToHost));
        ok &= err == 0;
        for (int i = 0; i < n; ++i) {
          const auto v = [&](int card) { return float((seq * 7u + uint32_t(card) * 13u + uint32_t(i)) % 1000u); };
          const float want = variant == 0 ? 2 * v(k) : v(0) + v(1);
          if (h[size_t(i)] != want) {
            ok = false;
            break;
          }
        }
      }
      return std::make_pair(s, ok);
    };
    run(1);  // warm-up (and peer mappings)
    const auto base = run(0), flags = run(1), ops = run(2);
    const double per = 1e6 / (double(tokens) * exchanges);
    const auto line = [&](const char* name, std::pair<double, bool> r) {
      const double extra_us = (r.first - base.first) * per;
      std::printf("rows %3d  %-11s %7.2f us per exchange (%+6.2f us over the local chain), %5.2f ms per token  %s\n",
                  rows, name, r.first * per, extra_us, extra_us * exchanges / 1e3, r.second ? "sums ok" : "WRONG SUMS");
    };
    std::printf("rows %3d  local chain %7.2f us per exchange (two kernels on each card)  %s\n", rows, base.first * per,
                base.second ? "sums ok" : "WRONG SUMS");
    line("peer-flags", flags);
    line("stream-ops", ops);
    std::fflush(stdout);
  }
  return 0;
}
