// TP2's all-reduce (kernels/tp.hpp).
#include "kernels/tp.hpp"

#include <algorithm>
#include <stdexcept>

#include "kernels/dev.hip.hpp"
#include "rt/hip.hpp"

namespace unholy::kernels {

using namespace unholy::dev;

namespace {

__device__ inline uint32_t sys_load(const uint32_t* p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ inline void sys_store(uint32_t* p, uint32_t v) {
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// x -> buf (16 bytes at a time where aligned); the last block to finish raises peer_flag = seq after a system fence.
__global__ void tp_publish_kernel(const bf16* __restrict__ x, bf16* __restrict__ buf, size_t n, uint32_t* done,
                                  uint32_t* peer_flag, uint32_t seq) {
  const size_t v = n / 8;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < v; i += size_t(gridDim.x) * blockDim.x)
    reinterpret_cast<uint4*>(buf)[i] = reinterpret_cast<const uint4*>(x)[i];
  for (size_t i = v * 8 + blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    buf[i] = x[i];
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint32_t prev = atomicAdd(done, 1u);
    if (prev + 1 == gridDim.x) {  // every block's rows are out
      __threadfence_system();
      atomicExch(done, 0u);
      sys_store(peer_flag, seq);
    }
  }
}

// Once own_flag reaches seq: x = bf16(x + theirs). A wait past the timeout sets *error and adds whatever is there.
__global__ void tp_reduce_kernel(bf16* __restrict__ x, const bf16* __restrict__ theirs, size_t n,
                                 const uint32_t* own_flag, uint32_t seq, unsigned long long timeout, uint32_t* error) {
  if (threadIdx.x == 0) {
    const uint64_t t0 = wall_clock64();
    while (sys_load(own_flag) < seq)
      if (wall_clock64() - t0 > timeout) {
        __hip_atomic_store(error, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        break;
      }
  }
  __syncthreads();
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    x[i] = f32_to_bf16(bf16_to_f32(x[i]) + bf16_to_f32(theirs[i]));
}

}  // namespace

void tp_allreduce(const TpExchange& e, bf16* x, size_t n, uint32_t seq, hipStream_t st) {
  if (n == 0) return;
  if (n > e.capacity) throw std::runtime_error("tp_allreduce: more values than the exchange buffers hold");
  const int b = int(seq % 2);
  // Few blocks for decode rows (each block spins once), more for prefill-sized partials.
  const int blocks = int(std::min<size_t>(256, std::max<size_t>(1, n / 8192)));
  tp_publish_kernel<<<blocks, 256, 0, st>>>(x, e.mine[b], n, e.done, e.peer_flag, seq);
  UH_CHECK_LAUNCH();
  tp_reduce_kernel<<<blocks, 256, 0, st>>>(x, e.theirs[b], n, e.own_flag, seq, e.timeout_ticks, e.error);
  UH_CHECK_LAUNCH();
}

}  // namespace unholy::kernels
