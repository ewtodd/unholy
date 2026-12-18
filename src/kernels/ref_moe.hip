// Reference MoE kernels: router, SwiGLU, row gather / scatter-add.
#include "kernels/dev.hip.hpp"
#include "kernels/ref.hpp"
#include "rt/hip.hpp"

namespace unholy::kernels {

using namespace unholy::dev;

namespace {

inline int cdiv(size_t a, int b) { return int((a + b - 1) / b); }

__global__ void swiglu_kernel(const bf16* gate, const bf16* up, const float* w, bf16* h, int rows, int dim,
                              float limit) {
  const size_t gid = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
  if (gid >= size_t(rows) * dim) return;
  float g = bf16_to_f32(gate[gid]), u = bf16_to_f32(up[gid]);
  if (limit > 0.0f) {
    u = fminf(fmaxf(u, -limit), limit);
    g = fminf(g, limit);
  }
  float x = (g / (1.0f + expf(-g))) * u;
  if (w) x = w[gid / dim] * x;
  h[gid] = f32_to_bf16(x);
}

__global__ void gather_rows_kernel(const bf16* src, const int32_t* rows_idx, bf16* dst, int n, int dim) {
  const size_t gid = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
  if (gid >= size_t(n) * dim) return;
  const int r = int(gid / dim), c = int(gid % dim);
  dst[gid] = src[size_t(rows_idx[r]) * dim + c];
}


}  // namespace

void swiglu(const bf16* gate, const bf16* up, const float* w, bf16* h, int rows, int dim, float limit, hipStream_t st) {
  swiglu_kernel<<<cdiv(size_t(rows) * dim, 256), 256, 0, st>>>(gate, up, w, h, rows, dim, limit);
  UH_CHECK_LAUNCH();
}
void gather_rows(const bf16* src, const int32_t* rows_idx, bf16* dst, int n, int dim, hipStream_t st) {
  if (n <= 0) return;
  gather_rows_kernel<<<cdiv(size_t(n) * dim, 256), 256, 0, st>>>(src, rows_idx, dst, n, dim);
  UH_CHECK_LAUNCH();
}

}  // namespace unholy::kernels
