// unholy-hy4-topk-test: Hy4's indexer top-k (kernels::hy4_topk) against glm_topk, bit for bit.
// For each case, n rows of ld scores with -inf past the causal limit own = pos / 4 (and the tail random, or
// deliberately tied), checks the k selected groups including their order and -1 padding, and times both kernels.
//   unholy-hy4-topk-test [--ld 16384] [--rows 64] [--reps 3]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "kernels/glm_fast.hpp"
#include "kernels/hy4.hpp"
#include "rt/hip.hpp"

using namespace unholy;

namespace {

double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

int main(int argc, char** argv) {
  int ld = 16384, rows = 64, reps = 3;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--ld") && i + 1 < argc) ld = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--rows") && i + 1 < argc) rows = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
    else {
      std::fprintf(stderr, "unknown option %s\n", argv[i]);
      return 1;
    }
  }
  const int k = 511;
  rt::DeviceGuard g(0);
  hipStream_t st = nullptr;
  UH_CHECK(hipStreamCreate(&st));

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  rt::DeviceBuffer d_scores(0, size_t(rows) * ld * 4);
  rt::DeviceBuffer d_pos(0, size_t(rows) * 4);
  rt::DeviceBuffer d_ref(0, size_t(rows) * k * 4);
  rt::DeviceBuffer d_new(0, size_t(rows) * k * 4);
  rt::DeviceBuffer d_cand(0, kernels::glm_topk_cand_bytes(rows, ld, k));

  std::vector<float> scores(size_t(rows) * ld);
  std::vector<int32_t> pos(rows), ref(size_t(rows) * k), out(size_t(rows) * k);
  const int owns[] = {13, 128, 511, 512, 1024, 4096, std::min(ld - 1, 8192), ld - 1};
  int bad = 0;
  for (int ties = 0; ties < 2; ++ties) {
    for (int own : owns) {
      for (int r = 0; r < rows; ++r) {
        const int own_r = std::min(ld - 1, std::max(1, own + (r % 3) - 1));
        pos[size_t(r)] = 4 * own_r;
        for (int p = 0; p < ld; ++p)
          scores[size_t(r) * ld + p] =
              p < own_r ? (ties ? std::floor(dist(rng) * 64.0f) : dist(rng)) : -INFINITY;
      }
      UH_CHECK(hipMemcpyAsync(d_scores.data(), scores.data(), scores.size() * 4, hipMemcpyHostToDevice, st));
      UH_CHECK(hipMemcpyAsync(d_pos.data(), pos.data(), pos.size() * 4, hipMemcpyHostToDevice, st));
      kernels::glm_topk(d_scores.as<float>(), ld, rows, ld, k, d_ref.as<int32_t>(), d_cand.data(), st);
      kernels::hy4_topk(d_scores.as<float>(), ld, d_pos.as<int32_t>(), k, d_new.as<int32_t>(), rows, st);
      UH_CHECK(hipMemcpyAsync(ref.data(), d_ref.data(), ref.size() * 4, hipMemcpyDeviceToHost, st));
      UH_CHECK(hipMemcpyAsync(out.data(), d_new.data(), out.size() * 4, hipMemcpyDeviceToHost, st));
      UH_CHECK(hipStreamSynchronize(st));
      int diff = 0;
      for (size_t i = 0; i < ref.size(); ++i) diff += ref[i] != out[i];
      bad += diff;
      std::printf("ties=%d own=%5d: %s (%d of %zu differ)\n", ties, own, diff ? "FAIL" : "ok", diff, ref.size());
    }
  }
  // Timing at the deepest causal limit.
  for (int r = 0; r < rows; ++r) pos[size_t(r)] = 4 * (ld - 1);
  UH_CHECK(hipMemcpyAsync(d_pos.data(), pos.data(), pos.size() * 4, hipMemcpyHostToDevice, st));
  UH_CHECK(hipStreamSynchronize(st));
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < reps; ++i)
    kernels::glm_topk(d_scores.as<float>(), ld, rows, ld, k, d_ref.as<int32_t>(), d_cand.data(), st);
  UH_CHECK(hipStreamSynchronize(st));
  const double old_ms = ms_since(t0) / reps;
  t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < reps; ++i)
    kernels::hy4_topk(d_scores.as<float>(), ld, d_pos.as<int32_t>(), k, d_new.as<int32_t>(), rows, st);
  UH_CHECK(hipStreamSynchronize(st));
  const double new_ms = ms_since(t0) / reps;
  std::printf("ld=%d rows=%d k=%d: glm_topk %.3f ms, hy4_topk %.3f ms (%.2fx)\n", ld, rows, k, old_ms, new_ms,
              old_ms / new_ms);
  UH_CHECK(hipStreamDestroy(st));
  return bad ? 1 : 0;
}
