// unholy-nc-indexer-test: NemoChonk's indexer selection (kernels::nc_idx_scores, nc_topk) at a context depth.
// The last --rows positions of a --depth-token context score every earlier key (random e4m3 keys and queries, mixed
// sign head weights) and pick the top 2048. Checks each row's picks against a CPU selection over the same scores (the
// k largest, ties at the k-th by lowest index), their order (two ascending runs: the keys above the k-th's bin, then
// the bin's picks) and two runs' outputs for identical order; times both kernels.
//   unholy-nc-indexer-test [--depth 409600] [--rows 64] [--reps 5] [--distinct N]
// --distinct N: every key a copy of one of N keys, so each row's scores take at most N values: bins too full for the
// kernel's LDS and long runs of ties at the k-th (N = 1: all equal).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "kernels/nemochonk.hpp"
#include "rt/hip.hpp"

using namespace unholy;

namespace {

float e4m3_value(uint8_t c) {  // e4m3fn, finite codes only
  const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
  const float v = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
  return s ? -v : v;
}

uint8_t random_code(std::mt19937& rng) {
  for (;;) {
    const uint8_t c = uint8_t(rng());
    if ((c & 0x7f) != 0x7f) return c;
  }
}

uint32_t sort_key(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

int main(int argc, char** argv) {
  int depth = 409600, T = 64, reps = 5, distinct = 0;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--depth") && i + 1 < argc) depth = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--rows") && i + 1 < argc) T = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--distinct") && i + 1 < argc) distinct = std::atoi(argv[++i]);
    else {
      std::fprintf(stderr, "unknown option %s\n", argv[i]);
      return 2;
    }
  }
  constexpr int H = 4, D = 128, K = 2048, kPage = 256;
  const int width = (depth + kPage - 1) / kPage, ld = (depth + 63) / 64 * 64;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  // the index pool: one slot, pages in order; row = [128 e4m3 codes][f32 scale]
  std::vector<uint8_t> pool(size_t(width) * kPage * kernels::kNcIdxRowBytes);
  for (int j = 0; j < depth; ++j) {
    uint8_t* row = pool.data() + size_t(j) * kernels::kNcIdxRowBytes;
    if (distinct > 0 && j >= distinct) {
      std::memcpy(row, pool.data() + size_t(rng() % uint32_t(distinct)) * kernels::kNcIdxRowBytes,
                  kernels::kNcIdxRowBytes);
      continue;
    }
    for (int d = 0; d < D; ++d) row[d] = random_code(rng);
    const float s = std::ldexp(1.0f, -8 - int(rng() % 3));
    std::memcpy(row + D, &s, 4);
  }
  std::vector<int32_t> table(width), slot(T, 0), pos(T);
  for (int i = 0; i < width; ++i) table[size_t(i)] = i;
  for (int t = 0; t < T; ++t) pos[size_t(t)] = depth - T + t;
  std::vector<float> qf(size_t(T) * H * D), wf(size_t(T) * H);
  for (auto& v : qf) v = e4m3_value(random_code(rng));
  for (auto& v : wf) v = nd(rng) * 0.01f;

  rt::DeviceBuffer d_pool(0, pool.size()), d_table(0, table.size() * 4), d_slot(0, size_t(T) * 4),
      d_pos(0, size_t(T) * 4), d_qf(0, qf.size() * 4), d_wf(0, wf.size() * 4), d_scores(0, size_t(T) * ld * 4),
      d_idx(0, size_t(T) * K * 4);
  UH_CHECK(hipMemcpy(d_pool.data(), pool.data(), pool.size(), hipMemcpyHostToDevice));
  UH_CHECK(hipMemcpy(d_table.data(), table.data(), table.size() * 4, hipMemcpyHostToDevice));
  UH_CHECK(hipMemcpy(d_slot.data(), slot.data(), slot.size() * 4, hipMemcpyHostToDevice));
  UH_CHECK(hipMemcpy(d_pos.data(), pos.data(), pos.size() * 4, hipMemcpyHostToDevice));
  UH_CHECK(hipMemcpy(d_qf.data(), qf.data(), qf.size() * 4, hipMemcpyHostToDevice));
  UH_CHECK(hipMemcpy(d_wf.data(), wf.data(), wf.size() * 4, hipMemcpyHostToDevice));
  kernels::NcPaged idx{d_pool.as<uint8_t>(), d_table.as<int32_t>(), width, kPage, kernels::kNcIdxRowBytes};
  hipStream_t st;
  UH_CHECK(hipStreamCreate(&st));

  const auto scores = [&] {
    kernels::nc_idx_scores(d_qf.as<float>(), d_wf.as<float>(), d_slot.as<int32_t>(), d_pos.as<int32_t>(), idx,
                           d_scores.as<float>(), ld, depth, T, H, K, st);
  };
  const auto topk = [&] {
    kernels::nc_topk(d_scores.as<float>(), ld, d_pos.as<int32_t>(), T, K, d_idx.as<int32_t>(), st);
  };
  scores();
  topk();
  UH_CHECK(hipStreamSynchronize(st));
  std::vector<float> hs(size_t(T) * ld);
  std::vector<int32_t> first(size_t(T) * K), again(first.size());
  UH_CHECK(hipMemcpy(hs.data(), d_scores.data(), hs.size() * 4, hipMemcpyDeviceToHost));
  UH_CHECK(hipMemcpy(first.data(), d_idx.data(), first.size() * 4, hipMemcpyDeviceToHost));
  topk();
  UH_CHECK(hipStreamSynchronize(st));
  UH_CHECK(hipMemcpy(again.data(), d_idx.data(), again.size() * 4, hipMemcpyDeviceToHost));

  // CPU selection over the GPU's scores: the k largest, ties by lowest index
  int wrong_rows = 0, unsorted_rows = 0;
  size_t zeros = 0, ties_at_k = 0;
  std::vector<int32_t> order;
  int checked = 0;
  for (int t = 0; t < T; ++t) {
    if (pos[size_t(t)] < K) continue;  // rows before the k-th position attend to every key: no selection
    ++checked;
    const int n = pos[size_t(t)] + 1;
    const float* row = hs.data() + size_t(t) * ld;
    for (int j = 0; j < n; ++j) zeros += row[j] == 0.0f;
    order.resize(size_t(n));
    for (int j = 0; j < n; ++j) order[size_t(j)] = j;
    std::nth_element(order.begin(), order.begin() + (K - 1), order.end(), [&](int a, int b) {
      const uint32_t ka = sort_key(row[a]), kb = sort_key(row[b]);
      return ka != kb ? ka > kb : a < b;
    });
    std::vector<int32_t> want(order.begin(), order.begin() + K), got(first.begin() + size_t(t) * K,
                                                                     first.begin() + size_t(t + 1) * K);
    const uint32_t kth = sort_key(row[want[K - 1]]);
    for (int j = 0; j < n; ++j) ties_at_k += sort_key(row[j]) == kth;
    int descents = 0;
    for (int i = 1; i < K; ++i) descents += got[size_t(i)] < got[size_t(i - 1)];
    if (descents > 1) ++unsorted_rows;
    std::sort(want.begin(), want.end());
    std::sort(got.begin(), got.end());
    if (want != got) ++wrong_rows;
  }
  const bool same_order = first == again;
  std::printf("depth %d, %d rows (%d past the k-th position): picks %s (%d rows differ from the CPU), two runs %s%s; "
              "scores at 0: %.1f%%, keys equal to the k-th: %.2f a row\n",
              depth, T, checked, wrong_rows ? "WRONG" : "ok", wrong_rows, same_order ? "in the same order" : "in DIFFERENT orders",
              unsorted_rows ? ", NOT in two ascending runs" : ", in two ascending runs",
              checked ? 100.0 * double(zeros) / (double(checked) * depth) : 0.0, checked ? double(ties_at_k) / checked : 0.0);

  const auto time = [&](auto&& f) {
    f();
    UH_CHECK(hipStreamSynchronize(st));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    UH_CHECK(hipStreamSynchronize(st));
    return ms_since(t0) / reps;
  };
  const double ts = time(scores), tk = time(topk);
  const double score_bytes = double(T) * depth * 4;
  std::printf("scores %.3f ms (%.2f ms per 64 rows), top-k %.3f ms (%.2f ms per 64 rows, %.0f GB/s of scores)\n", ts,
              ts * 64 / T, tk, tk * 64 / T, score_bytes / tk / 1e6);
  return wrong_rows || !same_order || unsorted_rows ? 1 : 0;
}
