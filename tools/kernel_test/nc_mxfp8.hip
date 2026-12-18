// unholy-nc-mxfp8-test: NemoChonk's MXFP8 linears in fp8 for decode (kernels::gemv_mxfp8) against the bf16 GEMV on
// the same rounded weights, for each of the model's MXFP8 shapes at 1 / 2 / 4 / 8 rows: outputs must be bit-identical;
// times both (the weights' bytes over the time: the share of memory bandwidth the GEMV gets).
//   unholy-nc-mxfp8-test [--reps 50] [--cols C]
// --cols C: the fp8 GEMV with C columns per wave (1, 2, 4; the bf16 one as by default).
#include <hip/hip_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "kernels/gemv.hpp"
#include "kernels/nemochonk.hpp"
#include "rt/hip.hpp"

using namespace unholy;

namespace {

uint16_t bf16_of(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

}  // namespace

int main(int argc, char** argv) {
  int reps = 50, cols = 0;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--reps")) reps = std::atoi(argv[i + 1]);
    if (!std::strcmp(argv[i], "--cols")) cols = std::atoi(argv[i + 1]);
  }
  struct Shape {
    const char* name;
    int N, K;
  };
  const Shape shapes[] = {{"attention qkv", 4608, 3072}, {"attention o", 3072, 4096}, {"indexer wq_b", 512, 3072},
                          {"dense mlp w1", 12288, 3072}, {"dense mlp w2", 3072, 12288}, {"shared w1", 4096, 3072},
                          {"shared w2", 3072, 4096},     {"mtp linear", 3072, 6144}};
  hipStream_t st;
  UH_CHECK(hipStreamCreate(&st));
  std::mt19937 rng(3);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  bool all_ok = true;
  rt::DeviceBuffer bad(0, sizeof(unsigned));
  for (const Shape& s : shapes) {
    const size_t n = size_t(s.N) * s.K;
    std::vector<uint16_t> hw(n);
    std::vector<float> hq(n / 32);
    for (size_t b = 0; b < n / 32; ++b) {  // per 32 a power-of-two scale from the block's absolute maximum / 448
      float amax = 0.0f, v[32];
      for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(v[i] = nd(rng) * 0.02f));
      for (int i = 0; i < 32; ++i) hw[b * 32 + i] = bf16_of(v[i]);
      hq[b] = std::ldexp(1.0f, int(std::ceil(std::log2(std::fmax(amax, 1e-12f) / 448.0f))));
    }
    rt::DeviceBuffer w(0, n * 2), qs(0, hq.size() * 4), codes(0, n), scales(0, n / 32);
    UH_CHECK(hipMemcpy(w.data(), hw.data(), n * 2, hipMemcpyHostToDevice));
    UH_CHECK(hipMemcpy(qs.data(), hq.data(), hq.size() * 4, hipMemcpyHostToDevice));
    UH_CHECK(hipMemset(bad.data(), 0, sizeof(unsigned)));
    kernels::nc_mxfp8_round_weight(w.as<uint16_t>(), qs.as<float>(), s.N, s.K, st);
    kernels::nc_mxfp8_pack(w.as<uint16_t>(), qs.as<float>(), s.N, s.K, codes.as<uint8_t>(), scales.as<uint8_t>(),
                           bad.as<unsigned>(), st);
    unsigned nbad = 0;
    UH_CHECK(hipStreamSynchronize(st));
    UH_CHECK(hipMemcpy(&nbad, bad.data(), sizeof nbad, hipMemcpyDeviceToHost));
    for (int M : {1, 2, 4, 8}) {
      std::vector<uint16_t> ha(size_t(M) * s.K);
      for (auto& v : ha) v = bf16_of(nd(rng));
      rt::DeviceBuffer a(0, ha.size() * 2), c16(0, size_t(M) * s.N * 2), c8(0, size_t(M) * s.N * 2);
      UH_CHECK(hipMemcpy(a.data(), ha.data(), ha.size() * 2, hipMemcpyHostToDevice));
      const auto run16 = [&] {
        kernels::gemv_force_cols(0);
        kernels::gemv_bf16(a.as<uint16_t>(), s.K, w.as<uint16_t>(), c16.as<uint16_t>(), s.N, M, s.N, s.K, st);
      };
      const auto run8 = [&] {
        kernels::gemv_force_cols(cols);
        kernels::gemv_mxfp8(a.as<uint16_t>(), s.K, codes.as<uint8_t>(), scales.as<uint8_t>(), c8.as<uint16_t>(), s.N, M,
                            s.N, s.K, st);
      };
      run16();
      run8();
      UH_CHECK(hipStreamSynchronize(st));
      std::vector<uint16_t> o16(size_t(M) * s.N), o8(o16.size());
      UH_CHECK(hipMemcpy(o16.data(), c16.data(), o16.size() * 2, hipMemcpyDeviceToHost));
      UH_CHECK(hipMemcpy(o8.data(), c8.data(), o8.size() * 2, hipMemcpyDeviceToHost));
      size_t diff = 0;
      for (size_t i = 0; i < o16.size(); ++i) diff += o16[i] != o8[i];
      const auto time = [&](auto&& f) {
        f();
        UH_CHECK(hipStreamSynchronize(st));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) f();
        UH_CHECK(hipStreamSynchronize(st));
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
      };
      const double t16 = time(run16), t8 = time(run8);
      const bool ok = diff == 0 && nbad == 0;
      all_ok = all_ok && ok;
      std::printf("%-14s %5d x %5d  M %d: %s (%zu outputs differ, %u weights not exact)  bf16 %7.1f us (%5.0f GB/s)  "
                  "fp8 %7.1f us (%5.0f GB/s)  %.2fx\n",
                  s.name, s.N, s.K, M, ok ? "ok" : "FAIL", diff, nbad, t16, double(n) * 2 / t16 / 1e3, t8,
                  double(n) * (1 + 1.0 / 32) / t8 / 1e3, t16 / t8);
    }
  }
  std::printf("%s\n", all_ok ? "all ok" : "FAILED");
  return all_ok ? 0 : 1;
}
