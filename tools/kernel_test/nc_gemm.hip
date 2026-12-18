// unholy-nc-gemm-test: kernels::nc_gemm_bf16 on NemoChonk Nano's prefill shapes (M = --rows, default 2048): TFLOPS per
// shape, and the outputs against gemm_bf16_wmma (the same 16-wide K chain in fp32: identical bits expected).
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "kernels/gemm_wmma.hpp"
#include "kernels/nemochonk.hpp"
#include "rt/hip.hpp"

using namespace unholy;

int main(int argc, char** argv) {
  int M = 2048, reps = 20;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--rows")) M = std::atoi(argv[i + 1]);
    if (!std::strcmp(argv[i], "--reps")) reps = std::atoi(argv[i + 1]);
  }
  struct Shape {
    const char* name;
    int N, K;
  };
  const Shape shapes[] = {{"gdp qkvg", 18432, 3072}, {"gdp wo", 3072, 1536},   {"shared w1", 4096, 3072},
                          {"shared w2", 3072, 4096},  {"mlp w1", 12288, 3072}, {"mlp w2", 3072, 12288},
                          {"attn qkv", 4608, 3072},   {"attn o", 3072, 4096},  {"latent up", 3072, 768},
                          {"latent down", 768, 3072}, {"router", 512, 3072},   {"gdp db", 96, 3072}};
  hipStream_t st;
  UH_CHECK(hipStreamCreate(&st));
  std::mt19937 rng(1);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  const auto bf = [](float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
  };
  bool all_ok = true;
  double total_s = 0, total_flop = 0;
  for (const Shape& s : shapes) {
    std::vector<uint16_t> ha(size_t(M) * s.K), hw(size_t(s.N) * s.K);
    for (auto& v : ha) v = bf(nd(rng));
    for (auto& v : hw) v = bf(nd(rng) * 0.02f);
    rt::DeviceBuffer a(0, ha.size() * 2), w(0, hw.size() * 2), c(0, size_t(M) * s.N * 2), r(0, size_t(M) * s.N * 2);
    UH_CHECK(hipMemcpy(a.data(), ha.data(), ha.size() * 2, hipMemcpyHostToDevice));
    UH_CHECK(hipMemcpy(w.data(), hw.data(), hw.size() * 2, hipMemcpyHostToDevice));
    kernels::gemm_bf16_wmma(a.as<uint16_t>(), s.K, w.as<uint16_t>(), r.as<uint16_t>(), s.N, M, s.N, s.K, st);
    kernels::nc_gemm_bf16(a.as<uint16_t>(), s.K, w.as<uint16_t>(), c.as<uint16_t>(), s.N, M, s.N, s.K, st);
    UH_CHECK(hipStreamSynchronize(st));
    std::vector<uint16_t> hc(size_t(M) * s.N), hr(hc.size());
    UH_CHECK(hipMemcpy(hc.data(), c.data(), hc.size() * 2, hipMemcpyDeviceToHost));
    UH_CHECK(hipMemcpy(hr.data(), r.data(), hr.size() * 2, hipMemcpyDeviceToHost));
    size_t diff = 0;
    for (size_t i = 0; i < hc.size(); ++i) diff += hc[i] != hr[i];
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i)
      kernels::nc_gemm_bf16(a.as<uint16_t>(), s.K, w.as<uint16_t>(), c.as<uint16_t>(), s.N, M, s.N, s.K, st);
    UH_CHECK(hipStreamSynchronize(st));
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
    const double flop = 2.0 * M * s.N * s.K;
    total_s += dt;
    total_flop += flop;
    std::printf("%-12s M %5d N %5d K %5d: %7.3f ms %6.1f TFLOPS  %zu of %zu outputs differ from gemm_bf16_wmma\n",
                s.name, M, s.N, s.K, dt * 1e3, flop / dt / 1e12, diff, hc.size());
    all_ok &= diff == 0;
  }
  std::printf("all shapes: %.1f TFLOPS\n", total_flop / total_s / 1e12);
  return all_ok ? 0 : 1;
}
