// unholy-gemv-test: the skinny decode GEMVs (gemv.hpp) on NemoChonk Nano's bf16 decode shapes (dim 3072): outputs
// must not depend on the columns per wave (bit for bit), and the time / weight bandwidth of each variant. Likewise
// the WMMA GEMMs' 64 x 128 tiles vs their skinny kernel for M <= 64 (gemm_wmma.hpp): bit for bit. First, gfx12's
// e4m3 conversion instructions against the bit decode (dev.hip.hpp).
//
//   unholy-gemv-test [--dev 0] [--reps 50]
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "kernels/dev.hip.hpp"
#include "kernels/gemm_wmma.hpp"
#include "kernels/gemv.hpp"
#include "rt/hip.hpp"

using namespace unholy;
namespace k = unholy::kernels;

namespace {
// Every e4m3 code through e4m3x4_to_f32 (hardware on gfx12) and e4m3_to_f32 (bit decode).
__global__ void fp8_decode_kernel(uint32_t* bad) {
  const uint32_t c = threadIdx.x;
  float v[4];
  unholy::dev::e4m3x4_to_f32(c | (c << 8) | (c << 16) | (c << 24), v);
  const float r = unholy::dev::e4m3_to_f32(uint8_t(c));
  if ((c & 0x7f) != 0x7f)
    for (int i = 0; i < 4; ++i)
      if (__float_as_uint(v[i]) != __float_as_uint(r)) atomicAdd(bad, 1u);
}
uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
template <typename T>
rt::DeviceBuffer upload(int dev, const std::vector<T>& v) {
  rt::DeviceBuffer b(dev, v.size() * sizeof(T));
  UH_CHECK(hipMemcpy(b.data(), v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  return b;
}
std::vector<uint8_t> download(const rt::DeviceBuffer& b) {
  std::vector<uint8_t> v(b.size());
  UH_CHECK(hipMemcpy(v.data(), b.data(), b.size(), hipMemcpyDeviceToHost));
  return v;
}
}  // namespace

int main(int argc, char** argv) {
  int dev = 0, reps = 50;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (i + 1 < argc && a == "--dev") dev = std::stoi(argv[++i]);
    else if (i + 1 < argc && a == "--reps") reps = std::stoi(argv[++i]);
  }
  rt::DeviceGuard g(dev);
  hipStream_t st;
  UH_CHECK(hipStreamCreate(&st));
  std::mt19937 rng(7);
  const auto bf16v = [&](size_t n) {
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = to_bf16(d(rng));
    return v;
  };
  struct Shape {
    const char* name;
    char kind;  // 'b' bf16, 'f' bf16 -> f32
    int N, K;
  };
  const Shape shapes[] = {
      {"latent_down", 'b', 768, 3072}, {"router", 'f', 512, 3072},   {"mlp_up", 'b', 12288, 3072},
      {"mlp_down", 'b', 3072, 12288},  {"head", 'f', 131072, 3072},
  };
  {
    rt::DeviceBuffer bad(dev, 4);
    UH_CHECK(hipMemset(bad.data(), 0, 4));
    fp8_decode_kernel<<<1, 256, 0, st>>>(bad.as<uint32_t>());
    uint32_t nbad = 0;
    UH_CHECK(hipMemcpy(&nbad, bad.data(), 4, hipMemcpyDeviceToHost));
    std::printf("e4m3 decode: %u of 254 finite codes differ from the bit decode\n", nbad / 4);
    if (nbad) return 1;
  }
  bool all_same = true;
  for (const Shape& s : shapes) {
    const int N = s.N, K = s.K;
    const size_t cols = size_t(N);
    // Enough weight copies (>= 256 MB) that the timed loop streams them from DRAM, as a decode step does,
    // instead of from the 64 MB last-level cache.
    const size_t wsize = cols * K * 2;
    const int copies = int(std::max<size_t>(1, ((size_t(256) << 20) + wsize - 1) / wsize));
    rt::DeviceBuffer w(dev, wsize * copies);
    {
      const auto hostb = bf16v(cols * K);
      for (int i = 0; i < copies; ++i)
        UH_CHECK(hipMemcpy(w.as<uint8_t>() + size_t(i) * wsize, hostb.data(), wsize, hipMemcpyHostToDevice));
    }
    int cur = 0;
    rt::DeviceBuffer ab = upload(dev, bf16v(size_t(64) * K));
    rt::DeviceBuffer out(dev, size_t(64) * cols * 4);
    const double wbytes = double(cols) * K * 2;
    for (const int M : {1, 2, 4, 8, 9, 12, 16, 24, 32, 40, 48, 64}) {
      const auto run = [&]() {
        const uint8_t* wp = w.as<uint8_t>() + size_t(cur) * wsize;
        cur = (cur + 1) % copies;
        if (s.kind == 'b')
          k::gemv_bf16(ab.as<uint16_t>(), K, reinterpret_cast<const uint16_t*>(wp), out.as<uint16_t>(), N, M, N, K, st);
        else
          k::gemv_bf16_f32out(ab.as<uint16_t>(), K, reinterpret_cast<const uint16_t*>(wp), out.as<float>(), N, M, N, K, st);
      };
      const auto time = [&](const auto& f) {
        hipEvent_t e0, e1;
        UH_CHECK(hipEventCreate(&e0));
        UH_CHECK(hipEventCreate(&e1));
        for (int i = 0; i < 3; ++i) f();
        UH_CHECK(hipEventRecord(e0, st));
        for (int i = 0; i < reps; ++i) f();
        UH_CHECK(hipEventRecord(e1, st));
        UH_CHECK(hipEventSynchronize(e1));
        float ms = 0;
        UH_CHECK(hipEventElapsedTime(&ms, e0, e1));
        UH_CHECK(hipEventDestroy(e0));
        UH_CHECK(hipEventDestroy(e1));
        return 1e3 * ms / reps;
      };
      const auto wmma = [&]() {
        const uint8_t* wp = w.as<uint8_t>() + size_t(cur) * wsize;
        cur = (cur + 1) % copies;
        if (s.kind == 'b')
          k::gemm_bf16_wmma(ab.as<uint16_t>(), K, reinterpret_cast<const uint16_t*>(wp), out.as<uint16_t>(), N, M, N, K, st);
        else
          k::gemm_bf16_f32out_wmma(ab.as<uint16_t>(), K, reinterpret_cast<const uint16_t*>(wp), out.as<float>(), N, M, N,
                                   K, st);
      };
      {  // the 64 x 128 tiles vs the skinny kernels (M <= 64): bit for bit, and time
        std::vector<uint8_t> o[2];
        double us[2];
        for (int sk = 0; sk < 2; ++sk) {
          k::gemm_force_skinny(sk);
          UH_CHECK(hipMemsetAsync(out.data(), 0, out.size(), st));
          wmma();
          UH_CHECK(hipStreamSynchronize(st));
          o[sk] = download(out);
          us[sk] = time(wmma);
        }
        k::gemm_force_skinny(-1);
        const bool same = o[0] == o[1];
        all_same &= same;
        std::printf("%-11s M=%2d N=%6zu K=%5d: WMMA tiled %7.1f us %4.0f GB/s, skinny %7.1f us %4.0f GB/s%s |", s.name,
                    M, cols, K, us[0], wbytes / us[0] * 1e-3, us[1], wbytes / us[1] * 1e-3,
                    same ? "" : " DIFFERS");
      }
      if (M > 32) {
        std::printf("\n");
        continue;
      }
      std::vector<uint8_t> ref;
      for (const int C : M > 8 ? std::vector<int>{1} : std::vector<int>{1, 2, 4}) {
        k::gemv_force_cols(C);
        UH_CHECK(hipMemsetAsync(out.data(), 0, out.size(), st));
        run();
        UH_CHECK(hipStreamSynchronize(st));
        const auto o = download(out);
        if (ref.empty()) ref = o;
        const bool same = o == ref;
        all_same &= same;
        hipEvent_t e0, e1;
        UH_CHECK(hipEventCreate(&e0));
        UH_CHECK(hipEventCreate(&e1));
        for (int i = 0; i < 3; ++i) run();
        UH_CHECK(hipEventRecord(e0, st));
        for (int i = 0; i < reps; ++i) run();
        UH_CHECK(hipEventRecord(e1, st));
        UH_CHECK(hipEventSynchronize(e1));
        float ms = 0;
        UH_CHECK(hipEventElapsedTime(&ms, e0, e1));
        const double us = 1e3 * ms / reps;
        std::printf("  C=%d %6.1f us %4.0f GB/s%s", C, us, wbytes / us * 1e-3, same ? "" : " DIFFERS");
        UH_CHECK(hipEventDestroy(e0));
        UH_CHECK(hipEventDestroy(e1));
      }
      k::gemv_force_cols(0);
      std::printf("\n");
    }
  }
  std::printf(all_same ? "outputs identical for every column count and GEMM kernel\n" : "OUTPUTS DIFFER\n");
  return all_same ? 0 : 1;
}
