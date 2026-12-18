// Device-side numeric helpers. Storage types are raw integers (bf16 = uint16_t, fp8 = uint8_t) so the
// same code compiles for gfx1201 and gfx1151 and every conversion is explicit and exactly specified.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace unholy::dev {

using bf16 = uint16_t;

// Arch families for the WMMA paths (each fat-binary pass defines its own target macro).
#if defined(__gfx1200__) || defined(__gfx1201__)
#define UH_GFX12 1
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
#define UH_GFX11 1
#endif

// A pointer read from memory (a table of per-expert weights) is generic, so loads through it compile to flat_load,
// which also counts in lgkmcnt: every LDS wait then waits for them too. Through this one they are global loads.
template <class T>
using global_ptr = const __attribute__((address_space(1))) T*;
template <class T>
__device__ __forceinline__ global_ptr<T> as_global(const T* p) {
  return (global_ptr<T>)p;
}

// A workgroup barrier for LDS only. __syncthreads() also waits for the wave's outstanding global loads (gfx12:
// s_wait_loadcnt_dscnt 0), so loads issued a step ahead of their use drain at every barrier. Callers must not need
// global memory ordered by it.
__device__ __forceinline__ void lds_barrier() {
#if defined(UH_GFX12)
  asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
  __syncthreads();
#endif
}

__device__ __forceinline__ float bf16_to_f32(bf16 v) { return __uint_as_float(uint32_t(v) << 16); }

// Round-to-nearest-even (NaN preserved as quiet NaN).
__device__ __forceinline__ bf16 f32_to_bf16(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return bf16((u >> 16) | 0x40);
  u += 0x7fffu + ((u >> 16) & 1u);
  return bf16(u >> 16);
}

// bf16(x) as float: the value torch would hold after rounding an fp32 intermediate to bf16.
__device__ __forceinline__ float round_bf16(float f) { return bf16_to_f32(f32_to_bf16(f)); }
// The same for finite inputs only (no NaN branch): three integer ops.
__device__ __forceinline__ float round_bf16_finite(float f) {
  const uint32_t u = __float_as_uint(f);
  return __uint_as_float((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
}

// OCP fp8 e4m3fn.
__device__ __forceinline__ float e4m3_to_f32(uint8_t v) {
  const uint32_t e = (v >> 3) & 0xf, m = v & 7;
  float a = e == 0 ? float(m) * (1.0f / 512.0f) : __uint_as_float((e + 120u) << 23 | m << 20);
  return (v & 0x80) ? -a : a;
}

// Four e4m3fn codes (the bytes of w, lowest first): gfx12's conversion instructions (exact: the values
// of e4m3_to_f32 for every finite code; unholy-gemv-test checks all of them), the bit decode elsewhere.
__device__ __forceinline__ void e4m3x4_to_f32(uint32_t w, float* v) {
#if defined(UH_GFX12) && __has_builtin(__builtin_amdgcn_cvt_pk_f32_fp8)
  const auto lo = __builtin_amdgcn_cvt_pk_f32_fp8(int(w), false);
  const auto hi = __builtin_amdgcn_cvt_pk_f32_fp8(int(w), true);
  v[0] = lo[0];
  v[1] = lo[1];
  v[2] = hi[0];
  v[3] = hi[1];
#else
  // No fp8 conversion here (gfx11): an e4m3fn code moved into an fp16's sign, exponent and mantissa fields is an fp16
  // of value code * 2^-8, subnormals included (and the NaN codes decode to 480 as e4m3_to_f32's bit decode does);
  // two codes per integer op, then the hardware's fp16 -> fp32 and an exact * 256.
  const uint32_t lo = (w & 0xffu) | ((w & 0xff00u) << 8), hi = ((w >> 16) & 0xffu) | ((w >> 8) & 0xff0000u);
  const uint32_t hl = ((lo & 0x00800080u) << 8) | ((lo & 0x007f007fu) << 7);
  const uint32_t hh = ((hi & 0x00800080u) << 8) | ((hi & 0x007f007fu) << 7);
  v[0] = float(__builtin_bit_cast(_Float16, uint16_t(hl))) * 256.0f;
  v[1] = float(__builtin_bit_cast(_Float16, uint16_t(hl >> 16))) * 256.0f;
  v[2] = float(__builtin_bit_cast(_Float16, uint16_t(hh))) * 256.0f;
  v[3] = float(__builtin_bit_cast(_Float16, uint16_t(hh >> 16))) * 256.0f;
#endif
}

// e4m3x4_to_f32 times a scale, v[i] = code_i * s, exactly as e4m3_to_f32(code_i) * s (one rounding of the exact
// product): s256 = s * 256 (exact) folds the fp16 decode's 2^8 into the scale on gfx11.
__device__ __forceinline__ void e4m3x4_scaled(uint32_t w, float s, float* v) {
#if defined(UH_GFX12) && __has_builtin(__builtin_amdgcn_cvt_pk_f32_fp8)
  e4m3x4_to_f32(w, v);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= s;
#else
  const float s256 = s * 256.0f;
  const uint32_t lo = (w & 0xffu) | ((w & 0xff00u) << 8), hi = ((w >> 16) & 0xffu) | ((w >> 8) & 0xff0000u);
  const uint32_t hl = ((lo & 0x00800080u) << 8) | ((lo & 0x007f007fu) << 7);
  const uint32_t hh = ((hi & 0x00800080u) << 8) | ((hi & 0x007f007fu) << 7);
  v[0] = float(__builtin_bit_cast(_Float16, uint16_t(hl))) * s256;
  v[1] = float(__builtin_bit_cast(_Float16, uint16_t(hl >> 16))) * s256;
  v[2] = float(__builtin_bit_cast(_Float16, uint16_t(hh))) * s256;
  v[3] = float(__builtin_bit_cast(_Float16, uint16_t(hh >> 16))) * s256;
#endif
}

// Round-to-nearest-even into e4m3fn; caller guarantees |x| <= 448 (the reference clamps first).
__device__ __forceinline__ uint8_t f32_to_e4m3(float x) {
  uint32_t u = __float_as_uint(x);
  const uint8_t sign = uint8_t((u >> 24) & 0x80);
  u &= 0x7fffffffu;
  const int e = int(u >> 23) - 127;
  if (e < -6) {  // e4m3 subnormal range: value = m * 2^-9
    const float r = rintf(__uint_as_float(u) * 512.0f);  // exact scaling, RNE (8 -> min normal 0x08)
    return sign | uint8_t(r);
  }
  u += 0x7ffffu + ((u >> 20) & 1u);  // RNE at 3 mantissa bits
  const uint32_t ee = (u >> 23) - 127 + 7, man = (u >> 20) & 7;
  return sign | uint8_t(ee << 3 | man);
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t v) { return __uint_as_float(uint32_t(v) << 23); }

// e2m1 grid value of a nibble.
__device__ __forceinline__ float e2m1_to_f32(uint32_t nib) {
  const uint32_t m = nib & 7;
  // 0, 0.5, 1, 1.5, 2, 3, 4, 6
  const float mag = m < 4 ? 0.5f * float(m) : (m == 7 ? 6.0f : float(m - 2));
  return (nib & 8) ? -mag : mag;
}

// The low (lo) and high (hi) nibbles of w's four bytes as e2m1 codes, times s: lo[i] = e2m1(byte i & 15) * s,
// hi[i] = e2m1(byte i >> 4) * s, exactly as e2m1_to_f32(code) * s (the product needs no rounding: 2 x 4 significant
// bits). An e2m1 code moved into an fp16's sign / exponent / top mantissa bit is an fp16 of value code * 2^-14.
__device__ __forceinline__ void e2m1x8_scaled(uint32_t w, float s, float* lo, float* hi) {
  const float sk = s * 16384.0f;
  const auto two = [&](uint32_t t, float* out) {  // nibbles in bits 0..3 and 16..19
    const uint32_t h = ((t & 0x00080008u) << 12) | ((t & 0x00070007u) << 9);
    out[0] = float(__builtin_bit_cast(_Float16, uint16_t(h))) * sk;
    out[1] = float(__builtin_bit_cast(_Float16, uint16_t(h >> 16))) * sk;
  };
  two((w & 0xfu) | ((w & 0xf00u) << 8), lo);
  two(((w >> 16) & 0xfu) | ((w >> 8) & 0xf0000u), lo + 2);
  const uint32_t u = w >> 4;
  two((u & 0xfu) | ((u & 0xf00u) << 8), hi);
  two(((u >> 16) & 0xfu) | ((u >> 8) & 0xf0000u), hi + 2);
}

// Round-to-nearest-even onto the e2m1 grid (x already clamped to [-6, 6]).
__device__ __forceinline__ float round_e2m1(float x) {
  const float a = fabsf(x);
  float r;
  if (a <= 0.25f) r = 0.0f;
  else if (a < 0.75f) r = 0.5f;
  else if (a <= 1.25f) r = 1.0f;
  else if (a < 1.75f) r = 1.5f;
  else if (a <= 2.5f) r = 2.0f;
  else if (a < 3.5f) r = 3.0f;
  else if (a <= 5.0f) r = 4.0f;
  else r = 6.0f;
  return x < 0 ? -r : r;
}

// Power-of-two scale 2^ceil(log2(v)) for positive normal v (DeepSeek kernel.py fast_round_scale),
// returned as the e8m0 exponent byte.
__device__ __forceinline__ uint8_t pow2_ceil_e8m0(float v) {
  const uint32_t b = __float_as_uint(v);
  const int e = int((b >> 23) & 0xff) - 127 + ((b & 0x7fffff) != 0 ? 1 : 0);
  return uint8_t(e + 127);
}

// tanh to a few ulp: 1 - 2 / (1 + e^2u), its odd series for |u| < 1/16 (where the subtraction would cancel).
__device__ __forceinline__ float fast_tanh(float u) {
  const float a = fabsf(u);
  if (a < 0.0625f) {
    const float u2 = u * u;
    return u * fmaf(u2, fmaf(u2, 0.133333333f, -0.333333333f), 1.0f);
  }
  const float t = 1.0f - 2.0f / (1.0f + __expf(2.0f * a));
  return u < 0.0f ? -t : t;
}

// The dynamic MXFP8 scale of a 32-value block with absolute maximum amax: amax / 448 rounded up to a power of two
// (e8m0; NemoChonk's reference quantizer, subnormal rule included). Returns the biased exponent (0: all zero).
__device__ __forceinline__ uint32_t mxfp8_scale_e8(float amax) {
  const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
  const uint32_t e = (bits >> 23) & 0xffu, m = bits & 0x7fffffu;
  const uint32_t up = (m != 0u && (e != 0u || m > 0x400000u)) ? 1u : 0u;
  return min(e + up, 254u);
}
// v fake-quantized with that scale (e4m3 round-to-nearest-even of v / scale, times scale).
__device__ __forceinline__ float mxfp8_fq(float v, uint32_t e8) {
  if (e8 == 0u) return 0.0f;
  const float q = fminf(fmaxf(v * __uint_as_float((254u - e8) << 23), -448.0f), 448.0f);
  return e4m3_to_f32(f32_to_e4m3(q)) * __uint_as_float(e8 << 23);
}

// x of lane ^ O (O in 1, 2, 4, 8, 16), __shfl_xor(x, O, 32) with every lane active: DPP within 16-lane rows,
// v_permlanex16 across them (__shfl_xor becomes ds_bpermute, an LDS round trip per step).
template <int O>
__device__ __forceinline__ float xor_lane(float x) {
  const int i = __float_as_int(x);
  if constexpr (O == 16)
    return __int_as_float(__builtin_amdgcn_permlanex16(i, i, 0x76543210, 0xfedcba98, false, false));
  else
    return __int_as_float(__builtin_amdgcn_update_dpp(i, i, 0x160 | O, 0xf, 0xf, false));  // row_xmask:O
}

// Lane I of each group of four lanes (DPP quad_perm broadcast).
template <int I>
__device__ __forceinline__ float quad_lane(float x) {
  return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), I * 0x55, 0xf, 0xf, false));
}

// Lane (l % 4) + 4 J of each row of 16 lanes (v_permlane16: the columns of a 4 x 4 matrix held one entry per lane).
template <int J>
__device__ __forceinline__ float quad_col(float x) {
  constexpr unsigned s = (4u * J) | (4u * J + 1) << 4 | (4u * J + 2) << 8 | (4u * J + 3) << 12, sel = s | s << 16;
  return __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(x), __float_as_uint(x), sel, sel, false, false));
}

// Wave32 reductions (RDNA HIP default wave size): butterflies over lane ^ 16, 8, 4, 2, 1.
__device__ __forceinline__ float warp_sum(float v) {
  v += xor_lane<16>(v);
  v += xor_lane<8>(v);
  v += xor_lane<4>(v);
  v += xor_lane<2>(v);
  v += xor_lane<1>(v);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
  v = fmaxf(v, xor_lane<16>(v));
  v = fmaxf(v, xor_lane<8>(v));
  v = fmaxf(v, xor_lane<4>(v));
  v = fmaxf(v, xor_lane<2>(v));
  v = fmaxf(v, xor_lane<1>(v));
  return v;
}

// Block-wide sum for blockDim.x <= 1024 (multiple of 32); `red` holds >= 32 floats.
__device__ __forceinline__ float block_sum(float v, float* red) {
  v = warp_sum(v);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
  __syncthreads();
  if (lane == 0) red[warp] = v;
  __syncthreads();
  v = lane < nw ? red[lane] : 0.0f;
  return warp_sum(v);
}

// The mHC post-mix of column d of token t (hc_post_kernel, ref_elem.hip): stream j = bf16(post[j] * x + sum over i of
// comb[i][j] * res[i]), with x = xv and res the token's hc stream rows [hc][dim] (out may be res: each column alone).
// Stream j's value: post[j] * x + sum over i of comb[i][j] * res[i] (c[i] = comb[i][j]).
__device__ __forceinline__ float hc_post_value(float xv, const float* r, const float* c, float pj, int hc) {
  float s = 0.0f;
  for (int i = 0; i < hc; ++i) s += c[i] * r[i];
  return pj * xv + s;
}
__device__ __forceinline__ void hc_post_column(float xv, const bf16* res, const float* post, const float* comb,
                                               bf16* out, int hc, int dim, int t, int d) {
  const float* pt = post + size_t(t) * hc;
  const float* ct = comb + size_t(t) * hc * hc;
  float r[4];
  for (int i = 0; i < hc; ++i) r[i] = bf16_to_f32(res[(size_t(t) * hc + i) * dim + d]);
  for (int j = 0; j < hc; ++j) {
    float c[4];
    for (int i = 0; i < hc; ++i) c[i] = ct[i * hc + j];
    out[(size_t(t) * hc + j) * dim + d] = f32_to_bf16(hc_post_value(xv, r, c, pt[j], hc));
  }
}

// A8 fake quantization of one 128-value block held by a 128-thread block (one value per thread):
// the reference's act_quant (amax floor 1e-4, power-of-two e8m0 scale, e4m3, back to bf16). `red`: 4
// floats of LDS.
__device__ __forceinline__ float fake_quant_fp8_block(float v, float* red) {
  float a = warp_max(fabsf(v));
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  if (lane == 0) red[wave] = a;
  __syncthreads();
  a = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
  __syncthreads();
  a = fmaxf(a, 1e-4f);
  const float sc = e8m0_to_f32(pow2_ceil_e8m0(a * (1.0f / 448.0f)));
  return round_bf16(e4m3_to_f32(f32_to_e4m3(fminf(fmaxf(v / sc, -448.0f), 448.0f))) * sc);
}

}  // namespace unholy::dev
