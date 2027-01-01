/**
 * @file        ppc/vmx_host.h
 * @brief       Vector operations for the generated code, with a version of their own on ARM
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstring>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

#include <rex/ppc/vmx.h>
#include <rex/types.h>

namespace rex::ppc {

// The dot products add in 64 bits, as the console: a host float32 one can differ in the last bit. A float32 overflow of
// a finite sum gives the quiet NaN. The guest's element i is host lane 3 - i, so the 3-element form leaves out lane 0.
inline simde__m128 simde_mm_vmsum_finish_(double sum) {
  float result = float(sum);
  // A dot product of four float32 values cannot overflow float64, so a float32
  // overflow happened exactly when the float64 sum is finite but its float32
  // conversion is not.
  if (!std::isfinite(result) && std::isfinite(sum)) {
    uint32_t qnan = 0x7FC00000u;
    float qnan_f;
    std::memcpy(&qnan_f, &qnan, sizeof(qnan_f));
    result = qnan_f;
  }
  return simde_mm_set1_ps(result);
}

// 3-element dot product (guest x, y, z = host lanes 3, 2, 1).
inline simde__m128 simde_mm_vmsum3fp(simde__m128 a, simde__m128 b) {
  alignas(16) float av[4];
  alignas(16) float bv[4];
  simde_mm_store_ps(av, a);
  simde_mm_store_ps(bv, b);
  double sum = double(av[3]) * double(bv[3]);
  sum += double(av[2]) * double(bv[2]);
  sum += double(av[1]) * double(bv[1]);
  return simde_mm_vmsum_finish_(sum);
}

// 4-element dot product.
inline simde__m128 simde_mm_vmsum4fp(simde__m128 a, simde__m128 b) {
  alignas(16) float av[4];
  alignas(16) float bv[4];
  simde_mm_store_ps(av, a);
  simde_mm_store_ps(bv, b);
  double sum = double(av[3]) * double(bv[3]);
  sum += double(av[2]) * double(bv[2]);
  sum += double(av[1]) * double(bv[1]);
  sum += double(av[0]) * double(bv[0]);
  return simde_mm_vmsum_finish_(sum);
}

//=============================================================================
// Vector operations by name
//=============================================================================
// What the code generator emits for the instructions whose x86 form is a long way round on ARM. The guest's vector is
// reversed as a whole in host registers: guest byte i is host byte 15 - i, guest word i is host lane 3 - i. Both
// versions of a function give the same bits, except where a comment says otherwise. tests/unit/ppc/vector_ops_test.cpp
// checks them against a plain scalar version.

// Scalar versions, one element at a time, as the manual says it. The names with a faster version in both hosts are
// here for the test alone.
namespace generic {

union Lanes {
  simde__m128i v;
  simde__m128 f;
  uint8_t u8[16];
  int8_t s8[16];
  uint16_t u16[8];
  int16_t s16[8];
  uint32_t u32[4];
  int32_t s32[4];
  float f32[4];
};

inline void vec_store_left(uint8_t* at, uint32_t ea, simde__m128i v) {
  const Lanes a{.v = v};
  for (uint32_t i = 0; i < 16 - (ea & 0xF); ++i) at[i] = a.u8[15 - i];
}
inline void vec_store_right(uint8_t* at, uint32_t ea, simde__m128i v) {
  const Lanes a{.v = v};
  for (int i = 0; i < int(ea & 0xF); ++i) at[-i - 1] = a.u8[i];
}
inline simde__m128i vec_pack_u16_mod(simde__m128i a, simde__m128i b) {
  const Lanes x{.v = a}, y{.v = b};
  Lanes r;
  for (int i = 0; i < 8; ++i) r.u8[8 + i] = uint8_t(x.u16[i]), r.u8[i] = uint8_t(y.u16[i]);
  return r.v;
}
inline simde__m128i vec_pack_u32_mod(simde__m128i a, simde__m128i b) {
  const Lanes x{.v = a}, y{.v = b};
  Lanes r;
  for (int i = 0; i < 4; ++i) r.u16[4 + i] = uint16_t(x.u32[i]), r.u16[i] = uint16_t(y.u32[i]);
  return r.v;
}
inline simde__m128i vec_pack_u16_sat(simde__m128i a, simde__m128i b) {
  Lanes x{.v = a}, y{.v = b};
  for (int i = 0; i < 8; ++i) x.u16[i] = std::min<uint16_t>(x.u16[i], 0xFF), y.u16[i] = std::min<uint16_t>(y.u16[i], 0xFF);
  return vec_pack_u16_mod(x.v, y.v);
}
inline simde__m128i vec_pack_u32_sat(simde__m128i a, simde__m128i b) {
  Lanes x{.v = a}, y{.v = b};
  for (int i = 0; i < 4; ++i) x.u32[i] = std::min(x.u32[i], 0xFFFFu), y.u32[i] = std::min(y.u32[i], 0xFFFFu);
  return vec_pack_u32_mod(x.v, y.v);
}
inline simde__m128 vec_log2(simde__m128 a) {
  Lanes x{.f = a};
  for (float& f : x.f32) f = std::log2(f);
  return x.f;
}
inline simde__m128i vec_shl8(simde__m128i a, simde__m128i b) {
  Lanes x{.v = a};
  const Lanes y{.v = b};
  for (int i = 0; i < 16; ++i) {
    const uint32_t n = y.u8[i] & 7;
    x.u8[i] = uint8_t(x.u8[i] << n);
  }
  return x.v;
}
inline simde__m128i vec_shr8(simde__m128i a, simde__m128i b) {
  Lanes x{.v = a};
  const Lanes y{.v = b};
  for (int i = 0; i < 16; ++i) {
    const uint32_t n = y.u8[i] & 7;
    x.u8[i] = uint8_t(x.u8[i] >> n);
  }
  return x.v;
}
inline simde__m128i vec_sra8(simde__m128i a, simde__m128i b) {
  Lanes x{.v = a};
  const Lanes y{.v = b};
  for (int i = 0; i < 16; ++i) {
    const uint32_t n = y.u8[i] & 7;
    x.u8[i] = uint8_t(x.s8[i] >> n);
  }
  return x.v;
}
inline simde__m128i vec_rol8(simde__m128i a, simde__m128i b) {
  Lanes x{.v = a};
  const Lanes y{.v = b};
  for (int i = 0; i < 16; ++i) {
    const uint32_t n = y.u8[i] & 7;
    x.u8[i] = uint8_t((x.u8[i] << n) | (n ? x.u8[i] >> (8 - n) : 0));
  }
  return x.v;
}
inline simde__m128i vec_shl16(simde__m128i a, simde__m128i b) {
  Lanes x{.v = a};
  const Lanes y{.v = b};
  for (int i = 0; i < 8; ++i) {
    const uint32_t n = y.u16[i] & 15;
    x.u16[i] = uint16_t(x.u16[i] << n);
  }
  return x.v;
}
inline simde__m128i vec_shr16(simde__m128i a, simde__m128i b) {
  Lanes x{.v = a};
  const Lanes y{.v = b};
  for (int i = 0; i < 8; ++i) {
    const uint32_t n = y.u16[i] & 15;
    x.u16[i] = uint16_t(x.u16[i] >> n);
  }
  return x.v;
}
inline simde__m128i vec_sra16(simde__m128i a, simde__m128i b) {
  Lanes x{.v = a};
  const Lanes y{.v = b};
  for (int i = 0; i < 8; ++i) {
    const uint32_t n = y.u16[i] & 15;
    x.u16[i] = uint16_t(x.s16[i] >> n);
  }
  return x.v;
}
inline simde__m128i vec_rol16(simde__m128i a, simde__m128i b) {
  Lanes x{.v = a};
  const Lanes y{.v = b};
  for (int i = 0; i < 8; ++i) {
    const uint32_t n = y.u16[i] & 15;
    x.u16[i] = uint16_t((x.u16[i] << n) | (n ? x.u16[i] >> (16 - n) : 0));
  }
  return x.v;
}
inline simde__m128i vec_shl32(simde__m128i a, simde__m128i b) {
  Lanes x{.v = a};
  const Lanes y{.v = b};
  for (int i = 0; i < 4; ++i) {
    const uint32_t n = y.u32[i] & 31;
    x.u32[i] = uint32_t(x.u32[i] << n);
  }
  return x.v;
}
inline simde__m128i vec_shr32(simde__m128i a, simde__m128i b) {
  Lanes x{.v = a};
  const Lanes y{.v = b};
  for (int i = 0; i < 4; ++i) {
    const uint32_t n = y.u32[i] & 31;
    x.u32[i] = uint32_t(x.u32[i] >> n);
  }
  return x.v;
}
inline simde__m128i vec_sra32(simde__m128i a, simde__m128i b) {
  Lanes x{.v = a};
  const Lanes y{.v = b};
  for (int i = 0; i < 4; ++i) {
    const uint32_t n = y.u32[i] & 31;
    x.u32[i] = uint32_t(x.s32[i] >> n);
  }
  return x.v;
}
inline simde__m128i vec_rol32(simde__m128i a, simde__m128i b) {
  Lanes x{.v = a};
  const Lanes y{.v = b};
  for (int i = 0; i < 4; ++i) {
    const uint32_t n = y.u32[i] & 31;
    x.u32[i] = uint32_t((x.u32[i] << n) | (n ? x.u32[i] >> (32 - n) : 0));
  }
  return x.v;
}

}  // namespace generic

#if defined(__aarch64__) || defined(_M_ARM64)

#define REX_VU8(x) simde__m128i_to_neon_u8(x)
#define REX_VU16(x) simde__m128i_to_neon_u16(x)
#define REX_VU32(x) simde__m128i_to_neon_u32(x)
#define REX_VS32(x) simde__m128i_to_neon_i32(x)
#define REX_VF32(x) simde__m128_to_neon_f32(x)

inline simde__m128i vec_reverse(simde__m128i a) {
  static constexpr uint8x16_t kReverse = {15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0};
  return simde__m128i_from_neon_u8(vqtbl1q_u8(REX_VU8(a), kReverse));
}

// lvlx, lvrx: the aligned quadword and the address.
inline simde__m128i vec_load_left(simde__m128i quad, uint32_t ea) {
  return simde__m128i_from_neon_u8(vqtbl1q_u8(REX_VU8(quad), vld1q_u8(&simd::kVectorMaskL[(ea & 0xF) * 16])));
}
inline simde__m128i vec_load_right(simde__m128i quad, uint32_t ea) {
  return simde__m128i_from_neon_u8(vqtbl1q_u8(REX_VU8(quad), vld1q_u8(&simd::kVectorMaskR[(ea & 0xF) * 16])));
}

// The first n bytes (0 to 16) of v, at p. Only those: another thread may own the rest of the quadword.
inline void vec_store_first(uint8_t* p, uint8x16_t v, uint32_t n) {
  if (n >= 16) {
    vst1q_u8(p, v);
    return;
  }
  uint8x8_t d = vget_low_u8(v);
  if (n & 8) {
    vst1_u8(p, d);
    p += 8;
    d = vget_high_u8(v);
  }
  uint64_t rest = vget_lane_u64(vreinterpret_u64_u8(d), 0);
  if (n & 4) {
    const uint32_t w = uint32_t(rest);
    std::memcpy(p, &w, 4);
    p += 4;
    rest >>= 32;
  }
  if (n & 2) {
    const uint16_t h = uint16_t(rest);
    std::memcpy(p, &h, 2);
    p += 2;
    rest >>= 16;
  }
  if (n & 1) {
    *p = uint8_t(rest);
  }
}
// stvlx: the guest's first 16 - (ea & 15) bytes, at ea.
inline void vec_store_left(uint8_t* at, uint32_t ea, simde__m128i v) {
  vec_store_first(at, REX_VU8(vec_reverse(v)), 16 - (ea & 0xF));
}
// stvrx: the guest's last ea & 15 bytes, up to ea.
inline void vec_store_right(uint8_t* at, uint32_t ea, simde__m128i v) {
  const uint32_t n = ea & 0xF;
  if (n) {
    vec_store_first(at - n, vqtbl1q_u8(REX_VU8(v), vsubq_u8(vdupq_n_u8(uint8_t(n - 1)),
                                                         uint8x16_t{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15})),
                    n);
  }
}

// Guest byte k & 31 of a:b, k in c.
inline simde__m128i vec_perm(simde__m128i a, simde__m128i b, simde__m128i c) {
  const uint8x16x2_t table = {{REX_VU8(b), REX_VU8(a)}};
  return simde__m128i_from_neon_u8(vqtbl2q_u8(table, vbicq_u8(vdupq_n_u8(0x1F), REX_VU8(c))));
}
inline simde__m128i vec_perm(simde__m128i a, simde__m128i c) {
  return simde__m128i_from_neon_u8(vqtbl1q_u8(REX_VU8(a), vbicq_u8(vdupq_n_u8(0x0F), REX_VU8(c))));
}
inline simde__m128i vec_select(simde__m128i a, simde__m128i b, simde__m128i c) {
  return simde__m128i_from_neon_u8(vbslq_u8(REX_VU8(c), REX_VU8(b), REX_VU8(a)));
}

// The console rounds once.
inline simde__m128 vec_madd(simde__m128 a, simde__m128 b, simde__m128 c) {
  return simde__m128_from_neon_f32(vfmaq_f32(REX_VF32(c), REX_VF32(a), REX_VF32(b)));
}
inline simde__m128 vec_nmsub(simde__m128 a, simde__m128 b, simde__m128 c) {
  return simde__m128_from_neon_f32(vnegq_f32(vfmaq_f32(vnegq_f32(REX_VF32(c)), REX_VF32(a), REX_VF32(b))));
}
// A NaN in either comes out, as on the console.
inline simde__m128 vec_min(simde__m128 a, simde__m128 b) {
  return simde__m128_from_neon_f32(vminq_f32(REX_VF32(a), REX_VF32(b)));
}
inline simde__m128 vec_max(simde__m128 a, simde__m128 b) {
  return simde__m128_from_neon_f32(vmaxq_f32(REX_VF32(a), REX_VF32(b)));
}

inline float64x2_t vec_low_f64(float32x4_t a) { return vcvt_f64_f32(vget_low_f32(a)); }
inline simde__m128 vec_dot_finish(double sum) {
  const float result = float(sum);
  if (__builtin_isinf(result) && !__builtin_isinf(sum)) [[unlikely]] {
    return simde_mm_castsi128_ps(simde_mm_set1_epi32(0x7FC00000));
  }
  return simde__m128_from_neon_f32(vdupq_n_f32(result));
}
// float64 sums, as simde_mm_vmsum3fp and simde_mm_vmsum4fp above: a product of two float32 is exact in float64, so a
// fused multiply-add rounds what the separate addition would.
inline simde__m128 vec_dot3(simde__m128 a, simde__m128 b) {
  const float32x4_t x = REX_VF32(a), y = REX_VF32(b);
  const float64x2_t zy = vmulq_f64(vcvt_high_f64_f32(x), vcvt_high_f64_f32(y));
  const float64x2_t wz = vmulq_f64(vec_low_f64(x), vec_low_f64(y));
  return vec_dot_finish(vpaddd_f64(zy) + vgetq_lane_f64(wz, 1));
}
inline simde__m128 vec_dot4(simde__m128 a, simde__m128 b) {
  const float32x4_t x = REX_VF32(a), y = REX_VF32(b);
  const float64x2_t zy = vmulq_f64(vcvt_high_f64_f32(x), vcvt_high_f64_f32(y));
  const float64x2_t wz = vmulq_f64(vec_low_f64(x), vec_low_f64(y));
  return vec_dot_finish((vpaddd_f64(zy) + vgetq_lane_f64(wz, 1)) + vgetq_lane_f64(wz, 0));
}

inline simde__m128i vec_cts(simde__m128 a) { return simde__m128i_from_neon_i32(vcvtq_s32_f32(REX_VF32(a))); }
inline simde__m128i vec_ctu(simde__m128 a) { return simde__m128i_from_neon_u32(vcvtq_u32_f32(REX_VF32(a))); }
inline simde__m128 vec_cfu(simde__m128i a) { return simde__m128_from_neon_f32(vcvtq_f32_u32(REX_VU32(a))); }

#define REX_VN8(b) vreinterpretq_s8_u8(vandq_u8(REX_VU8(b), vdupq_n_u8(7)))
inline simde__m128i vec_shl8(simde__m128i a, simde__m128i b) {
  return simde__m128i_from_neon_u8(vshlq_u8(REX_VU8(a), REX_VN8(b)));
}
inline simde__m128i vec_shr8(simde__m128i a, simde__m128i b) {
  return simde__m128i_from_neon_u8(vshlq_u8(REX_VU8(a), vnegq_s8(REX_VN8(b))));
}
inline simde__m128i vec_sra8(simde__m128i a, simde__m128i b) {
  return simde__m128i_from_neon_u8(
      vreinterpretq_u8_s8(vshlq_s8(vreinterpretq_s8_u8(REX_VU8(a)), vnegq_s8(REX_VN8(b)))));
}
inline simde__m128i vec_rol8(simde__m128i a, simde__m128i b) {
  const auto n = REX_VN8(b);
  return simde__m128i_from_neon_u8(vorrq_u8(vshlq_u8(REX_VU8(a), n),
                                                vshlq_u8(REX_VU8(a), vsubq_s8(n, vdupq_n_s8(8)))));
}
#undef REX_VN8

#define REX_VN16(b) vreinterpretq_s16_u16(vandq_u16(REX_VU16(b), vdupq_n_u16(15)))
inline simde__m128i vec_shl16(simde__m128i a, simde__m128i b) {
  return simde__m128i_from_neon_u16(vshlq_u16(REX_VU16(a), REX_VN16(b)));
}
inline simde__m128i vec_shr16(simde__m128i a, simde__m128i b) {
  return simde__m128i_from_neon_u16(vshlq_u16(REX_VU16(a), vnegq_s16(REX_VN16(b))));
}
inline simde__m128i vec_sra16(simde__m128i a, simde__m128i b) {
  return simde__m128i_from_neon_u16(
      vreinterpretq_u16_s16(vshlq_s16(vreinterpretq_s16_u16(REX_VU16(a)), vnegq_s16(REX_VN16(b)))));
}
inline simde__m128i vec_rol16(simde__m128i a, simde__m128i b) {
  const auto n = REX_VN16(b);
  return simde__m128i_from_neon_u16(vorrq_u16(vshlq_u16(REX_VU16(a), n),
                                                vshlq_u16(REX_VU16(a), vsubq_s16(n, vdupq_n_s16(16)))));
}
#undef REX_VN16

#define REX_VN32(b) vreinterpretq_s32_u32(vandq_u32(REX_VU32(b), vdupq_n_u32(31)))
inline simde__m128i vec_shl32(simde__m128i a, simde__m128i b) {
  return simde__m128i_from_neon_u32(vshlq_u32(REX_VU32(a), REX_VN32(b)));
}
inline simde__m128i vec_shr32(simde__m128i a, simde__m128i b) {
  return simde__m128i_from_neon_u32(vshlq_u32(REX_VU32(a), vnegq_s32(REX_VN32(b))));
}
inline simde__m128i vec_sra32(simde__m128i a, simde__m128i b) {
  return simde__m128i_from_neon_u32(
      vreinterpretq_u32_s32(vshlq_s32(vreinterpretq_s32_u32(REX_VU32(a)), vnegq_s32(REX_VN32(b)))));
}
inline simde__m128i vec_rol32(simde__m128i a, simde__m128i b) {
  const auto n = REX_VN32(b);
  return simde__m128i_from_neon_u32(vorrq_u32(vshlq_u32(REX_VU32(a), n),
                                                vshlq_u32(REX_VU32(a), vsubq_s32(n, vdupq_n_s32(32)))));
}
#undef REX_VN32

template <int kLane>
inline simde__m128i vec_splat8(simde__m128i a) {
  return simde__m128i_from_neon_u8(vdupq_laneq_u8(REX_VU8(a), kLane));
}
template <int kLane>
inline simde__m128i vec_splat16(simde__m128i a) {
  return simde__m128i_from_neon_u16(vdupq_laneq_u16(REX_VU16(a), kLane));
}

// Unsigned packs: a is the first half for the guest, the high one here.
inline simde__m128i vec_pack_u16_mod(simde__m128i a, simde__m128i b) {
  return simde__m128i_from_neon_u8(vuzp1q_u8(REX_VU8(b), REX_VU8(a)));
}
inline simde__m128i vec_pack_u32_mod(simde__m128i a, simde__m128i b) {
  return simde__m128i_from_neon_u16(vuzp1q_u16(REX_VU16(b), REX_VU16(a)));
}
inline simde__m128i vec_pack_u16_sat(simde__m128i a, simde__m128i b) {
  return simde__m128i_from_neon_u8(vqmovn_high_u16(vqmovn_u16(REX_VU16(b)), REX_VU16(a)));
}
inline simde__m128i vec_pack_u32_sat(simde__m128i a, simde__m128i b) {
  return simde__m128i_from_neon_u16(vqmovn_high_u32(vqmovn_u32(REX_VU32(b)), REX_VU32(a)));
}

// Natural logarithm of Cephes (logf), over ln 2: better than 1 part in 10^6, where the console gives 1 in 32.
inline simde__m128 vec_log2(simde__m128 a) {
  const float32x4_t x = REX_VF32(a);
  int32x4_t bits = vreinterpretq_s32_f32(x);
  const uint32x4_t tiny = vcltq_f32(x, vdupq_n_f32(1.17549435e-38f));
  const int32x4_t scaled = vreinterpretq_s32_f32(vmulq_f32(x, vdupq_n_f32(8388608.0f)));
  bits = vbslq_s32(tiny, scaled, bits);
  // m in [sqrt(1/2), sqrt(2))
  const int32x4_t e = vshrq_n_s32(vsubq_s32(bits, vdupq_n_s32(0x3F3504F3)), 23);
  const float32x4_t m = vreinterpretq_f32_s32(vsubq_s32(bits, vshlq_n_s32(e, 23)));
  const float32x4_t exponent =
      vcvtq_f32_s32(vsubq_s32(e, vandq_s32(vreinterpretq_s32_u32(tiny), vdupq_n_s32(23))));
  const float32x4_t t = vsubq_f32(m, vdupq_n_f32(1.0f));
  float32x4_t p = vdupq_n_f32(7.0376836292e-2f);
  p = vfmaq_f32(vdupq_n_f32(-1.1514610310e-1f), p, t);
  p = vfmaq_f32(vdupq_n_f32(1.1676998740e-1f), p, t);
  p = vfmaq_f32(vdupq_n_f32(-1.2420140846e-1f), p, t);
  p = vfmaq_f32(vdupq_n_f32(1.4249322787e-1f), p, t);
  p = vfmaq_f32(vdupq_n_f32(-1.6668057665e-1f), p, t);
  p = vfmaq_f32(vdupq_n_f32(2.0000714765e-1f), p, t);
  p = vfmaq_f32(vdupq_n_f32(-2.4999993993e-1f), p, t);
  p = vfmaq_f32(vdupq_n_f32(3.3333331174e-1f), p, t);
  p = vfmaq_f32(vdupq_n_f32(-0.5f), p, t);
  const float32x4_t ln = vfmaq_f32(t, vmulq_f32(t, t), p);
  float32x4_t r = vfmaq_f32(exponent, ln, vdupq_n_f32(1.44269504f));
  r = vbslq_f32(vceqzq_f32(x), vdupq_n_f32(-__builtin_inff()), r);
  r = vbslq_f32(vceqq_f32(x, vdupq_n_f32(__builtin_inff())), x, r);
  const uint32x4_t none = vmvnq_u32(vcgeq_f32(x, vdupq_n_f32(0.0f)));  // below zero, or a NaN
  return simde__m128_from_neon_f32(vbslq_f32(none, vdupq_n_f32(__builtin_nanf("")), r));
}

// A big-endian float32 in memory, without going through a general register (5 cycles each way on a Cortex-A57).
typedef uint8_t FloatBytes __attribute__((vector_size(8)));
inline float fp_load(const void* p) {
  const float32x2_t raw = {*static_cast<const float*>(p), 0};
  return reinterpret_cast<float32x2_t>(__builtin_shufflevector(FloatBytes(raw), FloatBytes(raw), 3, 2, 1, 0, 7, 6, 5, 4))[0];
}
inline void fp_store(void* p, float f) {
  float32x2_t raw;
  __asm__("" : "=w"(raw) : "0"(f));  // the other half does not matter: no need to clear it
  *static_cast<float*>(p) =
      reinterpret_cast<float32x2_t>(__builtin_shufflevector(FloatBytes(raw), FloatBytes(raw), 3, 2, 1, 0, 7, 6, 5, 4))[0];
}

// Estimates. The console's are good to 1 part in 4096 (vrefp, vrsqrtefp) and 1 in 32 (frsqrte), and games refine them.
// ARM's own estimate with one Newton step is good to 1 in 65536 and several times faster than a square root and a
// division, which nothing else can use meanwhile.
inline simde__m128 vec_recip(simde__m128 a) {
  const float32x4_t x = REX_VF32(a), y = vrecpeq_f32(x);
  return simde__m128_from_neon_f32(vmulq_f32(y, vrecpsq_f32(x, y)));
}
inline simde__m128 vec_rsqrt(simde__m128 a) {
  const float32x4_t x = REX_VF32(a), y = vrsqrteq_f32(x);
  // y * y of a denormal overflows, and the step would make it minus infinity.
  const float32x4_t yy = vminq_f32(vmulq_f32(y, y), vdupq_n_f32(__FLT_MAX__));
  return simde__m128_from_neon_f32(vmulq_f32(y, vrsqrtsq_f32(x, yy)));
}
inline double fp_rsqrt(double x) {
  const double y = vrsqrted_f64(x);
  return y * vrsqrtsd_f64(x, y * y);
}
// Without errno, which sqrt() has to set.
inline double fp_sqrt(double x) { return vget_lane_f64(vsqrt_f64(vdup_n_f64(x)), 0); }
inline float fp_sqrt(float x) { return vget_lane_f32(vsqrt_f32(vdup_n_f32(x)), 0); }
inline int32_t fp_saturate_i32(double x) {
  int32_t r;
  __asm__("fcvtzs %w0, %d1" : "=r"(r) : "w"(x));
  return r;
}
// fctiwz, fctidz: ARM saturates as the console does, but for a NaN.
inline int64_t fp_to_i32(double x) { return x != x ? int64_t(INT_MIN) : fp_saturate_i32(x); }
inline int64_t fp_to_i64(double x) { return x != x ? INT64_MIN : vcvtd_s64_f64(x); }

#undef REX_VU8
#undef REX_VU16
#undef REX_VU32
#undef REX_VS32
#undef REX_VF32

#else  // x86-64

inline simde__m128i vec_reverse(simde__m128i a) {
  return simde_mm_shuffle_epi8(a, simde_mm_load_si128((const simde__m128i*)simd::kVectorMaskL));
}
inline simde__m128i vec_load_left(simde__m128i quad, uint32_t ea) {
  return simde_mm_shuffle_epi8(quad, simde_mm_load_si128((const simde__m128i*)&simd::kVectorMaskL[(ea & 0xF) * 16]));
}
inline simde__m128i vec_load_right(simde__m128i quad, uint32_t ea) {
  return simde_mm_shuffle_epi8(quad, simde_mm_load_si128((const simde__m128i*)&simd::kVectorMaskR[(ea & 0xF) * 16]));
}
inline void vec_store_left(uint8_t* at, uint32_t ea, simde__m128i v) { generic::vec_store_left(at, ea, v); }
inline void vec_store_right(uint8_t* at, uint32_t ea, simde__m128i v) { generic::vec_store_right(at, ea, v); }
inline simde__m128i vec_perm(simde__m128i a, simde__m128i b, simde__m128i c) { return simd::PermuteBytes(a, b, c); }
inline simde__m128i vec_perm(simde__m128i a, simde__m128i c) { return simd::PermuteBytes(a, a, c); }
inline simde__m128i vec_select(simde__m128i a, simde__m128i b, simde__m128i c) {
  return simde_mm_or_si128(simde_mm_andnot_si128(c, a), simde_mm_and_si128(c, b));
}
inline simde__m128 vec_madd(simde__m128 a, simde__m128 b, simde__m128 c) {
  return simde_mm_add_ps(simde_mm_mul_ps(a, b), c);
}
inline simde__m128 vec_nmsub(simde__m128 a, simde__m128 b, simde__m128 c) {
  return simde_mm_xor_ps(simde_mm_sub_ps(simde_mm_mul_ps(a, b), c),
                         simde_mm_castsi128_ps(simde_mm_set1_epi32(int(0x80000000))));
}
inline simde__m128 vec_min(simde__m128 a, simde__m128 b) { return simde_mm_min_ps(a, b); }
inline simde__m128 vec_max(simde__m128 a, simde__m128 b) { return simde_mm_max_ps(a, b); }
inline simde__m128 vec_dot3(simde__m128 a, simde__m128 b) { return simde_mm_vmsum3fp(a, b); }
inline simde__m128 vec_dot4(simde__m128 a, simde__m128 b) { return simde_mm_vmsum4fp(a, b); }
inline simde__m128i vec_cts(simde__m128 a) { return simd::ConvertSaturate<i32, f32>(a); }
inline simde__m128i vec_ctu(simde__m128 a) { return simd::ConvertSaturate<u32, f32>(a); }
inline simde__m128 vec_cfu(simde__m128i a) { return simd::Convert<f32, u32>(a); }
template <int kLane>
inline simde__m128i vec_splat8(simde__m128i a) {
  return simde_mm_shuffle_epi8(a, simde_mm_set1_epi8(char(kLane)));
}
template <int kLane>
inline simde__m128i vec_splat16(simde__m128i a) {
  return simde_mm_shuffle_epi8(a, simde_mm_set1_epi16(short((kLane * 2) | ((kLane * 2 + 1) << 8))));
}
using generic::vec_log2;
using generic::vec_pack_u16_mod;
using generic::vec_pack_u16_sat;
using generic::vec_pack_u32_mod;
using generic::vec_pack_u32_sat;
using generic::vec_rol8;
using generic::vec_shl8;
using generic::vec_shr8;
using generic::vec_sra8;
using generic::vec_rol16;
using generic::vec_shl16;
using generic::vec_shr16;
using generic::vec_sra16;
using generic::vec_rol32;
using generic::vec_shl32;
using generic::vec_shr32;
using generic::vec_sra32;
inline float fp_load(const void* p) { return std::bit_cast<float>(__builtin_bswap32(*static_cast<const uint32_t*>(p))); }
inline void fp_store(void* p, float f) { *static_cast<uint32_t*>(p) = __builtin_bswap32(std::bit_cast<uint32_t>(f)); }
inline simde__m128 vec_recip(simde__m128 a) { return simde_mm_div_ps(simde_mm_set1_ps(1), a); }
inline simde__m128 vec_rsqrt(simde__m128 a) { return simde_mm_div_ps(simde_mm_set1_ps(1), simde_mm_sqrt_ps(a)); }
inline double fp_rsqrt(double x) { return 1.0 / std::sqrt(x); }
inline double fp_sqrt(double x) { return std::sqrt(x); }
inline float fp_sqrt(float x) { return std::sqrt(x); }
inline int64_t fp_to_i32(double x) {
  return x != x ? int64_t(INT_MIN) : x >= double(INT_MAX) ? INT_MAX : simde_mm_cvttsd_si32(simde_mm_load_sd(&x));
}
inline int64_t fp_to_i64(double x) {
  return x != x ? INT64_MIN : x >= double(LLONG_MAX) ? LLONG_MAX : simde_mm_cvttsd_si64(simde_mm_load_sd(&x));
}

#endif

// The guest word (halfword, byte) of v that stvewx (stvehx, stvebx) stores at ea.
inline uint32_t vec_word_at(simde__m128i v, uint32_t ea) {
  alignas(16) uint32_t w[4];
  simde_mm_store_si128((simde__m128i*)w, v);
  return w[3 - ((ea & 0xF) >> 2)];
}
inline uint16_t vec_half_at(simde__m128i v, uint32_t ea) {
  alignas(16) uint16_t h[8];
  simde_mm_store_si128((simde__m128i*)h, v);
  return h[7 - ((ea & 0xF) >> 1)];
}
inline uint8_t vec_byte_at(simde__m128i v, uint32_t ea) {
  alignas(16) uint8_t b[16];
  simde_mm_store_si128((simde__m128i*)b, v);
  return b[15 - (ea & 0xF)];
}

}  // namespace rex::ppc
