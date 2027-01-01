/**
 * The vector operations the generated code calls by name (rex/ppc/vmx_host.h), against plain scalar versions. The
 * fast versions are per host: run it on ARM too (qemu-aarch64 will do).
 */

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>

#include <catch2/catch_test_macros.hpp>

#include <rex/ppc/context.h>
#include <rex/ppc/vmx_host.h>

using namespace rex::ppc;
using generic::Lanes;

namespace {

std::mt19937_64 g_random(20261225);

// Bits of every kind: noise, floats of ordinary size, floats around 3.0 (the packed formats), special values.
Lanes Any() {
  static constexpr uint32_t kSpecial[] = {
      0,          0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00001, 1,          0x807FFFFF, 0x00800000,
      0x3F800000, 0xBF800000, 0x40400000, 0x404000FF, 0x40400100, 0x403FFE00, 0x403FFE01, 0x404001FF, 0x40400200,
      0x403F8000, 0x403F8001, 0x40407FFF, 0x40408000, 0x477FE000, 0x477FE001, 0x477FFFFF, 0x47800000, 0x38800000,
      0x387FFFFF, 0x33800000, 0x33000000, 0x4F000000, 0xCF000000, 0x4F800000, 0x4EFFFFFF, 0x7F7FFFFF, 0xFFFFFFFF,
      0x80008000, 0x7FFF8000, 0x00010000, 0x0000FFFF, 0x03FF0001, 0x7C007FFF, 0xFC000400, 0x80010200};
  Lanes r;
  for (int i = 0; i < 4; ++i) {
    const uint64_t n = g_random();
    switch (n & 3) {
      case 0: r.u32[i] = uint32_t(n >> 32); break;
      case 1: r.f32[i] = float(int64_t(n) >> 34) / 65536.0f; break;
      case 2: r.u32[i] = 0x40400000 + int32_t(uint32_t(n >> 32)) / (1 << ((n >> 2) & 15)) / 8192; break;
      default: r.u32[i] = kSpecial[(n >> 32) % std::size(kSpecial)]; break;
    }
  }
  return r;
}

bool Same(simde__m128i a, simde__m128i b) { return !std::memcmp(&a, &b, 16); }
bool SameFloat(float a, float b) { return (a != a && b != b) || std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b); }

constexpr int kTimes = 200000;

template <typename F>
Lanes Each(F f) {
  Lanes r;
  for (int i = 0; i < 4; ++i) r.f32[i] = f(i);
  return r;
}
#define SAME_FLOATS(x, y)                                 \
  do {                                                    \
    const Lanes got_{.f = (x)}, want_ = (y);              \
    bool ok_ = true;                                      \
    for (int i_ = 0; i_ < 4; ++i_)                        \
      ok_ = ok_ && SameFloat(got_.f32[i_], want_.f32[i_]); \
    if (!ok_) FAIL_CHECK(#x);                             \
  } while (0)

}  // namespace

TEST_CASE("unaligned vector loads and stores touch only their bytes", "[ppc][vector]") {
  alignas(16) uint8_t memory[64], expected[64];
  for (int t = 0; t < 20000; ++t) {
    for (uint8_t& m : memory) m = uint8_t(g_random());
    std::memcpy(expected, memory, 64);
    const Lanes v = Any();
    const uint32_t ea = 16 + (t & 15);
    const auto quad = [&](uint32_t at) { return simde_mm_load_si128((const simde__m128i*)(memory + (at & ~15u))); };

    // lvlx and lvrx: together, the 16 bytes at ea.
    const Lanes whole{.v = simde_mm_or_si128(vec_load_left(quad(ea), ea), vec_load_right(quad(ea + 15), ea + 16))};
    for (int i = 0; i < 16; ++i) {
      if (whole.u8[15 - i] != memory[ea + i]) FAIL_CHECK("load at " << (ea & 15));
    }
    generic::vec_store_left(expected + ea, ea, v.v);
    vec_store_left(memory + ea, ea, v.v);
    if (std::memcmp(memory, expected, 64)) FAIL_CHECK("store left at " << (ea & 15));
    generic::vec_store_right(expected + 16 + ea, ea, v.v);
    vec_store_right(memory + 16 + ea, ea, v.v);
    if (std::memcmp(memory, expected, 64)) FAIL_CHECK("store right at " << (ea & 15));
    for (int i = 0; i < 16; ++i) {
      if (memory[ea + i] != v.u8[15 - i]) FAIL_CHECK("both stores at " << (ea & 15));
    }
  }
}

TEST_CASE("vector floating point by name", "[ppc][vector]") {
  double worst_recip = 0, worst_rsqrt = 0, worst_scalar = 0, worst_log = 0;
  for (int t = 0; t < kTimes; ++t) {
    const Lanes a = Any(), b = Any(), c = Any();
#if defined(__aarch64__)
    SAME_FLOATS(vec_madd(a.f, b.f, c.f), Each([&](int i) { return std::fma(a.f32[i], b.f32[i], c.f32[i]); }));
    SAME_FLOATS(vec_nmsub(a.f, b.f, c.f), Each([&](int i) {
                  volatile float r = std::fma(a.f32[i], b.f32[i], -c.f32[i]);  // or GCC loses the sign of a zero
                  return -r;
                }));
    SAME_FLOATS(vec_min(a.f, b.f), Each([&](int i) {
                  const float x = a.f32[i], y = b.f32[i];
                  return x != x || y != y ? NAN : x == y ? (std::signbit(x) ? x : y) : x < y ? x : y;
                }));
    SAME_FLOATS(vec_max(a.f, b.f), Each([&](int i) {
                  const float x = a.f32[i], y = b.f32[i];
                  return x != x || y != y ? NAN : x == y ? (std::signbit(x) ? y : x) : x > y ? x : y;
                }));
#endif
    const Lanes d3{.f = vec_dot3(a.f, b.f)}, e3{.f = simde_mm_vmsum3fp(a.f, b.f)};
    const Lanes d4{.f = vec_dot4(a.f, b.f)}, e4{.f = simde_mm_vmsum4fp(a.f, b.f)};
    for (int i = 0; i < 4; ++i) {
      if (!SameFloat(d3.f32[i], e3.f32[i])) FAIL_CHECK("dot3");
      if (!SameFloat(d4.f32[i], e4.f32[i])) FAIL_CHECK("dot4");
      const Lanes s{.v = vec_cts(a.f)}, u{.v = vec_ctu(a.f)}, f{.f = vec_cfu(a.v)};
      const double x = a.f32[i];
      if (s.s32[i] != (x != x ? 0 : x >= 2147483647.0 ? INT_MAX : x <= -2147483648.0 ? INT_MIN : int32_t(x))) FAIL_CHECK("cts");
      if (u.u32[i] != (!(x > 0) ? 0u : x >= 4294967295.0 ? 0xFFFFFFFFu : uint32_t(x))) FAIL_CHECK("ctu");
      if (f.f32[i] != float(a.u32[i])) FAIL_CHECK("cfu");
    }

    const Lanes re{.f = vec_recip(a.f)}, rs{.f = vec_rsqrt(a.f)}, lg{.f = vec_log2(a.f)};
    for (int i = 0; i < 4; ++i) {
      const float x = a.f32[i];
      const auto error = [](double got, double want) { return std::abs(got / want - 1.0); };
      if (x != x) {
        if (re.f32[i] == re.f32[i] || rs.f32[i] == rs.f32[i] || lg.f32[i] == lg.f32[i]) FAIL_CHECK("estimate of a NaN");
        continue;
      }
      if (x == 0 || std::isinf(x)) {
        if (!SameFloat(re.f32[i], 1.0f / x)) FAIL_CHECK("reciprocal of " << x);
      } else if (std::isnormal(1.0f / x)) {
        worst_recip = std::max(worst_recip, error(re.f32[i], 1.0 / x));
      }
      if (x < 0) {
        if (rs.f32[i] == rs.f32[i] || lg.f32[i] == lg.f32[i]) FAIL_CHECK("root or logarithm of " << x);
      } else if (x == 0 || std::isinf(x)) {
        if (!std::isinf(lg.f32[i]) || (lg.f32[i] < 0) != (x == 0)) FAIL_CHECK("logarithm of " << x);
        if (std::abs(rs.f32[i]) != 1.0f / std::sqrt(std::abs(x))) FAIL_CHECK("reciprocal root of " << x);
      } else {
        if (std::isnormal(x)) {
          worst_rsqrt = std::max(worst_rsqrt, error(rs.f32[i], 1.0 / std::sqrt(double(x))));
        } else if (!(rs.f32[i] > 9e18f)) {  // the console takes it for zero
          FAIL_CHECK("reciprocal root of a denormal");
        }
        worst_scalar = std::max(worst_scalar, error(fp_rsqrt(x), 1.0 / std::sqrt(double(x))));
        const double l = std::log2(double(x));
        worst_log = std::max(worst_log, std::abs(lg.f32[i] - l) / std::max(1.0, std::abs(l)));
        if (fp_sqrt(double(x)) != std::sqrt(double(x)) || fp_sqrt(x) != std::sqrt(x)) FAIL_CHECK("square root");
      }
    }
  }
  CHECK(worst_recip < 1.0 / 32768);
  CHECK(worst_rsqrt < 1.0 / 32768);
  CHECK(worst_scalar < 1.0 / 32768);
  CHECK(worst_log < 1e-6);
  CHECK(fp_rsqrt(0.0) == std::numeric_limits<double>::infinity());
  CHECK(fp_rsqrt(std::numeric_limits<double>::infinity()) == 0.0);
  CHECK(std::isnan(fp_rsqrt(-1.0)));
}

TEST_CASE("fctiwz and fctidz saturate", "[ppc][float]") {
  CHECK(fp_to_i32(NAN) == 0x80000000ll);
  CHECK(fp_to_i32(-1.9) == -1);
  CHECK(fp_to_i32(1e10) == INT_MAX);
  CHECK(fp_to_i32(2147483647.5) == INT_MAX);
  CHECK(int32_t(fp_to_i32(-1e10)) == INT_MIN);
  CHECK(fp_to_i64(NAN) == INT64_MIN);
  CHECK(fp_to_i64(9223372036854775808.0) == INT64_MAX);
  CHECK(fp_to_i64(-1e30) == INT64_MIN);
  CHECK(fp_to_i64(-3.99) == -3);
}

TEST_CASE("big-endian floats in memory", "[ppc][float]") {
  for (int t = 0; t < 10000; ++t) {
    const Lanes a = Any();
    uint32_t memory = __builtin_bswap32(a.u32[0]), out = 0;
    const float f = fp_load(&memory);
    if (std::bit_cast<uint32_t>(f) != a.u32[0]) FAIL_CHECK("load");
    fp_store(&out, a.f32[0]);
    if (out != memory) FAIL_CHECK("store");
  }
}

TEST_CASE("cr6 after a vector compare", "[ppc][vector]") {
  for (int m = 0; m < 16; ++m) {
    Lanes v;
    for (int i = 0; i < 4; ++i) v.s32[i] = m >> i & 1 ? -1 : 0;
    PPCCRRegister words{}, bytes{};
    words.SetFromMask(v.f, 0xF);
    bytes.SetFromMask(v.v, 0xFFFF);
    CHECK(words.lt == (m == 15));
    CHECK(words.eq == (m == 0));
    CHECK(bytes.lt == (m == 15));
    CHECK(bytes.eq == (m == 0));
  }
  Lanes one;
  std::memset(&one, 0xFF, 16);
  one.u8[7] = 0;
  PPCCRRegister cr{};
  cr.SetFromMask(one.v, 0xFFFF);
  CHECK((!cr.lt && !cr.eq));
  std::memset(&one, 0, 16);
  one.u8[8] = 0xFF;
  cr.SetFromMask(one.v, 0xFFFF);
  CHECK((!cr.lt && !cr.eq));
}
