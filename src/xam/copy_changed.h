/**
 * @file        xam/copy_changed.h
 * @brief       A copy that leaves alone what is already the same
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace rex::xam {

/**
 * Copies `n` bytes between ranges that do not overlap, writing only the 64-byte blocks that differ. For large buffers copied
 * again and again with few changes: memory is then read twice but hardly written.
 */
inline void CopyChanged(uint8_t* dst, const uint8_t* src, size_t n) {
  size_t i = 0;
#if defined(__aarch64__)
  for (; i + 64 <= n; i += 64) {
    __builtin_prefetch(src + i + 512);
    __builtin_prefetch(dst + i + 512);
    const uint8x16x4_t s = vld1q_u8_x4(src + i), d = vld1q_u8_x4(dst + i);
    const uint8x16_t changed = vorrq_u8(vorrq_u8(veorq_u8(s.val[0], d.val[0]), veorq_u8(s.val[1], d.val[1])),
                                        vorrq_u8(veorq_u8(s.val[2], d.val[2]), veorq_u8(s.val[3], d.val[3])));
    const uint64x2_t bits = vreinterpretq_u64_u8(changed);
    if (vgetq_lane_u64(bits, 0) | vgetq_lane_u64(bits, 1)) {
      vst1q_u8_x4(dst + i, s);
    }
  }
#else
  for (; i + 64 <= n; i += 64) {
    if (std::memcmp(dst + i, src + i, 64) != 0) {
      std::memcpy(dst + i, src + i, 64);
    }
  }
#endif
  std::memcpy(dst + i, src + i, n - i);
}

}  // namespace rex::xam
