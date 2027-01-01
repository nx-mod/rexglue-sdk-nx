/**
 * @file        kernel/xboxkrnl/sha1_blocks.h
 *
 * SHA-1 over whole 64-byte blocks, with the processor's own instructions where it has them (ARMv8's crypto
 * extension: the Switch's A57). Halo 3 hashes its whole saved state at every checkpoint on its main thread, 150 to 200 ms
 * there with excrypt's byte by byte version: the game stood still at each one. The state is excrypt's, so its
 * other functions carry on from it.
 */

#pragma once

#include <algorithm>
#include <cstring>

#include <excrypt.h>

#include <rex/types.h>

// GCC turns the instructions on for one function; Clang only has them where the build does.
#if defined(__aarch64__) && ((defined(__GNUC__) && !defined(__clang__)) || defined(__ARM_FEATURE_SHA2) || \
                             defined(__ARM_FEATURE_CRYPTO))
#include <arm_neon.h>
#define REX_SHA1_ARMV8 1
#endif

namespace rex::kernel::xboxkrnl::detail {

#if defined(REX_SHA1_ARMV8)

#if !defined(__clang__)
__attribute__((target("+crypto")))
#endif
inline void Sha1Blocks(u32* state, const u8* data, size_t blocks) {
  const uint32x4_t k0 = vdupq_n_u32(0x5A827999), k1 = vdupq_n_u32(0x6ED9EBA1), k2 = vdupq_n_u32(0x8F1BBCDC),
                   k3 = vdupq_n_u32(0xCA62C1D6);
  uint32x4_t abcd = vld1q_u32(state);
  u32 e = state[4];
  for (; blocks; --blocks, data += 64) {
    const uint32x4_t abcd_before = abcd;
    const u32 e_before = e;
    uint32x4_t w[4];
    for (int i = 0; i < 4; ++i) {
      w[i] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + i * 16)));
    }
    // Twenty groups of four rounds; from the fifth, w[i & 3] is the next four words of the schedule.
#pragma GCC unroll 20
    for (int i = 0; i < 20; ++i) {
      if (i >= 4) {
        w[i & 3] = vsha1su1q_u32(vsha1su0q_u32(w[i & 3], w[(i + 1) & 3], w[(i + 2) & 3]), w[(i + 3) & 3]);
      }
      const uint32x4_t k = i < 5 ? k0 : i < 10 ? k1 : i < 15 ? k2 : k3;
      const uint32x4_t wk = vaddq_u32(w[i & 3], k);
      const u32 next = vsha1h_u32(vgetq_lane_u32(abcd, 0));
      abcd = i < 5               ? vsha1cq_u32(abcd, e, wk)
             : i >= 10 && i < 15 ? vsha1mq_u32(abcd, e, wk)
                                 : vsha1pq_u32(abcd, e, wk);
      e = next;
    }
    abcd = vaddq_u32(abcd, abcd_before);
    e += e_before;
  }
  vst1q_u32(state, abcd);
  state[4] = e;
}

/** ExCryptShaUpdate. */
inline void Sha1Update(EXCRYPT_SHA_STATE* state, const u8* input, u32 size) {
  const u32 held = state->count & 0x3F;
  if (held) {
    const u32 head = std::min<u32>(size, 64 - held);
    std::memcpy(state->buffer + held, input, head);
    state->count += head;
    input += head;
    size -= head;
    if (held + head < 64) {
      return;
    }
    Sha1Blocks(state->state, state->buffer, 1);
  }
  if (const u32 whole = size & ~0x3Fu) {
    Sha1Blocks(state->state, input, whole / 64);
    state->count += whole;
    input += whole;
    size -= whole;
  }
  std::memcpy(state->buffer, input, size);
  state->count += size;
}

#else

inline void Sha1Update(EXCRYPT_SHA_STATE* state, const u8* input, u32 size) { ExCryptShaUpdate(state, input, size); }

#endif

}  // namespace rex::kernel::xboxkrnl::detail
