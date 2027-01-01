/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2021 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <algorithm>
#include <cstring>

#include <rex/assert.h>
#include <rex/memory/endian.h>
#include <rex/memory/stream.h>
#include <rex/types.h>

namespace rex {

namespace {
// The 64 bits from `byte` on, big endian, touching only the stream's own bytes: those past its end read as 0. A plain
// 8-byte load of a packet's last bits reads beyond it, and an XMA packet can end where the guest's mapped memory does
// (Halo 3 on the console: data abort in the XMA decoder's thread, 7 bytes before the end of a 2 KB packet).
u64 LoadWithin(const u8* buffer, size_t byte, size_t size_bits) {
  const size_t size_bytes = (size_bits + 7) >> 3;
  if (byte + 8 <= size_bytes) {
    return memory::load<be_u64>(buffer + byte);
  }
  u64 bits = 0;
  for (size_t i = 0; i < 8 && byte + i < size_bytes; ++i) {
    bits |= u64(buffer[byte + i]) << (56 - i * 8);
  }
  return bits;
}

void StoreWithin(u8* buffer, size_t byte, size_t size_bits, u64 bits) {
  const size_t size_bytes = (size_bits + 7) >> 3;
  if (byte + 8 <= size_bytes) {
    memory::store(buffer + byte, be_u64(bits));
    return;
  }
  for (size_t i = 0; i < 8 && byte + i < size_bytes; ++i) {
    buffer[byte + i] = u8(bits >> (56 - i * 8));
  }
}
}  // namespace

memory::BitStream::BitStream(u8* buffer, size_t size_in_bits)
    : buffer_(buffer), size_bits_(size_in_bits) {}

void memory::BitStream::SetOffset(size_t offset_bits) {
  REX_ASSERT(!(offset_bits > size_bits_));
  offset_bits_ = std::min(offset_bits, size_bits_);
}

size_t memory::BitStream::GetBitsRemaining() const {
  return size_bits_ - offset_bits_;
}

u64 memory::BitStream::Peek(size_t num_bits) {
  // A 64 bit load holds at most 57 bits at any bit offset.
  REX_ASSERT(!(num_bits > 57));
  REX_ASSERT(!(offset_bits_ + num_bits > size_bits_));
  if (num_bits == 0) {
    return 0;
  }

  size_t offset_bytes = offset_bits_ >> 3;
  size_t rel_offset_bits = offset_bits_ - (offset_bytes << 3);

  u64 bits = LoadWithin(buffer_, offset_bytes, size_bits_);

  bits >>= 64 - (rel_offset_bits + num_bits);

  bits &= (1ULL << num_bits) - 1;

  return bits;
}

u64 memory::BitStream::Read(size_t num_bits) {
  u64 val = Peek(num_bits);
  Advance(num_bits);

  return val;
}

bool memory::BitStream::Write(u64 val, size_t num_bits) {
  REX_ASSERT(!(num_bits > 57));
  REX_ASSERT(!(offset_bits_ + num_bits > size_bits_));

  size_t offset_bytes = offset_bits_ >> 3;
  size_t rel_offset_bits = offset_bits_ - (offset_bytes << 3);

  u64 mask = (1ULL << num_bits) - 1;
  mask <<= 64 - (rel_offset_bits + num_bits);
  mask = ~mask;

  val <<= 64 - (rel_offset_bits + num_bits);

  u64 bits = LoadWithin(buffer_, offset_bytes, size_bits_);

  bits &= mask;

  bits |= val;

  StoreWithin(buffer_, offset_bytes, size_bits_, bits);

  Advance(num_bits);

  return true;
}

size_t memory::BitStream::Copy(u8* dest_buffer, size_t num_bits) {
  size_t offset_bytes = offset_bits_ >> 3;
  size_t rel_offset_bits = offset_bits_ - (offset_bytes << 3);
  size_t bits_left = num_bits;
  size_t out_offset_bytes = 0;

  if (rel_offset_bits) {
    u64 bits = Peek(8 - rel_offset_bits);
    u8 clear_mask = ~((static_cast<u8>(1) << rel_offset_bits) - 1);
    dest_buffer[out_offset_bytes] &= clear_mask;
    dest_buffer[out_offset_bytes] |= static_cast<u8>(bits);

    bits_left -= 8 - rel_offset_bits;
    Advance(8 - rel_offset_bits);
    out_offset_bytes++;
  }

  if (bits_left >= 8) {
    std::memcpy(dest_buffer + out_offset_bytes, buffer_ + offset_bytes + out_offset_bytes,
                bits_left / 8);
    out_offset_bytes += (bits_left / 8);
    Advance((bits_left / 8) * 8);
    bits_left -= (bits_left / 8) * 8;
  }

  if (bits_left) {
    u64 bits = Peek(bits_left);
    bits <<= 8 - bits_left;

    u8 clear_mask = ((static_cast<u8>(1) << bits_left) - 1);
    dest_buffer[out_offset_bytes] &= clear_mask;
    dest_buffer[out_offset_bytes] |= static_cast<u8>(bits);
    Advance(bits_left);
  }

  return rel_offset_bits;
}

void memory::BitStream::Advance(size_t num_bits) {
  SetOffset(offset_bits_ + num_bits);
}

}  // namespace rex
