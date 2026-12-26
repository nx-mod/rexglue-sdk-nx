/**
 * @file        x360/guest_physical.h
 * @brief       The 512 MB of physical memory of the console, as the renderer reads them
 */

#pragma once

#include <rex/guest.h>
#include <rex/types.h>

namespace rex::x360 {

/** The host mapping of the guest's physical memory. It is one contiguous block. */
struct GuestPhysical {
  static constexpr u32 kSize = 0x20000000;

  u8* base = nullptr;

  template <typename T = u8*>
  T TranslatePhysical(u32 address) const {
    return reinterpret_cast<T>(base + (address & (kSize - 1)));
  }

  static GuestPhysical From(IPhysicalMemory& memory) {
    auto span = memory.GetWritablePhysicalSpan({0, kSize});
    return {span ? reinterpret_cast<u8*>(span->data()) : nullptr};
  }
};

}  // namespace rex::x360
