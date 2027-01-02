/**
 * @file        xam/xam_memory.cpp
 * @brief       Memory routines served to the XAM import table and to the shim layer
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include "xam/xam_bodies.h"
#include "xam/copy_changed.h"

#include <atomic>
#include <chrono>
#include <cstring>

#include <rex/logging/log_category.h>
#include <rex/ppc/hook.h>

namespace rex::xam {

namespace {

// Copies of a megabyte or more, such as the whole state a game hands its renderer every frame: each way is timed on the first
// ones, in turns, and the quicker one stays. Which it is depends on the console's memory and on how much changes.
void CopyLarge(u8* dst, const u8* src, u32 n) {
  constexpr u32 kTimed = 400;
  static std::atomic<u32> calls{0};
  static std::atomic<u64> spent[2] = {};  // ns per megabyte, added up
  static std::atomic<bool> only_changed{false};
  const u32 call = calls.load(std::memory_order_relaxed) < kTimed ? calls.fetch_add(1) : kTimed;
  const bool changed = call < kTimed ? call & 1 : only_changed.load(std::memory_order_relaxed);
  const auto start = call < kTimed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (changed) {
    CopyChanged(dst, src, n);
  } else {
    std::memcpy(dst, src, n);
  }
  if (call >= kTimed) {
    return;
  }
  const u64 ns = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
  spent[call & 1] += ns * 1024 / (n >> 10);
  if (call == kTimed - 1) {
    only_changed = spent[1] < spent[0];
    REXLOG_INFO("XMemCpy of {} KB: {:.2f} ms a megabyte whole, {:.2f} only what changed", n >> 10, double(spent[0]) / (kTimed / 2) / 1e6,
                double(spent[1]) / (kTimed / 2) / 1e6);
  }
}

}  // namespace

REX_XAM_SHIM_FN(XMemCpy, void*, void* dst, const void* src, u32 n) {
  auto* const to = static_cast<u8*>(dst);
  const auto* const from = static_cast<const u8*>(src);
  if (n >= 1u << 20 && (to + n <= from || from + n <= to)) {
    CopyLarge(to, from, n);
    return dst;
  }
  return std::memcpy(dst, src, n);
}

REX_XAM_SHIM_FN(XMemSet, void*, void* dst, int val, u32 n) {
  return std::memset(dst, val, n);
}

}  // namespace rex::xam
