/**
 * @file        ui/overlay/debug_overlay.h
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */
#pragma once
#include <rex/platform.h>
#include <rex/types.h>
#include <rex/ui/ui_system.h>
#include <array>
#include <cstdint>
#include <functional>

#if REX_PLATFORM_SWITCH
#include <switch.h>

#include <imgui.h>
#endif

namespace rex::ui {

struct ModuleOverlayContext;

class DebugOverlayDialog : public DialogBase {
 public:
  explicit DebugOverlayDialog(const ModuleOverlayContext& context);
  ~DebugOverlayDialog();

  bool Draw(ImGuiIO& io) override;

 private:
#if REX_PLATFORM_SWITCH
  /** Restores the saved position, moves the window with L+R and the right stick, and saves it. */
  void PlaceWindow(const ImGuiIO& io);
  void SavePosition(const ImGuiIO& io);

  PadState pad_{};
  /** Top left corner as a fraction of the display, so that it holds on a television too. */
  ImVec2 position_{-1.0f, -1.0f};
  ImVec2 saved_{-1.0f, -1.0f};
  ImVec2 display_{};
  f64 moved_at_ = 0.0;
  bool started_ = false;
#endif
  const ModuleOverlayContext& context_;
#ifdef REXGLUE_ENABLE_PERF_COUNTERS
  static constexpr size_t kFrameHistorySize = 120;
  std::array<f32, kFrameHistorySize> frame_time_history_{};
  size_t frame_history_idx_ = 0;
#endif
};

}  // namespace rex::ui
