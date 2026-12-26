#include "ui/overlay/debug_overlay.h"
#include "ui/overlay/overlay_context.h"
#include <rex/version.h>
#include <imgui.h>

#include <rex/ui/style.h>
#if REX_PLATFORM_SWITCH
#include <rex/platform/file.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#endif
#ifdef REXGLUE_ENABLE_PERF_COUNTERS
#include <rex/platform/perf.h>
#include <cinttypes>
#include <string_view>
#endif

namespace rex::ui {

#ifdef REXGLUE_ENABLE_PERF_COUNTERS
namespace {

i64 Snapshot(std::string_view name) {
  const auto id = rex::platform::FindCounter(name);
  return id ? rex::platform::GetSnapshotCounter(*id) : 0;
}

}  // namespace
#endif

DebugOverlayDialog::DebugOverlayDialog(const ModuleOverlayContext& context) : context_(context) {}

DebugOverlayDialog::~DebugOverlayDialog() {}

#if REX_PLATFORM_SWITCH
namespace {

std::filesystem::path PositionFile() {
  return rex::platform::GetExecutableFolder() / "overlay_depuracion.txt";
}

}  // namespace

void DebugOverlayDialog::PlaceWindow(const ImGuiIO& io) {
  if (!started_) {
    started_ = true;
    padInitializeAny(&pad_);
    std::ifstream file(PositionFile());
    ImVec2 read;
    if (file >> read.x >> read.y && read.x >= 0.0f && read.x <= 1.0f && read.y >= 0.0f &&
        read.y <= 1.0f) {
      position_ = saved_ = read;
    }
  }
  padUpdate(&pad_);
  constexpr ::u64 kHold = HidNpadButton_L | HidNpadButton_R;
  const HidAnalogStickState stick = padGetStickPos(&pad_, 1);
  constexpr s32 kDeadZone = JOYSTICK_MAX / 5;
  const bool tilted = std::abs(stick.x) > kDeadZone || std::abs(stick.y) > kDeadZone;
  bool place = display_.x != io.DisplaySize.x || display_.y != io.DisplaySize.y;
  display_ = io.DisplaySize;
  if ((padGetButtons(&pad_) & kHold) == kHold && tilted && position_.x >= 0.0f) {
    // Full tilt crosses 80% of the display height in a second, on both axes.
    const f32 step = 0.8f * io.DisplaySize.y * io.DeltaTime / static_cast<f32>(JOYSTICK_MAX);
    position_.x += static_cast<f32>(stick.x) * step / io.DisplaySize.x;
    position_.y -= static_cast<f32>(stick.y) * step / io.DisplaySize.y;
    moved_at_ = ImGui::GetTime();
    place = true;
  }
  if (place && position_.x >= 0.0f) {
    position_.x = std::clamp(position_.x, 0.0f, 0.95f);
    position_.y = std::clamp(position_.y, 0.0f, 0.95f);
    ImGui::SetNextWindowPos(
        ImVec2(position_.x * io.DisplaySize.x, position_.y * io.DisplaySize.y));
  }
}

void DebugOverlayDialog::SavePosition(const ImGuiIO& io) {
  // The window's own place also follows a finger that drags it.
  const ImVec2 window = ImGui::GetWindowPos();
  const ImVec2 now(window.x / io.DisplaySize.x, window.y / io.DisplaySize.y);
  // ImGui rounds to whole pixels: a smaller difference is the stick's fraction, which is kept.
  if (std::abs(now.x - position_.x) * io.DisplaySize.x > 1.0f ||
      std::abs(now.y - position_.y) * io.DisplaySize.y > 1.0f) {
    if (position_.x < 0.0f) {
      saved_ = now;  // the first place, not one the player chose
    }
    position_ = now;
    moved_at_ = ImGui::GetTime();
  }
  if (ImGui::GetTime() - moved_at_ > 1.0 && (std::abs(position_.x - saved_.x) > 1e-3f ||
                                             std::abs(position_.y - saved_.y) > 1e-3f)) {
    std::ofstream(PositionFile(), std::ios::trunc)
        << std::format("{:.4f} {:.4f}\n", position_.x, position_.y);
    saved_ = position_;
  }
}
#endif

bool DebugOverlayDialog::Draw(ImGuiIO& io) {
  ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
#if REX_PLATFORM_SWITCH
  PlaceWindow(io);
#endif
#ifdef REXGLUE_ENABLE_PERF_COUNTERS
  ImGui::SetNextWindowSize(ImVec2(280, 280), ImGuiCond_FirstUseEver);
#else
  ImGui::SetNextWindowSize(ImVec2(220, 60), ImGuiCond_FirstUseEver);
#endif
  ImGui::SetNextWindowBgAlpha(context_.base.ui.GetStyle().metrics.window_alpha.hud);
  // It only shows data, so it takes no focus from the title or from another menu.
  if (ImGui::Begin("Debug##overlay", nullptr,
                   ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoNavInputs |
                       ImGuiWindowFlags_NoFocusOnAppearing)) {
#if REX_PLATFORM_SWITCH
    SavePosition(io);
#endif
    if (FrameStatsProvider& provider = context_.frame_stats) {
      auto stats = provider();
      if (stats.frame_count > 0) {
        ImGui::Text("Guest: %.1f FPS (%.2f ms)", stats.fps, stats.frame_time_ms);
      }
    }
#ifdef REXGLUE_ENABLE_PERF_COUNTERS
    ImGui::Separator();

    auto ft_us = rex::platform::GetSnapshotCounter(rex::platform::CounterID::kFrameTimeUs);
    f32 ft_ms = static_cast<f32>(ft_us) / 1000.0f;
    frame_time_history_[frame_history_idx_] = ft_ms;
    frame_history_idx_ = (frame_history_idx_ + 1) % kFrameHistorySize;
    ImGui::PlotLines("##ft", frame_time_history_.data(), kFrameHistorySize,
                     static_cast<int>(frame_history_idx_), "Frame (ms)", 0.0f, 50.0f,
                     ImVec2(200, 40));

    ImGui::Text("Draw: %" PRId64 "  Stalls: %" PRId64 "  Verts: %" PRId64, Snapshot("draw_calls"),
                Snapshot("command_buffer_stalls"), Snapshot("vertices_processed"));

    ImGui::Text("XMA: %" PRId64 "  Lat: %.1fms  BufQ: %" PRId64, Snapshot("xma_frames_decoded"),
                static_cast<f32>(Snapshot("audio_frame_latency_us")) / 1000.0f,
                Snapshot("buffer_queue_depth"));

    ImGui::Text("Dispatch: %" PRId64 "  IRQ: %" PRId64, Snapshot("functions_dispatched"),
                Snapshot("interrupt_dispatches"));

    ImGui::Text("Threads: %" PRId64 "  APC: %" PRId64 "  Contention: %" PRId64,
                Snapshot("active_threads"), Snapshot("apc_queue_depth"),
                Snapshot("critical_region_contentions"));

    auto tex_h = Snapshot("texture_cache_hits");
    auto tex_m = Snapshot("texture_cache_misses");
    auto pip_h = Snapshot("pipeline_cache_hits");
    auto pip_m = Snapshot("pipeline_cache_misses");
    ImGui::Text("TexCache: %" PRId64 "/%" PRId64 "  PipeCache: %" PRId64 "/%" PRId64, tex_h,
                tex_h + tex_m, pip_h, pip_h + pip_m);
#endif
  }
  ImGui::End();

  auto text_size = ImGui::CalcTextSize(rex::GetBuildStamp());
  f32 padding = ImGui::GetStyle().WindowPadding.x * 2.0f;
  f32 bottom_offset = io.DisplaySize.y * 0.03f;
  ImGui::SetNextWindowPos(ImVec2((io.DisplaySize.x - text_size.x - padding) * 0.5f,
                                 io.DisplaySize.y - text_size.y - bottom_offset));
  ImGui::SetNextWindowSize(ImVec2(0, 0));
  ImGui::PushStyleColor(ImGuiCol_Text, ToImVec4(context_.base.ui.GetStyle().debug.muted_text));
  if (ImGui::Begin("##watermark", nullptr,
                   ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoBackground |
                       ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav |
                       ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_AlwaysAutoResize)) {
    ImGui::TextUnformatted(rex::GetBuildStamp());
  }
  ImGui::End();
  ImGui::PopStyleColor();
  return true;
}

}  // namespace rex::ui
