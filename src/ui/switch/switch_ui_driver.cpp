/**
 * @file        ui/switch/switch_ui_driver.cpp
 * @brief       The screen, the applet and the touch panel of the Nintendo Switch
 *
 * One display, owned whole by the application. The console has no keyboard, so holding L and R and
 * pressing a direction sends the key that opens an overlay on a PC:
 *
 *   L + R + Up     F3   debug overlay
 *   L + R + Right  F4   settings
 *   L + R + Down   `    console
 *   L + R + Left   F7   achievements
 *   L + R + Plus   F10  the title's own menu, if it has one (the title sees Plus too, so it pauses)
 *
 * A finger on the screen is the left mouse button.
 */

#include <array>
#include <cstdio>
#include <format>
#include <memory>

#include <switch.h>

#include <rex/driver_context.h>
#include <rex/driver_module.h>
#include <rex/driver_registration.h>
#include <rex/logging/log_category.h>
#include <rex/memory/host.h>
#include <rex/platform/process.h>
#include <rex/platform/switch_console.h>
#include <rex/ui/switch_saltynx.h>
#include <rex/ui/ui_driver.h>

namespace rex::ui::nx {
namespace {

/** Reverse-NX changes the mode without an applet event, so the mode is read on every pass. */
bool IsDocked() {
  return switch_saltynx::ModoBase(appletGetOperationMode() == AppletOperationMode_Console);
}

/** The applet's resolution counts only when it agrees with the mode in effect. */
WindowSize QueryDisplaySize() {
  const bool docked = IsDocked();
  s32 width = 0;
  s32 height = 0;
  if (R_SUCCEEDED(appletGetDefaultDisplayResolution(&width, &height)) && width > 0 && height > 0 &&
      (width >= 1920) == docked) {
    return {static_cast<u32>(width), static_cast<u32>(height)};
  }
  return docked ? WindowSize{1920, 1080} : WindowSize{1280, 720};
}

struct Shortcut {
  ::u64 button;
  VirtualKey key;
};

constexpr ::u64 kShortcutHold = HidNpadButton_L | HidNpadButton_R;
constexpr std::array<Shortcut, 6> kShortcuts = {{
    {HidNpadButton_Up, VirtualKey::kF3},
    {HidNpadButton_Right, VirtualKey::kF4},
    {HidNpadButton_Down, VirtualKey::kOem3},
    {HidNpadButton_Left, VirtualKey::kF7},
    {HidNpadButton_Plus, VirtualKey::kF10},
    {HidNpadButton_Minus, VirtualKey::kF8},  // for a window of the title's own
}};

/** The controller as the keys that move through the menus. */
constexpr std::array<Shortcut, 12> kMenuKeys = {{
    {HidNpadButton_Up, VirtualKey::kUp},
    {HidNpadButton_Down, VirtualKey::kDown},
    {HidNpadButton_Left, VirtualKey::kLeft},
    {HidNpadButton_Right, VirtualKey::kRight},
    {HidNpadButton_StickLUp, VirtualKey::kUp},
    {HidNpadButton_StickLDown, VirtualKey::kDown},
    {HidNpadButton_StickLLeft, VirtualKey::kLeft},
    {HidNpadButton_StickLRight, VirtualKey::kRight},
    {HidNpadButton_A, VirtualKey::kSpace},
    {HidNpadButton_B, VirtualKey::kEscape},
    {HidNpadButton_ZL, VirtualKey::kPrior},
    {HidNpadButton_ZR, VirtualKey::kNext},
}};

/** The touch panel reports in handheld pixels, whatever the display. */
constexpr f32 kTouchWidth = 1280.0f;
constexpr f32 kTouchHeight = 720.0f;

class SwitchUIDriver final : public IUIDriver {
 public:
  SwitchUIDriver() { ueventCreate(&wakeup_, true); }
  ~SwitchUIDriver() override { Shutdown(); }

  std::string_view GetName() const override { return "switch"; }

  Result<void> Initialize(IDriverContext&) override {
    if (appletGetAppletType() == AppletType_LibraryApplet) {
      ExplainAlbum();
      return Err(ErrorCategory::kPlatform, "started from the album, without enough memory");
    }
    if (appletGetAppletType() != AppletType_Application) {
      REXUI_WARN(
          "not running as an application, about 400 MB of memory is not enough: start the "
          "Homebrew Menu by holding R while a game opens");
    }
    // HOME and sleep still suspend the process, but the focus change comes first, so the drawing
    // stops before the display does.
    if (const ::Result rc =
            appletSetFocusHandlingMode(AppletFocusHandlingMode_SuspendHomeSleepNotify);
        R_FAILED(rc)) {
      REXUI_WARN("appletSetFocusHandlingMode failed: 0x{:08X}", rc);
    }
    hidInitialize();
    hidInitializeTouchScreen();
    padInitializeAny(&pad_);
    started_ = true;
    return Ok();
  }

  void Shutdown() override {
    CloseUIWindow();
    if (started_) {
      hidExit();
      started_ = false;
    }
  }

  bool HasDisplay() const override { return true; }

  Result<void> OpenWindow(const WindowConfig&) override {
    window_ = nwindowGetDefault();
    if (!window_ || !nwindowIsValid(window_)) {
      window_ = nullptr;
      return Err(ErrorCategory::kPlatform, "the system gave no window");
    }
    size_ = QueryDisplaySize();
    has_focus_ = appletGetFocusState() == AppletFocusState_InFocus;
    REXUI_INFO("{}, {}x{}", IsDocked() ? "docked" : "handheld", size_.width_px, size_.height_px);
    return Ok();
  }
  void CloseUIWindow() override { window_ = nullptr; }

  void SetTitle(std::string_view) override {}
  void SetSize(u32, u32) override {}
  void SetLimits(u32, u32, AspectRatio) override {}
  void SetFullscreen(bool, bool, i32, u32, u32) override {}
  void RaiseWindow() override {}
  void SetCursorShape(bool, CursorShape) override {}
  void SetPointerMode(PointerMode) override {}
  void CaptureMouse(bool) override {}
  /** Text of the size of a handheld game, also on a television. */
  f32 GetContentScale() const override { return static_cast<f32>(size_.height_px) / kTouchHeight; }
  WindowSize GetWindowSize() const override { return size_; }
  bool HasFocus() const override { return has_focus_; }
  void SetTextInputActive(bool) override {}

  Result<NativeWindow> GetNativeWindow() const override {
    if (!window_) {
      return Err<NativeWindow>(ErrorCategory::kNotFound, "the window is not open");
    }
    NativeWindow result;
    result.type = NativeWindow::Type::kSwitch;
    result.window = window_;
    return result;
  }

  bool WaitEvents(IUIEventListener& listener, u32 timeout_ms) override {
    if (timeout_ms > 0) {
      s32 index = -1;
      waitMulti(&index, static_cast<::u64>(timeout_ms) * 1'000'000, waiterForUEvent(&wakeup_),
                waiterForEvent(appletGetMessageEvent()));
    }
    if (!appletMainLoop() && !closing_) {
      closing_ = true;
      listener.OnUIEvent(UIEvent(UIEvent::Type::kClose));
    }
    if (!window_) {
      return !closing_;
    }
    if (const bool focus = appletGetFocusState() == AppletFocusState_InFocus; focus != has_focus_) {
      has_focus_ = focus;
      listener.OnUIEvent(UISetupEvent(UIEvent::Type::kFocus));
      InputEvent event;
      event.type = focus ? InputEvent::Type::kFocusGained : InputEvent::Type::kFocusLost;
      listener.OnInputEvent(event);
    }
    if (const WindowSize size = QueryDisplaySize();
        size.width_px != size_.width_px || size.height_px != size_.height_px) {
      REXUI_INFO("display {}x{} -> {}x{}", size_.width_px, size_.height_px, size.width_px,
                 size.height_px);
      size_ = size;
      listener.OnUIEvent(UISetupEvent(UIEvent::Type::kResize));
      listener.OnUIEvent(UISetupEvent(UIEvent::Type::kDPIChanged));
      InputEvent event;
      event.type = InputEvent::Type::kResize;
      event.width = size.width_px;
      event.height = size.height_px;
      listener.OnInputEvent(event);
    }
    SendShortcuts(listener);
    SendTouch(listener);
    return !closing_;
  }
  void WakeUp() override { ueventSignal(&wakeup_); }

  Result<u32> ShowMessageBox(MessageType type, std::string_view title, std::string_view body,
                             std::span<const std::string>) override {
    rex::ShowMessageBox(type, std::format("{}\n{}", title, body));
    return 0u;
  }
  Result<std::vector<std::filesystem::path>> ShowFileDialog(const FileDialogConfig&) override {
    return Err<std::vector<std::filesystem::path>>(ErrorCategory::kPlatform,
                                                   "the Switch has no file dialog");
  }
  std::vector<Monitor> GetDisplays() override {
    Monitor monitor;
    monitor.name = IsDocked() ? "Television" : "Nintendo Switch";
    const WindowSize size = QueryDisplaySize();
    monitor.width = monitor.usable_width = size.width_px;
    monitor.height = monitor.usable_height = size.height_px;
    monitor.refresh_rate = 60.0f;
    return {monitor};
  }
  std::vector<platform::HostLocale> GetPreferredLocales() override {
    return platform::GetPreferredLocales();
  }
  std::string GetClipboardText() override { return clipboard_; }
  void SetClipboardText(std::string_view text) override { clipboard_ = text; }

 private:
  /** From the album the title would die on a black screen for lack of memory. Says what to do instead. */
  static void ExplainAlbum() {
    const platform::SwitchConsole console;
    ::PadState pad;
    padConfigureInput(1, HidNpadStyleSet_NpadStandard);
    padInitializeDefault(&pad);
    std::printf(
        "\n  Pas assez de memoire : ce jeu ne se lance pas depuis l'album.\n"
        "  Maintenez R en lancant un jeu installe, puis ouvrez-le de la.\n\n"
        "  Not enough memory: this game does not run from the album.\n"
        "  Hold R while starting an installed game, and open it from there.\n\n\n"
        "  A : fermer / close\n");
    consoleUpdate(nullptr);
    while (appletMainLoop()) {
      padUpdate(&pad);
      if (padGetButtonsDown(&pad) & (HidNpadButton_A | HidNpadButton_B | HidNpadButton_Plus)) {
        break;
      }
      svcSleepThread(16'666'667);
    }
  }

  void SendShortcuts(IUIEventListener& listener) {
    padUpdate(&pad_);
    const ::u64 held = padGetButtons(&pad_);
    const bool hold = (held & kShortcutHold) == kShortcutHold;
    for (size_t i = 0; i < kShortcuts.size(); ++i) {
      const bool down = hold && (held & kShortcuts[i].button) != 0;
      if (down == shortcut_down_[i]) {
        continue;
      }
      shortcut_down_[i] = down;
      InputEvent event;
      event.type = down ? InputEvent::Type::kKeyDown : InputEvent::Type::kKeyUp;
      event.key = kShortcuts[i].key;
      listener.OnInputEvent(event);
    }
    // The D-pad of a shortcut does not also move the menu it opens.
    const ::u64 menu = (held & kShortcutHold) != 0 ? 0 : held;
    for (size_t i = 0; i < kMenuKeys.size(); ++i) {
      const bool down = (menu & kMenuKeys[i].button) != 0;
      if (down == menu_key_down_[i]) {
        continue;
      }
      menu_key_down_[i] = down;
      InputEvent event;
      event.type = down ? InputEvent::Type::kKeyDown : InputEvent::Type::kKeyUp;
      event.key = kMenuKeys[i].key;
      listener.OnInputEvent(event);
    }
  }

  void SendTouch(IUIEventListener& listener) {
    HidTouchScreenState state{};
    const bool touching = hidGetTouchScreenStates(&state, 1) != 0 && state.count > 0;
    InputEvent event;
    if (touching) {
      const f32 x =
          static_cast<f32>(state.touches[0].x) * static_cast<f32>(size_.width_px) / kTouchWidth;
      const f32 y =
          static_cast<f32>(state.touches[0].y) * static_cast<f32>(size_.height_px) / kTouchHeight;
      if (!touching_ || x != touch_x_ || y != touch_y_) {
        event.type = InputEvent::Type::kMotion;
        event.dx = touching_ ? x - touch_x_ : 0.0f;
        event.dy = touching_ ? y - touch_y_ : 0.0f;
        touch_x_ = x;
        touch_y_ = y;
        event.x = x;
        event.y = y;
        listener.OnInputEvent(event);
      }
    }
    if (touching != touching_) {
      touching_ = touching;
      event = {};
      event.type = touching ? InputEvent::Type::kButtonDown : InputEvent::Type::kButtonUp;
      event.button = MouseButton::kLeft;
      event.x = touch_x_;
      event.y = touch_y_;
      listener.OnInputEvent(event);
    }
  }

  UEvent wakeup_{};
  NWindow* window_ = nullptr;
  WindowSize size_{1280, 720};
  bool started_ = false;
  bool has_focus_ = true;
  bool closing_ = false;
  ::PadState pad_{};
  std::array<bool, kShortcuts.size()> shortcut_down_{};
  std::array<bool, kMenuKeys.size()> menu_key_down_{};
  bool touching_ = false;
  f32 touch_x_ = 0.0f;
  f32 touch_y_ = 0.0f;
  std::string clipboard_;
};

std::unique_ptr<IDriver> CreateDriver() {
  return std::make_unique<SwitchUIDriver>();
}

constexpr std::array<DriverRegistration, 1> kDrivers = {
    DriverRegistration{DriverType::kUI, "switch", {}, &CreateDriver}};

}  // namespace

class SwitchUIProvider final : public Module, public IDriverModule {
 public:
  REX_MODULE_NAME("rexui-switch")
  REX_SERVES(::rex::IDriverModule)

  [[nodiscard]] Result<void> Connect(IInterfaceFactory&) override {
    rex::memory::SetTagName(rex::ui::kUI, "UI");
    return Ok();
  }
  std::span<const DriverRegistration> GetDrivers() const override { return kDrivers; }
};

}  // namespace rex::ui::nx

REX_DECLARE_MODULE(rex::ui::nx::SwitchUIProvider)
