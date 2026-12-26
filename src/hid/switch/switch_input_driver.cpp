/**
 * @file        hid/switch/switch_input_driver.cpp
 * @brief       Pads of the Nintendo Switch through libnx HID
 */

#include <algorithm>
#include <array>
#include <cstring>
#include <format>
#include <memory>
#include <mutex>

#include <switch.h>

#include <rex/driver_context.h>
#include <rex/driver_module.h>
#include <rex/driver_registration.h>
#include <rex/hid/input_driver.h>
#include <rex/logging/log_category.h>
#include <rex/memory/host.h>
#include <rex/setting.h>
#include <rex/settings_registry.h>

namespace rex::hid::nx {
namespace {

constexpr size_t kSlotCount = 4;

struct ButtonMapping {
  ::u64 npad;
  u16 pad;
};

// Face buttons by letter (the default): the Switch's A is the Xbox A.
constexpr std::array<ButtonMapping, 4> kFaceByLetter = {{
    {HidNpadButton_A, kPadA},
    {HidNpadButton_B, kPadB},
    {HidNpadButton_X, kPadX},
    {HidNpadButton_Y, kPadY},
}};

// By position (input_xbox_layout), as on an Xbox pad: the bottom one is A.
// On Switch pads that button is labelled B.
constexpr std::array<ButtonMapping, 4> kFaceByPosition = {{
    {HidNpadButton_B, kPadA},
    {HidNpadButton_A, kPadB},
    {HidNpadButton_Y, kPadX},
    {HidNpadButton_X, kPadY},
}};

// The other buttons are the same with both layouts.
constexpr std::array<ButtonMapping, 10> kButtonMappings = {{
    {HidNpadButton_Up, kPadDPadUp},
    {HidNpadButton_Down, kPadDPadDown},
    {HidNpadButton_Left, kPadDPadLeft},
    {HidNpadButton_Right, kPadDPadRight},
    {HidNpadButton_Plus, kPadStart},
    {HidNpadButton_Minus, kPadBack},
    {HidNpadButton_L, kPadLeftShoulder},
    {HidNpadButton_R, kPadRightShoulder},
    {HidNpadButton_StickL, kPadLeftThumb},
    {HidNpadButton_StickR, kPadRightThumb},
}};

i16 ClampAxis(s32 value) {
  return static_cast<i16>(std::clamp<s32>(value, INT16_MIN, INT16_MAX));
}

class SwitchInputDriver final : public IInputDriver, public SettingOwner {
 public:
  REX_SETTING(bool, xbox_layout, false,
              "Face buttons by position, as on an Xbox pad (the bottom button, B, acts as A). "
              "When off they go by letter: A accepts and B goes back");

  SwitchInputDriver() : SettingOwner("hid.switch") {}
  ~SwitchInputDriver() override { Shutdown(); }

  std::string_view GetName() const override { return "switch"; }

  Result<void> Initialize(IDriverContext& context) override {
    REX_TRY_VOID(context.GetSettingsRegistry().Register(*this));
    context_ = &context;
    // Without this the first padUpdate can abort with 2345-0008.
    if (const ::Result rc = hidInitialize(); R_FAILED(rc)) {
      return Err(ErrorCategory::kPlatform, std::format("hidInitialize failed: 0x{:08X}", rc));
    }
    padConfigureInput(kSlotCount, HidNpadStyleSet_NpadStandard);
    static constexpr std::array<HidNpadIdType, kSlotCount> kNpadIDs = {
        HidNpadIdType_No1, HidNpadIdType_No2, HidNpadIdType_No3, HidNpadIdType_No4};
    for (size_t i = 0; i < kSlotCount; ++i) {
      slots_[i].npad_id = kNpadIDs[i];
      if (i == 0) {
        padInitialize(&slots_[i].pad, HidNpadIdType_No1, HidNpadIdType_Handheld);
      } else {
        padInitialize(&slots_[i].pad, kNpadIDs[i]);
      }
    }
    hidPermitVibration(true);
    initialized_ = true;
    return Ok();
  }

  void Shutdown() override {
    std::lock_guard lock(mutex_);
    if (initialized_) {
      // A pad left vibrating goes on after the process ends.
      for (Slot& slot : slots_) {
        if (slot.vibration_count) {
          std::array<HidVibrationValue, 2> stop{};
          for (HidVibrationValue& value : stop) {
            value.freq_low = 160.0f;
            value.freq_high = 320.0f;
          }
          hidSendVibrationValues(slot.vibration_handles.data(), stop.data(), slot.vibration_count);
        }
      }
      hidExit();
      initialized_ = false;
    }
    if (context_) {
      context_->GetSettingsRegistry().Unregister(*this);
      context_ = nullptr;
    }
  }

  u64 GetDeviceRevision() const override {
    std::lock_guard lock(mutex_);
    PollAll();
    return revision_;
  }

  void EnumerateDevices(std::vector<PadDevice>& out) override {
    std::lock_guard lock(mutex_);
    PollAll();
    for (size_t i = 0; i < kSlotCount; ++i) {
      const Slot& slot = slots_[i];
      if (!slot.connected) {
        continue;
      }
      PadDevice device;
      device.id = slot.id;
      const ::u32 style = padGetStyleSet(&slot.pad);
      if (i == 0 && slot.pad.active_handheld) {
        device.name = "Nintendo Switch (handheld)";
      } else if (style & HidNpadStyleTag_NpadFullKey) {
        device.name = "Pro Controller";
      } else if (style & HidNpadStyleTag_NpadJoyDual) {
        device.name = "Joy-Con (L/R)";
      } else if (style & HidNpadStyleTag_NpadJoyLeft) {
        device.name = "Joy-Con (L)";
      } else if (style & HidNpadStyleTag_NpadJoyRight) {
        device.name = "Joy-Con (R)";
      } else {
        device.name = "Nintendo Switch controller";
      }
      device.identity.serial = std::format("switch-npad-{}", i + 1);
      out.push_back(std::move(device));
    }
  }

  Result<PadState> GetDeviceState(PadDeviceID id) override {
    std::lock_guard lock(mutex_);
    Slot* slot = Find(id);
    if (!slot) {
      return Err<PadState>(ErrorCategory::kNotFound, "the pad is not connected");
    }
    const ::u64 held = padGetButtons(&slot->pad);
    PadState state;
    const auto& face = xbox_layout.Get() ? kFaceByPosition : kFaceByLetter;
    for (const ButtonMapping& mapping : face) {
      state.buttons |= (held & mapping.npad) ? mapping.pad : 0;
    }
    for (const ButtonMapping& mapping : kButtonMappings) {
      state.buttons |= (held & mapping.npad) ? mapping.pad : 0;
    }
    // ZL and ZR are digital.
    state.left_trigger = (held & HidNpadButton_ZL) ? 0xFF : 0;
    state.right_trigger = (held & HidNpadButton_ZR) ? 0xFF : 0;
    const HidAnalogStickState left = padGetStickPos(&slot->pad, 0);
    const HidAnalogStickState right = padGetStickPos(&slot->pad, 1);
    state.thumb_lx = ClampAxis(left.x);
    state.thumb_ly = ClampAxis(left.y);
    state.thumb_rx = ClampAxis(right.x);
    state.thumb_ry = ClampAxis(right.y);
    return state;
  }

  Result<PadCapabilities> GetDeviceCapabilities(PadDeviceID id) override {
    std::lock_guard lock(mutex_);
    const Slot* slot = Find(id);
    if (!slot) {
      return Err<PadCapabilities>(ErrorCategory::kNotFound, "the pad is not connected");
    }
    constexpr u16 kWireless = 0x0002;
    PadCapabilities capabilities;
    const bool handheld = slot->npad_id == HidNpadIdType_No1 && slot->pad.active_handheld;
    capabilities.flags = handheld ? 0 : kWireless;
    capabilities.supported.buttons = 0xF3FF;
    capabilities.supported.left_trigger = 0xFF;
    capabilities.supported.right_trigger = 0xFF;
    capabilities.supported.thumb_lx = -1;
    capabilities.supported.thumb_ly = -1;
    capabilities.supported.thumb_rx = -1;
    capabilities.supported.thumb_ry = -1;
    capabilities.motors = {0xFFFF, 0xFFFF};
    return capabilities;
  }

  Result<void> SetDeviceVibration(PadDeviceID id, const PadVibration& vibration) override {
    std::lock_guard lock(mutex_);
    Slot* slot = Find(id);
    if (!slot) {
      return Err(ErrorCategory::kNotFound, "the pad is not connected");
    }
    HidNpadIdType npad_id = slot->npad_id;
    uint32_t style = 0;
    int count = 0;
    if (slot->npad_id == HidNpadIdType_No1 && slot->pad.active_handheld) {
      npad_id = HidNpadIdType_Handheld;
      style = HidNpadStyleTag_NpadHandheld;
      count = 2;
    } else {
      const uint32_t attached = hidGetNpadStyleSet(npad_id);
      if (attached & HidNpadStyleTag_NpadFullKey) {
        style = HidNpadStyleTag_NpadFullKey;
        count = 2;
      } else if (attached & HidNpadStyleTag_NpadJoyDual) {
        style = HidNpadStyleTag_NpadJoyDual;
        count = 2;
      } else if (attached & HidNpadStyleTag_NpadJoyLeft) {
        style = HidNpadStyleTag_NpadJoyLeft;
        count = 1;
      } else if (attached & HidNpadStyleTag_NpadJoyRight) {
        style = HidNpadStyleTag_NpadJoyRight;
        count = 1;
      } else {
        // Nothing that can rumble.
        return Ok();
      }
    }

    if (!slot->vibration_count || slot->vibration_npad_id != npad_id ||
        slot->vibration_style != style) {
      ::Result rc = hidInitializeVibrationDevices(slot->vibration_handles.data(), count, npad_id,
                                                  static_cast<HidNpadStyleTag>(style));
      if (R_FAILED(rc)) {
        slot->vibration_count = 0;
        return Err(ErrorCategory::kPlatform, "the pad refused the vibration");
      }
      slot->vibration_npad_id = npad_id;
      slot->vibration_style = style;
      slot->vibration_count = count;
      slot->vibration_sent = false;  // new or reassigned controller: it needs the state sent
    }

    // The pad already has these values. A title sets them every frame and each send is an IPC call.
    const uint16_t left = vibration.left_motor;
    const uint16_t right = vibration.right_motor;
    if (slot->vibration_sent && slot->vibration_left == left && slot->vibration_right == right) {
      return Ok();
    }

    // XInput's left motor is the heavy low-frequency one, the right motor the
    // light high-frequency one.
    HidVibrationValue value{};
    value.amp_low = float(vibration.left_motor) / 65535.0f;
    value.freq_low = 160.0f;
    value.amp_high = float(vibration.right_motor) / 65535.0f;
    value.freq_high = 320.0f;
    std::array<HidVibrationValue, 2> values = {value, value};
    if (R_FAILED(hidSendVibrationValues(slot->vibration_handles.data(), values.data(),
                                        slot->vibration_count))) {
      slot->vibration_sent = false;  // retried on the next call
      return Err(ErrorCategory::kPlatform, "the pad refused the vibration");
    }
    slot->vibration_sent = true;
    slot->vibration_left = left;
    slot->vibration_right = right;
    return Ok();
  }

 private:
  struct Slot {
    HidNpadIdType npad_id = HidNpadIdType_No1;
    ::PadState pad{};
    bool connected = false;
    PadDeviceID id = kInvalidPadDeviceID;

    /** The vibration devices are set up for one layout, again when the layout changes. */
    HidNpadIdType vibration_npad_id = HidNpadIdType_No1;
    uint32_t vibration_style = 0;
    int vibration_count = 0;
    std::array<HidVibrationDeviceHandle, 2> vibration_handles{};
    bool vibration_sent = false;
    uint16_t vibration_left = 0;
    uint16_t vibration_right = 0;
  };

  void Poll(size_t index) const {
    Slot& slot = slots_[index];
    padUpdate(&slot.pad);
    const bool connected = padIsConnected(&slot.pad);
    if (connected == slot.connected) {
      return;
    }
    slot.connected = connected;
    slot.vibration_count = 0;
    ++revision_;
    // The low byte is the slot. The counter gives a pad that comes back an id of its own.
    slot.id = connected ? PadDeviceID{(++connections_ << 8) | index} : kInvalidPadDeviceID;
  }

  void PollAll() const {
    for (size_t i = 0; initialized_ && i < kSlotCount; ++i) {
      Poll(i);
    }
  }

  Slot* Find(PadDeviceID id) {
    const size_t index = id.value & 0xFF;
    if (!initialized_ || id == kInvalidPadDeviceID || index >= kSlotCount) {
      return nullptr;
    }
    Poll(index);
    return slots_[index].connected && slots_[index].id == id ? &slots_[index] : nullptr;
  }

  IDriverContext* context_ = nullptr;
  bool initialized_ = false;
  mutable std::mutex mutex_;
  mutable std::array<Slot, kSlotCount> slots_{};
  mutable u64 connections_ = 0;
  mutable u64 revision_ = 0;
};

std::unique_ptr<IDriver> CreateDriver() {
  return std::make_unique<SwitchInputDriver>();
}

constexpr std::array<DriverRegistration, 1> kDrivers = {
    DriverRegistration{DriverType::kInput, "switch", {}, &CreateDriver}};

}  // namespace

class SwitchInputProvider final : public Module, public IDriverModule {
 public:
  REX_MODULE_NAME("rexhid-switch")
  REX_SERVES(::rex::IDriverModule)

  [[nodiscard]] Result<void> Connect(IInterfaceFactory&) override {
    rex::memory::SetTagName(rex::hid::kHID, "HID");
    return Ok();
  }
  std::span<const DriverRegistration> GetDrivers() const override { return kDrivers; }
};

}  // namespace rex::hid::nx

REX_DECLARE_MODULE(rex::hid::nx::SwitchInputProvider)
