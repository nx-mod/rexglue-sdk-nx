/**
 * @file        apu/switch/switch_audio_driver.cpp
 * @brief       Audio output for the Nintendo Switch through libnx audout
 *
 * audout plays one 48 kHz stereo stream of s16 per process. AudioSystem mixes the streams of the
 * title, and every period it mixes lets the title render its next frame. So the periods are asked
 * for one at a time, 187.5 times a second, and not in bursts when a device buffer comes back:
 * bursts left the mixing voice of the title without data and it crackled.
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>

#include <switch.h>

#include <rex/apu/audio_driver.h>
#include <rex/driver_context.h>
#include <rex/driver_module.h>
#include <rex/driver_registration.h>
#include <rex/logging/log_category.h>
#include <rex/memory/host.h>

namespace rex::apu::nx {
namespace {

constexpr u32 kChannels = 2;
constexpr u32 kPeriodSamples = kAudioChannelSamples * kChannels;
constexpr u32 kPeriodsPerBuffer = 4; /**< 21.3 ms, safe on the shared cores. */
constexpr u32 kBufferCount = 3;
constexpr u32 kBufferSamples = kPeriodsPerBuffer * kPeriodSamples;
constexpr u32 kBufferBytes = kBufferSamples * sizeof(s16);
constexpr u32 kBufferAllocBytes = (kBufferBytes + 0xFFF) & ~0xFFFu; /**< audout wants pages. */
constexpr u32 kQueuePeriods = 8;

/** Above the title's threads (0x3B), so that the device never runs dry. */
constexpr int kThreadPriority = 0x2B;
constexpr size_t kThreadStack = 0x10000;
/** Bounds every wait, so that the thread sees the stop. */
constexpr ::u64 kWaitTimeoutNs = 100'000'000;
constexpr ::u64 kPeriodNs = 1'000'000'000ull * kAudioChannelSamples / kAudioSampleRate;

class SwitchAudioDriver final : public IAudioDriver {
 public:
  ~SwitchAudioDriver() override { CloseDevice(); }

  std::string_view GetName() const override { return "switch"; }
  Result<void> Initialize(IDriverContext&) override { return Ok(); }
  void Shutdown() override { CloseDevice(); }
  bool IsDeviceLost() const override { return false; }

  Result<u32> OpenDevice(u32, AudioFill fill) override {
    CloseDevice();
    fill_ = std::move(fill);
    if (const ::Result rc = audoutInitialize(); R_FAILED(rc)) {
      return Failed("audoutInitialize", rc);
    }
    initialized_ = true;
    if (audoutGetSampleRate() != kAudioSampleRate || audoutGetChannelCount() != kChannels ||
        audoutGetPcmFormat() != PcmFormat_Int16) {
      return Failed("audout format", 0);
    }
    for (u32 i = 0; i < kBufferCount; ++i) {
      samples_[i] = static_cast<s16*>(std::aligned_alloc(0x1000, kBufferAllocBytes));
      if (!samples_[i]) {
        return Failed("audio buffer", 0);
      }
      std::memset(samples_[i], 0, kBufferAllocBytes);
      buffers_[i] = {};
      buffers_[i].buffer = samples_[i];
      buffers_[i].buffer_size = kBufferAllocBytes;
      buffers_[i].data_size = kBufferBytes;
    }
    if (const ::Result rc = audoutStartAudioOut(); R_FAILED(rc)) {
      return Failed("audoutStartAudioOut", rc);
    }
    started_ = true;
    queued_ = 0;
    read_ = 0;
    running_ = true;
    ::Result rc = threadCreate(
        &thread_, [](void* self) { static_cast<SwitchAudioDriver*>(self)->Run(); }, this, nullptr,
        kThreadStack, kThreadPriority, -2);
    if (R_FAILED(rc)) {
      return Failed("threadCreate", rc);
    }
    thread_created_ = true;
    if (rc = threadStart(&thread_); R_FAILED(rc)) {
      threadClose(&thread_);
      thread_created_ = false;
      return Failed("threadStart", rc);
    }
    REXAPU_INFO("audout open, {} buffers of {} samples", kBufferCount, kBufferSamples / kChannels);
    return kChannels;
  }

  void CloseDevice() override {
    running_ = false;
    if (thread_created_) {
      threadWaitForExit(&thread_);
      threadClose(&thread_);
      thread_created_ = false;
    }
    if (started_) {
      audoutStopAudioOut();
      started_ = false;
    }
    if (initialized_) {
      audoutExit();
      initialized_ = false;
    }
    for (s16*& samples : samples_) {
      std::free(samples);
      samples = nullptr;
    }
    fill_ = nullptr;
  }

 private:
  Result<u32> Failed(std::string_view step, ::Result rc) {
    CloseDevice();
    return Err<u32>(ErrorCategory::kPlatform, std::format("{} failed: 0x{:08X}", step, rc));
  }

  /** Mixes one period into the queue. */
  void PullPeriod() {
    const u32 slot = (read_ + queued_) % kQueuePeriods;
    fill_(std::span<f32>(queue_[slot]), kChannels);
    ++queued_;
  }

  void Append(u32 index) {
    s16* out = samples_[index];
    // The periods short of a whole buffer are asked for at once, all together, and each time from now on: the title would
    // have to be that far ahead. They are paid back a little at a time (Run).
    owed_ = queued_ < kPeriodsPerBuffer ? kPeriodsPerBuffer - queued_ : 0;
    for (u32 period = 0; period < kPeriodsPerBuffer; ++period) {
      if (queued_ == 0) {
        PullPeriod();
      }
      for (const f32 sample : queue_[read_]) {
        const f32 value = std::isfinite(sample) ? std::clamp(sample, -1.0f, 1.0f) : 0.0f;
        *out++ = static_cast<s16>(std::lrint(value * 32767.0f));
      }
      read_ = (read_ + 1) % kQueuePeriods;
      --queued_;
    }
    buffers_[index].data_size = kBufferBytes;
    buffers_[index].data_offset = 0;
    if (const ::Result rc = audoutAppendAudioOutBuffer(&buffers_[index]); R_FAILED(rc)) {
      REXAPU_ERROR("audoutAppendAudioOutBuffer failed: 0x{:08X}", rc);
    }
  }

  void Run() {
    for (u32 i = 0; i < kBufferCount; ++i) {
      Append(i);
    }
    const ::u64 interval = armNsToTicks(kPeriodNs);
    ::u64 deadline = armGetSystemTick() + interval;
    while (running_.load(std::memory_order_relaxed)) {
      const ::u64 now = armGetSystemTick();
      if (now >= deadline) {
        if (queued_ < kQueuePeriods) {
          PullPeriod();
        }
        deadline += owed_ ? interval - interval / 8 : interval;
        if (now >= deadline) {
          deadline = now + interval;  // More than a period late: no burst to catch up.
        }
        continue;
      }
      AudioOutBuffer* released = nullptr;
      ::u32 count = 0;
      ::Result rc = audoutWaitPlayFinish(&released, &count,
                                         std::min(armTicksToNs(deadline - now), kWaitTimeoutNs));
      // libnx returns one buffer per call.
      while (R_SUCCEEDED(rc) && released && count) {
        const ptrdiff_t index = released - buffers_.data();
        if (index >= 0 && index < static_cast<ptrdiff_t>(kBufferCount)) {
          Append(static_cast<u32>(index));
        }
        released = nullptr;
        count = 0;
        rc = audoutGetReleasedAudioOutBuffer(&released, &count);
      }
    }
  }

  AudioFill fill_;
  ::Thread thread_{};
  bool thread_created_ = false;
  bool initialized_ = false;
  bool started_ = false;
  std::atomic<bool> running_{false};
  std::array<AudioOutBuffer, kBufferCount> buffers_{};
  std::array<s16*, kBufferCount> samples_{};
  /** Mixed periods waiting for a device buffer. Only the output thread uses them. */
  std::array<std::array<f32, kPeriodSamples>, kQueuePeriods> queue_{};
  u32 read_ = 0;
  u32 queued_ = 0;
  u32 owed_ = 0; /**< Periods the last buffer had to ask for at once. */
};

std::unique_ptr<IDriver> CreateDriver() {
  return std::make_unique<SwitchAudioDriver>();
}

constexpr std::array<DriverRegistration, 1> kDrivers = {
    DriverRegistration{DriverType::kAudio, "switch", {}, &CreateDriver}};

}  // namespace

class SwitchAudioProvider final : public Module, public IDriverModule {
 public:
  REX_MODULE_NAME("rexapu-switch")
  REX_SERVES(::rex::IDriverModule)

  [[nodiscard]] Result<void> Connect(IInterfaceFactory&) override {
    rex::memory::SetTagName(rex::apu::kAPU, "APU");
    return Ok();
  }
  std::span<const DriverRegistration> GetDrivers() const override { return kDrivers; }
};

}  // namespace rex::apu::nx

REX_DECLARE_MODULE(rex::apu::nx::SwitchAudioProvider)
