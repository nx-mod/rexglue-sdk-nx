/**
 * @file        base/switch/platform_switch.cpp
 * @brief       Horizon versions of the small platform services: clock, process, files, locale, crash reports
 *
 * A Switch program is one process with no shell, no signals, no other instance of itself and no
 * dynamic libraries. Several services therefore have a fixed answer here.
 *
 * switch.h is not included: its Thread, Mutex and Event collide with rex::platform.
 */

#include <rex/platform.h>

#if REX_PLATFORM_SWITCH

#include <atomic>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <format>
#include <string>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#include <switch/types.h>
#include <switch/arm/counter.h>

#include <rex/chrono.h>
#include <rex/platform/file.h>
#include <rex/platform/locale.h>
#include <rex/platform/process.h>

#include "base/crash_report.h"
#include "base/logger.h"
#include "base/message_box.h"
#include "base/platform/host_file_sync.h"

// libnx keeps the arguments of hbloader here. Its headers do not declare them.
extern "C" int __system_argc;
extern "C" char** __system_argv;

namespace rex {

// The system counter, not CLOCK_MONOTONIC: libnx reports a resolution of 52 ns for a clock that
// counts nanoseconds, and the frequency computed from it would run guest time 52 times slower.
::rex::u64 Clock::GetHostTickFrequency() noexcept {
  return armGetSystemTickFreq();
}

::rex::u64 Clock::GetHostTickCount() noexcept {
  return armGetSystemTick();
}

::rex::u64 Clock::QueryHostSystemTime() noexcept {
  constexpr ::rex::u64 kSeconds1601To1970 = (::rex::u64{369} * 365 + 89) * 86400;
  timeval now{};
  gettimeofday(&now, nullptr);
  return (static_cast<::rex::u64>(now.tv_sec) + kSeconds1601To1970) * 10000000ull +
         static_cast<::rex::u64>(now.tv_usec) * 10;
}

::rex::u64 Clock::QueryHostUptimeMillis() {
  return armTicksToNs(armGetSystemTick()) / 1000000;
}

namespace detail {

void ShowNativeMessageBox(MessageType type, std::string_view message) {
  const char* level = type == MessageType::kError     ? "ERROR"
                      : type == MessageType::kWarning ? "WARNING"
                                                      : "INFO";
  std::fprintf(stderr, "[%s] %.*s\n", level, static_cast<int>(message.size()), message.data());
  std::fflush(stderr);
}

}  // namespace detail

namespace log {

std::tm ToLocalTime(std::time_t time) {
  std::tm local{};
  localtime_r(&time, &local);
  return local;
}

int OpenCrashFile(const std::filesystem::path& path) {
  return open(path.c_str(), O_WRONLY | O_APPEND);
}

void CloseCrashFile(int fd) {
  if (fd >= 0) {
    close(fd);
  }
}

}  // namespace log

namespace platform {

bool IsDebuggerAttached() {
  return false;
}

void Break() {
  __builtin_trap();
}

// Horizon runs one copy of the program.
struct detail::LockHandle {};

Result<InstanceLock> InstanceLock::Acquire(std::string_view) {
  return InstanceLock(std::make_unique<detail::LockHandle>());
}

InstanceLock::InstanceLock(std::unique_ptr<detail::LockHandle> handle)
    : handle_(std::move(handle)) {}
InstanceLock::InstanceLock(InstanceLock&&) noexcept = default;
InstanceLock& InstanceLock::operator=(InstanceLock&&) noexcept = default;
InstanceLock::~InstanceLock() = default;

Result<void> Relaunch(std::span<const std::string>) {
  return Err<void>(ErrorCategory::kPlatform, "a program cannot restart itself on the Switch");
}

Result<void> Relaunch(const std::filesystem::path&, std::span<const std::string>,
                      const std::filesystem::path&) {
  return Err<void>(ErrorCategory::kPlatform, "a program cannot start another one on the Switch");
}

bool CanRelaunch() {
  return false;
}

Result<OpenFileLimit> RaiseOpenFileLimit() {
  return OpenFileLimit{};
}

std::string DescribeResourceUse() {
  return {};
}

std::vector<HostLocale> GetPreferredLocales() {
  // The game's language is a setting. Reading the console's needs the set service.
  return {};
}

/**
 * The path of the NRO, which hbloader passes as argv[0], without its "sdmc:". libstdc++ does not
 * know the devices of newlib: to it "sdmc:/switch/x" is relative, absolute() puts the current
 * folder in front and exists() throws. "/switch/x" has a root, and newlib resolves it on the SD
 * card, its default device.
 */
std::filesystem::path GetExecutablePath() {
  if (__system_argc <= 0 || !__system_argv || !__system_argv[0] || !__system_argv[0][0]) {
    return {};
  }
  const std::string path = __system_argv[0];
  constexpr std::string_view kSdmc = "sdmc:/";
  if (path.starts_with(kSdmc)) {
    const std::string rooted = path.substr(kSdmc.size() - 1);
    struct stat st{};
    if (stat(rooted.c_str(), &st) == 0) {
      return rooted;
    }
  }
  return path;
}

std::filesystem::path GetLibraryFolder() {
  return GetExecutableFolder();
}

// Horizon has no home folder. The data goes next to the NRO.
std::filesystem::path GetUserFolder() {
  const std::filesystem::path folder = GetExecutableFolder();
  return folder.empty() ? std::filesystem::path("/switch") : folder;
}

std::filesystem::path GetUserConfigFolder(std::string_view) {
  return GetUserFolder();
}

bool IsPackagedApp() {
  return false;
}

bool IsDirectoryWritable(const std::filesystem::path& dir) {
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) {
    return false;
  }
  static std::atomic<::rex::u32> counter{0};
  const std::filesystem::path probe =
      dir / std::format(".rex_write_check_{}", counter.fetch_add(1));
  const int fd = ::open(probe.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
  if (fd < 0) {
    return false;
  }
  ::close(fd);
  ::unlink(probe.c_str());
  return true;
}

namespace detail {

bool FlushHostFile(const std::filesystem::path& path) {
  const int fd = ::open(path.c_str(), O_WRONLY);
  if (fd < 0) {
    return false;
  }
  const bool flushed = ::fsync(fd) == 0;
  ::close(fd);
  return flushed;
}

std::error_code ReplaceHostFile(const std::filesystem::path& from, const std::filesystem::path& to,
                                bool) {
  // The SD card's rename does not replace an existing file.
  std::error_code ec;
  std::filesystem::remove(to, ec);
  std::filesystem::rename(from, to, ec);
  return ec;
}

::rex::u32 GetHostProcessId() {
  return 1;
}

// ---- Crash reports: exception_handler_switch.cpp catches the fault and writes the report. ----

bool IsReadable(::rex::u64, ::rex::u64) {
  // Nothing can probe an address without faulting, and a second fault inside the handler kills
  // the process before the report is on the card.
  return false;
}

void WriteRaw(std::string_view text) {
  const int log_fd = log::GetLoggerInstance().GetCrashFD();
  for (const int fd : {STDERR_FILENO, log_fd}) {
    if (fd >= 0) {
      (void)!write(fd, text.data(), text.size());
      (void)!write(fd, "\n", 1);
    }
  }
}

std::string_view DescribeCode(::rex::u64, std::span<char>) {
  return {};
}

void LogBacktrace() {}

Result<void> InstallPlatform() {
  return Ok();
}

void UninstallPlatform() {}

}  // namespace detail

void PrepareThreadForCrash() {}

}  // namespace platform
}  // namespace rex

#endif  // REX_PLATFORM_SWITCH
