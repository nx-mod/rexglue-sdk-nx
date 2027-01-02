/**
 * @file        kernel/background_reader.cpp
 * @brief       Serves the asynchronous file reads of a title on a thread of its own
 */

#include "kernel/background_reader.h"

#include <atomic>
#include <chrono>
#include <utility>

#include <rex/kernel/types/io.h>
#include <rex/kernel/types/status.h>
#include <rex/platform.h>
#include <rex/platform/thread.h>

#include "kernel/categories.h"
#include "kernel/title_state.h"

#if REX_PLATFORM_SWITCH
#include "base/switch/threading_switch.h"
#endif

namespace rex::kernel {

BackgroundReader::BackgroundReader(TitleRuntime& runtime) : runtime_(runtime) {
  thread_ = rex::platform::Spawn("File Reader", [this](const std::stop_token& stop) { Run(stop); });
}

BackgroundReader::~BackgroundReader() {
  thread_.request_stop();
  if (thread_.joinable()) {
    thread_.join();
  }
}

void BackgroundReader::Queue(Request request) {
  {
    std::lock_guard lock(mutex_);
    queue_.push_back(std::move(request));
  }
  wake_.notify_one();
}

void BackgroundReader::Run(const std::stop_token& stop) {
#if REX_PLATFORM_SWITCH
  // It sleeps in the SD card driver nearly all of the time. Above the game threads, so that one of them
  // spinning on a read never keeps that read from finishing.
  RexSwitchSetCurrentThreadPriority(REX_SWITCH_PRIO_PRESENT);
#endif
  u64 reads = 0, bytes = 0;
  std::chrono::steady_clock::duration busy{};
  auto report = std::chrono::steady_clock::now();
  while (true) {
    Request request;
    {
      std::unique_lock lock(mutex_);
      if (!wake_.wait(lock, stop, [this] { return !queue_.empty(); }) || stop.stop_requested()) {
        return;
      }
      request = std::move(queue_.front());
      queue_.pop_front();
    }
    const auto start = std::chrono::steady_clock::now();
    Serve(request);
    const auto end = std::chrono::steady_clock::now();
    busy += end - start;
    bytes += request.length;
    ++reads;
    if (end - report >= std::chrono::seconds(20)) {
      REXSYS_INFO("background file reads: {} ({} KB), {} ms off the game's threads", reads, bytes >> 10,
                   std::chrono::duration_cast<std::chrono::milliseconds>(busy).count());
      reads = bytes = 0;
      busy = {};
      report = end;
    }
  }
}

void BackgroundReader::Serve(Request& request) {
  u32 bytes_read = 0;
  // The completion ports and the file's own event wait until the status block holds the result.
  const X_STATUS result = request.file->Read(runtime_, request.buffer, request.length, request.offset,
                                             &bytes_read, request.apc_context, false);
  auto* block = StateOf(runtime_).GetAddressSpace()->TranslateVirtual<X_IO_STATUS_BLOCK*>(
      request.io_status_block);
  // The title polls the status: it must be the last thing to change.
  block->information = bytes_read;
  std::atomic_thread_fence(std::memory_order_release);
  block->status = result;
  std::atomic_thread_fence(std::memory_order_seq_cst);
  request.file->async_event->Set();
  if (request.event) {
    request.event->Set();
  }
  // Halo 3 binds its map files to a port: a thread that takes the notice finds the data and the status in place.
  request.file->NotifyReadCompleted(runtime_, request.apc_context, result, bytes_read);
}

}  // namespace rex::kernel
