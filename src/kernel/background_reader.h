/**
 * @file        kernel/background_reader.h
 * @brief       Serves the asynchronous file reads of a title on a thread of its own
 */

#pragma once

#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

#include <rex/kernel/object/event_object.h>
#include <rex/kernel/object/file_object.h>
#include <rex/kernel/object/object_pin.h>
#include <rex/types.h>

namespace rex::kernel {

class TitleRuntime;

/**
 * A title that opens a file for asynchronous IO goes on working while the console reads. Reading on
 * the calling thread instead stops the game for as long as the SD card takes.
 */
class BackgroundReader {
 public:
  struct Request {
    Pinned<FileObject> file;
    Pinned<EventObject> event; /**< Signaled when the read ends, may be empty. */
    u32 io_status_block = 0;
    u32 buffer = 0;
    u32 length = 0;
    u64 offset = 0;
    u32 apc_context = 0;
  };

  explicit BackgroundReader(TitleRuntime& runtime);

  /** Finishes the read in progress and drops the ones still waiting. */
  ~BackgroundReader();

  BackgroundReader(const BackgroundReader&) = delete;
  BackgroundReader& operator=(const BackgroundReader&) = delete;

  /** Queues a read. Reads are served in the order they are queued. */
  void Queue(Request request);

 private:
  void Run(const std::stop_token& stop);
  void Serve(Request& request);

  TitleRuntime& runtime_;
  std::mutex mutex_; /**< Guards queue_. */
  std::condition_variable_any wake_;
  std::deque<Request> queue_;
  std::jthread thread_; /**< Last, so that it stops before the members it uses go away. */
};

}  // namespace rex::kernel
