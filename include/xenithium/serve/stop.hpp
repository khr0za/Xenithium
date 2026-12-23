// Changed by khr0za.
// Xenithium · the bounded wait of a clean stop: the server waits for the cards' queues to become idle before it frees
// the model's memory, but not for ever (a hung card must not hold a stopping server). The error exit has the same wait.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace xenithium::serve {

enum class StopWait { idle, late, failed };

// Runs `drain` on its own thread and waits at most `limit` for its return.
//   idle   it returned in time: nothing is left on a card, the caller may free.
//   failed it threw (*why = its message): work may be left on a card, the caller must not free.
//   late   it has not returned: the thread is left running (detached) and the caller must exit the process without
//          freeing what `drain` reads.
inline StopWait wait_idle(std::function<void()> drain, std::chrono::milliseconds limit, std::string *why = nullptr) {
  auto done = std::make_shared<std::promise<void>>();
  std::future<void> f = done->get_future();
  std::thread waiter([done, drain = std::move(drain)] {
    try {
      drain();
      done->set_value();
    } catch (...) {
      done->set_exception(std::current_exception());
    }
  });
  if (f.wait_for(limit) != std::future_status::ready) {
    waiter.detach();
    return StopWait::late;
  }
  waiter.join();
  try {
    f.get();
  } catch (const std::exception &e) {
    if (why) *why = e.what();
    return StopWait::failed;
  } catch (...) {
    if (why) *why = "unknown exception";
    return StopWait::failed;
  }
  return StopWait::idle;
}

struct ErrorExit {
  std::mutex mu;
  std::function<void()> drain;
  std::chrono::milliseconds limit{0};
};
inline ErrorExit &error_exit() {
  static ErrorExit *const e = new ErrorExit;  // never destroyed: an exception can escape while the process ends
  return *e;
}

// What the error exit waits for, from the moment a model is loaded until it is freed ({} = nothing).
inline void set_error_drain(std::function<void()> drain, std::chrono::milliseconds limit = std::chrono::seconds(5)) {
  ErrorExit &e = error_exit();
  const std::lock_guard<std::mutex> lk(e.mu);
  e.drain = std::move(drain);
  e.limit = limit;
}

// An exception that no code catches ends the process with its message and exit status 1, without an abort's core dump and
// without unwinding (that hung in the destructors of half-built devices and threads). Before that the cards get the time
// to end their work: an exit with a copy in flight makes the kernel log a page fault and reset the card's copy engine.
inline void install_error_exit() {
  std::set_terminate([] {
    static std::atomic_flag ending = ATOMIC_FLAG_INIT;
    if (ending.test_and_set())  // another thread's exception: the first one ends the process
      for (;;) std::this_thread::sleep_for(std::chrono::hours(1));
    if (const std::exception_ptr x = std::current_exception()) {
      try {
        std::rethrow_exception(x);
      } catch (const std::exception &e) {
        std::fprintf(stderr, "server: %s\n", e.what());
      } catch (...) {
        std::fprintf(stderr, "server: unknown exception\n");
      }
    }
    try {
      ErrorExit &e = error_exit();
      std::unique_lock<std::mutex> lk(e.mu);
      const std::function<void()> drain = e.drain;
      const std::chrono::milliseconds limit = e.limit;
      lk.unlock();
      std::string why;
      if (drain && wait_idle(drain, limit, &why) != StopWait::idle)
        std::fprintf(stderr, "server: the cards are not idle%s%s: exiting now (the kernel can log a GPU fault)\n", why.empty() ? "" : ": ", why.c_str());
    } catch (...) {  // no thread for the wait
    }
    std::_Exit(1);
  });
}

}  // namespace xenithium::serve
