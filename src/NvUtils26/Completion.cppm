/*
 * Copyright © 2026 Frederick Koh
 *
 * This software is released into the public domain under The Unlicense.
 * You are free to use, modify, distribute, sublicense, and sell this software
 * for any purpose, commercial or non-commercial, without restriction.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
 *
 * See https://unlicense.org/ for the full license text.
 */

// What an event loop or coroutine library needs to wait for the GPU without
// holding a thread. Nothing here depends on one. See docs/boost-cobalt.md.

module;

#include <cuda_runtime.h>

export module NvUtils26:Completion;

import std;

// Not exported: invisible to importers.
namespace NvUtils26::CompletionPrivate {

template <typename Handler>
void complete(cudaStream_t, cudaError_t status, void* data) noexcept {
  const std::unique_ptr<Handler> handler{static_cast<Handler*>(data)};
  std::move (*handler)(status);
}

}  // namespace NvUtils26::CompletionPrivate

export namespace NvUtils26 {

// Calls handler exactly once, when everything queued on the stream so far has
// finished, including after a device error. Afterwards the work no longer
// touches its buffers.
//
// The handler normally runs on a CUDA driver thread: it must not call CUDA or
// throw, and should only hand the status to your own executor. If the callback
// cannot be registered, the stream is synchronised (this blocks) and the
// handler runs on the calling thread, before this function returns.
//
// cudaStreamAddCallback is slated for deprecation, but its replacement,
// cudaLaunchHostFunc, skips the function after a device error, which would
// leave the waiter suspended for ever.
template <std::invocable<cudaError_t> Handler>
  requires std::move_constructible<Handler>
void onStreamDone(cudaStream_t stream, Handler handler) {
  auto state = std::make_unique<Handler>(std::move(handler));
  const cudaError_t added = cudaStreamAddCallback(
      stream, CompletionPrivate::complete<Handler>, state.get(), 0);
  if (added == cudaSuccess) {
    state.release();  // the callback owns it now
    return;
  }
  cudaStreamSynchronize(stream);
  std::move (*state)(added);
}

// Synchronises the stream on destruction unless dismissed, so that an exception
// or a cancelled coroutine cannot release memory the GPU is still using.
// Declare it after the buffers it protects, and before queueing work.
class [[nodiscard]] StreamGuard {
 public:
  explicit StreamGuard(cudaStream_t stream) : m_stream(stream) {}
  StreamGuard(const StreamGuard&) = delete;
  StreamGuard& operator=(const StreamGuard&) = delete;
  ~StreamGuard() {
    if (m_armed) cudaStreamSynchronize(m_stream);
  }
  // Call once completion has been observed
  void dismiss() { m_armed = false; }

 private:
  cudaStream_t m_stream;
  bool m_armed{true};
};

}  // namespace NvUtils26
