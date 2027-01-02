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

module;

#include <cuda_runtime.h>

export module NvUtils26:PlaneScratch;

import std;
export import ImageUtils26;
import :Error;

export namespace ImageUtils26 {

template <>
struct PlaneScratch<DeviceMemory> {
  // The free is ordered on the stream, after the work queued there, so nothing
  // waits. Devices without stream ordered allocation wait for the stream first.
  struct Free {
    void* stream{};
    bool streamOrdered{};
    void operator()(std::byte* memory) const {
      const auto queue = static_cast<cudaStream_t>(stream);
      if (streamOrdered) {
        cudaFreeAsync(memory, queue);
      } else {
        cudaStreamSynchronize(queue);
        cudaFree(memory);
      }
    }
  };

  static std::expected<std::unique_ptr<std::byte, Free>, std::string> allocate(
      std::size_t bytes, void* stream) {
    void* memory{};
    cudaError_t error = cudaMallocAsync(&memory, bytes,
                                        static_cast<cudaStream_t>(stream));
    const bool streamOrdered = error != cudaErrorNotSupported;
    if (!streamOrdered) {
      cudaGetLastError();  // clears the failure handled here
      error = cudaMalloc(&memory, bytes);
    }
    if (auto ok = NvUtils26::checkResult(error); !ok)
      return std::unexpected{ok.error()};
    return std::unique_ptr<std::byte, Free>{static_cast<std::byte*>(memory),
                                            Free{stream, streamOrdered}};
  }

  // Each row is gathered with 2-D copies whose "rows" are single samples, so
  // this costs two calls per row and needs no kernel
  template <typename T>
  static std::expected<void, std::string> split(const T* pairs, int pairStep,
                                                T* first, T* second, int step,
                                                int width, int height,
                                                void* stream) {
    for (int y = 0; y < height; ++y) {
      const auto* in = reinterpret_cast<const std::byte*>(pairs) +
                       std::ptrdiff_t{y} * pairStep;
      for (int i = 0; i < 2; ++i) {
        auto* out = reinterpret_cast<std::byte*>(i ? second : first) +
                    std::ptrdiff_t{y} * step;
        if (auto ok = copy(out, sizeof(T), in + i * sizeof(T), 2 * sizeof(T),
                           sizeof(T), width, stream);
            !ok)
          return ok;
      }
    }
    return {};
  }

  template <typename T>
  static std::expected<void, std::string> merge(const T* first, const T* second,
                                                int step, T* pairs,
                                                int pairStep, int width,
                                                int height, void* stream) {
    for (int y = 0; y < height; ++y) {
      auto* out = reinterpret_cast<std::byte*>(pairs) +
                  std::ptrdiff_t{y} * pairStep;
      for (int i = 0; i < 2; ++i) {
        const auto* in =
            reinterpret_cast<const std::byte*>(i ? second : first) +
            std::ptrdiff_t{y} * step;
        if (auto ok = copy(out + i * sizeof(T), 2 * sizeof(T), in, sizeof(T),
                           sizeof(T), width, stream);
            !ok)
          return ok;
      }
    }
    return {};
  }

 private:
  static std::expected<void, std::string> copy(void* out, std::size_t outPitch,
                                               const void* in,
                                               std::size_t inPitch,
                                               std::size_t width,
                                               std::size_t height,
                                               void* stream) {
    return NvUtils26::checkResult(cudaMemcpy2DAsync(
        out, outPitch, in, inPitch, width, height, cudaMemcpyDeviceToDevice,
        static_cast<cudaStream_t>(stream)));
  }
};

}  // namespace ImageUtils26
