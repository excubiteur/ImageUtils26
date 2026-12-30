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

export module IppUtils26:PlaneScratch;

import std;
export import ImageUtils26;

export namespace ImageUtils26 {

template <>
struct PlaneScratch<HostMemory> {
  static std::expected<std::unique_ptr<std::byte[]>, std::string> allocate(
      std::size_t bytes, void*) {
    return std::make_unique_for_overwrite<std::byte[]>(bytes);
  }

  // width is in pairs; steps are in bytes
  template <typename T>
  static std::expected<void, std::string> split(const T* pairs, int pairStep,
                                                T* first, T* second, int step,
                                                int width, int height, void*) {
    for (int y = 0; y < height; ++y) {
      const T* in = row(pairs, y, pairStep);
      T* a = row(first, y, step);
      T* b = row(second, y, step);
      for (int x = 0; x < width; ++x) {
        a[x] = in[2 * x];
        b[x] = in[2 * x + 1];
      }
    }
    return {};
  }

  template <typename T>
  static std::expected<void, std::string> merge(const T* first, const T* second,
                                                int step, T* pairs,
                                                int pairStep, int width,
                                                int height, void*) {
    for (int y = 0; y < height; ++y) {
      const T* a = row(first, y, step);
      const T* b = row(second, y, step);
      T* out = row(pairs, y, pairStep);
      for (int x = 0; x < width; ++x) {
        out[2 * x] = a[x];
        out[2 * x + 1] = b[x];
      }
    }
    return {};
  }

 private:
  template <typename T>
  static T* row(T* base, int y, int step) {
    using Byte =
        std::conditional_t<std::is_const_v<T>, const std::byte, std::byte>;
    return reinterpret_cast<T*>(reinterpret_cast<Byte*>(base) +
                                std::ptrdiff_t{y} * step);
  }
};

}  // namespace ImageUtils26
