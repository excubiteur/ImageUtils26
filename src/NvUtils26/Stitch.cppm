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

export module NvUtils26:Stitch;

import std;
export import ImageUtils26;
import :Error;

export namespace ImageUtils26 {

// One 2-D copy per image and plane, straight between the two buffers. With no
// stream set on the device buffer the copies are synchronous; with one they are
// queued on it, and the host memory must be left alone until it is synchronised.
template <>
struct StitchCopier<DeviceMemory> {
  template <typename Host, typename Device>
  static std::expected<void, std::string> toDevice(std::span<Host> images,
                                                   Device& device,
                                                   int columns) {
    return each(images, device, columns,
                [&](const auto& host, const auto& tile) {
                  return copy(tile.data, tile.pitch, host.data, host.pitch,
                              tile, cudaMemcpyHostToDevice,
                              device.conversionStream());
                });
  }

  template <typename Device, typename Host>
  static std::expected<void, std::string> toHost(const Device& device,
                                                 std::span<Host> images,
                                                 int columns) {
    return each(images, device, columns,
                [&](const auto& host, const auto& tile) {
                  return copy(host.data, host.pitch, tile.data, tile.pitch,
                              tile, cudaMemcpyDeviceToHost,
                              device.conversionStream());
                });
  }

 private:
  struct Side {
    const void* data;
    std::size_t pitch;
  };
  struct Tile : Side {
    std::size_t rowBytes, rows;
  };

  template <typename Image>
  static constexpr bool planar =
      requires(const Image& image) { image.plane(0); };

  static std::expected<void, std::string> fail(std::string_view why) {
    return std::unexpected{std::format("stitch: {}", why)};
  }

  // Everything is checked before anything is copied
  template <typename Host, typename Device, typename Copy>
  static std::expected<void, std::string> each(std::span<Host> images,
                                               Device& device, int columns,
                                               Copy copyTile) {
    using T = std::remove_const_t<typename Host::DataType>;
    if (images.empty()) return fail("there are no images");
    if (columns < 1) return fail("columns must be at least 1");
    const auto& first = images.front();
    const int width = first.width().value, height = first.height().value;
    const ImageFormat format = first.imageFormat();
    const std::size_t count = images.size();
    const std::size_t rows = (count + columns - 1) / columns;

    if (format != device.imageFormat()) return fail("formats differ");
    if (device.width().value != std::size_t(columns) * width ||
        device.height().value != rows * height)
      return fail(std::format("the device buffer must be {} x {}",
                              std::size_t(columns) * width, rows * height));
    for (const auto& image : images) {
      if (image.width() != first.width() || image.height() != first.height())
        return fail("image sizes differ");
      if (image.imageFormat() != format) return fail("image formats differ");
      if constexpr (planar<Host>) {
        if (auto ok = checkPlanes(image); !ok) return ok;
      } else {
        if (image.channels() != device.channels())
          return fail("channels differ");
      }
    }
    if constexpr (planar<Host>)
      if (auto ok = checkPlanes(device); !ok) return ok;

    for (std::size_t n = 0; n < count; ++n) {
      const auto& image = images[n];
      const std::size_t column = n % columns, row = n / columns;
      if constexpr (planar<Host>) {
        for (int i = 0; i < planeCount(format); ++i) {
          auto [w, h] = planeExtents(format, i, width, height);
          if (isSemiPlanar(format) && i == 1) w *= 2;
          const std::size_t rowBytes = std::size_t(w) * sizeof(T);
          const auto& in = image.plane(i);
          const auto& out = device.plane(i);
          const auto* base =
              reinterpret_cast<const std::byte*>(out.memory.data());
          const Tile tile{{base + row * h * out.stride.value +
                               column * rowBytes,
                           out.stride.value},
                          rowBytes,
                          std::size_t(h)};
          if (auto ok =
                  copyTile(Side{in.memory.data(), in.stride.value}, tile);
              !ok)
            return ok;
        }
      } else {
        const std::size_t rowBytes =
            std::size_t(width) *
            (std::to_underlying(image.channels()) + 1) * sizeof(T);
        const std::size_t pitch = pitchOf(device);
        const auto* base = reinterpret_cast<const std::byte*>(device.ptr());
        const Tile tile{
            {base + row * height * pitch + column * rowBytes, pitch},
            rowBytes,
            std::size_t(height)};
        if (auto ok = copyTile(Side{image.ptr(), std::size_t(pitchOf(image))},
                               tile);
            !ok)
          return ok;
      }
    }
    return {};
  }

  // The destination was writable before it was carried as a Side
  static std::expected<void, std::string> copy(const void* to,
                                               std::size_t toPitch,
                                               const void* from,
                                               std::size_t fromPitch,
                                               const Tile& tile,
                                               cudaMemcpyKind kind,
                                               auto stream) {
    void* const out = const_cast<void*>(to);
    const auto queue = static_cast<cudaStream_t>(stream);
    return NvUtils26::checkResult(
        queue ? cudaMemcpy2DAsync(out, toPitch, from, fromPitch, tile.rowBytes,
                                  tile.rows, kind, queue)
              : cudaMemcpy2D(out, toPitch, from, fromPitch, tile.rowBytes,
                             tile.rows, kind));
  }
};

}  // namespace ImageUtils26
