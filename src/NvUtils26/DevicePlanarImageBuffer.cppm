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

export module NvUtils26:DevicePlanarImageBuffer;

import std;
export import ImageUtils26;
import :Allocator;
import :DeviceBuffer;
import :Error;

export namespace NvUtils26 {

// Planes in device memory, owned and tightly packed. It is a planar view, so it
// takes part in the same assignments as one.
template <typename DataTypeT, ImageUtils26::ImageFormat FormatV,
          auto WidthT = ImageUtils26::RuntimeWidth{},
          auto HeightT = ImageUtils26::RuntimeHeight{},
          typename Allocator = DefaultAllocator>
class DevicePlanarImageBuffer
    : public ImageUtils26::PlanarImageBufferAdaptor<
          DataTypeT, FormatV, WidthT, HeightT, ImageUtils26::DeviceMemory> {
  using Base = ImageUtils26::PlanarImageBufferAdaptor<
      DataTypeT, FormatV, WidthT, HeightT, ImageUtils26::DeviceMemory>;

 public:
  using Base::operator=;

  DevicePlanarImageBuffer(
      const auto& width, const auto& height,
      std::optional<cudaStream_t> allocationStream = std::nullopt,
      std::optional<cudaStream_t> deallocationStream = std::nullopt)
      : Base(width, height, {}) {
    init(allocationStream, deallocationStream);
  }

  DevicePlanarImageBuffer(
      ImageUtils26::ImageFormat format, const auto& width, const auto& height,
      std::optional<cudaStream_t> allocationStream = std::nullopt,
      std::optional<cudaStream_t> deallocationStream = std::nullopt)
    requires(FormatV == ImageUtils26::ImageFormat::Runtime)
      : Base(format, width, height, {}) {
    init(allocationStream, deallocationStream);
  }

  std::expected<void, std::string> state() const { return m_state; }

  template <typename Host>
  std::expected<void, std::string> fromHost(
      const Host& host, std::optional<cudaStream_t> stream = std::nullopt) {
    return transfer(host, *this, cudaMemcpyHostToDevice, stream);
  }
  template <typename Host>
  std::expected<void, std::string> toHost(
      const Host& host,
      std::optional<cudaStream_t> stream = std::nullopt) const {
    return transfer(*this, host, cudaMemcpyDeviceToHost, stream);
  }

 private:
  std::array<DeviceBuffer<Allocator>, 4> m_buffers;
  std::expected<void, std::string> m_state{};

  void init(std::optional<cudaStream_t> allocationStream,
            std::optional<cudaStream_t> deallocationStream) {
    using namespace ImageUtils26;
    const ImageFormat format = this->imageFormat();
    const auto [x, y] = subsampling(format);
    const int width = this->width().value, height = this->height().value;
    if (!isPlanar(format) || width % x || height % y) {
      m_state = std::unexpected{
          std::string{"DevicePlanarImageBuffer: format or size is not usable"}};
      return;
    }
    for (int i = 0; i < planeCount(format) && m_state; ++i) {
      auto [w, h] = planeExtents(format, i, width, height);
      if (isSemiPlanar(format) && i == 1) w *= 2;
      const std::size_t row = std::size_t(w) * sizeof(DataTypeT);
      m_buffers[i].setDeallocationStream(deallocationStream);
      m_buffers[i].allocate(allocationStream, row * h);
      m_state = m_buffers[i].state();
      if (m_state)
        this->setPlane(
            i, {std::span{static_cast<DataTypeT*>(m_buffers[i].memory()),
                          std::size_t(w) * h},
                StrideInBytes{std::uint32_t(row)}});
    }
  }

  static std::expected<void, std::string> transfer(
      const auto& from, const auto& to, cudaMemcpyKind kind,
      std::optional<cudaStream_t> stream) {
    using namespace ImageUtils26;
    if (auto ok = checkPlanes(from); !ok) return ok;
    if (auto ok = checkPlanes(to); !ok) return ok;
    const ImageFormat format = from.imageFormat();
    if (to.imageFormat() != format || from.width() != to.width() ||
        from.height() != to.height())
      return std::unexpected{
          std::string{"DevicePlanarImageBuffer: formats or sizes differ"}};
    for (int i = 0; i < planeCount(format); ++i) {
      auto [w, h] = planeExtents(format, i, from.width().value,
                                 from.height().value);
      if (isSemiPlanar(format) && i == 1) w *= 2;
      const auto& in = from.plane(i);
      const auto& out = to.plane(i);
      const std::size_t row = std::size_t(w) * sizeof(DataTypeT);
      auto ok = checkResult(
          stream ? cudaMemcpy2DAsync(out.memory.data(), out.stride.value,
                                     in.memory.data(), in.stride.value, row, h,
                                     kind, *stream)
                 : cudaMemcpy2D(out.memory.data(), out.stride.value,
                                in.memory.data(), in.stride.value, row, h,
                                kind));
      if (!ok) return ok;
    }
    return {};
  }
};

// A device copy of a host view, in the same format
template <typename DataTypeT, ImageUtils26::ImageFormat FormatV, auto WidthT,
          auto HeightT>
auto toDevice(const ImageUtils26::PlanarImageBufferAdaptor<
                  DataTypeT, FormatV, WidthT, HeightT,
                  ImageUtils26::HostMemory>& host,
              std::optional<cudaStream_t> stream = std::nullopt) {
  using Device = DevicePlanarImageBuffer<std::remove_const_t<DataTypeT>,
                                         FormatV, WidthT, HeightT>;
  using Result = std::expected<Device, std::string>;
  Device device = [&] {
    if constexpr (FormatV == ImageUtils26::ImageFormat::Runtime)
      return Device(host.imageFormat(), host.width(), host.height(), stream,
                    stream);
    else
      return Device(host.width(), host.height(), stream, stream);
  }();
  device.setColorSpace(host.colorSpace());
  if (auto ok = device.state(); !ok) return Result{std::unexpect, ok.error()};
  if (auto ok = device.fromHost(host, stream); !ok)
    return Result{std::unexpect, ok.error()};
  return Result{std::move(device)};
}

}  // namespace NvUtils26
