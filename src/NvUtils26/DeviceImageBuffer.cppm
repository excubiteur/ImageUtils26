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

export module NvUtils26:DeviceImageBuffer;

import std;
export import ImageUtils26;
import :BufferForward;
import :DeviceBuffer;

export namespace NvUtils26 {

template <typename DataTypeT, auto ChannelsT, auto WidthT, auto HeightT,
          typename Allocator, ImageUtils26::ImageFormat FormatV>
class DeviceImageBuffer
    : public DeviceBuffer<Allocator>,
      public ImageUtils26::ImageBufferBase<DataTypeT, ChannelsT, WidthT,
                                           HeightT, FormatV> {
  using Base = ImageUtils26::ImageBufferBase<DataTypeT, ChannelsT, WidthT,
                                             HeightT, FormatV>;

 public:
  using DataType = DataTypeT;
  using Memory = ImageUtils26::DeviceMemory;

  // Converts the pixels of a buffer in another format, on conversionStream()
  template <typename Src, typename M = Memory>
    requires ImageUtils26::ColorConvertible<DeviceImageBuffer, Src>
  std::expected<void, std::string> operator=(const Src& src) {
    return ImageUtils26::assignColor(src, *this);
  }
  // Resizes, transposes, mirrors or rotates into this buffer
  template <ImageUtils26::Transform Op, typename Src, typename M = Memory>
    requires ImageUtils26::Transformable<DeviceImageBuffer, Src, Op>
  std::expected<void, std::string> operator=(
      const ImageUtils26::Transformed<Op, Src>& t) {
    return ImageUtils26::GeometryTransformer<M>::apply(t, *this);
  }
  // Gathers host images into this buffer
  template <typename Host, typename M = Memory>
    requires ImageUtils26::Stitchable<DeviceImageBuffer, std::remove_const_t<Host>>
  std::expected<void, std::string> operator=(
      const ImageUtils26::Stitched<Host>& from) {
    return ImageUtils26::StitchCopier<M>::toDevice(from.images, *this, from.columns);
  }
  void setConversionStream(cudaStream_t stream) { m_stream = stream; }
  cudaStream_t conversionStream() const { return m_stream; }

  // For extents known only at run time; fixed ones ignore their argument
  DeviceImageBuffer(
      const auto& channels, const auto& width, const auto& height,
      std::optional<cudaStream_t> allocationStream = std::nullopt,
      std::optional<cudaStream_t> deallocationStream = std::nullopt)
      : DeviceBuffer<Allocator>(deallocationStream),
        Base(channels, width, height) {
    init(allocationStream);
  }

  // A run time format says how many channels there are
  DeviceImageBuffer(
      ImageUtils26::ImageFormat format, const auto& width, const auto& height,
      std::optional<cudaStream_t> allocationStream = std::nullopt,
      std::optional<cudaStream_t> deallocationStream = std::nullopt)
    requires(FormatV == ImageUtils26::ImageFormat::Runtime)
      : DeviceBuffer<Allocator>(deallocationStream),
        Base(ImageUtils26::channelsOf(format), width, height, format) {
    init(allocationStream);
  }

  DeviceImageBuffer(
      std::optional<cudaStream_t> allocationStream = std::nullopt,
      std::optional<cudaStream_t> deallocationStream = std::nullopt)
      : DeviceBuffer<Allocator>(deallocationStream),
        Base() {
    init(allocationStream);
  }

  using HostBufferType = HostImageBuffer<DataTypeT, ChannelsT, WidthT, HeightT, FormatV>;

  std::expected<HostBufferType, std::string> toHost(
      std::span<DataTypeT> memory,
      std::optional<cudaStream_t> stream = std::nullopt) const {
    return this->copyToHost(
        HostBufferType{memory, this->channels(), this->width(), this->height(),
                       this->imageFormat()},
        memory, stream);
  }

  DataTypeT* ptr() { return reinterpret_cast<DataTypeT*>(this->memory()); }
  const DataTypeT* ptr() const {
    return static_cast<const DataTypeT*>(this->memory());
  }

 private:
  cudaStream_t m_stream{};

  void init(std::optional<cudaStream_t> allocationStream) {
    this->allocate(allocationStream, this->sizeInBytes());
  }
};

}  // namespace NvUtils26
