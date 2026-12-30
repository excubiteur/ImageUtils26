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

export module ImageUtils26:BufferAdaptor;

import std;
import :BufferBase;
import :ColorConversion;
import :Transforms;
import :TypedValues;

export namespace ImageUtils26 {

template <typename DataTypeT, auto ChannelsT = ImageUtils26::RuntimeChannels{},
          auto WidthT = ImageUtils26::RuntimeWidth{},
          auto HeightT = ImageUtils26::RuntimeHeight{},
          ImageFormat FormatV = ImageFormat::Unspecified>
class ImageBufferAdaptor
    : public ImageUtils26::ImageBufferBase<DataTypeT, ChannelsT, WidthT,
                                           HeightT, FormatV> {
  using Base =
      ImageBufferBase<DataTypeT, ChannelsT, WidthT, HeightT, FormatV>;

 public:
  using Memory = HostMemory;
  // Converts the pixels of a buffer in another format
  template <typename Src, typename M = Memory>
    requires ColorConvertible<ImageBufferAdaptor, Src>
  std::expected<void, std::string> operator=(const Src& src) {
    return assignColor(src, *this);
  }
  // Resizes, transposes, mirrors or rotates into this buffer
  template <Transform Op, typename Src, typename M = Memory>
    requires Transformable<ImageBufferAdaptor, Src, Op>
  std::expected<void, std::string> operator=(
      const Transformed<Op, Src>& t) {
    return GeometryTransformer<M>::apply(t, *this);
  }

  // The extents are only read for the ones that are not fixed
  ImageBufferAdaptor(std::span<DataTypeT> memory, const auto& channels,
                     const auto& width, const auto& height,
                     ImageFormat runtimeFormat = ImageFormat::Unspecified)
      : Base(channels, width, height, runtimeFormat), m_memory(memory) {}
  // A run time format says how many channels there are
  ImageBufferAdaptor(std::span<DataTypeT> memory, ImageFormat runtimeFormat,
                     const auto& width, const auto& height)
    requires(FormatV == ImageFormat::Runtime)
      : Base(channelsOf(runtimeFormat), width, height, runtimeFormat),
        m_memory(memory) {}
  ImageBufferAdaptor(std::span<DataTypeT> memory) : m_memory(memory) {}

  DataTypeT* ptr() const { return this->m_memory.data(); }

  constexpr int step() const {
    return static_cast<int>(this->rowSizeInBytes().value);
  }

 protected:
  std::span<DataTypeT> m_memory;
};

template <typename DataTypeT,
          IsGeneralStrideInBytes auto StrideInBytesT = RuntimeStrideInBytes{},
          IsGeneralHeight auto HeightT = RuntimeHeight{}>
class StridedDataBufferAdaptor
    : public ImageUtils26::StridedImageInfoBufferBase<DataTypeT, StrideInBytesT,
                                                      HeightT> {
 public:
  StridedDataBufferAdaptor(std::span<DataTypeT> memory, const auto& stride,
                           const auto& height)
      : StridedImageInfoBufferBase<DataTypeT, StrideInBytesT, HeightT>(stride,
                                                                       height),
        m_memory(memory) {}
  StridedDataBufferAdaptor(std::span<DataTypeT> memory)
      : m_memory(memory) {}

  DataTypeT* ptr() const { return this->m_memory.data(); }      

 protected:
  std::span<DataTypeT> m_memory;
};

// Interleaved pixels with possibly padded rows
template <typename DataTypeT,
          IsGeneralChannels auto ChannelsT = RuntimeChannels{},
          IsGeneralWidth auto WidthT = RuntimeWidth{},
          IsGeneralHeight auto HeightT = RuntimeHeight{},
          IsGeneralStrideInBytes auto StrideT = RuntimeStrideInBytes{},
          ImageFormat FormatV = ImageFormat::Unspecified>
class PitchedImageBufferAdaptor
    : public PixelSpec<DataTypeT, ChannelsT, HeightT>,
      public FormatHolder<FormatV>,
      private WidthExtent<WidthT>,
      private StrideExtent<StrideT> {
 public:
  static_assert(formatMatches(FormatV, ChannelsT),
                "channel count does not match the image format");
  static constexpr ImageFormat format = FormatV;
  using Memory = HostMemory;

  // Converts the pixels of a buffer in another format
  template <typename Src, typename M = Memory>
    requires ColorConvertible<PitchedImageBufferAdaptor, Src>
  std::expected<void, std::string> operator=(const Src& src) {
    return assignColor(src, *this);
  }
  // Resizes, transposes, mirrors or rotates into this buffer
  template <Transform Op, typename Src, typename M = Memory>
    requires Transformable<PitchedImageBufferAdaptor, Src, Op>
  std::expected<void, std::string> operator=(
      const Transformed<Op, Src>& t) {
    return GeometryTransformer<M>::apply(t, *this);
  }

  constexpr PitchedImageBufferAdaptor(std::span<DataTypeT> memory,
                                      const auto& channels, const auto& width,
                                      const auto& height, const auto& stride,
                                      ImageFormat runtimeFormat =
                                          ImageFormat::Unspecified)
      : PixelSpec<DataTypeT, ChannelsT, HeightT>(channels, height),
        FormatHolder<FormatV>(runtimeFormat),
        WidthExtent<WidthT>(width),
        StrideExtent<StrideT>(stride),
        m_memory(memory) {}

  constexpr PitchedImageBufferAdaptor(std::span<DataTypeT> memory,
                                      ImageFormat runtimeFormat,
                                      const auto& width, const auto& height,
                                      const auto& stride)
    requires(FormatV == ImageFormat::Runtime)
      : PitchedImageBufferAdaptor(memory, channelsOf(runtimeFormat), width,
                                  height, stride, runtimeFormat) {}

  constexpr DataTypeT* ptr() const { return m_memory.data(); }
  constexpr Width width() const { return WidthExtent<WidthT>::get(); }
  constexpr StrideInBytes strideInBytes() const {
    return StrideExtent<StrideT>::get();
  }
  constexpr std::size_t sizeInBytes() const {
    return std::size_t{strideInBytes().value} * this->height().value;
  }

 private:
  std::span<DataTypeT> m_memory;
};

using PitchedRgba =
    PitchedImageBufferAdaptor<const std::uint8_t, Channels::C4>;
using PitchedBgr = PitchedImageBufferAdaptor<std::uint8_t, Channels::C3>;

}  // namespace ImageUtils26
