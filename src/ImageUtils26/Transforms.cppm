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

export module ImageUtils26:Transforms;

import std;
import :TypedValues;
import :ColorConversion;

export namespace ImageUtils26 {

// Super averages the source area under each destination pixel, so it does not
// alias. It is only for shrinking (neither dimension may grow).
enum class Interpolation { Nearest, Linear, Cubic, Lanczos, Super };
enum class Mirror { LeftRight, UpDown };

// Rotations are clockwise
enum class Transform {
  Resize, Transpose, MirrorLeftRight, MirrorUpDown, Rotate90, Rotate180,
  Rotate270
};

// What is to be done to source. Nothing runs until it is assigned.
template <Transform Op, typename Src>
struct Transformed {
  const Src& source;
  Interpolation interpolation{Interpolation::Linear};  // Resize only
};

template <typename Src>
auto resized(const Src& src, Interpolation how = Interpolation::Linear) {
  return Transformed<Transform::Resize, Src>{src, how};
}
// how is used only where chroma has to be resampled (4:2:2 and 4:1:1)
template <typename Src>
auto transposed(const Src& src, Interpolation how = Interpolation::Linear) {
  return Transformed<Transform::Transpose, Src>{src, how};
}
template <Mirror M, typename Src>
auto mirrored(const Src& src) {
  return Transformed<M == Mirror::LeftRight ? Transform::MirrorLeftRight
                                            : Transform::MirrorUpDown,
                     Src>{src};
}
template <int Degrees, typename Src>
  requires(Degrees == 90 || Degrees == 180 || Degrees == 270)
auto rotated(const Src& src, Interpolation how = Interpolation::Linear) {
  return Transformed<Degrees == 90    ? Transform::Rotate90
                     : Degrees == 180 ? Transform::Rotate180
                                      : Transform::Rotate270,
                     Src>{src, how};
}

// The source is held by reference, so it must outlive the expression
template <typename Src> void resized(const Src&&, Interpolation = {}) = delete;
template <typename Src> void transposed(const Src&&, Interpolation = {}) = delete;
template <Mirror M, typename Src> void mirrored(const Src&&) = delete;
template <int Degrees, typename Src>
void rotated(const Src&&, Interpolation = {}) = delete;

// Specialised by IppUtils26 (HostMemory) and NvUtils26 (DeviceMemory)
template <typename Memory>
struct GeometryTransformer;

// Geometry ignores colour, so Unspecified is fine on both sides.
// 4:2:2 pixels share chroma with a neighbour and cannot be moved singly.
template <typename Dst, typename Src, Transform Op>
concept Transformable =
    std::same_as<typename Dst::Memory, typename Src::Memory> &&
    std::same_as<typename Dst::DataType,
                 std::remove_const_t<typename Src::DataType>> &&
    (Src::format == ImageFormat::Runtime || Dst::format == Src::format) &&
    channelCount(Src::format) != 2 && channelCount(Dst::format) != 2 &&
    GeometryTransformer<typename Dst::Memory>::template supports<
        Op, typename Dst::DataType,
        channelCount(Src::format) == 0 ? 1 : channelCount(Src::format)>;

constexpr bool swapsExtents(Transform op) {
  using enum Transform;
  return op == Transpose || op == Rotate90 || op == Rotate270;
}

template <Transform Op>
std::expected<void, std::string> checkTransform(const auto& src,
                                                const auto& dst) {
  if (static_cast<const void*>(src.ptr()) ==
      static_cast<const void*>(dst.ptr()))
    return std::unexpected{"transform: cannot work in place"};
  if (channelCount(src.imageFormat()) == 2)
    return std::unexpected{"transform: 4:2:2 is not supported"};
  if (std::remove_cvref_t<decltype(dst)>::format != ImageFormat::Unspecified &&
      src.imageFormat() != dst.imageFormat())
    return std::unexpected{"transform: formats differ"};
  if (src.channels() != dst.channels())
    return std::unexpected{"transform: channels differ"};
  if constexpr (Op != Transform::Resize) {
    const auto width = swapsExtents(Op) ? src.height().value : src.width().value;
    const auto height =
        swapsExtents(Op) ? src.width().value : src.height().value;
    if (dst.width().value != width || dst.height().value != height)
      return std::unexpected{"transform: destination size is wrong"};
  }
  return {};
}

// Turns a run time channel count into the template argument of f
std::expected<void, std::string> withChannels(const auto& buffer, auto f) {
  constexpr auto format = std::remove_cvref_t<decltype(buffer)>::format;
  if constexpr (channelCount(format) != 0) {
    if (std::to_underlying(buffer.channels()) + 1 != channelCount(format))
      return std::unexpected{"transform: channels do not match format"};
    return f.template operator()<channelCount(format)>();
  } else {
    switch (buffer.channels()) {
      case Channels::C1: return f.template operator()<1>();
      case Channels::C3: return f.template operator()<3>();
      case Channels::C4: return f.template operator()<4>();
      default: return std::unexpected{"transform: unsupported channel count"};
    }
  }
}

consteval std::string transformName(std::string_view prefix,
                                    std::string_view op, std::string_view type,
                                    int channels, std::string_view postfix) {
  return std::string{prefix} + std::string{op} + "_" + std::string{type} +
         "_C" + char('0' + channels) + "R" + std::string{postfix};
}

}  // namespace ImageUtils26
