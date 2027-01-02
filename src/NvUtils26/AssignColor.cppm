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
#include <nppdefs.h>
#include <nppi_color_conversion.h>

export module NvUtils26:AssignColor;

import std;
export import ImageUtils26;
import NvUtils26.Nppi;
import :DataType;
import :Error;
import :NppError;
import :Reflect;
import :StreamContext;

export namespace NvUtils26 {

template <ImageUtils26::ImageFormat From, ImageUtils26::ImageFormat To,
          NppData T>
consteval std::meta::info conversionFunction() {
  const auto name =
      ImageUtils26::conversionName(From, To, ComponentName<T>);
  if (name.empty()) return {};
  return findFunction("nppi" + name + "_Ctx");
}

struct PlanarFunction {
  std::meta::info function;
  bool layoutOnly;
  ImageUtils26::ImageFormat from, to;  // what the function is written for
};

template <ImageUtils26::ImageFormat From, ImageUtils26::ImageFormat To,
          NppData T>
consteval PlanarFunction planarFunction() {
  using ImageUtils26::twin;
  for (const auto to : {To, twin(To)})
    for (const auto from : {From, twin(From)})
      for (const auto& candidate : ImageUtils26::planarCandidates(
               "nppi", from, to, ComponentName<T>, "_Ctx"))
        if (auto found = findFunction(candidate.name);
            found != std::meta::info{})
          return {found, candidate.layoutOnly, from, to};
  return {};
}

}  // namespace NvUtils26

// Not exported: invisible to importers.
namespace NvUtils26::TwistPrivate {

using namespace ImageUtils26;

consteval bool startsWithAny(ImageFormat format,
                             std::initializer_list<std::string_view> names) {
  return std::ranges::any_of(names, [format](std::string_view name) {
    return formatName(format).starts_with(name);
  });
}

// Whether the conversion does YUV to RGB arithmetic, so that the source's
// colour space matters
template <ImageFormat From, ImageFormat To>
inline constexpr bool needsMatrix =
    startsWithAny(From, {"YUV", "YCbCr", "YCrCb", "NV"}) &&
    startsWithAny(To, {"RGB", "BGR"});

// YUV to RGB with the matrix and range the source declares
template <ImageFormat From, ImageFormat To, typename T, typename Src,
          typename Dst>
std::expected<void, std::string> twistConvert(const Src& src, Dst& dst) {
  using enum ImageFormat;
  constexpr bool semiPlanar = From == NV12;
  constexpr bool planar = From == YUV420Planar || From == YCbCr420Planar ||
                          From == YCrCb420Planar;
  if constexpr (!std::same_as<T, std::uint8_t> || !(semiPlanar || planar) ||
                !(To == RGB || To == BGR)) {
    return std::unexpected{std::string{
        "colour conversion: the source colour space cannot be honoured here"}};
  } else {
    if (auto ok = checkPlanes(src); !ok) return ok;
    if (src.width() != dst.width() || src.height() != dst.height())
      return std::unexpected{std::string{"colour conversion: sizes differ"}};
    const auto twist = yuvToRgbTwist(src.colorSpace(), To == BGR);
    float matrix[3][4];
    for (int row = 0; row < 3; ++row)
      std::ranges::copy((*twist)[row], matrix[row]);

    auto context = makeStreamContext(
        static_cast<cudaStream_t>(dst.conversionStream()));
    if (!context) return std::unexpected{context.error()};

    // NPP wants U before V
    constexpr int u = From == YCrCb420Planar ? 2 : 1;
    const NppiSize roi{dst.width().value, dst.height().value};
    const auto data = [&src](int i) { return src.plane(i).memory.data(); };
    const auto step = [&src](int i) {
      return static_cast<int>(src.plane(i).stride.value);
    };
    NppStatus status{};
    if constexpr (semiPlanar) {
      const Npp8u* planes[2]{data(0), data(1)};
      int steps[2]{step(0), step(1)};
      status = nppiNV12ToRGB_8u_ColorTwist32f_P2C3R_Ctx(
          planes, steps, dst.ptr(), pitchOf(dst), roi, matrix, *context);
    } else {
      const Npp8u* planes[3]{data(0), data(u), data(3 - u)};
      int steps[3]{step(0), step(u), step(3 - u)};
      status = nppiYUV420ToRGB_8u_ColorTwist32f_P3C3R_Ctx(
          planes, steps, dst.ptr(), pitchOf(dst), roi, matrix, *context);
    }
    return checkStatus(status).transform([](auto&&) {});
  }
}

}  // namespace NvUtils26::TwistPrivate

export namespace ImageUtils26 {

template <>
struct ColorConverter<DeviceMemory> {
  template <ImageFormat From, ImageFormat To, typename T>
  static constexpr bool supports = [] consteval {
    if constexpr (!NvUtils26::NppData<T>)
      return false;
    else if constexpr (isPlanar(From) && isPlanar(To) && samePlanes(From, To))
      return true;
    else if constexpr (isPlanar(From) || isPlanar(To))
      return NvUtils26::planarFunction<From, To, T>().function != std::meta::info{};
    else
      return NvUtils26::conversionFunction<From, To, T>() != std::meta::info{};
  }();

  // For a source that turns out to have the destination's format
  template <typename Src, typename Dst>
  static std::expected<void, std::string> copy(const Src& src, Dst& dst) {
    const auto stream = static_cast<cudaStream_t>(dst.conversionStream());
    const auto plane = [stream](const auto* in, int inStep, auto* out,
                                int outStep, std::size_t row,
                                std::size_t rows) {
      return NvUtils26::checkResult(
          cudaMemcpy2DAsync(out, outStep, in, inStep, row, rows,
                            cudaMemcpyDeviceToDevice, stream));
    };
    if constexpr (requires { dst.plane(0); }) {
      return forEachPlane(src, dst, plane);
    } else {
      if (auto ok = checkShapes(src, dst); !ok) return ok;
      return plane(src.ptr(), pitchOf(src), dst.ptr(), pitchOf(dst),
                   std::size_t{src.width().value} *
                       channelCount(src.imageFormat()) *
                       sizeof(typename Dst::DataType),
                   std::size_t{src.height().value});
    }
  }

  template <ImageFormat From, typename Src, typename Dst>
  static std::expected<void, std::string> convert(const Src& src, Dst& dst) {
    using T = typename Dst::DataType;
    constexpr ImageFormat To = Dst::format;
    if constexpr (isPlanar(From) && isPlanar(To) && samePlanes(From, To)) {
      return copy(src, dst);
    } else if constexpr (isPlanar(From) || isPlanar(To)) {
      if constexpr (From != ImageFormat::P010 &&
                    NvUtils26::TwistPrivate::needsMatrix<From, To>)
        if (src.colorSpace() != ColorSpace::Unspecified)
          return NvUtils26::TwistPrivate::twistConvert<From, To, T>(src, dst);
      static constexpr auto found = NvUtils26::planarFunction<From, To, T>();
      static constexpr auto function = found.function;
      auto context = NvUtils26::makeStreamContext(
          static_cast<cudaStream_t>(dst.conversionStream()));
      if (!context) return std::unexpected{context.error()};
      const auto call = [&] {
        if constexpr (From == ImageFormat::P010) {
          // These take the colour space between the ROI and any alpha
          const auto space = src.colorSpace() == ColorSpace::BT601FullRange ? NPP_BT601JPEG
                             : src.colorSpace() == ColorSpace::BT709
                                 ? NPP_BT709HDTV
                                 : NPP_BT2020HDTV;
          return [&context, space](auto in, auto inStep, auto out,
                                   auto outStep, auto roi, auto... alpha)
                     -> decltype([:function:](in, inStep, out, outStep, roi,
                                              space, alpha..., *context)) {
            return [:function:](in, inStep, out, outStep, roi, space,
                                alpha..., *context);
          };
        } else {
          return [&context](auto... args)
                     -> decltype([:function:](args..., *context)) {
            return [:function:](args..., *context);
          };
        }
      }();
      if constexpr (From == ImageFormat::P010) {
        const auto space = src.colorSpace();
        if (space == ColorSpace::Unspecified)
          return std::unexpected{
              std::string{"colour conversion: set the source colour space"}};
        if (space != ColorSpace::BT601FullRange &&
            space != ColorSpace::BT709 && space != ColorSpace::BT2020)
          return std::unexpected{std::string{
              "colour conversion: P010 does not support this colour space"}};
      }
      const auto status =
          invokePlanar<found.from, found.to, found.layoutOnly, NppStatus, T>(
              call, src, dst,
              NppiSize{dst.width().value, dst.height().value});
      if (!status) return std::unexpected{status.error()};
      return NvUtils26::checkStatus(*status).transform([](auto&&) {});
    } else {
    static constexpr auto function =
        NvUtils26::conversionFunction<From, Dst::format, T>();
    if (auto ok = checkShapes(src, dst); !ok) return ok;
    return NvUtils26::makeStreamContext(
               static_cast<cudaStream_t>(dst.conversionStream()))
        .and_then([&](NppStreamContext context)
                      -> std::expected<void, std::string> {
          const auto call = [&context](auto... args)
              -> decltype([:function:](args..., context)) {
            return [:function:](args..., context);
          };
          const auto status = invokeConversion<From, Dst::format, T>(
              call, src.ptr(), pitchOf(src), dst.ptr(), pitchOf(dst),
              NppiSize{dst.width().value, dst.height().value});
          return NvUtils26::checkStatus(status).transform([](auto&&) {});
        });
    }
  }
};

}  // namespace ImageUtils26
