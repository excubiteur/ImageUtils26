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
      if constexpr (From == ImageFormat::P010)
        if (src.colorSpace() == ColorSpace::Unspecified)
          return std::unexpected{
              std::string{"colour conversion: set the source colour space"}};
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
