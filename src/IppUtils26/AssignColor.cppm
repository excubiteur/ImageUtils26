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

#include <ipp/ippcore.h>
#include <ipp/ippdefs.h>

export module IppUtils26:AssignColor;

import std;
export import ImageUtils26;
import IppUtils26.Ippcc;
import :DataType;
import :Reflect;

export namespace IppUtils26 {

template <ImageUtils26::ImageFormat From, ImageUtils26::ImageFormat To,
          IppData T>
consteval std::meta::info conversionFunction() {
  const auto name =
      ImageUtils26::conversionName(From, To, ComponentName<T>);
  if (name.empty()) return {};
  return findFunction("ippi" + name);
}

struct PlanarFunction {
  std::meta::info function;
  bool layoutOnly;
  ImageUtils26::ImageFormat from, to;  // what the function is written for
};

template <ImageUtils26::ImageFormat From, ImageUtils26::ImageFormat To,
          IppData T>
consteval PlanarFunction planarFunction() {
  using ImageUtils26::twin;
  for (const auto to : {To, twin(To)})
    for (const auto from : {From, twin(From)})
      for (const auto& candidate : ImageUtils26::planarCandidates(
               "ippi", from, to, ComponentName<T>, ""))
        if (auto found = findFunction(candidate.name);
            found != std::meta::info{})
          return {found, candidate.layoutOnly, from, to};
  return {};
}

}  // namespace IppUtils26

export namespace ImageUtils26 {

template <>
struct ColorConverter<HostMemory> {
  template <ImageFormat From, ImageFormat To, typename T>
  static constexpr bool supports = [] consteval {
    if constexpr (!IppUtils26::IppData<T>)
      return false;
    else if constexpr (isPlanar(From) && isPlanar(To) && samePlanes(From, To))
      return true;
    else if constexpr (isPlanar(From) || isPlanar(To))
      return IppUtils26::planarFunction<From, To, T>().function != std::meta::info{};
    else
      return IppUtils26::conversionFunction<From, To, T>() != std::meta::info{};
  }();

  // For a source that turns out to have the destination's format
  template <typename Src, typename Dst>
  static std::expected<void, std::string> copy(const Src& src, Dst& dst) {
    const auto plane = [](const auto* in, int inStep, auto* out, int outStep,
                          std::size_t row, std::size_t rows)
        -> std::expected<void, std::string> {
      const auto* from = reinterpret_cast<const std::byte*>(in);
      auto* to = reinterpret_cast<std::byte*>(out);
      if (from != to)
        for (std::size_t y = 0; y < rows; ++y)
          std::memcpy(to + y * outStep, from + y * inStep, row);
      return {};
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
      static constexpr auto found = IppUtils26::planarFunction<From, To, T>();
      static constexpr auto function = found.function;
      const auto call = [](auto... args) -> decltype([:function:](args...)) {
        return [:function:](args...);
      };
      const auto status =
          invokePlanar<found.from, found.to, found.layoutOnly, IppStatus, T>(
              call, src, dst,
              IppiSize{dst.width().value, dst.height().value});
      if (!status) return std::unexpected{status.error()};
      if (*status < 0)
        return std::unexpected{std::string{ippGetStatusString(*status)}};
      return {};
    } else {
    static constexpr auto function =
        IppUtils26::conversionFunction<From, Dst::format, T>();
    if (auto ok = checkShapes(src, dst); !ok) return ok;
    const auto call = [](auto... args) -> decltype([:function:](args...)) {
      return [:function:](args...);
    };
    const auto status = invokeConversion<From, Dst::format, T>(
        call, src.ptr(), pitchOf(src), dst.ptr(), pitchOf(dst),
        IppiSize{dst.width().value, dst.height().value});
    // Negative statuses are errors, positive ones are warnings
    if (status < 0)
      return std::unexpected{std::string{ippGetStatusString(status)}};
    return {};
    }
  }
};

}  // namespace ImageUtils26
