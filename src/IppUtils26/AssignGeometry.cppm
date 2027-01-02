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

export module IppUtils26:AssignGeometry;

import std;
export import ImageUtils26;
import IppUtils26.Ippcc;
import :DataType;
import :Reflect;

export namespace IppUtils26 {

// The function that does the pixel work; for Resize, the linear one stands for
// the whole family
template <ImageUtils26::Transform Op, IppData T, int N>
consteval std::meta::info geometryFunction() {
  using enum ImageUtils26::Transform;
  const std::string_view op =
      Op == Resize ? "ResizeLinear"
      : Op == MirrorLeftRight || Op == MirrorUpDown || Op == Rotate180
          ? "Mirror"
          : "Transpose";
  return findFunction(
      ImageUtils26::transformName("ippi", op, ComponentName<T>, N, ""));
}

}  // namespace IppUtils26

// Negative statuses are errors, positive ones are warnings
namespace IppUtils26 {

inline std::expected<void, std::string> ippResult(IppStatus status) {
  if (status < 0)
    return std::unexpected{std::string{ippGetStatusString(status)}};
  return {};
}

}  // namespace IppUtils26

export namespace IppUtils26 {

// The spec and work buffers are allocated on every call
template <ImageUtils26::Interpolation I, IppData T, int N>
std::expected<void, std::string> resize(const T* src, int srcStep,
                                        IppiSize srcSize, T* dst, int dstStep,
                                        IppiSize dstSize) {
  using enum ImageUtils26::Interpolation;
  static constexpr std::string_view method =
      I == Nearest  ? "Nearest"
      : I == Linear ? "Linear"
      : I == Cubic  ? "Cubic"
      : I == Super  ? "Super"
                    : "Lanczos";
  static constexpr auto named = [](std::string_view op) consteval {
    return findFunction("ippiResize" + std::string{op} + "_" +
                        ComponentName<T>);
  };
  static constexpr auto getSize = named("GetSize");
  static constexpr auto init = named(std::string{method} + "Init");
  static constexpr auto getBufferSize = named("GetBufferSize");
  static constexpr auto run = findFunction(ImageUtils26::transformName(
      "ippi", std::string{"Resize"} + method, ComponentName<T>, N, ""));

  constexpr auto type = I == Nearest  ? ippNearest
                        : I == Linear ? ippLinear
                        : I == Cubic  ? ippCubic
                        : I == Super  ? ippSuper
                                      : ippLanczos;
  int specSize{}, initSize{}, workSize{};
  if (auto ok = ippResult(
          [:getSize:](srcSize, dstSize, type, 0, &specSize, &initSize));
      !ok)
    return ok;

  std::vector<Ipp8u> specMemory(specSize), initMemory(initSize);
  auto* spec = reinterpret_cast<IppiResizeSpec_32f*>(specMemory.data());

  IppStatus status{};
  if constexpr (I == Cubic)  // Catmull-Rom
    status = [:init:](srcSize, dstSize, 0.0f, 0.5f, spec, initMemory.data());
  else if constexpr (I == Lanczos)
    status = [:init:](srcSize, dstSize, 3, spec, initMemory.data());
  else
    status = [:init:](srcSize, dstSize, spec);
  if (auto ok = ippResult(status); !ok) return ok;

  if (auto ok = ippResult([:getBufferSize:](spec, dstSize, N, &workSize)); !ok)
    return ok;
  std::vector<Ipp8u> work(workSize);

  if constexpr (I == Nearest || I == Super)  // these take no border
    return ippResult([:run:](src, srcStep, dst, dstStep, IppiPoint{0, 0},
                             dstSize, spec, work.data()));
  else
    return ippResult([:run:](src, srcStep, dst, dstStep, IppiPoint{0, 0},
                             dstSize, ippBorderRepl, nullptr, spec,
                             work.data()));
}

}  // namespace IppUtils26

export namespace ImageUtils26 {

template <>
struct GeometryTransformer<HostMemory> {
  template <Transform Op, typename T, int N>
  static constexpr bool supports = [] consteval {
    if constexpr (IppUtils26::IppData<T>)
      return IppUtils26::geometryFunction<Op, T, N>() != std::meta::info{};
    else
      return false;
  }();

  template <Transform Op, typename Src, typename Dst>
  static std::expected<void, std::string> apply(const Transformed<Op, Src>& t,
                                                Dst& dst) {
    using T = typename Dst::DataType;
    const Src& src = t.source;
    if (auto ok = checkTransform<Op>(src, dst); !ok) return ok;

    return withChannels(src, [&]<int N>() -> std::expected<void, std::string> {
      const IppiSize from{src.width().value, src.height().value};
      const IppiSize to{dst.width().value, dst.height().value};
      const T* in = src.ptr();
      T* out = dst.ptr();
      int inStep = pitchOf(src), outStep = pitchOf(dst);

      if constexpr (Op == Transform::Resize) {
        if (t.interpolation == Interpolation::Super &&
            (to.width > from.width || to.height > from.height))
          return std::unexpected{"transform: Super only shrinks"};
        switch (t.interpolation) {
          case Interpolation::Nearest:
            return IppUtils26::resize<Interpolation::Nearest, T, N>(
                in, inStep, from, out, outStep, to);
          case Interpolation::Linear:
            return IppUtils26::resize<Interpolation::Linear, T, N>(
                in, inStep, from, out, outStep, to);
          case Interpolation::Cubic:
            return IppUtils26::resize<Interpolation::Cubic, T, N>(
                in, inStep, from, out, outStep, to);
          case Interpolation::Lanczos:
            return IppUtils26::resize<Interpolation::Lanczos, T, N>(
                in, inStep, from, out, outStep, to);
          case Interpolation::Super:
            return IppUtils26::resize<Interpolation::Super, T, N>(
                in, inStep, from, out, outStep, to);
        }
        return std::unexpected{"transform: unknown interpolation"};
      } else {
        static constexpr auto function =
            IppUtils26::geometryFunction<Op, T, N>();
        // A quarter turn is a transpose with one image read bottom up
        if constexpr (Op == Transform::Rotate90) {
          in = reinterpret_cast<const T*>(
              reinterpret_cast<const std::byte*>(in) +
              std::ptrdiff_t{from.height - 1} * inStep);
          inStep = -inStep;
        } else if constexpr (Op == Transform::Rotate270) {
          out = reinterpret_cast<T*>(reinterpret_cast<std::byte*>(out) +
                                     std::ptrdiff_t{to.height - 1} * outStep);
          outStep = -outStep;
        }
        if constexpr (Op == Transform::MirrorLeftRight)
          return IppUtils26::ippResult(
              [:function:](in, inStep, out, outStep, from, ippAxsVertical));
        else if constexpr (Op == Transform::MirrorUpDown)
          return IppUtils26::ippResult(
              [:function:](in, inStep, out, outStep, from, ippAxsHorizontal));
        else if constexpr (Op == Transform::Rotate180)
          return IppUtils26::ippResult(
              [:function:](in, inStep, out, outStep, from, ippAxsBoth));
        else
          return IppUtils26::ippResult(
              [:function:](in, inStep, out, outStep, from));
      }
    });
  }
};

}  // namespace ImageUtils26
