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

export module NvUtils26:AssignGeometry;

import std;
export import ImageUtils26;
import NvUtils26.Nppi;
import :DataType;
import :NppError;
import :Reflect;
import :StreamContext;

export namespace NvUtils26 {

template <ImageUtils26::Transform Op, NppData T, int N>
consteval std::meta::info geometryFunction() {
  using enum ImageUtils26::Transform;
  const std::string_view op =
      Op == Resize      ? "Resize"
      : Op == Transpose ? "Transpose"
      : Op == Rotate90 || Op == Rotate270 ? "Rotate"
                                          : "Mirror";
  return findFunction(
      ImageUtils26::transformName("nppi", op, ComponentName<T>, N, "_Ctx"));
}

}  // namespace NvUtils26

export namespace ImageUtils26 {

template <>
struct GeometryTransformer<DeviceMemory> {
  template <Transform Op, typename T, int N>
  static constexpr bool supports = [] consteval {
    if constexpr (NvUtils26::NppData<T>)
      return NvUtils26::geometryFunction<Op, T, N>() != std::meta::info{};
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
      static constexpr auto function =
          NvUtils26::geometryFunction<Op, T, N>();
      if constexpr (function == std::meta::info{}) {
        return std::unexpected{"transform: no function for this channel count"};
      } else {
        auto context = NvUtils26::makeStreamContext(
            static_cast<cudaStream_t>(dst.conversionStream()));
        if (!context) return std::unexpected{context.error()};

        const NppiSize from{src.width().value, src.height().value};
        const NppiSize to{dst.width().value, dst.height().value};
        const NppiRect fromRect{0, 0, from.width, from.height};
        const NppiRect toRect{0, 0, to.width, to.height};
        const T* in = src.ptr();
        T* out = dst.ptr();
        const int inStep = pitchOf(src), outStep = pitchOf(dst);

        NppStatus status{};
        if constexpr (Op == Transform::Resize) {
          int mode{NPPI_INTER_LINEAR};
          if (t.interpolation == Interpolation::Super &&
              (to.width > from.width || to.height > from.height))
            return std::unexpected{"transform: Super only shrinks"};
          switch (t.interpolation) {
            case Interpolation::Nearest: mode = NPPI_INTER_NN; break;
            case Interpolation::Linear: break;
            case Interpolation::Cubic: mode = NPPI_INTER_CUBIC; break;
            case Interpolation::Lanczos: mode = NPPI_INTER_LANCZOS; break;
            case Interpolation::Super: mode = NPPI_INTER_SUPER; break;
          }
          status = [:function:](in, inStep, from, fromRect, out, outStep, to,
                                toRect, mode, *context);
        } else if constexpr (Op == Transform::Transpose) {
          status = [:function:](in, inStep, out, outStep, from, *context);
        } else if constexpr (Op == Transform::Rotate90 ||
                             Op == Transform::Rotate270) {
          // NPP rotates anticlockwise about the origin and then shifts
          constexpr bool clockwise = Op == Transform::Rotate90;
          status = [:function:](
              in, from, inStep, fromRect, out, outStep, toRect,
              clockwise ? -90.0 : 90.0, clockwise ? from.height - 1.0 : 0.0,
              clockwise ? 0.0 : from.width - 1.0, NPPI_INTER_NN, *context);
        } else {
          const auto axis = Op == Transform::MirrorLeftRight
                                ? NPP_VERTICAL_AXIS
                            : Op == Transform::MirrorUpDown
                                ? NPP_HORIZONTAL_AXIS
                                : NPP_BOTH_AXIS;
          status =
              [:function:](in, inStep, out, outStep, from, axis, *context);
        }
        return NvUtils26::checkStatus(status).transform([](auto&&) {});
      }
    });
  }
};

}  // namespace ImageUtils26
