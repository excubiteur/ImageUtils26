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

export module ImageUtils26:ColorConversion;

import std;
import :TypedValues;

export namespace ImageUtils26 {

// Enumerator names are the ones NPP and IPP use in their function names.
// RGBA and BGRA appear there as RGB or BGR, with AC4 or C4 in the suffix.
enum class ImageFormat {
  Unspecified,
  Gray,
  RGB, BGR, RGBA, BGRA,
  YUV, YCbCr, YCC, HLS, HSV, LUV, Lab, XYZ,
  // Packed 4:2:2, two channels per pixel
  YUV422, YCbCr422, YCrCb422, CbYCr422,
  // Planar: one plane per component
  RGBPlanar, BGRPlanar, RGBAPlanar, BGRAPlanar, YUVPlanar, YCbCrPlanar,
  HLSPlanar, YCoCgPlanar,
  YUV422Planar, YUV420Planar, YCbCr422Planar, YCbCr420Planar, YCbCr411Planar,
  YCrCb420Planar,
  // Semi-planar: luma plane and interleaved chroma plane
  NV12, NV21, YCbCr411SemiPlanar,
  P010,  // NV12 layout with 16 bit samples, the upper 10 bits used
  // Held by the buffer. Only a source can be converted from it.
  Runtime
};

constexpr bool isSemiPlanar(ImageFormat f) {
  using enum ImageFormat;
  return f == NV12 || f == NV21 || f == YCbCr411SemiPlanar || f == P010;
}
constexpr bool isPlanar(ImageFormat f) {
  return f >= ImageFormat::RGBPlanar && f < ImageFormat::Runtime;
}

// Components per pixel, 0 for Unspecified
constexpr int channelCount(ImageFormat format) {
  using enum ImageFormat;
  switch (format) {
    case Unspecified: case Runtime: return 0;
    case Gray: return 1;
    case RGBA: case BGRA: case RGBAPlanar: case BGRAPlanar: return 4;
    case YUV422: case YCbCr422: case YCrCb422: case CbYCr422: return 2;
    default: return 3;
  }
}

consteval bool formatMatches(ImageFormat format, auto channels) {
  if (format == ImageFormat::Runtime) return true;
  if constexpr (requires { channels.value; })
    return format == ImageFormat::Unspecified ||
           std::to_underlying(channels.value) + 1 == channelCount(format);
  else if constexpr (std::same_as<decltype(channels), Channels>)
    return format == ImageFormat::Unspecified ||
           std::to_underlying(channels) + 1 == channelCount(format);
  else
    return true;  // run time channels are checked on assignment
}

// Takes no space unless the format is a run time one
template <ImageFormat FormatV>
struct FormatHolder {
  constexpr FormatHolder() = default;
  constexpr explicit FormatHolder(ImageFormat) {}
  constexpr ImageFormat imageFormat() const { return FormatV; }
};

template <>
struct FormatHolder<ImageFormat::Runtime> {
  constexpr FormatHolder() = default;
  constexpr explicit FormatHolder(ImageFormat format) : m_format(format) {}
  constexpr ImageFormat imageFormat() const { return m_format; }

 private:
  ImageFormat m_format{ImageFormat::Unspecified};
};

constexpr Channels channelsOf(ImageFormat format) {
  return static_cast<Channels>(channelCount(format) - 1);
}

inline constexpr auto imageFormats = std::define_static_array(
    std::meta::enumerators_of(^^ImageFormat));

// How YUV pixels were encoded, for sources whose format does not say. A name
// without FullRange means studio (limited) range. Used on the device, for P010
// and for 8 bit NV12 and planar 4:2:0 to RGB or BGR.
enum class ColorSpace {
  Unspecified,
  BT601FullRange,
  BT709,
  BT2020,
  BT601,
  BT709FullRange,
  BT2020FullRange
};

// Rows give R, G, B (or B, G, R). The first three columns multiply Y, U (Cb)
// and V (Cr). The last holds the offsets of Y, U and V, in that order whatever
// the row order, added before multiplying. This is the layout of NPP's YUV to
// RGB colour twists.
using ColorTwist = std::array<std::array<float, 4>, 3>;

constexpr std::optional<ColorTwist> yuvToRgbTwist(ColorSpace space, bool bgr) {
  using enum ColorSpace;
  if (space == Unspecified) return std::nullopt;
  const bool full = space == BT601FullRange || space == BT709FullRange ||
                    space == BT2020FullRange;
  const bool bt601 = space == BT601 || space == BT601FullRange;
  const bool bt709 = space == BT709 || space == BT709FullRange;
  const double kr = bt601 ? 0.299 : bt709 ? 0.2126 : 0.2627;
  const double kb = bt601 ? 0.114 : bt709 ? 0.0722 : 0.0593;
  const double kg = 1 - kr - kb;
  const double y = full ? 1.0 : 255.0 / 219;
  const double c = full ? 1.0 : 255.0 / 224;
  const auto f = [](double v) { return static_cast<float>(v); };

  ColorTwist m{{{f(y), 0, f(2 * (1 - kr) * c), 0},
                {f(y), f(-2 * kb * (1 - kb) / kg * c),
                 f(-2 * kr * (1 - kr) / kg * c), 0},
                {f(y), f(2 * (1 - kb) * c), 0, 0}}};
  if (bgr) std::swap(m[0], m[2]);
  // Set after the swap: these belong to the inputs, not to the rows
  m[0][3] = full ? 0.f : -16.f;
  m[1][3] = m[2][3] = -128.f;
  return m;
}

// P010 alone may convert to a different sample type
template <ImageFormat From, typename SrcT, typename DstT>
constexpr bool sampleTypesFit =
    From == ImageFormat::P010
        ? std::same_as<SrcT, std::uint16_t> &&
              (std::same_as<DstT, std::uint8_t> ||
               std::same_as<DstT, std::uint16_t>)
        : std::same_as<SrcT, DstT>;

struct HostMemory {};
struct DeviceMemory {};

// Specialised by IppUtils26 (HostMemory) and NvUtils26 (DeviceMemory)
template <typename Memory>
struct ColorConverter;

constexpr std::string_view formatName(ImageFormat format) {
  template for (constexpr auto e : imageFormats)
    if (format == [:e:]) return std::meta::identifier_of(e);
  return "?";
}

// Whether any one format converts to To
template <typename Memory, ImageFormat To, typename T, bool Planar,
          typename SrcT>
consteval bool anySourceFor() {
  bool found = false;
  template for (constexpr auto e : imageFormats) {
    constexpr ImageFormat From = [:e:];
    if constexpr (From != ImageFormat::Unspecified &&
                  From != ImageFormat::Runtime && From != To &&
                  isPlanar(From) == Planar) {
      if constexpr (sampleTypesFit<From, SrcT, T>)
        if (ColorConverter<Memory>::template supports<From, To, T>)
          found = true;
    }
  }
  return found;
}

template <typename Dst, typename Src>
consteval bool colorConvertible() {
  using T = typename Dst::DataType;
  using Memory = typename Dst::Memory;
  constexpr ImageFormat From = Src::format, To = Dst::format;
  if constexpr (To == ImageFormat::Unspecified || To == ImageFormat::Runtime ||
                From == ImageFormat::Unspecified || From == To)
    return false;
  else if constexpr (From == ImageFormat::Runtime)
    return anySourceFor<Memory, To, T, requires(const Src& s) { s.plane(0); },
                        std::remove_const_t<typename Src::DataType>>();
  else if constexpr (!sampleTypesFit<
                         From, std::remove_const_t<typename Src::DataType>, T>)
    return false;
  else
    return ColorConverter<Memory>::template supports<From, To, T>;
}

template <typename Dst, typename Src>
concept ColorConvertible =
    std::same_as<typename Dst::Memory, typename Src::Memory> &&
    colorConvertible<Dst, Src>();

template <typename Src, typename Dst>
std::expected<void, std::string> assignColor(const Src& src, Dst& dst) {
  using Converter = ColorConverter<typename Dst::Memory>;
  using T = typename Dst::DataType;
  constexpr ImageFormat To = Dst::format;
  if constexpr (Src::format != ImageFormat::Runtime) {
    return Converter::template convert<Src::format>(src, dst);
  } else {
    template for (constexpr auto e : imageFormats) {
      constexpr ImageFormat From = [:e:];
      if constexpr (From != ImageFormat::Unspecified &&
                    From != ImageFormat::Runtime &&
                    isPlanar(From) == requires { src.plane(0); }) {
        if (src.imageFormat() == From) {
          // Nothing to convert, so the pixels are copied
          using SrcT = std::remove_const_t<typename Src::DataType>;
          if constexpr (!sampleTypesFit<From, SrcT, T>)
            return std::unexpected{
                "colour conversion: sample type does not suit the format"};
          else if constexpr (From == To)
            return Converter::copy(src, dst);
          else if constexpr (Converter::template supports<From, To, T>)
            return Converter::template convert<From>(src, dst);
          else
            return std::unexpected{std::format(
                "colour conversion: none from {} to {}",
                std::meta::identifier_of(e), formatName(To))};
        }
      }
    }
    return std::unexpected{"colour conversion: source format is not set"};
  }
}

/////////////////////////////////////////////////////////////////
// The part of a conversion that NPP and IPP have in common

constexpr bool isRgbFamily(ImageFormat f) {
  using enum ImageFormat;
  return f == RGB || f == BGR || f == RGBA || f == BGRA;
}
constexpr bool isBgrOrder(ImageFormat f) {
  return f == ImageFormat::BGR || f == ImageFormat::BGRA;
}

consteval std::string_view libraryName(ImageFormat format) {
  using enum ImageFormat;
  if (format == RGBA) return "RGB";
  if (format == BGRA) return "BGR";
  template for (constexpr auto e : std::define_static_array(
                    std::meta::enumerators_of(^^ImageFormat)))
    if (format == [:e:]) return std::meta::identifier_of(e);
  return "";
}

// Function name without the library prefix, or "" if there is none
consteval std::string conversionName(ImageFormat from, ImageFormat to,
                                     std::string_view type) {
  const int n = channelCount(from), m = channelCount(to);
  const auto C = [](int c) { return std::string{'C', char('0' + c)}; };
  std::string suffix = n == m   ? C(n)
                       : n == 4 ? "AC4" + C(m)
                                : C(n) + C(m);
  suffix += "R";
  const auto with = [&](std::string op) {
    return op + "_" + std::string{type} + "_" + suffix;
  };

  if (isRgbFamily(from) && isRgbFamily(to)) {
    if (n == 4 && m == 3) suffix = "C4C3R";
    return with("SwapChannels");
  }
  if (to == ImageFormat::Gray) {
    if (!isRgbFamily(from)) return "";
    return with(isBgrOrder(from) ? "ColorToGray" : "RGBToGray");
  }
  // Dup into four channels would put the grey value into alpha
  if (from == ImageFormat::Gray)
    return isRgbFamily(to) && m == 3 ? with("Dup") : std::string{};

  return with(std::string{libraryName(from)} + "To" +
              std::string{libraryName(to)});
}

// call(args...) invokes the library function; it must be SFINAE friendly
template <ImageFormat From, ImageFormat To, typename T>
auto invokeConversion(const auto& call, const T* src, int srcStep, T* dst,
                      int dstStep, auto roi) {
  constexpr T opaque = std::is_floating_point_v<T>
                           ? T{1}
                           : std::numeric_limits<T>::max();
  if constexpr (isRgbFamily(From) && isRgbFamily(To)) {
    constexpr bool swapRB = isBgrOrder(From) != isBgrOrder(To);
    // Index 3 takes the source alpha, or the fill value if there is none
    const int order[4]{swapRB ? 2 : 0, 1, swapRB ? 0 : 2, 3};
    if constexpr (channelCount(From) == 3 && channelCount(To) == 4)
      return call(src, srcStep, dst, dstStep, roi, order, opaque);
    else
      return call(src, srcStep, dst, dstStep, roi, order);
  } else if constexpr (To == ImageFormat::Gray && isBgrOrder(From)) {
    const float coefficients[3]{0.114f, 0.587f, 0.299f};
    return call(src, srcStep, dst, dstStep, roi, coefficients);
  } else if constexpr (requires {
                         call(src, srcStep, dst, dstStep, roi);
                       }) {
    return call(src, srcStep, dst, dstStep, roi);
  } else {
    return call(src, srcStep, dst, dstStep, roi, opaque);
  }
}

// Row pitch: padded buffers report it, the others are tightly packed
constexpr int pitchOf(const auto& buffer) {
  if constexpr (requires { buffer.strideInBytes(); })
    return static_cast<int>(buffer.strideInBytes().value);
  else
    return static_cast<int>(buffer.rowSizeInBytes().value);
}

std::expected<void, std::string> checkShapes(const auto& src, const auto& dst) {
  const auto channels = [](const auto& b) {
    return std::to_underlying(b.channels()) + 1;
  };
  if (src.width() != dst.width() || src.height() != dst.height())
    return std::unexpected{"colour conversion: sizes differ"};
  if (channels(src) != channelCount(src.imageFormat()) ||
      channels(dst) != channelCount(dst.imageFormat()))
    return std::unexpected{"colour conversion: channels do not match format"};
  if ((channelCount(src.imageFormat()) == 2 ||
       channelCount(dst.imageFormat()) == 2) &&
      src.width().value % 2)
    return std::unexpected{"colour conversion: 4:2:2 needs an even width"};
  return {};
}

}  // namespace ImageUtils26
