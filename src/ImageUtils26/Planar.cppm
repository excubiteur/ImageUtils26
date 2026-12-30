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

export module ImageUtils26:Planar;

import std;
import :TypedValues;
import :ColorConversion;
import :Transforms;
import :BufferBase;
import :Stitch;

export namespace ImageUtils26 {

template <typename T>
struct Plane {
  std::span<T> memory;
  StrideInBytes stride;
};

struct Subsampling {
  int x{1}, y{1};
};
constexpr Subsampling subsampling(ImageFormat f) {
  using enum ImageFormat;
  switch (f) {
    case YUV422Planar: case YCbCr422Planar: return {2, 1};
    case YUV420Planar: case YCbCr420Planar: case YCrCb420Planar:
    case NV12: case NV21: case P010: return {2, 2};
    case YCbCr411Planar: case YCbCr411SemiPlanar: return {4, 1};
    default: return {};
  }
}
constexpr int planeCount(ImageFormat f) {
  return isSemiPlanar(f) ? 2 : channelCount(f);
}

// Width and height of plane i, in samples (pairs for semi planar chroma)
constexpr std::pair<int, int> planeExtents(ImageFormat f, int i, int width,
                                           int height) {
  const bool chroma = i == 1 || i == 2;
  const auto [x, y] = chroma ? subsampling(f) : Subsampling{};
  return {width / x, height / y};
}

// What a back end needs to see of a single plane
template <typename T, typename MemoryT>
struct PlaneView {
  using DataType = std::remove_const_t<T>;
  using Memory = MemoryT;
  static constexpr ImageFormat format = ImageFormat::Unspecified;

  T* data;
  Width w;
  Height h;
  StrideInBytes stride;
  void* stream;

  T* ptr() const { return data; }
  Width width() const { return w; }
  Height height() const { return h; }
  StrideInBytes strideInBytes() const { return stride; }
  Channels channels() const { return Channels::C1; }
  ImageFormat imageFormat() const { return format; }
  void* conversionStream() const { return stream; }
};

// Temporary planes and the splitting of chroma pairs. Specialised by
// IppUtils26 (HostMemory) and NvUtils26 (DeviceMemory)
template <typename Memory>
struct PlaneScratch;

// Turning these a quarter swaps which way the chroma is halved, so it has to be
// resampled
constexpr bool resamplesChroma(ImageFormat f, Transform op) {
  return swapsExtents(op) && subsampling(f).x != subsampling(f).y;
}

template <typename Dst, typename Src, Transform Op>
consteval bool planarTransformable() {
  using T = typename Dst::DataType;
  using G = GeometryTransformer<typename Dst::Memory>;
  if constexpr (!G::template supports<Op, T, 1>)
    return false;
  else if constexpr (resamplesChroma(Dst::format, Op))
    return G::template supports<Transform::Resize, T, 1>;
  else
    return true;
}

template <typename Dst, typename Src, Transform Op>
concept PlanarTransformable =
    requires(const Src& s) { s.plane(0); } &&
    std::same_as<typename Dst::Memory, typename Src::Memory> &&
    std::same_as<typename Dst::DataType,
                 std::remove_const_t<typename Src::DataType>> &&
    isPlanar(Dst::format) &&
    (Src::format == ImageFormat::Runtime || Src::format == Dst::format) &&
    planarTransformable<Dst, Src, Op>();

std::expected<void, std::string> checkPlanes(const auto& image) {
  using T = typename std::remove_cvref_t<decltype(image)>::DataType;
  const ImageFormat f = image.imageFormat();
  if (!isPlanar(f))
    return std::unexpected{"planar image: format is not set"};
  const auto [x, y] = subsampling(f);
  const int width = image.width().value, height = image.height().value;
  if (width % x || height % y)
    return std::unexpected{"planar image: size does not suit the subsampling"};
  for (int i = 0; i < planeCount(f); ++i) {
    auto [w, h] = planeExtents(f, i, width, height);
    if (isSemiPlanar(f) && i == 1) w *= 2;
    const auto& plane = image.plane(i);
    const std::size_t row = std::size_t(w) * sizeof(T);
    if (!h || plane.stride.value < row ||
        plane.memory.size_bytes() <
            std::size_t{plane.stride.value} * (h - 1) + row)
      return std::unexpected{"planar image: a plane is missing or too small"};
  }
  return {};
}

// Applies Op to one component held in a plane of its own
template <Transform Op, typename T, typename Memory>
std::expected<void, std::string> transformPlane(
    const PlaneView<const T, Memory>& from, PlaneView<T, Memory>& to,
    Interpolation how) {
  return GeometryTransformer<Memory>::apply(
      Transformed<Op, PlaneView<const T, Memory>>{from, how}, to);
}

// As transformPlane, then brings the result to the subsampling of the format
template <ImageFormat F, Transform Op, typename T, typename Memory>
std::expected<void, std::string> transformChroma(
    const PlaneView<const T, Memory>& from, PlaneView<T, Memory>& to,
    Interpolation how) {
  if constexpr (!resamplesChroma(F, Op)) {
    return transformPlane<Op>(from, to, how);
  } else {
    const int width = from.h.value, height = from.w.value;
    auto memory = PlaneScratch<Memory>::allocate(
        std::size_t(width) * height * sizeof(T), to.stream);
    if (!memory) return std::unexpected{memory.error()};
    PlaneView<T, Memory> turned{
        reinterpret_cast<T*>(memory->get()), Width{std::uint16_t(width)},
        Height{std::uint16_t(height)},
        StrideInBytes{std::uint32_t(width * sizeof(T))}, to.stream};
    if (auto ok = transformPlane<Op>(from, turned, how); !ok) return ok;
    const PlaneView<const T, Memory> source{turned.data, turned.w, turned.h,
                                            turned.stride, to.stream};
    return transformPlane<Transform::Resize>(source, to, how);
  }
}

template <typename Memory, Transform Op, typename Src, typename Dst>
std::expected<void, std::string> transformPlanes(
    const Transformed<Op, Src>& t, Dst& dst) {
  using T = typename Dst::DataType;
  using Scratch = PlaneScratch<Memory>;
  constexpr ImageFormat format = Dst::format;
  const Src& src = t.source;
  if (src.imageFormat() != format)
    return std::unexpected{"transform: formats differ"};
  if (auto ok = checkPlanes(src); !ok) return ok;
  if (auto ok = checkPlanes(dst); !ok) return ok;
  if constexpr (Op != Transform::Resize) {
    const int w = swapsExtents(Op) ? src.height().value : src.width().value;
    const int h = swapsExtents(Op) ? src.width().value : src.height().value;
    if (dst.width().value != w || dst.height().value != h)
      return std::unexpected{"transform: destination size is wrong"};
  }
  void* const stream = dst.conversionStream();

  const auto view = [stream]<typename U>(auto* data, std::pair<int, int> size,
                                         StrideInBytes stride) {
    return PlaneView<U, Memory>{reinterpret_cast<U*>(data),
                                Width{std::uint16_t(size.first)},
                                Height{std::uint16_t(size.second)}, stride,
                                stream};
  };
  const auto sourceSize = [&](int i) {
    return planeExtents(format, i, src.width().value, src.height().value);
  };
  const auto targetSize = [&](int i) {
    return planeExtents(format, i, dst.width().value, dst.height().value);
  };
  const auto source = [&]<typename U>(int i) {
    return view.template operator()<const U>(src.plane(i).memory.data(),
                                             sourceSize(i), src.plane(i).stride);
  };
  const auto target = [&]<typename U>(int i) {
    return view.template operator()<U>(dst.plane(i).memory.data(),
                                       targetSize(i), dst.plane(i).stride);
  };

  if constexpr (!isSemiPlanar(format)) {
    for (int i = 0; i < planeCount(format); ++i) {
      const auto from = source.template operator()<T>(i);
      auto to = target.template operator()<T>(i);
      auto ok = i == 1 || i == 2
                    ? transformChroma<format, Op>(from, to, t.interpolation)
                    : transformPlane<Op>(from, to, t.interpolation);
      if (!ok) return ok;
    }
    return {};
  } else {
    {
      const auto from = source.template operator()<T>(0);
      auto to = target.template operator()<T>(0);
      if (auto ok = transformPlane<Op>(from, to, t.interpolation); !ok)
        return ok;
    }
    // An exact move of 8 bit pairs can treat each pair as one 16 bit pixel
    if constexpr (std::same_as<T, std::uint8_t> && Op != Transform::Resize &&
                  !resamplesChroma(format, Op)) {
      const auto from = source.template operator()<std::uint16_t>(1);
      auto to = target.template operator()<std::uint16_t>(1);
      return transformPlane<Op>(from, to, t.interpolation);
    } else {
      // Otherwise the pairs are split, handled as two planes and merged again
      const auto [sw, sh] = sourceSize(1);
      const auto [dw, dh] = targetSize(1);
      const std::size_t in = std::size_t(sw) * sh * sizeof(T);
      const std::size_t out = std::size_t(dw) * dh * sizeof(T);
      auto memory = Scratch::allocate(2 * (in + out), stream);
      if (!memory) return std::unexpected{memory.error()};
      std::byte* const base = memory->get();
      const std::array<std::byte*, 2> split{base, base + in};
      const std::array<std::byte*, 2> done{base + 2 * in, base + 2 * in + out};
      const StrideInBytes inStride{std::uint32_t(sw * sizeof(T))};
      const StrideInBytes outStride{std::uint32_t(dw * sizeof(T))};

      if (auto ok = Scratch::split(
              reinterpret_cast<const T*>(src.plane(1).memory.data()),
              int(src.plane(1).stride.value),
              reinterpret_cast<T*>(split[0]), reinterpret_cast<T*>(split[1]),
              int(inStride.value), sw, sh, stream);
          !ok)
        return ok;
      for (int i = 0; i < 2; ++i) {
        const auto from = view.template operator()<const T>(
            split[i], sourceSize(1), inStride);
        auto to = view.template operator()<T>(done[i], targetSize(1),
                                              outStride);
        if (auto ok =
                transformChroma<format, Op>(from, to, t.interpolation);
            !ok)
          return ok;
      }
      return Scratch::merge(
          reinterpret_cast<const T*>(done[0]),
          reinterpret_cast<const T*>(done[1]), int(outStride.value),
          reinterpret_cast<T*>(dst.plane(1).memory.data()),
          int(dst.plane(1).stride.value), dw, dh, stream);
    }
  }
}

// A non owning view of the planes, in the order the format names them
template <typename DataTypeT, ImageFormat FormatV,
          IsGeneralWidth auto WidthT = RuntimeWidth{},
          IsGeneralHeight auto HeightT = RuntimeHeight{},
          typename MemoryT = HostMemory>
class PlanarImageBufferAdaptor : public FormatHolder<FormatV>,
                                 private Extent<Width, RuntimeWidth, WidthT>,
                                 private Extent<Height, RuntimeHeight, HeightT> {
  static_assert(isPlanar(FormatV) || FormatV == ImageFormat::Runtime);
  static_assert(FormatV != ImageFormat::P010 ||
                    std::same_as<std::remove_const_t<DataTypeT>, std::uint16_t>,
                "P010 samples are 16 bit");

 public:
  static constexpr ImageFormat format = FormatV;
  using DataType = DataTypeT;
  using Memory = MemoryT;

  PlanarImageBufferAdaptor(const auto& width, const auto& height,
                           std::initializer_list<Plane<DataTypeT>> planes)
      : Extent<Width, RuntimeWidth, WidthT>(width), Extent<Height, RuntimeHeight, HeightT>(height) {
    std::ranges::copy(planes | std::views::take(4), m_planes.begin());
  }
  PlanarImageBufferAdaptor(ImageFormat runtimeFormat, const auto& width,
                           const auto& height,
                           std::initializer_list<Plane<DataTypeT>> planes)
    requires(FormatV == ImageFormat::Runtime)
      : FormatHolder<FormatV>(runtimeFormat),
        Extent<Width, RuntimeWidth, WidthT>(width),
        Extent<Height, RuntimeHeight, HeightT>(height) {
    std::ranges::copy(planes | std::views::take(4), m_planes.begin());
  }

  constexpr Width width() const {
    return Extent<Width, RuntimeWidth, WidthT>::get();
  }
  constexpr Height height() const {
    return Extent<Height, RuntimeHeight, HeightT>::get();
  }
  const Plane<DataTypeT>& plane(int i) const { return m_planes[i]; }

  // How the samples are encoded. Only P010 conversions need it.
  void setColorSpace(ColorSpace space) { m_colorSpace = space; }
  ColorSpace colorSpace() const { return m_colorSpace; }

  // Device memory only: a cudaStream_t for the NPP calls
  void setConversionStream(void* stream) { m_stream = stream; }
  void* conversionStream() const { return m_stream; }

  template <typename Src, typename M = Memory>
    requires ColorConvertible<PlanarImageBufferAdaptor, Src>
  std::expected<void, std::string> operator=(const Src& src) {
    return assignColor(src, *this);
  }
  template <Transform Op, typename Src, typename M = Memory>
    requires PlanarTransformable<PlanarImageBufferAdaptor, Src, Op>
  std::expected<void, std::string> operator=(const Transformed<Op, Src>& t) {
    return transformPlanes<M>(t, *this);
  }
  // Gathers host images into this buffer
  template <typename Host, typename M = Memory>
    requires Stitchable<PlanarImageBufferAdaptor, std::remove_const_t<Host>>
  std::expected<void, std::string> operator=(
      const Stitched<Host>& from) {
    return StitchCopier<M>::toDevice(from.images, *this, from.columns);
  }

 protected:
  void setPlane(int i, Plane<DataTypeT> plane) { m_planes[i] = plane; }

 private:
  std::array<Plane<DataTypeT>, 4> m_planes{};
  void* m_stream{};
  ColorSpace m_colorSpace{ColorSpace::Unspecified};
};

/////////////////////////////////////////////////////////////////
// Colour and layout conversion

// The names a library gives the format
consteval std::vector<std::string> libraryStems(std::string_view prefix,
                                                ImageFormat f) {
  using enum ImageFormat;
  using Names = std::vector<std::string>;
  switch (f) {
    case RGB: case RGBA: case RGBPlanar: case RGBAPlanar: return Names{"RGB"};
    case BGR: case BGRA: case BGRPlanar: case BGRAPlanar: return Names{"BGR"};
    case NV12:
      return prefix == "nppi" ? Names{"NV12", "YCbCr420"} : Names{"YCbCr420"};
    case NV21: return prefix == "nppi" ? Names{"NV21"} : Names{"YCrCb420"};
    case YCbCr411SemiPlanar: return Names{"YCbCr411"};
    default: {
      std::string name{formatName(f)};
      if (name.ends_with("Planar")) name.resize(name.size() - 6);
      return Names{name};
    }
  }
}

// Formats of one family differ in layout and component order only
consteval std::string family(ImageFormat f) {
  using enum ImageFormat;
  if (f == NV12 || f == NV21 || f == YCrCb420Planar) return "YCbCr420";
  const auto name = libraryStems("ippi", f).front();
  return name == "BGR" ? std::string{"RGB"} : name;
}

// order[i] is the component that the i th plane or channel holds
constexpr std::array<int, 4> componentOrder(ImageFormat f) {
  using enum ImageFormat;
  switch (f) {
    case BGR: case BGRA: case BGRPlanar: case BGRAPlanar: return {2, 1, 0, 3};
    case NV21: case YCrCb420Planar: return {0, 2, 1, 3};
    default: return {0, 1, 2, 3};
  }
}

consteval std::vector<std::string> suffixTokens(ImageFormat f, bool source) {
  using enum ImageFormat;
  using Names = std::vector<std::string>;
  if (f == RGBAPlanar || f == BGRAPlanar) return Names{"AP4", "P4"};
  if (isPlanar(f)) return Names{isSemiPlanar(f) ? "P2" : "P3"};
  if (channelCount(f) == 4)
    return source ? Names{"AC4", "C4"} : Names{"C4", "AC4"};
  return Names{std::string{'C', char('0' + channelCount(f))}};
}

// A function to try, and whether it only rearranges (planes get reordered)
struct Candidate {
  std::string name;
  bool layoutOnly;
};

consteval std::vector<Candidate> planarCandidates(std::string_view prefix,
                                                  ImageFormat from,
                                                  ImageFormat to,
                                                  std::string_view type,
                                                  std::string_view postfix) {
  std::vector<Candidate> found;
  const auto add = [&](std::string op, bool layoutOnly) {
    for (const auto& s : suffixTokens(from, true))
      for (const auto& d : suffixTokens(to, false))
        found.push_back({std::string{prefix} + op + "_" + std::string{type} +
                             "_" + (s == d ? s : s + d) + "R" +
                             std::string{postfix},
                         layoutOnly});
  };
  if (family(from) == family(to)) {
    if (subsampling(from).x == 1 && channelCount(from) != 2 &&
        channelCount(from) == channelCount(to))
      add("Copy", true);
    add(family(to), true);
  }
  for (const auto& s : libraryStems(prefix, from))
    for (const auto& d : libraryStems(prefix, to)) add(s + "To" + d, false);
  return found;
}

// The same planes under another name, in another order. A library that lacks
// a function for one may have it for the other.
constexpr ImageFormat twin(ImageFormat f) {
  using enum ImageFormat;
  switch (f) {
    case RGBPlanar: return BGRPlanar;
    case BGRPlanar: return RGBPlanar;
    case RGBAPlanar: return BGRAPlanar;
    case BGRAPlanar: return RGBAPlanar;
    case YCbCr420Planar: return YCrCb420Planar;
    case YCrCb420Planar: return YCbCr420Planar;
    default: return f;
  }
}

// Two planar formats of one family with the same planes only need copying
constexpr bool samePlanes(ImageFormat a, ImageFormat b) {
  using enum ImageFormat;
  const auto pair = [&](ImageFormat x, ImageFormat y) {
    return (a == x && b == y) || (a == y && b == x);
  };
  return a == b || pair(RGBPlanar, BGRPlanar) ||
         pair(RGBAPlanar, BGRAPlanar) || pair(YCbCr420Planar, YCrCb420Planar);
}

// Where From keeps the component that To has at position i
constexpr int matching(ImageFormat from, ImageFormat to, int i) {
  const auto want = componentOrder(to)[i];
  const auto have = componentOrder(from);
  return static_cast<int>(std::ranges::find(have, want) - have.begin());
}

// Copies plane by plane
std::expected<void, std::string> forEachPlane(const auto& src, const auto& dst,
                                              auto copyPlane) {
  if (auto ok = checkPlanes(src); !ok) return ok;
  if (auto ok = checkPlanes(dst); !ok) return ok;
  if (src.width() != dst.width() || src.height() != dst.height())
    return std::unexpected{"colour conversion: sizes differ"};
  using T = typename std::remove_cvref_t<decltype(dst)>::DataType;
  const ImageFormat to = dst.imageFormat();
  for (int i = 0; i < planeCount(to); ++i) {
    auto [w, h] = planeExtents(to, i, dst.width().value, dst.height().value);
    if (isSemiPlanar(to) && i == 1) w *= 2;
    const auto& in = src.plane(matching(src.imageFormat(), to, i));
    const auto& out = dst.plane(i);
    if (auto ok = copyPlane(in.memory.data(), int(in.stride.value),
                            out.memory.data(), int(out.stride.value),
                            std::size_t(w) * sizeof(T), std::size_t(h));
        !ok)
      return ok;
  }
  return {};
}

// The ways a side of a conversion may be passed, as tuples of arguments
template <ImageFormat F, typename T, int Shape>
auto sideArguments(auto& image, const std::array<int, 4>& order,
                   T** pointers, int* steps) {
  if constexpr (!isPlanar(F)) {
    return std::tuple{static_cast<T*>(image.ptr()), pitchOf(image)};
  } else {
    constexpr int n = planeCount(F);
    for (int i = 0; i < n; ++i) {
      pointers[i] = image.plane(order[i]).memory.data();
      steps[i] = int(image.plane(order[i]).stride.value);
    }
    if constexpr (Shape == 0)
      return std::tuple{pointers, static_cast<int*>(steps)};
    else if constexpr (Shape == 1)
      return std::tuple{pointers, int{steps[0]}};
    else if constexpr (n == 2)
      return std::tuple{static_cast<T*>(pointers[0]), int{steps[0]},
                        static_cast<T*>(pointers[1]), int{steps[1]}};
    else
      return std::tuple{static_cast<T*>(pointers[0]), int{steps[0]},
                        static_cast<T*>(pointers[1]), int{steps[1]},
                        static_cast<T*>(pointers[2]), int{steps[2]}};
  }
}

// call(args...) invokes the library function; it must be SFINAE friendly
// From and To are the formats the function is written for; the buffers may hold
// their twins
template <ImageFormat From, ImageFormat To, bool LayoutOnly, typename Status,
          typename T, typename Src>
std::expected<Status, std::string> invokePlanar(const auto& call,
                                                const Src& src, auto& dst,
                                                auto roi) {
  if constexpr (isPlanar(From))
    if (auto ok = checkPlanes(src); !ok) return std::unexpected{ok.error()};
  if constexpr (isPlanar(To))
    if (auto ok = checkPlanes(dst); !ok) return std::unexpected{ok.error()};
  if (src.width() != dst.width() || src.height() != dst.height())
    return std::unexpected{"colour conversion: sizes differ"};
  constexpr int x = std::max({subsampling(From).x, subsampling(To).x,
                              channelCount(From) == 2 || channelCount(To) == 2
                                  ? 2
                                  : 1});
  constexpr int y = std::max(subsampling(From).y, subsampling(To).y);
  if (src.width().value % x || src.height().value % y)
    return std::unexpected{
        "colour conversion: size does not suit the subsampling"};

  // To rearrange, the planar side is put into the other side's order
  std::array<int, 4> in{0, 1, 2, 3}, out{0, 1, 2, 3};
  if constexpr (LayoutOnly)
    for (int i = 0; i < 4; ++i) {
      if constexpr (isPlanar(From) && !(isSemiPlanar(From) && isPlanar(To)))
        in[i] = matching(From, To, i);
      else if constexpr (isPlanar(To))
        out[i] = matching(To, From, i);
    }

  const ImageFormat actualFrom = src.imageFormat();
  const ImageFormat actualTo = dst.imageFormat();
  for (int i = 0; i < 4; ++i) {
    if constexpr (isPlanar(From)) in[i] = matching(actualFrom, From, in[i]);
    if constexpr (isPlanar(To)) out[i] = matching(actualTo, To, out[i]);
  }

  constexpr T opaque = std::is_floating_point_v<T>
                           ? T{1}
                           : std::numeric_limits<T>::max();
  using S = std::remove_const_t<typename Src::DataType>;
  const S* from[4]{};
  T* to[4]{};
  int fromSteps[4]{}, toSteps[4]{};
  std::optional<std::expected<Status, std::string>> result;
  const auto equal = [](const int* s, int n) {
    return std::all_of(s, s + n, [s](int v) { return v == s[0]; });
  };
  const auto attempt = [&]<int Sh, int D>() {
    if (result) return;
    auto args = std::tuple_cat(
        sideArguments<From, const S, Sh>(src, in, from, fromSteps),
        sideArguments<To, T, D>(dst, out, to, toSteps), std::tuple{roi});
    auto withAlpha = std::tuple_cat(args, std::tuple{opaque});
    // std::apply is not SFINAE friendly, so unpack here
    const auto invoke = [&]<std::size_t... I>(const auto& all,
                                              std::index_sequence<I...>)
        -> decltype(call(std::get<I>(all)...)) {
      return call(std::get<I>(all)...);
    };
    constexpr auto n = std::tuple_size_v<decltype(args)>;
    constexpr std::make_index_sequence<n> some{};
    constexpr std::make_index_sequence<n + 1> more{};
    constexpr bool plain = requires { invoke(args, some); };
    constexpr bool filled = requires { invoke(withAlpha, more); };
    if constexpr (plain || filled) {
      if ((Sh == 1 && isPlanar(From) && !equal(fromSteps, planeCount(From))) ||
          (D == 1 && isPlanar(To) && !equal(toSteps, planeCount(To))))
        result = std::unexpected{
            std::string{"colour conversion: planes need one stride"}};
      else if constexpr (plain)
        result = invoke(args, some);
      else
        result = invoke(withAlpha, more);
    }
  };
  template for (constexpr int s : {0, 1, 2}) {
    template for (constexpr int d : {0, 1, 2}) {
      attempt.template operator()<s, d>();
    }
  }
  if (!result)
    return std::unexpected{"colour conversion: unexpected signature"};
  return *result;
}

}  // namespace ImageUtils26
