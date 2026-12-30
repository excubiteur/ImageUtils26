// Planar and semi-planar formats, with IPP
import std;
import ImageUtils26;
import IppUtils26;

using namespace ImageUtils26;
using enum ImageFormat;

constexpr int W = 16, H = 8;

int failures = 0;
void check(bool ok, std::string_view what) {
  if (!ok) {
    std::println("FAIL: {}", what);
    ++failures;
  }
}

template <ImageFormat F>
using Planar = PlanarImageBufferAdaptor<std::uint8_t, F>;
template <ImageFormat F>
using Packed = PitchedImageBufferAdaptor<
    std::uint8_t, FixedChannels<channelsOf(F)>, RuntimeWidth{},
    RuntimeHeight{}, RuntimeStrideInBytes{}, F>;

// Storage for either kind. Equal strides of 80 suit every function.
struct Store {
  static constexpr int stride = 80;
  std::array<std::vector<std::uint8_t>, 4> data;
  Store() {
    for (auto& d : data) d.assign(stride * 32, 0);
  }
  void fill(unsigned seed) {
    std::mt19937 random{seed};
    for (auto& d : data)
      for (auto& b : d) b = static_cast<std::uint8_t>(random());
  }
  template <ImageFormat F>
  auto image(int w = W, int h = H) {
    const Width width{std::uint16_t(w)};
    const Height height{std::uint16_t(h)};
    const StrideInBytes s{stride};
    if constexpr (isPlanar(F))
      return Planar<F>{width, height,
                       {{data[0], s}, {data[1], s}, {data[2], s}, {data[3], s}}};
    else
      return Packed<F>{data[0], channelsOf(F), width, height, s};
  }
};

int main() {
  // Every supported pair that has a planar side runs
  static constexpr auto formats =
      std::define_static_array(std::meta::enumerators_of(^^ImageFormat));
  Store in, out;
  in.fill(1);
  int pairs = 0;
  std::set<std::string_view> covered;
  template for (constexpr auto from : formats) {
    template for (constexpr auto to : formats) {
      constexpr ImageFormat F = [:from:], G = [:to:];
      if constexpr ((isPlanar(F) || isPlanar(G)) && channelCount(F) &&
                    channelCount(G) && F != P010 && G != P010) {
        auto src = in.image<F>();
        auto dst = out.image<G>();
        if constexpr (requires { (dst = src).has_value(); }) {
          const auto result = dst = src;
          const auto a = std::meta::identifier_of(from);
          const auto b = std::meta::identifier_of(to);
          check(result.has_value(),
                std::format("{} to {}: {}", a, b,
                            result ? "" : result.error()));
          std::println("{} -> {}", a, b);
          if (isPlanar(F)) covered.insert(a);
          if (isPlanar(G)) covered.insert(b);
          ++pairs;
        }
      }
    }
  }
  template for (constexpr auto e : formats) {
    if (isPlanar([:e:]) && [:e:] != P010 && !covered.contains(std::meta::identifier_of(e)))
      check(false, std::format("no conversion for {}",
                               std::meta::identifier_of(e)));
  }

  const auto at = [](Store& s, int plane, int x, int y) {
    return s.data[plane][y * Store::stride + x];
  };

  {  // RGB <-> planes, including the swapped order
    Store planes, back;
    auto rgb = in.image<RGB>();
    auto p = planes.image<BGRPlanar>();
    check((p = rgb).has_value(), "RGB to BGRPlanar");
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x)
        for (int c = 0; c < 3; ++c)
          check(at(planes, c, x, y) == at(in, 0, 3 * x + 2 - c, y),
                "BGRPlanar pixels");
    auto bgr = back.image<BGR>();
    check((bgr = p).has_value(), "BGRPlanar to BGR");
    auto rgbOut = out.image<RGB>();
    check((rgbOut = p).has_value(), "BGRPlanar to RGB");
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < 3 * W; ++x) {
        check(at(out, 0, x, y) == at(in, 0, x, y), "back to RGB");
        check(at(back, 0, x, y) == at(planes, x % 3, x / 3, y),
              "planes to BGR");
      }
  }

  {  // NV12 and NV21 against I420 and YV12: only the arrangement differs
    Store p, nv12, nv21, yv12;
    auto src = in.image<YCbCr420Planar>();
    auto a = nv12.image<NV12>();
    auto b = nv21.image<NV21>();
    auto c = yv12.image<YCrCb420Planar>();
    check((a = src).has_value(), "I420 to NV12");
    check((b = src).has_value(), "I420 to NV21");
    check((c = src).has_value(), "I420 to YV12");
    for (int y = 0; y < H / 2; ++y)
      for (int x = 0; x < W / 2; ++x) {
        const auto cb = at(in, 1, x, y), cr = at(in, 2, x, y);
        check(at(nv12, 1, 2 * x, y) == cb && at(nv12, 1, 2 * x + 1, y) == cr,
              "NV12 chroma");
        check(at(nv21, 1, 2 * x, y) == cr && at(nv21, 1, 2 * x + 1, y) == cb,
              "NV21 chroma");
        check(at(yv12, 1, x, y) == cr && at(yv12, 2, x, y) == cb,
              "YV12 chroma");
      }
    for (auto* from : {&nv12, &nv21}) {
      Store back;
      auto dst = back.image<YCbCr420Planar>();
      if (from == &nv12) {
        auto s = from->image<NV12>();
        check((dst = s).has_value(), "NV12 to I420");
      } else {
        auto s = from->image<NV21>();
        check((dst = s).has_value(), "NV21 to I420");
      }
      for (int y = 0; y < H / 2; ++y)
        for (int x = 0; x < W / 2; ++x)
          check(at(back, 1, x, y) == at(in, 1, x, y) &&
                    at(back, 2, x, y) == at(in, 2, x, y),
                "round trip chroma");
    }
    // The same picture in any arrangement gives the same colours
    Store one, two, three, four;
    auto r1 = one.image<RGB>();
    auto r2 = two.image<RGB>();
    auto r3 = three.image<RGB>();
    auto r4 = four.image<RGB>();
    check((r1 = src).has_value() && (r2 = a).has_value() &&
              (r3 = b).has_value() && (r4 = c).has_value(),
          "4:2:0 to RGB");
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < 3 * W; ++x) {
        const int v = at(one, 0, x, y);
        for (auto* other : {&two, &three, &four})
          check(std::abs(v - at(*other, 0, x, y)) <= 2, "4:2:0 colours agree");
      }
  }

  {  // Geometry works plane by plane
    Store turned;
    auto src = in.image<YCbCr420Planar>();
    auto dst = turned.image<YCbCr420Planar>(H, W);
    check((dst = rotated<90>(src)).has_value(), "rotate I420");
    for (int p = 0; p < 3; ++p) {
      const int w = p ? W / 2 : W, h = p ? H / 2 : H;
      for (int y = 0; y < w; ++y)
        for (int x = 0; x < h; ++x)
          check(at(turned, p, x, y) == at(in, p, y, h - 1 - x), "I420 turned");
    }
    Store flipped;
    auto nv = in.image<NV12>();
    auto nvOut = flipped.image<NV12>();
    check((nvOut = mirrored<Mirror::LeftRight>(nv)).has_value(), "mirror NV12");
    for (int y = 0; y < H / 2; ++y)
      for (int x = 0; x < W; ++x)  // pairs keep their order
        check(at(flipped, 1, x, y) == at(in, 1, W - 2 - (x & ~1) + (x & 1), y),
              "NV12 mirrored");
    Store small;
    auto half = small.image<YCbCr420Planar>(8, 4);
    check((half = resized(src)).has_value(), "resize I420");
  }

  {  // Semi planar resize matches resizing the same picture held in planes
    for (auto how : {Interpolation::Nearest, Interpolation::Linear,
                     Interpolation::Cubic}) {
      Store nvIn, nvOut, planes, back;
      auto i420 = in.image<YCbCr420Planar>();
      auto nv = nvIn.image<NV12>();
      check((nv = i420).has_value(), "make NV12");
      auto nvSmall = nvOut.image<NV12>(10, 6);
      auto small = planes.image<YCbCr420Planar>(10, 6);
      check((nvSmall = resized(nv, how)).has_value(), "resize NV12");
      check((small = resized(i420, how)).has_value(), "resize I420");
      auto unpacked = back.image<YCbCr420Planar>(10, 6);
      check((unpacked = nvSmall).has_value(), "unpack NV12");
      for (int p = 0; p < 3; ++p)
        check(back.data[p] == planes.data[p], "NV12 resize matches I420");
    }
  }

  {  // Quarter turns of 4:2:2 and 4:1:1 resample the chroma
    Store flat, turned;
    for (int p = 0; p < 3; ++p)
      std::ranges::fill(flat.data[p], std::uint8_t(40 + 50 * p));
    flat.data[0] = in.data[0];
    const auto turn = [&]<ImageFormat F>() {
      auto src = flat.image<F>();
      auto dst = turned.image<F>(H, W);
      check((dst = rotated<90>(src)).has_value(), "quarter turn");
      for (int y = 0; y < W; ++y)
        for (int x = 0; x < H; ++x)
          check(at(turned, 0, x, y) == at(flat, 0, y, H - 1 - x), "luma");
      check((dst = transposed(src, Interpolation::Nearest)).has_value(),
            "transpose");
      check(at(turned, 1, 0, 0) == 90 || isSemiPlanar(F), "flat chroma");
      if constexpr (isSemiPlanar(F))
        for (int x = 0; x < 2; ++x)
          check(at(turned, 1, x, 0) == 90, "flat pair");
    };
    turn.template operator()<YCbCr422Planar>();
    turn.template operator()<YCbCr411Planar>();
    turn.template operator()<YCbCr411SemiPlanar>();
  }

  {  // P010: 16 bit samples
    std::vector<std::uint16_t> y(W * H), uv(W * H / 2), y2(W * H),
        uv2(W * H / 2);
    for (std::size_t i = 0; i < y.size(); ++i) y[i] = std::uint16_t(i * 640);
    for (std::size_t i = 0; i < uv.size(); ++i)
      uv[i] = std::uint16_t(i * 960 + 64);
    using P = PlanarImageBufferAdaptor<std::uint16_t, P010>;
    const StrideInBytes row{W * 2};
    P src{Width{W}, Height{H}, {{y, row}, {uv, row}}};
    P dst{Width{W}, Height{H}, {{y2, row}, {uv2, row}}};
    check((dst = mirrored<Mirror::UpDown>(src)).has_value(), "mirror P010");
    for (int r = 0; r < H / 2; ++r)
      for (int x = 0; x < W; ++x)
        check(uv2[r * W + x] == uv[(H / 2 - 1 - r) * W + x], "P010 chroma");
    check((dst = resized(src, Interpolation::Nearest)).has_value(),
          "resize P010");
    check(y2 == y && uv2 == uv, "same size resize keeps P010");
  }

  {  // A source whose planar format is a run time value
    Store a, b;
    const StrideInBytes s{Store::stride};
    PlanarImageBufferAdaptor<const std::uint8_t, Runtime> src{
        YCbCr420Planar, Width{W}, Height{H},
        {{in.data[0], s}, {in.data[1], s}, {in.data[2], s}}};
    auto fixed = in.image<YCbCr420Planar>();
    auto r1 = a.image<RGB>();
    auto r2 = b.image<RGB>();
    check((r1 = src).has_value() && (r2 = fixed).has_value(), "run time source");
    check(a.data[0] == b.data[0], "run time source pixels");
    auto same = b.image<YCbCr420Planar>();
    check((same = src).has_value(), "run time copy");
  }

  {  // Errors
    Store s;
    auto src = in.image<RGB>(15, H);
    auto dst = s.image<YCbCr420Planar>(15, H);
    check(!(dst = src).has_value(), "odd width");
    Planar<RGBPlanar> missing{Width{W}, Height{H},
                              {{s.data[0], StrideInBytes{80}}}};
    auto rgb = in.image<RGB>();
    check(!(missing = rgb).has_value(), "missing planes");
  }

  std::println("{} pairs, {} failures", pairs, failures);
  return failures ? 1 : 0;
}
