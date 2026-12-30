// dst = src between buffers of different formats, with IPP
import std;
import ImageUtils26;
import IppUtils26;

using namespace ImageUtils26;
using enum ImageFormat;

template <ImageFormat F, typename T = std::uint8_t>
using Image = PitchedImageBufferAdaptor<
    T, FixedChannels<static_cast<Channels>(channelCount(F) - 1)>,
    RuntimeWidth{}, RuntimeHeight{}, RuntimeStrideInBytes{}, F>;

constexpr Width W{8};
constexpr Height H{4};
constexpr std::uint32_t Pitch = 40;  // padded rows
using Pixels = std::array<std::uint8_t, Pitch * H.value>;

template <ImageFormat F>
auto image(Pixels& p) {
  return Image<F>{p, p.size() ? Channels(channelCount(F) - 1) : Channels{}, W,
                  H, StrideInBytes{Pitch}};
}

int failures = 0;
void check(bool ok, std::string_view what) {
  if (!ok) {
    std::println("FAIL: {}", what);
    ++failures;
  }
}

// What must not compile
template <typename D, typename S>
concept Assignable = requires(D d, S s) { d = s; };
static_assert(Assignable<Image<BGR>, Image<RGB>>);
static_assert(!Assignable<Image<RGBA>, Image<Gray>>);
static_assert(!Assignable<Image<HSV>, Image<YUV>>);
static_assert(!Assignable<Image<BGR>, PitchedRgba>);  // Unspecified

int main() {
  Pixels in{}, out{};
  std::mt19937 random{1};
  for (auto& b : in) b = static_cast<std::uint8_t>(random());

  const auto forPixels = [](auto f) {
    for (std::size_t y = 0; y < H.value; ++y)
      for (std::size_t x = 0; x < W.value; ++x) f(y * Pitch, x);
  };

  auto rgb = image<RGB>(in);
  auto bgra = image<BGRA>(out);
  check((bgra = rgb).has_value(), "RGB to BGRA status");
  forPixels([&](auto row, auto x) {
    const auto* s = &in[row + 3 * x];
    const auto* d = &out[row + 4 * x];
    check(d[0] == s[2] && d[1] == s[1] && d[2] == s[0] && d[3] == 255,
          "RGB to BGRA");
  });

  const auto gray = [&](auto src, int n, int r, int b, std::string_view name) {
    auto dst = image<Gray>(out);
    check((dst = src).has_value(), name);
    forPixels([&](auto row, auto x) {
      const auto* s = &in[row + n * x];
      const double y = 0.299 * s[r] + 0.587 * s[1] + 0.114 * s[b];
      check(std::abs(out[row + x] - y) <= 1.0, name);
    });
  };
  gray(image<RGB>(in), 3, 0, 2, "RGB to Gray");
  gray(image<BGR>(in), 3, 2, 0, "BGR to Gray");
  gray(image<RGBA>(in), 4, 0, 2, "RGBA to Gray");
  gray(image<BGRA>(in), 4, 2, 0, "BGRA to Gray");

  auto grey = image<Gray>(in);
  auto bgr = image<BGR>(out);
  check((bgr = grey).has_value(), "Gray to BGR status");
  forPixels([&](auto row, auto x) {
    for (int c = 0; c < 3; ++c)
      check(out[row + 3 * x + c] == in[row + x], "Gray to BGR");
  });

  // Every supported 8 bit pair runs
  static constexpr auto formats =
      std::define_static_array(std::meta::enumerators_of(^^ImageFormat));
  int pairs = 0;
  template for (constexpr auto from : formats) {
    template for (constexpr auto to : formats) {
      constexpr ImageFormat F = [:from:], G = [:to:];
      if constexpr (F != Unspecified && G != Unspecified &&
                    F != Runtime && G != Runtime &&
                    !isPlanar(F) && !isPlanar(G)) {
        auto src = image<(channelCount(F) == 0 || isPlanar(F) ? Gray : F)>(in);
        auto dst = image<(channelCount(G) == 0 || isPlanar(G) ? Gray : G)>(out);
        if constexpr (requires { (dst = src).has_value(); }) {
          const auto result = dst = src;
          check(result.has_value(),
                std::format("{} to {}", std::meta::identifier_of(from),
                            std::meta::identifier_of(to)));
          std::println("{} -> {}", std::meta::identifier_of(from),
                       std::meta::identifier_of(to));
          ++pairs;
        }
      }
    }
  }

  // Run time errors
  Image<BGR> narrow{out, Channels::C3, Width{4}, H, StrideInBytes{Pitch}};
  check(!(narrow = rgb).has_value(), "size mismatch");

  std::println("{} pairs, {} failures", pairs, failures);
  return failures ? 1 : 0;
}
