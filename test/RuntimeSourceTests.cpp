// A source whose format, size and stride are known only at run time
import std;
import ImageUtils26;
import IppUtils26;

using namespace ImageUtils26;
using enum ImageFormat;

using Source = PitchedImageBufferAdaptor<
    const std::uint8_t, RuntimeChannels{}, RuntimeWidth{}, RuntimeHeight{},
    RuntimeStrideInBytes{}, Runtime>;
// Fixed size destination
using Bgr = PitchedImageBufferAdaptor<std::uint8_t, FixedChannels<Channels::C3>,
                                      FixedWidth<8>, FixedHeight<4>,
                                      RuntimeStrideInBytes{}, BGR>;

int failures = 0;
void check(bool ok, std::string_view what) {
  if (!ok) {
    std::println("FAIL: {}", what);
    ++failures;
  }
}

int main() {
  std::vector<std::uint8_t> in(40 * 4), out(32 * 4);
  for (std::size_t i = 0; i < in.size(); ++i)
    in[i] = static_cast<std::uint8_t>(i * 7);
  Bgr bgr{out, Channels::C3, Width{8}, Height{4}, StrideInBytes{32}};
  const auto source = [&](ImageFormat f, std::uint16_t w = 8) {
    return Source{in, f, Width{w}, Height{4}, StrideInBytes{40}};
  };
  // Every channel of the output against the channel expected from the input
  const auto pixels = [&](int n, std::array<int, 3> from,
                          std::string_view what) {
    for (int y = 0; y < 4; ++y)
      for (int x = 0; x < 8; ++x)
        for (int c = 0; c < 3; ++c)
          check(out[y * 32 + x * 3 + c] == in[y * 40 + x * n + from[c]], what);
  };

  check((bgr = source(RGB)).has_value(), "RGB status");
  pixels(3, {2, 1, 0}, "RGB");
  check((bgr = source(BGR)).has_value(), "BGR status");
  pixels(3, {0, 1, 2}, "BGR copy");
  check((bgr = source(RGBA)).has_value(), "RGBA status");
  pixels(4, {2, 1, 0}, "RGBA");
  check((bgr = source(Gray)).has_value(), "Gray status");
  pixels(1, {0, 0, 0}, "Gray");

  const auto none = bgr = source(HSV);
  check(!none && none.error() == "colour conversion: none from HSV to BGR",
        "unsupported pair");
  check(!(bgr = source(Unspecified)).has_value(), "unset format");
  check(!(bgr = source(RGB, 6)).has_value(), "size mismatch");

  // Geometry: formats have to agree
  auto same = source(BGR);
  check((bgr = mirrored<Mirror::UpDown>(same)).has_value(), "mirror status");
  check(out[0] == in[3 * 40], "mirror pixel");
  auto other = source(RGB);
  check(!(bgr = mirrored<Mirror::UpDown>(other)).has_value(), "format differs");
  auto larger = Source{in, BGR, Width{13}, Height{4}, StrideInBytes{40}};
  check((bgr = resized(larger)).has_value(), "resize");

  std::println("{} failures", failures);
  return failures ? 1 : 0;
}
