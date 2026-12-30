// Tutorial 5: when the format is only known while running
//
// A decoder or a file header tells you the format. Use ImageFormat::Runtime on
// the SOURCE and pass the value in. The destination stays fixed, because it is
// the thing your own code needs to rely on.

import std;
import ImageUtils26;
import IppUtils26;

using namespace ImageUtils26;
using enum ImageFormat;

// Channels are a run time value too: they follow from the format. `const`
// because we only read it.
using AnySource = PitchedImageBufferAdaptor<
    const std::uint8_t, RuntimeChannels{}, RuntimeWidth{}, RuntimeHeight{},
    RuntimeStrideInBytes{}, Runtime>;

using Bgr = PitchedImageBufferAdaptor<
    std::uint8_t, FixedChannels<Channels::C3>, RuntimeWidth{}, RuntimeHeight{},
    RuntimeStrideInBytes{}, BGR>;

// One function that accepts whatever arrives
std::expected<void, std::string> toBgr(std::span<const std::uint8_t> pixels,
                                       ImageFormat format, Bgr& out) {
  const std::uint32_t stride = channelCount(format) * out.width().value;
  const AnySource source{pixels, format, out.width(), out.height(),
                         StrideInBytes{stride}};
  return out = source;  // the choice of IPP function is made here, at run time
}

int main() {
  std::array<std::uint8_t, 6> memory{};
  Bgr bgr{memory, Channels::C3, Width{2}, Height{1}, StrideInBytes{6}};

  const std::array<std::uint8_t, 6> rgb{10, 20, 30, 40, 50, 60};
  const std::array<std::uint8_t, 8> rgba{10, 20, 30, 255, 40, 50, 60, 255};
  const std::array<std::uint8_t, 2> gray{100, 200};

  const auto run = [&](std::string_view name,
                       std::span<const std::uint8_t> pixels,
                       ImageFormat format) {
    if (auto ok = toBgr(pixels, format, bgr))
      std::println("{:5}-> BGR {}", name, memory);
    else
      std::println("{:5}-> {}", name, ok.error());
  };
  run("RGB", rgb, RGB);
  run("RGBA", rgba, RGBA);
  run("Gray", gray, Gray);
  run("BGR", rgb, BGR);  // already BGR: the pixels are copied
  run("HSV", rgb, HSV);  // no such conversion: an error, not a compile failure
}
