// Colour spaces for 8 bit 4:2:0 sources, and Interpolation::Super. Needs a CUDA
// device.

#include <cuda_runtime.h>

import std;
import NvUtils26;

using namespace ImageUtils26;
using enum ImageFormat;

using Status = std::expected<void, std::string>;

constexpr Width width{16};
constexpr Height height{16};

// The forward equations of the standards, independent of the code under test
static std::array<std::uint8_t, 3> encode(ColorSpace space,
                                          std::array<int, 3> rgb) {
  using enum ColorSpace;
  const bool full = space == BT601FullRange || space == BT709FullRange ||
                    space == BT2020FullRange;
  const bool bt601 = space == BT601 || space == BT601FullRange;
  const bool bt709 = space == BT709 || space == BT709FullRange;
  const double kr = bt601 ? .299 : bt709 ? .2126 : .2627;
  const double kb = bt601 ? .114 : bt709 ? .0722 : .0593;
  const double r = rgb[0] / 255., g = rgb[1] / 255., b = rgb[2] / 255.;
  const double y = kr * r + (1 - kr - kb) * g + kb * b;
  const double u = (b - y) / (2 * (1 - kb)), v = (r - y) / (2 * (1 - kr));
  const auto code = [](double x) {
    return static_cast<std::uint8_t>(std::clamp(std::lround(x), 0L, 255L));
  };
  return {code(full ? 255 * y : 16 + 219 * y),
          code(128 + (full ? 255 : 224) * u),
          code(128 + (full ? 255 : 224) * v)};
}

template <ImageFormat From, ImageFormat To>
static Status convert(ColorSpace space, std::array<int, 3> rgb,
                      cudaStream_t stream) {
  const auto [y, u, v] = encode(space, rgb);
  std::vector<std::uint8_t> luma(16 * 16, y), first(8 * 8), second(8 * 8),
      pairs(16 * 8), out(16 * 16 * 3);
  std::ranges::fill(first, From == YCrCb420Planar ? v : u);
  std::ranges::fill(second, From == YCrCb420Planar ? u : v);
  for (int i = 0; i < 64; ++i) pairs[2 * i] = u, pairs[2 * i + 1] = v;

  const auto host = [&] {
    using View = PlanarImageBufferAdaptor<std::uint8_t, From>;
    if constexpr (From == NV12)
      return View{width, height,
                  {{luma, StrideInBytes{16}}, {pairs, StrideInBytes{16}}}};
    else
      return View{width, height,
                  {{luma, StrideInBytes{16}},
                   {first, StrideInBytes{8}},
                   {second, StrideInBytes{8}}}};
  }();
  auto source = NvUtils26::toDevice(host, stream);
  if (!source) return std::unexpected{source.error()};
  source->setColorSpace(space);

  NvUtils26::DeviceImageBuffer<std::uint8_t, FixedChannels<Channels::C3>,
                               RuntimeWidth{}, RuntimeHeight{},
                               NvUtils26::DefaultAllocator, To>
      device{Channels::C3, width, height, stream, stream};
  if (auto ok = device.state(); !ok) return ok;
  device.setConversionStream(stream);
  if (auto ok = (device = *source); !ok) return ok;
  if (auto r = device.toHost(std::span{out}, stream); !r)
    return std::unexpected{r.error()};
  if (auto ok = NvUtils26::checkResult(cudaStreamSynchronize(stream)); !ok)
    return ok;

  for (int c = 0; c < 3; ++c) {
    const int want = rgb[To == BGR ? 2 - c : c];
    if (std::abs(out[c] - want) > 3)
      return std::unexpected{std::format(
          "{} {} space {}: channel {} is {}, wanted {}", formatName(From),
          formatName(To), std::to_underlying(space), c, out[c], want)};
  }
  return {};
}

static Status colours(cudaStream_t stream) {
  using enum ColorSpace;
  for (auto space : {BT601, BT601FullRange, BT709, BT709FullRange, BT2020,
                     BT2020FullRange})
    for (std::array<int, 3> rgb :
         {std::array{200, 40, 40}, std::array{40, 200, 40},
          std::array{40, 40, 200}, std::array{90, 90, 90}})
      for (auto run : {convert<NV12, RGB>, convert<NV12, BGR>,
                       convert<YCbCr420Planar, RGB>,
                       convert<YCbCr420Planar, BGR>,
                       convert<YCrCb420Planar, RGB>})
        if (auto ok = run(space, rgb, stream); !ok) return ok;
  return {};
}

// One pixel checks have no detail left a quarter of the size: grey everywhere
static Status shrink(cudaStream_t stream) {
  using Grey = NvUtils26::DeviceImageBuffer<
      std::uint8_t, FixedChannels<Channels::C1>, RuntimeWidth{},
      RuntimeHeight{}, NvUtils26::DefaultAllocator, Gray>;
  std::vector<std::uint8_t> in(64 * 64), out(16 * 16);
  for (int y = 0; y < 64; ++y)
    for (int x = 0; x < 64; ++x) in[y * 64 + x] = (x + y) % 2 ? 255 : 0;

  Grey full{Channels::C1, Width{64}, Height{64}, stream, stream};
  Grey small{Channels::C1, width, height, stream, stream};
  if (auto ok = full.state(); !ok) return ok;
  if (auto ok = small.state(); !ok) return ok;
  full.setConversionStream(stream);
  small.setConversionStream(stream);
  if (auto ok = NvUtils26::checkResult(cudaMemcpyAsync(
          full.ptr(), in.data(), in.size(), cudaMemcpyHostToDevice, stream));
      !ok)
    return ok;
  if (auto ok = (small = resized(full, Interpolation::Super)); !ok) return ok;
  if (auto r = small.toHost(std::span{out}, stream); !r)
    return std::unexpected{r.error()};
  if (auto ok = NvUtils26::checkResult(cudaStreamSynchronize(stream)); !ok)
    return ok;
  if (!std::ranges::all_of(out, [](int v) { return v >= 126 && v <= 129; }))
    return std::unexpected{std::string{"Super did not average"}};
  if ((full = resized(small, Interpolation::Super)))
    return std::unexpected{std::string{"Super accepted an enlargement"}};
  return {};
}

int main() {
  const auto stream = NvUtils26::makeStream();
  const auto ok = stream ? colours(stream->get()).and_then([&] {
    return shrink(stream->get());
  })
                         : Status{std::unexpected{stream.error()}};
  std::println("{}", ok ? "ok" : ok.error());
  return ok ? 0 : 1;
}
