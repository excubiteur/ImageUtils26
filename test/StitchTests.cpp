// Host images stitched into one device buffer and back. Needs a CUDA device.
import std;
import NvUtils26;

using namespace ImageUtils26;
using enum ImageFormat;

int failures = 0;
void check(bool ok, std::string_view what) {
  if (!ok) {
    std::println("FAIL: {}", what);
    ++failures;
  }
}

constexpr int W = 8, H = 4, N = 5;

using Host = PitchedImageBufferAdaptor<
    std::uint8_t, FixedChannels<Channels::C3>, RuntimeWidth{}, RuntimeHeight{},
    RuntimeStrideInBytes{}, RGB>;
using Device = NvUtils26::DeviceImageBuffer<
    std::uint8_t, FixedChannels<Channels::C3>, RuntimeWidth{}, RuntimeHeight{},
    NvUtils26::DefaultAllocator, RGB>;

void interleaved(int columns) {
  constexpr int stride = 3 * W + 5;  // padded host rows
  std::vector<std::vector<std::uint8_t>> in(N), out(N);
  std::vector<Host> from, to;
  for (int n = 0; n < N; ++n) {
    in[n].resize(stride * H);
    out[n].resize(stride * H, 0);
    for (std::size_t i = 0; i < in[n].size(); ++i)
      in[n][i] = static_cast<std::uint8_t>(n * 50 + i);
    for (auto [list, memory] : {std::pair{&from, &in[n]}, {&to, &out[n]}})
      list->push_back(Host{*memory, Channels::C3, Width{W}, Height{H},
                           StrideInBytes{stride}});
  }
  const int rows = (N + columns - 1) / columns;
  Device device{Channels::C3, Width{std::uint16_t(columns * W)},
                Height{std::uint16_t(rows * H)}};
  check((device = stitched(from, columns)).has_value(), "stitch");

  // Each tile is where it should be
  std::vector<std::uint8_t> whole(columns * W * 3 * rows * H);
  check(device.toHost(whole).has_value(), "read back");
  for (int n = 0; n < N; ++n)
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < 3 * W; ++x)
        check(whole[(n / columns * H + y) * columns * W * 3 +
                    n % columns * W * 3 + x] == in[n][y * stride + x],
              "tile position");

  check((stitched(to, columns) = device).has_value(), "split");
  for (int n = 0; n < N; ++n)
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < stride; ++x)  // padding is not written
        check(out[n][y * stride + x] == (x < 3 * W ? in[n][y * stride + x] : 0),
              "round trip");

  Device wrong{Channels::C3, Width{W}, Height{H}};
  check(!(wrong = stitched(from, columns)).has_value(), "wrong size");
}

template <ImageFormat F>
void planar(int columns) {
  using View = PlanarImageBufferAdaptor<std::uint8_t, F>;
  const StrideInBytes stride{W + 3};
  std::vector<std::array<std::vector<std::uint8_t>, 3>> in(N), out(N);
  std::vector<View> from, to;
  for (int n = 0; n < N; ++n) {
    for (int p = 0; p < 3; ++p) {
      in[n][p].resize(stride.value * H);
      out[n][p].resize(stride.value * H, 0);
      for (std::size_t i = 0; i < in[n][p].size(); ++i)
        in[n][p][i] = static_cast<std::uint8_t>(n * 50 + p * 17 + i);
    }
    for (auto [list, m] : {std::pair{&from, &in[n]}, {&to, &out[n]}})
      list->push_back(View{Width{W}, Height{H},
                           {{(*m)[0], stride},
                            {(*m)[1], stride},
                            {(*m)[2], stride}}});
  }
  const int rows = (N + columns - 1) / columns;
  NvUtils26::DevicePlanarImageBuffer<std::uint8_t, F> device{
      Width{std::uint16_t(columns * W)}, Height{std::uint16_t(rows * H)}};
  check((device = stitched(from, columns)).has_value(), "stitch planes");
  check((stitched(to, columns) = device).has_value(), "split planes");
  for (int n = 0; n < N; ++n)
    for (int p = 0; p < planeCount(F); ++p) {
      auto [w, h] = planeExtents(F, p, W, H);
      if (isSemiPlanar(F) && p) w *= 2;
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
          check(out[n][p][y * stride.value + x] ==
                    in[n][p][y * stride.value + x],
                "plane round trip");
    }
}

// Owning host buffers, and tiles whose format is a run time value
void other() {
  using Owned =
      NvUtils26::HostImageBuffer<std::uint8_t, FixedChannels<Channels::C3>,
                                 RuntimeWidth{}, RuntimeHeight{}, RGB>;
  using Loose = PitchedImageBufferAdaptor<
      std::uint8_t, RuntimeChannels{}, RuntimeWidth{}, RuntimeHeight{},
      RuntimeStrideInBytes{}, Runtime>;
  std::vector<std::uint8_t> a(W * H * 3, 7), b(W * H * 3, 9);
  Device device{Channels::C3, Width{W}, Height{2 * H}};
  std::array owned{Owned{a, Channels::C3, Width{W}, Height{H}},
                   Owned{b, Channels::C3, Width{W}, Height{H}}};
  check((device = stitched(owned)).has_value(), "owning host buffers");

  const StrideInBytes stride{3 * W};
  std::array loose{Loose{a, RGB, Width{W}, Height{H}, stride},
                   Loose{b, RGB, Width{W}, Height{H}, stride}};
  check((device = stitched(loose)).has_value(), "run time format");
  check((stitched(loose) = device).has_value(), "back to run time format");
  loose[1] = Loose{b, BGR, Width{W}, Height{H}, stride};
  check(!(device = stitched(loose)).has_value(), "mixed formats");
}

int main() {
  other();
  for (int columns : {1, 2, N}) {
    interleaved(columns);
    planar<YCbCr420Planar>(columns);
    planar<NV12>(columns);
    planar<YCbCr411Planar>(columns);
  }
  std::println("{} failures", failures);
  return failures ? 1 : 0;
}
