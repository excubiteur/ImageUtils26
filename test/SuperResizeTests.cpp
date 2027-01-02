// Interpolation::Super on the host (IppUtils26)

#undef NDEBUG
#include <cassert>

import std;
import IppUtils26;

using namespace ImageUtils26;

template <typename T, Channels C>
static void run(T high) {
  constexpr int n = std::to_underlying(C) + 1;
  using View = ImageBufferAdaptor<T, FixedChannels<C>>;
  std::vector<T> in(64 * 64 * n), out(16 * 16 * n);
  for (int y = 0; y < 64; ++y)
    for (int x = 0; x < 64; ++x)
      for (int c = 0; c < n; ++c)
        in[(y * 64 + x) * n + c] = (x + y) % 2 ? high : T{0};

  View full{std::span{in}, C, Width{64}, Height{64}};
  View small{std::span{out}, C, Width{16}, Height{16}};
  assert((small = resized(full, Interpolation::Super)));
  // No detail survives a quarter of the size: the mean everywhere
  for (const T v : out) assert(std::abs(double(v) - high / 2.0) <= 1);
  assert(!(full = resized(small, Interpolation::Super)));
}

int main() {
  run<std::uint8_t, Channels::C1>(254);
  run<std::uint8_t, Channels::C3>(254);
  run<std::uint16_t, Channels::C4>(65534);
  run<float, Channels::C3>(1.0f * 200);
  std::println("super resize: PASS");
}
