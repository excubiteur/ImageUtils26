// dst = resized/transposed/mirrored/rotated(src), with IPP
import std;
import ImageUtils26;
import IppUtils26;

using namespace ImageUtils26;

template <typename T>
using View = PitchedImageBufferAdaptor<T>;  // format Unspecified

int failures = 0;
void check(bool ok, std::string_view what) {
  if (!ok) {
    std::println("FAIL: {}", what);
    ++failures;
  }
}

// An owning image with padded rows
template <typename T>
struct Image {
  int w, h, n;
  std::vector<T> data;
  int pitch() const { return w * n + 3; }  // in elements
  Image(int w, int h, int n) : w(w), h(h), n(n), data((w * n + 3) * h) {}
  T& at(int x, int y, int c) { return data[y * pitch() + x * n + c]; }
  View<T> view() {
    return {data,
            static_cast<Channels>(n - 1),
            Width{static_cast<std::uint16_t>(w)},
            Height{static_cast<std::uint16_t>(h)},
            StrideInBytes{static_cast<std::uint32_t>(pitch() * sizeof(T))}};
  }
};

// source(x, y) gives the source pixel that lands at destination (x, y)
template <typename T>
void exact(int n, int w, int h, auto assign, auto source, bool swap,
           std::string_view name) {
  Image<T> in{w, h, n}, out{swap ? h : w, swap ? w : h, n};
  for (std::size_t i = 0; i < in.data.size(); ++i)
    in.data[i] = static_cast<T>(i * 7 + 1);
  auto src = in.view();
  auto dst = out.view();
  const auto result = assign(dst, src);
  check(result.has_value(), name);
  for (int y = 0; y < out.h; ++y)
    for (int x = 0; x < out.w; ++x) {
      const auto [sx, sy] = source(x, y);
      for (int c = 0; c < n; ++c)
        check(out.at(x, y, c) == in.at(sx, sy, c), name);
    }
}

template <typename T>
void exactAll(int n) {
  constexpr int w = 37, h = 19;
  using P = std::pair<int, int>;
  exact<T>(n, w, h, [](auto& d, auto& s) { return d = transposed(s); },
           [](int x, int y) { return P{y, x}; }, true, "transpose");
  exact<T>(n, w, h,
           [](auto& d, auto& s) { return d = mirrored<Mirror::LeftRight>(s); },
           [](int x, int y) { return P{w - 1 - x, y}; }, false, "left right");
  exact<T>(n, w, h,
           [](auto& d, auto& s) { return d = mirrored<Mirror::UpDown>(s); },
           [](int x, int y) { return P{x, h - 1 - y}; }, false, "up down");
  exact<T>(n, w, h, [](auto& d, auto& s) { return d = rotated<90>(s); },
           [](int x, int y) { return P{y, h - 1 - x}; }, true, "rotate 90");
  exact<T>(n, w, h, [](auto& d, auto& s) { return d = rotated<180>(s); },
           [](int x, int y) { return P{w - 1 - x, h - 1 - y}; }, false,
           "rotate 180");
  exact<T>(n, w, h, [](auto& d, auto& s) { return d = rotated<270>(s); },
           [](int x, int y) { return P{w - 1 - y, x}; }, true, "rotate 270");
}

template <typename T>
void resizing(int n) {
  using enum Interpolation;
  // Doubling with nearest repeats each pixel
  Image<T> in{16, 8, n}, out{32, 16, n};
  for (std::size_t i = 0; i < in.data.size(); ++i)
    in.data[i] = static_cast<T>(i % 100);
  auto src = in.view();
  auto dst = out.view();
  check((dst = resized(src, Nearest)).has_value(), "nearest status");
  for (int y = 0; y < 16; ++y)
    for (int x = 0; x < 32; ++x)
      for (int c = 0; c < n; ++c)
        check(out.at(x, y, c) == in.at(x / 2, y / 2, c), "nearest");

  // A flat image stays flat at any size
  std::ranges::fill(in.data, T{50});
  for (auto how : {Nearest, Linear, Cubic, Lanczos}) {
    Image<T> other{23, 5, n};
    auto to = other.view();
    check((to = resized(src, how)).has_value(), "resize status");
    for (int y = 0; y < 5; ++y)
      for (int x = 0; x < 23; ++x)
        for (int c = 0; c < n; ++c)
          check(std::abs(double(other.at(x, y, c)) - 50) <= 1, "flat resize");
  }
}

int main() {
  for (int n : {1, 3, 4}) {
    exactAll<std::uint8_t>(n);
    exactAll<std::uint16_t>(n);
    exactAll<std::int16_t>(n);
    exactAll<float>(n);
  }
  // Run time errors
  Image<std::uint8_t> a{8, 4, 3}, b{8, 4, 3};
  auto src = a.view();
  auto dst = b.view();
  check(!(dst = transposed(src)).has_value(), "wrong size");
  check(!(src = mirrored<Mirror::UpDown>(src)).has_value(), "in place");

  for (int n : {1, 3, 4}) {
    resizing<std::uint8_t>(n);
    resizing<std::uint16_t>(n);
    resizing<std::int16_t>(n);
    resizing<float>(n);
  }
  std::println("{} failures", failures);
  return failures ? 1 : 0;
}
