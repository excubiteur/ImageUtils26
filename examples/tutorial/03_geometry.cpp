// Tutorial 3: resize, transpose, mirror, rotate
//
// Same shape as tutorial 2, but the right hand side says what to do:
//     destination = operation(source);
// Nothing happens at operation(source); it only records the request. The work
// runs at `=`, where the destination's type chooses IPP or NPP.

import std;
import ImageUtils26;
import IppUtils26;

using namespace ImageUtils26;

// Geometry does not care what colours mean, so no format is needed here.
// PitchedImageBufferAdaptor<std::uint8_t> has everything else as run time
// values and format Unspecified.
using Image = PitchedImageBufferAdaptor<std::uint8_t>;

// A one channel image that owns its pixels, to keep the example readable
struct Picture {
  int w, h;
  std::vector<std::uint8_t> pixels = std::vector<std::uint8_t>(w * h);

  Image view() {
    return {pixels, Channels::C1, Width{std::uint16_t(w)},
            Height{std::uint16_t(h)}, StrideInBytes{std::uint32_t(w)}};
  }
  void print(std::string_view title) const {
    std::println("{}", title);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) std::print("{:4}", pixels[y * w + x]);
      std::println("");
    }
  }
};

void must(std::expected<void, std::string> result) {
  if (!result) {
    std::println("error: {}", result.error());
    std::exit(1);
  }
}

int main() {
  Picture original{3, 2, {1, 2, 3,
                          4, 5, 6}};
  original.print("original 3x2");

  // Name the source view: operations keep a reference to it, so a temporary
  // such as transposed(original.view()) is rejected by the compiler.
  const Image src = original.view();

  // YOU size the destination. Transpose and quarter turns swap width and height.
  Picture turned{2, 3};
  Image turnedView = turned.view();

  must(turnedView = transposed(src));
  turned.print("transposed");

  must(turnedView = rotated<90>(src));  // clockwise; also <180>, <270>
  turned.print("rotated 90");

  Picture flipped{3, 2};
  Image flippedView = flipped.view();
  must(flippedView = mirrored<Mirror::LeftRight>(src));  // or Mirror::UpDown
  flipped.print("mirrored left to right");

  // Resizing takes its target size from the destination.
  // Interpolation: Nearest, Linear (default), Cubic, Lanczos or Super.
  Picture large{6, 4};
  Image largeView = large.view();
  must(largeView = resized(src, Interpolation::Nearest));
  large.print("resized to 6x4, nearest");

  // A wrong size is reported when you run, not silently cropped
  Image same = original.view();
  Picture wrong{3, 2};
  Image wrongView = wrong.view();
  const auto result = wrongView = transposed(same);
  std::println("expected error: {}", result.error());
}
