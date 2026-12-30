// Tutorial 2: colour conversion is assignment
//
// The idea: a buffer's TYPE says what its pixels mean, so `dst = src` has all
// the information it needs to pick the IPP function. You never spell
// ippiSwapChannels_8u_C3C4R yourself.
//
// Read in order: 01_buffers, 02_colour, 03_geometry, 04_planar, 05_runtime,
// 06_device.

import std;
import ImageUtils26;  // the buffer types
import IppUtils26;    // teaches host buffers how to assign; without it,
                      // `dst = src` between two formats does not compile

using namespace ImageUtils26;
using enum ImageFormat;

// STEP 1. Name your buffer type once.
//
// This is the pitched view of tutorial 1 with one more argument, the format.
// Only channels and format are fixed in the type here.
template <ImageFormat F>
using Image = PitchedImageBufferAdaptor<
    std::uint8_t, FixedChannels<channelsOf(F)>, RuntimeWidth{}, RuntimeHeight{},
    RuntimeStrideInBytes{}, F>;

// STEP 2. Every operation returns std::expected<void, std::string>. This helper
// keeps the tutorial short; real code would handle the error.
void must(std::expected<void, std::string> result) {
  if (!result) {
    std::println("error: {}", result.error());
    std::exit(1);
  }
}

void show(std::string_view name, std::span<const std::uint8_t> pixels) {
  std::println("{:6}{}", name, pixels);
}

int main() {
  // STEP 3. You own the memory. Two pixels: pure red, then pure blue.
  std::array<std::uint8_t, 6> rgbMemory{255, 0, 0, 0, 0, 255};
  std::array<std::uint8_t, 6> bgrMemory{};
  std::array<std::uint8_t, 8> bgraMemory{};
  std::array<std::uint8_t, 2> grayMemory{};

  // STEP 4. Wrap it: memory, channels, width, height, bytes per row.
  constexpr Width width{2};
  constexpr Height height{1};
  Image<RGB> rgb{rgbMemory, Channels::C3, width, height, StrideInBytes{6}};
  Image<BGR> bgr{bgrMemory, Channels::C3, width, height, StrideInBytes{6}};
  Image<BGRA> bgra{bgraMemory, Channels::C4, width, height, StrideInBytes{8}};
  Image<Gray> gray{grayMemory, Channels::C1, width, height, StrideInBytes{2}};

  // STEP 5. Assign. Source on the right, as with any variable.
  must(bgr = rgb);   // swaps red and blue
  must(bgra = rgb);  // swaps and adds an opaque alpha
  must(gray = rgb);  // weighted luminance

  show("RGB", rgbMemory);
  show("BGR", bgrMemory);
  show("BGRA", bgraMemory);
  show("Gray", grayMemory);

  // STEP 6. Chaining: stop at the first failure.
  must((bgr = rgb).and_then([&] { return gray = bgr; }));

  // STEP 7. Packed 4:2:2. Luma for every pixel, chroma shared by each PAIR of
  // pixels, all in one block at 2 bytes per pixel. So the buffer has 2
  // channels, and the width must be even. The format name gives the byte order:
  //     YCbCr422   Y0 Cb Y1 Cr   (often called YUY2 or YUYV)
  //     CbYCr422   Cb Y0 Cr Y1   (often called UYVY)
  std::array<std::uint8_t, 4> yuy2Memory{};
  std::array<std::uint8_t, 4> uyvyMemory{};
  Image<YCbCr422> yuy2{yuy2Memory, Channels::C2, width, height,
                       StrideInBytes{4}};
  Image<CbYCr422> uyvy{uyvyMemory, Channels::C2, width, height,
                       StrideInBytes{4}};

  must(yuy2 = rgb);   // the red and blue pixels now share one Cb, Cr
  must(uyvy = yuy2);  // same values, bytes reordered
  show("YUY2", yuy2Memory);
  show("UYVY", uyvyMemory);

  // Resize, rotate and the other geometry of tutorial 3 are not available for
  // packed 4:2:2: a pixel cannot move without its partner's chroma.

  // Back to RGB. The colours differ from the original: chroma was averaged.
  std::array<std::uint8_t, 6> backMemory{};
  Image<RGB> back{backMemory, Channels::C3, width, height, StrideInBytes{6}};
  must(back = yuy2);
  show("back", backMemory);

  // THINGS TO KNOW
  //
  // A conversion that no single library function provides does not compile:
  //     bgra = gray;                      // error: no match for operator=
  //
  // Between two buffers of the SAME type, `=` keeps its ordinary meaning. The
  // view now looks at the other memory; no pixels move:
  Image<RGB> alias = rgb;
  alias = rgb;
  std::println("same type shares memory: {}", alias.ptr() == rgb.ptr());
}
