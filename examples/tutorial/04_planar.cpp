// Tutorial 4: planar and semi-planar images (I420, NV12, ...)
//
// Here an image is several blocks of memory, one per plane. You describe each
// plane as {memory, stride} and then assign exactly as before.

import std;
import ImageUtils26;
import IppUtils26;

using namespace ImageUtils26;
using enum ImageFormat;

template <ImageFormat F>
using Planar = PlanarImageBufferAdaptor<std::uint8_t, F>;

using Rgb = PitchedImageBufferAdaptor<
    std::uint8_t, FixedChannels<Channels::C3>, RuntimeWidth{}, RuntimeHeight{},
    RuntimeStrideInBytes{}, RGB>;

void must(std::expected<void, std::string> result) {
  if (!result) {
    std::println("error: {}", result.error());
    std::exit(1);
  }
}

int main() {
  constexpr Width width{4};
  constexpr Height height{2};

  // NV12: a full size luma (Y) plane, then one plane of interleaved Cb,Cr
  // pairs at half the width and half the height. A 4x2 image has 2x1 pairs.
  std::array<std::uint8_t, 8> y{16, 64, 128, 235, 16, 64, 128, 235};
  std::array<std::uint8_t, 4> cbcr{128, 128, 128, 128};  // no colour
  Planar<NV12> nv12{width, height,
                    {{y, StrideInBytes{4}}, {cbcr, StrideInBytes{4}}}};

  // NV12 to RGB
  std::array<std::uint8_t, 24> rgbMemory{};
  Rgb rgb{rgbMemory, Channels::C3, width, height, StrideInBytes{12}};
  must(rgb = nv12);
  std::println("first RGB row: {}", std::span{rgbMemory}.first(12));

  // NV12 to I420: the same data rearranged into three planes (Y, Cb, Cr).
  // Planes are always listed in the order the format name gives.
  std::array<std::uint8_t, 8> y2{};
  std::array<std::uint8_t, 2> cb{}, cr{};
  Planar<YCbCr420Planar> i420{
      width, height,
      {{y2, StrideInBytes{4}}, {cb, StrideInBytes{2}}, {cr, StrideInBytes{2}}}};
  must(i420 = nv12);
  std::println("I420 Y {}  Cb {}  Cr {}", y2, cb, cr);

  // Geometry works on planar images too. Each plane is handled at its own size,
  // so the destination again describes its own planes.
  std::array<std::uint8_t, 8> y3{};
  std::array<std::uint8_t, 4> cbcr3{};
  Planar<NV12> mirroredNv12{width, height,
                          {{y3, StrideInBytes{4}}, {cbcr3, StrideInBytes{4}}}};
  must(mirroredNv12 = mirrored<Mirror::LeftRight>(nv12));
  std::println("mirrored luma: {}", y3);

  // Other names: RGBPlanar, BGRPlanar, YUV420Planar, YCrCb420Planar (YV12),
  // YCbCr422Planar, NV21, ... See ImageFormat for the full list.
}
