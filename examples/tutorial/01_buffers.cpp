// Tutorial 1: the kinds of buffers
//
// Every operation in the later tutorials is "assign one buffer to another", so
// start by knowing what a buffer is. Three separate questions describe one.
//
// 1. PACKED or PLANAR: where are the components of a pixel?
//    A 2 x 2 RGB image,
//      packed (interleaved)   RGB RGB | RGB RGB        one block
//      planar                 RR | RR   GG | GG   BB | BB    one block each
//    (Semi-planar, such as NV12, is between: a luma block and a block of
//    interleaved chroma. The library treats it with the planar buffers.)
//
// 2. TIGHT or PITCHED: is there unused space at the end of each row?
//      tight                  RGB RGB | RGB RGB
//      pitched (padded)       RGB RGB .. | RGB RGB ..
//    The pitch, or stride, is the number of bytes from one row to the next.
//    This is independent of question 1: each plane has a stride of its own.
//
// 3. VIEW or OWNER: does the buffer only look at memory you own, or does it
//    allocate and free memory itself?
//
//                        view of host memory        owns device memory
//   -------------------  -------------------------  -----------------------
//   packed, tight        ImageBufferAdaptor         DeviceImageBuffer
//                        HostImageBuffer (*)
//   packed, pitched      PitchedImageBufferAdaptor  -
//   planar, tight        PlanarImageBufferAdaptor   DevicePlanarImageBuffer
//   planar, pitched      PlanarImageBufferAdaptor   -
//
//   And for rows of data that are not pixels:
//                        StridedDataBufferAdaptor   DeviceStridedDataBuffer
//                        HostStridedDataBuffer (*)
//
//   (*) the NvUtils26 version of the view above it, which adds toDevice()
//
// Read in order: 01_buffers, 02_colour, 03_geometry, 04_planar, 05_runtime,
// 06_device.
//
// The host part runs anywhere. The device part is built only with CUDA, and
// reports an error instead of running if there is no GPU.

import std;
import ImageUtils26;
#ifdef TUTORIAL_HAS_CUDA
import NvUtils26;
#endif

using namespace ImageUtils26;

void hostViews() {
  // A 4 x 2 image with 3 channels needs 24 bytes. The memory is yours.
  std::array<std::uint8_t, 24> memory{};

  // ---- A. Everything known when compiling ---------------------------------
  // Channels, width and height are part of the TYPE. The constructor only
  // needs the memory, and the object stores nothing else.
  using Fixed =
      ImageBufferAdaptor<std::uint8_t, Channels::C3, Width{4}, Height{2}>;
  Fixed fixed{memory};

  // ---- B. Everything known when running -----------------------------------
  // The defaults. Now the values are passed in, and the object stores them.
  using Flexible = ImageBufferAdaptor<std::uint8_t>;
  Flexible flexible{memory, Channels::C3, Width{4}, Height{2}};

  // Same accessors on both; only where the value lives differs
  std::println("fixed    {} x {}, {} bytes per row, object size {}",
               fixed.width().value, fixed.height().value, fixed.step(),
               sizeof(fixed));
  std::println("flexible {} x {}, {} bytes per row, object size {}",
               flexible.width().value, flexible.height().value,
               flexible.step(), sizeof(flexible));

  // You can mix them, property by property: fix the channels, say, and leave
  // the size to run time. Constructor arguments for fixed properties are
  // still passed, and ignored.

  // A view does not copy: writing through it writes your memory
  fixed.ptr()[0] = 42;
  std::println("through the other view: {}", flexible.ptr()[0]);

  // ---- C. Packed and pitched ------------------------------------------------
  // A and B were packed and tight.
  // Decoders and allocators often leave unused bytes after each row. The
  // STRIDE (or pitch) is the distance in bytes from one row to the next. Here
  // 12 bytes of pixels are followed by 4 of padding.
  std::array<std::uint8_t, 32> padded{};
  PitchedImageBufferAdaptor<std::uint8_t> pitched{
      padded, Channels::C3, Width{4}, Height{2}, StrideInBytes{16}};
  std::println("pitched: stride {}, {} bytes in all",
               pitched.strideInBytes().value, pitched.sizeInBytes());

  // ---- D. Planar and tight --------------------------------------------------
  // Some formats keep components in separate blocks. Each plane is a
  // {memory, stride} pair. The format (here I420) says how big each must be:
  // chroma is half the width and half the height.
  std::array<std::uint8_t, 8> y{};
  std::array<std::uint8_t, 2> cb{}, cr{};
  PlanarImageBufferAdaptor<std::uint8_t, ImageFormat::YCbCr420Planar> planar{
      Width{4}, Height{2},
      {{y, StrideInBytes{4}}, {cb, StrideInBytes{2}}, {cr, StrideInBytes{2}}}};
  std::println("planar: second plane has {} bytes",
               planar.plane(1).memory.size_bytes());

  // Planar and pitched: the same class. Only the strides and sizes differ.
  // Here every luma row is 4 bytes of samples and 4 of padding.
  std::array<std::uint8_t, 16> wideY{};
  std::array<std::uint8_t, 4> wideCb{}, wideCr{};
  PlanarImageBufferAdaptor<std::uint8_t, ImageFormat::YCbCr420Planar>
      paddedPlanar{Width{4},
                   Height{2},
                   {{wideY, StrideInBytes{8}},
                    {wideCb, StrideInBytes{4}},
                    {wideCr, StrideInBytes{4}}}};
  std::println("pitched planar: luma stride {}",
               paddedPlanar.plane(0).stride.value);

  // ---- E. Rows that are not pixels -----------------------------------------
  // For tables, distances and the like: only a stride and a height.
  std::array<float, 6> table{};
  StridedDataBufferAdaptor<float> rows{table, StrideInBytes{3 * sizeof(float)},
                                       Height{2}};
  std::println("strided data: {} bytes", rows.sizeInBytes());

  // ---- Adding meaning: the format -------------------------------------------
  // A last template argument records what the channels MEAN. It is what lets
  // tutorial 2 convert colours by assignment.
  ImageBufferAdaptor<std::uint8_t, Channels::C3, Width{4}, Height{2},
                     ImageFormat::RGB>
      rgb{memory};
  std::println("format is RGB: {}", rgb.imageFormat() == ImageFormat::RGB);
}

#ifdef TUTORIAL_HAS_CUDA
std::expected<void, std::string> deviceBuffers() {
  // A shorthand: describe the image once, then name both sides of it
  using Picture = NvUtils26::ImageBufferProperties<std::uint8_t, Channels::C3,
                                                   Width{4}, Height{2}>;
  std::array<std::uint8_t, Picture::elementCount> memory{};

  // ---- F. A host view that knows its device partner ------------------------
  Picture::HostImageBuffer host{memory};

  // ---- G. An OWNING buffer on the GPU ---------------------------------------
  // toDevice() allocates and copies. The memory is freed when `device` dies.
  auto device = host.toDevice();
  if (!device) return std::unexpected{device.error()};

  // Owning buffers can be moved but not copied, so there is always one owner
  auto owner = std::move(*device);

  // Back to the host, into memory you provide
  if (auto back = owner.toHost(memory); !back)
    return std::unexpected{back.error()};

  // You can also allocate one without any host data. A constructor cannot
  // return an error, so ask state() before using it.
  Picture::DeviceImageBuffer<> empty;
  if (auto ok = empty.state(); !ok) return ok;

  // ---- H. Planes on the GPU --------------------------------------------------
  NvUtils26::DevicePlanarImageBuffer<std::uint8_t, ImageFormat::NV12> nv12{
      Width{4}, Height{2}};
  return nv12.state();
}
#endif

int main() {
  hostViews();
#ifdef TUTORIAL_HAS_CUDA
  const auto ok = deviceBuffers();
  std::println("device: {}", ok ? "ok" : ok.error());
#endif
}
