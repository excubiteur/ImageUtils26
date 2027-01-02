# ImageUtils26

C++26 image types and buffers, with GPU and CPU back ends.

| Target | Module | Needs |
|---|---|---|
| `ImageUtils26::ImageUtils26` | `ImageUtils26` | nothing beyond MetaUtils26 |
| `ImageUtils26::NvUtils26` | `NvUtils26` | CUDA toolkit with NPP |
| `ImageUtils26::IppUtils26` | `IppUtils26` | Intel IPP, x86 only |
| `ImageUtils26::ArmUtils26` | `ArmUtils26` | Arm NEON, built on aarch64 only |

DeepStream support (`NvUtils26.Surface`, `NvUtils26.DeepStream`) is in [DeepStreamExamples](https://github.com/excubiteur/DeepStreamExamples).

## Async use

`NvUtils26::onStreamDone` and `NvUtils26::StreamGuard` let an event loop wait for
the GPU without holding a thread. See [docs/boost-cobalt.md](docs/boost-cobalt.md)
for Boost.Cobalt and AsyncVideoUtils26.

## Requirements

GCC 16.2 (`-freflection`, `import std`), CMake 4.5+, Ninja, Conan 2.
Needs `metautils26`: run `conan create` in [MetaUtils26](https://github.com/excubiteur/MetaUtils26) first.
CUDA and IPP are system installs. IPP is looked for in `/opt/intel/oneapi`; set `IPP_DIR` to override.
Without them, pass `-o "&:with_cuda=False"` or `-o "&:with_ipp=False"`.

## Build

```sh
conan profile detect --exist-ok
conan create . -pr conan/profiles/gcc16 --build=missing   # package, run tests and test_package
conan build  . -pr conan/profiles/gcc16 --build=missing   # work inside this repo
```

Add `-c tools.build:skip_test=True` to leave the examples and tests out.
Edit the compiler paths in `conan/profiles/gcc16` if GCC is not in `/opt/gcc-16.2.0`.

## Use

```python
self.requires("imageutils26/0.1.0")
```

```cmake
set(CMAKE_CXX_MODULE_STD ON)
add_compile_options(-freflection)   # also applies to the std module
find_package(ImageUtils26 CONFIG REQUIRED)
target_link_libraries(app PRIVATE ImageUtils26::NvUtils26)
```

## Colour conversion by assignment

Image buffers take an `ImageFormat` as their last template argument. It defaults to `Unspecified`.
Assigning between two different formats converts, with one NPP or IPP call.

```cpp
import ImageUtils26;
import IppUtils26;  // host buffers; NvUtils26 for DeviceImageBuffer

if (auto converted = (bgr = rgb); !converted) std::println("{}", converted.error());
```

- A pair the library has no single function for does not compile. NPP and IPP cover different pairs.
- Both buffers need the same data type, size and kind of memory (host or device).
- Assigning between buffers of the same type still rebinds or moves, as before.
- NPP conversions run on `conversionStream()`, the default stream unless `setConversionStream` is called.

### Run time format

A source can carry its format as a value. Its size and stride can be run time values too.

```cpp
PitchedImageBufferAdaptor<const std::uint8_t, RuntimeChannels{}, RuntimeWidth{},
                          RuntimeHeight{}, RuntimeStrideInBytes{},
                          ImageFormat::Runtime>
    src{memory, format, width, height, stride};
auto converted = (bgr = src);
```

An unsupported pair is then an error at run time, and a matching format is copied. The destination's
format stays a compile time one.

### Planar and semi-planar formats

`PlanarImageBufferAdaptor` is a non owning view of up to four planes, in the order the format names them.

```cpp
PlanarImageBufferAdaptor<std::uint8_t, ImageFormat::NV12> nv12{
    width, height, {{luma, lumaStride}, {chroma, chromaStride}}};
auto converted = (rgb = nv12);
```

- Names ending in `Planar` have one plane per component. `NV12`, `NV21` and `YCbCr411SemiPlanar` have two.
- A source may use `ImageFormat::Runtime`.
- For device memory pass `DeviceMemory` as the last template argument.
- Geometry works plane by plane. Semi-planar chroma is split into temporary planes where needed.
- A quarter turn or transpose of 4:2:2 or 4:1:1 turns the chroma and then resamples it, which loses
  detail. `rotated<90>(src, Interpolation::Nearest)` chooses the filter; linear is the default.
- `P010` uses 16 bit samples. NPP converts it to 8 or 16 bit RGB or RGBA, after
  `src.setColorSpace(ColorSpace::BT2020)` (or `BT709`, `BT601FullRange`). IPP has no conversion for it.
- On the device, 8 bit NV12 and planar 4:2:0 to RGB or BGR honour a colour space too: `BT601`,
  `BT709` or `BT2020` (studio range), or their `FullRange` forms. Other YUV to RGB conversions
  reject one. Left unspecified, NPP's fixed matrices apply.
- `Interpolation::Super` only shrinks, and does so without aliasing.
- `NvUtils26::DevicePlanarImageBuffer` owns planes in device memory, with `fromHost`, `toHost` and
  `NvUtils26::toDevice(hostView)`.

### Stitching host images into one device buffer

```cpp
device = stitched(hosts);          // stacked; stitched(hosts, 4) for a grid of 4 columns
stitched(hosts) = device;          // and back
```

`hosts` is a contiguous range of equally sized host views or buffers of one format, interleaved or
planar. The device buffer must be exactly the size of the grid; unused cells are left as they are.
Sizes are 16 bit, so neither side of the grid may exceed 65535 pixels. The copies use the device
buffer's `conversionStream()`.

## Geometry by assignment

```cpp
bgr = resized(src);                       // linear; or Nearest, Cubic, Lanczos, Super
bgr = transposed(src);
bgr = mirrored<Mirror::LeftRight>(src);   // or UpDown
bgr = rotated<90>(src);                   // clockwise; 90, 180 or 270
```

Each returns `std::expected`. Source and destination need the same format, data type and memory, and
different pixels. 4:2:2 formats are excluded. Apart from `resized`, the destination size must match
exactly. Under IPP, `resized` allocates its work buffers on every call and does no antialiasing.

## Examples

`IPPDistanceTransform`: distance transform with Intel IPP.
`NPPDistanceTransform`: distance transform with NVIDIA NPP (needs a GPU to run).

`NPPLabelMarkers`: connected region labelling and label compression with NVIDIA NPP, one image at
a time and then batched (needs a GPU to run). It reads the five images of
[NVIDIA's sample](https://github.com/NVIDIA/CUDALibrarySamples/tree/master/NPP/batchedLabelMarkersAndCompression/images)
from `../images/` and writes its results there. A missing image is reported and left out.

The distance transform examples read `Dolphin1_313x317_8u.raw` and `TestImage3_diamond_64x64_8u.raw` (raw 8-bit grey) from `../images/`,
relative to the working directory, and write their results there. The images are not in this repo.

Extracted from [CppUtils26](https://github.com/excubiteur/CppUtils26). Public domain (Unlicense).

## Tutorial

Six complete programs, to be read in order. Save each one as its own `.cpp` file and link it as noted.

### 1. Buffers

`01_buffers.cpp`. Link `ImageUtils26`. With CUDA, also link `NvUtils26` and define `TUTORIAL_HAS_CUDA`.

```cpp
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
```

### 2. Colour conversion

`02_colour.cpp`. Link `IppUtils26`.

```cpp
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
```

### 3. Resize, transpose, mirror, rotate

`03_geometry.cpp`. Link `IppUtils26`.

```cpp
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
```

### 4. Planar and semi-planar images

`04_planar.cpp`. Link `IppUtils26`.

```cpp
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
```

### 5. Run time formats

`05_runtime.cpp`. Link `IppUtils26`.

```cpp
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
```

### 6. The GPU

`06_device.cpp`. Link `NvUtils26`. Needs a CUDA device.

```cpp
// Tutorial 6: the GPU. Needs a CUDA device.
//
// Nothing new to learn about assignment. Put the data in device buffers,
// import NvUtils26 instead of IppUtils26, and `=` calls NPP.

import std;
import ImageUtils26;
import NvUtils26;

using namespace ImageUtils26;
using enum ImageFormat;

// These OWN their memory, unlike the adaptors of tutorials 2 to 5
template <ImageFormat F>
using Device = NvUtils26::DeviceImageBuffer<
    std::uint8_t, FixedChannels<channelsOf(F)>, RuntimeWidth{}, RuntimeHeight{},
    NvUtils26::DefaultAllocator, F>;

// A view of one of your host frames
using Frame = PitchedImageBufferAdaptor<
    std::uint8_t, FixedChannels<Channels::C3>, RuntimeWidth{}, RuntimeHeight{},
    RuntimeStrideInBytes{}, RGB>;

std::expected<void, std::string> run() {
  constexpr Width width{64};
  constexpr Height height{32};
  constexpr StrideInBytes stride{64 * 3};
  std::vector<std::uint8_t> first(64 * 32 * 3, 50), second(64 * 32 * 3, 200);

  // PART A: several host frames into ONE device buffer.
  // The buffer must be exactly the size of the grid: two stacked frames here.
  std::array frames{Frame{first, Channels::C3, width, height, stride},
                    Frame{second, Channels::C3, width, height, stride}};
  Device<RGB> batch{Channels::C3, width, Height{64}};
  // A constructor cannot return an error, so ask afterwards
  if (auto ok = batch.state(); !ok) return ok;
  if (auto ok = (batch = stitched(frames)); !ok) return ok;
  // For a side by side layout: batch = stitched(frames, 2);  (128 x 32)

  // PART B: work on the whole batch with one call each
  Device<BGR> bgr{Channels::C3, width, Height{64}};
  Device<BGR> small{Channels::C3, Width{32}, Height{32}};
  if (auto ok = bgr.state(); !ok) return ok;
  if (auto ok = small.state(); !ok) return ok;

  if (auto ok = (bgr = batch); !ok) return ok;           // colour, via NPP
  if (auto ok = (small = resized(bgr)); !ok) return ok;  // size, via NPP

  // PART C: back to the host. Either the whole buffer ...
  std::vector<std::uint8_t> result(32 * 32 * 3);
  if (auto host = small.toHost(result); !host)
    return std::unexpected{host.error()};
  // ... or cut into the frames again (this overwrites `first` and `second`)
  if (auto ok = (stitched(frames) = batch); !ok) return ok;

  // PART D: planar data, for example NV12 from a video decoder
  std::vector<std::uint8_t> luma(64 * 32, 128), chroma(64 * 16, 128);
  const PlanarImageBufferAdaptor<std::uint8_t, NV12> hostNv12{
      width, height,
      {{luma, StrideInBytes{64}}, {chroma, StrideInBytes{64}}}};
  auto nv12 = NvUtils26::toDevice(hostNv12);  // allocate and upload
  if (!nv12) return std::unexpected{nv12.error()};

  Device<RGB> rgb{Channels::C3, width, height};
  if (auto ok = rgb.state(); !ok) return ok;
  return rgb = *nv12;
}

int main() {
  const auto ok = run();
  std::println("{}", ok ? "ok" : ok.error());
  return ok ? 0 : 1;
}
```
