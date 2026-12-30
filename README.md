# ImageUtils26

C++26 image types and buffers, with GPU and CPU back ends.

| Target | Module | Needs |
|---|---|---|
| `ImageUtils26::ImageUtils26` | `ImageUtils26` | nothing beyond MetaUtils26 |
| `ImageUtils26::NvUtils26` | `NvUtils26` | CUDA toolkit with NPP |
| `ImageUtils26::IppUtils26` | `IppUtils26` | Intel IPP, x86 only |
| `ImageUtils26::ArmUtils26` | `ArmUtils26` | Arm NEON, built on aarch64 only |

DeepStream support (`NvUtils26.Surface`, `NvUtils26.DeepStream`) is in [DeepStreamExamples](https://github.com/excubiteur/DeepStreamExamples).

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
bgr = resized(src);                       // linear; or Nearest, Cubic, Lanczos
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

Both read `Dolphin1_313x317_8u.raw` and `TestImage3_diamond_64x64_8u.raw` (raw 8-bit grey) from `../images/`,
relative to the working directory, and write their results there. The images are not in this repo.

Extracted from [CppUtils26](https://github.com/excubiteur/CppUtils26). Public domain (Unlicense).
