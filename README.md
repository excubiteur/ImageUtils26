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

## Examples

`IPPDistanceTransform`: distance transform with Intel IPP.
`NPPDistanceTransform`: distance transform with NVIDIA NPP (needs a GPU to run).

Both read `Dolphin1_313x317_8u.raw` and `TestImage3_diamond_64x64_8u.raw` (raw 8-bit grey) from `../images/`,
relative to the working directory, and write their results there. The images are not in this repo.

Extracted from [CppUtils26](https://github.com/excubiteur/CppUtils26). Public domain (Unlicense).
