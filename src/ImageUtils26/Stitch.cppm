/*
 * Copyright © 2026 Frederick Koh
 *
 * This software is released into the public domain under The Unlicense.
 * You are free to use, modify, distribute, sublicense, and sell this software
 * for any purpose, commercial or non-commercial, without restriction.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
 *
 * See https://unlicense.org/ for the full license text.
 */

export module ImageUtils26:Stitch;

import std;
import :ColorConversion;

export namespace ImageUtils26 {

// Specialised by NvUtils26 (DeviceMemory)
template <typename Memory>
struct StitchCopier;

// One side holds planes and the other does too, the samples agree and the
// formats can be equal
template <typename Device, typename Host>
concept Stitchable =
    std::same_as<typename Device::Memory, DeviceMemory> &&
    std::same_as<typename Host::Memory, HostMemory> &&
    std::same_as<typename Device::DataType,
                 std::remove_const_t<typename Host::DataType>> &&
    requires(const Device& d) { d.plane(0); } ==
        requires(const Host& h) { h.plane(0); } &&
    (Device::format == Host::format || Device::format == ImageFormat::Runtime ||
     Host::format == ImageFormat::Runtime);

// Equally sized host images seen as the tiles of one large image, filled row by
// row. It goes on either side of an assignment with a device buffer.
template <typename Host>
struct Stitched {
  std::span<Host> images;
  int columns;

  template <typename Device>
    requires Stitchable<Device, std::remove_const_t<Host>> &&
             (!std::is_const_v<typename Host::DataType>)
  std::expected<void, std::string> operator=(const Device& device) const {
    return StitchCopier<typename Device::Memory>::toHost(device, images,
                                                         columns);
  }
};

// One column stacks the images; as many columns as images lays them side by
// side. The images are referred to, not copied, so they must outlive this.
template <std::ranges::contiguous_range R>
  requires std::ranges::borrowed_range<R>
auto stitched(R&& images, int columns = 1) {
  using Host = std::remove_reference_t<std::ranges::range_reference_t<R>>;
  return Stitched<Host>{std::span<Host>{images}, columns};
}

}  // namespace ImageUtils26
