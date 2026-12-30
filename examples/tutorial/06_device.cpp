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
