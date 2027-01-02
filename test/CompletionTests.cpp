// onStreamDone and StreamGuard. Needs a CUDA device.

#include <cuda_runtime.h>

import std;
import NvUtils26;

using namespace ImageUtils26;
using enum ImageFormat;

static std::expected<void, std::string> run() {
  auto stream = NvUtils26::makeStream();
  if (!stream) return std::unexpected{stream.error()};

  constexpr Width width{64}, smallWidth{32};
  constexpr Height height{32}, smallHeight{16};
  std::vector<std::uint8_t> luma(64 * 32, 90), chroma(64 * 16, 128);
  std::vector<std::uint8_t> outLuma(32 * 16), outChroma(32 * 8);

  // The NV12 resize that used to wait for the stream inside the assignment
  const PlanarImageBufferAdaptor<std::uint8_t, NV12> in{
      width, height,
      {{luma, StrideInBytes{64}}, {chroma, StrideInBytes{64}}}};
  const PlanarImageBufferAdaptor<std::uint8_t, NV12> out{
      smallWidth, smallHeight,
      {{outLuma, StrideInBytes{32}}, {outChroma, StrideInBytes{32}}}};

  auto source = NvUtils26::toDevice(in, stream->get());
  if (!source) return std::unexpected{source.error()};
  NvUtils26::DevicePlanarImageBuffer<std::uint8_t, NV12> small{
      smallWidth, smallHeight, stream->get(), stream->get()};
  if (auto ok = small.state(); !ok) return ok;
  small.setConversionStream(stream->get());

  NvUtils26::StreamGuard guard{stream->get()};
  if (auto ok = (small = resized(*source)); !ok) return ok;
  if (auto ok = small.toHost(out, stream->get()); !ok) return ok;

  std::promise<cudaError_t> done;
  auto status = done.get_future();
  NvUtils26::onStreamDone(stream->get(),
                          [done = std::move(done)](cudaError_t e) mutable {
                            done.set_value(e);
                          });
  if (auto ok = NvUtils26::checkResult(status.get()); !ok) return ok;
  guard.dismiss();

  const auto is = [](std::uint8_t v) {
    return [v](std::uint8_t x) { return x == v; };
  };
  if (!std::ranges::all_of(outLuma, is(90)) ||
      !std::ranges::all_of(outChroma, is(128)))
    return std::unexpected{std::string{"wrong pixels after completion"}};
  return {};
}

int main() {
  const auto ok = run();
  std::println("{}", ok ? "ok" : ok.error());
  return ok ? 0 : 1;
}
