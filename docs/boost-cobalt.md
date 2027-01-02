# Using NvUtils26 from Boost.Cobalt

NvUtils26 does not depend on Boost. An `=` into a device buffer with a stream set
only **queues** work. `NvUtils26::onStreamDone` says when that work has finished,
and a few lines turn it into something to `co_await`.

## Rules

1. Give every buffer both streams, and a conversion stream:

   ```cpp
   Buffer b{..., stream, stream};   // allocation, deallocation
   b.setConversionStream(stream);   // also for buffers made by toDevice()
   ```

   Without a stream, `toDevice`, `toHost` and `fromHost` copy synchronously, and
   a destructor calls `cudaFree`, which can wait for the GPU.
2. The `std::expected` returned by an assignment reports whether the work was
   queued. The status given to `onStreamDone` reports whether it ran.
3. Keep every host and device buffer alive until completion. Put a
   `NvUtils26::StreamGuard` after them, and `dismiss()` it after the wait.
4. Queueing is not free: these are driver calls, and the first one initialises
   CUDA. Make them on the thread pool, as AsyncVideoUtils26 already does.
5. One stream, one frame at a time. Use a stream per source.
6. Host memory must be page-locked for a copy to be truly asynchronous. NVDEC
   frames from `avu::Decoder` are; software-decoded frames are not, so queueing
   their upload takes longer on the pool thread.
7. Cancellation does not stop GPU work. Never resume early, and let the guard
   wait on the way out.

Stream-ordered allocation (`cudaMallocAsync`) is needed for buffers constructed
with an allocation stream. Only the internal scratch planes fall back without it.

## AsyncVideoUtils26: conversion and resize in the tracking example

`example/tracking` converts and scales each frame with `sws_scale_frame()` on a
pool thread. The changes below do both with NPP.

### 1. Build

Install MetaUtils26, then this library:

```sh
cmake -S ImageUtils26 -B build/iu -G Ninja -DCMAKE_PREFIX_PATH=<prefix> \
      -DCMAKE_INSTALL_PREFIX=<prefix> -DIMAGEUTILS26_WITH_IPP=OFF \
      -DIMAGEUTILS26_BUILD_EXAMPLES=OFF
cmake --build build/iu && cmake --install build/iu
```

Append to `example/tracking/CMakeLists.txt`, and configure AsyncVideoUtils26
with `-DCMAKE_PREFIX_PATH=<prefix>`:

```cmake
find_package(ImageUtils26 0.1 CONFIG REQUIRED)
target_sources(avu_tracking PRIVATE FILE_SET CXX_MODULES FILES Preprocess.cppm)
target_link_libraries(avu_tracking PRIVATE ImageUtils26::NvUtils26)
```

### 2. The awaitable

In `example/tracking/Await.cppm`, add `import NvUtils26;` after `import std;`
and replace `gpuDone`. Its signature is unchanged.

<!-- file: gpuDone -->
```cpp
// Resumes when the CUDA stream reaches this point. No thread waits.
auto gpuDone(cudaStream_t stream) {
  return asio::async_initiate<decltype(cobalt::use_op), void(std::exception_ptr)>(
      [](auto handler, cudaStream_t s) {
        auto work = asio::make_work_guard(asio::get_associated_executor(handler));
        NvUtils26::onStreamDone(
            s, [h = std::move(handler),
                work = std::move(work)](cudaError_t status) mutable {
              // A driver thread: no CUDA calls here, so hop first
              asio::post(work.get_executor(),
                         [h = std::move(h), status]() mutable {
                           std::exception_ptr error;
                           if (status != cudaSuccess)
                             error = std::make_exception_ptr(std::runtime_error(
                                 cudaGetErrorString(status)));
                           std::move(h)(error);
                         });
            });
      },
      cobalt::use_op, stream);
}
```

### 3. New file `example/tracking/Preprocess.cppm`

<!-- file: Preprocess.cppm -->
```cpp
module;

#include <cuda_runtime.h>

#include "ffmpeg.h"

export module tracking.preprocess;

import std;
import NvUtils26;

using namespace ImageUtils26;

export namespace tracking {

// NV12 or YUV420P in host memory to scaled, tightly packed RGB24 in pinned host
// memory. One per source. Every member calls the driver: use it from the pool.
class Preprocess {
 public:
  Preprocess() {
    auto stream = NvUtils26::makeStream();
    check(stream);
    stream_ = std::move(*stream);
  }
  ~Preprocess() { cudaStreamSynchronize(stream_.get()); }

  cudaStream_t stream() const { return stream_.get(); }

  // Valid once the stream has finished
  const std::uint8_t* rgb() const {
    return static_cast<const std::uint8_t*>(host_.get());
  }

  // Queues the work and does not wait. The frame must outlive it.
  void submit(const AVFrame& f, int width, int height) {
    resize(f, width, height);
    space_ = colorSpaceOf(f);
    how_ = width <= f.width && height <= f.height ? Interpolation::Super
                                                  : Interpolation::Linear;
    if (f.format == AV_PIX_FMT_NV12)
      queue<ImageFormat::NV12>(f, nv12_);
    else if (f.format == AV_PIX_FMT_YUV420P || f.format == AV_PIX_FMT_YUVJ420P)
      queue<ImageFormat::YCbCr420Planar>(f, i420_);
    else
      throw std::runtime_error("expected NV12 or YUV420P");
  }

 private:
  using Rgb = NvUtils26::DeviceImageBuffer<
      std::uint8_t, FixedChannels<Channels::C3>, RuntimeWidth{},
      RuntimeHeight{}, NvUtils26::DefaultAllocator, ImageFormat::RGB>;
  template <ImageFormat F>
  using Planes = NvUtils26::DevicePlanarImageBuffer<std::uint8_t, F>;

  // What the frame says it is. Unspecified means BT.601 studio range, which is
  // also what swscale assumes. Rarer matrices are treated as BT.601.
  static ColorSpace colorSpaceOf(const AVFrame& f) {
    using enum ColorSpace;
    const bool full = f.color_range == AVCOL_RANGE_JPEG ||
                      f.format == AV_PIX_FMT_YUVJ420P;
    switch (f.colorspace) {
      case AVCOL_SPC_BT709:
        return full ? BT709FullRange : BT709;
      case AVCOL_SPC_BT2020_NCL:
        return full ? BT2020FullRange : BT2020;
      default:
        return full ? BT601FullRange : BT601;
    }
  }

  static void check(const auto& result) {
    if (!result) throw std::runtime_error(result.error());
  }

  static bool fits(const auto& buffer, int width, int height) {
    return buffer && buffer->width().value == width &&
           buffer->height().value == height;
  }

  void make(std::optional<Rgb>& buffer, int width, int height) {
    if (fits(buffer, width, height)) return;
    buffer.emplace(Channels::C3, Width{std::uint16_t(width)},
                   Height{std::uint16_t(height)}, stream(), stream());
    if (auto ok = buffer->state(); !ok) {
      const std::string error = ok.error();
      buffer.reset();
      throw std::runtime_error(error);
    }
    buffer->setConversionStream(stream());
  }

  void resize(const AVFrame& f, int width, int height) {
    make(full_, f.width, f.height);
    const bool same = fits(small_, width, height);
    make(small_, width, height);
    if (same && host_) return;
    bytes_ = std::size_t(3) * width * height;
    host_.reset();
    auto host = NvUtils26::makePinnedBuffer(bytes_);
    check(host);
    host_ = std::move(*host);
  }

  template <ImageFormat F>
  static auto view(const AVFrame& f) {
    const auto plane = [&f](int i, int row, int rows) {
      const auto stride = static_cast<std::size_t>(f.linesize[i]);
      return Plane<const std::uint8_t>{
          std::span<const std::uint8_t>{f.data[i], stride * (rows - 1) + row},
          StrideInBytes{static_cast<std::uint32_t>(stride)}};
    };
    const Width width{std::uint16_t(f.width)};
    const Height height{std::uint16_t(f.height)};
    using View = PlanarImageBufferAdaptor<const std::uint8_t, F>;
    if constexpr (F == ImageFormat::NV12)
      return View{width, height,
                  {plane(0, f.width, f.height),
                   plane(1, f.width, f.height / 2)}};
    else
      return View{width, height,
                  {plane(0, f.width, f.height),
                   plane(1, f.width / 2, f.height / 2),
                   plane(2, f.width / 2, f.height / 2)}};
  }

  template <ImageFormat F>
  void queue(const AVFrame& f, std::optional<Planes<F>>& source) {
    if (!fits(source, f.width, f.height)) {
      source.emplace(Width{std::uint16_t(f.width)},
                     Height{std::uint16_t(f.height)}, stream(), stream());
      if (auto ok = source->state(); !ok) {
        const std::string error = ok.error();
        source.reset();
        throw std::runtime_error(error);
      }
      source->setConversionStream(stream());
    }
    source->setColorSpace(space_);  // chooses the matrix and range
    check(source->fromHost(view<F>(f), stream()));
    check(*full_ = *source);            // colour
    check(*small_ = resized(*full_, how_));  // size: one call on packed RGB
    check(small_->toHost(
        std::span{static_cast<std::uint8_t*>(host_.get()), bytes_}, stream()));
  }

  NvUtils26::CudaStream stream_;  // first, so destroyed last
  std::optional<Planes<ImageFormat::NV12>> nv12_;
  std::optional<Planes<ImageFormat::YCbCr420Planar>> i420_;
  std::optional<Rgb> full_, small_;
  NvUtils26::PinnedBuffer host_;
  std::size_t bytes_ = 0;
  ColorSpace space_ = ColorSpace::BT601;
  Interpolation how_ = Interpolation::Linear;
};

}  // namespace tracking
```

Converting before resizing is deliberate. Resizing NV12 directly works, but it
splits and re-merges the chroma plane with two copy calls per row.

### 4. `Analyzer`

In `Analyzer.cppm`, add `import tracking.preprocess;`, delete `sws_`, and
replace `submit()` and add members:

<!-- file: Analyzer.members -->
```cpp
  void preprocess(const AVFrame& frame);  // queue colour conversion and resize
  void submit();                          // letterbox and queue inference
  std::unique_ptr<Preprocess> pre_;
  int newWidth_ = 0, newHeight_ = 0;
```

In `Analyzer.cpp`, add `import NvUtils26;`. Move `pre_`, `newWidth_` and
`newHeight_` in place of `sws_` in the move constructor, and make the destructor
`= default`. Then:

<!-- file: Analyzer.functions -->
```cpp
cobalt::task<void> Analyzer::open() {
  co_await onPool(pool_, [this] {
    detector_ = std::make_unique<Detector>(engine_);
    pre_ = std::make_unique<Preprocess>();
  });
}

cobalt::task<std::vector<avu::Mark>> Analyzer::process(
    const avu::FramePtr& frame) {
  {
    // The GPU reads the frame and writes pre_: wait even if we unwind
    NvUtils26::StreamGuard guard{pre_->stream()};
    co_await onPool(pool_, [&] { preprocess(*frame); });
    co_await gpuDone(pre_->stream());
    guard.dismiss();
  }
  co_await onPool(pool_, [&] { submit(); });
  co_await gpuDone(detector_->stream());  // Detector's destructor also waits
  std::vector<avu::Mark> marks;
  co_await onPool(pool_, [&] { marks = track(frame->width, frame->height); });
  co_return marks;
}

cobalt::task<void> Analyzer::close() {
  co_await onPool(pool_, [this] {
    pre_.reset();
    detector_.reset();
  });
}

void Analyzer::preprocess(const AVFrame& f) {
  const int iw = engine_.width, ih = engine_.height;
  scale_ = std::min(float(iw) / f.width, float(ih) / f.height);
  newWidth_ = std::max(1, int(f.width * scale_ + .5f));
  newHeight_ = std::max(1, int(f.height * scale_ + .5f));
  padX_ = (iw - newWidth_) / 2;
  padY_ = (ih - newHeight_) / 2;
  pre_->submit(f, newWidth_, newHeight_);
}

void Analyzer::submit() {
  const int iw = engine_.width, ih = engine_.height;
  float* input = detector_->input();
  std::fill_n(input, std::size_t(3) * iw * ih, 114.f / 255.f);
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < newHeight_; ++y) {
      const std::uint8_t* src =
          pre_->rgb() + std::size_t(y) * newWidth_ * 3 + c;
      float* out = input + (std::size_t(c) * ih + y + padY_) * iw + padX_;
      for (int x = 0; x < newWidth_; ++x) out[x] = src[3 * x] / 255.f;
    }
  detector_->submit();
}
```

### Colour and scaling

- **Colour.** The matrix and range come from the source's `ColorSpace`, set above
  from the `AVFrame`. This applies to 8 bit NV12 and planar 4:2:0 converted to
  RGB or BGR on the device. Other YUV to RGB conversions return an error when a
  colour space is set, and left `Unspecified` they use NPP's fixed matrices.
  IppUtils26 (host) conversions do not read it.
- **Scaling.** `Interpolation::Super` averages over the source area when
  shrinking. swscale's bilinear uses a triangle filter, so expect small
  differences, not identical pixels.

Compare detections on your own footage before switching.

### What this does not remove

`avu::Decoder` returns host frames, so with `--nvdec` a frame is still downloaded
and uploaded again. Avoiding that needs the decoder to hand out device pointers,
which is a change to AsyncVideoUtils26.
