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

// Union-Find label markers and label compression, single image and batched.
// Sizes may be fixed or known only at run time: both are read from the buffers.

module;

#include <cuda_runtime.h>
#include <nppi_filtering_functions.h>
#include <nppworkspace.h>

export module NvUtils26:Labeling;

import std;
export import MetaUtils26;
export import ImageUtils26;
import :Allocator;
import :DataType;
import :DeviceBuffer;
import :DeviceImageBuffer;
import :Error;
import :HostImageBuffer;
import :NppError;
import :Reflect;

// Not exported: invisible to importers.
namespace NvUtils26::LabelingPrivate {

// NPP names the type only once when source and labels are both 32u
template <NppData T>
consteval std::string LabelMarkersName(std::string_view function,
                                       std::string_view suffix) {
  std::string name = "nppi" + std::string(function) + "_" +
                     std::string(ComponentName<T>);
  if (!std::same_as<T, Npp32u>) name += "32u";
  return name + "_C1R" + std::string(suffix);
}

// For transform_error: says which call failed
inline auto in(std::string_view function) {
  return [function](const std::string& error) {
    return std::format("{}: {}", function, error);
  };
}

// The tightly packed row step and the size that NPP wants
int step(const auto& buffer) {
  return static_cast<int>(buffer.rowSizeInBytes().value);
}
NppiSize roi(const auto& buffer) {
  return {buffer.width().value, buffer.height().value};
}

// A fixed number of values in device memory
template <typename T, std::size_t N>
class DeviceArray : public DeviceBuffer<DefaultAllocator> {
 public:
  DeviceArray() { allocate(std::nullopt, N * sizeof(T)); }

  T* ptr() { return static_cast<T*>(memory()); }

  std::expected<void, std::string> fromHost(const std::array<T, N>& values) {
    return state().and_then([&] {
      return checkResult(cudaMemcpy(memory(), values.data(), sizeof(values),
                                    cudaMemcpyHostToDevice));
    });
  }

  // Waits for the stream
  std::expected<std::array<T, N>, std::string> toHost(cudaStream_t stream) {
    std::array<T, N> values{};
    return checkResult(cudaMemcpyAsync(values.data(), memory(), sizeof(values),
                                       cudaMemcpyDeviceToHost, stream))
        .and_then([&] { return checkResult(cudaStreamSynchronize(stream)); })
        .transform([&] { return values; });
  }
};

}  // namespace NvUtils26::LabelingPrivate

export namespace NvUtils26 {

// A stream context with an NPP workspace: a device scratch buffer that grows on
// demand and that NPP uses when a function is given no buffer of its own
class StreamWorkspace {
 public:
  static std::expected<StreamWorkspace, std::string> create(
      NppStreamContext context) {
    StreamWorkspace workspace{context};
    return checkStatus(nppiWorkspaceCreate(&workspace.m_context))
        .and_then(warningAsError)
        .transform_error(LabelingPrivate::in("nppiWorkspaceCreate"))
        .transform([&] { return std::move(workspace); });
  }

  ~StreamWorkspace() { cleanup(); }

  // move only
  StreamWorkspace(StreamWorkspace&& other) noexcept
      : m_context(other.m_context) {
    other.m_context.hWorkspace = 0;
  }
  StreamWorkspace& operator=(StreamWorkspace&& other) noexcept {
    if (this != &other) {
      cleanup();
      m_context = other.m_context;
      other.m_context.hWorkspace = 0;
    }
    return *this;
  }

  const NppStreamContext& context() const { return m_context; }

 private:
  explicit StreamWorkspace(const NppStreamContext& context)
      : m_context(context) {}

  void cleanup() {
    if (m_context.hWorkspace) nppiWorkspaceDestroy(&m_context);
  }

  NppStreamContext m_context;
};

struct CompressedLabels {
  int count{};  // the new largest label
  NppResult status;
};

inline constexpr std::size_t minimumBatchSize = 2;  // required by NPP

template <NppData T, std::size_t N>
class LabelingBatch;

// An input image together with everything that labeling it needs. The labels
// and the scratch buffer are made to match the input, so they cannot disagree.
template <NppData T, auto Width, auto Height,
          typename Allocator = DefaultAllocator>
class LabelingImage {
 public:
  using DataType = T;
  using Input = DeviceImageBuffer<T, ImageUtils26::Channels::C1, Width, Height,
                                  Allocator>;
  using Labels = DeviceImageBuffer<Npp32u, ImageUtils26::Channels::C1, Width,
                                   Height, Allocator>;

  static std::expected<LabelingImage, std::string> create(Input input) {
    const std::size_t pixels =
        std::size_t{input.width().value} * input.height().value;
    if (pixels == 0 || pixels > std::numeric_limits<int>::max())
      return std::unexpected{
          std::format("Cannot label an image of {} pixels", pixels)};

    Labels labels{input.channels(), input.width(), input.height()};
    LabelingImage image{std::move(input), std::move(labels),
                        static_cast<int>(pixels)};

    return image.m_input.state()
        .and_then([&] { return image.m_labels.state(); })
        .and_then([&] {
          return checkStatus(nppiCompressMarkerLabelsGetBufferSize_32u_C1R(
                                 image.m_pixels, &image.m_scratchSize))
              .and_then(warningAsError)
              .transform_error(LabelingPrivate::in(
                  "nppiCompressMarkerLabelsGetBufferSize"));
        })
        .and_then([&] {
          image.m_scratch.allocate(std::nullopt, image.m_scratchSize);
          return image.m_scratch.state();
        })
        .transform([&] { return std::move(image); });
  }

  // norm: nppiNormInf for 8 way connectivity, nppiNormL1 for 4 way
  std::expected<NppResult, std::string> label(NppiNorm norm,
                                              const StreamWorkspace& workspace) {
    static constexpr auto func = MetaUtils26::FindGlobalFunction(
        LabelingPrivate::LabelMarkersName<T>("LabelMarkersUF", "_Ctx"));
    static_assert(std::meta::is_function(func), "Input format not supported!");

    return checkStatus([:func:](
               m_input.ptr(), LabelingPrivate::step(m_input), m_labels.ptr(),
               LabelingPrivate::step(m_labels), LabelingPrivate::roi(m_input),
               norm, nullptr, workspace.context()))
        .transform_error(LabelingPrivate::in("nppiLabelMarkersUF"));
  }

  // Renumbers the labels in place
  std::expected<CompressedLabels, std::string> compress(
      const NppStreamContext& ctx) {
    int count = 0;
    return checkStatus(nppiCompressMarkerLabelsUF_32u_C1IR_Ctx(
                           m_labels.ptr(), LabelingPrivate::step(m_labels),
                           LabelingPrivate::roi(m_labels), m_pixels, &count,
                           scratch(), ctx))
        .transform_error(LabelingPrivate::in("nppiCompressMarkerLabelsUF"))
        .transform([&](NppResult status) {
          return CompressedLabels{count, std::move(status)};
        });
  }

  // The labels, row by row, after waiting for the stream
  std::expected<std::vector<Npp32u>, std::string> download(
      cudaStream_t stream) const {
    std::vector<Npp32u> host(m_pixels);
    return m_labels.toHost(std::span{host}, stream)
        .and_then([&](auto&&) {
          return checkResult(cudaStreamSynchronize(stream));
        })
        .transform([&] { return std::move(host); });
  }

 private:
  LabelingImage(Input input, Labels labels, int pixels)
      : m_input(std::move(input)),
        m_labels(std::move(labels)),
        m_pixels(pixels) {}

  Npp8u* scratch() { return static_cast<Npp8u*>(m_scratch.memory()); }

  template <NppData, std::size_t>
  friend class LabelingBatch;

  Input m_input;
  Labels m_labels;
  DeviceBuffer<Allocator> m_scratch;
  int m_scratchSize{};
  int m_pixels;
};

template <NppData T, auto Width, auto Height, typename Allocator>
auto makeLabelingImage(DeviceImageBuffer<T, ImageUtils26::Channels::C1, Width,
                                         Height, Allocator>
                           input) {
  return LabelingImage<T, Width, Height, Allocator>::create(std::move(input));
}

// Up to N images labeled with one NPP call per step. Missing images are left
// out. It refers to the images, which must outlive it.
template <NppData T, std::size_t N>
class LabelingBatch {
 public:
  struct Compressed {
    // In the order of the images passed in; empty where one was missing
    std::array<std::optional<int>, N> counts;
    NppResult status;
  };

  template <typename... Images>
    requires(sizeof...(Images) == N)
  static std::expected<LabelingBatch, std::string> create(
      std::optional<Images&>... images) {
    LabelingBatch batch;
    std::array<NppiImageDescriptor, N> inputs{};
    std::array<NppiImageDescriptor, N> labels{};
    std::array<NppiBufferDescriptor, N> scratch{};

    std::size_t position = 0;
    template for (auto image : {images...}) {
      if (image) {
        const int i = batch.m_count++;
        const NppiSize size = LabelingPrivate::roi(image->m_input);
        batch.m_positions[i] = position;
        inputs[i] = {image->m_input.ptr(),
                     LabelingPrivate::step(image->m_input), size};
        labels[i] = {image->m_labels.ptr(),
                     LabelingPrivate::step(image->m_labels), size};
        scratch[i] = {image->scratch(), image->m_scratchSize};
        batch.m_maxSize = {std::max(batch.m_maxSize.width, size.width),
                           std::max(batch.m_maxSize.height, size.height)};
        batch.m_scratchSize =
            std::max(batch.m_scratchSize, image->m_scratchSize);
      }
      ++position;
    }

    if (batch.m_count < static_cast<int>(minimumBatchSize))
      return std::unexpected{std::format(
          "A batch needs at least {} images, {} present", minimumBatchSize,
          batch.m_count)};

    return batch.m_inputs.fromHost(inputs)
        .and_then([&] { return batch.m_labels.fromHost(labels); })
        .and_then([&] { return batch.m_scratch.fromHost(scratch); })
        .and_then([&] { return batch.m_counts.fromHost({}); })
        .transform([&] { return std::move(batch); });
  }

  std::expected<NppResult, std::string> label(NppiNorm norm,
                                              const NppStreamContext& ctx) {
    static constexpr auto func = MetaUtils26::FindGlobalFunction(
        LabelingPrivate::LabelMarkersName<T>("LabelMarkersUFBatch",
                                             "_Advanced_Ctx"));
    static_assert(std::meta::is_function(func), "Input format not supported!");

    return checkStatus([:func:](m_inputs.ptr(), m_labels.ptr(), m_count,
                                m_maxSize, norm, ctx))
        .transform_error(LabelingPrivate::in("nppiLabelMarkersUFBatch"));
  }

  std::expected<Compressed, std::string> compress(const NppStreamContext& ctx) {
    return checkStatus(nppiCompressMarkerLabelsUFBatch_32u_C1IR_Advanced_Ctx(
               m_labels.ptr(), m_scratch.ptr(), m_counts.ptr(), m_count,
               m_maxSize, m_scratchSize, ctx))
        .transform_error(
            LabelingPrivate::in("nppiCompressMarkerLabelsUFBatch"))
        .and_then([&](NppResult status) {
          return m_counts.toHost(ctx.hStream).transform([&](const auto& values) {
            Compressed result{.counts = {}, .status = std::move(status)};
            for (int i = 0; i < m_count; ++i)
              result.counts[m_positions[i]] = static_cast<int>(values[i]);
            return result;
          });
        });
  }

 private:
  LabelingBatch() = default;

  int m_count{};
  int m_scratchSize{};
  NppiSize m_maxSize{};
  std::array<std::size_t, N> m_positions{};
  LabelingPrivate::DeviceArray<NppiImageDescriptor, N> m_inputs;
  LabelingPrivate::DeviceArray<NppiImageDescriptor, N> m_labels;
  LabelingPrivate::DeviceArray<NppiBufferDescriptor, N> m_scratch;
  LabelingPrivate::DeviceArray<Npp32u, N> m_counts;
};

template <typename First, typename... Rest>
  requires(std::same_as<typename First::DataType, typename Rest::DataType> &&
           ...)
auto makeLabelingBatch(std::optional<First&> first,
                       std::optional<Rest&>... rest) {
  return LabelingBatch<typename First::DataType,
                       1 + sizeof...(Rest)>::create(first, rest...);
}

}  // namespace NvUtils26
