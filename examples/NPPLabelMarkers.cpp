// This is a C++26 version of
// https://github.com/NVIDIA/CUDALibrarySamples/blob/master/NPP/batchedLabelMarkersAndCompression/batchedLabelMarkersAndCompression.cpp
//
// Connected regions of five images are labeled and the labels compressed,
// first one image at a time and then all in one batch.
//
// What goes wrong decides what happens next:
// - A file that cannot be read makes that image missing. The others go on.
// - A failed allocation or upload stops the program.
// - Any other failure is reported, the work that does not depend on it is still
//   done, and the exit code says that something failed.
// - An NPP warning is printed and processing goes on.
// - With a single image the batch stage is skipped.

#include <npp.h>

import std;
import NvUtils26;
import MetaUtils26;

using namespace NvUtils26::Abbreviated;
using ImageUtils26::forEachPresent;
using ImageUtils26::merge;

const auto path = std::filesystem::path("../images/");

std::expected<void, std::string> loadRaw(std::span<std::byte> data,
                                         const std::filesystem::path& file) {
  std::ifstream stream(file, std::ios::binary);

  if (!stream.read(reinterpret_cast<char*>(data.data()), data.size()))
    return std::unexpected{std::format("Could not read {} bytes from {}",
                                       data.size(), file.string())};
  return {};
}

std::expected<void, std::string> saveRaw(std::span<const std::byte> data,
                                         const std::filesystem::path& file) {
  std::ofstream stream(file, std::ios::binary);

  if (!stream.write(reinterpret_cast<const char*>(data.data()), data.size()) ||
      !stream.flush())
    return std::unexpected{std::format("Could not write {}", file.string())};
  return {};
}

// For transform_error: says where an error came from
auto during(std::string_view what) {
  return [what](const std::string& error) {
    return std::format("{}: {}", what, error);
  };
}

// A warning is a successful result: print it and carry on
void warn(std::string_view what, const NvUtils26::NppResult& result) {
  if (const auto* warning = std::get_if<NvUtils26::NppWarning>(&result))
    std::println("{} warning: {}", what, warning->message);
}

void report(std::string_view name, std::string_view stage, int count) {
  std::println("{}_{} succeeded, compressed label count is {}.", name, stage,
               count);
}

std::expected<void, std::string> requireLabels(std::string_view name,
                                               int count) {
  if (count > 0) return {};
  return std::unexpected{std::format("{}: no labels", name)};
}

template <std::uint16_t Columns, std::uint16_t Rows>
struct Picture {
  using Size = NvUtils26::ImageProperties<C1, W{Columns}, H{Rows}>;
  using Input = typename Size::template WithChannelDataType<Npp8u>;
  using Image = NvUtils26::LabelingImage<Npp8u, Size::Width, Size::Height>;

  std::string_view name;
  Image image;

  // Empty if the file cannot be read; an error if the device fails
  static std::expected<std::optional<Picture>, std::string> load(
      std::string_view name, std::string_view file, cudaStream_t stream) {
    std::vector<Npp8u> host(Input::elementCount);
    const auto source =
        path / std::format("{}_{}x{}_8u.raw", file, Columns, Rows);

    if (auto read = loadRaw(std::as_writable_bytes(std::span{host}), source);
        !read) {
      std::println("Skipped: {}", read.error());
      return std::optional<Picture>{};
    }

    return typename Input::HostImageBuffer{std::span{host}}
        .toDevice(stream)
        .and_then([&](auto&& input) {
          // The host memory must stay until the upload has finished
          return NvUtils26::checkResult(cudaStreamSynchronize(stream))
              .and_then([&] {
                return NvUtils26::makeLabelingImage(std::move(input));
              });
        })
        .transform([&](Image&& image) {
          return std::optional{Picture{name, std::move(image)}};
        })
        .transform_error(during(name));
  }

  // Downloads the labels and writes them to a file named after the stage
  std::expected<void, std::string> save(std::string_view stage,
                                        cudaStream_t stream) const {
    const auto file = path / std::format("{}_{}_8Way_{}x{}_32u.raw", name,
                                         stage, Columns, Rows);

    return image.download(stream).and_then([&](const auto& labels) {
      return saveRaw(std::as_bytes(std::span{labels}), file);
    });
  }
};

// Stage 1: one image at a time
std::expected<void, std::string> processOne(
    auto& picture, const NvUtils26::StreamWorkspace& workspace) {
  const auto& ctx = workspace.context();

  return picture.image.label(nppiNormInf, workspace)
      .and_then([&](const auto& result) {
        warn("LabelMarkersUF", result);
        // Compression does not depend on this file having been written
        const auto saved = picture.save("LabelMarkersUF", ctx.hStream);

        return merge(
            saved,
            picture.image.compress(ctx).and_then([&](const auto& compressed) {
              warn("CompressMarkerLabelsUF", compressed.status);
              report(picture.name, "CompressedMarkerLabelsUF",
                     compressed.count);
              return requireLabels(picture.name, compressed.count)
                  .and_then([&] {
                    return picture.save("CompressedMarkerLabelsUF",
                                        ctx.hStream);
                  });
            }));
      })
      .transform_error(during(picture.name));
}

// Stage 2: all present images with one NPP call per step
template <typename... Pictures>
std::expected<void, std::string> processBatch(
    const NppStreamContext& ctx, std::optional<Pictures>&... pictures) {
  const auto present = (std::size_t{pictures.has_value()} + ...);
  if (present == 0) return std::unexpected{"No image could be loaded"};
  if (present < NvUtils26::minimumBatchSize) {
    std::println("Batch stage skipped: only one image");
    return {};
  }

  const auto imageOf = [](auto& picture) {
    return picture.transform([](auto& p) -> auto& { return p.image; });
  };
  const auto saveAll = [&](std::string_view stage) {
    return forEachPresent(
        [&](auto& picture) { return picture.save(stage, ctx.hStream); },
        pictures...);
  };

  return NvUtils26::makeLabelingBatch(imageOf(pictures)...)
      .and_then([&](auto&& batch) {
        return batch.label(nppiNormInf, ctx).and_then([&](const auto& result) {
          warn("LabelMarkersUFBatch", result);
          const auto saved = saveAll("LabelMarkersUFBatch");

          return merge(
              saved,
              batch.compress(ctx).and_then([&](const auto& compressed) {
                warn("CompressMarkerLabelsUFBatch", compressed.status);

                std::expected<void, std::string> labeled{};
                std::size_t position = 0;
                template for (auto& picture : {pictures...}) {
                  const auto count = compressed.counts[position++];
                  if (picture) {
                    report(picture->name, "CompressedMarkerLabelsUFBatch",
                           *count);
                    labeled =
                        merge(labeled, requireLabels(picture->name, *count));
                  }
                }
                return merge(labeled,
                             saveAll("CompressedMarkerLabelsUFBatch"));
              }));
        });
      })
      .transform_error(during("Batch"));
}

std::expected<void, std::string> processAll(
    const NvUtils26::StreamWorkspace& workspace) {
  const auto stream = workspace.context().hStream;

  // The first device failure stops the loading
  return MetaUtils26::ExpectedTuple(
             [&] { return Picture<512, 512>::load("Lena", "lena", stream); })
      .Append([&] {
        return Picture<512, 512>::load("CT_skull", "CT_skull", stream);
      })
      .Append([&] {
        return Picture<509, 335>::load("PCB_METAL", "PCB_METAL", stream);
      })
      .Append([&] { return Picture<1024, 683>::load("PCB2", "PCB2", stream); })
      .Append([&] { return Picture<1280, 720>::load("PCB", "PCB", stream); })
      .and_then([&](auto&& loaded) {
        return std::apply(
            [&](auto&... picture) {
              const auto alone = forEachPresent(
                  [&](auto& one) { return processOne(one, workspace); },
                  picture...);
              return merge(alone,
                           processBatch(workspace.context(), picture...));
            },
            loaded);
      });
}

std::expected<void, std::string> run() {
  return NvUtils26::makeStreamContext()
      .and_then(NvUtils26::StreamWorkspace::create)
      .and_then(processAll);
}

int main() {
  if (auto result = run(); !result) {
    std::println("{}", result.error());
    return 1;
  }
  return 0;
}
