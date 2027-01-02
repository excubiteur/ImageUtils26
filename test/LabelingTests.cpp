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

// Needs a CUDA device. Covers every input type, sizes known only at run time
// and a batch with a missing image.

#include <npp.h>

import std;
import NvUtils26;

using ImageUtils26::Channels;
using ImageUtils26::Height;
using ImageUtils26::RuntimeHeight;
using ImageUtils26::RuntimeWidth;
using ImageUtils26::Width;

// Two separate squares on a background
template <NvUtils26::NppData T>
std::expected<NvUtils26::LabelingImage<T, RuntimeWidth{}, RuntimeHeight{}>,
              std::string>
makeImage(std::uint16_t width, std::uint16_t height) {
  std::vector<T> host(std::size_t{width} * height);
  for (int y = 1; y < 3; ++y)
    for (int x = 1; x < 3; ++x) {
      host[y * width + x] = 1;
      host[y * width + x + 4] = 1;
    }

  return NvUtils26::HostImageBuffer<T, Channels::C1, RuntimeWidth{},
                                    RuntimeHeight{}>{
      std::span{host}, Channels::C1, Width{width}, Height{height}}
      .toDevice()
      .and_then([](auto&& input) {
        return NvUtils26::makeLabelingImage(std::move(input));
      });
}

template <NvUtils26::NppData T>
std::expected<void, std::string> check(
    const NvUtils26::StreamWorkspace& workspace) {
  const auto& ctx = workspace.context();

  auto first = makeImage<T>(8, 8);
  if (!first) return std::unexpected{first.error()};
  auto second = makeImage<T>(13, 5);
  if (!second) return std::unexpected{second.error()};

  using Image = typename decltype(first)::value_type;
  std::array<int, 2> single{};
  std::size_t i = 0;
  template for (Image* image : {&*first, &*second}) {
    auto compressed = image->label(nppiNormInf, workspace).and_then([&](auto&&) {
      return image->compress(ctx);
    });
    if (!compressed) return std::unexpected{compressed.error()};
    single[i++] = compressed->count;
  }

  return NvUtils26::makeLabelingBatch(std::optional<Image&>{*first},
                                      std::optional<Image&>{},
                                      std::optional<Image&>{*second})
      .and_then([&](auto&& batch) {
        return batch.label(nppiNormInf, ctx).and_then([&](auto&&) {
          return batch.compress(ctx);
        });
      })
      .and_then([&](const auto& result) -> std::expected<void, std::string> {
        const auto& counts = result.counts;
        if (single[0] > 0 && counts[0] == single[0] && !counts[1] &&
            counts[2] == single[1])
          return {};
        return std::unexpected{"batch and single image counts differ"};
      });
}

int main() {
  const auto result =
      NvUtils26::makeStreamContext()
          .and_then(NvUtils26::StreamWorkspace::create)
          .and_then([](const NvUtils26::StreamWorkspace& workspace) {
            return check<Npp8u>(workspace)
                .and_then([&] { return check<Npp16u>(workspace); })
                .and_then([&] { return check<Npp32u>(workspace); });
          });

  if (!result) {
    std::println("FAILED: {}", result.error());
    return 1;
  }
  return 0;
}
