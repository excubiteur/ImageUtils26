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

// Looks up nppi colour and geometry functions by name. A module of its own, not a
// partition, so that its global module fragment holds only what is searched.
module;

#include <nppi_color_conversion.h>
#include <nppi_geometry_transforms.h>
#include <nppi_data_exchange_and_initialization.h>

export module NvUtils26.Nppi;

import std;

// Not exported, but reachable from the template below
namespace NvUtils26::ColorPrivate {

consteval std::vector<std::meta::info> collect() {
  std::vector<std::meta::info> found;
  for (auto member : std::meta::members_of(
           ^^::, std::meta::access_context::current()))
    if (std::meta::is_function(member) && std::meta::has_identifier(member)) {
      const auto name = std::meta::identifier_of(member);
      const bool colour =
          name.ends_with("R_Ctx") &&
          (name.contains("To") || name.starts_with("nppiSwapChannels_") ||
           name.starts_with("nppiCopy_") || name.starts_with("nppiYCbCr4") ||
           name.starts_with("nppiDup_"));
      const bool geometry = name.starts_with("nppiResize") ||
                            name.starts_with("nppiTranspose_") ||
                            name.starts_with("nppiMirror_") ||
                            name.starts_with("nppiRotate_");
      if (name.starts_with("nppi") && (colour || geometry))
        found.push_back(member);
    }
  return found;
}

// FNV-1a
consteval std::uint64_t hashOf(std::string_view name) {
  std::uint64_t hash{14695981039346656037ull};
  for (const char c : name)
    hash = (hash ^ static_cast<unsigned char>(c)) * 1099511628211ull;
  return hash;
}

struct Entry {
  std::uint64_t hash;
  std::meta::info function;
};

// Sorted by hash, which is much cheaper to compare than names
consteval std::vector<Entry> sorted() {
  std::vector<Entry> entries;
  for (auto function : collect())
    entries.push_back({hashOf(std::meta::identifier_of(function)), function});
  std::ranges::sort(entries, {}, &Entry::hash);
  return entries;
}

inline constexpr auto functions = std::define_static_array(sorted());

}  // namespace NvUtils26::ColorPrivate

export namespace NvUtils26 {

// The null reflection if the library has no such function
consteval std::meta::info findFunction(std::string_view name) {
  const auto hash = ColorPrivate::hashOf(name);
  for (auto found = std::ranges::lower_bound(ColorPrivate::functions, hash, {},
                                             &ColorPrivate::Entry::hash);
       found != ColorPrivate::functions.end() && found->hash == hash; ++found)
    if (std::meta::identifier_of(found->function) == name)
      return found->function;
  return {};
}

}  // namespace NvUtils26
