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

// Helpers for work where some items are missing or fail and the rest go on

export module ImageUtils26:Present;

import std;

export namespace ImageUtils26 {

// Keeps the errors of both results, one per line
inline std::expected<void, std::string> merge(
    std::expected<void, std::string> first,
    const std::expected<void, std::string>& second) {
  if (second) return first;
  if (first) return second;
  return std::unexpected{first.error() + '\n' + second.error()};
}

// Calls f on the value of every item that has one (std::optional, std::expected
// or a pointer). All of them are visited and all errors are returned.
std::expected<void, std::string> forEachPresent(auto&& f, auto&&... items) {
  std::expected<void, std::string> result{};
  template for (auto&& item : {items...}) {
    if (item) result = merge(std::move(result), f(*item));
  }
  return result;
}

}  // namespace ImageUtils26
