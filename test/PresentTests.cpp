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

// Runs on the host only

import std;
import ImageUtils26;

int main() {
  int failures = 0;
  const auto check = [&](bool ok, std::string_view what) {
    if (!ok) {
      std::println("FAILED: {}", what);
      ++failures;
    }
  };

  std::optional<int> one{1}, none, two{2}, three{3};
  int visited = 0;
  const auto result = ImageUtils26::forEachPresent(
      [&](int value) -> std::expected<void, std::string> {
        ++visited;
        if (value > 1) return std::unexpected{std::to_string(value)};
        return {};
      },
      one, none, two, three);

  check(visited == 3, "every present item is visited");
  check(!result && result.error() == "2\n3", "every error is kept");
  check(ImageUtils26::forEachPresent(
            [](int) -> std::expected<void, std::string> { return {}; }, none)
            .has_value(),
        "nothing present is not an error");

  return failures == 0 ? 0 : 1;
}
