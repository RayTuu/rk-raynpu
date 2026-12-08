#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace q712 {
constexpr std::size_t kPrompt = 220;
constexpr std::size_t kCapacity = 256;
// Q7's image fixture uses the first 200 rows. Q10 reuses the same
// position-aware block implementation through the full 256-slot request.
constexpr std::size_t kLastAppend = 255;
constexpr std::size_t kChunk = 25;
constexpr std::size_t kChunkedEnd = 256;
constexpr std::int64_t kDelta = -182;
constexpr std::int64_t kImageToken = 248056;
constexpr std::int64_t kFeedback = 2665;
using Rope = std::array<std::int64_t, 3>;

inline bool FullChunk(std::size_t position, std::size_t m) {
  return m == kChunk && position < kChunkedEnd && position % kChunk == 0;
}

inline bool ValidStep(std::size_t position, std::size_t m) {
  return FullChunk(position, m) || (m == 1 && position <= kLastAppend);
}

inline std::size_t PromptWidth(bool chunked, std::size_t position) {
  if (position >= kPrompt) throw std::invalid_argument("Q712 prompt position outside fixture");
  if (!chunked || position >= kChunkedEnd) return 1;
  if (!FullChunk(position, kChunk)) throw std::invalid_argument("Q712 prompt chunk not aligned");
  return kChunk;
}

inline std::size_t Axis(std::size_t pair) {
  // [11,11,10] interleaving. H includes pair 31, W ends at pair 29.
  if (pair % 3 == 1 && pair < 33) return 1;
  if (pair % 3 == 2 && pair < 30) return 2;
  return 0;
}

inline Rope FixtureRope(std::size_t physical) {
  if (physical < 4) {
    const auto p = static_cast<std::int64_t>(physical);
    return {{p, p, p}};
  }
  if (physical < 200) {
    const auto k = static_cast<std::int64_t>(physical - 4);
    return {{4, 4 + k / 14, 4 + k % 14}};
  }
  if (physical > kLastAppend) throw std::invalid_argument("Q712 rotary position outside request");
  const auto p = static_cast<std::int64_t>(physical) + kDelta;
  return {{p, p, p}};
}
}  // namespace q712
