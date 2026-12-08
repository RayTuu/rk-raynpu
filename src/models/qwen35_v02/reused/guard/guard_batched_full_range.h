#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace b_g5_1 {
// Full byte-range scan. Only the comparison granularity changes; all bytes
// [used, capacity) are examined, and any non-canary byte returns false.
inline bool check_canary_full_range(const unsigned char* ptr, std::size_t used,
                                    std::size_t capacity, unsigned char canary) noexcept {
  if (ptr == nullptr || capacity < used) return false;
  std::size_t remaining = capacity - used;
  const unsigned char* cursor = ptr + used;
  while (remaining > 0 &&
         (reinterpret_cast<std::uintptr_t>(cursor) % alignof(std::size_t)) != 0) {
    if (*cursor != canary) return false;
    ++cursor;
    --remaining;
  }
  std::size_t pattern = 0;
  for (std::size_t i = 0; i < sizeof(pattern); ++i)
    pattern = (pattern << 8) | static_cast<std::size_t>(canary);
  while (remaining >= sizeof(pattern)) {
    std::size_t word = 0;
    std::memcpy(&word, cursor, sizeof(word));
    if (word != pattern) {
      for (std::size_t i = 0; i < sizeof(pattern); ++i)
        if (cursor[i] != canary) return false;
    }
    cursor += sizeof(pattern);
    remaining -= sizeof(pattern);
  }
  while (remaining > 0) {
    if (*cursor != canary) return false;
    ++cursor;
    --remaining;
  }
  return true;
}
}  // namespace b_g5_1
