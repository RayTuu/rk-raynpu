#pragma once
#include "../qwen35_v02/reused/common/fp16.h"
#include <cstddef>
#include <cstdint>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace bq58 {
// Returns false before SDK access for NaN, infinity, or FP16 overflow.
// The caller owns the complete destination for the duration of all consumers.
inline bool PackInput(const float* source, std::uint16_t* destination, std::size_t count,
                      bool request_neon, bool* used_neon = nullptr) {
  if (!source || !destination) return false;
  bool neon = false;
#if defined(__aarch64__)
  std::uint64_t fpcr = 0;
  asm volatile("mrs %0, fpcr" : "=r"(fpcr));
  // RMode, FZ and FZ16 must match the scalar RNE reference semantics.
  neon = request_neon && (fpcr & ((3ull << 22) | (1ull << 24) | (1ull << 19))) == 0;
  std::size_t i = 0;
  if (neon) {
    for (; i + 4 <= count; i += 4) {
      const float32x4_t v = vld1q_f32(source + i);
      const float16x4_t h = vcvt_f16_f32(v);
      vst1_u16(destination + i, vreinterpret_u16_f16(h));
      for (std::size_t j = 0; j < 4; ++j) if (!b3::is_finite_half(destination[i + j])) return false;
    }
  }
  for (; i < count; ++i) {
    destination[i] = b3::float_to_half(source[i]);
    if (!b3::is_finite_half(destination[i])) return false;
  }
#else
  (void)request_neon;
  for (std::size_t i = 0; i < count; ++i) {
    destination[i] = b3::float_to_half(source[i]);
    if (!b3::is_finite_half(destination[i])) return false;
  }
#endif
  if (used_neon) *used_neon = neon;
  return true;
}
}
