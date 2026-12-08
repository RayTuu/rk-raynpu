#pragma once
#include <cstdint>
#include <cstring>

namespace b3 {

inline uint16_t float_to_half(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  const uint32_t exp = (bits >> 23) & 0xffu;
  uint32_t mant = bits & 0x7fffffu;
  if (exp == 255) return static_cast<uint16_t>(sign | 0x7c00u | (mant ? ((mant >> 13) | 0x0200u) : 0));
  const int e = static_cast<int>(exp) - 127 + 15;
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  if (e <= 0) {
    if (e < -10) return sign;
    mant |= 0x800000u;
    const int shift = 14 - e;
    const uint32_t truncated = mant >> shift;
    const uint32_t remainder = mant & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1);
    return static_cast<uint16_t>(sign | (truncated + (remainder > halfway || (remainder == halfway && (truncated & 1u)))));
  }
  const uint32_t truncated = mant >> 13;
  const uint32_t remainder = mant & 0x1fffu;
  const uint32_t rounded = truncated + (remainder > 0x1000u || (remainder == 0x1000u && (truncated & 1u)));
  if (rounded == 0x400u) return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e + 1) << 10));
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e) << 10) | rounded);
}

inline float half_to_float(uint16_t half) {
  const uint32_t sign = static_cast<uint32_t>(half & 0x8000u) << 16;
  uint32_t exp = (half >> 10) & 0x1fu;
  uint32_t mant = half & 0x03ffu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) bits = sign;
    else {
      int e = -14;
      while ((mant & 0x0400u) == 0) { mant <<= 1; --e; }
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | ((mant & 0x03ffu) << 13);
    }
  } else if (exp == 31) bits = sign | 0x7f800000u | (mant << 13);
  else bits = sign | ((exp + 112u) << 23) | (mant << 13);
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

// IEEE-754 binary16 exponent=all ones encodes Inf or NaN. This check is used
// before handing application-packed A to the MatMul device API.
inline bool is_finite_half(uint16_t half) {
  return (half & 0x7c00u) != 0x7c00u;
}

}  // namespace b3
