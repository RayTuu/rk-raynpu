#pragma once
#include <cstddef>
#include <atomic>
namespace bq622 {
struct DecodeView {
  const float* convolved;
  const float* a;
  const float* b;
  const float* a_log;
  const float* dt_bias;
  float* state;
  float* core;
};
extern bool simd_decode;
extern std::atomic<bool> fault_s_armed, fault_s_fired;
void ParseConfiguration();
void DecodeNeon4Head(const DecodeView& view, std::size_t head);
void DecodeNeon4Lane(void* opaque, int lane);
}
