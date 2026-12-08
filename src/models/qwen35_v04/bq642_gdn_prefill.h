#pragma once
#include "bq622_gdn_decode.h"
namespace bq642 {
extern bool neon_prefill;
void ParseConfiguration();
struct PrefillView { bq622::DecodeView base; std::size_t rows = 25u; };
PrefillView MakePrefillView(const bq622::DecodeView& base, std::size_t m, std::size_t position,
    std::size_t convolved_size, std::size_t a_size, std::size_t b_size,
    std::size_t a_log_size, std::size_t dt_bias_size, std::size_t state_size, std::size_t core_size, bool vision_step = false);
void PrefillNeon4Lane(void* opaque, int lane);
}
