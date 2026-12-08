#pragma once
#include "backends/rknn_matmul/rknn_matmul_backend.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>

namespace b_g3_5_capture {
struct CScan {
  std::size_t a5_words = 0;
  std::size_t a5_longest = 0;
  std::size_t a5_start = 0;
  bool finite = true;
};

// Read-only scan over the application-visible C bytes after FROM_DEVICE.
inline CScan scan(const b4::MatMulCaptureView& v) {
  CScan s; const auto* words = reinterpret_cast<const std::uint32_t*>(v.c);
  std::size_t run = 0, run_start = 0;
  for (std::size_t i = 0; i < v.c_count; ++i) {
    if (!std::isfinite(v.c[i])) s.finite = false;
    if (words[i] == UINT32_C(0xa5a5a5a5)) {
      ++s.a5_words; if (run == 0) run_start = i; ++run;
      if (run > s.a5_longest) { s.a5_longest = run; s.a5_start = run_start; }
    } else run = 0;
  }
  return s;
}

inline void write_file(const std::string& path, const void* p, std::size_t bytes) {
  std::ofstream f(path.c_str(), std::ios::binary);
  if (!f) throw std::runtime_error("capture open " + path);
  if (bytes) f.write(static_cast<const char*>(p), static_cast<std::streamsize>(bytes));
  if (!f) throw std::runtime_error("capture write " + path);
}

inline void save_tensors(const std::string& dir, const b4::MatMulCaptureView& v) {
  write_file(dir + "/A_application_packed.f16le.bin", v.a, v.a_count * sizeof(uint16_t));
  write_file(dir + "/B_application_packed.f16le.bin", v.b, v.b_count * sizeof(uint16_t));
  write_file(dir + "/C_synced_application_visible.f32le.bin", v.c, v.c_count * sizeof(float));
}
}
