#include "b4_linear.h"
#include "fp16.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <stdexcept>

namespace b4 {
namespace {
using Clock = std::chrono::steady_clock;
double us(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::micro>(b - a).count();
}
std::vector<uint16_t> read_half(const std::string& path, size_t n) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) throw std::runtime_error("missing FP16 weight " + path);
  if (file.tellg() != static_cast<std::streamoff>(n * 2)) throw std::runtime_error("FP16 weight bytes mismatch " + path);
  std::vector<uint16_t> out(n);
  file.seekg(0);
  file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n * 2));
  if (!file) throw std::runtime_error("FP16 weight read failed " + path);
  return out;
}
}

std::vector<LinearWeight> load_linear_weights(const std::string& packed_dir,
                                               const std::string& original_fp16_dir) {
  const std::array<LinearSpec, 7> specs{{
      {"q", 512, 512, true}, {"k", 512, 128, true}, {"v", 512, 128, true},
      {"o", 512, 512, true}, {"gate", 512, 1408, false},
      {"up", 512, 1408, false}, {"down", 1408, 512, false}}};
  const std::array<const char*, 7> leaves{{"attn.W_q.bias", "attn.W_k.bias", "attn.W_v.bias",
                                           "attn.W_o.bias", "", "", ""}};
  std::vector<LinearWeight> out;
  out.reserve(specs.size());
  for (size_t i = 0; i < specs.size(); ++i) {
    LinearWeight w;
    w.spec = specs[i];
    w.b_kn = read_half(packed_dir + "/" + w.spec.name + ".B.fp16.bin",
                       static_cast<size_t>(w.spec.k) * w.spec.n);
    if (w.spec.has_bias) {
      auto raw = read_half(original_fp16_dir + "/" + leaves[i] + ".bin", w.spec.n);
      w.bias.resize(w.spec.n);
      for (int n = 0; n < w.spec.n; ++n) w.bias[n] = b3::half_to_float(raw[n]);
    }
    out.push_back(std::move(w));
  }
  return out;
}

std::vector<uint16_t> pack_a_fp16(const float* input, int m, int k) {
  if (!input || m <= 0 || k <= 0) throw std::invalid_argument("A shape/pointer");
  std::vector<uint16_t> out(static_cast<size_t>(m) * k);
  for (size_t i = 0; i < out.size(); ++i) out[i] = b3::float_to_half(input[i]);
  return out;
}

void replay_gemm(const uint16_t* a, const uint16_t* b, float* c, int m, int k, int n) {
  if (!a || !b || !c || m <= 0 || k <= 0 || n <= 0) throw std::invalid_argument("replay GEMM contract");
  for (int row = 0; row < m; ++row) {
    for (int col = 0; col < n; ++col) {
      float acc = 0.0f;
      for (int inner = 0; inner < k; ++inner) {
        acc += b3::half_to_float(a[static_cast<size_t>(row) * k + inner]) *
               b3::half_to_float(b[static_cast<size_t>(inner) * n + col]);
      }
      c[static_cast<size_t>(row) * n + col] = acc;
    }
  }
}

ReplayLinear::ReplayLinear(LinearWeight weight, std::vector<int> supported_m)
    : weight_(std::move(weight)), supported_m_(std::move(supported_m)),
      a_(static_cast<size_t>(kMaxM) * weight_.spec.k),
      pre_bias_(static_cast<size_t>(kMaxM) * weight_.spec.n) {}

void ReplayLinear::set_m(int m) {
  if (supported_m_.empty()) supported_m_.assign(kMs.begin(), kMs.end());
  if (std::find(supported_m_.begin(), supported_m_.end(), m) == supported_m_.end())
    throw std::invalid_argument("unsupported replay M");
  m_ = m;
}

LinearTiming ReplayLinear::linear(const float* input, float* output, size_t output_count, bool /*full_guard*/) {
  if (!m_ || !input || !output) throw std::invalid_argument("replay not initialized");
  if(output_count<static_cast<size_t>(m_)*weight_.spec.n)throw std::invalid_argument("replay output buffer too small");
  LinearTiming t;
  const auto start = Clock::now();
  for (size_t i = 0; i < static_cast<size_t>(m_) * weight_.spec.k; ++i) a_[i] = b3::float_to_half(input[i]);
  const auto packed = Clock::now();
  replay_gemm(a_.data(), weight_.b_kn.data(), pre_bias_.data(), m_, weight_.spec.k, weight_.spec.n);
  const auto computed = Clock::now();
  for (size_t i = 0; i < static_cast<size_t>(m_) * weight_.spec.n; ++i)
    output[i] = pre_bias_[i] + (weight_.spec.has_bias ? weight_.bias[i % weight_.spec.n] : 0.0f);
  const auto end = Clock::now();
  t.pack_us = us(start, packed);
  t.run_us = us(packed, computed);
  t.bias_us = us(computed, end);
  t.e2e_us = us(start, end);
  return t;
}
}
