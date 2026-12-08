#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace b4 {

constexpr int kMaxM = 128;
// Phase 2.6 adds the explicitly measured Prefill bucket M=64. Existing B4
// binaries and their frozen result manifests are not rebuilt or overwritten.
constexpr std::array<int, 5> kMs{{1, 8, 32, 64, 128}};

struct LinearSpec {
  std::string name;
  int k = 0;
  int n = 0;
  bool has_bias = false;
};

struct LinearWeight {
  LinearSpec spec;
  std::vector<uint16_t> b_kn;  // Original FP16 W[N,K] transposed to normal B[K,N].
  std::vector<float> bias;     // Original FP16 bias expanded exactly to FP32.
};

struct LinearTiming {
  double pack_us = 0;
  double host_to_buffer_us = 0;
  double to_device_us = 0;
  double c_to_device_us = 0;
  double run_us = 0;
  double from_device_us = 0;
  double buffer_to_host_us = 0;
  double observer_us = 0;
  double bias_us = 0;
  double guard_us = 0;
  double e2e_us = 0;
};

struct ColdTiming {
  double create_us = 0;
  double buffer_allocate_us = 0;
  double weight_bind_us = 0;
  double weight_upload_us = 0;
  double ac_bind_us = 0;
  int weight_bind_count = 0;
  int weight_upload_count = 0;
  int ac_bind_count = 0;
  double weight_switch_copy_us = 0;
  double weight_switch_b_protect_us = 0;
  double weight_switch_b_memcpy_us = 0;
  double weight_switch_to_device_us = 0;
  double weight_switch_rebind_us = 0;
  double weight_switch_finite_scan_us = 0;
  double weight_switch_backup_copy_us = 0;
  double weight_switch_spec_update_us = 0;
  double weight_switch_call_wall_us = 0;
  int weight_switch_count = 0;
};

class LinearEngine {
 public:
  virtual ~LinearEngine() = default;
  virtual void set_component_timing(bool enabled) { (void)enabled; }
  virtual void set_batched_guard(bool enabled) { (void)enabled; }
  virtual void set_m(int m) = 0;
  virtual LinearTiming linear(const float* input, float* output, size_t output_count, bool full_guard) = 0;
  virtual const LinearWeight& weight() const = 0;
  virtual const std::vector<uint16_t>& last_a() const = 0;
  virtual const std::vector<float>& last_pre_bias() const = 0;
};

std::vector<LinearWeight> load_linear_weights(const std::string& packed_dir,
                                               const std::string& original_fp16_dir);
std::vector<uint16_t> pack_a_fp16(const float* input, int m, int k);
void replay_gemm(const uint16_t* a, const uint16_t* b, float* c, int m, int k, int n);

class ReplayLinear final : public LinearEngine {
 public:
  explicit ReplayLinear(LinearWeight weight, std::vector<int> supported_m = {});
  void set_m(int m) override;
  LinearTiming linear(const float* input, float* output, size_t output_count, bool full_guard) override;
  const LinearWeight& weight() const override { return weight_; }
  const std::vector<uint16_t>& last_a() const override { return a_; }
  const std::vector<float>& last_pre_bias() const override { return pre_bias_; }
 private:
  LinearWeight weight_;
  std::vector<int> supported_m_;
  int m_ = 0;
  std::vector<uint16_t> a_;
  std::vector<float> pre_bias_;
};
}
