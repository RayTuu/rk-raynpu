#pragma once
#include "b4_linear.h"
#include "rknn_matmul_api.h"
#include "resource_lifecycle_v1.h"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace models { namespace qwen35_v04 { class PreparedLinear; } }

namespace b4 {

enum class CMemoryMode { kLegacy = 0, kSync = 1, kNonCacheable = 2 };
const char* c_memory_mode_name(CMemoryMode mode);

struct MatMulCaptureView {
  int m = 0, k = 0, n = 0;
  const char* name = nullptr;
  const uint16_t* a = nullptr;  // application-owned FP16 packed A
  const uint16_t* b = nullptr;  // application-owned FP16 packed B
  const float* c = nullptr;     // application-visible C after FROM_DEVICE
  std::size_t a_count = 0, b_count = 0, c_count = 0;
  std::size_t a_capacity_bytes = 0, b_capacity_bytes = 0, c_capacity_bytes = 0;
  rknn_matmul_ctx context = 0;
  const int* supported_m = nullptr;
  std::size_t supported_m_count = 0;
  double context_create_us = 0, last_shape_switch_us = 0;
  int weight_bind_count = 0, weight_upload_count = 0, ac_bind_count = 0;
  bool guards_ok = false;
  bool c_dirty_before_device = false, c_to_device_attempted = false;
  int a_to_device_rc = 0, c_to_device_rc = 0, run_rc = 0, c_from_device_rc = 0;
  CMemoryMode c_memory_mode = CMemoryMode::kLegacy;
  uint64_t c_alloc_flags = 0;
  uint32_t c_memory_object_flags = 0;
  uintptr_t c_virt_addr = 0;
  uint64_t c_phys_addr = 0;
  int32_t c_fd = -1, c_offset = 0;
  uint32_t c_allocation_size = 0;
  rknn_matmul_tensor_attr queried_A{}, queried_B{}, queried_C{};
};
struct MatMulUserMemRegion {
  std::string name;
  std::uint32_t bytes = 0;
  std::uint64_t phys_addr = 0;
  std::int32_t fd = -1;
  std::int32_t offset = 0;
};
using MatMulCaptureObserver = void (*)(const MatMulCaptureView&, void*);
using MatMulDiagnosticMutator = void (*)(float*, std::size_t, int, int, int, const char*, void*);
enum class MatMulGuardRegionForTest { kA, kB, kC };

struct Bq58GuardEvidence {
  const void* owner = nullptr;
  std::uint64_t engine_generation = 0, epoch = 0;
  std::uintptr_t context = 0, a = 0, b = 0, c = 0;
  std::size_t a_used = 0, b_used = 0, c_used = 0;
  int m = 0;
  bool complete = false;
};

class Bq58CheckedPackedInput final {
  friend class ::models::qwen35_v04::PreparedLinear;
  friend class MatMulContext;
  const void* owner_ = nullptr;
  const float* source_ = nullptr;
  const uint16_t* data_ = nullptr;
  const std::uint64_t* live_epoch_ = nullptr;
  std::size_t count_ = 0, m_ = 0, k_ = 0;
  std::uint64_t epoch_ = 0, generation_ = 0;
};

class MatMulContext final : public LinearEngine {
 public:
  MatMulContext(LinearWeight weight, int core_mask);
  MatMulContext(LinearWeight weight, int core_mask, std::vector<int> supported_m);
  MatMulContext(LinearWeight weight, int core_mask, std::vector<int> supported_m,
                bool true_static_api, CMemoryMode c_memory_mode = CMemoryMode::kLegacy,
                std::string owner_id = std::string(),
                bg52r1::DestroyObserver destroy_observer = nullptr, void* destroy_opaque = nullptr,
                bg52r1::ApiStageObserver stage_observer = nullptr, void* stage_opaque = nullptr,
                int layer_index = -1, int storage_m_capacity = kMaxM, int iommu_domain_id = 0,
                bool native_b_layout = false);
  ~MatMulContext() override;
  MatMulContext(const MatMulContext&) = delete;
  MatMulContext& operator=(const MatMulContext&) = delete;

  void set_m(int m) override;
  void replace_weight_same_shape(const LinearWeight& weight);
  void set_component_timing(bool enabled) override { collect_component_timing_ = enabled; }
  void set_batched_guard(bool enabled) override { batched_guard_enabled_ = enabled; }
  LinearTiming linear(const float* input, float* output, size_t output_count, bool full_guard) override;
  LinearTiming linear_direct(const float* input, float* output, size_t output_count, bool full_guard);
  LinearTiming linear_packed(const float* input, float* output, size_t output_count, bool full_guard,
                             const Bq58CheckedPackedInput& packed, const void* expected_owner);
  const LinearWeight& weight() const override { return weight_; }
  const std::vector<uint16_t>& last_a() const override;
  const std::vector<float>& last_pre_bias() const override;
  const ColdTiming& cold() const { return cold_; }
  double last_switch_us() const { return last_switch_us_; }
  rknn_matmul_ctx context_id() const { return context_; }
  const std::vector<rknn_matmul_io_attr>& io_attrs() const { return attrs_; }
  const std::vector<int>& supported_m() const { return supported_m_; }
  int core_mask() const { return core_mask_; }
  int storage_m_capacity() const noexcept { return storage_m_capacity_; }
  int iommu_domain_id() const noexcept { return iommu_domain_id_; }
  CMemoryMode c_memory_mode() const noexcept { return c_memory_mode_; }
  bool native_b_layout() const noexcept { return native_b_layout_; }
  std::size_t b_consumed_bytes() const noexcept { return b_consumed_bytes_; }
  int native_conversion_rc() const noexcept { return native_conversion_rc_; }
  int last_a_to_device_rc() const { return last_a_to_device_rc_; }
  int last_c_to_device_rc() const { return last_c_to_device_rc_; }
  bool last_c_to_device_attempted() const { return last_c_to_device_attempted_; }
  int last_run_rc() const { return last_run_rc_; }
  int last_c_from_device_rc() const { return last_c_from_device_rc_; }
  bool guards_ok(bool full) const;
  Bq58GuardEvidence last_guard_evidence() const noexcept { return guard_evidence_; }
  bool valid_guard_evidence(const Bq58GuardEvidence& evidence, int expected_m) const noexcept;
  std::vector<MatMulUserMemRegion> user_memory_regions() const;
  // Diagnostic-only second FROM_DEVICE visibility check. Call only after an
  // anomaly was observed in the normal synced application-visible C.
  int diagnostic_resync_c(std::vector<float>& active_copy);
  void set_capture_observer(MatMulCaptureObserver observer, void* opaque) {
    guard_evidence_.complete = false; capture_observer_ = observer; capture_opaque_ = opaque;
  }
  // Test-only injection point: runs on the application copy after C FROM_DEVICE
  // and before the passive observer. It is disabled unless explicitly installed.
  void set_diagnostic_mutator(MatMulDiagnosticMutator mutator, void* opaque) {
    guard_evidence_.complete = false; diagnostic_mutator_ = mutator; mutator_opaque_ = opaque;
  }
  // Explicit fault-test-only hook. The requested byte is relative to the
  // post-active guard region and is changed after C_FROM_DEVICE but before the
  // observer/normal guard check. Never arm this for audit/profile/timing.
  void arm_guard_fault_for_test(MatMulGuardRegionForTest region, std::size_t byte_offset) {
    guard_fault_region_ = region; guard_fault_byte_offset_ = byte_offset;
    guard_fault_armed_ = true; guard_fault_triggered_ = false;
  }
  bool guard_fault_triggered_for_test() const { return guard_fault_triggered_; }
  std::size_t guard_remaining_for_test(MatMulGuardRegionForTest region) const;
  void restore_guard_fault_for_test();
  bool true_static_api() const { return true_static_api_; }
  bool c_dirty() const { return c_dirty_; }
  int diagnostic_prefill_active_c(const float* values, std::size_t count);
  bool close() noexcept;
  bool close_succeeded() const { return close_succeeded_; }
  std::size_t cpu_storage_bytes() const {
    return weight_.b_kn.capacity()*sizeof(std::uint16_t)+weight_.bias.capacity()*sizeof(float)+
      a_.capacity()*sizeof(std::uint16_t)+pre_bias_.capacity()*sizeof(float)+
      supported_m_.capacity()*sizeof(int)+shapes_.capacity()*sizeof(rknn_matmul_shape)+
      attrs_.capacity()*sizeof(rknn_matmul_io_attr)+owner_id_.capacity()+weight_.spec.name.capacity();
  }

 private:
  LinearTiming linear_impl(const float* input, float* output, size_t output_count, bool full_guard,
                           const Bq58CheckedPackedInput* packed, const void* expected_owner, bool direct);
  bool cleanup() noexcept;
  void observe_stage(const char* api, const char* boundary, std::uintptr_t object = 0,
                     int rc = -999) noexcept;
  void require_success(const char* step, int code) const;
  void validate_attrs() const;
  void fill_canary(rknn_tensor_mem* memory, size_t used);
  bool check_canary(const rknn_tensor_mem* memory, size_t used) const;

  Bq58GuardEvidence guard_evidence_{};
  std::uint64_t guard_epoch_ = 0, guard_engine_generation_ = 0;
  LinearWeight weight_;
  int core_mask_ = 0;
  bool true_static_api_ = false;
  CMemoryMode c_memory_mode_ = CMemoryMode::kLegacy;
  uint64_t c_alloc_flags_ = RKNN_FLAG_MEMORY_FLAGS_DEFAULT;
  bool c_dirty_ = false;
  int m_ = 0;
  rknn_matmul_ctx context_ = 0;
  rknn_tensor_mem* a_mem_ = nullptr;
  rknn_tensor_mem* b_mem_ = nullptr;
  rknn_tensor_mem* c_mem_ = nullptr;
  std::vector<int> supported_m_;
  std::vector<rknn_matmul_shape> shapes_;
  std::vector<rknn_matmul_io_attr> attrs_;
  mutable std::vector<uint16_t> a_;
  mutable bool direct_a_observation_pending_ = false;
  mutable std::size_t direct_a_observation_count_ = 0;
  mutable std::vector<float> pre_bias_;
  mutable bool direct_c_observation_pending_ = false;
  mutable std::size_t direct_c_observation_count_ = 0;
  ColdTiming cold_{};
  double last_switch_us_ = 0;
  bool collect_component_timing_ = true;
  bool batched_guard_enabled_ = false;
  MatMulCaptureObserver capture_observer_ = nullptr;
  void* capture_opaque_ = nullptr;
  MatMulDiagnosticMutator diagnostic_mutator_ = nullptr;
  void* mutator_opaque_ = nullptr;
  MatMulGuardRegionForTest guard_fault_region_ = MatMulGuardRegionForTest::kC;
  std::size_t guard_fault_byte_offset_ = 0;
  bool guard_fault_armed_ = false, guard_fault_triggered_ = false;
  unsigned char* guard_test_saved_ptr_ = nullptr;
  unsigned char guard_test_original_ = 0;
  int last_a_to_device_rc_ = 0, last_c_to_device_rc_ = 0;
  bool last_c_to_device_attempted_ = false;
  int last_run_rc_ = 0, last_c_from_device_rc_ = 0;
  std::string owner_id_;
  int layer_index_ = -1;
  int storage_m_capacity_ = kMaxM;
  int iommu_domain_id_ = 0;
  bool native_b_layout_ = false;
  std::size_t b_consumed_bytes_ = 0;
  int native_conversion_rc_ = -999;
  bg52r1::DestroyObserver destroy_observer_ = nullptr;
  void* destroy_opaque_ = nullptr;
  bg52r1::ApiStageObserver stage_observer_ = nullptr;
  void* stage_opaque_ = nullptr;
  bool close_started_ = false, close_succeeded_ = true;
  std::uint64_t destroy_ordinal_ = 0;
};
}
