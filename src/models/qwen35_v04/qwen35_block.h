#pragma once
#include "q712_vision_schedule.h"

#include "../qwen35_v02/reused/backend/rknn_matmul_backend.h"
#include "../../runtime/qwen35_v04/request_state.h"

#include <cstddef>
#include <cstdint>
#include <array>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace bq5113 { class FfnGraphSession; }

namespace models {
namespace qwen35_v04 {

extern thread_local std::size_t q10_device_m;
extern thread_local std::size_t q10_ffn_m;

enum class LayerKind { kGdn, kFullAttention };
enum class LinearLane { kCpuSrc32, kCpuMix16, kRknnMatmulMix16 };

struct DenseWeight {
  std::size_t k = 0;
  std::size_t n = 0;
  std::vector<float> w_nk;
};

struct BlockWeights {
  std::size_t layer_index = 0;
  LayerKind kind = LayerKind::kGdn;
  std::map<std::string, DenseWeight> dense;
  std::vector<float> input_norm;
  std::vector<float> post_norm;
  std::vector<float> ffn_norm;
  std::vector<float> conv_w_ck;
  std::vector<float> conv_bias;
  std::vector<float> a_log;
  std::vector<float> dt_bias;
  std::vector<float> mixer_norm;
  std::vector<float> q_norm;
  std::vector<float> k_norm;
  float norm_epsilon = 1.0e-6f;

  static BlockWeights LoadF32(const std::string& directory, std::size_t layer_index, LayerKind kind);
  static BlockWeights LoadMatmulGlue(const std::string& directory, std::size_t layer_index, LayerKind kind);
};

struct LinearObservation {
  std::string projection;
  std::size_t m = 0;
  std::size_t k = 0;
  std::size_t n = 0;
  std::size_t consumed_weight_bytes = 0;
  float input_max_abs = 0.0f;
  float output_max_abs = 0.0f;
  bool all_finite = false;
  std::string execution_place;
  // Populated only when diagnostic component timing is enabled on the RKNN
  // MatMul context; API intervals are not pure NPU compute time.
  double pack_us = 0.0;
  double host_to_buffer_us = 0.0;
  double to_device_us = 0.0;
  double c_to_device_us = 0.0;
  double run_api_us = 0.0;
  double from_device_us = 0.0;
  double buffer_to_host_us = 0.0;
  double guard_us = 0.0;
  double e2e_us = 0.0;
};

class LinearExecutor {
 public:
  virtual ~LinearExecutor() = default;
  virtual void set_collect_observations(bool enabled) { (void)enabled; }
  virtual void InvalidateOutput(const std::string&) {}
  virtual bool has_finite_proof(const std::string&, const float*, std::size_t, std::size_t) const { return false; }
  virtual void Run(const std::string& name, const float* input, std::size_t m,
                   float* output) = 0;
  virtual const std::vector<LinearObservation>& observations() const = 0;
};

class PreparedLinear;
using PreparedLinearAuditHook = void (*)(void*, const std::string&, const float*,
                                         std::size_t, const float*,
                                         const PreparedLinear&);

// A fixed three-worker pool plus its calling coordinator. Lane 0 runs on the
// coordinator; worker lanes 1..3 are pinned by the owner before any request.
// A single synchronous job may be outstanding and every dispatched lane is
// drained before RunFour returns or rethrows.
class FixedThreeWorkerExecutor final {
 public:
  using WorkFn = void (*)(void*, int);
  struct LaneStats {
    int lane = 0;
    int cpu = -1;
    int tid = -1;
    std::vector<int> affinity;
    std::uint64_t head_jobs = 0;
    std::uint64_t qkv_jobs = 0;
    std::uint64_t linear_jobs = 0;
    std::uint64_t head_shard_jobs = 0;
    std::uint64_t head_shard_failed_jobs = 0;
    std::uint64_t conv_jobs = 0;
    std::uint64_t conv_failed_jobs = 0;
    std::uint64_t linear_failed_jobs = 0;
    std::uint64_t cpu_time_us = 0;
    std::uint64_t validate_jobs = 0, validate_failed_jobs = 0;
  };

  FixedThreeWorkerExecutor();
  ~FixedThreeWorkerExecutor();
  FixedThreeWorkerExecutor(const FixedThreeWorkerExecutor&) = delete;
  FixedThreeWorkerExecutor& operator=(const FixedThreeWorkerExecutor&) = delete;
  void RunFour(void* opaque, WorkFn fn, bool qkv_job = false);
  void RunThree(void* opaque, WorkFn fn, bool qkv_job = true);
  void RunThreeLinear(void* opaque, WorkFn fn);
  void RunFourConv(void* opaque, WorkFn fn);
  void RunThreeHeadShard(void* opaque, WorkFn fn);
  void RunFourHeadValidate(void* opaque, WorkFn fn);
  void Close() noexcept;
  std::array<LaneStats, 4> Stats() const;
  std::size_t worker_count() const noexcept { return workers_.size(); }
  bool closed() const noexcept { return closed_; }
  bool quiescent() const;

 private:
  struct Worker {
    int lane = 0;
    std::thread thread;
    std::exception_ptr init_error;
    std::exception_ptr job_error;
    LaneStats stats;
    std::uint64_t seen_generation = 0;
  };
  void WorkerMain(Worker* worker);
  void RunLanes(void* opaque, WorkFn fn, int lane_count, bool qkv_job,
                bool linear_job = false, bool conv_job = false, bool head_shard_job = false, bool validate_job = false);

  mutable std::mutex mutex_;
  std::condition_variable job_cv_;
  std::condition_variable done_cv_;
  std::condition_variable ready_cv_;
  std::array<Worker, 3> workers_;
  void* job_opaque_ = nullptr;
  WorkFn job_fn_ = nullptr;
  int job_lane_count_ = 4;
  bool job_is_qkv_ = false;
  bool job_is_linear_ = false;
  bool job_is_conv_ = false;
  bool job_is_head_shard_ = false;
  bool stopping_ = false;
  bool closed_ = false;
  bool in_flight_ = false;
  int ready_workers_ = 0;
  int completed_workers_ = 0;
  std::uint64_t generation_ = 0;
  LaneStats coordinator_stats_;
  bool job_is_validate_ = false;
};

struct GdnHeadAuditRow {
  std::size_t layer = 0;
  std::size_t position = 0;
  std::size_t m = 0;
  bool original_core_equal = false;
  bool original_state_equal = false;
  bool single_core_equal = false;
  bool single_state_equal = false;
  bool parallel_core_equal = false;
  bool parallel_state_equal = false;
  std::size_t first_core_difference = static_cast<std::size_t>(-1);
  std::size_t first_state_difference = static_cast<std::size_t>(-1);
  double original_wall_us = 0.0;
  double helper_single_wall_us = 0.0;
  double helper_parallel_wall_us = 0.0;
};

using GdnQkvProjectFn = void (*)(void*, const float*, std::size_t, float*);

struct GdnExecutionContext {
  FixedThreeWorkerExecutor* workers = nullptr;
  bool parallel_heads = false;
  bool audit_heads = false;
  bool inject_fault_once = false;
  std::size_t injected_fault_position = 0;
  bool* injected_fault = nullptr;
  std::vector<GdnHeadAuditRow>* audit_rows = nullptr;
  GdnQkvProjectFn qkv_project = nullptr;
  void* qkv_project_opaque = nullptr;
};

void Q510CpuLocal(const BlockWeights&,const float*,const float*,const float*,std::size_t,std::vector<float>*,std::vector<float>*,FixedThreeWorkerExecutor*);

class CpuLinearExecutor final : public LinearExecutor {
 public:
  CpuLinearExecutor(const BlockWeights& weights, LinearLane lane,
                    bool validate_fixed_weights_at_construction = false);
  void Run(const std::string& name, const float* input, std::size_t m,
           float* output) override;
  void set_collect_observations(bool enabled) override { collect_observations_ = enabled; }
  void set_input_proof_context(std::size_t position) noexcept { proof_position_ = position; proof_input_ = nullptr; }
  const std::vector<LinearObservation>& observations() const override { return observations_; }
 private:
  const float* proof_input_ = nullptr;
  std::size_t proof_count_ = 0, proof_m_ = 0, proof_position_ = static_cast<std::size_t>(-1), proof_recorded_position_ = static_cast<std::size_t>(-1);
  std::uint64_t proof_generation_ = 0;
  const BlockWeights& weights_;
  LinearLane lane_;
  bool fixed_weights_validated_ = false;
  bool collect_observations_ = true;
  std::vector<LinearObservation> observations_;
};

class RknnMatmulLinearExecutor final : public LinearExecutor {
 public:
  RknnMatmulLinearExecutor(const BlockWeights& weights,
                           std::map<std::string, std::unique_ptr<b4::MatMulContext>> contexts,
                           CpuLinearExecutor& cpu_small_projections,
                           bool validate_input_before_pack = true,
                           bool validate_output_after_copy = true);
  RknnMatmulLinearExecutor(const BlockWeights& weights,
                           std::map<std::string, std::shared_ptr<b4::MatMulContext>> contexts,
                           CpuLinearExecutor& cpu_small_projections,
                           bool validate_input_before_pack = true,
                           bool validate_output_after_copy = true);
  void Run(const std::string& name, const float* input, std::size_t m,
           float* output) override;
  void set_collect_observations(bool enabled) override;
  bool has_finite_proof(const std::string& name, const float* output, std::size_t count, std::size_t m) const override;
  void set_ffn_fixture_capture(std::string root, std::string prompt_case);
  void set_prepared_linear_audit_hook(PreparedLinearAuditHook hook, void* opaque) noexcept {
    prepared_linear_audit_hook_ = hook;
    prepared_linear_audit_opaque_ = opaque;
  }
  const std::vector<LinearObservation>& observations() const override { return observations_; }
  const std::map<std::string, std::shared_ptr<b4::MatMulContext>>& contexts() const { return contexts_; }
  void BindPreparedLinear(const std::string& name, std::shared_ptr<PreparedLinear> prepared);
  void InvalidateOutput(const std::string& name) override;
  void BindDerivedLinear(const std::string& name, std::shared_ptr<PreparedLinear> prepared, int k, int n);
  void set_worker_pool(FixedThreeWorkerExecutor* workers) noexcept { worker_pool_ = workers; }
  void set_active_position(std::size_t position) noexcept {
    active_position_ = position; cpu_small_projections_.set_input_proof_context(position);
  }
  void arm_child_failure_once(std::string projection, std::size_t position, int lane);
  bool child_failure_fired() const noexcept { return child_failure_fired_; }
  std::size_t q510_nodes()const noexcept{return q510_nodes_;}
  std::size_t q510_runs()const noexcept{return q510_runs_;}
  const std::map<std::string, std::shared_ptr<PreparedLinear>>& prepared_linears() const noexcept {
    return prepared_linears_;
  }
 private:
  const BlockWeights& weights_;
  std::map<std::string, std::shared_ptr<b4::MatMulContext>> contexts_;
  std::map<std::string, std::shared_ptr<PreparedLinear>> prepared_linears_;
  std::map<std::string, DenseWeight> derived_shapes_;
  std::size_t q510_nodes_=0,q510_runs_=0;
  FixedThreeWorkerExecutor* worker_pool_ = nullptr;
  std::size_t active_position_ = static_cast<std::size_t>(-1);
  std::string child_fault_projection_;
  std::size_t child_fault_position_ = static_cast<std::size_t>(-1);
  int child_fault_lane_ = -1;
  PreparedLinearAuditHook prepared_linear_audit_hook_ = nullptr;
  void* prepared_linear_audit_opaque_ = nullptr;
  bool child_fault_armed_ = false;
  bool child_failure_fired_ = false;
  std::string ffn_fixture_root_;
  std::string ffn_fixture_prompt_case_;
  std::map<std::string, std::string> ffn_weight_fixture_paths_;
  std::map<std::string, std::string> ffn_weight_fixture_shas_;
  std::map<std::string, bool> ffn_fixture_seen_;
  void CaptureFfnFixture(const std::string& name, const float* input, std::size_t m,
                         const float* output, const DenseWeight& spec,
                         b4::MatMulContext& context);
  CpuLinearExecutor& cpu_small_projections_;
  bool validate_input_before_pack_ = true;
  bool validate_output_after_copy_ = true;
  bool collect_observations_ = true;
  std::vector<LinearObservation> observations_;
};

class Qwen35Block;
class Bq58BlockOutputProof {
 public:
  Bq58BlockOutputProof() = default;
 private:
  friend class Qwen35Block;
  const Qwen35Block* owner_ = nullptr;
  const void* transaction_ = nullptr;
  const float* data_ = nullptr;
  std::size_t count_ = 0, m_ = 0, position_ = 0, producer_layer_ = 0;
  std::uint64_t generation_ = 0, epoch_ = 0;
};

struct BlockResult {
  std::size_t m = 0;
  std::size_t hidden = 1024;
  std::vector<float> output;
  std::vector<LinearObservation> linears;
  struct ComponentTiming {
    double state_copy_us = 0.0;
    double gdn_convolution_us = 0.0;
    double gdn_recurrent_s_us = 0.0;
    double fa_kv_append_us = 0.0;
    double fa_kv_attention_cpu_us = 0.0;
    std::size_t state_copy_bytes = 0;
    std::size_t gdn_conv_state_bytes = 0;
    std::size_t gdn_recurrent_state_bytes = 0;
    std::size_t fa_kv_prefix_state_bytes = 0;
    std::size_t fa_kv_append_write_bytes = 0;
  } component_timing;
  bool finite = false;
  Bq58BlockOutputProof output_proof;
};

class Qwen35Block final {
 public:
  explicit Qwen35Block(BlockWeights weights);
  Qwen35Block(const Qwen35Block&) = delete;
  Qwen35Block& operator=(const Qwen35Block&) = delete;

  BlockResult Run(const float* hidden, std::size_t m, std::size_t absolute_position,
                  LinearExecutor& linears, runtime::qwen35_v04::RequestState::Transaction& transaction,
                  bool inject_failure_after_mixer_state = false,
                  bool collect_component_timing = false,
                  GdnExecutionContext* gdn_execution = nullptr,
                  const Bq58BlockOutputProof* input_proof = nullptr,
                  bq5113::FfnGraphSession* ffn_prefill_graph = nullptr,
                  const q712::Rope* vision_rope = nullptr) const;

  const BlockWeights& weights() const { return weights_; }
  std::size_t extra_block_workspace_bytes() const noexcept {
    return (normalized_workspace_.capacity()+after_mixer_workspace_.capacity())*sizeof(float);
  }

 private:
  BlockWeights weights_;
  mutable std::uint64_t output_epoch_ = 0;
  mutable std::vector<float> normalized_workspace_, after_mixer_workspace_;
};

}  // namespace qwen35_v04
}  // namespace models
