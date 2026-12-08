#pragma once

#include "../qwen35_v02/reused/backend/rknn_matmul_backend.h"

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace models {
namespace qwen35_v04 {

class FixedThreeWorkerExecutor;

enum class LinearAlgorithm { kSingle, kNSplit, kSplitK };
const char* LinearAlgorithmName(LinearAlgorithm algorithm) noexcept;

struct PreparedLinearRouteSpec {
  int active_m = 0;  // only 25 (P25) or 1 (D1)
  LinearAlgorithm algorithm = LinearAlgorithm::kSingle;
  std::vector<std::shared_ptr<b4::MatMulContext>> contexts;
  // N boundaries for N_SPLIT; K boundaries for SPLIT_K. SINGLE uses {0,N}.
  std::vector<int> boundaries;
};

// One logical projection and its already prepared P25/D1 route. Shape rules
// can be shared, but this object owns only the layer-specific MatMulContexts
// passed at preparation. No SDK context, B upload, worker or scratch growth is
// permitted in Run().
class PreparedLinear final {
 public:
  PreparedLinear(std::string identity, int k, int n,
                 PreparedLinearRouteSpec prefill,
                 PreparedLinearRouteSpec decode);
  PreparedLinear(const PreparedLinear&) = delete;
  PreparedLinear& operator=(const PreparedLinear&) = delete;

  void InvalidateOutput() noexcept {finite_output_=nullptr;finite_generation_=0;}
  void Run(const float* input, std::size_t m, float* output,
           FixedThreeWorkerExecutor* workers, bool inject_child_failure = false,
           int failure_lane = -1);
  const std::string& identity() const noexcept { return identity_; }
  int k() const noexcept { return k_; }
  int n() const noexcept { return n_; }
  LinearAlgorithm last_algorithm() const noexcept { return last_algorithm_; }
  const b4::LinearTiming& last_timing() const noexcept { return last_timing_; }
  const std::array<std::array<std::uint64_t,2>,3>& local_intervals() const noexcept {return local_intervals_;}
  double last_shared_pack_us() const noexcept { return last_shared_pack_us_; }
  bool last_shared_pack_used_neon() const noexcept { return last_shared_pack_used_neon_; }
  std::size_t extra_packed_workspace_bytes() const noexcept { return packed_input_.capacity()*sizeof(std::uint16_t); }
  const std::vector<int>& last_child_run_rcs() const noexcept { return last_child_run_rcs_; }
  bool last_guards_ok() const noexcept { return last_guards_ok_; }
  bool valid_finite_output(const float* output, std::size_t count, std::size_t m) const noexcept;

 private:
  struct PreparedRoute {
    int active_m = 0;
    LinearAlgorithm algorithm = LinearAlgorithm::kSingle;
    std::vector<std::shared_ptr<b4::MatMulContext>> contexts;
    std::vector<int> boundaries;
    std::array<std::vector<float>, 3> outputs;
    std::array<std::vector<float>, 3> gathered_inputs;
    std::array<b4::LinearTiming, 3> child_timings{};
    std::array<int, 3> child_rcs{{-1, -1, -1}};
    std::array<b4::Bq58GuardEvidence, 3> guard_evidence{};
  };
  struct ChildJob {
    PreparedRoute* route = nullptr;
    const float* input = nullptr;
    std::size_t m = 0;
    int full_k = 0;
    int full_n = 0;
    int inject_lane = -1;
    std::uint64_t profile_generation = 0;
    const b4::Bq58CheckedPackedInput* packed = nullptr;
    const void* packed_owner = nullptr;
    std::array<std::array<std::uint64_t,2>,3>* local_intervals = nullptr;
  };
  static void RunChildLane(void* opaque, int lane);
  static void ValidateRoute(const PreparedRoute& route, int k, int n);
  PreparedRoute* RouteForM(std::size_t m);

  std::array<std::array<std::uint64_t,2>,3> local_intervals_{};
  std::string identity_;
  int k_ = 0;
  int n_ = 0;
  PreparedRoute prefill_;
  PreparedRoute decode_;
  std::vector<std::uint16_t> packed_input_;
  std::uint64_t packed_epoch_ = 0;
  LinearAlgorithm last_algorithm_ = LinearAlgorithm::kSingle;
  b4::LinearTiming last_timing_{};
  double last_shared_pack_us_ = 0.0;
  bool last_shared_pack_used_neon_ = false;
  std::vector<int> last_child_run_rcs_;
  bool last_guards_ok_ = false;
  const float* finite_output_ = nullptr;
  std::size_t finite_count_ = 0, finite_m_ = 0;
  std::uint64_t finite_generation_ = 0, finite_epoch_ = 0, run_epoch_ = 0;
};

}  // namespace qwen35_v04
}  // namespace models
