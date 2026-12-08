#include "bq510_options.h"
#include "qwen35_linear_op.h"
#include "bq57_profile.h"
#include "bq58_options.h"
#include "bq58_pack.h"

#include "qwen35_block.h"
#include "qwen35_linear_mapping.h"
#include "../qwen35_v02/reused/common/fp16.h"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace models {
namespace qwen35_v04 {
namespace {
using Clock = std::chrono::steady_clock;
double ElapsedUs(Clock::time_point start) {
  return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}
bool Finite(const float* values, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) if (!std::isfinite(values[i])) return false;
  return true;
}
}

const char* LinearAlgorithmName(LinearAlgorithm algorithm) noexcept {
  switch (algorithm) {
    case LinearAlgorithm::kSingle: return "SINGLE";
    case LinearAlgorithm::kNSplit: return "N_SPLIT";
    case LinearAlgorithm::kSplitK: return "SPLIT_K";
  }
  return "INVALID";
}

void PreparedLinear::ValidateRoute(const PreparedRoute& route, int k, int n) {
  if ((route.active_m != 25 && route.active_m != 1) || route.contexts.empty())
    throw std::invalid_argument("PreparedLinear route must be P25/D1 with contexts");
  const std::size_t expected_children = route.algorithm == LinearAlgorithm::kSingle ? 1u : 3u;
  if (route.contexts.size() != expected_children)
    throw std::invalid_argument("PreparedLinear route has wrong child count");
  if (route.boundaries.size() != expected_children + 1 || route.boundaries.front() != 0 ||
      route.boundaries.back() != (route.algorithm == LinearAlgorithm::kSplitK ? k : n))
    throw std::invalid_argument("PreparedLinear route boundaries do not cover the logical axis");
  for (std::size_t i = 0; i < expected_children; ++i) {
    if (!route.contexts[i]) throw std::invalid_argument("PreparedLinear contains null MatMulContext");
    if (route.boundaries[i] >= route.boundaries[i + 1])
      throw std::invalid_argument("PreparedLinear child boundary is empty or reversed");
    const int child_k = route.algorithm == LinearAlgorithm::kSplitK
        ? route.boundaries[i + 1] - route.boundaries[i] : k;
    const int child_n = route.algorithm == LinearAlgorithm::kNSplit
        ? route.boundaries[i + 1] - route.boundaries[i] : n;
    const b4::LinearWeight& weight = route.contexts[i]->weight();
    if (weight.spec.k != child_k || weight.spec.n != child_n || weight.spec.has_bias ||
        !weight.bias.empty() || weight.b_kn.size() != static_cast<std::size_t>(child_k) * child_n)
      throw std::invalid_argument("PreparedLinear child weight/shape identity mismatch");
  }
  if (route.algorithm == LinearAlgorithm::kSingle &&
      (route.boundaries.size() != 2 || route.boundaries[1] != n))
    throw std::invalid_argument("PreparedLinear SINGLE output range mismatch");
}

PreparedLinear::PreparedLinear(std::string identity, int k, int n,
                               PreparedLinearRouteSpec prefill,
                               PreparedLinearRouteSpec decode)
    : identity_(std::move(identity)), k_(k), n_(n) {
  if (identity_.empty() || k_ <= 0 || n_ <= 0)
    throw std::invalid_argument("PreparedLinear identity/shape invalid");
  prefill_.active_m = prefill.active_m;
  prefill_.algorithm = prefill.algorithm;
  prefill_.contexts = std::move(prefill.contexts);
  prefill_.boundaries = std::move(prefill.boundaries);
  decode_.active_m = decode.active_m;
  decode_.algorithm = decode.algorithm;
  decode_.contexts = std::move(decode.contexts);
  decode_.boundaries = std::move(decode.boundaries);
  ValidateRoute(prefill_, k_, n_);
  ValidateRoute(decode_, k_, n_);
  if (prefill_.active_m != 25 || decode_.active_m != 1)
    throw std::invalid_argument("PreparedLinear requires exact P25 and D1 route keys");
  const auto prepare_scratch = [this](PreparedRoute* route) {
    if (route->algorithm == LinearAlgorithm::kSingle) return;
    for (std::size_t lane = 0; lane < 3; ++lane) {
      const std::size_t child_k = route->algorithm == LinearAlgorithm::kSplitK
          ? static_cast<std::size_t>(route->boundaries[lane + 1] - route->boundaries[lane])
          : static_cast<std::size_t>(k_);
      const std::size_t child_n = route->algorithm == LinearAlgorithm::kNSplit
          ? static_cast<std::size_t>(route->boundaries[lane + 1] - route->boundaries[lane])
          : static_cast<std::size_t>(n_);
      route->outputs[lane].resize(25u * child_n);
      if (route->algorithm == LinearAlgorithm::kSplitK)
        route->gathered_inputs[lane].resize(25u * child_k);
    }
  };
  prepare_scratch(&prefill_);
  prepare_scratch(&decode_);
  if (bq58::pack_p01 && (prefill_.algorithm == LinearAlgorithm::kNSplit || decode_.algorithm == LinearAlgorithm::kNSplit)) {
    packed_input_.resize(25u * static_cast<std::size_t>(k_));
    std::fill(packed_input_.begin(), packed_input_.end(), 0);
  }
  last_child_run_rcs_.reserve(3);
}

PreparedLinear::PreparedRoute* PreparedLinear::RouteForM(std::size_t m) {
  if (m == 25 || m == 8 || m == 16) return &prefill_;
  if (m == 1) return &decode_;
  throw std::invalid_argument("PreparedLinear only has qualified P25 and D1 routes");
}

static void Bq58InjectNonfinite(float* output, std::size_t count, int, int, int, const char*, void*) {
  if (!output || count == 0) throw std::runtime_error("BQ58 nonfinite injection has no output");
  output[0] = std::numeric_limits<float>::quiet_NaN();
}

void PreparedLinear::RunChildLane(void* opaque, int lane) {
  ChildJob& job = *static_cast<ChildJob*>(opaque);
  const std::uint64_t profile_start = bq57profile::mode >= 2 ? bq57profile::now() : 0;
  if (lane < 0 || lane > 2) throw std::invalid_argument("PreparedLinear lane outside [0,3)");
  const std::size_t index = static_cast<std::size_t>(lane);
  if(job.local_intervals)(*job.local_intervals)[index][0]=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
  b4::MatMulContext& context = *job.route->contexts[index];
  if (job.inject_lane == lane && !std::getenv("BQ510_FAULT_GROUP"))
    throw std::runtime_error("BQ55_PREPARED_LINEAR_CHILD_FAULT projection=" +
        context.weight().spec.name + " lane=" + std::to_string(lane));
  const int k0 = job.route->boundaries[index];
  const int k1 = job.route->boundaries[index + 1];
  const float* child_input = job.input;
  if (job.route->algorithm == LinearAlgorithm::kSplitK) {
    linear_mapping::GatherK(job.input, job.m, static_cast<std::size_t>(job.full_k),
                            static_cast<std::size_t>(k0), static_cast<std::size_t>(k1),
                            job.route->gathered_inputs[index].data());
    child_input = job.route->gathered_inputs[index].data();
  }
  const std::size_t child_n = job.route->algorithm == LinearAlgorithm::kNSplit
      ? static_cast<std::size_t>(job.route->boundaries[index + 1] - job.route->boundaries[index])
      : static_cast<std::size_t>(job.full_n);
  const bool selected_test_owner = bq58::guard_test_m == 25
      ? context.weight().spec.name.find("L1_FFN_GATE_Q55_N1") != std::string::npos
      : context.weight().spec.name.find("L12_FFN_UP_Q55_N1") != std::string::npos;
  const bool selected_test = bq58::guard_test_armed && lane == 1 && static_cast<int>(job.m) == bq58::guard_test_m && selected_test_owner;
  if (selected_test && bq58::guard_test_region == 6) {
    bool rejected = false;
    try { context.set_m(2); } catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("BQ58 unsupported M was accepted");
    bq58::guard_test_detected = true;
    throw std::runtime_error("BQ58_UNSUPPORTED_M_REJECTED_BEFORE_SDK");
  }
  context.set_m(static_cast<int>(job.m));
  if (selected_test && bq58::guard_test_region == 7) {
    bool rejected = false;
    try { context.linear(child_input, job.route->outputs[index].data(), job.m * child_n - 1, true); }
    catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("BQ58 undersized output was accepted");
    bq58::guard_test_detected = true;
    throw std::runtime_error("BQ58_CAPACITY_REJECTED_BEFORE_SDK");
  }
  if (selected_test && bq58::guard_test_region == 5)
    context.set_diagnostic_mutator(&Bq58InjectNonfinite, nullptr);
  if (selected_test && bq58::guard_test_region <= 2) {
    const auto region = bq58::guard_test_region == 0 ? b4::MatMulGuardRegionForTest::kA :
        bq58::guard_test_region == 1 ? b4::MatMulGuardRegionForTest::kB : b4::MatMulGuardRegionForTest::kC;
    const std::size_t n = context.guard_remaining_for_test(region);
    const std::size_t offset = bq58::guard_test_last ? n - 1 : 0;
    context.arm_guard_fault_for_test(region, offset);
    std::fprintf(stderr, "BQ58_GUARD_INJECT owner=%s region=%d m=%zu guard_bytes=%zu offset=%zu\n", context.weight().spec.name.c_str(), bq58::guard_test_region, job.m, n, offset);
  }
  const b4::LinearTiming child_timing = job.packed
      ? context.linear_packed(child_input, job.route->outputs[index].data(), job.m * child_n, true, *job.packed, job.packed_owner)
      : context.linear(child_input, job.route->outputs[index].data(), job.m * child_n, true);
  if (!bq58::hotpath_lean || bq57profile::mode != 0) job.route->child_timings[index] = child_timing;
  job.route->child_rcs[index] = context.last_run_rc();
  job.route->guard_evidence[index] = context.last_guard_evidence();
  if (selected_test && (bq58::guard_test_region == 3 || bq58::guard_test_region == 4)) {
    b4::Bq58GuardEvidence bad = job.route->guard_evidence[index];
    if (!context.valid_guard_evidence(bad, static_cast<int>(job.m)))
      throw std::runtime_error("BQ58 negative certificate test requires a valid fresh certificate");
    if (bq58::guard_test_region == 3) ++bad.epoch; else bad.owner = nullptr;
    if (context.valid_guard_evidence(bad, static_cast<int>(job.m)))
      throw std::runtime_error("BQ58 invalid guard evidence was accepted");
    bq58::guard_test_detected = true;
    throw std::runtime_error("BQ58_STALE_OR_OWNER_EVIDENCE_REJECTED");
  }
  if (selected_test && bq58::guard_test_region == 5) bq58::guard_test_detected = true;
  const bool child_guard = bq58::hotpath_lean && job.route->guard_evidence[index].complete
      ? context.valid_guard_evidence(job.route->guard_evidence[index], static_cast<int>(job.m))
      : context.guards_ok(true);
  const bool defer_finite = bq58::pack_scatter_finite && job.route->algorithm == LinearAlgorithm::kNSplit;
  if (!child_guard || (!defer_finite && !Finite(job.route->outputs[index].data(), job.m * child_n)))
    throw std::runtime_error("PreparedLinear child guard or finite output failure: " + context.weight().spec.name);
  if(job.local_intervals)(*job.local_intervals)[index][1]=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
  if(job.inject_lane==lane && std::getenv("BQ510_FAULT_GROUP"))throw std::runtime_error("BQ55_PREPARED_LINEAR_CHILD_FAULT Q510_AFTER_CHILD_WRITE "+context.weight().spec.name);
  if (bq57profile::mode >= 2) bq57profile::save(lane, context.weight().spec.name.c_str(), -1, static_cast<int>(job.m), profile_start, job.profile_generation);
}

void PreparedLinear::Run(const float* input, std::size_t m, float* output,
                         FixedThreeWorkerExecutor* workers, bool inject_child_failure,
                         int failure_lane) {
  if (bq58::hotpath_lean) { finite_output_ = nullptr; ++run_epoch_; }
  if (!input || !output) throw std::invalid_argument("PreparedLinear null input/output");
  PreparedRoute* route = RouteForM(m);
  last_algorithm_ = route->algorithm;
  const bool measure_parent = !bq58::hotpath_lean || bq57profile::mode != 0;
  if (bq58::diagnostic_counters && measure_parent) ++bq58::diag_linear_timing;
  if (measure_parent) { last_timing_ = {}; last_shared_pack_us_ = 0.0; }
  last_child_run_rcs_.clear();
  last_guards_ok_ = true;
  const auto started = measure_parent ? Clock::now() : Clock::time_point{};
  if (route->algorithm == LinearAlgorithm::kSingle) {
    b4::MatMulContext& context = *route->contexts.front();
    context.set_m(static_cast<int>(m));
    const b4::LinearTiming single_timing = bq58::pack_direct
        ? context.linear_direct(input, output, m * static_cast<std::size_t>(n_), true)
        : context.linear(input, output, m * static_cast<std::size_t>(n_), true);
    if (measure_parent) last_timing_ = single_timing;
    last_child_run_rcs_.push_back(context.last_run_rc());
    const auto evidence = context.last_guard_evidence();
    last_guards_ok_ = bq58::hotpath_lean && evidence.complete
        ? context.valid_guard_evidence(evidence, static_cast<int>(m)) : context.guards_ok(true);
    if (!last_guards_ok_ || !Finite(output, m * static_cast<std::size_t>(n_)))
      throw std::runtime_error("PreparedLinear SINGLE guard or finite output failure: " + identity_);
  } else {
    if (!workers || workers->closed())
      throw std::runtime_error("PreparedLinear split route has no ready fixed worker pool: " + identity_);
    if (inject_child_failure && (failure_lane < 0 || failure_lane > 2))
      throw std::invalid_argument("PreparedLinear failure lane must be 0, 1 or 2");
    b4::Bq58CheckedPackedInput checked;
    if (bq58::pack_p01 && route->algorithm == LinearAlgorithm::kNSplit) {
      const auto pack_start = measure_parent ? Clock::now() : Clock::time_point{};
      const std::size_t count = m * static_cast<std::size_t>(k_);
      ++packed_epoch_;
      if (count > packed_input_.size() || packed_epoch_ == 0)
        throw std::invalid_argument("BQ58 packed input capacity/epoch invalid");
      if (!bq58::PackInput(input, packed_input_.data(), count, bq58::pack_neon, &last_shared_pack_used_neon_))
        throw std::runtime_error("BQ58 packed input non-finite/overflow: " + identity_);
      if (measure_parent) last_shared_pack_us_ = ElapsedUs(pack_start);
      checked.owner_ = this; checked.source_ = input; checked.data_ = packed_input_.data();
      checked.live_epoch_ = &packed_epoch_; checked.count_ = count; checked.m_ = m; checked.k_ = k_;
      checked.epoch_ = packed_epoch_; checked.generation_ = bq58::engine_generation;
      const auto validate = [&](const b4::Bq58CheckedPackedInput& value) {
        if (value.owner_!=this || value.source_!=input || value.data_!=packed_input_.data() ||
            value.live_epoch_!=&packed_epoch_ || value.epoch_!=packed_epoch_ || value.epoch_==0 ||
            value.generation_!=bq58::engine_generation || value.count_!=count || value.m_!=m || value.k_!=static_cast<std::size_t>(k_))
          throw std::invalid_argument("BQ58 packed input invalid before dispatch");
      };
      validate(checked);
      const bool packed_test=bq58::guard_test_armed && bq58::guard_test_region>=8 &&
          static_cast<int>(m)==bq58::guard_test_m &&
          ((m==25 && identity_=="L1_FFN_GATE") || (m==1 && identity_=="L12_FFN_UP"));
      if (packed_test) {
        auto invalid=checked;
        if (bq58::guard_test_region==8) ++invalid.epoch_;
        else if (bq58::guard_test_region==9) invalid.owner_=nullptr;
        else if (bq58::guard_test_region==10) --invalid.count_;
        else throw std::logic_error("BQ58 invalid packed fault selector");
        bool rejected=false;try { validate(invalid); } catch(const std::invalid_argument&) { rejected=true; }
        if (!rejected) throw std::runtime_error("BQ58 invalid packed input was accepted");
        bq58::guard_test_detected=true;bq58::guard_test_armed=false;
        std::fprintf(stderr,"BQ58_INVALID_PACKED_INPUT_REJECTED region=%d m=%zu before_dispatch=1\n",bq58::guard_test_region,m);
        throw std::runtime_error("BQ55_PREPARED_LINEAR_CHILD_FAULT BQ58_INVALID_PACKED_INPUT_REJECTED");
      }
    }
    ChildJob job{route, input, m, k_, n_, inject_child_failure ? failure_lane : -1, bq57profile::mode >= 2 ? ++bq57profile::generation : 0,
                 checked.data_ ? &checked : nullptr, this, bq510::local_timing?&local_intervals_:nullptr};
    const std::uint64_t dispatch_start=bq57profile::mode?bq57profile::now():0;
    try { workers->RunThreeLinear(&job, &PreparedLinear::RunChildLane); }
    catch (...) {
      bool restored = false;
      if (bq58::guard_test_armed) for (auto& context : route->contexts)
        if (context->guard_fault_triggered_for_test()) { context->restore_guard_fault_for_test(); restored = true; }
      if (bq58::guard_test_armed && bq58::guard_test_region == 5)
        for (auto& context : route->contexts) context->set_diagnostic_mutator(nullptr, nullptr);
      if (restored || (bq58::guard_test_armed && bq58::guard_test_detected)) {
        bq58::guard_test_armed = false; bq58::guard_test_detected = true;
        std::fprintf(stderr, "BQ58_NEGATIVE_TEST_DETECTED region=%d m=%zu drained=1 guard_byte_restored=%d\n", bq58::guard_test_region, m, restored ? 1 : 0);
        throw std::runtime_error("BQ55_PREPARED_LINEAR_CHILD_FAULT BQ58_GUARD_DETECTED_DRAINED_RESTORED");
      }
      throw;
    }
    if(bq57profile::mode) bq57profile::save(-1,"dispatch_wait",-1,static_cast<int>(m),dispatch_start,job.profile_generation);
    const std::size_t count = m * static_cast<std::size_t>(n_);
    if (route->algorithm == LinearAlgorithm::kNSplit) {
      if (bq58::pack_scatter_finite) {
        try { linear_mapping::ScatterNFinite(route->outputs, m, static_cast<std::size_t>(n_), route->boundaries, output); }
        catch (...) {
          if (bq58::guard_test_armed && bq58::guard_test_detected && bq58::guard_test_region == 5) {
            for (auto& context : route->contexts) context->set_diagnostic_mutator(nullptr, nullptr);
            bq58::guard_test_armed = false;
            std::fprintf(stderr, "BQ58_NONFINITE_SCATTER_DETECTED m=%zu drained=1\n", m);
            throw std::runtime_error("BQ55_PREPARED_LINEAR_CHILD_FAULT BQ58_NONFINITE_SCATTER_DETECTED");
          }
          throw;
        }
      } else linear_mapping::ScatterN(route->outputs, m, static_cast<std::size_t>(n_), route->boundaries, output);
    } else {
      linear_mapping::ReduceK3(route->outputs, count, output);
    }
    for (std::size_t lane = 0; lane < 3; ++lane) {
      last_child_run_rcs_.push_back(route->child_rcs[lane]);
      const bool certified = bq58::hotpath_lean && route->guard_evidence[lane].complete
          ? route->contexts[lane]->valid_guard_evidence(route->guard_evidence[lane], static_cast<int>(m))
          : route->contexts[lane]->guards_ok(true);
      last_guards_ok_ = last_guards_ok_ && certified;
      if (measure_parent) {
      last_timing_.pack_us += route->child_timings[lane].pack_us;
      last_timing_.host_to_buffer_us += route->child_timings[lane].host_to_buffer_us;
      last_timing_.to_device_us += route->child_timings[lane].to_device_us;
      last_timing_.c_to_device_us += route->child_timings[lane].c_to_device_us;
      last_timing_.run_us += route->child_timings[lane].run_us;
      last_timing_.from_device_us += route->child_timings[lane].from_device_us;
      last_timing_.buffer_to_host_us += route->child_timings[lane].buffer_to_host_us;
      last_timing_.guard_us += route->child_timings[lane].guard_us;
      }
    }
    const bool output_finite = (bq58::hotpath_lean || bq58::pack_scatter_finite) && route->algorithm == LinearAlgorithm::kNSplit
        ? true : Finite(output, count);
    if (!last_guards_ok_ || !output_finite)
      throw std::runtime_error("PreparedLinear split guard or finite output failure: " + identity_);
  }
  if (bq58::hotpath_lean) {
    finite_output_ = output; finite_count_ = m * static_cast<std::size_t>(n_); finite_m_ = m;
    finite_generation_ = bq58::engine_generation; finite_epoch_ = run_epoch_;
  }
  if (measure_parent) last_timing_.e2e_us = ElapsedUs(started);
}

bool PreparedLinear::valid_finite_output(const float* output, std::size_t count, std::size_t m) const noexcept {
  return output && output == finite_output_ && count == finite_count_ && m == finite_m_ &&
      finite_generation_ == bq58::engine_generation && finite_epoch_ == run_epoch_ && finite_epoch_ != 0;
}

}  // namespace qwen35_v04
}  // namespace models
