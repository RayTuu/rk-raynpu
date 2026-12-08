#include "bq642_gdn_prefill.h"
#include "bq622_gdn_decode.h"
#include "bq5113_ffn_graph.h"
#include "bq510_capture.h"
#include "bq511_ffn_direct.h"
#include "bq510_mapping.h"
#include "bq510_options.h"
#include "bq510_contiguous.h"
#include "qwen35_block.h"
#include "bq57_profile.h"
#include "bq58_options.h"
namespace bq58 { bool hotpath_lean = false; bool pack_p01 = false; bool pack_neon = false; bool pack_direct = false; bool pack_direct_output = false, pack_scatter_finite = false, pack_head_workspace = false, pack_head_move = false, pack_head_fuse = false, pack_block_workspace = false; bool pack_verify_consumed = false; int conv_policy = 0; bool conv_audit = false, block_workspace_audit = false; std::string block_workspace_audit_path; std::atomic<bool> conv_fault_armed{false}, conv_fault_detected{false}, head_fault_detected{false}; int conv_fault_layer=-1, conv_fault_position=-1, conv_fault_lane=-1; std::string conv_audit_path, conv_audit_case, conv_audit_phase; bool task_cpu_time = false; bool diagnostic_counters = false; std::atomic<std::uint64_t> guard_scans{0}, guard_cert_ok{0}, finite_cert_ok{0}, task_cpu_calls{0}, block_cert_ok{0}, cpu_input_cert_ok{0}, diag_prefill_snapshot{0}, diag_decode_history{0}, diag_head_evidence{0}, diag_head_streams{0}, diag_linear_timing{0}; std::uint64_t engine_generation = 0; int guard_test_region = -1, guard_test_m = 0; bool guard_test_last = false, guard_test_armed = false, guard_test_detected = false; }
#include "qwen35_linear_op.h"
#include "qwen35_matmul_adapter.h"

#include "../../runtime/qwen35_v04/request_state.h"
#include "../qwen35_v02/reused/common/fp16.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <array>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <utility>

namespace models {
namespace qwen35_v04 {
thread_local std::size_t q10_device_m = 0;
thread_local std::size_t q10_ffn_m = 0;
namespace {

constexpr std::size_t kHidden = 1024;
constexpr std::size_t kIntermediate = 3584;
constexpr std::size_t kGdnHeads = 16;
constexpr std::size_t kGdnDim = 128;
constexpr std::size_t kFaHeads = 8;
constexpr std::size_t kKvHeads = 2;
constexpr std::size_t kHeadDim = 256;
using ComponentClock = std::chrono::steady_clock;

double ElapsedMicroseconds(ComponentClock::time_point started) {
  return std::chrono::duration<double, std::micro>(ComponentClock::now() - started).count();
}

bool Finite(const float* values, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) if (!std::isfinite(values[i])) return false;
  return true;
}

float MaxAbs(const float* values, std::size_t count) {
  float value = 0.0f;
  for (std::size_t i = 0; i < count; ++i) value = std::max(value, std::fabs(values[i]));
  return value;
}

void CaptureQ5L0GdnQkvInput(std::size_t layer, std::size_t position, std::size_t m,
                            const float* input) {
  const char* prefix_env = std::getenv("BQ51_CAPTURE_L0_GDN_QKV_PREFIX");
  if (!prefix_env || prefix_env[0] == '\0' || layer != 0) return;
  const char* phase = nullptr;
  if (position == 0 && m == 25) phase = "P25";
  else if (position == 25 && m == 1) phase = "D1";
  else return;

  static bool captured_prefill = false;
  static bool captured_decode = false;
  bool& already_captured = std::string(phase) == "P25" ? captured_prefill : captured_decode;
  if (already_captured) throw std::logic_error("BQ51 L0 GDN qkv input capture attempted twice for one phase");
  const std::size_t count = m * kHidden;
  std::vector<std::uint16_t> consumed_fp16(count);
  for (std::size_t i = 0; i < count; ++i) consumed_fp16[i] = b3::float_to_half(input[i]);

  const std::string prefix(prefix_env);
  const std::string fp32_path = prefix + "_" + phase + ".fp32.f32le.bin";
  const std::string fp16_path = prefix + "_" + phase + ".consumed.fp16le.bin";
  const auto write_exact = [](const std::string& path, const void* data, std::size_t bytes) {
    std::ofstream out(path.c_str(), std::ios::binary | std::ios::out);
    if (!out) throw std::runtime_error("cannot create Q5-1 projection input fixture: " + path);
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    out.flush();
    if (!out) throw std::runtime_error("incomplete Q5-1 projection input fixture: " + path);
  };
  write_exact(fp32_path, input, count * sizeof(float));
  write_exact(fp16_path, consumed_fp16.data(), count * sizeof(std::uint16_t));
  already_captured = true;
}

std::vector<float> ReadF32(const std::string& path, std::size_t count) {
  std::ifstream input(path.c_str(), std::ios::binary | std::ios::ate);
  if (!input) throw std::runtime_error("missing Qwen block tensor: " + path);
  const std::streamoff bytes = static_cast<std::streamoff>(count * sizeof(float));
  if (input.tellg() != bytes) throw std::runtime_error("Qwen block tensor byte count mismatch: " + path);
  std::vector<float> values(count);
  input.seekg(0);
  input.read(reinterpret_cast<char*>(values.data()), bytes);
  if (!input || !Finite(values.data(), values.size())) throw std::runtime_error("Qwen block tensor read/nonfinite: " + path);
  return values;
}

DenseWeight ReadDense(const std::string& directory, const std::string& basename,
                      std::size_t k, std::size_t n) {
  DenseWeight weight;
  weight.k = k;
  weight.n = n;
  weight.w_nk = ReadF32(directory + "/" + basename + ".W_NK.f32le.bin", k * n);
  return weight;
}

const DenseWeight& DenseAt(const BlockWeights& weights, const std::string& key) {
  const auto found = weights.dense.find(key);
  if (found == weights.dense.end()) throw std::invalid_argument("missing dense projection " + key);
  return found->second;
}

void ValidateVector(const std::vector<float>& values, std::size_t expected, const char* name) {
  if (values.size() != expected || !Finite(values.data(), values.size()))
    throw std::invalid_argument(std::string("invalid Qwen block parameter: ") + name);
}

float Silu(float x) {
  if (x >= 0.0f) return x / (1.0f + std::exp(-x));
  const float e = std::exp(x);
  return x * e / (1.0f + e);
}

float Sigmoid(float x) {
  if (x >= 0.0f) return 1.0f / (1.0f + std::exp(-x));
  const float e = std::exp(x);
  return e / (1.0f + e);
}

float Softplus(float x) {
  if (x > 20.0f) return x;
  if (x < -20.0f) return std::exp(x);
  return std::log1p(std::exp(x));
}

void OrdinaryRms(const float* input, const std::vector<float>& weight, std::size_t m,
                 std::size_t width, float eps, float* output) {
  if (weight.size() != width) throw std::invalid_argument("RMSNorm weight width mismatch");
  for (std::size_t row = 0; row < m; ++row) {
    const float* x = input + row * width;
    float sum = 0.0f;
    for (std::size_t i = 0; i < width; ++i) sum += x[i] * x[i];
    const float scale = 1.0f / std::sqrt(sum / width + eps);
    for (std::size_t i = 0; i < width; ++i) output[row * width + i] = (x[i] * scale) * (1.0f + weight[i]);
  }
}

void GatedRms(const float* input, const float* gate, const std::vector<float>& weight,
              std::size_t rows, std::size_t width, float eps, float* output) {
  if (weight.size() != width) throw std::invalid_argument("gated RMSNorm weight width mismatch");
  for (std::size_t row = 0; row < rows; ++row) {
    const float* x = input + row * width;
    float sum = 0.0f;
    for (std::size_t i = 0; i < width; ++i) sum += x[i] * x[i];
    const float scale = 1.0f / std::sqrt(sum / width + eps);
    for (std::size_t i = 0; i < width; ++i) {
      const float normalized = x[i] * scale;
      output[row * width + i] = (normalized * weight[i]) * Silu(gate[row * width + i]);
    }
  }
}

std::vector<float> ApplyLinear(const std::string& name, const float* input, std::size_t m,
                               std::size_t n, LinearExecutor& executor) {
  std::vector<float> output(m * n);
  executor.Run(name, input, m, output.data());
  if (!(bq58::hotpath_lean && executor.has_finite_proof(name, output.data(), output.size(), m)) &&
      !Finite(output.data(), output.size())) throw std::domain_error("nonfinite Linear output: " + name);
  return output;
}

void ApplyFfn(const BlockWeights& weights, const float* hidden, std::size_t m,
              LinearExecutor& linears, std::vector<float>* output, std::size_t position, bool vision_step) {
  const auto bq511_ffn_cell = bq511::FfnCell(weights.layer_index, position, m);
  bq510::Save(bq511_ffn_cell, "input", hidden, m * kHidden);
  std::vector<float> normalized(m * kHidden);
  { bq57profile::Scope p("ffn_norm",static_cast<int>(weights.layer_index),static_cast<int>(position));
    OrdinaryRms(hidden, weights.post_norm, m, kHidden, weights.norm_epsilon, normalized.data()); }
  std::vector<float> gate, up, combined;
  const bool consumer_direct = bq510::FfnDirect(m, position, vision_step);
  const bool direct = bq510::Merged(m) && consumer_direct;
  if (bq510::Merged(m)) {
    combined = ApplyLinear("ffn.gu", normalized.data(), m, 2u * kIntermediate, linears);
    if (!direct) {
      gate.resize(m*kIntermediate); up.resize(m*kIntermediate);
      bq57profile::Scope scope("ffn_split_rows",static_cast<int>(weights.layer_index),static_cast<int>(position));
      bq510::SplitRows(combined.data(), m, kIntermediate, kIntermediate, gate.data(), up.data());
      std::vector<float>().swap(combined);
    }
  } else {
    gate=ApplyLinear("ffn.gate",normalized.data(),m,kIntermediate,linears);
    up=ApplyLinear("ffn.up",normalized.data(),m,kIntermediate,linears);
  }
  const auto q510_ffn=bq510::Cell("F",weights.layer_index,position,m);
  bq510::Save(q510_ffn,"A32",normalized.data(),normalized.size());
  if (direct && !q510_ffn.empty()) {
    gate.resize(m*kIntermediate); up.resize(m*kIntermediate);
    bq510::SplitRows(combined.data(),m,kIntermediate,kIntermediate,gate.data(),up.data());
  }
  bq510::Save(q510_ffn,"gate",gate.data(),gate.size()); bq510::Save(q510_ffn,"up",up.data(),up.size());
  std::vector<float> product(m * kIntermediate);
  { bq57profile::Scope p("ffn_silu_product",static_cast<int>(weights.layer_index),static_cast<int>(position));
    if (direct) {
      bq511::ConsumeMergedFfn(combined.data(), m, kIntermediate, product.data(), Silu);
    } else {
      for (std::size_t i = 0; i < product.size(); ++i) product[i] = Silu(gate[i]) * up[i];
    }
  }
  const auto down = ApplyLinear("ffn.down", product.data(), m, kHidden, linears);
  output->resize(m * kHidden);
  { bq57profile::Scope p("ffn_residual",static_cast<int>(weights.layer_index),static_cast<int>(position));
    for (std::size_t i = 0; i < output->size(); ++i) (*output)[i] = hidden[i] + down[i]; }
  bq510::Save(bq511_ffn_cell, "output", output->data(), output->size());
}

std::uint64_t ThreadCpuTimeUs() {
  if (bq58::diagnostic_counters) ++bq58::task_cpu_calls;
  rusage usage{};
  if (getrusage(RUSAGE_THREAD, &usage) != 0) return 0;
  const std::uint64_t user = static_cast<std::uint64_t>(usage.ru_utime.tv_sec) * 1000000u +
                             static_cast<std::uint64_t>(usage.ru_utime.tv_usec);
  const std::uint64_t system = static_cast<std::uint64_t>(usage.ru_stime.tv_sec) * 1000000u +
                               static_cast<std::uint64_t>(usage.ru_stime.tv_usec);
  return user + system;
}

std::vector<int> CurrentAffinity() {
  cpu_set_t set;
  CPU_ZERO(&set);
  if (pthread_getaffinity_np(pthread_self(), sizeof(set), &set) != 0) return {};
  std::vector<int> result;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) if (CPU_ISSET(cpu, &set)) result.push_back(cpu);
  return result;
}

void PinCurrentThreadToCpu(int cpu, const char* owner) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  const int rc = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
  if (rc != 0) throw std::runtime_error(std::string(owner) + " pthread_setaffinity_np rc=" +
                                       std::to_string(rc) + " cpu=" + std::to_string(cpu));
  if (CurrentAffinity() != std::vector<int>{cpu})
    throw std::runtime_error(std::string(owner) + " effective affinity differs from requested CPU " +
                             std::to_string(cpu));
}

struct GdnHeadJob {
  const BlockWeights* weights = nullptr;
  const float* convolved = nullptr;
  const float* a = nullptr;
  const float* b = nullptr;
  std::size_t m = 0;
  std::vector<float>* recurrent = nullptr;
  std::vector<float>* core = nullptr;
  bool inject_fault = false;
  bool* fault_injected = nullptr;
};

void ComputeOneGdnHead(const GdnHeadJob& job, std::size_t head) {
  const BlockWeights& weights = *job.weights;
  float q[kGdnDim]{};
  float key[kGdnDim]{};
  float value[kGdnDim]{};
  std::vector<float>& recurrent = *job.recurrent;
  std::vector<float>& core = *job.core;
  for (std::size_t row = 0; row < job.m; ++row) {
    const std::size_t qbase = head * kGdnDim;
    float qnorm = 1.0e-6f;
    float knorm = 1.0e-6f;
    for (std::size_t d = 0; d < kGdnDim; ++d) {
      q[d] = job.convolved[row * 6144u + qbase + d];
      key[d] = job.convolved[row * 6144u + 2048u + qbase + d];
      value[d] = job.convolved[row * 6144u + 4096u + qbase + d];
      qnorm += q[d] * q[d];
      knorm += key[d] * key[d];
    }
    const float qscale = 1.0f / std::sqrt(static_cast<float>(qnorm));
    const float kscale = 1.0f / std::sqrt(static_cast<float>(knorm));
    for (std::size_t d = 0; d < kGdnDim; ++d) { q[d] *= qscale; key[d] *= kscale; }
    const float log_decay = -std::exp(weights.a_log[head]) *
        Softplus(job.a[row * 16u + head] + weights.dt_bias[head]);
    const float decay = std::exp(log_decay);
    const float beta = Sigmoid(job.b[row * 16u + head]);
    const std::size_t matrix = head * 128u * 128u;
    for (std::size_t kd = 0; kd < kGdnDim; ++kd)
      for (std::size_t vd = 0; vd < kGdnDim; ++vd)
        recurrent[matrix + kd * kGdnDim + vd] *= decay;
    const int q510_strategy=bq510::Rec(job.m);
    if(q510_strategy) {
      const float scale=1.0f/std::sqrt(static_cast<float>(kGdnDim));
      bq510::ContinuousUpdate(recurrent.data()+matrix,key,q,value,beta,scale,
          core.data()+row*2048u+head*kGdnDim,q510_strategy==1?128:16);
    } else {
    for (std::size_t vd = 0; vd < kGdnDim; ++vd) {
      float retrieved = 0.0f;
      for (std::size_t kd = 0; kd < kGdnDim; ++kd)
        retrieved += recurrent[matrix + kd * kGdnDim + vd] * key[kd];
      const float delta = (value[vd] - retrieved) * beta;
      for (std::size_t kd = 0; kd < kGdnDim; ++kd)
        recurrent[matrix + kd * kGdnDim + vd] += key[kd] * delta;
    }
    const float qscale_attn = 1.0f / std::sqrt(static_cast<float>(kGdnDim));
    for (std::size_t vd = 0; vd < kGdnDim; ++vd) {
      float out = 0.0f;
      for (std::size_t kd = 0; kd < kGdnDim; ++kd)
        out += recurrent[matrix + kd * kGdnDim + vd] * q[kd];
      core[row * 2048u + head * kGdnDim + vd] = out * qscale_attn;
    }
    }
    if(bq510::cpu_fault_armed && static_cast<int>(weights.layer_index)==bq510::fault_layer && ((bq510::fault_position==0 && job.m==25)||(bq510::fault_position==25 && job.m==1)) && head==7 && row==0) {
      bq510::cpu_fault_armed=false;bq510::fault_fired=true;bq58::head_fault_detected=true;
      throw std::runtime_error("BQ55_PREPARED_LINEAR_CHILD_FAULT Q510_CPU_HEAD7_AFTER_WRITE");
    }
    if (job.inject_fault && job.fault_injected != nullptr && head == 7 && row == 0 &&
        !*job.fault_injected) {
      *job.fault_injected = true;
      throw std::runtime_error("BQ54_CPU_FAULT layer0_head7_first_row_after_write");
    }
  }
}

void ComputeGdnHeadLane(void* opaque, int lane) {
  GdnHeadJob& job = *static_cast<GdnHeadJob*>(opaque);
  if(bq510::local_timing)bq510::cpu_lane_intervals[lane][0]=std::chrono::duration_cast<std::chrono::nanoseconds>(ComponentClock::now().time_since_epoch()).count();
  const std::size_t first = static_cast<std::size_t>(lane) * 4u;
  for (std::size_t head = first; head < first + 4u; ++head) ComputeOneGdnHead(job, head);
  if(bq510::local_timing)bq510::cpu_lane_intervals[lane][1]=std::chrono::duration_cast<std::chrono::nanoseconds>(ComponentClock::now().time_since_epoch()).count();
}

struct PrefillFaultJob {
  bq642::PrefillView view;
  bool inject_legacy;
  bool inject_local;
  bool* local_fired;
};
void ComputePrefillFaultLane(void* opaque, int lane) {
  auto& job=*static_cast<PrefillFaultJob*>(opaque);
  const auto& p=job.view.base;
  const std::size_t first=static_cast<std::size_t>(lane)*4u;
  for (std::size_t head=first;head<first+4u;++head) for (std::size_t row=0;row<25u;++row) {
    bq622::DecodeView one{p.convolved+row*6144u,p.a+row*16u,p.b+row*16u,
      p.a_log,p.dt_bias,p.state,p.core+row*2048u};
    bq622::DecodeNeon4Head(one,head);
    if (head!=7u || row!=0u) continue;
    if (job.inject_legacy) {
      bq510::cpu_fault_armed=false;bq510::fault_fired=true;bq58::head_fault_detected=true;
      throw std::runtime_error("BQ55_PREPARED_LINEAR_CHILD_FAULT Q510_CPU_HEAD7_AFTER_WRITE");
    }
    if (job.inject_local && job.local_fired && !*job.local_fired) {
      *job.local_fired=true;
      throw std::runtime_error("BQ54_CPU_FAULT layer0_head7_first_row_after_write");
    }
  }
}

struct DecodeAuditJob {
  bq622::DecodeView view;
  bool inject_legacy;
  bool inject_local;
  bool inject_f8;
  bool* local_fired;
};
void ComputeDecodeAuditLane(void* opaque, int lane) {
  auto& job=*static_cast<DecodeAuditJob*>(opaque);
  const std::size_t first=static_cast<std::size_t>(lane)*4u;
  for (std::size_t head=first;head<first+4u;++head) {
    bq622::DecodeNeon4Head(job.view,head);
    if (head!=7u) continue;
    if (job.inject_f8 && bq622::fault_s_armed.exchange(false,std::memory_order_relaxed)) {
      bq622::fault_s_fired.store(true,std::memory_order_relaxed);
      throw std::runtime_error("BQ62_F8_SIMD_L20_HEAD7_AFTER_PRIVATE_WRITE");
    }
    if (job.inject_legacy) {
      bq510::cpu_fault_armed=false;bq510::fault_fired=true;bq58::head_fault_detected=true;
      throw std::runtime_error("BQ55_PREPARED_LINEAR_CHILD_FAULT Q510_CPU_HEAD7_AFTER_WRITE");
    }
    if (job.inject_local && job.local_fired && !*job.local_fired) {
      *job.local_fired=true;
      throw std::runtime_error("BQ54_CPU_FAULT layer0_head7_first_row_after_write");
    }
  }
}


void ComputeGdnOriginalRowHead(const BlockWeights& weights, const float* convolved,
                               const float* a, const float* b, std::size_t m,
                               std::vector<float>* recurrent, std::vector<float>* core) {
  float q[kGdnDim]{};
  float key[kGdnDim]{};
  float value[kGdnDim]{};
  for (std::size_t row = 0; row < m; ++row) {
    for (std::size_t head = 0; head < kGdnHeads; ++head) {
      const std::size_t qbase = head * kGdnDim;
      float qnorm = 1.0e-6f;
      float knorm = 1.0e-6f;
      for (std::size_t d = 0; d < kGdnDim; ++d) {
        q[d] = convolved[row * 6144u + qbase + d];
        key[d] = convolved[row * 6144u + 2048u + qbase + d];
        value[d] = convolved[row * 6144u + 4096u + qbase + d];
        qnorm += q[d] * q[d];
        knorm += key[d] * key[d];
      }
      const float qscale = 1.0f / std::sqrt(static_cast<float>(qnorm));
      const float kscale = 1.0f / std::sqrt(static_cast<float>(knorm));
      for (std::size_t d = 0; d < kGdnDim; ++d) { q[d] *= qscale; key[d] *= kscale; }
      const float log_decay = -std::exp(weights.a_log[head]) * Softplus(a[row * 16u + head] + weights.dt_bias[head]);
      const float decay = std::exp(log_decay);
      const float beta = Sigmoid(b[row * 16u + head]);
      const std::size_t matrix = head * 128u * 128u;
      for (std::size_t kd = 0; kd < kGdnDim; ++kd)
        for (std::size_t vd = 0; vd < kGdnDim; ++vd)
          (*recurrent)[matrix + kd * kGdnDim + vd] *= decay;
      for (std::size_t vd = 0; vd < kGdnDim; ++vd) {
        float retrieved = 0.0f;
        for (std::size_t kd = 0; kd < kGdnDim; ++kd)
          retrieved += (*recurrent)[matrix + kd * kGdnDim + vd] * key[kd];
        const float delta = (value[vd] - retrieved) * beta;
        for (std::size_t kd = 0; kd < kGdnDim; ++kd)
          (*recurrent)[matrix + kd * kGdnDim + vd] += key[kd] * delta;
      }
      const float qscale_attn = 1.0f / std::sqrt(static_cast<float>(kGdnDim));
      for (std::size_t vd = 0; vd < kGdnDim; ++vd) {
        float out = 0.0f;
        for (std::size_t kd = 0; kd < kGdnDim; ++kd)
          out += (*recurrent)[matrix + kd * kGdnDim + vd] * q[kd];
        (*core)[row * 2048u + head * kGdnDim + vd] = out * qscale_attn;
      }
    }
  }
}

bool FirstDifference(const std::vector<float>& left, const std::vector<float>& right,
                     std::size_t* index) {
  if (left.size() != right.size()) { *index = std::min(left.size(), right.size()); return false; }
  for (std::size_t i = 0; i < left.size(); ++i) {
    if (std::memcmp(&left[i], &right[i], sizeof(float)) != 0) { *index = i; return false; }
  }
  *index = static_cast<std::size_t>(-1);
  return true;
}

struct Bq58ConvJob {
  const BlockWeights* weights;
  const float* qkv;
  const float* old_history;
  float* convolved;
  float* next_history;
  std::size_t m;
  int inject_lane = -1;
};

void Bq58ConvChannels(const Bq58ConvJob& job, std::size_t begin, std::size_t end) {
  if (job.m == 0 || job.m > 25 || begin > end || end > 6144u)
    throw std::invalid_argument("BQ58 convolution shape or channel range invalid");
  float temporal[29];
  for (std::size_t channel = begin; channel < end; ++channel) {
    for (std::size_t slot = 0; slot < 4u; ++slot) temporal[slot] = job.old_history[channel * 4u + slot];
    for (std::size_t row = 0; row < job.m; ++row) temporal[row + 4u] = job.qkv[row * 6144u + channel];
    for (std::size_t row = 0; row < job.m; ++row) {
      float sum = 0.0f;
      const std::size_t offset = row + 1u;
      for (std::size_t tap = 0; tap < 4u; ++tap) sum += temporal[offset + tap] * job.weights->conv_w_ck[channel * 4u + tap];
      job.convolved[row * 6144u + channel] = Silu(sum);
    }
    for (std::size_t slot = 0; slot < 4u; ++slot) job.next_history[channel * 4u + slot] = temporal[job.m + slot];
    if (job.inject_lane >= 0 && channel == static_cast<std::size_t>(job.inject_lane) * 1536u &&
        bq58::conv_fault_armed.exchange(false)) {
      bq58::conv_fault_detected = true;
      throw std::runtime_error("BQ58_CONV_FAULT after first channel output/history write");
    }
  }
}

void Bq58ConvLane(void* opaque, int lane) {
  if (lane < 0 || lane >= 4) throw std::invalid_argument("BQ58 convolution lane invalid");
  auto& job = *static_cast<Bq58ConvJob*>(opaque);
  Bq58ConvChannels(job, static_cast<std::size_t>(lane) * 1536u, static_cast<std::size_t>(lane + 1) * 1536u);
}

std::vector<float> RunGdnMixer(const BlockWeights& weights, const float* normalized,
                               std::size_t m, std::size_t position,
                               LinearExecutor& linears,
                               runtime::qwen35_v04::LayerRequestState* state,
                               BlockResult::ComponentTiming* timing,
                               GdnExecutionContext* execution, bool private_state, bool vision_step) {
  CaptureQ5L0GdnQkvInput(weights.layer_index, position, m, normalized);
  std::vector<float> qkv(m * 6144u);
  std::vector<float> z;
  bool qkv_proved = false;
  if(bq510::options.z==2) {
    const auto merged=ApplyLinear("gdn.qkvz",normalized,m,8192,linears);z.resize(m*2048u);
    for(std::size_t row=0;row<m;++row)std::copy_n(merged.data()+row*8192u,6144,qkv.data()+row*6144u);
    if(bq510::split_fault_armed && static_cast<int>(weights.layer_index)==bq510::fault_layer && static_cast<int>(position)==bq510::fault_position) {
      linears.InvalidateOutput("gdn.qkvz");bq510::split_fault_armed=false;bq510::fault_fired=true;bq58::head_fault_detected=true;
      throw std::runtime_error("BQ55_PREPARED_LINEAR_CHILD_FAULT Q510_PRIVATE_QKV_BEFORE_Z_PUBLISH");
    }
    for(std::size_t row=0;row<m;++row)std::copy_n(merged.data()+row*8192u+6144u,2048,z.data()+row*2048u);
    qkv_proved=false;
  } else if (execution != nullptr && execution->qkv_project != nullptr)
    execution->qkv_project(execution->qkv_project_opaque, normalized, m, qkv.data());
  else {
    linears.Run("gdn.qkv", normalized, m, qkv.data());
    qkv_proved = bq58::hotpath_lean && linears.has_finite_proof("gdn.qkv", qkv.data(), qkv.size(), m);
  }
  if (!qkv_proved && !Finite(qkv.data(), qkv.size())) throw std::domain_error("nonfinite Linear output: gdn.qkv");
  if(bq510::options.z!=2) z=ApplyLinear("gdn.z",normalized,m,2048,linears);
  const auto q510_z=bq510::Cell("Z",weights.layer_index,position,m);
  bq510::Save(q510_z,"A32",normalized,m*1024u);bq510::Save(q510_z,"qkv",qkv.data(),qkv.size());bq510::Save(q510_z,"z",z.data(),z.size());
  const auto a = ApplyLinear("gdn.a", normalized, m, 16, linears);
  const auto b = ApplyLinear("gdn.b", normalized, m, 16, linears);

  const auto history_copy_started = timing ? ComponentClock::now() : ComponentClock::time_point{};
  const std::uint64_t bq511_history_copy = bq57profile::mode ? bq57profile::now() : 0;
  const std::vector<float> old_history = state->convolution_history;
  if (bq57profile::mode) bq57profile::save(-1,"state_gdn_history_copy",static_cast<int>(weights.layer_index),static_cast<int>(position),bq511_history_copy);
  if (timing) {
    timing->state_copy_us += ElapsedMicroseconds(history_copy_started);
    timing->state_copy_bytes += old_history.size() * sizeof(float);
    timing->gdn_conv_state_bytes = old_history.size() * sizeof(float);
  }
  if (old_history.size() != 6144u * 4u || weights.conv_w_ck.size() != 6144u * 4u)
    throw std::invalid_argument("GDN convolution state/weight size mismatch");
  const std::uint64_t bq57_conv = bq57profile::mode ? bq57profile::now() : 0;
  const auto conv_started = timing ? ComponentClock::now() : ComponentClock::time_point{};
  std::vector<float> convolved(m * 6144u);
  std::vector<float> next_history(6144u * 4u);
  if (bq58::conv_policy == 0 || (bq58::conv_policy == 2 && m == 1)) {
    std::vector<float> temporal(m + 4u);
    for (std::size_t channel = 0; channel < 6144u; ++channel) {
      for (std::size_t slot = 0; slot < 4u; ++slot) temporal[slot] = old_history[channel * 4u + slot];
      for (std::size_t row = 0; row < m; ++row) temporal[row + 4u] = qkv[row * 6144u + channel];
      for (std::size_t row = 0; row < m; ++row) {
        float sum = 0.0f;
        const std::size_t offset = row + 1u;
        for (std::size_t tap = 0; tap < 4u; ++tap) sum += temporal[offset + tap] * weights.conv_w_ck[channel * 4u + tap];
        convolved[row * 6144u + channel] = Silu(sum);
      }
      for (std::size_t slot = 0; slot < 4u; ++slot) next_history[channel * 4u + slot] = temporal[m + slot];
    }
  } else {
    const int inject_lane = bq58::conv_fault_armed &&
        static_cast<int>(weights.layer_index)==bq58::conv_fault_layer &&
        static_cast<int>(position)==bq58::conv_fault_position ? bq58::conv_fault_lane : -1;
    Bq58ConvJob job{&weights, qkv.data(), old_history.data(), convolved.data(), next_history.data(), m, inject_lane};
    if (bq58::conv_policy == 1) Bq58ConvChannels(job, 0, 6144u);
    else {
      if (!execution || !execution->workers || execution->workers->closed())
        throw std::runtime_error("BQ58 convolution requires prepared fixed worker pool");
      try { execution->workers->RunFourConv(&job, &Bq58ConvLane); }
      catch (...) {
        if (bq58::conv_fault_detected) {
          std::fprintf(stderr, "BQ58_CONV_FAULT_DRAINED layer=%zu position=%zu lane=%d\n", weights.layer_index, position, inject_lane);
          throw std::runtime_error("BQ55_PREPARED_LINEAR_CHILD_FAULT BQ58_CONV_FAULT_DRAINED");
        }
        throw;
      }
    }
    if (!Finite(convolved.data(), convolved.size()) || !Finite(next_history.data(), next_history.size()))
      throw std::domain_error("BQ58 convolution produced nonfinite output/history");
  }
  if (bq58::conv_audit) {
    if (!execution || !execution->workers || execution->workers->closed())
      throw std::runtime_error("BQ58 convolution local audit requires workers");
    std::vector<float> serial_out(convolved.size()), parallel_out(convolved.size());
    std::vector<float> serial_hist(next_history.size()), parallel_hist(next_history.size());
    std::vector<float> serial_old(old_history.size()), parallel_old(old_history.size());
    Bq58ConvJob serial_job{&weights, qkv.data(), serial_old.data(), serial_out.data(), serial_hist.data(), m};
    Bq58ConvJob parallel_job{&weights, qkv.data(), parallel_old.data(), parallel_out.data(), parallel_hist.data(), m};
    std::array<double, 10> serial_us{}, parallel_us{};
    for (int iteration = 0; iteration < 12; ++iteration) {
      for (int order = 0; order < 2; ++order) {
        const bool parallel = (order == 0) == (iteration % 2 == 1);
        const auto start = ComponentClock::now();
        auto& old = parallel ? parallel_old : serial_old;
        std::copy(old_history.begin(),old_history.end(),old.begin());
        if (parallel) execution->workers->RunFourConv(&parallel_job, &Bq58ConvLane);
        else Bq58ConvChannels(serial_job, 0, 6144u);
        const auto& out = parallel ? parallel_out : serial_out;
        const auto& history = parallel ? parallel_hist : serial_hist;
        if (!Finite(out.data(), out.size()) || !Finite(history.data(), history.size()))
          throw std::domain_error("BQ58 convolution audit nonfinite output/history");
        const double elapsed = ElapsedMicroseconds(start);
        if (iteration >= 2) (parallel ? parallel_us : serial_us)[static_cast<std::size_t>(iteration - 2)] = elapsed;
      }
      const bool exact = std::memcmp(convolved.data(), serial_out.data(), convolved.size()*sizeof(float)) == 0 &&
          std::memcmp(convolved.data(), parallel_out.data(), convolved.size()*sizeof(float)) == 0 &&
          std::memcmp(next_history.data(), serial_hist.data(), next_history.size()*sizeof(float)) == 0 &&
          std::memcmp(next_history.data(), parallel_hist.data(), next_history.size()*sizeof(float)) == 0;
      if (!exact) {
        const auto save = [](const std::string& path, const float* values, std::size_t count) {
          std::ofstream file(path.c_str(), std::ios::binary | std::ios::trunc);
          if (!file || !file.write(reinterpret_cast<const char*>(values), count * sizeof(float)))
            throw std::runtime_error("BQ58 convolution mismatch capture failed");
        };
        const std::string prefix = bq58::conv_audit_path + ".failure";
        save(prefix+".qkv", qkv.data(), qkv.size()); save(prefix+".history", old_history.data(), old_history.size());
        save(prefix+".weight", weights.conv_w_ck.data(), weights.conv_w_ck.size());
        save(prefix+".original", convolved.data(), convolved.size()); save(prefix+".serial", serial_out.data(), serial_out.size());
        save(prefix+".parallel", parallel_out.data(), parallel_out.size());
        save(prefix+".original_history", next_history.data(), next_history.size());
        save(prefix+".serial_history", serial_hist.data(), serial_hist.size()); save(prefix+".parallel_history", parallel_hist.data(), parallel_hist.size());
        throw std::runtime_error("BQ58 convolution actual input exact comparison failed layer=" + std::to_string(weights.layer_index) + " position=" + std::to_string(position));
      }
    }
    std::ofstream audit(bq58::conv_audit_path.c_str(), std::ios::app);
    if (!audit) throw std::runtime_error("BQ58 convolution local audit cannot open record");
    audit << "{\"case\":\"" << bq58::conv_audit_case << "\",\"phase\":\"" << bq58::conv_audit_phase
          << "\",\"layer\":" << weights.layer_index << ",\"position\":" << position << ",\"m\":" << m
          << ",\"exact_original_serial_parallel\":true,\"warmups\":2,\"pairs\":[";
    for (std::size_t i=0; i<10; ++i) audit << (i ? "," : "") << "{\"serial_us\":" << serial_us[i] << ",\"parallel_us\":" << parallel_us[i] << '}';
    audit << "]}\n";
    if (!audit) throw std::runtime_error("BQ58 convolution local audit record write failed");
  }
  if (timing) timing->gdn_convolution_us += ElapsedMicroseconds(conv_started);
  if (bq57profile::mode) bq57profile::save(-1,"gdn_conv_silu",static_cast<int>(weights.layer_index),static_cast<int>(position),bq57_conv);

  const auto recurrent_copy_started = timing ? ComponentClock::now() : ComponentClock::time_point{};
  const std::uint64_t bq511_recurrent_copy = bq57profile::mode ? bq57profile::now() : 0;
  std::vector<float> local_recurrent;
  if (!private_state) local_recurrent = state->recurrent_matrix;
  std::vector<float>& recurrent = private_state ? state->recurrent_matrix : local_recurrent;
  if (bq57profile::mode) bq57profile::save(-1,"state_gdn_recurrent_copy",static_cast<int>(weights.layer_index),static_cast<int>(position),bq511_recurrent_copy);
  if (timing) {
    timing->state_copy_us += ElapsedMicroseconds(recurrent_copy_started);
    timing->state_copy_bytes += private_state ? 0 : recurrent.size() * sizeof(float);
    timing->gdn_recurrent_state_bytes = private_state ? 0 : recurrent.size() * sizeof(float);
  }
  if (recurrent.size() != 16u * 128u * 128u) throw std::invalid_argument("GDN recurrent state size mismatch");
  const auto q510_cpu=bq510::Cell("C",weights.layer_index,position,m);
  bq510::Save(q510_cpu,"seed",recurrent.data(),recurrent.size());
  bq510::Save(q510_cpu,"convolved",convolved.data(),convolved.size());
  bq510::Save(q510_cpu,"a",a.data(),a.size());bq510::Save(q510_cpu,"b",b.data(),b.size());
  bq510::Save(q510_cpu,"alog",weights.a_log.data(),weights.a_log.size());bq510::Save(q510_cpu,"dt",weights.dt_bias.data(),weights.dt_bias.size());
  std::vector<float> core(m * 2048u);
  const std::uint64_t bq57_recurrent = bq57profile::mode ? bq57profile::now() : 0;
  const auto recurrent_started = timing ? ComponentClock::now() : ComponentClock::time_point{};
  const bool padded_text = q10_device_m > 1u && m < 25u && m <= q10_device_m;
  const bool neon_row = !padded_text && m == 1u && (vision_step || position >= 25u);
  const bool neon_chunk = padded_text || (m == 25u && (vision_step || position == 0u));
  if (vision_step && (!(q712::ValidStep(position, m) || padded_text) || !bq642::neon_prefill || !bq622::simd_decode))
    throw std::invalid_argument("Q712 GDN requires valid M=1/M=25 NEON4 step");
  if (bq642::neon_prefill && (!execution || !execution->parallel_heads || !execution->workers || !private_state))
    throw std::invalid_argument("BQ642 NEON4 requires private state and HEADS4 workers");
  if (!vision_step && bq622::simd_decode && !((position == 0u && m == 25u) || (position >= 25u && position <= 39u && m == 1u)))
    throw std::invalid_argument("BQ622 unsupported phase/shape");
  if (execution != nullptr && execution->audit_heads) {
    if (execution->workers == nullptr || execution->audit_rows == nullptr)
      throw std::invalid_argument("BQ54 CPU audit requires prepared workers and an audit sink");
    const std::vector<float> seed_state = recurrent;
    std::vector<float> original_state = seed_state, single_state = seed_state, parallel_state = seed_state;
    std::vector<float> original_core(m * 2048u), single_core(m * 2048u), parallel_core(m * 2048u);
    const auto original_started = ComponentClock::now();
    ComputeGdnOriginalRowHead(weights, convolved.data(), a.data(), b.data(), m,
                              &original_state, &original_core);
    const double original_wall_us = ElapsedMicroseconds(original_started);
    GdnHeadJob single_job{&weights, convolved.data(), a.data(), b.data(), m,
                          &single_state, &single_core, false, nullptr};
    const auto single_started = ComponentClock::now();
    for (std::size_t head = 0; head < kGdnHeads; ++head) ComputeOneGdnHead(single_job, head);
    const double single_wall_us = ElapsedMicroseconds(single_started);
    GdnHeadJob parallel_job{&weights, convolved.data(), a.data(), b.data(), m,
                             &parallel_state, &parallel_core, false, nullptr};
    const auto parallel_started = ComponentClock::now();
    if (bq642::neon_prefill && neon_chunk) {
      if (!private_state || bq510::Rec(m)!=0) throw std::invalid_argument("BQ642 requires private state and reference recurrence");
      auto view=bq642::MakePrefillView({convolved.data(),a.data(),b.data(),weights.a_log.data(),weights.dt_bias.data(),parallel_state.data(),parallel_core.data()},m,position,convolved.size(),a.size(),b.size(),weights.a_log.size(),weights.dt_bias.size(),parallel_state.size(),parallel_core.size(),vision_step);
      execution->workers->RunFour(&view, &bq642::PrefillNeon4Lane, false);
    } else if (bq642::neon_prefill && bq622::simd_decode && neon_row) {
      bq622::DecodeView view{convolved.data(),a.data(),b.data(),weights.a_log.data(),weights.dt_bias.data(),parallel_state.data(),parallel_core.data()};
      execution->workers->RunFour(&view, &bq622::DecodeNeon4Lane, false);
    } else execution->workers->RunFour(&parallel_job, &ComputeGdnHeadLane, false);
    const double parallel_wall_us = ElapsedMicroseconds(parallel_started);
    GdnHeadAuditRow row;
    row.layer = weights.layer_index;
    row.position = position;
    row.m = m;
    std::size_t single_core_difference = static_cast<std::size_t>(-1);
    std::size_t parallel_core_difference = static_cast<std::size_t>(-1);
    std::size_t single_state_difference = static_cast<std::size_t>(-1);
    std::size_t parallel_state_difference = static_cast<std::size_t>(-1);
    row.original_core_equal = row.single_core_equal =
        FirstDifference(original_core, single_core, &single_core_difference);
    row.parallel_core_equal =
        FirstDifference(original_core, parallel_core, &parallel_core_difference);
    row.first_core_difference = single_core_difference != static_cast<std::size_t>(-1)
        ? single_core_difference : parallel_core_difference;
    row.original_state_equal = row.single_state_equal =
        FirstDifference(original_state, single_state, &single_state_difference);
    row.parallel_state_equal =
        FirstDifference(original_state, parallel_state, &parallel_state_difference);
    row.first_state_difference = single_state_difference != static_cast<std::size_t>(-1)
        ? single_state_difference : parallel_state_difference;
    row.original_wall_us = original_wall_us;
    row.helper_single_wall_us = single_wall_us;
    row.helper_parallel_wall_us = parallel_wall_us;
    execution->audit_rows->push_back(row);
    core.swap(parallel_core);
    recurrent.swap(parallel_state);
  } else if (execution != nullptr && execution->parallel_heads) {
    if (execution->workers == nullptr)
      throw std::invalid_argument("BQ54 parallel GDN requires a prepared fixed worker pool");
    const bool inject_this_position = execution->inject_fault_once &&
        position == execution->injected_fault_position;
    GdnHeadJob parallel_job{&weights, convolved.data(), a.data(), b.data(), m,
                            &recurrent, &core, inject_this_position,
                            execution->injected_fault};
    if (bq622::simd_decode && neon_row) {
      if (bq510::Rec(m) != 0) throw std::invalid_argument("BQ622 SIMD requires reference recurrence");
      bq622::DecodeView view{convolved.data(), a.data(), b.data(), weights.a_log.data(),
                              weights.dt_bias.data(), recurrent.data(), core.data()};
      const bool legacy_fault=bq510::cpu_fault_armed && static_cast<int>(weights.layer_index)==bq510::fault_layer && bq510::fault_position==25;
      const bool simd_fault=weights.layer_index==20 && position==25 && bq622::fault_s_armed.load(std::memory_order_relaxed);
      if (legacy_fault || inject_this_position || simd_fault) {
        DecodeAuditJob audit{view,legacy_fault,inject_this_position,simd_fault,execution->injected_fault};
        execution->workers->RunFour(&audit, &ComputeDecodeAuditLane, false);
      } else execution->workers->RunFour(&view, &bq622::DecodeNeon4Lane, false);
    } else if (bq642::neon_prefill && neon_chunk) {
      if (!private_state || bq510::Rec(m)!=0) throw std::invalid_argument("BQ642 requires private state and reference recurrence");
      auto view=bq642::MakePrefillView({convolved.data(),a.data(),b.data(),weights.a_log.data(),weights.dt_bias.data(),recurrent.data(),core.data()},m,position,convolved.size(),a.size(),b.size(),weights.a_log.size(),weights.dt_bias.size(),recurrent.size(),core.size(),vision_step);
      const bool legacy_fault=bq510::cpu_fault_armed && static_cast<int>(weights.layer_index)==bq510::fault_layer && bq510::fault_position==0;
      if (legacy_fault || inject_this_position) {
        PrefillFaultJob job{view,legacy_fault,inject_this_position,execution->injected_fault};
        execution->workers->RunFour(&job,&ComputePrefillFaultLane,false);
      } else execution->workers->RunFour(&view,&bq642::PrefillNeon4Lane,false);
    } else {
      if (bq622::simd_decode && !(position == 0u && m == 25u))
        throw std::invalid_argument("BQ622 unsupported phase/shape");
      execution->workers->RunFour(&parallel_job, &ComputeGdnHeadLane, false);
    }
  } else if (bq622::simd_decode && neon_row) {
    if (bq510::Rec(m) != 0) throw std::invalid_argument("BQ622 SIMD requires reference recurrence");
    bq622::DecodeView view{convolved.data(), a.data(), b.data(), weights.a_log.data(),
                            weights.dt_bias.data(), recurrent.data(), core.data()};
    const bool legacy_fault=bq510::cpu_fault_armed && static_cast<int>(weights.layer_index)==bq510::fault_layer && bq510::fault_position==25;
    const bool simd_fault=weights.layer_index==20 && position==25 && bq622::fault_s_armed.load(std::memory_order_relaxed);
    if (legacy_fault || simd_fault) {
      DecodeAuditJob audit{view,legacy_fault,false,simd_fault,nullptr};
      for (int lane=0;lane<4;++lane) ComputeDecodeAuditLane(&audit,lane);
    } else for (std::size_t head = 0; head < kGdnHeads; ++head) bq622::DecodeNeon4Head(view, head);
  } else {
    ComputeGdnOriginalRowHead(weights, convolved.data(), a.data(), b.data(), m,
                              &recurrent, &core);
  }
  if (timing) timing->gdn_recurrent_s_us += ElapsedMicroseconds(recurrent_started);
  if (bq57profile::mode) bq57profile::save(-1,"gdn_recurrent",static_cast<int>(weights.layer_index),static_cast<int>(position),bq57_recurrent);

  bq510::Save(q510_cpu,"core",core.data(),core.size());bq510::Save(q510_cpu,"state",recurrent.data(),recurrent.size());
  std::vector<float> gated(core.size());
  { bq57profile::Scope p("gdn_gated_norm",static_cast<int>(weights.layer_index),static_cast<int>(position));
    GatedRms(core.data(), z.data(), weights.mixer_norm, m * 16u, 128u, weights.norm_epsilon, gated.data()); }
  const auto output = ApplyLinear("gdn.out", gated.data(), m, kHidden, linears);
  const auto q510_out=bq510::Cell("O",weights.layer_index,position,m);
  bq510::Save(q510_out,"A32",gated.data(),gated.size());bq510::Save(q510_out,"C",output.data(),output.size());
  state->convolution_history.swap(next_history);
  if (!private_state) state->recurrent_matrix.swap(recurrent);
  return output;
}

void ApplyRope(float* value, std::size_t position, const q712::Rope* vision_rope) {
  constexpr double theta = 10000000.0;
  for (std::size_t pair = 0; pair < 32u; ++pair) {
    const double frequency = std::pow(theta, -static_cast<double>(2u * pair) / 64.0);
    const double axis_position = vision_rope
        ? static_cast<double>((*vision_rope)[q712::Axis(pair)])
        : static_cast<double>(position);
    const double angle = axis_position * frequency;
    const float cosine = static_cast<float>(std::cos(angle));
    const float sine = static_cast<float>(std::sin(angle));
    const float left = value[pair];
    const float right = value[pair + 32u];
    value[pair] = left * cosine - right * sine;
    value[pair + 32u] = right * cosine + left * sine;
  }
}

std::vector<float> RunFaMixer(const BlockWeights& weights, const float* normalized,
                              std::size_t m, std::size_t position,
                              LinearExecutor& linears,
                              runtime::qwen35_v04::LayerRequestState* state,
                              BlockResult::ComponentTiming* timing, const q712::Rope* vision_rope) {
  const auto qgate = ApplyLinear("fa.qgate", normalized, m, 4096, linears);
  const auto key_projection = ApplyLinear("fa.k", normalized, m, 512, linears);
  const auto value_projection = ApplyLinear("fa.v", normalized, m, 512, linears);
  const std::size_t old_tokens = state->valid_tokens;
  if (timing) timing->fa_kv_prefix_state_bytes = old_tokens * 512u * 2u * sizeof(float);
  if (old_tokens != position || state->keys.size() < (position + m) * 512u ||
      state->values.size() < (position + m) * 512u) {
    throw std::invalid_argument("FA cache position/capacity mismatch");
  }
  std::vector<float> context(m * 2048u);
  std::vector<float> q(256u), k(256u), scores;
  const std::size_t repeat = kFaHeads / kKvHeads;
  const std::uint64_t bq57_fa = bq57profile::mode ? bq57profile::now() : 0;
  for (std::size_t row = 0; row < m; ++row) {
    const std::size_t current_position = position + row;
    for (std::size_t head = 0; head < kFaHeads; ++head) {
      const std::size_t qhead = head * 512u;
      const std::size_t kv_head = head / repeat;
      float* query = q.data();
      float* key = k.data();
      float qvar = 0.0f;
      for (std::size_t d = 0; d < kHeadDim; ++d) {
        const float qv = qgate[row * 4096u + qhead + d];
        query[d] = qv;
        qvar += qv * qv;
      }
      const float qscale = 1.0f / std::sqrt(qvar / kHeadDim + weights.norm_epsilon);
      for (std::size_t d = 0; d < kHeadDim; ++d) query[d] *= qscale * (1.0f + weights.q_norm[d]);
      float kvar = 0.0f;
      for (std::size_t d = 0; d < kHeadDim; ++d) {
        const float kv = key_projection[row * 512u + kv_head * kHeadDim + d];
        key[d] = kv;
        kvar += kv * kv;
      }
      const float kscale = 1.0f / std::sqrt(kvar / kHeadDim + weights.norm_epsilon);
      for (std::size_t d = 0; d < kHeadDim; ++d) key[d] *= kscale * (1.0f + weights.k_norm[d]);
      const auto* row_rope = vision_rope ? vision_rope + row : nullptr;
      ApplyRope(query, current_position, row_rope);
      ApplyRope(key, current_position, row_rope);
      const std::size_t write = current_position * 512u + kv_head * kHeadDim;
      const auto kv_append_started = timing ? ComponentClock::now() : ComponentClock::time_point{};
      std::copy(key, key + kHeadDim, state->keys.begin() + static_cast<std::ptrdiff_t>(write));
      std::copy(value_projection.begin() + static_cast<std::ptrdiff_t>(row * 512u + kv_head * kHeadDim),
                value_projection.begin() + static_cast<std::ptrdiff_t>(row * 512u + (kv_head + 1u) * kHeadDim),
                state->values.begin() + static_cast<std::ptrdiff_t>(write));
      if (timing) {
        timing->fa_kv_append_us += ElapsedMicroseconds(kv_append_started);
        timing->fa_kv_append_write_bytes += 2u * kHeadDim * sizeof(float);
      }

      const auto kv_attention_started = timing ? ComponentClock::now() : ComponentClock::time_point{};
      const std::size_t key_tokens = current_position + 1u;
      scores.resize(key_tokens);
      float max_score = -std::numeric_limits<float>::infinity();
      for (std::size_t token = 0; token < key_tokens; ++token) {
        const float* cached_key = state->keys.data() + token * 512u + kv_head * kHeadDim;
        float score = 0.0f;
        for (std::size_t d = 0; d < kHeadDim; ++d) score += query[d] * cached_key[d];
        scores[token] = score * (1.0f / 16.0f);
        max_score = std::max(max_score, scores[token]);
      }
      float denom = 0.0f;
      for (float& score : scores) { score = std::exp(score - max_score); denom += score; }
      for (std::size_t d = 0; d < kHeadDim; ++d) {
        float sum = 0.0f;
        for (std::size_t token = 0; token < key_tokens; ++token) {
          const float* cached_value = state->values.data() + token * 512u + kv_head * kHeadDim;
          sum += static_cast<float>(scores[token] / denom) * cached_value[d];
        }
        const float gate = Sigmoid(qgate[row * 4096u + qhead + kHeadDim + d]);
        context[row * 2048u + head * kHeadDim + d] = sum * gate;
      }
      if (timing) timing->fa_kv_attention_cpu_us += ElapsedMicroseconds(kv_attention_started);
    }
  }
  if (bq57profile::mode) bq57profile::save(-1,"fa_norm_rope_kv_attention",static_cast<int>(weights.layer_index),static_cast<int>(position),bq57_fa);
  return ApplyLinear("fa.o", context.data(), m, kHidden, linears);
}

}  // namespace

void Q510CpuLocal(const BlockWeights& weights,const float* convolved,const float* a,const float* b,std::size_t m,std::vector<float>* state,std::vector<float>* core,FixedThreeWorkerExecutor* workers) {
 GdnHeadJob job{&weights,convolved,a,b,m,state,core,false,nullptr};
 workers->RunFour(&job,&ComputeGdnHeadLane,false);
}

FixedThreeWorkerExecutor::FixedThreeWorkerExecutor() {
  coordinator_stats_.lane = 0;
  coordinator_stats_.cpu = -1;
  coordinator_stats_.tid = static_cast<int>(syscall(SYS_gettid));
  for (int lane = 1; lane <= 3; ++lane) {
    workers_[static_cast<std::size_t>(lane - 1)].lane = lane;
    workers_[static_cast<std::size_t>(lane - 1)].stats.lane = lane;
  }
  try {
    for (Worker& worker : workers_) worker.thread = std::thread(&FixedThreeWorkerExecutor::WorkerMain, this, &worker);
    {
      std::unique_lock<std::mutex> lock(mutex_);
      ready_cv_.wait(lock, [&] { return ready_workers_ == 3; });
    }
    for (const Worker& worker : workers_) if (worker.init_error) std::rethrow_exception(worker.init_error);
    PinCurrentThreadToCpu(4, "BQ54 coordinator lane0");
    coordinator_stats_.cpu = sched_getcpu();
    coordinator_stats_.affinity = CurrentAffinity();
    if (coordinator_stats_.cpu != 4 || coordinator_stats_.affinity != std::vector<int>{4})
      throw std::runtime_error("BQ54 coordinator did not settle on CPU4");
  } catch (...) {
    Close();
    throw;
  }
}

FixedThreeWorkerExecutor::~FixedThreeWorkerExecutor() { Close(); }

void FixedThreeWorkerExecutor::WorkerMain(Worker* worker) {
  try {
    const std::string lane_owner = "BQ54 worker lane" + std::to_string(worker->lane);
    PinCurrentThreadToCpu(4 + worker->lane, lane_owner.c_str());
    worker->stats.cpu = sched_getcpu();
    worker->stats.tid = static_cast<int>(syscall(SYS_gettid));
    worker->stats.affinity = CurrentAffinity();
    if (worker->stats.cpu != 4 + worker->lane ||
        worker->stats.affinity != std::vector<int>{4 + worker->lane})
      throw std::runtime_error("BQ54 worker effective CPU does not match its fixed lane");
  } catch (...) {
    worker->init_error = std::current_exception();
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    ++ready_workers_;
  }
  ready_cv_.notify_one();
  if (worker->init_error) return;
  while (true) {
    void* opaque = nullptr;
    WorkFn fn = nullptr;
    bool qkv = false;
    bool linear = false;
    bool conv = false;
    bool head_shard = false;
    bool validate = false;
    int lane_count = 0;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      job_cv_.wait(lock, [&] { return stopping_ || worker->seen_generation < generation_; });
      if (stopping_) return;
      worker->seen_generation = generation_;
      opaque = job_opaque_;
      fn = job_fn_;
      qkv = job_is_qkv_;
      linear = job_is_linear_;
      conv = job_is_conv_;
      head_shard = job_is_head_shard_;
      validate = job_is_validate_;
      lane_count = job_lane_count_;
    }
    if (worker->lane < lane_count) {
      const bool sample_cpu = !bq58::hotpath_lean || bq58::task_cpu_time || bq57profile::mode >= 2;
      const std::uint64_t before = sample_cpu ? ThreadCpuTimeUs() : 0;
      try {
        fn(opaque, worker->lane);
        if (validate && worker->lane == 3) ++worker->stats.validate_jobs;
        else if (head_shard) ++worker->stats.head_shard_jobs;
        else if (conv) ++worker->stats.conv_jobs;
        else if (qkv) ++worker->stats.qkv_jobs;
        else if (linear) ++worker->stats.linear_jobs;
        else ++worker->stats.head_jobs;
      } catch (...) {
        if (validate && worker->lane == 3) ++worker->stats.validate_failed_jobs;
        else if (head_shard) ++worker->stats.head_shard_failed_jobs;
        if (conv) ++worker->stats.conv_failed_jobs;
        if (linear) ++worker->stats.linear_failed_jobs;
        worker->job_error = std::current_exception();
      }
      const std::uint64_t after = sample_cpu ? ThreadCpuTimeUs() : 0;
      if (sample_cpu && after >= before) worker->stats.cpu_time_us += after - before;
      std::lock_guard<std::mutex> lock(mutex_);
      ++completed_workers_;
      done_cv_.notify_one();
    }
  }
}

void FixedThreeWorkerExecutor::RunFour(void* opaque, WorkFn fn, bool qkv_job) {
  RunLanes(opaque, fn, 4, qkv_job, false);
}

void FixedThreeWorkerExecutor::RunThree(void* opaque, WorkFn fn, bool qkv_job) {
  RunLanes(opaque, fn, 3, qkv_job, false);
}

void FixedThreeWorkerExecutor::RunThreeLinear(void* opaque, WorkFn fn) {
  RunLanes(opaque, fn, 3, false, true);
}

void FixedThreeWorkerExecutor::RunFourConv(void* opaque, WorkFn fn) {
  RunLanes(opaque, fn, 4, false, false, true);
}

void FixedThreeWorkerExecutor::RunThreeHeadShard(void* opaque, WorkFn fn) {
  RunLanes(opaque, fn, 3, false, false, false, true);
}

void FixedThreeWorkerExecutor::RunFourHeadValidate(void* opaque, WorkFn fn) {
  RunLanes(opaque, fn, 4, false, false, false, true, true);
}

void FixedThreeWorkerExecutor::RunLanes(void* opaque, WorkFn fn, int lane_count,
                                        bool qkv_job, bool linear_job, bool conv_job, bool head_shard_job, bool validate_job) {
  if (fn == nullptr || opaque == nullptr || lane_count < 2 || lane_count > 4)
    throw std::invalid_argument("BQ54 fixed worker job has invalid callback, payload or lane count");
  std::unique_lock<std::mutex> lock(mutex_);
  if (closed_ || stopping_) throw std::runtime_error("BQ54 worker pool is closed");
  if (in_flight_) throw std::logic_error("BQ54 fixed worker pool accepts one in-flight job");
  in_flight_ = true;
  completed_workers_ = 0;
  job_opaque_ = opaque;
  job_fn_ = fn;
  job_is_qkv_ = qkv_job;
  job_is_linear_ = linear_job;
  job_is_conv_ = conv_job;
  job_is_head_shard_ = head_shard_job;
  job_is_validate_ = validate_job;
  job_lane_count_ = lane_count;
  for (Worker& worker : workers_) worker.job_error = nullptr;
  const std::uint64_t generation = ++generation_;
  job_cv_.notify_all();
  lock.unlock();

  std::exception_ptr coordinator_error;
  const bool sample_cpu = !bq58::hotpath_lean || bq58::task_cpu_time || bq57profile::mode >= 2;
  const std::uint64_t before = sample_cpu ? ThreadCpuTimeUs() : 0;
  try {
    fn(opaque, 0);
    if (head_shard_job) ++coordinator_stats_.head_shard_jobs;
    else if (conv_job) ++coordinator_stats_.conv_jobs;
    else if (qkv_job) ++coordinator_stats_.qkv_jobs;
    else if (linear_job) ++coordinator_stats_.linear_jobs;
    else ++coordinator_stats_.head_jobs;
  } catch (...) {
    if (head_shard_job) ++coordinator_stats_.head_shard_failed_jobs;
    if (conv_job) ++coordinator_stats_.conv_failed_jobs;
    if (linear_job) ++coordinator_stats_.linear_failed_jobs;
    coordinator_error = std::current_exception();
  }
  const std::uint64_t after = sample_cpu ? ThreadCpuTimeUs() : 0;
  if (sample_cpu && after >= before) coordinator_stats_.cpu_time_us += after - before;

  lock.lock();
  done_cv_.wait(lock, [&] { return completed_workers_ == lane_count - 1; });
  std::array<std::exception_ptr, 3> errors{};
  for (std::size_t i = 0; i < workers_.size(); ++i)
    if (workers_[i].lane < lane_count) errors[i] = workers_[i].job_error;
  job_opaque_ = nullptr;
  job_fn_ = nullptr;
  in_flight_ = false;
  done_cv_.notify_all();
  lock.unlock();

  // Every active lane has completed before any exception becomes visible to
  // the caller, so its request transaction can safely roll back as one unit.
  if (coordinator_error) std::rethrow_exception(coordinator_error);
  for (const auto& error : errors) if (error) std::rethrow_exception(error);
  (void)generation;
}

std::array<FixedThreeWorkerExecutor::LaneStats, 4> FixedThreeWorkerExecutor::Stats() const {
  std::lock_guard<std::mutex> lock(mutex_);
  std::array<LaneStats, 4> rows{};
  rows[0] = coordinator_stats_;
  for (std::size_t i = 0; i < workers_.size(); ++i) rows[i + 1] = workers_[i].stats;
  return rows;
}

bool FixedThreeWorkerExecutor::quiescent() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return !in_flight_ && job_opaque_ == nullptr && job_fn_ == nullptr;
}

void FixedThreeWorkerExecutor::Close() noexcept {
  std::unique_lock<std::mutex> lock(mutex_);
  if (closed_) return;
  done_cv_.wait(lock, [&] { return !in_flight_; });
  stopping_ = true;
  lock.unlock();
  job_cv_.notify_all();
  for (Worker& worker : workers_) if (worker.thread.joinable()) worker.thread.join();
  lock.lock();
  closed_ = true;
}


BlockWeights BlockWeights::LoadF32(const std::string& directory, std::size_t layer_index, LayerKind kind) {
  if ((kind == LayerKind::kGdn && (layer_index % 4u == 3u)) ||
      (kind == LayerKind::kFullAttention && (layer_index % 4u != 3u)) || layer_index >= 24u) {
    throw std::invalid_argument("Qwen block kind/layer identity mismatch");
  }
  BlockWeights w;
  w.layer_index = layer_index;
  w.kind = kind;
  const std::string prefix = "L" + std::to_string(layer_index);
  w.input_norm = ReadF32(directory + "/" + prefix + "_input_layernorm.weight.f32le.bin", kHidden);
  w.post_norm = ReadF32(directory + "/" + prefix + "_post_attention_layernorm.weight.f32le.bin", kHidden);
  w.dense.emplace("ffn.gate", ReadDense(directory, prefix + "_FFN_GATE", kHidden, kIntermediate));
  w.dense.emplace("ffn.up", ReadDense(directory, prefix + "_FFN_UP", kHidden, kIntermediate));
  w.dense.emplace("ffn.down", ReadDense(directory, prefix + "_FFN_DOWN", kIntermediate, kHidden));
  if (kind == LayerKind::kGdn) {
    w.dense.emplace("gdn.qkv", ReadDense(directory, prefix + "_GDN_QKV", kHidden, 6144));
    w.dense.emplace("gdn.z", ReadDense(directory, prefix + "_GDN_Z", kHidden, 2048));
    w.dense.emplace("gdn.a", ReadDense(directory, prefix + "_GDN_A", kHidden, 16));
    w.dense.emplace("gdn.b", ReadDense(directory, prefix + "_GDN_B", kHidden, 16));
    w.dense.emplace("gdn.out", ReadDense(directory, prefix + "_GDN_OUT", 2048, kHidden));
    w.conv_w_ck = ReadF32(directory + "/" + prefix + "_GDN_conv.weight.f32le.bin", 6144u * 4u);
    w.a_log = ReadF32(directory + "/" + prefix + "_GDN_A_log.f32le.bin", 16);
    w.dt_bias = ReadF32(directory + "/" + prefix + "_GDN_dt_bias.f32le.bin", 16);
    w.mixer_norm = ReadF32(directory + "/" + prefix + "_GDN_norm.weight.f32le.bin", 128);
  } else {
    w.dense.emplace("fa.qgate", ReadDense(directory, prefix + "_FA_QGATE", kHidden, 4096));
    w.dense.emplace("fa.k", ReadDense(directory, prefix + "_FA_K", kHidden, 512));
    w.dense.emplace("fa.v", ReadDense(directory, prefix + "_FA_V", kHidden, 512));
    w.dense.emplace("fa.o", ReadDense(directory, prefix + "_FA_O", 2048, kHidden));
    w.q_norm = ReadF32(directory + "/" + prefix + "_FA_q_norm.weight.f32le.bin", 256);
    w.k_norm = ReadF32(directory + "/" + prefix + "_FA_k_norm.weight.f32le.bin", 256);
  }
  return w;
}

BlockWeights BlockWeights::LoadMatmulGlue(const std::string& directory, std::size_t layer_index, LayerKind kind) {
  BlockWeights w;
  w.layer_index = layer_index;
  w.kind = kind;
  if ((kind == LayerKind::kGdn && (layer_index % 4u == 3u)) ||
      (kind == LayerKind::kFullAttention && (layer_index % 4u != 3u)) || layer_index >= 24u) {
    throw std::invalid_argument("Qwen MatMul glue kind/layer identity mismatch");
  }
  const std::string prefix = "L" + std::to_string(layer_index);
  w.input_norm = ReadF32(directory + "/" + prefix + "_input_layernorm.weight.f32le.bin", kHidden);
  w.post_norm = ReadF32(directory + "/" + prefix + "_post_attention_layernorm.weight.f32le.bin", kHidden);
  const auto shape_only = [&](const std::string& name, std::size_t k, std::size_t n) {
    DenseWeight value; value.k = k; value.n = n; w.dense.emplace(name, std::move(value));
  };
  shape_only("ffn.gate", kHidden, kIntermediate);
  shape_only("ffn.up", kHidden, kIntermediate);
  shape_only("ffn.down", kIntermediate, kHidden);
  if (kind == LayerKind::kGdn) {
    w.dense.emplace("gdn.a", ReadDense(directory, prefix + "_GDN_A", kHidden, 16));
    w.dense.emplace("gdn.b", ReadDense(directory, prefix + "_GDN_B", kHidden, 16));
    shape_only("gdn.qkv", kHidden, 6144);
    shape_only("gdn.z", kHidden, 2048);
    shape_only("gdn.out", 2048, kHidden);
    w.conv_w_ck = ReadF32(directory + "/" + prefix + "_GDN_conv.weight.f32le.bin", 6144u * 4u);
    w.a_log = ReadF32(directory + "/" + prefix + "_GDN_A_log.f32le.bin", 16);
    w.dt_bias = ReadF32(directory + "/" + prefix + "_GDN_dt_bias.f32le.bin", 16);
    w.mixer_norm = ReadF32(directory + "/" + prefix + "_GDN_norm.weight.f32le.bin", 128);
  } else {
    shape_only("fa.qgate", kHidden, 4096); shape_only("fa.k", kHidden, 512);
    shape_only("fa.v", kHidden, 512); shape_only("fa.o", 2048, kHidden);
    w.q_norm = ReadF32(directory + "/" + prefix + "_FA_q_norm.weight.f32le.bin", 256);
    w.k_norm = ReadF32(directory + "/" + prefix + "_FA_k_norm.weight.f32le.bin", 256);
  }
  return w;
}

CpuLinearExecutor::CpuLinearExecutor(const BlockWeights& weights, LinearLane lane,
                                     bool validate_fixed_weights_at_construction)
    : weights_(weights), lane_(lane), fixed_weights_validated_(validate_fixed_weights_at_construction) {
  if (lane == LinearLane::kRknnMatmulMix16) throw std::invalid_argument("CPU executor cannot use RKNN MatMul lane");
  if (fixed_weights_validated_) {
    for (const auto& entry : weights_.dense) {
      if (!Finite(entry.second.w_nk.data(), entry.second.w_nk.size()))
        throw std::domain_error("nonfinite immutable CPU Linear weight at Engine construction: " + entry.first);
    }
  }
}

void CpuLinearExecutor::Run(const std::string& name, const float* input, std::size_t m, float* output) {
  const auto timing_started = collect_observations_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (!input || !output || m == 0) throw std::invalid_argument("CPU Linear pointer/M contract");
  const DenseWeight& weight = DenseAt(weights_, name);
  const std::size_t input_count = m * weight.k;
  const bool source_cpu_projection = name == "gdn.a" || name == "gdn.b";
  const bool reuse_input = bq58::hotpath_lean && name == "gdn.b" && input == proof_input_ &&
      input_count == proof_count_ && m == proof_m_ && proof_position_ == proof_recorded_position_ &&
      proof_position_ != static_cast<std::size_t>(-1) && proof_generation_ == bq58::engine_generation;
  if (reuse_input && bq58::diagnostic_counters) ++bq58::cpu_input_cert_ok;
  if ((!reuse_input && !Finite(input, input_count)) ||
      (!fixed_weights_validated_ && !Finite(weight.w_nk.data(), weight.w_nk.size())))
    throw std::domain_error("nonfinite CPU Linear input/weight: " + name);
  const std::uintptr_t in_begin = reinterpret_cast<std::uintptr_t>(input);
  const std::uintptr_t out_begin = reinterpret_cast<std::uintptr_t>(output);
  const std::size_t output_count = m * weight.n;
  const bool disjoint_output = out_begin + output_count * sizeof(float) <= in_begin ||
      in_begin + input_count * sizeof(float) <= out_begin;
  if (bq58::hotpath_lean && name == "gdn.a" && disjoint_output && proof_position_ != static_cast<std::size_t>(-1)) {
    proof_input_ = input; proof_count_ = input_count; proof_m_ = m;
    proof_recorded_position_ = proof_position_; proof_generation_ = bq58::engine_generation;
  } else proof_input_ = nullptr;
  const bool mix16 = lane_ == LinearLane::kCpuMix16 && !source_cpu_projection;
  std::vector<float> a_round;
  std::vector<float> b_round;
  const float* a = input;
  const float* b = weight.w_nk.data();
  if (mix16) {
    a_round.assign(input, input + input_count);
    b_round = weight.w_nk;
    for (float& x : a_round) {
      if (std::fabs(x) > 65504.0f) throw std::range_error("CPU MIX16 A exceeds finite FP16 range: " + name);
      x = b3::half_to_float(b3::float_to_half(x));
    }
    for (float& x : b_round) {
      if (std::fabs(x) > 65504.0f) throw std::range_error("CPU MIX16 B exceeds finite FP16 range: " + name);
      x = b3::half_to_float(b3::float_to_half(x));
    }
    a = a_round.data();
    b = b_round.data();
  }
  for (std::size_t row = 0; row < m; ++row) {
    const float* x = a + row * weight.k;
    float* y = output + row * weight.n;
    for (std::size_t n = 0; n < weight.n; ++n) {
      const float* wn = b + n * weight.k;
      float accumulator = 0.0f;
      for (std::size_t k = 0; k < weight.k; ++k) accumulator += x[k] * wn[k];
      y[n] = accumulator;
    }
  }
  if (collect_observations_) {
    LinearObservation observation;
    observation.projection = name;
    observation.m = m;
    observation.k = weight.k;
    observation.n = weight.n;
    observation.consumed_weight_bytes = weight.k * weight.n * (mix16 ? 2u : 4u);
    observation.input_max_abs = MaxAbs(input, input_count);
    observation.output_max_abs = MaxAbs(output, m * weight.n);
    observation.all_finite = Finite(output, m * weight.n);
    observation.execution_place = source_cpu_projection ? "HOST_CPU_SMALL_PROJECTION_SRC32" :
        (mix16 ? "HOST_CPU_SRC32_ACCUM_WITH_RNE16_A_B" : "HOST_CPU_SRC32");
    observation.e2e_us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - timing_started).count();
    observations_.push_back(std::move(observation));
  }
}

#ifndef QWEN35_HOST_CPU_ONLY
RknnMatmulLinearExecutor::RknnMatmulLinearExecutor(
    const BlockWeights& weights,
    std::map<std::string, std::unique_ptr<b4::MatMulContext>> contexts,
    CpuLinearExecutor& cpu_small_projections, bool validate_input_before_pack,
    bool validate_output_after_copy)
    : weights_(weights), cpu_small_projections_(cpu_small_projections),
      validate_input_before_pack_(validate_input_before_pack),
      validate_output_after_copy_(validate_output_after_copy) {
  for (auto& item : contexts)
    contexts_.emplace(item.first, std::shared_ptr<b4::MatMulContext>(std::move(item.second)));
}

RknnMatmulLinearExecutor::RknnMatmulLinearExecutor(
    const BlockWeights& weights,
    std::map<std::string, std::shared_ptr<b4::MatMulContext>> contexts,
    CpuLinearExecutor& cpu_small_projections, bool validate_input_before_pack,
    bool validate_output_after_copy)
    : weights_(weights), contexts_(std::move(contexts)), cpu_small_projections_(cpu_small_projections),
      validate_input_before_pack_(validate_input_before_pack),
      validate_output_after_copy_(validate_output_after_copy) {}

void RknnMatmulLinearExecutor::set_collect_observations(bool enabled) {
  collect_observations_ = enabled;
  cpu_small_projections_.set_collect_observations(enabled);
}

void RknnMatmulLinearExecutor::set_ffn_fixture_capture(std::string root,
                                                       std::string prompt_case) {
  ffn_fixture_root_ = std::move(root);
  ffn_fixture_prompt_case_ = std::move(prompt_case);
  if (ffn_fixture_root_.empty() && !ffn_fixture_prompt_case_.empty())
    throw std::invalid_argument("FFN fixture prompt supplied without an output root");
  if (!ffn_fixture_prompt_case_.empty() && ffn_fixture_prompt_case_ != "A" &&
      ffn_fixture_prompt_case_ != "B")
    throw std::invalid_argument("FFN fixture prompt case must be A or B");
}

void RknnMatmulLinearExecutor::CaptureFfnFixture(
    const std::string& name, const float* input, std::size_t m, const float* output,
    const DenseWeight& spec, b4::MatMulContext& context) {
  if (ffn_fixture_root_.empty() ||
      (name != "ffn.gate" && name != "ffn.up" && name != "ffn.down")) return;
  const char* q56_all = std::getenv("BQ56_ALL_FFN_CAPTURE");
  if (q56_all && std::string(q56_all) == "1") {
    const std::size_t pos = active_position_;
    if (!((m == 25 && pos == 0) || (m == 1 && pos >= 25 && pos <= 39)))
      throw std::runtime_error("BQ56 fixture capture unsupported M/position");
    const std::string projection = name == "ffn.gate" ? "GATE" : name == "ffn.up" ? "UP" : "DOWN";
    const std::string id = "L" + std::to_string(weights_.layer_index) + "_FFN_" + projection;
    const std::string prompt = ffn_fixture_prompt_case_ == "A" ? "H04" : "Q48";
    const std::string phase = m == 25 ? "P25" : "D" + std::to_string(pos);
    const std::string key = id + "_" + prompt + "_" + phase;
    if (ffn_fixture_seen_[key]) throw std::logic_error("BQ56 duplicate fixture " + key);
    const std::size_t acount = m*spec.k, ccount = m*spec.n;
    if (!Finite(input, acount) || !Finite(output, ccount) || context.weight().spec.name != id ||
        context.weight().spec.has_bias || context.native_b_layout() ||
        context.last_a().size() < acount || context.last_pre_bias().size() < ccount)
      throw std::runtime_error("BQ56 fixture source/finite/owner contract failed " + key);
    const char* input_root = std::getenv("BQ56_INPUT_ROOT");
    if (!input_root || !*input_root) throw std::runtime_error("BQ56_INPUT_ROOT required");
    const std::string weight_path = std::string(input_root) + "/weights_fp16_bkn/" + id + ".B_KN.f16le.bin";
    const std::string prefix = ffn_fixture_root_ + "/" + key;
    const auto write_file = [](const std::string& path, const void* data, std::size_t bytes) {
      std::ofstream f(path.c_str(), std::ios::binary | std::ios::out | std::ios::trunc);
      if (!f) throw std::runtime_error("BQ56 fixture open failed: " + path);
      f.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
      f.flush(); if (!f) throw std::runtime_error("BQ56 fixture write failed: " + path);
    };
    const std::string a32 = prefix + ".A32.f32le.bin", a16 = prefix + ".A16.f16le.bin";
    const std::string pre = prefix + ".prebias.f32le.bin", final = prefix + ".C.f32le.bin";
    write_file(a32, input, acount*sizeof(float));
    write_file(a16, context.last_a().data(), acount*sizeof(std::uint16_t));
    write_file(pre, context.last_pre_bias().data(), ccount*sizeof(float));
    write_file(final, output, ccount*sizeof(float));
    const std::string manifest = "{\"schema\":\"BQ56_FFN_REFERENCE_V1\",\"key\":\"" + key +
        "\",\"projection_id\":\"" + id + "\",\"prompt\":\"" + prompt +
        "\",\"input_ids_sha256\":\"" + (prompt == "H04" ?
        "379462095a35132a1b9e90e867368e04bd614a85ce43279431989313e57abba3" :
        "100fc5c524f5056671becfdca7ebd53b10b0af74584c42cd5b426ead05d0182f") +
        "\",\"phase\":\"" + phase + "\",\"M\":" + std::to_string(m) +
        ",\"position\":" + std::to_string(pos) + ",\"K\":" + std::to_string(spec.k) +
        ",\"N\":" + std::to_string(spec.n) + ",\"B_KN_sha256\":\"" + ::qwen35_v04::sha256_file(weight_path) +
        "\",\"A32_sha256\":\"" + ::qwen35_v04::sha256_file(a32) +
        "\",\"A16_sha256\":\"" + ::qwen35_v04::sha256_file(a16) +
        "\",\"prebias_sha256\":\"" + ::qwen35_v04::sha256_file(pre) +
        "\",\"C_sha256\":\"" + ::qwen35_v04::sha256_file(final) + "\"}\n";
    write_file(prefix + ".fixture.json", manifest.data(), manifest.size());
    ffn_fixture_seen_[key] = true;
    return;
  }
  if (weights_.layer_index != 1) return;
  const std::size_t position = active_position_;
  const char* phase = nullptr;
  if (m == 25 && position == 0) phase = "P25";
  else if (m == 1 && position == 25) phase = "D25";
  else if (m == 1 && position == 39) phase = "D39";
  else return;
  const std::string projection = name == "ffn.gate" ? "GATE" :
      name == "ffn.up" ? "UP" : "DOWN";
  const std::string prompt = ffn_fixture_prompt_case_ == "A" ? "H04" : "Q48";
  const std::string key = "L1_FFN_" + projection + "_" + prompt + "_" + phase;
  if (ffn_fixture_seen_[key])
    throw std::logic_error("FFN fixture capture attempted twice: " + key);
  const std::size_t input_count = m * spec.k;
  const std::size_t output_count = m * spec.n;
  const std::size_t active_a_bytes = input_count * sizeof(std::uint16_t);
  if (context.last_a().size() * sizeof(std::uint16_t) < active_a_bytes ||
      !Finite(input, input_count) || !Finite(output, output_count))
    throw std::runtime_error("FFN fixture active input/output is incomplete or nonfinite: " + key);
  const std::string prefix = ffn_fixture_root_ + "/" + key;
  const std::string a32_path = prefix + ".A32.f32le.bin";
  const std::string a16_path = prefix + ".A16_consumed.f16le.bin";
  const std::string c_path = prefix + ".C.f32le.bin";
  const std::string weight_key = "L1_FFN_" + projection;
  std::string b_path;
  std::string b_sha;
  const auto existing_weight = ffn_weight_fixture_paths_.find(weight_key);
  if (existing_weight == ffn_weight_fixture_paths_.end()) {
    b_path = ffn_fixture_root_ + "/" + weight_key + ".B_KN.f16le.bin";
    const std::vector<std::uint16_t>& b = context.weight().b_kn;
    const std::size_t expected_b = context.weight().spec.k * context.weight().spec.n;
    if (b.size() != expected_b)
      throw std::runtime_error("FFN fixture source B size mismatch: " + key);
    std::ofstream weight_out(b_path.c_str(), std::ios::binary | std::ios::out | std::ios::trunc);
    if (!weight_out) throw std::runtime_error("cannot create FFN fixture B: " + b_path);
    weight_out.write(reinterpret_cast<const char*>(b.data()),
                     static_cast<std::streamsize>(b.size() * sizeof(std::uint16_t)));
    weight_out.flush();
    if (!weight_out) throw std::runtime_error("incomplete FFN fixture B write: " + b_path);
    b_sha = ::qwen35_v04::sha256_file(b_path);
    ffn_weight_fixture_paths_[weight_key] = b_path;
    ffn_weight_fixture_shas_[weight_key] = b_sha;
  } else {
    b_path = existing_weight->second;
    b_sha = ffn_weight_fixture_shas_.at(weight_key);
  }
  const auto write_exact = [](const std::string& path, const void* data, std::size_t bytes) {
    std::ofstream out(path.c_str(), std::ios::binary | std::ios::out | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot create FFN fixture: " + path);
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    out.flush();
    if (!out) throw std::runtime_error("incomplete FFN fixture write: " + path);
  };
  write_exact(a32_path, input, input_count * sizeof(float));
  write_exact(a16_path, context.last_a().data(), active_a_bytes);
  write_exact(c_path, output, output_count * sizeof(float));
  const auto attr_json = [](const rknn_matmul_tensor_attr& attr) {
    std::ostringstream row;
    row << "{\"n_dims\":" << attr.n_dims << ",\"dims\":["
        << attr.dims[0] << ',' << attr.dims[1] << ',' << attr.dims[2] << ',' << attr.dims[3]
        << "],\"type\":" << static_cast<int>(attr.type) << ",\"size\":" << attr.size << '}';
    return row.str();
  };
  const rknn_matmul_io_attr& attrs = context.io_attrs().front();
  const std::string manifest = "{\"schema\":\"BQ55_FFN_FIXTURE_V01\",\"key\":\"" + key +
      "\",\"projection_id\":\"" + context.weight().spec.name + "\",\"layer\":1,\"M\":" +
      std::to_string(m) + ",\"K\":" + std::to_string(spec.k) + ",\"N\":" +
      std::to_string(spec.n) + ",\"phase\":\"" + phase + "\",\"position\":" +
      std::to_string(position) + ",\"prompt_case\":\"" + prompt + "\",\"core_mask\":" +
      std::to_string(context.core_mask()) + ",\"native_B\":" +
      (context.native_b_layout() ? "true" : "false") + ",\"iommu_domain\":" +
      std::to_string(context.iommu_domain_id()) + ",\"capacity_M\":" +
      std::to_string(context.storage_m_capacity()) + ",\"source_B_layout\":\"KN\",\"B_KN_path\":\"" +
      b_path + "\",\"B_KN_bytes\":" + std::to_string(context.weight().b_kn.size() * sizeof(std::uint16_t)) +
      ",\"B_KN_sha256\":\"" + b_sha + "\",\"A32_path\":\"" + a32_path +
      "\",\"A32_sha256\":\"" + ::qwen35_v04::sha256_file(a32_path) + "\",\"A16_consumed_path\":\"" +
      a16_path + "\",\"A16_consumed_sha256\":\"" + ::qwen35_v04::sha256_file(a16_path) +
      "\",\"C_path\":\"" + c_path + "\",\"C_sha256\":\"" + ::qwen35_v04::sha256_file(c_path) +
      "\",\"active_A16_bytes\":" + std::to_string(active_a_bytes) +
      ",\"A_attr\":" + attr_json(attrs.A) + ",\"B_attr\":" + attr_json(attrs.B) +
      ",\"C_attr\":" + attr_json(attrs.C) +
      ",\"candidate_N_boundaries\":[0,1184,2368,3584],\"candidate_K_boundaries\":[0,352,704,1024]}\n";
  write_exact(prefix + ".fixture.json", manifest.data(), manifest.size());
  ffn_fixture_seen_[key] = true;
}

void RknnMatmulLinearExecutor::Run(const std::string& name, const float* input,
                                   std::size_t m, float* output) {
  if (q10_device_m > 1u && m < q10_device_m && name != "gdn.a" && name != "gdn.b") {
    const auto derived=derived_shapes_.find(name);
    const DenseWeight& spec=derived==derived_shapes_.end()?DenseAt(weights_,name):derived->second;
    float fill=0.0f;
    if (const char* raw=std::getenv("Q10_PAD_FILL_VALUE")) {
      char* end=nullptr; fill=std::strtof(raw,&end);
      if (end==raw || *end!='\0' || !std::isfinite(fill)) throw std::invalid_argument("Q10 pad fill invalid");
    }
    std::vector<float> padded(q10_device_m*spec.k,fill), device_output(q10_device_m*spec.n);
    std::copy_n(input,m*spec.k,padded.data());
    Run(name,padded.data(),q10_device_m,device_output.data());
    std::copy_n(device_output.data(),m*spec.n,output);
    return;
  }
  bq57profile::Scope profile(name.c_str(),static_cast<int>(weights_.layer_index),static_cast<int>(active_position_));
  if (name == "gdn.a" || name == "gdn.b") {
    const std::size_t before = collect_observations_ ? cpu_small_projections_.observations().size() : 0;
    cpu_small_projections_.Run(name, input, m, output);
    if (!collect_observations_) return;
    const auto& rows = cpu_small_projections_.observations();
    if (rows.size() > before) observations_.push_back(rows.back());
    observations_.back().execution_place = "HOST_CPU_SMALL_PROJECTION";
    return;
  }
  const auto prepared = prepared_linears_.find(name);
  if (prepared != prepared_linears_.end()) {
    if (!prepared->second) throw std::logic_error("null prepared Linear object: " + name);
    const auto derived=derived_shapes_.find(name);
    const DenseWeight& spec = derived==derived_shapes_.end()?DenseAt(weights_, name):derived->second;
    if (prepared->second->k() != static_cast<int>(spec.k) ||
        prepared->second->n() != static_cast<int>(spec.n))
      throw std::logic_error("prepared Linear shape no longer matches ModelSpec: " + name);
    if (validate_input_before_pack_ && !Finite(input, m * spec.k))
      throw std::domain_error("nonfinite prepared Linear A: " + name);
    const bool inject_child_failure = child_fault_armed_ && name == child_fault_projection_ &&
        active_position_ == child_fault_position_;
    try {
      const bool inject_after_reduce = inject_child_failure && child_fault_lane_ == 3;
      prepared->second->Run(input, m, output, worker_pool_, inject_child_failure && !inject_after_reduce, child_fault_lane_);
      if (inject_after_reduce) {
        if (!std::getenv("BQ56_K_FAULT_SITE") || prepared->second->last_algorithm() != LinearAlgorithm::kSplitK)
          throw std::logic_error("Q56 after-reduction injection is restricted to Split-K fault mode");
        throw std::runtime_error("BQ55_PREPARED_LINEAR_CHILD_FAULT Q56_AFTER_ALL_PARTIALS_AND_REDUCTION");
      }
    } catch (...) {
      if (inject_child_failure) {
        child_fault_armed_ = false;
        child_failure_fired_ = true;
      }
      throw;
    }
    if (inject_child_failure) {
      child_fault_armed_ = false;
      child_failure_fired_ = true;
      throw std::runtime_error("BQ55 prepared Linear one-shot fault did not interrupt the selected child");
    }
    if (validate_output_after_copy_ && !(bq58::hotpath_lean && prepared->second->valid_finite_output(output, m * spec.n, m)) &&
        !Finite(output, m * spec.n))
      throw std::domain_error("nonfinite prepared Linear C: " + name);
    if (prepared_linear_audit_hook_ != nullptr)
      prepared_linear_audit_hook_(prepared_linear_audit_opaque_, name, input, m,
                                  output, *prepared->second);
    ++q510_nodes_;q510_runs_+=prepared->second->last_child_run_rcs().size();
    const auto capture_context = contexts_.find(name);
    if (capture_context != contexts_.end() && capture_context->second)
      CaptureFfnFixture(name, input, m, output, spec, *capture_context->second);
    if (!collect_observations_) return;
    LinearObservation observation;
    observation.projection = name;
    observation.m = m;
    observation.k = spec.k;
    observation.n = spec.n;
    observation.consumed_weight_bytes = spec.k * spec.n * 2u;
    observation.input_max_abs = MaxAbs(input, m * spec.k);
    observation.output_max_abs = MaxAbs(output, m * spec.n);
    observation.all_finite = true;
    observation.execution_place = std::string("RKNN_MATMUL_PREPARED_") +
        LinearAlgorithmName(prepared->second->last_algorithm());
    const b4::LinearTiming& timing = prepared->second->last_timing();
    observation.pack_us = timing.pack_us;
    observation.host_to_buffer_us = timing.host_to_buffer_us;
    observation.to_device_us = timing.to_device_us;
    observation.c_to_device_us = timing.c_to_device_us;
    observation.run_api_us = timing.run_us;
    observation.from_device_us = timing.from_device_us;
    observation.buffer_to_host_us = timing.buffer_to_host_us;
    observation.guard_us = timing.guard_us;
    observation.e2e_us = timing.e2e_us;
    observations_.push_back(std::move(observation));
    return;
  }
  const auto found = contexts_.find(name);
  if (found == contexts_.end() || !found->second) throw std::invalid_argument("missing RKNN MatMul context: " + name);
  const DenseWeight& spec = DenseAt(weights_, name);
  if (validate_input_before_pack_ && !Finite(input, m * spec.k))
    throw std::domain_error("nonfinite RKNN MatMul A: " + name);
  found->second->set_m(static_cast<int>(m));
  const std::size_t output_count = m * spec.n;
  const b4::LinearTiming timing = found->second->linear(input, output, output_count, true);
  if (validate_output_after_copy_ && !Finite(output, output_count))
    throw std::domain_error("nonfinite RKNN MatMul C: " + name);
  CaptureFfnFixture(name, input, m, output, spec, *found->second);
  if (!collect_observations_) return;
  LinearObservation observation;
  observation.projection = name;
  observation.m = m;
  observation.k = spec.k;
  observation.n = spec.n;
  observation.consumed_weight_bytes = spec.k * spec.n * 2u;
  observation.input_max_abs = MaxAbs(input, m * spec.k);
  observation.output_max_abs = MaxAbs(output, output_count);
  observation.all_finite = true;
  observation.execution_place = "RKNN_MATMUL_API_MIX16";
  observation.pack_us = timing.pack_us;
  observation.host_to_buffer_us = timing.host_to_buffer_us;
  observation.to_device_us = timing.to_device_us;
  observation.c_to_device_us = timing.c_to_device_us;
  observation.run_api_us = timing.run_us;
  observation.from_device_us = timing.from_device_us;
  observation.buffer_to_host_us = timing.buffer_to_host_us;
  observation.guard_us = timing.guard_us;
  observation.e2e_us = timing.e2e_us;
  observations_.push_back(std::move(observation));
}

bool RknnMatmulLinearExecutor::has_finite_proof(const std::string& name, const float* output, std::size_t count, std::size_t m) const {
  if (!bq58::hotpath_lean || prepared_linear_audit_hook_ || !ffn_fixture_root_.empty()) return false;
  const auto it = prepared_linears_.find(name);
  const bool valid = it != prepared_linears_.end() && it->second && it->second->valid_finite_output(output, count, m);
  if (valid && bq58::diagnostic_counters) ++bq58::finite_cert_ok;
  return valid;
}

void RknnMatmulLinearExecutor::BindDerivedLinear(const std::string& name,std::shared_ptr<PreparedLinear> prepared,int k,int n) {
  if(!prepared || prepared->k()!=k || prepared->n()!=n || k<=0 || n<=0 ||
     (name!="ffn.gu" && name!="gdn.qkvz" && name!="gdn.z" && name!="gdn.out"))
    throw std::invalid_argument("Q510 derived binding contract");
  if(prepared_linears_.count(name) || derived_shapes_.count(name))throw std::logic_error("Q510 derived duplicate binding");
  DenseWeight shape;shape.k=k;shape.n=n;derived_shapes_.emplace(name,std::move(shape));prepared_linears_.emplace(name,std::move(prepared));
}

void RknnMatmulLinearExecutor::BindPreparedLinear(
    const std::string& name, std::shared_ptr<PreparedLinear> prepared) {
  if (name.empty() || !prepared) throw std::invalid_argument("prepared Linear binding is incomplete");
  const auto context = contexts_.find(name);
  if (context == contexts_.end() || !context->second) {
    const char* flag = std::getenv("BQ56_FFN_REPLACE_PARENTS");
    const std::string prefix = "L" + std::to_string(weights_.layer_index) + "_FFN_";
    const std::string expected = prefix + (name == "ffn.gate" ? "GATE" :
        name == "ffn.up" ? "UP" : name == "ffn.down" ? "DOWN" : "INVALID");
    if (flag == nullptr || std::string(flag) != "1" || prepared->identity() != expected)
      throw std::invalid_argument("prepared Linear has no qualified replacement owner: " + name);
  }
  const DenseWeight& spec = DenseAt(weights_, name);
  if (prepared->k() != static_cast<int>(spec.k) || prepared->n() != static_cast<int>(spec.n))
    throw std::invalid_argument("prepared Linear contract disagrees with active layer weights: " + name);
  if (!prepared_linears_.emplace(name, std::move(prepared)).second)
    throw std::logic_error("prepared Linear route was bound twice: " + name);
}

void RknnMatmulLinearExecutor::InvalidateOutput(const std::string& name) {
 const auto it=prepared_linears_.find(name);if(it==prepared_linears_.end())throw std::logic_error("Q510 invalidation owner missing");it->second->InvalidateOutput();
}

void RknnMatmulLinearExecutor::arm_child_failure_once(std::string projection,
                                                       std::size_t position, int lane) {
  if (projection.empty() || (lane < 0 || lane > 3) || (lane == 3 && !std::getenv("BQ56_K_FAULT_SITE")))
    throw std::invalid_argument("prepared Linear child fault contract is invalid");
  child_fault_projection_ = std::move(projection);
  child_fault_position_ = position;
  child_fault_lane_ = lane;
  child_fault_armed_ = true;
  child_failure_fired_ = false;
}
#endif  // QWEN35_HOST_CPU_ONLY

Qwen35Block::Qwen35Block(BlockWeights weights) : weights_(std::move(weights)) {
  if (bq58::pack_block_workspace) {
    normalized_workspace_.resize(25u*kHidden);after_mixer_workspace_.resize(25u*kHidden);
    std::fill(normalized_workspace_.begin(), normalized_workspace_.end(), 0.0f);
    std::fill(after_mixer_workspace_.begin(), after_mixer_workspace_.end(), 0.0f);
  }
  ValidateVector(weights_.input_norm, kHidden, "input_layernorm");
  ValidateVector(weights_.post_norm, kHidden, "post_attention_layernorm");
  DenseAt(weights_, "ffn.gate"); DenseAt(weights_, "ffn.up"); DenseAt(weights_, "ffn.down");
  if (weights_.kind == LayerKind::kGdn) {
    DenseAt(weights_, "gdn.qkv"); DenseAt(weights_, "gdn.z"); DenseAt(weights_, "gdn.a");
    DenseAt(weights_, "gdn.b"); DenseAt(weights_, "gdn.out");
    ValidateVector(weights_.conv_w_ck, 6144u * 4u, "GDN conv weight");
    ValidateVector(weights_.a_log, 16, "GDN A_log");
    ValidateVector(weights_.dt_bias, 16, "GDN dt_bias");
    ValidateVector(weights_.mixer_norm, 128, "GDN gated norm");
  } else {
    DenseAt(weights_, "fa.qgate"); DenseAt(weights_, "fa.k"); DenseAt(weights_, "fa.v"); DenseAt(weights_, "fa.o");
    ValidateVector(weights_.q_norm, 256, "FA q_norm");
    ValidateVector(weights_.k_norm, 256, "FA k_norm");
  }
}

BlockResult Qwen35Block::Run(const float* hidden, std::size_t m, std::size_t absolute_position,
                             LinearExecutor& linears,
                             runtime::qwen35_v04::RequestState::Transaction& transaction,
                             bool inject_failure_after_mixer_state,
                             bool collect_component_timing,
                             GdnExecutionContext* gdn_execution,
                             const Bq58BlockOutputProof* input_proof,
                             bq5113::FfnGraphSession* ffn_prefill_graph,
                             const q712::Rope* vision_rope) const {
  const bool vision_step = vision_rope != nullptr;
  if (bq58::hotpath_lean) ++output_epoch_;
  const bool proved = bq58::hotpath_lean && input_proof && input_proof->owner_ && input_proof->transaction_ == &transaction &&
      input_proof->data_ == hidden && input_proof->count_ == m * kHidden && input_proof->m_ == m &&
      input_proof->position_ == absolute_position && input_proof->generation_ == bq58::engine_generation &&
      input_proof->producer_layer_ + 1 == weights_.layer_index && input_proof->epoch_ != 0 &&
      input_proof->epoch_ == input_proof->owner_->output_epoch_;
  if (proved && bq58::diagnostic_counters) ++bq58::block_cert_ok;
  if (!hidden || m == 0 || m > 256 || (!proved && !Finite(hidden, m * kHidden)))
    throw std::invalid_argument("Qwen Block input must be finite [M,1024]");
  if (absolute_position != transaction.expected_position() || m != transaction.pending_tokens())
    throw std::invalid_argument("Block position/M does not match state transaction");
  if (bq510::Ffn5113Selected()) (void)bq510::FfnDirect(m, absolute_position, vision_step);
  const std::size_t layer_index = weights_.layer_index;
  const std::size_t observations_before = linears.observations().size();
  auto& state = transaction.Layer(layer_index);
  const auto expected_type = weights_.kind == LayerKind::kGdn ? models::qwen35::LayerType::kGdn : models::qwen35::LayerType::kFullAttention;
  if (state.layer_index != layer_index || state.layer_type != expected_type || state.valid_tokens != absolute_position)
    throw std::invalid_argument("Block layer identity/state position mismatch");

  bq57profile::Scope block_profile("block",static_cast<int>(layer_index),static_cast<int>(absolute_position));
  if (bq58::pack_block_workspace && m != 1 && m != 25 && (q10_device_m < m || q10_device_m > 25))
    throw std::invalid_argument("BQ58 block workspace only supports P25/D1");
  std::vector<float> local_normalized;
  if (!bq58::pack_block_workspace) local_normalized.resize(m*kHidden);
  std::vector<float>& normalized = bq58::pack_block_workspace ? normalized_workspace_ : local_normalized;
  if (bq58::pack_block_workspace && normalized.capacity() < m*kHidden)
    throw std::invalid_argument("BQ58 normalized workspace capacity exceeded");
  normalized.resize(m*kHidden);
  { bq57profile::Scope scope("input_norm",static_cast<int>(layer_index),static_cast<int>(absolute_position));
    OrdinaryRms(hidden, weights_.input_norm, m, kHidden, weights_.norm_epsilon, normalized.data()); }
  BlockResult::ComponentTiming component_timing;
  BlockResult::ComponentTiming* timing = collect_component_timing ? &component_timing : nullptr;
  std::vector<float> mixer;
  { bq57profile::Scope scope("mixer",static_cast<int>(layer_index),static_cast<int>(absolute_position));
  if (weights_.kind == LayerKind::kGdn) {
    mixer = RunGdnMixer(weights_, normalized.data(), m, absolute_position, linears, &state, timing,
                        gdn_execution, transaction.owns_private_state(), vision_step);
  } else {
    mixer = RunFaMixer(weights_, normalized.data(), m, absolute_position, linears, &state, timing, vision_rope);
  } }
  if (inject_failure_after_mixer_state) throw std::runtime_error("BQ3_INJECTED_AFTER_MIXER_STATE_STAGE");

  std::vector<float> local_after_mixer;
  if (!bq58::pack_block_workspace) local_after_mixer.resize(m*kHidden);
  std::vector<float>& after_mixer = bq58::pack_block_workspace ? after_mixer_workspace_ : local_after_mixer;
  if (bq58::pack_block_workspace && after_mixer.capacity() < m*kHidden)
    throw std::invalid_argument("BQ58 after-mixer workspace capacity exceeded");
  after_mixer.resize(m*kHidden);
  for (std::size_t i = 0; i < after_mixer.size(); ++i) after_mixer[i] = hidden[i] + mixer[i];
  if (bq58::block_workspace_audit && bq58::conv_audit_phase=="QUALITY" &&
      (bq58::conv_audit_case=="H04" || bq58::conv_audit_case=="Q48") &&
      ((m==25 && absolute_position==0) || (m==1 && (absolute_position==25 || absolute_position==39)))) {
    std::vector<float> reused_norm(m*kHidden), reused_after(m*kHidden);
    const auto save_failure = [&](const std::vector<float>& test_norm,const std::vector<float>& test_after) {
      const std::string prefix=bq58::block_workspace_audit_path+".failure_"+bq58::conv_audit_case+"_L"+
          std::to_string(layer_index)+"_P"+std::to_string(absolute_position);
      const auto save=[&](const std::string& suffix,const float* data,std::size_t count) {
        std::ofstream file((prefix+suffix).c_str(),std::ios::binary|std::ios::trunc);
        if (!file || !file.write(reinterpret_cast<const char*>(data),count*sizeof(float)))
          throw std::runtime_error("BQ58 workspace failure capture failed");
      };
      save(".hidden",hidden,m*kHidden);save(".mixer",mixer.data(),mixer.size());
      save(".norm_weight",weights_.input_norm.data(),weights_.input_norm.size());
      save(".reference_norm",normalized.data(),normalized.size());save(".reference_after",after_mixer.data(),after_mixer.size());
      save(".actual_norm",test_norm.data(),test_norm.size());save(".actual_after",test_after.data(),test_after.size());
    };
    std::array<double,10> ref_us{},candidate_us{};
    for(int iteration=0;iteration<12;++iteration) {
      for(int order=0;order<2;++order) {
        const bool candidate=(order==0)==(iteration%2==1);const auto start=ComponentClock::now();double verify_us=0;
        if(candidate) {
          OrdinaryRms(hidden,weights_.input_norm,m,kHidden,weights_.norm_epsilon,reused_norm.data());
          for(std::size_t i=0;i<reused_after.size();++i)reused_after[i]=hidden[i]+mixer[i];
        } else {
          std::vector<float> ref_norm(m*kHidden),ref_after(m*kHidden);
          OrdinaryRms(hidden,weights_.input_norm,m,kHidden,weights_.norm_epsilon,ref_norm.data());
          for(std::size_t i=0;i<ref_after.size();++i)ref_after[i]=hidden[i]+mixer[i];
          const auto verify_start=ComponentClock::now();
          const bool exact=std::memcmp(ref_norm.data(),normalized.data(),normalized.size()*sizeof(float))==0 &&
              std::memcmp(ref_after.data(),after_mixer.data(),after_mixer.size()*sizeof(float))==0;
          verify_us=ElapsedMicroseconds(verify_start);
          if (!exact) { save_failure(ref_norm,ref_after);throw std::runtime_error("BQ58 workspace REF local mismatch"); }
        }
        const double elapsed=std::max(0.0,ElapsedMicroseconds(start)-verify_us);
        if(iteration>=2)(candidate?candidate_us:ref_us)[static_cast<std::size_t>(iteration-2)]=elapsed;
      }
      if (std::memcmp(reused_norm.data(),normalized.data(),normalized.size()*sizeof(float)) ||
          std::memcmp(reused_after.data(),after_mixer.data(),after_mixer.size()*sizeof(float))) {
        save_failure(reused_norm,reused_after);
        throw std::runtime_error("BQ58 workspace candidate local mismatch");
      }
    }
    std::ofstream audit(bq58::block_workspace_audit_path.c_str(),std::ios::app);
    if(!audit) throw std::runtime_error("BQ58 workspace local evidence open failed");
    audit << "{\"case\":\"" << bq58::conv_audit_case << "\",\"layer\":" << layer_index
          << ",\"position\":" << absolute_position << ",\"m\":" << m << ",\"exact\":true,\"warmups\":2,\"pairs\":[";
    for(std::size_t i=0;i<10;++i)audit << (i?",":"") << "{\"ref_us\":" << ref_us[i] << ",\"candidate_us\":" << candidate_us[i] << '}';
    audit << "]}\n";if(!audit)throw std::runtime_error("BQ58 workspace local evidence write failed");
  }
  BlockResult result;
  { bq57profile::Scope scope("ffn",static_cast<int>(layer_index),static_cast<int>(absolute_position));
    if (ffn_prefill_graph && bq510::Ffn5113Selected() && bq510::FfnPrefill5113() == 2 && ((m == 25 && (absolute_position == 0 || vision_step)) || (q10_device_m > 1 && m < 25 && m <= q10_device_m))) {
      const auto capture = bq511::FfnCell(layer_index, absolute_position, m);
      bq510::Save(capture, "input", after_mixer.data(), m * kHidden);
      if (m == 25) ffn_prefill_graph->Run(after_mixer.data(), m * kHidden, &result.output);
      else {
        float fill=0.0f;
        if (const char* raw=std::getenv("Q10_PAD_FILL_VALUE")) { char* end=nullptr; fill=std::strtof(raw,&end); if(end==raw || *end!='\0' || !std::isfinite(fill)) throw std::invalid_argument("Q10 pad fill invalid"); }
        const std::size_t graph_m=q10_ffn_m ? q10_ffn_m : 25u;
        if(graph_m<m) throw std::invalid_argument("Q10 FFN device width smaller than logical rows");
        std::vector<float> padded(graph_m*kHidden,fill), full;
        std::copy_n(after_mixer.data(),m*kHidden,padded.data());
        ffn_prefill_graph->Run(padded.data(),padded.size(),&full);
        result.output.assign(full.begin(),full.begin()+m*kHidden);
      }
      bq510::Save(capture, "output", result.output.data(), result.output.size());
    } else
      ApplyFfn(weights_, after_mixer.data(), m, linears, &result.output, absolute_position, vision_step); }
  result.m = m;
  result.hidden = kHidden;
  result.component_timing = component_timing;
  result.finite = Finite(result.output.data(), result.output.size());
  const auto& all = linears.observations();
  if (all.size() >= observations_before) result.linears.assign(all.begin() + static_cast<std::ptrdiff_t>(observations_before), all.end());
  if (!result.finite) throw std::domain_error("nonfinite Qwen Block output");
  if (bq58::hotpath_lean) {
    result.output_proof.owner_ = this; result.output_proof.transaction_ = &transaction;
    result.output_proof.data_ = result.output.data(); result.output_proof.count_ = result.output.size();
    result.output_proof.m_ = m; result.output_proof.position_ = absolute_position; result.output_proof.producer_layer_ = layer_index;
    result.output_proof.generation_ = bq58::engine_generation; result.output_proof.epoch_ = output_epoch_;
  }
  return result;
}

}  // namespace qwen35_v04
}  // namespace models
