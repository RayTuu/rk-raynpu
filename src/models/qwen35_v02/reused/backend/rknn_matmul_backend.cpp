#include "rknn_matmul_backend.h"
#include "../../../qwen35_v04/bq58_options.h"
#include "../../../qwen35_v04/bq58_pack.h"
#include "matmul_capture.h"
#include "guard_batched_full_range.h"
#include "fp16.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace b4 {
namespace {
using Clock = std::chrono::steady_clock;
constexpr unsigned char kCanary = 0xa5;
double us(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::micro>(b - a).count();
}
bool ComponentTimingEnabledFromEnvironment() {
  const char* value = std::getenv("BQ412_COMPONENT_TIMING");
  return value == nullptr || value[0] != '0';
}

void set_attr(rknn_matmul_tensor_attr& a, const char* name, int d0, int d1,
              rknn_tensor_type type, int bytes_per_element) {
  std::strncpy(a.name, name, RKNN_MAX_NAME_LEN - 1);
  a.n_dims = 2;
  a.dims[0] = static_cast<uint32_t>(d0);
  a.dims[1] = static_cast<uint32_t>(d1);
  a.size = static_cast<uint32_t>(static_cast<size_t>(d0) * d1 * bytes_per_element);
  a.type = type;
}
void check_attr(const rknn_matmul_tensor_attr& a, int d0, int d1,
                rknn_tensor_type type, size_t bytes, const std::string& name) {
  if (a.n_dims != 2 || a.dims[0] != static_cast<uint32_t>(d0) ||
      a.dims[1] != static_cast<uint32_t>(d1) || a.size != bytes || a.type != type)
    throw std::runtime_error("Runtime IO attr mismatch " + name);
}
int checked_storage_m_capacity(int value) {
  if (value <= 0 || value > kMaxM)
    throw std::invalid_argument("invalid MatMul storage M capacity");
  return value;
}
}

const char* c_memory_mode_name(CMemoryMode mode) {
  switch (mode) {
    case CMemoryMode::kLegacy: return "LEGACY";
    case CMemoryMode::kSync: return "C_SYNC";
    case CMemoryMode::kNonCacheable: return "C_NC";
  }
  return "INVALID";
}

void MatMulContext::require_success(const char* step, int code) const {
  if (code != RKNN_SUCC)
    throw std::runtime_error(weight_.spec.name + " " + step + " ret=" + std::to_string(code));
}

void MatMulContext::fill_canary(rknn_tensor_mem* memory, size_t used) {
  if (!memory || !memory->virt_addr || memory->size < used)
    throw std::runtime_error(weight_.spec.name + " memory capacity");
  std::memset(static_cast<unsigned char*>(memory->virt_addr) + used, kCanary, memory->size - used);
}

bool MatMulContext::check_canary(const rknn_tensor_mem* memory, size_t used) const {
  if (!memory || !memory->virt_addr || memory->size < used) return false;
  if (batched_guard_enabled_) {
    return b_g5_1::check_canary_full_range(
        static_cast<const unsigned char*>(memory->virt_addr), used, memory->size, kCanary);
  }
  const auto* ptr = static_cast<const unsigned char*>(memory->virt_addr);
  for (size_t i = used; i < memory->size; ++i) if (ptr[i] != kCanary) return false;
  return true;
}

void MatMulContext::validate_attrs() const {
  for (size_t i = 0; i < supported_m_.size(); ++i) {
    const int m = supported_m_[i];
    const auto& attr = attrs_[i];
    check_attr(attr.A, m, weight_.spec.k, RKNN_TENSOR_FLOAT16,
               static_cast<size_t>(m) * weight_.spec.k * 2, weight_.spec.name + ".A");
    if (!native_b_layout_) {
      check_attr(attr.B, weight_.spec.k, weight_.spec.n, RKNN_TENSOR_FLOAT16,
                 static_cast<size_t>(weight_.spec.k) * weight_.spec.n * 2, weight_.spec.name + ".B");
    } else if (attr.B.type != RKNN_TENSOR_FLOAT16 || attr.B.size != b_consumed_bytes_ ||
               attr.B.n_dims != 4 ||
               attr.B.dims[0] != static_cast<uint32_t>(weight_.spec.n / 16) ||
               attr.B.dims[1] != static_cast<uint32_t>(weight_.spec.k / 32) ||
               attr.B.dims[2] != 16u || attr.B.dims[3] != 32u) {
      throw std::runtime_error("Runtime queried native B dimensions/size/type mismatch " + weight_.spec.name);
    }
    check_attr(attr.C, m, weight_.spec.n, RKNN_TENSOR_FLOAT32,
               static_cast<size_t>(m) * weight_.spec.n * 4, weight_.spec.name + ".C");
  }
}

MatMulContext::MatMulContext(LinearWeight weight, int core_mask)
    : MatMulContext(std::move(weight), core_mask, std::vector<int>(kMs.begin(), kMs.end())) {}

MatMulContext::MatMulContext(LinearWeight weight, int core_mask, std::vector<int> supported_m)
    : MatMulContext(std::move(weight), core_mask, std::move(supported_m), false) {}

MatMulContext::MatMulContext(LinearWeight weight, int core_mask,
                             std::vector<int> supported_m, bool true_static_api,
                             CMemoryMode c_memory_mode, std::string owner_id,
                             bg52r1::DestroyObserver destroy_observer, void* destroy_opaque,
                             bg52r1::ApiStageObserver stage_observer, void* stage_opaque,
                             int layer_index, int storage_m_capacity, int iommu_domain_id,
                             bool native_b_layout)
    : weight_(std::move(weight)), core_mask_(core_mask), true_static_api_(true_static_api),
      c_memory_mode_(c_memory_mode),
      supported_m_(std::move(supported_m)),
      shapes_(supported_m_.size()), attrs_(supported_m_.size()),
      a_(static_cast<size_t>(checked_storage_m_capacity(storage_m_capacity)) * weight_.spec.k),
      pre_bias_(static_cast<size_t>(checked_storage_m_capacity(storage_m_capacity)) * weight_.spec.n),
      owner_id_(std::move(owner_id)), layer_index_(layer_index),
      storage_m_capacity_(storage_m_capacity), iommu_domain_id_(iommu_domain_id),
      native_b_layout_(native_b_layout),
      destroy_observer_(destroy_observer), destroy_opaque_(destroy_opaque),
      stage_observer_(stage_observer), stage_opaque_(stage_opaque) {
  guard_engine_generation_ = bq58::engine_generation;
  collect_component_timing_ = ComponentTimingEnabledFromEnvironment();
  if (weight_.spec.k <= 0 || weight_.spec.n <= 0 ||
      weight_.b_kn.size() != static_cast<size_t>(weight_.spec.k) * weight_.spec.n ||
      weight_.bias.size() != (weight_.spec.has_bias ? static_cast<size_t>(weight_.spec.n) : 0))
    throw std::invalid_argument("MatMul weight/shape/bias contract");
  if (core_mask != 0 && core_mask != 1 && core_mask != 2 && core_mask != 4)
    throw std::invalid_argument("unsupported MatMul core mask");
  if (supported_m_.empty()) throw std::invalid_argument("empty dynamic M set");
  if (storage_m_capacity_ <= 0 || storage_m_capacity_ > kMaxM)
    throw std::invalid_argument("invalid MatMul storage M capacity");
  if (true_static_api_ && supported_m_.size() != 1)
    throw std::invalid_argument("true static API requires exactly one M shape");
  for (size_t i = 0; i < supported_m_.size(); ++i) {
    if (supported_m_[i] <= 0 || supported_m_[i] > storage_m_capacity_)
      throw std::invalid_argument("dynamic M outside allocated capacity");
    if (std::find(supported_m_.begin(), supported_m_.begin() + static_cast<std::ptrdiff_t>(i), supported_m_[i]) !=
        supported_m_.begin() + static_cast<std::ptrdiff_t>(i))
      throw std::invalid_argument("duplicate dynamic M");
  }
  try {
    rknn_matmul_info info{};
    info.M = true_static_api_ ? supported_m_.front() : 0;
    info.K = weight_.spec.k;
    info.N = weight_.spec.n;
    info.type = RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32;
    info.B_layout = native_b_layout_ ? RKNN_MM_LAYOUT_NATIVE : RKNN_MM_LAYOUT_NORM;
    info.AC_layout = RKNN_MM_LAYOUT_NORM;
    info.B_quant_type = RKNN_QUANT_TYPE_PER_LAYER_SYM;
    info.AC_quant_type = RKNN_QUANT_TYPE_PER_LAYER_SYM;
    info.iommu_domain_id = iommu_domain_id_;
    for (size_t i = 0; i < supported_m_.size(); ++i) {
      const int m = supported_m_[i];
      shapes_[i] = {m, weight_.spec.k, weight_.spec.n};
      set_attr(attrs_[i].A, "A", m, weight_.spec.k, RKNN_TENSOR_FLOAT16, 2);
      set_attr(attrs_[i].B, "B", weight_.spec.k, weight_.spec.n, RKNN_TENSOR_FLOAT16, 2);
      set_attr(attrs_[i].C, "C", m, weight_.spec.n, RKNN_TENSOR_FLOAT32, 4);
    }
    const bool measure = collect_component_timing_;
    Clock::time_point create_start{};
    if (measure) create_start = Clock::now();
    observe_stage(true_static_api_ ? "rknn_matmul_create" : "rknn_matmul_create_dynamic_shape", "before");
    const int create_rc = true_static_api_
        ? rknn_matmul_create(&context_, &info, &attrs_[0])
        : rknn_matmul_create_dynamic_shape(
              &context_, &info, static_cast<int>(shapes_.size()), shapes_.data(), attrs_.data());
    observe_stage(true_static_api_ ? "rknn_matmul_create" : "rknn_matmul_create_dynamic_shape", "after",
                  static_cast<std::uintptr_t>(context_), create_rc);
    require_success(true_static_api_ ? "create_static" : "create_dynamic", create_rc);
    if (measure) cold_.create_us = us(create_start, Clock::now());
    b_consumed_bytes_ = attrs_.front().B.size;
    if (!native_b_layout_) {
      if (b_consumed_bytes_ != weight_.b_kn.size() * sizeof(std::uint16_t))
        throw std::runtime_error(weight_.spec.name + " queried normal B size differs from source bytes");
    } else {
      if (b_consumed_bytes_ < weight_.b_kn.size() * sizeof(std::uint16_t) ||
          b_consumed_bytes_ % sizeof(std::uint16_t) != 0)
        throw std::runtime_error(weight_.spec.name + " queried native B size is invalid");
      const std::vector<std::uint16_t> normal_b = weight_.b_kn;
      weight_.b_kn.assign(b_consumed_bytes_ / sizeof(std::uint16_t), 0);
      native_conversion_rc_ = rknn_B_normal_layout_to_native_layout(
          const_cast<std::uint16_t*>(normal_b.data()), weight_.b_kn.data(),
          weight_.spec.k, weight_.spec.n, &info);
      require_success("normal_layout_to_native_layout", native_conversion_rc_);
    }
    validate_attrs();
    if (core_mask_ != 0) {
      observe_stage("rknn_matmul_set_core_mask", "before", static_cast<std::uintptr_t>(context_));
      const int rc=rknn_matmul_set_core_mask(context_, static_cast<rknn_core_mask>(core_mask_));
      observe_stage("rknn_matmul_set_core_mask", "after", static_cast<std::uintptr_t>(context_), rc);
      require_success("set_core_mask",rc);
    }
    Clock::time_point alloc_start{};
    if (measure) alloc_start = Clock::now();
    c_alloc_flags_ = c_memory_mode_ == CMemoryMode::kNonCacheable
        ? static_cast<uint64_t>(RKNN_FLAG_MEMORY_NON_CACHEABLE)
        : static_cast<uint64_t>(RKNN_FLAG_MEMORY_FLAGS_DEFAULT);
    observe_stage("rknn_create_mem_A", "before", static_cast<std::uintptr_t>(context_));
    a_mem_ = rknn_create_mem(context_, static_cast<uint32_t>(a_.size() * 2 + 64));
    observe_stage("rknn_create_mem_A", "after", reinterpret_cast<std::uintptr_t>(a_mem_));
    if(!a_mem_)throw std::runtime_error(weight_.spec.name+" create_mem A failed");
    observe_stage("rknn_create_mem_B", "before", static_cast<std::uintptr_t>(context_));
    b_mem_ = rknn_create_mem(context_, static_cast<uint32_t>(b_consumed_bytes_ + 64));
    observe_stage("rknn_create_mem_B", "after", reinterpret_cast<std::uintptr_t>(b_mem_));
    if(!b_mem_)throw std::runtime_error(weight_.spec.name+" create_mem B failed");
    observe_stage(c_memory_mode_ == CMemoryMode::kNonCacheable ? "rknn_create_mem2_C" : "rknn_create_mem_C",
                  "before", static_cast<std::uintptr_t>(context_));
    c_mem_ = c_memory_mode_ == CMemoryMode::kNonCacheable
        ? rknn_create_mem2(context_, static_cast<uint64_t>(pre_bias_.size() * 4 + 64), c_alloc_flags_)
        : rknn_create_mem(context_, static_cast<uint32_t>(pre_bias_.size() * 4 + 64));
    observe_stage(c_memory_mode_ == CMemoryMode::kNonCacheable ? "rknn_create_mem2_C" : "rknn_create_mem_C",
                  "after", reinterpret_cast<std::uintptr_t>(c_mem_));
    if(!c_mem_)throw std::runtime_error(weight_.spec.name+" create_mem C failed");
    const char* fail_after_resources = std::getenv("BQ4_FAULT_MATMUL_INTERNAL_AFTER_RESOURCES");
    if (fail_after_resources && weight_.spec.name == fail_after_resources) {
      observe_stage("BQ4_FAULT_MATMUL_INTERNAL_AFTER_RESOURCES", "injected_after_context_and_ABC_mem",
                    static_cast<std::uintptr_t>(context_), RKNN_SUCC);
      throw std::runtime_error("BQ4_INJECTED_MATMUL_CONTEXT_CONSTRUCTOR_AFTER_RESOURCES " + weight_.spec.name);
    }
    if (measure) cold_.buffer_allocate_us = us(alloc_start, Clock::now());
    fill_canary(a_mem_, a_.size() * 2);
    fill_canary(b_mem_, b_consumed_bytes_);
    fill_canary(c_mem_, pre_bias_.size() * 4);
    c_dirty_ = true;
    std::memcpy(b_mem_->virt_addr, weight_.b_kn.data(), b_consumed_bytes_);
    if (!true_static_api_) {
      observe_stage("rknn_matmul_set_dynamic_shape_initial", "before", static_cast<std::uintptr_t>(context_));
      const int rc=rknn_matmul_set_dynamic_shape(context_, &shapes_[0]);
      observe_stage("rknn_matmul_set_dynamic_shape_initial", "after", static_cast<std::uintptr_t>(context_), rc);
      require_success("initial_shape",rc);
    }
    Clock::time_point bind_start{};
    if (measure) bind_start = Clock::now();
    observe_stage("rknn_matmul_set_io_mem_B", "before", reinterpret_cast<std::uintptr_t>(b_mem_));
    const int bind_rc=rknn_matmul_set_io_mem(context_, b_mem_, &attrs_[0].B);
    observe_stage("rknn_matmul_set_io_mem_B", "after", reinterpret_cast<std::uintptr_t>(b_mem_), bind_rc);
    require_success("weight_bind",bind_rc);
    if (measure) cold_.weight_bind_us = us(bind_start, Clock::now());
    ++cold_.weight_bind_count;
    Clock::time_point upload_start{};
    if (measure) upload_start = Clock::now();
    observe_stage("rknn_mem_sync_B_TO_DEVICE", "before", reinterpret_cast<std::uintptr_t>(b_mem_));
    const int upload_rc=rknn_mem_sync(context_, b_mem_, RKNN_MEMORY_SYNC_TO_DEVICE);
    observe_stage("rknn_mem_sync_B_TO_DEVICE", "after", reinterpret_cast<std::uintptr_t>(b_mem_), upload_rc);
    require_success("weight_upload",upload_rc);
    if (measure) cold_.weight_upload_us = us(upload_start, Clock::now());
    ++cold_.weight_upload_count;
    // Initialize directly at the first explicitly requested shape. The default
    // dynamic set still begins at M=1, while single-shape diagnostics such as
    // {41} must not transiently initialize at an unsupported M=1.
    set_m(supported_m_.front());
  } catch (...) {
    cleanup();
    throw;
  }
}

void MatMulContext::set_m(int m) {
  guard_evidence_.complete = false;
  size_t index = supported_m_.size();
  for (size_t i = 0; i < supported_m_.size(); ++i) if (supported_m_[i] == m) index = i;
  if (index == supported_m_.size()) throw std::invalid_argument("unsupported dynamic M");
  if (m_ == m) { last_switch_us_ = 0; return; }
  // Shape rebinding rewrites guard bytes: preserve any lazy observations first.
  if (direct_a_observation_pending_) (void)last_a();
  if (direct_c_observation_pending_) (void)last_pre_bias();
  const bool measure = collect_component_timing_;
  Clock::time_point start{};
  if (measure) start = Clock::now();
  if (true_static_api_ && m != supported_m_.front())
    throw std::invalid_argument("M differs from true static context shape");
  if (!true_static_api_) {
    observe_stage("rknn_matmul_set_dynamic_shape", "before", static_cast<std::uintptr_t>(context_));
    const int rc=rknn_matmul_set_dynamic_shape(context_, &shapes_[index]);
    observe_stage("rknn_matmul_set_dynamic_shape", "after", static_cast<std::uintptr_t>(context_), rc);
    require_success("set_dynamic_shape",rc);
  }
  observe_stage("rknn_matmul_set_io_mem_A", "before", reinterpret_cast<std::uintptr_t>(a_mem_));
  const int bind_a_rc=rknn_matmul_set_io_mem(context_, a_mem_, &attrs_[index].A);
  observe_stage("rknn_matmul_set_io_mem_A", "after", reinterpret_cast<std::uintptr_t>(a_mem_), bind_a_rc);
  require_success("bind_A",bind_a_rc);
  observe_stage("rknn_matmul_set_io_mem_C", "before", reinterpret_cast<std::uintptr_t>(c_mem_));
  const int bind_c_rc=rknn_matmul_set_io_mem(context_, c_mem_, &attrs_[index].C);
  observe_stage("rknn_matmul_set_io_mem_C", "after", reinterpret_cast<std::uintptr_t>(c_mem_), bind_c_rc);
  require_success("bind_C",bind_c_rc);
  fill_canary(a_mem_, static_cast<size_t>(m) * weight_.spec.k * 2);
  fill_canary(c_mem_, static_cast<size_t>(m) * weight_.spec.n * 4);
  c_dirty_ = true;
  m_ = m;
  last_switch_us_ = measure ? us(start, Clock::now()) : 0.0;
  cold_.ac_bind_us += last_switch_us_;
  ++cold_.ac_bind_count;
}

void MatMulContext::replace_weight_same_shape(const LinearWeight& weight) {
  guard_evidence_.complete = false;
  if (native_b_layout_)
    throw std::logic_error(weight_.spec.name + " native-layout B weight replacement is not supported");
  const bool measure = collect_component_timing_;
  Clock::time_point call_start{};
  if (measure) call_start = Clock::now();
  if (!context_ || !b_mem_ || !m_ || weight.spec.k != weight_.spec.k ||
      weight.spec.n != weight_.spec.n || weight.spec.has_bias ||
      !weight.bias.empty() || weight.b_kn.size() != weight_.b_kn.size() ||
      weight.b_kn.size() * sizeof(uint16_t) + 64 > b_mem_->size)
    throw std::invalid_argument(weight.spec.name + " replacement B shape/ownership mismatch");
  Clock::time_point finite_start{};
  if (measure) finite_start = Clock::now();
  if (!std::all_of(weight.b_kn.begin(), weight.b_kn.end(), [](uint16_t x) {
        return (x & 0x7c00u) != 0x7c00u;
      }))
    throw std::runtime_error(weight.spec.name + " replacement B contains non-finite FP16");
  const double finite_us = measure ? us(finite_start, Clock::now()) : 0.0;
  std::size_t shape_index = supported_m_.size();
  for (std::size_t i=0;i<supported_m_.size();++i) if (supported_m_[i]==m_) shape_index=i;
  if (shape_index==supported_m_.size()) throw std::logic_error("current M absent from replacement context");

  Clock::time_point protect_start{};
  if (measure) protect_start=Clock::now();
  fill_canary(b_mem_,weight.b_kn.size()*sizeof(uint16_t));
  const double protect_us=measure ? us(protect_start,Clock::now()) : 0.0;
  Clock::time_point copy_start{};
  if (measure) copy_start=Clock::now();
  std::memcpy(b_mem_->virt_addr,weight.b_kn.data(),weight.b_kn.size()*sizeof(uint16_t));
  const double memcpy_us=measure ? us(copy_start,Clock::now()) : 0.0;

  Clock::time_point sync_start{};
  if (measure) sync_start=Clock::now();
  require_success("replacement_B_to_device",rknn_mem_sync(context_,b_mem_,RKNN_MEMORY_SYNC_TO_DEVICE));
  const double sync_us=measure ? us(sync_start,Clock::now()) : 0.0;

  Clock::time_point bind_start{};
  if (measure) bind_start=Clock::now();
  require_success("replacement_B_bind",rknn_matmul_set_io_mem(context_,b_mem_,&attrs_[shape_index].B));
  const double bind_us=measure ? us(bind_start,Clock::now()) : 0.0;

  Clock::time_point backup_start{};
  if (measure) backup_start=Clock::now();
  std::copy(weight.b_kn.begin(),weight.b_kn.end(),weight_.b_kn.begin());
  const double backup_us=measure ? us(backup_start,Clock::now()) : 0.0;
  Clock::time_point metadata_start{};
  if (measure) metadata_start=Clock::now();
  weight_.spec=weight.spec;
  weight_.bias=weight.bias;
  const double metadata_us=measure ? us(metadata_start,Clock::now()) : 0.0;
  cold_.weight_switch_copy_us+=protect_us+memcpy_us;
  cold_.weight_switch_b_protect_us+=protect_us;
  cold_.weight_switch_b_memcpy_us+=memcpy_us;
  cold_.weight_switch_to_device_us+=sync_us;
  cold_.weight_switch_rebind_us+=bind_us;
  cold_.weight_switch_finite_scan_us+=finite_us;
  cold_.weight_switch_backup_copy_us+=backup_us;
  cold_.weight_switch_spec_update_us+=metadata_us;
  ++cold_.weight_switch_count;
  ++cold_.weight_upload_count;
  ++cold_.weight_bind_count;
  if (measure) cold_.weight_switch_call_wall_us+=us(call_start,Clock::now());
}

bool MatMulContext::guards_ok(bool full) const {
  if (bq58::diagnostic_counters) ++bq58::guard_scans;
  if (!m_) return false;
  const size_t a_used = (full ? static_cast<size_t>(m_) * weight_.spec.k : a_.size()) * 2;
  const size_t c_used = (full ? static_cast<size_t>(m_) * weight_.spec.n : pre_bias_.size()) * 4;
  return check_canary(a_mem_, a_used) &&
         check_canary(b_mem_, b_consumed_bytes_) &&
         check_canary(c_mem_, c_used);
}

bool MatMulContext::valid_guard_evidence(const Bq58GuardEvidence& e, int expected_m) const noexcept {
  const bool valid = e.complete && guard_evidence_.complete && e.owner == this && e.engine_generation == guard_engine_generation_ &&
      e.engine_generation == bq58::engine_generation && e.epoch == guard_epoch_ && e.epoch == guard_evidence_.epoch &&
      e.context == static_cast<std::uintptr_t>(context_) && e.a == reinterpret_cast<std::uintptr_t>(a_mem_) &&
      e.b == reinterpret_cast<std::uintptr_t>(b_mem_) && e.c == reinterpret_cast<std::uintptr_t>(c_mem_) &&
      e.m == expected_m && e.m == m_ && e.a_used == static_cast<std::size_t>(m_) * weight_.spec.k * 2 &&
      e.b_used == b_consumed_bytes_ && e.c_used == static_cast<std::size_t>(m_) * weight_.spec.n * 4;
  if (valid && bq58::diagnostic_counters) ++bq58::guard_cert_ok;
  return valid;
}

std::size_t MatMulContext::guard_remaining_for_test(MatMulGuardRegionForTest region) const {
  const rknn_tensor_mem* mem = region == MatMulGuardRegionForTest::kA ? a_mem_ :
      region == MatMulGuardRegionForTest::kB ? b_mem_ : c_mem_;
  const std::size_t used = region == MatMulGuardRegionForTest::kA ? static_cast<std::size_t>(m_) * weight_.spec.k * 2 :
      region == MatMulGuardRegionForTest::kB ? b_consumed_bytes_ : static_cast<std::size_t>(m_) * weight_.spec.n * 4;
  if (!mem || mem->size <= used) throw std::runtime_error("BQ58 no guard region for injection");
  return mem->size - used;
}
void MatMulContext::restore_guard_fault_for_test() {
  if (!guard_fault_triggered_ || !guard_test_saved_ptr_) throw std::runtime_error("BQ58 guard restore without injected byte");
  *guard_test_saved_ptr_ = guard_test_original_;
  guard_test_saved_ptr_ = nullptr;
  guard_evidence_.complete = false;
}

std::vector<MatMulUserMemRegion> MatMulContext::user_memory_regions() const {
  std::vector<MatMulUserMemRegion> out;
  out.reserve(3);
  const rknn_tensor_mem* memories[] = {a_mem_, b_mem_, c_mem_};
  const char* names[] = {"A", "B", "C"};
  for (std::size_t i = 0; i < 3; ++i) {
    if (!memories[i]) throw std::runtime_error(weight_.spec.name + " missing user memory region");
    out.push_back({names[i], memories[i]->size, memories[i]->phys_addr,
                   memories[i]->fd, memories[i]->offset});
  }
  return out;
}

int MatMulContext::diagnostic_resync_c(std::vector<float>& active_copy) {
  if (!context_ || !c_mem_ || !m_) return -1;
  if (direct_c_observation_pending_) (void)last_pre_bias();
  const std::size_t count = static_cast<std::size_t>(m_) * weight_.spec.n;
  if (c_mem_->size < count * sizeof(float)) return -2;
  const int rc = rknn_mem_sync(context_, c_mem_, RKNN_MEMORY_SYNC_FROM_DEVICE);
  if (rc != RKNN_SUCC) return rc;
  active_copy.resize(count);
  std::memcpy(active_copy.data(), c_mem_->virt_addr, count * sizeof(float));
  return rc;
}

int MatMulContext::diagnostic_prefill_active_c(const float* values, std::size_t count) {
  if (direct_c_observation_pending_) (void)last_pre_bias();
  guard_evidence_.complete = false;
  if (!context_ || !c_mem_ || !m_ || !values) return -1;
  const std::size_t active_count = static_cast<std::size_t>(m_) * weight_.spec.n;
  if (count != active_count || c_mem_->size < count * sizeof(float)) return -2;
  std::memcpy(c_mem_->virt_addr, values, count * sizeof(float));
  c_dirty_ = true;
  return 0;
}

LinearTiming MatMulContext::linear(const float* input, float* output, size_t output_count, bool full_guard) {
  return linear_impl(input, output, output_count, full_guard, nullptr, nullptr, false);
}
LinearTiming MatMulContext::linear_packed(const float* input, float* output, size_t output_count, bool full_guard,
                                          const Bq58CheckedPackedInput& packed, const void* expected_owner) {
  return linear_impl(input, output, output_count, full_guard, &packed, expected_owner, false);
}
LinearTiming MatMulContext::linear_direct(const float* input, float* output, size_t output_count, bool full_guard) {
  return linear_impl(input, output, output_count, full_guard, nullptr, nullptr, true);
}
const std::vector<uint16_t>& MatMulContext::last_a() const {
  if (direct_a_observation_pending_) {
    if (!a_mem_ || !a_mem_->virt_addr || direct_a_observation_count_ > a_.size() ||
        direct_a_observation_count_ * sizeof(uint16_t) > a_mem_->size)
      throw std::runtime_error(weight_.spec.name + " direct A observation is unavailable");
    std::memcpy(a_.data(), a_mem_->virt_addr, direct_a_observation_count_ * sizeof(uint16_t));
    direct_a_observation_pending_ = false;
  }
  return a_;
}
const std::vector<float>& MatMulContext::last_pre_bias() const {
  if (direct_c_observation_pending_) {
    if (!c_mem_ || !c_mem_->virt_addr || direct_c_observation_count_ > pre_bias_.size() ||
        direct_c_observation_count_ * sizeof(float) > c_mem_->size)
      throw std::runtime_error(weight_.spec.name + " direct C observation is unavailable");
    std::memcpy(pre_bias_.data(), c_mem_->virt_addr, direct_c_observation_count_ * sizeof(float));
    direct_c_observation_pending_ = false;
  }
  return pre_bias_;
}
LinearTiming MatMulContext::linear_impl(const float* input, float* output, size_t output_count, bool full_guard,
                                        const Bq58CheckedPackedInput* packed_input, const void* expected_owner, bool direct) {
  if (bq58::hotpath_lean) { guard_evidence_.complete = false; ++guard_epoch_; }
  if (!m_ || !input || !output) throw std::invalid_argument("MatMul not initialized");
  LinearTiming t;
  const bool measure = collect_component_timing_;
  Clock::time_point start{}, packed{}, copied_a{}, synced_a{}, synced_c_to{}, ran{}, synced_c{}, copied_c{}, observed{}, post{}, guarded{}, end{};
  if (measure) start = Clock::now();
  const size_t a_count = static_cast<size_t>(m_) * weight_.spec.k;
  const size_t c_count = static_cast<size_t>(m_) * weight_.spec.n;
  if (output_count < c_count) throw std::invalid_argument(weight_.spec.name + " output buffer too small");
  direct_a_observation_pending_ = false;
  if (direct) {
    if (packed_input || !a_mem_ || !a_mem_->virt_addr || a_count * sizeof(uint16_t) > a_mem_->size)
      throw std::invalid_argument(weight_.spec.name + " direct A capacity invalid");
    if (!bq58::PackInput(input, static_cast<uint16_t*>(a_mem_->virt_addr), a_count, bq58::pack_neon))
      throw std::runtime_error(weight_.spec.name + " direct A non-finite or FP16 overflow");
    direct_a_observation_count_ = a_count; direct_a_observation_pending_ = true;
  } else if (packed_input) {
    if (!expected_owner || packed_input->owner_ != expected_owner || packed_input->source_ != input ||
        !packed_input->data_ || !packed_input->live_epoch_ || !packed_input->epoch_ ||
        *packed_input->live_epoch_ != packed_input->epoch_ || packed_input->generation_ != bq58::engine_generation ||
        packed_input->m_ != static_cast<size_t>(m_) || packed_input->k_ != static_cast<size_t>(weight_.spec.k) ||
        packed_input->count_ != a_count || a_.size() < a_count)
      throw std::invalid_argument(weight_.spec.name + " invalid or stale BQ58 packed input");
    std::memcpy(a_.data(), packed_input->data_, a_count * sizeof(uint16_t));
  } else {
    for (size_t i = 0; i < a_count; ++i) {
      a_[i] = b3::float_to_half(input[i]);
      if (!b3::is_finite_half(a_[i]))
        throw std::runtime_error(weight_.spec.name + " non-finite FP16 packed A before device run at flat=" +
                                 std::to_string(i));
    }
  }
  if (measure) packed = Clock::now();
  if (!direct) std::memcpy(a_mem_->virt_addr, a_.data(), a_count * 2);
  if (measure) copied_a = Clock::now();
  if (bq58::pack_verify_consumed) {
    const auto& observed = last_a();
    if (observed.size() < a_count || std::memcmp(a_mem_->virt_addr, observed.data(), a_count * sizeof(uint16_t)) != 0)
      throw std::runtime_error(weight_.spec.name + " actual pre-run SDK A bytes differ from packed reference");
  }
  last_a_to_device_rc_ = rknn_mem_sync(context_, a_mem_, RKNN_MEMORY_SYNC_TO_DEVICE);
  require_success("A_to_device", last_a_to_device_rc_);
  if (measure) synced_a = Clock::now();
  last_c_to_device_rc_ = RKNN_SUCC;
  last_c_to_device_attempted_ = false;
  const bool c_dirty_before_device = c_dirty_;
  if (c_memory_mode_ == CMemoryMode::kSync && c_dirty_) {
    last_c_to_device_attempted_ = true;
    last_c_to_device_rc_ = rknn_mem_sync(context_, c_mem_, RKNN_MEMORY_SYNC_TO_DEVICE);
    require_success("C_to_device", last_c_to_device_rc_);
    c_dirty_ = false;
  }
  if (measure) synced_c_to = Clock::now();
  last_run_rc_ = rknn_matmul_run(context_);
  require_success("run", last_run_rc_);
  if (measure) ran = Clock::now();
  last_c_from_device_rc_ = rknn_mem_sync(context_, c_mem_, RKNN_MEMORY_SYNC_FROM_DEVICE);
  require_success("C_from_device", last_c_from_device_rc_);
  if (measure) synced_c = Clock::now();
  const bool direct_output = bq58::pack_direct_output && !capture_observer_ && !diagnostic_mutator_;
  direct_c_observation_pending_ = false;
  if (direct_output) {
    if (!c_mem_->virt_addr || c_count * sizeof(float) > c_mem_->size)
      throw std::runtime_error(weight_.spec.name + " direct C capacity invalid");
    direct_c_observation_count_ = c_count; direct_c_observation_pending_ = true;
  } else std::memcpy(pre_bias_.data(), c_mem_->virt_addr, c_count * 4);
  if (measure) copied_c = Clock::now();
  if (guard_fault_armed_) {
    rknn_tensor_mem* memory = nullptr;
    std::size_t used = 0;
    switch (guard_fault_region_) {
      case MatMulGuardRegionForTest::kA:
        memory = a_mem_;
        used = (full_guard ? static_cast<std::size_t>(m_) * weight_.spec.k : a_.size()) * 2;
        break;
      case MatMulGuardRegionForTest::kB:
        memory = b_mem_;
        used = b_consumed_bytes_;
        break;
      case MatMulGuardRegionForTest::kC:
        memory = c_mem_;
        used = (full_guard ? static_cast<std::size_t>(m_) * weight_.spec.n : pre_bias_.size()) * 4;
        break;
    }
    if (!memory || !memory->virt_addr || memory->size < used ||
        guard_fault_byte_offset_ >= memory->size - used)
      throw std::runtime_error(weight_.spec.name + " guard fault-test byte is outside the active guard region");
    auto* guard = static_cast<unsigned char*>(memory->virt_addr) + used + guard_fault_byte_offset_;
    guard_test_saved_ptr_ = guard;
    guard_test_original_ = *guard;
    *guard = static_cast<unsigned char>(*guard ^ 0x01u);
    guard_fault_armed_ = false;
    guard_fault_triggered_ = true;
  }
  if (diagnostic_mutator_)
    diagnostic_mutator_(pre_bias_.data(), c_count, m_, weight_.spec.k,
                        weight_.spec.n, weight_.spec.name.c_str(), mutator_opaque_);
  const bool guard_ok = guards_ok(full_guard);
  if (measure) guarded = Clock::now();
  // Passive evidence hook: after the unchanged run -> C FROM_DEVICE sequence.
  // A and B are application-owned packed buffers, C is the synced user mapping.
  if (capture_observer_) {
    MatMulCaptureView view{};
    view.m = m_; view.k = weight_.spec.k; view.n = weight_.spec.n; view.name = weight_.spec.name.c_str();
    view.a = last_a().data(); view.b = weight_.b_kn.data(); view.c = pre_bias_.data();
    view.a_count = a_count; view.b_count = weight_.b_kn.size(); view.c_count = c_count;
    view.a_capacity_bytes = a_mem_ ? a_mem_->size : 0; view.b_capacity_bytes = b_mem_ ? b_mem_->size : 0;
    view.c_capacity_bytes = c_mem_ ? c_mem_->size : 0; view.context = context_;
    view.supported_m = supported_m_.data(); view.supported_m_count = supported_m_.size();
    view.context_create_us = cold_.create_us; view.last_shape_switch_us = last_switch_us_;
    view.weight_bind_count = cold_.weight_bind_count; view.weight_upload_count = cold_.weight_upload_count;
    view.ac_bind_count = cold_.ac_bind_count; view.guards_ok = guard_ok;
    view.a_to_device_rc = last_a_to_device_rc_; view.run_rc = last_run_rc_;
    view.c_from_device_rc = last_c_from_device_rc_;
    view.c_dirty_before_device = c_dirty_before_device;
    view.c_to_device_attempted = last_c_to_device_attempted_;
    view.c_to_device_rc = last_c_to_device_rc_;
    view.c_memory_mode = c_memory_mode_;
    view.c_alloc_flags = c_alloc_flags_;
    if (c_mem_) {
      view.c_memory_object_flags = c_mem_->flags;
      view.c_virt_addr = reinterpret_cast<uintptr_t>(c_mem_->virt_addr);
      view.c_phys_addr = c_mem_->phys_addr;
      view.c_fd = c_mem_->fd;
      view.c_offset = c_mem_->offset;
      view.c_allocation_size = c_mem_->size;
    }
    const auto ai = std::find(supported_m_.begin(), supported_m_.end(), m_);
    if (ai == supported_m_.end()) throw std::runtime_error("active M missing from queried attrs");
    const std::size_t attr_index = static_cast<std::size_t>(ai - supported_m_.begin());
    view.queried_A = attrs_[attr_index].A; view.queried_B = attrs_[attr_index].B;
    view.queried_C = attrs_[attr_index].C;
    capture_observer_(view, capture_opaque_);
  }
  if (measure) observed = Clock::now();
  const float* source_c = direct_output ? static_cast<const float*>(c_mem_->virt_addr) : pre_bias_.data();
  for (size_t i = 0; i < c_count; ++i)
    output[i] = source_c[i] + (weight_.spec.has_bias ? weight_.bias[i % weight_.spec.n] : 0.0f);
  if (measure) post = Clock::now();
  if (!guard_ok) throw std::runtime_error(weight_.spec.name + " buffer guard damaged");
  if (bq58::hotpath_lean && full_guard && !capture_observer_ && !diagnostic_mutator_) {
    guard_evidence_.owner = this; guard_evidence_.engine_generation = guard_engine_generation_;
    guard_evidence_.epoch = guard_epoch_; guard_evidence_.context = static_cast<std::uintptr_t>(context_);
    guard_evidence_.a = reinterpret_cast<std::uintptr_t>(a_mem_); guard_evidence_.b = reinterpret_cast<std::uintptr_t>(b_mem_);
    guard_evidence_.c = reinterpret_cast<std::uintptr_t>(c_mem_); guard_evidence_.a_used = a_count * 2;
    guard_evidence_.b_used = b_consumed_bytes_; guard_evidence_.c_used = c_count * 4;
    guard_evidence_.m = m_; guard_evidence_.complete = true;
  }
  if (measure) {
    end = Clock::now();
    t.pack_us = us(start, packed);
    t.host_to_buffer_us = us(packed, copied_a);
    t.to_device_us = us(copied_a, synced_a);
    t.c_to_device_us = us(synced_a, synced_c_to);
    t.run_us = us(synced_c_to, ran);
    t.from_device_us = us(ran, synced_c);
    t.buffer_to_host_us = us(synced_c, copied_c);
    t.observer_us = us(guarded, observed);
    t.bias_us = us(observed, post);
    t.guard_us = us(copied_c, guarded);
    t.e2e_us = us(start, end);
  }
  return t;
}

void MatMulContext::observe_stage(const char* api,const char* boundary,std::uintptr_t object,int rc) noexcept {
  if(stage_observer_) stage_observer_(owner_id_.c_str(),api,boundary,
      static_cast<std::uintptr_t>(context_),object,rc,stage_opaque_);
}

bool MatMulContext::cleanup() noexcept {
  guard_evidence_.complete = false;
  if(close_started_)return close_succeeded_;
  close_started_=true;
  bool ok=true;
  try {
    if (direct_a_observation_pending_) (void)last_a();
    if (direct_c_observation_pending_) (void)last_pre_bias();
  } catch (...) { ok=false; }
  auto destroy_mem=[&](rknn_tensor_mem*& mem,const char* name) noexcept {
    if(!mem)return;
    const auto ptr=reinterpret_cast<std::uintptr_t>(mem);
    bg52r1::DestroyRecord rec;
    try {
      rec.owner_id=owner_id_;rec.layer=layer_index_;rec.resource_kind=std::string("matmul_mem_")+name;
      rec.api="rknn_destroy_mem";rec.context=static_cast<std::uintptr_t>(context_);rec.object=ptr;
      rec.fd=mem->fd;rec.flags=mem->flags;rec.size=mem->size;
    } catch(...) { ok=false; }
    observe_stage("rknn_destroy_mem", "before",ptr);
    const int rc=context_?rknn_destroy_mem(context_,mem):-1;
    observe_stage("rknn_destroy_mem", "after",ptr,rc);
    if(rc!=RKNN_SUCC)ok=false;
    try {
      rec.rc=rc;rec.sdk_release_status=rc==RKNN_SUCC?"RELEASED":"UNKNOWN";
      rec.ordinal=++destroy_ordinal_;
      if(destroy_observer_)destroy_observer_(rec,destroy_opaque_);
    } catch(...) { ok=false; }
    mem=nullptr;
  };
  if(context_) {
    destroy_mem(a_mem_,"A");destroy_mem(b_mem_,"B");destroy_mem(c_mem_,"C");
    const auto ctx=static_cast<std::uintptr_t>(context_);
    bg52r1::DestroyRecord rec;
    try {rec.owner_id=owner_id_;rec.layer=layer_index_;rec.resource_kind="matmul_context";rec.api="rknn_matmul_destroy";rec.context=ctx;rec.object=ctx;}
    catch(...) {ok=false;}
    observe_stage("rknn_matmul_destroy","before",ctx);
    const int rc=rknn_matmul_destroy(context_);
    observe_stage("rknn_matmul_destroy","after",ctx,rc);
    if(rc!=RKNN_SUCC)ok=false;
    try {rec.rc=rc;rec.sdk_release_status=rc==RKNN_SUCC?"RELEASED":"UNKNOWN";rec.ordinal=++destroy_ordinal_;if(destroy_observer_)destroy_observer_(rec,destroy_opaque_);}
    catch(...) {ok=false;}
  }
  a_mem_=b_mem_=c_mem_=nullptr;context_=0;
  close_succeeded_=ok;
  return close_succeeded_;
}
bool MatMulContext::close() noexcept {return cleanup();}
MatMulContext::~MatMulContext() { (void)cleanup(); }
}
