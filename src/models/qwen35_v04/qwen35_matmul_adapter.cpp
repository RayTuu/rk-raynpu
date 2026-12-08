#include "qwen35_matmul_adapter.h"

#include "../qwen35/model_spec.h"
#include "../qwen35_v02/reused/common/fp16.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace qwen35_v04 {
namespace {
std::string Upper(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
    return static_cast<char>(std::toupper(c));
  });
  return value;
}

std::vector<ProjectionSpec> BuildProjectionSpecs() {
  const models::qwen35::ModelSpec model = models::qwen35::BuildModelSpec();
  const std::vector<std::string> errors = models::qwen35::ValidateModelSpec(model);
  if (!errors.empty()) throw std::logic_error("frozen Qwen ModelSpec validation failed: " + errors.front());
  std::vector<ProjectionSpec> specs;
  for (const auto& layer : model.layers) {
    for (const auto& linear : layer.projections) {
      if (linear.precision_role != models::qwen35::PrecisionRole::kFp16MatrixWeight) continue;
      const std::size_t family_end = linear.name.find('.');
      if (family_end == std::string::npos) throw std::logic_error("ModelSpec projection name has no family");
      const std::string family = Upper(linear.name.substr(0, family_end));
      std::string projection = linear.name.substr(family_end + 1);
      if (family == "FA" && projection == "q") projection = "qgate";
      ProjectionSpec spec;
      spec.id = "L" + std::to_string(layer.layer_index) + "_" + family + "_" + Upper(projection);
      spec.layer = static_cast<int>(layer.layer_index);
      spec.family = family;
      spec.projection = projection;
      spec.k = static_cast<int>(linear.k);
      spec.n = static_cast<int>(linear.n);
      specs.push_back(std::move(spec));
    }
  }
  return specs;
}

const std::vector<ProjectionSpec>& Specs() {
  static const std::vector<ProjectionSpec> specs = BuildProjectionSpecs();
  return specs;
}

std::string shell_quote(const std::string& input) {
  std::string out("'");
  for (char c : input) {
    if (c == '\'') out += "'\\''";
    else out += c;
  }
  out += "'";
  return out;
}

void report_destroy(const bg52r1::DestroyRecord& record, void*) {
  std::fprintf(stderr, "BQ4_MATMUL_DESTROY owner=%s layer=%d kind=%s api=%s context=0x%llx object=0x%llx "
      "fd=%d size=%llu flags=%u rc=%d status=%s ordinal=%llu\n",
      record.owner_id.c_str(), record.layer, record.resource_kind.c_str(), record.api.c_str(),
      static_cast<unsigned long long>(record.context), static_cast<unsigned long long>(record.object),
      record.fd, static_cast<unsigned long long>(record.size), record.flags, record.rc,
      record.sdk_release_status.c_str(), static_cast<unsigned long long>(record.ordinal));
}

void report_stage(const char* owner, const char* api, const char* boundary,
                  std::uintptr_t context, std::uintptr_t object, int rc, void*) {
  const std::string api_name = api ? api : "";
  const bool is_allocation = api_name.find("rknn_create_mem_") == 0 ||
                             api_name == "rknn_create_mem2_C";
  if (is_allocation && boundary && std::string(boundary) == "after" && object != 0) {
    const auto* mem = reinterpret_cast<const rknn_tensor_mem*>(object);
    std::fprintf(stderr, "BQ4_MATMUL_API owner=%s api=%s boundary=%s context=0x%llx object=0x%llx "
        "fd=%d phys=0x%llx offset=%d size=%u flags=%u virt=0x%llx rc=%d\n",
        owner ? owner : "", api_name.c_str(), boundary,
        static_cast<unsigned long long>(context), static_cast<unsigned long long>(object),
        mem->fd, static_cast<unsigned long long>(mem->phys_addr), mem->offset,
        mem->size, mem->flags, static_cast<unsigned long long>(
            reinterpret_cast<std::uintptr_t>(mem->virt_addr)), rc);
    return;
  }
  std::fprintf(stderr, "BQ4_MATMUL_API owner=%s api=%s boundary=%s context=0x%llx object=0x%llx rc=%d\n",
      owner ? owner : "", api_name.c_str(), boundary ? boundary : "",
      static_cast<unsigned long long>(context), static_cast<unsigned long long>(object), rc);
}
}  // namespace

const std::vector<ProjectionSpec>& projection_specs() { return Specs(); }

const ProjectionSpec& projection_spec(const std::string& id) {
  for (const auto& spec : Specs()) if (id == spec.id) return spec;
  throw std::invalid_argument("unknown Qwen projection id: " + id);
}

std::string sha256_file(const std::string& path) {
  const std::string command = "sha256sum -- " + shell_quote(path);
  FILE* pipe = popen(command.c_str(), "r");
  if (!pipe) throw std::runtime_error("sha256sum could not start");
  char buffer[256]{};
  const char* line = std::fgets(buffer, sizeof(buffer), pipe);
  const int rc = pclose(pipe);
  if (!line || rc != 0) throw std::runtime_error("sha256sum failed: " + path);
  const std::string output(buffer);
  if (output.size() < 64) throw std::runtime_error("sha256sum output malformed: " + path);
  return output.substr(0, 64);
}

void validate_weight(const ProjectionSpec& spec, const b4::LinearWeight& weight) {
  const std::size_t expected = static_cast<std::size_t>(spec.k) * spec.n;
  if (weight.spec.k != spec.k || weight.spec.n != spec.n || weight.spec.has_bias ||
      !weight.bias.empty() || weight.b_kn.size() != expected)
    throw std::invalid_argument(spec.id + " capacity/shape contract rejected");
  for (std::size_t i = 0; i < weight.b_kn.size(); ++i) {
    if (!b3::is_finite_half(weight.b_kn[i]))
      throw std::invalid_argument(spec.id + " non-finite FP16 B at index=" + std::to_string(i));
  }
}

b4::LinearWeight load_weight(const ProjectionSpec& spec, const std::string& path,
                             const std::string& expected_sha256) {
  if (expected_sha256.size() != 64 || sha256_file(path) != expected_sha256)
    throw std::invalid_argument(spec.id + " weight identity SHA-256 mismatch");
  const std::size_t count = static_cast<std::size_t>(spec.k) * spec.n;
  std::ifstream in(path.c_str(), std::ios::binary | std::ios::ate);
  if (!in || in.tellg() != static_cast<std::streamoff>(count * sizeof(std::uint16_t)))
    throw std::invalid_argument(spec.id + " B_KN consumed byte count mismatch");
  b4::LinearWeight weight;
  weight.spec = {spec.id, spec.k, spec.n, false};
  weight.b_kn.resize(count);
  in.seekg(0);
  in.read(reinterpret_cast<char*>(weight.b_kn.data()), static_cast<std::streamsize>(count * sizeof(std::uint16_t)));
  if (!in) throw std::runtime_error(spec.id + " B_KN read failed");
  validate_weight(spec, weight);
  return weight;
}

std::unique_ptr<b4::MatMulContext> create_backend(b4::LinearWeight weight,
                                                 const std::string& owner_id,
                                                 std::vector<int> supported_m,
                                                 int iommu_domain_id,
                                                 int storage_m_capacity) {
  const auto& spec = projection_spec(weight.spec.name);
  validate_weight(spec, weight);
  auto backend = std::unique_ptr<b4::MatMulContext>(new b4::MatMulContext(
      std::move(weight), 1, std::move(supported_m), false, b4::CMemoryMode::kSync,
      owner_id, &report_destroy, nullptr,
      (std::getenv("BQ4_RESOURCE_TRACE") && std::string(std::getenv("BQ4_RESOURCE_TRACE")) == "1")
          ? &report_stage : nullptr,
      nullptr, spec.layer, storage_m_capacity, iommu_domain_id));
  backend->set_batched_guard(true);
  return backend;
}

std::unique_ptr<b4::MatMulContext> create_language_head_backend(
    b4::LinearWeight weight, const std::string& owner_id, int storage_m_capacity) {
  if (weight.spec.k != 1024 || weight.spec.n <= 0 || weight.spec.n > 248320 ||
      weight.spec.has_bias || !weight.bias.empty() ||
      weight.b_kn.size() != static_cast<std::size_t>(weight.spec.k) * weight.spec.n)
    throw std::invalid_argument(owner_id + " language-head MatMul shape/weight contract rejected");
  for (std::size_t i = 0; i < weight.b_kn.size(); ++i)
    if (!b3::is_finite_half(weight.b_kn[i]))
      throw std::invalid_argument(owner_id + " language-head B contains non-finite FP16");
  const char* trace = std::getenv("BQ413_HEAD_RESOURCE_TRACE");
  const bool trace_head = trace != nullptr && std::string(trace) == "1";
  auto backend = std::unique_ptr<b4::MatMulContext>(new b4::MatMulContext(
      std::move(weight), 1, {1}, false, b4::CMemoryMode::kSync,
      owner_id, &report_destroy, nullptr, trace_head ? &report_stage : nullptr,
      nullptr, -1, storage_m_capacity));
  backend->set_batched_guard(true);
  return backend;
}

std::unique_ptr<b4::MatMulContext> create_qkv_shard_backend(
    std::string name, int layer_index, int k, int n, std::vector<std::uint16_t> normal_b,
    const std::string& owner_id, int core_mask, int iommu_domain_id,
    int storage_m_capacity, bool native_b_layout) {
  if (k != 1024 || n <= 0 || normal_b.size() != static_cast<std::size_t>(k) * n ||
      (core_mask != 1 && core_mask != 2 && core_mask != 4) || iommu_domain_id != 1 ||
      storage_m_capacity != 25)
    throw std::invalid_argument(owner_id + " QKV shard geometry/resource contract rejected");
  for (std::uint16_t value : normal_b)
    if (!b3::is_finite_half(value))
      throw std::invalid_argument(owner_id + " QKV shard B contains non-finite FP16");
  b4::LinearWeight weight;
  weight.spec = {std::move(name), k, n, false};
  weight.b_kn = std::move(normal_b);
  const char* trace = std::getenv("BQ4_RESOURCE_TRACE");
  const bool trace_resources = trace != nullptr && std::string(trace) == "1";
  auto backend = std::unique_ptr<b4::MatMulContext>(new b4::MatMulContext(
      std::move(weight), core_mask, {1, 8, 16, 22, 25}, false, b4::CMemoryMode::kSync,
      owner_id, &report_destroy, nullptr, trace_resources ? &report_stage : nullptr,
      nullptr, layer_index, storage_m_capacity, iommu_domain_id, native_b_layout));
  backend->set_batched_guard(true);
  return backend;
}

std::shared_ptr<b4::MatMulContext> create_linear_child_backend(
    std::string name, int k, int n, std::vector<std::uint16_t> normal_b,
    const std::string& owner_id, int core_mask, int iommu_domain_id,
    int storage_m_capacity, bool native_b_layout) {
  if (name.empty() || owner_id.empty() || k <= 0 || n <= 0 ||
      normal_b.size() != static_cast<std::size_t>(k) * n ||
      (core_mask != 1 && core_mask != 2 && core_mask != 4) || iommu_domain_id != 1 ||
      storage_m_capacity != 25 || !native_b_layout)
    throw std::invalid_argument(owner_id + " prepared Linear child geometry/resource contract rejected");
  for (std::uint16_t value : normal_b)
    if (!b3::is_finite_half(value))
      throw std::invalid_argument(owner_id + " prepared Linear child B contains non-finite FP16");
  b4::LinearWeight weight;
  weight.spec = {std::move(name), k, n, false};
  weight.b_kn = std::move(normal_b);
  const char* trace = std::getenv("BQ4_RESOURCE_TRACE");
  const bool trace_resources = trace != nullptr && std::string(trace) == "1";
  auto backend = std::shared_ptr<b4::MatMulContext>(new b4::MatMulContext(
      std::move(weight), core_mask, {1, 8, 16, 22, 25}, false, b4::CMemoryMode::kSync,
      owner_id, &report_destroy, nullptr, trace_resources ? &report_stage : nullptr,
      nullptr, -1, storage_m_capacity, iommu_domain_id, native_b_layout));
  backend->set_batched_guard(true);
  return backend;
}

}  // namespace qwen35_v04
