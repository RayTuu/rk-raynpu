#pragma once

#include "../qwen35_v02/reused/backend/rknn_matmul_backend.h"

#include <memory>
#include <string>
#include <vector>

namespace qwen35_v04 {

struct ProjectionSpec {
  std::string id;
  int layer = 0;
  std::string family;
  std::string projection;
  int k = 0;
  int n = 0;
};

const std::vector<ProjectionSpec>& projection_specs();
const ProjectionSpec& projection_spec(const std::string& id);
std::string sha256_file(const std::string& path);
void validate_weight(const ProjectionSpec& spec, const b4::LinearWeight& weight);
b4::LinearWeight load_weight(const ProjectionSpec& spec, const std::string& path,
                             const std::string& expected_sha256);
std::unique_ptr<b4::MatMulContext> create_backend(b4::LinearWeight weight,
                                                 const std::string& owner_id,
                                                 std::vector<int> supported_m = {1, 22, 26},
                                                 int iommu_domain_id = 0,
                                                 int storage_m_capacity = b4::kMaxM);
std::unique_ptr<b4::MatMulContext> create_language_head_backend(
    b4::LinearWeight weight, const std::string& owner_id, int storage_m_capacity = 1);
std::unique_ptr<b4::MatMulContext> create_qkv_shard_backend(
    std::string name, int layer_index, int k, int n, std::vector<std::uint16_t> normal_b,
    const std::string& owner_id, int core_mask, int iommu_domain_id,
    int storage_m_capacity, bool native_b_layout);
std::shared_ptr<b4::MatMulContext> create_linear_child_backend(
    std::string name, int k, int n, std::vector<std::uint16_t> normal_b,
    const std::string& owner_id, int core_mask, int iommu_domain_id,
    int storage_m_capacity, bool native_b_layout);

}  // namespace qwen35_v04
