#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace models {
namespace qwen35 {

enum class LayerType { kGdn, kFullAttention };
enum class DataType { kBFloat16, kFloat16, kFloat32 };
enum class PrecisionRole { kFp16MatrixWeight, kSourceFp32Cpu };
enum class NormKind { kOrdinaryRmsPlusOne, kGatedRmsDirectWeight };

struct LinearSpec {
  std::string name;
  std::string source_weight_key;
  std::size_t k = 0;  // Source W[N,K].
  std::size_t n = 0;
  DataType source_dtype = DataType::kBFloat16;
  PrecisionRole precision_role = PrecisionRole::kFp16MatrixWeight;
  bool has_bias = false;
  std::string shared_parameter_key;
  std::size_t planned_consumed_weight_bytes = 0;
  std::string source_layout = "W[N,K]";
  std::string future_matmul_b_layout = "B[K,N]";
};

struct AttentionSpec {
  std::size_t query_heads = 8;
  std::size_t kv_heads = 2;
  std::size_t head_dim = 256;
  std::size_t query_projection_width = 4096;
  std::size_t key_projection_width = 512;
  std::size_t value_projection_width = 512;
  std::size_t attention_output_width = 2048;
  std::size_t rotary_dim = 64;
  std::size_t rope_axes[3] = {11, 11, 10};
  float rope_theta = 10000000.0f;
  float score_scale = 1.0f / 16.0f;
  bool cache_post_rope_key = true;
  bool cache_pre_repeat_value = true;
};

struct GdnSpec {
  std::size_t qkv_width = 6144;
  std::size_t z_width = 2048;
  std::size_t a_width = 16;
  std::size_t b_width = 16;
  std::size_t convolution_kernel = 4;
  std::size_t key_heads = 16;
  std::size_t value_heads = 16;
  std::size_t key_head_dim = 128;
  std::size_t value_head_dim = 128;
  std::size_t convolution_history_slots = 4;
};

struct LayerSpec {
  std::size_t layer_index = 0;
  LayerType layer_type = LayerType::kGdn;
  std::vector<LinearSpec> projections;
  NormKind input_norm = NormKind::kOrdinaryRmsPlusOne;
  NormKind ffn_norm = NormKind::kOrdinaryRmsPlusOne;
  NormKind mixer_output_norm = NormKind::kGatedRmsDirectWeight;
  float norm_epsilon = 1.0e-6f;
  bool mixer_residual_before_ffn = true;
  bool ffn_uses_silu_gate_times_up = true;
  AttentionSpec attention;
  GdnSpec gdn;
  std::string state_type;
};

struct OutputHeadSpec {
  std::size_t hidden_size = 1024;
  std::size_t vocabulary_size = 248320;
  DataType source_dtype = DataType::kBFloat16;
  PrecisionRole precision_role = PrecisionRole::kSourceFp32Cpu;
  bool tied_to_embedding = true;
  std::string source_weight_key = "model.language_model.embed_tokens.weight";
  std::string shared_parameter_key = "model.language_model.embed_tokens.weight";
};

struct ModelSpec {
  std::string model_id = "Qwen/Qwen3.5-0.8B";
  std::string revision = "2fc06364715b967f1860aea9cf38778875588b17";
  std::size_t hidden_size = 1024;
  std::size_t intermediate_size = 3584;
  std::size_t vocabulary_size = 248320;
  std::size_t layer_count = 24;
  std::size_t state_capacity = 256;
  float norm_epsilon = 1.0e-6f;
  std::vector<LayerSpec> layers;
  OutputHeadSpec output_head;
};

ModelSpec BuildModelSpec();
std::vector<std::string> ValidateModelSpec(const ModelSpec& spec);
const char* ToString(LayerType value);
const char* ToString(DataType value);

}  // namespace qwen35
}  // namespace models
