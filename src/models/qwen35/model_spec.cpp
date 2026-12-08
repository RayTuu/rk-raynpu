#include "model_spec.h"

#include <set>
#include <sstream>

namespace models {
namespace qwen35 {
namespace {

LinearSpec MakeLinear(const std::string& suffix, const std::string& name,
                      std::size_t k, std::size_t n, PrecisionRole role) {
  LinearSpec out;
  out.name = name;
  out.source_weight_key = suffix;
  out.k = k;
  out.n = n;
  out.precision_role = role;
  out.planned_consumed_weight_bytes = k * n * (role == PrecisionRole::kFp16MatrixWeight ? 2 : 4);
  return out;
}

void AddFfn(LayerSpec* layer, std::size_t index) {
  const std::string prefix = "model.language_model.layers." + std::to_string(index) + ".mlp.";
  layer->projections.push_back(MakeLinear(prefix + "gate_proj.weight", "ffn.gate", 1024, 3584, PrecisionRole::kFp16MatrixWeight));
  layer->projections.push_back(MakeLinear(prefix + "up_proj.weight", "ffn.up", 1024, 3584, PrecisionRole::kFp16MatrixWeight));
  layer->projections.push_back(MakeLinear(prefix + "down_proj.weight", "ffn.down", 3584, 1024, PrecisionRole::kFp16MatrixWeight));
}

LayerSpec MakeLayer(std::size_t index, LayerType type) {
  LayerSpec layer;
  layer.layer_index = index;
  layer.layer_type = type;
  const std::string prefix = "model.language_model.layers." + std::to_string(index) + ".";
  if (type == LayerType::kGdn) {
    layer.state_type = "GDN_CONV_HISTORY_PLUS_RECURRENT_MATRIX";
    const std::string mixer = prefix + "linear_attn.";
    layer.projections.push_back(MakeLinear(mixer + "in_proj_qkv.weight", "gdn.qkv", 1024, 6144, PrecisionRole::kFp16MatrixWeight));
    layer.projections.push_back(MakeLinear(mixer + "in_proj_z.weight", "gdn.z", 1024, 2048, PrecisionRole::kFp16MatrixWeight));
    layer.projections.push_back(MakeLinear(mixer + "in_proj_a.weight", "gdn.a", 1024, 16, PrecisionRole::kSourceFp32Cpu));
    layer.projections.push_back(MakeLinear(mixer + "in_proj_b.weight", "gdn.b", 1024, 16, PrecisionRole::kSourceFp32Cpu));
    layer.projections.push_back(MakeLinear(mixer + "out_proj.weight", "gdn.out", 2048, 1024, PrecisionRole::kFp16MatrixWeight));
  } else {
    layer.state_type = "FA_KEY_VALUE_CACHE";
    const std::string mixer = prefix + "self_attn.";
    layer.projections.push_back(MakeLinear(mixer + "q_proj.weight", "fa.q", 1024, 4096, PrecisionRole::kFp16MatrixWeight));
    layer.projections.push_back(MakeLinear(mixer + "k_proj.weight", "fa.k", 1024, 512, PrecisionRole::kFp16MatrixWeight));
    layer.projections.push_back(MakeLinear(mixer + "v_proj.weight", "fa.v", 1024, 512, PrecisionRole::kFp16MatrixWeight));
    layer.projections.push_back(MakeLinear(mixer + "o_proj.weight", "fa.o", 2048, 1024, PrecisionRole::kFp16MatrixWeight));
  }
  AddFfn(&layer, index);
  return layer;
}

}  // namespace

ModelSpec BuildModelSpec() {
  ModelSpec spec;
  spec.layers.reserve(spec.layer_count);
  for (std::size_t index = 0; index < spec.layer_count; ++index) {
    const LayerType type = (index % 4 == 3) ? LayerType::kFullAttention : LayerType::kGdn;
    spec.layers.push_back(MakeLayer(index, type));
  }
  return spec;
}

std::vector<std::string> ValidateModelSpec(const ModelSpec& spec) {
  std::vector<std::string> errors;
  if (spec.layer_count != 24 || spec.layers.size() != 24) errors.push_back("expected 24 language layers");
  if (spec.hidden_size != 1024 || spec.intermediate_size != 3584 || spec.vocabulary_size != 248320) {
    errors.push_back("Qwen3.5-0.8B language dimensions changed");
  }
  if (!spec.output_head.tied_to_embedding || spec.output_head.source_weight_key != spec.output_head.shared_parameter_key) {
    errors.push_back("output head must share the embedding weight object");
  }
  std::size_t linear_count = 0;
  std::set<std::string> keys;
  for (std::size_t i = 0; i < spec.layers.size(); ++i) {
    const LayerSpec& layer = spec.layers[i];
    const LayerType expected = (i % 4 == 3) ? LayerType::kFullAttention : LayerType::kGdn;
    if (layer.layer_index != i || layer.layer_type != expected) errors.push_back("layer index/type pattern mismatch at " + std::to_string(i));
    if (layer.projections.size() != (expected == LayerType::kGdn ? 8u : 7u)) errors.push_back("projection count mismatch at " + std::to_string(i));
    for (const LinearSpec& linear : layer.projections) {
      ++linear_count;
      if (linear.k == 0 || linear.n == 0 || linear.planned_consumed_weight_bytes == 0) errors.push_back("invalid projection shape/bytes at " + linear.source_weight_key);
      if (!keys.insert(linear.source_weight_key).second) errors.push_back("duplicate source projection key: " + linear.source_weight_key);
      if (linear.has_bias) errors.push_back("unexpected Linear bias: " + linear.source_weight_key);
    }
    if (expected == LayerType::kFullAttention &&
        (layer.attention.query_heads != 8 || layer.attention.kv_heads != 2 ||
         layer.attention.query_projection_width != 4096 || layer.attention.rotary_dim != 64)) {
      errors.push_back("full-attention head/rotary contract mismatch at " + std::to_string(i));
    }
    if (expected == LayerType::kGdn &&
        (layer.gdn.convolution_kernel != 4 || layer.gdn.convolution_history_slots != 4 || layer.gdn.value_heads != 16)) {
      errors.push_back("GDN state/convolution contract mismatch at " + std::to_string(i));
    }
  }
  if (linear_count != 186) errors.push_back("expected 186 layer Linear specs");
  return errors;
}

const char* ToString(LayerType value) {
  return value == LayerType::kGdn ? "GDN" : "FA";
}

const char* ToString(DataType value) {
  switch (value) {
    case DataType::kBFloat16: return "BF16";
    case DataType::kFloat16: return "FP16";
    case DataType::kFloat32: return "FP32";
  }
  return "UNKNOWN";
}

}  // namespace qwen35
}  // namespace models
