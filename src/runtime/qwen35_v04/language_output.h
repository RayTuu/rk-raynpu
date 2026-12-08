#ifndef RKN_VLM_RUNTIME_QWEN35_V04_LANGUAGE_OUTPUT_H_
#define RKN_VLM_RUNTIME_QWEN35_V04_LANGUAGE_OUTPUT_H_

#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace runtime {
namespace qwen35_v04 {

struct LanguageOutput {
  std::vector<float> normalized_hidden;
  std::vector<float> logits;
  std::int64_t token_id = -1;
  float top_logit = 0.0f;
  float runner_up_logit = 0.0f;
  double norm_ms = 0.0;
  double head_ms = 0.0;
  double argmax_ms = 0.0;
};

// Optional Engine-owned replacement for the full-vocabulary projection.
// A null provider keeps the original CPU implementation and its byte-level
// operation order. Implementations must return an owning FP32 logits vector.
class HeadBackend {
 public:
  virtual ~HeadBackend() = default;
  virtual std::vector<float> Compute(const float* normalized_hidden,
                                    std::size_t vocabulary,
                                    std::size_t width) = 0;
  virtual const char* Name() const noexcept = 0;
};

// Qwen final RMSNorm: normalize first, then multiply by (1 + checkpoint weight).
std::vector<float> FinalNorm(const float* hidden, const float* norm_weight,
                             std::size_t width, float epsilon = 1.0e-6f,
                             bool norm_weight_prevalidated = false);

// Reads the shared FP32 embedding in its original [vocabulary, hidden] row-major
// layout. It does not create a transposed or duplicated copy of the ~1 GiB table.
std::vector<float> FullVocabularyLogits(const float* normalized_hidden,
                                        const float* shared_embedding,
                                        std::size_t vocabulary,
                                        std::size_t width);

// Run once when the shared table is loaded, outside each per-token timed step.
void ValidateSharedEmbedding(const float* shared_embedding, std::size_t element_count);

// Exact complete-vocabulary argmax. Ascending IDs plus strict '>' preserves the
// smallest token ID on an exact tie.
std::int64_t GreedyArgmax(const float* logits, std::size_t vocabulary,
                          float* top_logit = nullptr,
                          float* runner_up_logit = nullptr,
                          bool logits_prevalidated = false);

bool ShouldStopGreedyAfterSelection(std::int64_t token_id, std::size_t selected_count,
                                    std::size_t max_new_tokens,
                                    const std::set<std::int64_t>& stopset);

LanguageOutput EvaluateLanguageOutput(const float* hidden, const float* norm_weight,
                                      const float* shared_embedding,
                                      std::size_t vocabulary, std::size_t width,
                                      float epsilon = 1.0e-6f,
                                      bool collect_component_timing = true,
                                      HeadBackend* head_backend = nullptr,
                                      bool norm_weight_prevalidated = false,
                                      bool logits_prevalidated = false);

}  // namespace qwen35_v04
}  // namespace runtime

#endif  // RKN_VLM_RUNTIME_QWEN35_V04_LANGUAGE_OUTPUT_H_
