#include "../../models/qwen35_v04/bq57_profile.h"
#include "language_output.h"

#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace runtime {
namespace qwen35_v04 {
namespace {
using Clock = std::chrono::steady_clock;
inline double ElapsedMs(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}
void RequireFinite(float value, const char* what) {
  if (!std::isfinite(value)) throw std::runtime_error(std::string("non-finite ") + what);
}
}  // namespace

std::vector<float> FinalNorm(const float* hidden, const float* norm_weight,
                             std::size_t width, float epsilon, bool norm_weight_prevalidated) {
  if (hidden == nullptr || norm_weight == nullptr || width == 0 ||
      !std::isfinite(epsilon) || epsilon <= 0.0f)
    throw std::invalid_argument("invalid final RMSNorm inputs or epsilon");
  float square_sum = 0.0f;
  for (std::size_t i = 0; i < width; ++i) {
    RequireFinite(hidden[i], "final hidden");
    if (!norm_weight_prevalidated) RequireFinite(norm_weight[i], "final norm weight");
    square_sum += hidden[i] * hidden[i];
  }
  RequireFinite(square_sum, "final RMSNorm square sum");
  const float inverse_rms = 1.0f / std::sqrt(square_sum / static_cast<float>(width) + epsilon);
  std::vector<float> result(width);
  for (std::size_t i = 0; i < width; ++i) {
    // Preserve Qwen's checkpoint convention and operation order: (x / rms) * (1 + w).
    result[i] = (hidden[i] * inverse_rms) * (1.0f + norm_weight[i]);
    RequireFinite(result[i], "final normalized hidden");
  }
  return result;
}

std::vector<float> FullVocabularyLogits(const float* normalized_hidden,
                                        const float* shared_embedding,
                                        std::size_t vocabulary,
                                        std::size_t width) {
  if (normalized_hidden == nullptr || shared_embedding == nullptr || vocabulary == 0 || width == 0)
    throw std::invalid_argument("invalid full-vocabulary head inputs");
  for (std::size_t i = 0; i < width; ++i) RequireFinite(normalized_hidden[i], "head input");
  std::vector<float> logits(vocabulary);
  for (std::size_t token = 0; token < vocabulary; ++token) {
    const float* row = shared_embedding + token * width;
    float sum = 0.0f;
    for (std::size_t k = 0; k < width; ++k) {
      sum += normalized_hidden[k] * row[k];
    }
    RequireFinite(sum, "full-vocabulary logit");
    logits[token] = sum;
  }
  return logits;
}

void ValidateSharedEmbedding(const float* shared_embedding, std::size_t element_count) {
  if (shared_embedding == nullptr || element_count == 0)
    throw std::invalid_argument("invalid shared embedding validation input");
  for (std::size_t i = 0; i < element_count; ++i)
    RequireFinite(shared_embedding[i], "shared embedding weight");
}

std::int64_t GreedyArgmax(const float* logits, std::size_t vocabulary,
                          float* top_logit, float* runner_up_logit,
                          bool logits_prevalidated) {
  if (logits == nullptr || vocabulary == 0) throw std::invalid_argument("invalid argmax inputs");
  float best = -std::numeric_limits<float>::infinity();
  float second = -std::numeric_limits<float>::infinity();
  std::size_t best_id = 0;
  for (std::size_t token = 0; token < vocabulary; ++token) {
    const float value = logits[token];
    if (!logits_prevalidated) RequireFinite(value, "argmax input");
    if (value > best) {
      second = best;
      best = value;
      best_id = token;
    } else if (value > second) {
      second = value;
    }
  }
  if (top_logit != nullptr) *top_logit = best;
  if (runner_up_logit != nullptr) *runner_up_logit = second;
  return static_cast<std::int64_t>(best_id);
}

bool ShouldStopGreedyAfterSelection(std::int64_t token_id, std::size_t selected_count,
                                    std::size_t max_new_tokens,
                                    const std::set<std::int64_t>& stopset) {
  if (max_new_tokens == 0 || selected_count == 0 || selected_count > max_new_tokens)
    throw std::invalid_argument("invalid greedy controller count or cap");
  return stopset.count(token_id) != 0 || selected_count == max_new_tokens;
}

LanguageOutput EvaluateLanguageOutput(const float* hidden, const float* norm_weight,
                                      const float* shared_embedding,
                                      std::size_t vocabulary, std::size_t width,
                                      float epsilon, bool collect_component_timing,
                                      HeadBackend* head_backend,
                                      bool norm_weight_prevalidated,
                                      bool logits_prevalidated) {
  LanguageOutput result;
  Clock::time_point start{}, end{};
  if (collect_component_timing) start = Clock::now();
  { bq57profile::Scope scope("head_final_norm",-1,-1); result.normalized_hidden = FinalNorm(hidden, norm_weight, width, epsilon, norm_weight_prevalidated); }
  if (collect_component_timing) {
    end = Clock::now();
    result.norm_ms = ElapsedMs(start, end);
    start = Clock::now();
  }
  result.logits = head_backend == nullptr
      ? FullVocabularyLogits(result.normalized_hidden.data(), shared_embedding, vocabulary, width)
      : head_backend->Compute(result.normalized_hidden.data(), vocabulary, width);
  if (result.logits.size() != vocabulary)
    throw std::runtime_error("language head backend returned an incomplete vocabulary");
  if (collect_component_timing) {
    end = Clock::now();
    result.head_ms = ElapsedMs(start, end);
    start = Clock::now();
  }
  { bq57profile::Scope scope("head_argmax",-1,-1); result.token_id = GreedyArgmax(result.logits.data(), result.logits.size(),
                                 &result.top_logit, &result.runner_up_logit,
                                 logits_prevalidated); }
  if (collect_component_timing) {
    end = Clock::now();
    result.argmax_ms = ElapsedMs(start, end);
  }
  return result;
}

}  // namespace qwen35_v04
}  // namespace runtime
