#pragma once

#include <cstddef>
#include <limits>

namespace bq54 {

struct FaultPublicationEvidence {
  std::size_t expected_published_count;
  std::size_t published_count_before;
  std::size_t published_count_after;
  std::size_t timestamp_count_before;
  std::size_t timestamp_count_after;
  bool generated_ids_unchanged;
  bool id_timestamps_unchanged;
  bool language_ids_unchanged;
  bool language_records_unchanged;
  bool id_receiver_unchanged;
  bool pending_head_state_unchanged;
};

inline bool FaultAttemptRemainedUnpublished(const FaultPublicationEvidence& evidence) {
  const bool expected_pre_state =
      evidence.expected_published_count != std::numeric_limits<std::size_t>::max() &&
      evidence.published_count_before == evidence.expected_published_count &&
      evidence.published_count_after == evidence.expected_published_count &&
      evidence.timestamp_count_before == evidence.expected_published_count &&
      evidence.timestamp_count_after == evidence.expected_published_count;
  return expected_pre_state && evidence.generated_ids_unchanged &&
      evidence.id_timestamps_unchanged && evidence.language_ids_unchanged &&
      evidence.language_records_unchanged && evidence.id_receiver_unchanged &&
      evidence.pending_head_state_unchanged;
}

}  // namespace bq54
