#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwen35_v04 {
namespace bq512 {

struct IdReceiverState {
  std::size_t cap = 0;
  std::size_t id_capacity_before = 0;
  std::size_t timestamp_capacity_before = 0;
  std::uintptr_t id_base_before = 0;
  std::uintptr_t timestamp_base_before = 0;
  std::size_t id_capacity_after = 0;
  std::size_t timestamp_capacity_after = 0;
  std::uintptr_t id_base_after = 0;
  std::uintptr_t timestamp_base_after = 0;
  std::size_t published_count = 0;
  bool id_storage_ready = false;
  bool timestamp_storage_ready = false;
  bool paired_lengths = false;
  bool no_growth = false;
};

inline std::uintptr_t StorageAddress(const void* pointer) {
  return reinterpret_cast<std::uintptr_t>(pointer);
}

inline IdReceiverState PrepareIdReceiver(std::vector<std::int64_t>* ids,
                                         std::vector<std::uint64_t>* timestamps,
                                         std::size_t cap) {
  IdReceiverState state;
  state.cap = cap;
  if (ids == nullptr || timestamps == nullptr || cap == 0) return state;
  ids->reserve(cap);
  ids->resize(cap, 0);
  ids->clear();
  timestamps->reserve(cap);
  timestamps->resize(cap, 0);
  timestamps->clear();
  state.id_capacity_before = ids->capacity();
  state.timestamp_capacity_before = timestamps->capacity();
  state.id_base_before = StorageAddress(ids->data());
  state.timestamp_base_before = StorageAddress(timestamps->data());
  state.id_storage_ready = ids->size() == 0 && ids->capacity() >= cap && ids->data() != nullptr;
  state.timestamp_storage_ready = timestamps->size() == 0 && timestamps->capacity() >= cap &&
                                  timestamps->data() != nullptr;
  state.paired_lengths = ids->size() == timestamps->size();
  state.no_growth = state.id_storage_ready && state.timestamp_storage_ready && state.paired_lengths;
  return state;
}

inline bool AppendPublishedIdSlot(std::vector<std::int64_t>* ids,
                                  std::vector<std::uint64_t>* timestamps,
                                  std::size_t cap, std::int64_t id,
                                  std::size_t* slot) {
  if (ids == nullptr || timestamps == nullptr || slot == nullptr || cap == 0 ||
      ids->size() >= cap || timestamps->size() != ids->size() ||
      ids->capacity() < cap || timestamps->capacity() < cap) return false;
  ids->push_back(id);
  timestamps->push_back(0);
  *slot = ids->size() - 1;
  return true;
}

inline bool SetPublishedIdTimestamp(std::vector<std::uint64_t>* timestamps,
                                    std::size_t slot, std::uint64_t timestamp) {
  if (timestamps == nullptr || slot >= timestamps->size() || timestamp == 0) return false;
  (*timestamps)[slot] = timestamp;
  return true;
}

inline IdReceiverState FinalizeIdReceiver(const IdReceiverState& initial,
                                          const std::vector<std::int64_t>& ids,
                                          const std::vector<std::uint64_t>& timestamps) {
  IdReceiverState state = initial;
  state.id_capacity_after = ids.capacity();
  state.timestamp_capacity_after = timestamps.capacity();
  state.id_base_after = StorageAddress(ids.data());
  state.timestamp_base_after = StorageAddress(timestamps.data());
  state.published_count = ids.size();
  state.paired_lengths = ids.size() == timestamps.size();
  state.no_growth = state.id_storage_ready && state.timestamp_storage_ready &&
      state.paired_lengths && ids.size() <= state.cap &&
      ids.capacity() == state.id_capacity_before &&
      timestamps.capacity() == state.timestamp_capacity_before &&
      state.id_base_after == state.id_base_before &&
      state.timestamp_base_after == state.timestamp_base_before;
  return state;
}

}  // namespace bq512
}  // namespace qwen35_v04
