#pragma once

#include "../../models/qwen35/model_spec.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace runtime {
namespace qwen35_v04 {

struct LayerRequestState {
  std::size_t layer_index = 0;
  models::qwen35::LayerType layer_type = models::qwen35::LayerType::kGdn;
  std::size_t valid_tokens = 0;
  std::vector<float> convolution_history;  // [1,6144,4]
  std::vector<float> recurrent_matrix;     // [1,16,128,128]
  std::vector<float> keys;                 // [capacity,2,256]
  std::vector<float> values;               // [capacity,2,256]
};

struct StateSnapshot {
  std::size_t committed_tokens = 0;
  std::uint64_t generation = 0;
  std::vector<std::size_t> active_layers;
  std::vector<LayerRequestState> layers;
};

class RequestState {
 private:
  struct OverlapContext { std::uint64_t next_epoch = 0, generation = 0; bool sealed = false, receipt_issued = false; };
 public:
  class Transaction;

  explicit RequestState(std::vector<std::size_t> active_layers = {0}, std::size_t capacity = 256);
  ~RequestState();
  RequestState(const RequestState&) = delete;
  RequestState& operator=(const RequestState&) = delete;

  Transaction BeginTransaction(std::size_t expected_position, std::size_t pending_tokens = 1);
  StateSnapshot Snapshot() const;
  void Reset();
  void Close();
  std::size_t position() const { return committed_tokens_; }
  std::size_t capacity() const { return capacity_; }
  std::uint64_t generation() const { return generation_; }
  std::uint64_t transaction_epoch() const { return overlap_ ? overlap_->next_epoch : 0; }
  bool closed() const { return closed_; }
  const std::vector<std::size_t>& active_layers() const { return active_layers_; }

 private:
  friend class Transaction;
#ifdef BQ627_STATE_TESTING
  friend struct BQ627EpochTestAccess;
#endif
  static std::vector<std::size_t> ValidateActive(std::vector<std::size_t> active);
  std::vector<LayerRequestState> MakeInitialLayers() const;

  std::vector<std::size_t> active_layers_;
  std::size_t capacity_;
  std::size_t committed_tokens_ = 0;
  std::uint64_t generation_ = 0;
  bool transaction_active_ = false;
  bool closed_ = false;
  std::shared_ptr<int> lifetime_token_ = std::make_shared<int>(0);
  std::vector<LayerRequestState> layers_;
  std::vector<LayerRequestState> spare_layers_;
  bool reuse_private_ = false;
  std::unique_ptr<OverlapContext> overlap_;
};

class RequestState::Transaction {
 public:
  Transaction(RequestState* owner, std::size_t expected_position, std::size_t pending_tokens);
  ~Transaction();
  Transaction(Transaction&& other);
  Transaction& operator=(Transaction&&) = delete;
  Transaction(const Transaction&) = delete;
  Transaction& operator=(const Transaction&) = delete;

  class ValidationReceipt {
   public:
    ValidationReceipt(ValidationReceipt&& other) noexcept;
    ValidationReceipt(const ValidationReceipt&) = delete;
    ValidationReceipt& operator=(const ValidationReceipt&) = delete;
   private:
    friend class Transaction;
    explicit ValidationReceipt(const Transaction& tx);
    RequestState* owner_;
    const Transaction* transaction_;
    std::weak_ptr<int> lifetime_;
    std::uint64_t generation_, epoch_;
    std::size_t position_, pending_;
  };
  void SealForValidation();
  ValidationReceipt ValidatePendingReadOnly() const;
  void CommitValidated(ValidationReceipt&& receipt);
  LayerRequestState& Layer(std::size_t layer_index);
  const LayerRequestState& ReadLayer(std::size_t layer_index) const;
  void Commit();
  void Rollback();
  bool active() const { return active_; }
  bool owns_private_state() const;
  std::uint64_t epoch() const { return epoch_; }
  std::size_t expected_position() const { return expected_position_; }
  std::size_t pending_tokens() const { return pending_tokens_; }

 private:
  std::size_t FindLayer(std::size_t layer_index) const;

  RequestState* owner_ = nullptr;
  std::weak_ptr<int> lifetime_token_;
  std::size_t expected_position_ = 0;
  std::size_t pending_tokens_ = 0;
  std::uint8_t active_ = 0;  // 0 inactive, 1 active, 2 sealed
  bool reuse_private_ = false;
  std::vector<bool> touched_;
  std::vector<LayerRequestState> shadow_layers_;
  std::uint64_t epoch_ = 0;
};

}  // namespace qwen35_v04
}  // namespace runtime
