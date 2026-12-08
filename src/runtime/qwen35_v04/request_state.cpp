#include <limits>
#include "request_state.h"
#include "../../models/qwen35_v04/bq57_profile.h"
#include "../../models/qwen35_v04/bq510_options.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace runtime {
namespace qwen35_v04 {
namespace {

std::size_t ValidateCapacity(std::size_t capacity) {
  if (capacity == 0 || capacity > 256) throw std::invalid_argument("request capacity must be in [1,256]");
  return capacity;
}

models::qwen35::LayerType LayerTypeFor(std::size_t layer) {
  if (layer >= 24) throw std::out_of_range("Qwen layer index outside [0,23]");
  return layer % 4 == 3 ? models::qwen35::LayerType::kFullAttention : models::qwen35::LayerType::kGdn;
}

void RequireFinite(const std::vector<float>& values, const char* field) {
  std::size_t i = 0;
  if (bq510::options.state_scan_blocked) {
    for (; i + 8 <= values.size(); i += 8) {
      std::uint32_t all = 0;
      for (std::size_t j = 0; j < 8; ++j) {
        std::uint32_t bits; std::memcpy(&bits, &values[i+j], sizeof(bits));
        all |= (bits & 0x7f800000u) == 0x7f800000u;
      }
      if (all) break;
    }
  }
  for (; i < values.size(); ++i) {
    if (!std::isfinite(values[i])) {
      throw std::domain_error(std::string("nonfinite pending state: ") + field + " index=" + std::to_string(i));
    }
  }
}

bool SamePrefix(const std::vector<float>& before, const std::vector<float>& after, std::size_t count) {
  if (before.size() < count || after.size() < count) return false;
  return std::memcmp(before.data(), after.data(), count * sizeof(float)) == 0;
}

void ZeroLayer(LayerRequestState* layer) {
  std::fill(layer->convolution_history.begin(), layer->convolution_history.end(), 0.0f);
  std::fill(layer->recurrent_matrix.begin(), layer->recurrent_matrix.end(), 0.0f);
  std::fill(layer->keys.begin(), layer->keys.end(), 0.0f);
  std::fill(layer->values.begin(), layer->values.end(), 0.0f);
  layer->valid_tokens = 0;
}

void ValidateLayerShape(const LayerRequestState& layer, std::size_t capacity) {
  if (layer.layer_type == models::qwen35::LayerType::kGdn) {
    if (layer.convolution_history.size() != 1u * 6144u * 4u ||
        layer.recurrent_matrix.size() != 1u * 16u * 128u * 128u ||
        !layer.keys.empty() || !layer.values.empty()) {
      throw std::logic_error("GDN state shape/dtype contract mismatch");
    }
    RequireFinite(layer.convolution_history, "GDN convolution_history");
    RequireFinite(layer.recurrent_matrix, "GDN recurrent_matrix");
  } else {
    const std::size_t cache_size = capacity * 2u * 256u;
    if (layer.keys.size() != cache_size || layer.values.size() != cache_size ||
        !layer.convolution_history.empty() || !layer.recurrent_matrix.empty()) {
      throw std::logic_error("FA state shape/dtype contract mismatch");
    }
    RequireFinite(layer.keys, "FA keys");
    RequireFinite(layer.values, "FA values");
  }
}

}  // namespace

std::vector<std::size_t> RequestState::ValidateActive(std::vector<std::size_t> active) {
  if (active.empty()) throw std::invalid_argument("active layer set must not be empty");
  std::sort(active.begin(), active.end());
  if (std::adjacent_find(active.begin(), active.end()) != active.end()) {
    throw std::invalid_argument("duplicate active Qwen layer index");
  }
  for (std::size_t layer : active) (void)LayerTypeFor(layer);
  return active;
}

std::vector<LayerRequestState> RequestState::MakeInitialLayers() const {
  std::vector<LayerRequestState> layers;
  layers.reserve(active_layers_.size());
  for (std::size_t index : active_layers_) {
    LayerRequestState layer;
    layer.layer_index = index;
    layer.layer_type = LayerTypeFor(index);
    if (layer.layer_type == models::qwen35::LayerType::kGdn) {
      layer.convolution_history.assign(1u * 6144u * 4u, 0.0f);
      layer.recurrent_matrix.assign(1u * 16u * 128u * 128u, 0.0f);
    } else {
      layer.keys.assign(capacity_ * 2u * 256u, 0.0f);
      layer.values.assign(capacity_ * 2u * 256u, 0.0f);
    }
    layers.push_back(std::move(layer));
  }
  return layers;
}

RequestState::RequestState(std::vector<std::size_t> active_layers, std::size_t capacity)
    : active_layers_(ValidateActive(std::move(active_layers))), capacity_(ValidateCapacity(capacity)) {
  layers_ = MakeInitialLayers();
  reuse_private_ = bq510::options.state_reuse;
  if (reuse_private_) spare_layers_ = MakeInitialLayers();
}

RequestState::~RequestState() {
  // Destruction is permitted only after all transaction readers have drained.
  // Explicit Close still rejects a sealed transaction. Invalidate outstanding
  // receipts before cleanup so a transaction surviving its owner cannot use it.
  lifetime_token_.reset();
  if (overlap_) overlap_->sealed = false;
  try { Close(); } catch (...) { /* Destructors must not throw. */ }
}

RequestState::Transaction RequestState::BeginTransaction(std::size_t expected_position,
                                                         std::size_t pending_tokens) {
  if (closed_) throw std::logic_error("request state is closed");
  if (transaction_active_) throw std::logic_error("nested request transaction");
  if (expected_position != committed_tokens_) throw std::invalid_argument("request position mismatch");
  if (pending_tokens == 0) throw std::invalid_argument("transaction must include at least one token");
  if (pending_tokens > capacity_ - committed_tokens_) throw std::overflow_error("request capacity exceeded");
  Transaction transaction(this, expected_position, pending_tokens);
  transaction_active_ = true;
  return transaction;
}

StateSnapshot RequestState::Snapshot() const {
  if (closed_) throw std::logic_error("request state is closed");
  StateSnapshot snapshot;
  snapshot.committed_tokens = committed_tokens_;
  snapshot.generation = generation_;
  snapshot.active_layers = active_layers_;
  snapshot.layers = layers_;
  return snapshot;
}

void RequestState::Reset() {
  if (closed_) throw std::logic_error("request state is closed");
  if (transaction_active_) throw std::logic_error("cannot reset with an active transaction");
  bq57profile::Scope scope("state_reset", -1, static_cast<int>(committed_tokens_));
  for (LayerRequestState& layer : layers_) ZeroLayer(&layer);
  committed_tokens_ = 0;
  ++generation_;
}

void RequestState::Close() {
  if (closed_) return;
  if (overlap_ && overlap_->sealed) throw std::logic_error("cannot close while validation is sealed");
  transaction_active_ = false;
  layers_.clear();
  layers_.shrink_to_fit();
  spare_layers_.clear();
  spare_layers_.shrink_to_fit();
  committed_tokens_ = 0;
  closed_ = true;
  ++generation_;
  lifetime_token_.reset();
}

RequestState::Transaction::Transaction(RequestState* owner, std::size_t expected_position,
                                       std::size_t pending_tokens)
    : owner_(owner), lifetime_token_(owner->lifetime_token_), expected_position_(expected_position),
      pending_tokens_(pending_tokens), active_(true), reuse_private_(owner->reuse_private_), touched_(owner->layers_.size(), false) {
  bq57profile::Scope scope("state_begin_copy_allocate", -1, static_cast<int>(expected_position));
  if (reuse_private_) {
    shadow_layers_.swap(owner->spare_layers_);
    try { shadow_layers_ = owner->layers_; }
    catch (...) { shadow_layers_.swap(owner->spare_layers_); throw; }
  } else shadow_layers_ = owner->layers_;
}

RequestState::Transaction::~Transaction() { Rollback(); }

RequestState::Transaction::Transaction(Transaction&& other)
    : owner_([&other]() { if (other.active_ == 2) throw std::logic_error("cannot move sealed transaction"); return other.owner_; }()), lifetime_token_(std::move(other.lifetime_token_)),
      expected_position_(other.expected_position_), pending_tokens_(other.pending_tokens_),
      active_(other.active_), reuse_private_(other.reuse_private_), touched_(std::move(other.touched_)), shadow_layers_(std::move(other.shadow_layers_)) {
  other.owner_ = nullptr;
  other.active_ = false;
}

bool RequestState::Transaction::owns_private_state() const {
  return reuse_private_ && active_ && owner_ && !lifetime_token_.expired() &&
         !owner_->closed_ && owner_->transaction_active_;
}

std::size_t RequestState::Transaction::FindLayer(std::size_t layer_index) const {
  for (std::size_t i = 0; i < shadow_layers_.size(); ++i) {
    if (shadow_layers_[i].layer_index == layer_index) return i;
  }
  throw std::out_of_range("layer is not in this request's active layer set");
}

LayerRequestState& RequestState::Transaction::Layer(std::size_t layer_index) {
  if (!active_ || owner_ == nullptr) throw std::logic_error("transaction is not active");
  if (lifetime_token_.expired()) throw std::logic_error("request state no longer exists");
  if (owner_->closed_ || !owner_->transaction_active_) throw std::logic_error("request no longer accepts this transaction");
  if (active_ == 2) throw std::logic_error("transaction is sealed");
  const std::size_t index = FindLayer(layer_index);
  touched_[index] = true;
  return shadow_layers_[index];
}

const LayerRequestState& RequestState::Transaction::ReadLayer(std::size_t layer_index) const {
  if (!active_ || owner_ == nullptr) throw std::logic_error("transaction is not active");
  if (lifetime_token_.expired()) throw std::logic_error("request state no longer exists");
  if (owner_->closed_ || !owner_->transaction_active_) throw std::logic_error("request no longer accepts this transaction");
  return shadow_layers_[FindLayer(layer_index)];
}

void RequestState::Transaction::Commit() {
  if (active_ == 2) throw std::logic_error("cannot serial commit sealed transaction");
  if (!active_ || owner_ == nullptr) throw std::logic_error("transaction is not active");
  if (lifetime_token_.expired()) throw std::logic_error("request state no longer exists");
  if (owner_->closed_ || !owner_->transaction_active_) throw std::logic_error("request no longer accepts this transaction");
  if (owner_->committed_tokens_ != expected_position_) throw std::logic_error("committed position changed during transaction");
  if (!std::all_of(touched_.begin(), touched_.end(), [](bool value) { return value; })) {
    throw std::logic_error("every active layer must be staged before commit");
  }
  bq57profile::Scope commit_scope("state_commit", -1, static_cast<int>(expected_position_));
  const std::size_t new_position = expected_position_ + pending_tokens_;
  for (std::size_t i = 0; i < shadow_layers_.size(); ++i) {
    LayerRequestState& pending = shadow_layers_[i];
    const LayerRequestState& before = owner_->layers_[i];
    if (pending.layer_index != before.layer_index || pending.layer_type != before.layer_type ||
        pending.layer_type != LayerTypeFor(pending.layer_index)) {
      throw std::logic_error("pending layer identity/type changed");
    }
    { bq57profile::Scope scope("state_validate_shape_finite", static_cast<int>(pending.layer_index), static_cast<int>(expected_position_));
      ValidateLayerShape(pending, owner_->capacity_); }
    if (pending.valid_tokens != before.valid_tokens) throw std::logic_error("pending valid-token count changed outside commit");
    if (pending.layer_type == models::qwen35::LayerType::kFullAttention) {
      bq57profile::Scope scope("state_fa_prefix", static_cast<int>(pending.layer_index), static_cast<int>(expected_position_));
      const std::size_t prefix_count = expected_position_ * 2u * 256u;
      if (!SamePrefix(before.keys, pending.keys, prefix_count) ||
          !SamePrefix(before.values, pending.values, prefix_count)) {
        throw std::logic_error("FA committed KV prefix was modified");
      }
    }
  }
  for (LayerRequestState& pending : shadow_layers_) pending.valid_tokens = new_position;
  owner_->layers_.swap(shadow_layers_);
  if (reuse_private_) owner_->spare_layers_.swap(shadow_layers_);
  owner_->committed_tokens_ = new_position;
  owner_->transaction_active_ = false;
  active_ = false;
  owner_ = nullptr;
}

RequestState::Transaction::ValidationReceipt::ValidationReceipt(const Transaction& tx)
    : owner_(tx.owner_), transaction_(&tx), lifetime_(tx.lifetime_token_), generation_(tx.owner_->overlap_->generation), epoch_(tx.epoch_),
      position_(tx.expected_position_), pending_(tx.pending_tokens_) {}
RequestState::Transaction::ValidationReceipt::ValidationReceipt(ValidationReceipt&& other) noexcept
    : owner_(other.owner_), transaction_(other.transaction_), lifetime_(std::move(other.lifetime_)), generation_(other.generation_),
      epoch_(other.epoch_), position_(other.position_), pending_(other.pending_) {
  other.owner_ = nullptr; other.transaction_ = nullptr;
}
void RequestState::Transaction::SealForValidation() {
  if (!active_ || !owner_ || lifetime_token_.expired() || owner_->closed_ ||
      !owner_->transaction_active_ || owner_->committed_tokens_ != expected_position_ || active_ == 2)
    throw std::logic_error("cannot seal transaction");
  if (!std::all_of(touched_.begin(), touched_.end(), [](bool value) { return value; }))
    throw std::logic_error("every active layer must be staged before commit");
  if (!owner_->overlap_) owner_->overlap_.reset(new RequestState::OverlapContext());
  if (owner_->overlap_->next_epoch == std::numeric_limits<std::uint64_t>::max())
    throw std::overflow_error("overlap epoch exhausted");
  owner_->overlap_->generation = owner_->generation_;
  epoch_ = ++owner_->overlap_->next_epoch;
  owner_->overlap_->receipt_issued = false;
  owner_->overlap_->sealed = true;
  active_ = 2;
}
RequestState::Transaction::ValidationReceipt RequestState::Transaction::ValidatePendingReadOnly() const {
  if (active_ != 2 || !owner_ || lifetime_token_.expired() || owner_->closed_ || !owner_->overlap_ ||
      !owner_->transaction_active_ || owner_->generation_ != owner_->overlap_->generation ||
      owner_->committed_tokens_ != expected_position_)
    throw std::logic_error("invalid sealed transaction");
  for (std::size_t i = 0; i < shadow_layers_.size(); ++i) {
    const LayerRequestState& pending = shadow_layers_[i];
    const LayerRequestState& before = owner_->layers_[i];
    if (pending.layer_index != before.layer_index || pending.layer_type != before.layer_type ||
        pending.layer_type != LayerTypeFor(pending.layer_index)) {
      throw std::logic_error("pending layer identity/type changed");
    }
    ValidateLayerShape(pending, owner_->capacity_);
    if (pending.valid_tokens != before.valid_tokens) throw std::logic_error("pending valid-token count changed outside commit");
    if (pending.layer_type == models::qwen35::LayerType::kFullAttention) {
      const std::size_t prefix_count = expected_position_ * 2u * 256u;
      if (!SamePrefix(before.keys, pending.keys, prefix_count) ||
          !SamePrefix(before.values, pending.values, prefix_count)) {
        throw std::logic_error("FA committed KV prefix was modified");
      }
    }
  }
  if (owner_->overlap_->receipt_issued) throw std::logic_error("validation receipt already issued");
  owner_->overlap_->receipt_issued = true;
  return ValidationReceipt(*this);
}
void RequestState::Transaction::CommitValidated(ValidationReceipt&& receipt) {
  if (active_ != 2 || !owner_ || lifetime_token_.expired() || owner_->closed_ || !owner_->overlap_ ||
      !owner_->transaction_active_ || owner_->generation_ != owner_->overlap_->generation ||
      owner_->committed_tokens_ != expected_position_ || receipt.owner_ != owner_ ||
      receipt.transaction_ != this || receipt.lifetime_.expired() ||
      receipt.lifetime_.lock() != lifetime_token_.lock() || receipt.generation_ != owner_->overlap_->generation || receipt.epoch_ != epoch_ ||
      receipt.position_ != expected_position_ || receipt.pending_ != pending_tokens_)
    throw std::logic_error("invalid or stale validation receipt");
  receipt.owner_ = nullptr; receipt.transaction_ = nullptr;
  owner_->overlap_->sealed = false;
  const std::size_t new_position = expected_position_ + pending_tokens_;
  for (LayerRequestState& pending : shadow_layers_) pending.valid_tokens = new_position;
  owner_->layers_.swap(shadow_layers_);
  if (reuse_private_) owner_->spare_layers_.swap(shadow_layers_);
  owner_->committed_tokens_ = new_position;
  owner_->transaction_active_ = false;
  active_ = false;
  owner_ = nullptr;
}

void RequestState::Transaction::Rollback() {
  if (!active_) return;
  if (owner_ != nullptr && !lifetime_token_.expired()) {
    if (owner_->overlap_) owner_->overlap_->sealed = false;
    owner_->transaction_active_ = false;
    if (reuse_private_) owner_->spare_layers_.swap(shadow_layers_);
  }
  shadow_layers_.clear();
  active_ = false;
  owner_ = nullptr;
  lifetime_token_.reset();
}

}  // namespace qwen35_v04
}  // namespace runtime
