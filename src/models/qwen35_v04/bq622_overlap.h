#pragma once
#include "bq58_head_shards.h"
#include "../../runtime/qwen35_v04/request_state.h"
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>
namespace bq622 {
extern bool overlap_decode;
extern bool repeat_audit;
void ParseConfiguration();
class ReceiptSlot {
  using Transaction=runtime::qwen35_v04::RequestState::Transaction;
  using Receipt=Transaction::ValidationReceipt;
 public:
  explicit ReceiptSlot(Transaction& tx) : tx_(tx) {}
  ReceiptSlot(const ReceiptSlot&)=delete;
  ReceiptSlot& operator=(const ReceiptSlot&)=delete;
  ~ReceiptSlot() { if (valid_) ptr()->~Receipt(); }
  void Validate() {
    if (valid_) throw std::logic_error("receipt slot already occupied");
    new (&storage_) Receipt(tx_.ValidatePendingReadOnly());
    valid_=true;
  }
  void Commit() {
    if (!valid_) throw std::logic_error("receipt slot empty");
    tx_.CommitValidated(std::move(*ptr()));
    ptr()->~Receipt();valid_=false;
  }
 private:
  Receipt* ptr() { return reinterpret_cast<Receipt*>(&storage_); }
  Transaction& tx_;
  typename std::aligned_storage<sizeof(Receipt),alignof(Receipt)>::type storage_;
  bool valid_=false;
};
class OverlapAdapter final : public runtime::qwen35_v04::HeadBackend {
 public:
  OverlapAdapter(bq58::ShardedLanguageHeadBackend& head, ReceiptSlot& slot) : head_(head),slot_(slot) {}
  std::vector<float> Compute(const float* input,std::size_t vocab,std::size_t width) override {
    return head_.ComputeWithValidation(input,vocab,width,&slot_,&Validate);
  }
  const char* Name() const noexcept override { return head_.Name(); }
 private:
  static void Validate(void* p) { static_cast<ReceiptSlot*>(p)->Validate(); }
  bq58::ShardedLanguageHeadBackend& head_;
  ReceiptSlot& slot_;
};
class AuditOverlapAdapter final : public runtime::qwen35_v04::HeadBackend {
 public:
  AuditOverlapAdapter(bq58::ShardedLanguageHeadBackend& head,ReceiptSlot& slot) : head_(head),slot_(slot) {}
  std::vector<float> Compute(const float* input,std::size_t vocab,std::size_t width) override {
    return head_.ComputeWithValidationAudit(input,vocab,width,&slot_,&Validate);
  }
  const char* Name() const noexcept override { return head_.Name(); }
 private:
  static void Validate(void* p) { static_cast<ReceiptSlot*>(p)->Validate(); }
  bq58::ShardedLanguageHeadBackend& head_;
  ReceiptSlot& slot_;
};

}
