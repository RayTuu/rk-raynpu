#include "bq58_head_shards.h"
#include <array>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <exception>
namespace bq58 {
struct ShardedLanguageHeadBackend::OverlapJob {
  Job head;
  void* payload;
  ValidateFn validate;
  std::array<std::exception_ptr,3> head_errors{};
  std::exception_ptr validation_error;
};
void ShardedLanguageHeadBackend::RunOverlapLane(void* ptr, int lane) {
  auto& job=*static_cast<OverlapJob*>(ptr);
  if (lane==3) {
    try { job.validate(job.payload); } catch (...) { job.validation_error=std::current_exception(); throw; }
    return;
  }
  try { RunLane(&job.head,lane); }
  catch (...) { job.head_errors.at(static_cast<std::size_t>(lane))=std::current_exception(); throw; }
}
struct ShardedLanguageHeadBackend::AuditOverlapJob {
  OverlapJob work;
  std::mutex mutex;
  std::condition_variable cv;
  bool head_ready=false, validator_done=false;
  AuditOverlapJob(Job head,void* payload,ValidateFn validate)
      : work{head,payload,validate,{},{}} {}
};
void ShardedLanguageHeadBackend::RunAuditOverlapLane(void* ptr,int lane) {
  auto& audit=*static_cast<AuditOverlapJob*>(ptr);
  if (lane==3) {
    {
      std::unique_lock<std::mutex> lock(audit.mutex);
      if (!audit.cv.wait_for(lock,std::chrono::seconds(5),[&]{return audit.head_ready;}))
        throw std::runtime_error("BQ622 validation barrier timeout");
    }
    try { RunOverlapLane(&audit.work,lane); }
    catch (...) {
      std::lock_guard<std::mutex> lock(audit.mutex);
      audit.validator_done=true; audit.cv.notify_all(); throw;
    }
    std::lock_guard<std::mutex> lock(audit.mutex);
    audit.validator_done=true; audit.cv.notify_all(); return;
  }
  if (lane!=1) { RunOverlapLane(&audit.work,lane); return; }
  std::exception_ptr saved;
  try { RunOverlapLane(&audit.work,lane); } catch (...) { saved=std::current_exception(); }
  {
    std::unique_lock<std::mutex> lock(audit.mutex);
    audit.head_ready=true; audit.cv.notify_all();
    if (!audit.cv.wait_for(lock,std::chrono::seconds(5),[&]{return audit.validator_done;}))
      throw std::runtime_error("BQ622 head barrier timeout");
  }
  std::fprintf(stderr,"BQ622_F4_HEAD_DRAINED_AFTER_VALIDATOR lane=1\n");
  if (saved) std::rethrow_exception(saved);
}
std::vector<float> ShardedLanguageHeadBackend::ComputeWithValidation(const float* x,std::size_t vocabulary,std::size_t width,void* payload,ValidateFn validate) {
  if (!x || vocabulary!=248320 || width!=1024) throw std::runtime_error("BQ58 head shard: logical input shape");
  if (!PackInput(x,packed_.data(),packed_.size(),false)) throw std::runtime_error("BQ58 head shard: input finite/FP16 overflow");
  if (!parallel_ || !pool_ || pool_->closed() || !payload || !validate) throw std::logic_error("BQ622 invalid overlap context");
  const std::uint64_t gen=bq57profile::mode>=2 ? ++bq57profile::generation : 0;
  OverlapJob job{{this,gen},payload,validate,{},{}};
  try { pool_->RunFourHeadValidate(&job,&RunOverlapLane); }
  catch (...) {
    if (job.validation_error && (job.head_errors[0] || job.head_errors[1] || job.head_errors[2])) {
      const auto describe=[](const char* side,const std::exception_ptr& ep) {
        if (!ep) return;
        try { std::rethrow_exception(ep); }
        catch (const std::exception& e) { std::fprintf(stderr,"BQ622_DUAL_FAILURE %s: %s\n",side,e.what()); }
        catch (...) { std::fprintf(stderr,"BQ622_DUAL_FAILURE %s: non-standard exception\n",side); }
      };
      for (const auto& e:job.head_errors) describe("head",e);
      describe("validation",job.validation_error);
    }
    if (head_fault_detected) {
      if (!FaultLeaseReleased()) throw std::runtime_error("BQ58_HEAD_FAULT_LEASE_RELEASE_FAILED");
      std::fprintf(stderr,"BQ58_HEAD_FAULT_DRAINED lane=%d stage=%d lease_release=0\n",fault_.lane,fault_.stage);
      throw std::runtime_error("BQ55_PREPARED_LINEAR_CHILD_FAULT BQ58_HEAD_FAULT_DRAINED");
    }
    throw;
  }
  std::size_t offset=0;
  for (const auto& session:sessions_) { const auto& v=session->values();std::copy(v.begin(),v.end(),full_.begin()+offset);offset+=v.size(); }
  if (offset!=vocabulary || full_.size()!=vocabulary) throw std::runtime_error("BQ58 head shard: vocabulary coverage");
  ++calls_;return full_;
}
std::vector<float> ShardedLanguageHeadBackend::ComputeWithValidationAudit(const float* x,std::size_t vocabulary,std::size_t width,void* payload,ValidateFn validate) {
  if (!x || vocabulary!=248320 || width!=1024) throw std::runtime_error("BQ58 head shard: logical input shape");
  if (!PackInput(x,packed_.data(),packed_.size(),false)) throw std::runtime_error("BQ58 head shard: input finite/FP16 overflow");
  if (!parallel_ || !pool_ || pool_->closed() || !payload || !validate) throw std::logic_error("BQ622 invalid overlap context");
  const std::uint64_t gen=bq57profile::mode>=2 ? ++bq57profile::generation : 0;
  AuditOverlapJob audit({this,gen},payload,validate);
  auto& job=audit.work;
  try { pool_->RunFourHeadValidate(&audit,&RunAuditOverlapLane); }
  catch (...) {
    if (job.validation_error && (job.head_errors[0] || job.head_errors[1] || job.head_errors[2])) {
      const auto describe=[](const char* side,const std::exception_ptr& ep) {
        if (!ep) return;
        try { std::rethrow_exception(ep); }
        catch (const std::exception& e) { std::fprintf(stderr,"BQ622_DUAL_FAILURE %s: %s\n",side,e.what()); }
        catch (...) { std::fprintf(stderr,"BQ622_DUAL_FAILURE %s: non-standard exception\n",side); }
      };
      for (const auto& e:job.head_errors) describe("head",e);
      describe("validation",job.validation_error);
    }
    if (head_fault_detected) {
      if (!FaultLeaseReleased()) throw std::runtime_error("BQ58_HEAD_FAULT_LEASE_RELEASE_FAILED");
      std::fprintf(stderr,"BQ58_HEAD_FAULT_DRAINED lane=%d stage=%d lease_release=0\n",fault_.lane,fault_.stage);
      throw std::runtime_error("BQ55_PREPARED_LINEAR_CHILD_FAULT BQ58_HEAD_FAULT_DRAINED");
    }
    throw;
  }
  std::size_t offset=0;
  for (const auto& session:sessions_) { const auto& v=session->values();std::copy(v.begin(),v.end(),full_.begin()+offset);offset+=v.size(); }
  if (offset!=vocabulary || full_.size()!=vocabulary) throw std::runtime_error("BQ58 head shard: vocabulary coverage");
  ++calls_;return full_;
}
}
