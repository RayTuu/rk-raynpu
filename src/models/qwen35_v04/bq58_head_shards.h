#pragma once
#include "qwen35_block.h"
#include "bq58_options.h"
#include "bq57_profile.h"
#include "bq58_pack.h"
#include "../../runtime/qwen35_v04/language_output.h"
#include <rknn_api.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

namespace bq58 {
inline std::atomic<int>& HeadDestroyCount() { static std::atomic<int> n{0};return n; }
inline std::atomic<int>& HeadDestroySuccessCount() { static std::atomic<int> n{0};return n; }
inline std::atomic<bool>& HeadInitFaultFired() { static std::atomic<bool> f{false};return f; }
struct HeadFaultControl { std::atomic<bool> armed{false};int lane=-1, stage=0, target_position=-1, call_position=-1; };
inline void HeadRequire(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error("BQ58 head shard: " + message);
}
class HeadShardSession final {
 public:
  HeadShardSession(int lane, std::size_t width, const std::string& path) : lane_(lane), width_(width) {
    try {
      std::ifstream f(path, std::ios::binary | std::ios::ate); HeadRequire(bool(f), "open model " + path);
      const auto n = f.tellg(); HeadRequire(n > 0 && static_cast<std::uint64_t>(n) <= UINT32_MAX, "model size");
      model_.resize(static_cast<std::size_t>(n)); f.seekg(0);
      HeadRequire(bool(f.read(reinterpret_cast<char*>(model_.data()), n)), "read model " + path);
      int rc = rknn_init(&context_, model_.data(), static_cast<std::uint32_t>(model_.size()), 0, nullptr);
      HeadRequire(rc == RKNN_SUCC && context_, "init rc=" + std::to_string(rc));
      rc = rknn_set_core_mask(context_, static_cast<rknn_core_mask>(1u << lane));
      HeadRequire(rc == RKNN_SUCC, "core mask rc=" + std::to_string(rc));
      rknn_input_output_num io{}; rc=rknn_query(context_, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io));
      HeadRequire(rc == RKNN_SUCC && io.n_input == 1 && io.n_output == 1, "IO count");
      input_.index=output_.index=native_input_.index=native_output_.index=0;
      HeadRequire(rknn_query(context_, RKNN_QUERY_INPUT_ATTR, &input_, sizeof(input_)) == RKNN_SUCC, "input attr");
      HeadRequire(rknn_query(context_, RKNN_QUERY_OUTPUT_ATTR, &output_, sizeof(output_)) == RKNN_SUCC, "output attr");
      HeadRequire(rknn_query(context_, RKNN_QUERY_NATIVE_INPUT_ATTR, &native_input_, sizeof(native_input_)) == RKNN_SUCC, "native input attr");
      HeadRequire(rknn_query(context_, RKNN_QUERY_NATIVE_OUTPUT_ATTR, &native_output_, sizeof(native_output_)) == RKNN_SUCC, "native output attr");
      HeadRequire(input_.type==RKNN_TENSOR_FLOAT16 && input_.n_dims==2 && input_.dims[0]==1 && input_.dims[1]==1024 &&
                  input_.n_elems==1024 && input_.size==2048 && output_.type==RKNN_TENSOR_FLOAT16 && output_.n_dims==2 &&
                  output_.dims[0]==1 && output_.dims[1]==width && output_.n_elems==width && output_.size==width*2 &&
                  input_.size_with_stride>=input_.size && output_.size_with_stride>=output_.size, "IO shape/dtype/capacity");
      memory_rc_=rknn_query(context_, RKNN_QUERY_MEM_SIZE, &memory_, sizeof(memory_));
      values_.resize(width);
    } catch (...) { if (context_) (void)Close(); throw; }
  }
  HeadShardSession(const HeadShardSession&)=delete;
  HeadShardSession& operator=(const HeadShardSession&)=delete;
  ~HeadShardSession() { if (context_) (void)Close(); }
  void Run(const std::uint16_t* input, HeadFaultControl* fault) {
    if (!context_ || !input) throw std::runtime_error("BQ58 head shard: run without owner/input");
    rknn_input in{}; in.index=0;in.buf=const_cast<std::uint16_t*>(input);in.size=2048;
    in.type=input_.type;in.fmt=input_.fmt;in.pass_through=0;
    set_rc_=rknn_inputs_set(context_,1,&in); if (set_rc_!=RKNN_SUCC) throw std::runtime_error("BQ58 shard inputs_set rc="+std::to_string(set_rc_));
    run_rc_=rknn_run(context_,nullptr); if (run_rc_!=RKNN_SUCC) throw std::runtime_error("BQ58 shard run rc="+std::to_string(run_rc_));
    rknn_output out{};out.index=0;out.want_float=1;
    get_rc_=rknn_outputs_get(context_,1,&out,nullptr);if (get_rc_!=RKNN_SUCC) throw std::runtime_error("BQ58 shard outputs_get rc="+std::to_string(get_rc_));
    struct OutputLease {
      rknn_context context; rknn_output* output; int* rc; bool live=true;
      ~OutputLease() { if (live) *rc=rknn_outputs_release(context,1,output); }
      int Release() { if (!live) return *rc;live=false;return *rc=rknn_outputs_release(context,1,output); }
    } lease{context_,&out,&release_rc_};
    if (fault && fault->lane==lane_ && fault->target_position==fault->call_position && fault->stage==1 && fault->armed.exchange(false)) {
      head_fault_detected=true;
      throw std::runtime_error("BQ58_HEAD_FAULT_AFTER_GET_BEFORE_COPY");
    }
    const bool valid=out.buf && out.size==width_*sizeof(float);
    if (valid) std::memcpy(values_.data(),out.buf,out.size);
    lease.Release();
    if (release_rc_!=RKNN_SUCC) throw std::runtime_error("BQ58 shard outputs_release rc="+std::to_string(release_rc_));
    if (fault && fault->lane==lane_ && fault->target_position==fault->call_position && fault->stage==2 && fault->armed.exchange(false)) {
      head_fault_detected=true;
      throw std::runtime_error("BQ58_HEAD_FAULT_AFTER_COPY_BEFORE_JOIN");
    }
    if (!valid) throw std::runtime_error("BQ58 head shard: output lease size or pointer invalid");
    for (float value : values_) if (!std::isfinite(value)) throw std::runtime_error("BQ58 head shard: nonfinite output");
  }
  bool Close() noexcept { if (!context_) return destroy_rc_ == RKNN_SUCC;destroy_rc_=rknn_destroy(context_);context_=0;
    ++HeadDestroyCount();if (destroy_rc_==RKNN_SUCC) ++HeadDestroySuccessCount();return destroy_rc_==RKNN_SUCC; }
  const std::vector<float>& values() const noexcept { return values_; }
  int lane() const noexcept { return lane_; }
  std::size_t workspace_bytes() const noexcept { return values_.capacity()*sizeof(float); }
  bool last_release_ok() const noexcept { return release_rc_==RKNN_SUCC; }
  std::string StatsJson() const {
    std::ostringstream o;o << "{\"lane\":" << lane_ << ",\"mask\":" << (1u << lane_)
      << ",\"width\":" << width_ << ",\"host_model_buffer_bytes\":" << model_.capacity() << ",\"input_size\":" << input_.size
      << ",\"input_stride_size\":" << input_.size_with_stride << ",\"output_size\":" << output_.size
      << ",\"output_stride_size\":" << output_.size_with_stride << ",\"native_input_size\":" << native_input_.size_with_stride
      << ",\"native_output_size\":" << native_output_.size_with_stride << ",\"memory_query_rc\":" << memory_rc_
      << ",\"weight_bytes\":" << (memory_rc_==RKNN_SUCC ? std::to_string(memory_.total_weight_size) : "null")
      << ",\"internal_bytes\":" << (memory_rc_==RKNN_SUCC ? std::to_string(memory_.total_internal_size) : "null")
      << ",\"dma_bytes\":" << (memory_rc_==RKNN_SUCC ? std::to_string(memory_.total_dma_allocated_size) : "null")
      << ",\"destroy_rc\":" << destroy_rc_ << ",\"set_rc\":" << set_rc_ << ",\"run_rc\":" << run_rc_
      << ",\"get_rc\":" << get_rc_ << ",\"release_rc\":" << release_rc_ << '}';return o.str();
  }
 private:
  int lane_;std::size_t width_;std::vector<unsigned char> model_;rknn_context context_=0;
  rknn_tensor_attr input_{},output_{},native_input_{},native_output_{};
  std::vector<float> values_;rknn_mem_size memory_{};int memory_rc_=-1;int set_rc_=-1,run_rc_=-1,get_rc_=-1,release_rc_=-1,destroy_rc_=-1;
};
class ShardedLanguageHeadBackend final : public runtime::qwen35_v04::HeadBackend {
 public:
  ShardedLanguageHeadBackend(const std::array<std::string,3>& paths, bool parallel):parallel_(parallel),full_(248320) {
    std::fill(full_.begin(),full_.end(),0.0f);
    const std::size_t widths[]={82752,82752,82816};
    for (int i=0;i<3;++i) {
      sessions_[static_cast<std::size_t>(i)].reset(new HeadShardSession(i,widths[i],paths[static_cast<std::size_t>(i)]));
      const char* fault=std::getenv("BQ58_HEAD_INIT_FAULT");
      if (i==1 && fault && std::string(fault)=="1" && !HeadInitFaultFired().exchange(true))
        throw std::runtime_error("BQ58_HEAD_INJECTED_AFTER_SECOND_SHARD_READY");
    }
  }
  void BindWorkers(models::qwen35_v04::FixedThreeWorkerExecutor* pool) { pool_=pool; }
  void ArmFault(int lane,int stage,int position) { HeadRequire(lane>=0 && lane<3 && (stage==1 || stage==2) && position>=0,"fault site");
    fault_.lane=lane;fault_.stage=stage;fault_.target_position=position;head_fault_detected=false;fault_.armed=true; }
  void SetCallPosition(int position) noexcept { fault_.call_position=position; }
  using ValidateFn = void (*)(void*);
  std::vector<float> ComputeWithValidation(const float* x, std::size_t vocabulary, std::size_t width, void* payload, ValidateFn validate);
  std::vector<float> ComputeWithValidationAudit(const float* x, std::size_t vocabulary, std::size_t width, void* payload, ValidateFn validate);
  bool FaultLeaseReleased() const noexcept { return sessions_.at(static_cast<std::size_t>(fault_.lane))->last_release_ok(); }
  std::vector<float> Compute(const float* x,std::size_t vocabulary,std::size_t width) override {
    if (!x || vocabulary!=248320 || width!=1024) throw std::runtime_error("BQ58 head shard: logical input shape");
    if (!PackInput(x,packed_.data(),packed_.size(),false)) throw std::runtime_error("BQ58 head shard: input finite/FP16 overflow");
    const std::uint64_t gen=bq57profile::mode>=2 ? ++bq57profile::generation : 0;
    Job job{this,gen};
    try {
      if (parallel_) { if (!pool_ || pool_->closed()) throw std::runtime_error("BQ58 head shard: worker pool not ready");pool_->RunThreeHeadShard(&job,&RunLane); }
      else for(int lane=0;lane<3;++lane) RunLane(&job,lane);
    } catch (...) {
      if (head_fault_detected) {
        if (!FaultLeaseReleased()) throw std::runtime_error("BQ58_HEAD_FAULT_LEASE_RELEASE_FAILED");
        std::fprintf(stderr,"BQ58_HEAD_FAULT_DRAINED lane=%d stage=%d lease_release=0\n",fault_.lane,fault_.stage);
        throw std::runtime_error("BQ55_PREPARED_LINEAR_CHILD_FAULT BQ58_HEAD_FAULT_DRAINED");
      }
      throw;
    }
    std::size_t offset=0;
    for(const auto& session:sessions_) { const auto& v=session->values();std::copy(v.begin(),v.end(),full_.begin()+offset);offset+=v.size(); }
    if (offset!=vocabulary || full_.size()!=vocabulary) throw std::runtime_error("BQ58 head shard: vocabulary coverage");
    ++calls_;return full_;
  }
  const char* Name() const noexcept override { return parallel_ ? "VOCAB3_PAR" : "VOCAB3_SERIAL"; }
  bool Close() noexcept { bool ok=true;for(std::size_t i=3;i>0;--i)if(sessions_[i-1])ok=sessions_[i-1]->Close() && ok;return ok; }
  std::size_t calls() const noexcept { return calls_; }
  std::size_t workspace_bytes() const noexcept { std::size_t bytes=full_.capacity()*sizeof(float)+packed_.size()*sizeof(std::uint16_t);
    for (const auto& session:sessions_) { if (session) bytes+=session->workspace_bytes(); }
    return bytes;
  }
  std::string StatsJson() const { std::ostringstream o;o << '[';for(std::size_t i=0;i<3;++i)o << (i?",":"") << sessions_[i]->StatsJson();o << ']';return o.str(); }
 private:
  struct OverlapJob;
  struct AuditOverlapJob;
  static void RunAuditOverlapLane(void* ptr, int lane);
  static void RunOverlapLane(void* ptr, int lane);
  struct Job { ShardedLanguageHeadBackend* owner;std::uint64_t generation; };
  static void RunLane(void* ptr,int lane) {
    auto& job=*static_cast<Job*>(ptr);auto& owner=*job.owner;
    const std::uint64_t start=bq57profile::mode>=2 ? bq57profile::now() : 0;
    owner.sessions_.at(static_cast<std::size_t>(lane))->Run(owner.packed_.data(),&owner.fault_);
    if (bq57profile::mode>=2) bq57profile::save(lane,"head_shard",-1,owner.fault_.call_position,start,job.generation);
  }
  bool parallel_;HeadFaultControl fault_;std::array<std::unique_ptr<HeadShardSession>,3> sessions_;std::array<std::uint16_t,1024> packed_{};std::vector<float> full_;
  models::qwen35_v04::FixedThreeWorkerExecutor* pool_=nullptr;std::size_t calls_=0;
};
}
