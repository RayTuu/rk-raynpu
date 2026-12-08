#pragma once
#include "rknn_api.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
namespace bq5113 {
// A separate session owns one model's complete byte buffer and SDK context.
// It is not wired to the engine until graph-first preparation and route accounting exist.
class FfnGraphSession {
 public:
  explicit FfnGraphSession(const std::string& path, std::size_t expected_m=25u) : elements_(expected_m*1024u) {
    if (expected_m!=8u && expected_m!=16u && expected_m!=25u) throw std::invalid_argument("FFN graph width invalid");
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("FFN graph model open failed");
    model_.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    if (model_.empty() || model_.size() > UINT32_MAX) throw std::runtime_error("FFN graph model size invalid");
    int rc = rknn_init(&context_, model_.data(), static_cast<std::uint32_t>(model_.size()), 0, nullptr);
    if (rc != 0) { if (context_) rknn_destroy(context_); context_ = 0; throw std::runtime_error("FFN graph rknn_init failed"); }
    try {
      if (rknn_set_core_mask(context_, RKNN_NPU_CORE_0_1_2) != 0) throw std::runtime_error("FFN graph set core mask failed");
      rknn_input_output_num count{};
      if (rknn_query(context_, RKNN_QUERY_IN_OUT_NUM, &count, sizeof(count)) != 0 || count.n_input != 1 || count.n_output != 1)
        throw std::runtime_error("FFN graph IO count mismatch");
      in_.index = out_.index = 0;
      if (rknn_query(context_, RKNN_QUERY_INPUT_ATTR, &in_, sizeof(in_)) != 0 ||
          rknn_query(context_, RKNN_QUERY_OUTPUT_ATTR, &out_, sizeof(out_)) != 0 ||
          in_.n_elems != elements_ || out_.n_elems != elements_ ||
          in_.type != RKNN_TENSOR_FLOAT16 || out_.type != RKNN_TENSOR_FLOAT16 ||
          in_.size != elements_*sizeof(std::uint16_t) || out_.size != elements_*sizeof(std::uint16_t) ||
          in_.size_with_stride < in_.size || out_.size_with_stride < out_.size)
        throw std::runtime_error("FFN graph tensor attributes mismatch");
      memory_query_rc_ = rknn_query(context_, RKNN_QUERY_MEM_SIZE, &memory_, sizeof(memory_));
      native_in_.index = native_out_.index = 0;
      if (rknn_query(context_, RKNN_QUERY_NATIVE_INPUT_ATTR, &native_in_, sizeof(native_in_)) != 0 ||
          rknn_query(context_, RKNN_QUERY_NATIVE_OUTPUT_ATTR, &native_out_, sizeof(native_out_)) != 0 ||
          native_in_.n_elems != elements_ || native_out_.n_elems != elements_ ||
          native_in_.size_with_stride < native_in_.size || native_out_.size_with_stride < native_out_.size)
        throw std::runtime_error("FFN graph native attributes mismatch");
    } catch (...) { rknn_destroy(context_); context_ = 0; throw; }
  }
  FfnGraphSession(const FfnGraphSession&) = delete;
  FfnGraphSession& operator=(const FfnGraphSession&) = delete;
  ~FfnGraphSession() { if (context_) rknn_destroy(context_); }
  int Close() noexcept { if (!context_) return 0; int rc=rknn_destroy(context_); context_=0; return rc; }
  void Run(const float* input, std::size_t count, std::vector<float>* result) {
    if (!context_ || !input || !result || count != elements_) throw std::invalid_argument("FFN graph input shape");
    if (!std::all_of(input,input+count,[](float x){return std::isfinite(x);})) throw std::domain_error("FFN graph nonfinite input");
    rknn_input in{}; in.index=0; in.buf=const_cast<float*>(input); in.size=static_cast<std::uint32_t>(count*sizeof(float));
    in.type=RKNN_TENSOR_FLOAT32; in.fmt=in_.fmt; in.pass_through=0;
    if (rknn_inputs_set(context_,1,&in)!=0 || rknn_run(context_,nullptr)!=0) throw std::runtime_error("FFN graph input or run failed");
    rknn_output output{}; output.index=0; output.want_float=1;
    if (rknn_outputs_get(context_,1,&output,nullptr)!=0) throw std::runtime_error("FFN graph output acquisition failed");
    struct Lease { rknn_context ctx; rknn_output* out; bool active=true; ~Lease(){if(active)rknn_outputs_release(ctx,1,out);} } lease{context_,&output};
    if (!output.buf || output.size!=count*sizeof(float)) throw std::runtime_error("FFN graph output lease size mismatch");
    std::vector<float> owned(count+32,123456.25f);
    std::memcpy(owned.data()+16,output.buf,output.size);
    int rc=rknn_outputs_release(context_,1,&output); lease.active=false;
    if (rc!=0) throw std::runtime_error("FFN graph output release failed");
    if (!std::all_of(owned.begin(),owned.begin()+16,[](float x){return x==123456.25f;}) ||
        !std::all_of(owned.end()-16,owned.end(),[](float x){return x==123456.25f;}) ||
        !std::all_of(owned.begin()+16,owned.end()-16,[](float x){return std::isfinite(x);}))
      throw std::runtime_error("FFN graph output guard or finite failure");
    result->assign(owned.begin()+16,owned.end()-16);
    ++successful_runs_;
  }
  int memory_query_rc() const noexcept { return memory_query_rc_; }
  const rknn_mem_size& memory() const noexcept { return memory_; }
  std::size_t successful_runs() const noexcept { return successful_runs_; }
  std::size_t model_bytes() const noexcept { return model_.size(); }
  const rknn_tensor_attr& native_input_attr() const noexcept { return native_in_; }
  const rknn_tensor_attr& native_output_attr() const noexcept { return native_out_; }
  const rknn_tensor_attr& input_attr() const noexcept { return in_; }
  const rknn_tensor_attr& output_attr() const noexcept { return out_; }
 private:
  std::size_t elements_;
  std::vector<char> model_;
  rknn_context context_=0;
  std::size_t successful_runs_=0;
  rknn_tensor_attr in_{}, out_{}, native_in_{}, native_out_{};
  rknn_mem_size memory_{};
  int memory_query_rc_ = -1;
};
} // namespace bq5113
