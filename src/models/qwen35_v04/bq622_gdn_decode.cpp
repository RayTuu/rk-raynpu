#include "bq622_gdn_decode.h"
#include "bq622_neon4.h"
#include <cmath>
namespace bq622 {
namespace {
float Sigmoid(float x) {
  if (x >= 0.0f) return 1.0f / (1.0f + std::exp(-x));
  const float e = std::exp(x);
  return e / (1.0f + e);
}
float Softplus(float x) {
  if (x > 20.0f) return x;
  if (x < -20.0f) return std::exp(x);
  return std::log1p(std::exp(x));
}
}
void DecodeNeon4Head(const DecodeView& v, std::size_t head) {
  float q[128]{}; float key[128]{}; float value[128]{};
  const std::size_t qbase = head * 128u;
  float qnorm = 1.0e-6f; float knorm = 1.0e-6f;
  for (std::size_t d = 0; d < 128u; ++d) {
    q[d] = v.convolved[qbase+d];
    key[d] = v.convolved[2048u+qbase+d];
    value[d] = v.convolved[4096u+qbase+d];
    qnorm += q[d]*q[d]; knorm += key[d]*key[d];
  }
  const float qscale=1.0f/std::sqrt(static_cast<float>(qnorm));
  const float kscale=1.0f/std::sqrt(static_cast<float>(knorm));
  for (std::size_t d=0;d<128u;++d) { q[d]*=qscale; key[d]*=kscale; }
  const float log_decay=-std::exp(v.a_log[head])*Softplus(v.a[head]+v.dt_bias[head]);
  const float decay=std::exp(log_decay); const float beta=Sigmoid(v.b[head]);
  float* matrix=v.state+head*128u*128u;
  for (std::size_t kd=0;kd<128u;++kd)
    for (std::size_t vd=0;vd<128u;++vd) matrix[kd*128u+vd]*=decay;
  const float scale=1.0f/std::sqrt(static_cast<float>(128u));
  bq62::Neon4(matrix,key,value,q,beta,scale,v.core+head*128u);
}
void DecodeNeon4Lane(void* opaque, int lane) {
  DecodeView& v=*static_cast<DecodeView*>(opaque);
  const std::size_t first=static_cast<std::size_t>(lane)*4u;
  for (std::size_t head=first;head<first+4u;++head) DecodeNeon4Head(v,head);
}
}
