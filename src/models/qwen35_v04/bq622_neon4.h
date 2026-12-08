#pragma once
#include <arm_neon.h>
#include <cstddef>
namespace bq62 {
// Each vector lane is an independent original column; k order is unchanged.
inline void Neon4(float* state,const float* key,const float* value,const float* q,
                  float beta,float scale,float* core) {
  const float32x4_t beta4=vdupq_n_f32(beta);
  for (std::size_t v=0;v<128;v+=4) {
    float32x4_t retrieved=vdupq_n_f32(0.0f);
    for (std::size_t k=0;k<128;++k)
      retrieved=vaddq_f32(retrieved,vmulq_n_f32(vld1q_f32(state+k*128+v),key[k]));
    const float32x4_t delta=vmulq_f32(vsubq_f32(vld1q_f32(value+v),retrieved),beta4);
    for (std::size_t k=0;k<128;++k) {
      float* p=state+k*128+v;
      vst1q_f32(p,vaddq_f32(vld1q_f32(p),vmulq_n_f32(delta,key[k])));
    }
  }
  for (std::size_t v=0;v<128;v+=4) {
    float32x4_t out=vdupq_n_f32(0.0f);
    for (std::size_t k=0;k<128;++k)
      out=vaddq_f32(out,vmulq_n_f32(vld1q_f32(state+k*128+v),q[k]));
    vst1q_f32(core+v,vmulq_n_f32(out,scale));
  }
}
}
