#pragma once
#include <cstddef>
namespace bq510 {
// Caller has already performed the original per-element decay and Q/K normalization.
// Each column retains exactly k=0..127 accumulation, and all temporaries are private.
inline void ContinuousUpdate(float* state,const float* key,const float* q,const float* value,float beta,float scale,float* output,int columns){
 for(int first=0;first<128;first+=columns){
  float retrieved[128]{},delta[128]{},out[128]{};
  for(int k=0;k<128;++k)for(int v=0;v<columns;++v)retrieved[v]+=state[k*128+first+v]*key[k];
  for(int v=0;v<columns;++v)delta[v]=(value[first+v]-retrieved[v])*beta;
  for(int k=0;k<128;++k)for(int v=0;v<columns;++v)state[k*128+first+v]+=key[k]*delta[v];
  for(int k=0;k<128;++k)for(int v=0;v<columns;++v)out[v]+=state[k*128+first+v]*q[k];
  for(int v=0;v<columns;++v)output[first+v]=out[v]*scale;
 }
}
}
