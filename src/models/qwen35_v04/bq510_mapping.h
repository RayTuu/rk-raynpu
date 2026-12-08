#pragma once
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <stdexcept>
#include <vector>
namespace bq510 {
inline std::vector<std::uint16_t> JoinWeights(const std::vector<std::uint16_t>& a,const std::vector<std::uint16_t>& b,std::size_t k,std::size_t na,std::size_t nb){
 if(a.size()!=k*na || b.size()!=k*nb)throw std::invalid_argument("Q510 source weight shape");
 std::vector<std::uint16_t> result(k*(na+nb));
 for(std::size_t row=0;row<k;++row){std::copy_n(a.data()+row*na,na,result.data()+row*(na+nb));std::copy_n(b.data()+row*nb,nb,result.data()+row*(na+nb)+na);}
 for(std::size_t row=0;row<k;++row)if(!std::equal(a.data()+row*na,a.data()+(row+1)*na,result.data()+row*(na+nb)) || !std::equal(b.data()+row*nb,b.data()+(row+1)*nb,result.data()+row*(na+nb)+na))throw std::logic_error("Q510 source reconstruction");
 return result;
}
inline void SplitRows(const float* in,std::size_t m,std::size_t na,std::size_t nb,float* a,float* b){if(!in||!a||!b)throw std::invalid_argument("Q510 split null");for(std::size_t row=0;row<m;++row){std::copy_n(in+row*(na+nb),na,a+row*na);std::copy_n(in+row*(na+nb)+na,nb,b+row*nb);}}
}
