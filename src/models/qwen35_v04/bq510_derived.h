#pragma once
#include "qwen35_linear_op.h"
#include "qwen35_matmul_adapter.h"
#include "bq510_mapping.h"
#include <array>
#include <set>
#include <fstream>
#include <cstdio>
namespace bq510 {
struct DerivedDescriptor {
 std::size_t layer; std::string id,logical; int k,n;
 std::vector<std::string> source_ids,source_shas;
 std::vector<int> branch_offsets,boundaries;
 bool p,d;
 void Validate() const {
  if(id.empty()||logical.empty()||k<=0||n<=0||source_ids.empty()||source_ids.size()!=source_shas.size()||branch_offsets.size()!=source_ids.size()+1||branch_offsets.front()!=0||branch_offsets.back()!=n||boundaries.size()!=4||boundaries.front()!=0||boundaries.back()!=n||(!p&&!d))throw std::invalid_argument("Q510 derived descriptor incomplete");
  for(std::size_t i=1;i<boundaries.size();++i)if(boundaries[i]<=boundaries[i-1])throw std::invalid_argument("Q510 derived empty lane");
  for(const auto& s:source_shas)if(s.size()!=64)throw std::invalid_argument("Q510 source SHA invalid");
 }
};
struct DerivedOwner {
 DerivedDescriptor descriptor;
 std::array<std::shared_ptr<b4::MatMulContext>,3> children;
 std::shared_ptr<models::qwen35_v04::PreparedLinear> prepared;
 std::vector<std::uint16_t> normal_b_certificate;
 DerivedOwner(DerivedDescriptor spec,std::vector<std::uint16_t> full,std::shared_ptr<b4::MatMulContext> single=nullptr,bool inject_partial=false):descriptor(std::move(spec)) {
  descriptor.Validate();const auto& ds=descriptor;
  if(full.size()!=static_cast<std::size_t>(ds.k)*ds.n)throw std::invalid_argument("Q510 derived B shape");
  for(int lane=0;lane<3;++lane){
   std::ifstream meminfo("/proc/meminfo");std::string memkey,unit;std::size_t available=0,value=0;
   while(meminfo>>memkey>>value>>unit)if(memkey=="MemAvailable:"){available=value;break;}
   if(available<6u*1024u*1024u)throw std::runtime_error("BQ510_MEMORY_FLOOR_REACHED before derived child");
   const int begin=ds.boundaries[lane],width=ds.boundaries[lane+1]-begin;
   std::vector<std::uint16_t> part(static_cast<std::size_t>(ds.k)*width);
   for(int row=0;row<ds.k;++row)std::copy_n(full.data()+static_cast<std::size_t>(row)*ds.n+begin,width,part.data()+static_cast<std::size_t>(row)*width);
   const std::string owner="BQ510_"+ds.id+"_N"+std::to_string(lane);
   children[lane]=::qwen35_v04::create_linear_child_backend(owner,ds.k,width,std::move(part),owner,1<<lane,1,25,true);
   std::fprintf(stderr,"BQ510_OWNER_CREATE owner=%s lane=%d k=%d n=%d\n",owner.c_str(),lane,ds.k,width);
   const auto& c=*children[lane];
   if(!c.native_b_layout()||c.iommu_domain_id()!=1||c.core_mask()!=(1<<lane)||c.storage_m_capacity()!=25||c.c_memory_mode()!=b4::CMemoryMode::kSync||c.native_conversion_rc()!=0||c.io_attrs().front().B.size!=c.b_consumed_bytes())throw std::runtime_error("Q510 derived native owner certificate");
   if(inject_partial&&lane==1)throw std::runtime_error("BQ510_INIT_FAULT after child1 before child2 "+ds.id);
  }
  const auto route=[&](int m,bool split){models::qwen35_v04::PreparedLinearRouteSpec s;s.active_m=m;if(split || (!single && ds.source_ids.size()>1)){s.algorithm=models::qwen35_v04::LinearAlgorithm::kNSplit;s.contexts.assign(children.begin(),children.end());s.boundaries=ds.boundaries;}else{if(!single)throw std::logic_error("Q510 mixed route missing SINGLE owner");s.algorithm=models::qwen35_v04::LinearAlgorithm::kSingle;s.contexts={single};s.boundaries={0,ds.n};}return s;};
  prepared=std::make_shared<models::qwen35_v04::PreparedLinear>(ds.id,ds.k,ds.n,route(25,ds.p),route(1,ds.d));
 }
 bool Close(){bool ok=true;for(auto& c:children)if(c)ok=c->close()&&ok;return ok;}
};
}
