#pragma once
#include <chrono>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <sched.h>

namespace bq57profile {
struct Record { std::uint64_t begin_ns, end_ns, generation; std::int32_t layer, position, lane, cpu; char name[48]; };
static_assert(sizeof(Record)==88, "BQ57 shared profile ABI changed");
constexpr std::size_t kCapacity=12000;
extern int mode;
extern Record coordinator[kCapacity];
extern Record lanes[3][kCapacity];
extern std::size_t coordinator_count;
extern std::size_t lane_count[3];
extern bool overflow[4];
extern std::uint64_t generation;
inline std::uint64_t now() {return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
inline void save(int lane, const char* name, int layer, int position, std::uint64_t begin, std::uint64_t gen=0) {
  if (!mode || (lane>=0 && mode<2)) return;
  std::size_t& count = lane<0 ? coordinator_count : lane_count[lane];
  if(count>=kCapacity){overflow[lane<0?0:lane+1]=true;return;}
  Record& r=lane<0?coordinator[count++]:lanes[lane][count++];
  r.begin_ns=begin;r.end_ns=now();r.generation=gen;r.layer=layer;r.position=position;r.lane=lane;r.cpu=sched_getcpu();
  std::strncpy(r.name,name,sizeof(r.name)-1);r.name[sizeof(r.name)-1]='\0';
}
struct Scope { const char* name; int layer,position; std::uint64_t begin; Scope(const char* n,int l,int p):name(n),layer(l),position(p),begin(mode?now():0){} ~Scope(){if(mode)save(-1,name,layer,position,begin);} };
}
