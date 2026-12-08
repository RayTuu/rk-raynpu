#pragma once
#include <fstream>
#include <cstdint>
#include <string>
#include <stdexcept>
namespace bq510 {
extern std::string capture_root, capture_case;
extern int fault_layer,fault_position;
extern std::uint64_t cpu_lane_intervals[4][2];
extern bool cpu_fault_armed,split_fault_armed,fault_fired;
inline std::string Cell(const std::string& group,std::size_t layer,std::size_t position,std::size_t m) {
 if(capture_root.empty()||capture_case.empty()||(layer!=0&&layer!=20)||!((m==25&&position==0)||(m==1&&(position==25||position==39))))return {};
 return capture_root+"/"+group+"_L"+std::to_string(layer)+"_"+capture_case+"_"+(m==25?"P25":"D"+std::to_string(position));
}
template<class T> inline void Save(const std::string& prefix,const char* name,const T* p,std::size_t n) {
 if(prefix.empty())return;
 std::ofstream f(prefix+"."+name+".bin",std::ios::binary|std::ios::trunc);
 f.write(reinterpret_cast<const char*>(p),n*sizeof(T));if(!f)throw std::runtime_error("Q510 capture write failed");
}
}

namespace bq511 {
extern std::string capture_root, capture_case;
std::string FfnCellCold(std::size_t layer, std::size_t pos, std::size_t m);
inline std::string FfnCell(std::size_t layer, std::size_t pos, std::size_t m) {
 if (capture_root.empty() || capture_case.empty()) return {};
 return FfnCellCold(layer, pos, m);
}
}
