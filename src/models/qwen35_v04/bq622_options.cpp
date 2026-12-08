#ifndef BQ622_ENABLE_TRACE
#define BQ622_ENABLE_TRACE 0
#endif
#if BQ622_ENABLE_TRACE != 0
#error "BQ622 diagnostic trace build not implemented"
#endif
#include "bq622_overlap.h"
#include "bq622_gdn_decode.h"
#include <cstdlib>
#include <stdexcept>
#include <iostream>
#include <string>
namespace bq622 {
bool overlap_decode=false;
bool repeat_audit=false;
bool simd_decode=false;
std::atomic<bool> fault_s_armed{false}, fault_s_fired{false};
void ParseConfiguration() {
  const char* raw=std::getenv("BQ62_VALIDATE_HEAD");
  const std::string head=raw?raw:"SERIAL";
  if (head!="SERIAL" && head!="OVERLAP_D") throw std::invalid_argument("BQ62_VALIDATE_HEAD invalid");
  raw=std::getenv("BQ62_SECOND");
  const std::string second=raw?raw:"OFF";
  if (second!="OFF" && second!="SIMD_D") throw std::invalid_argument("BQ62_SECOND invalid");
  raw=std::getenv("BQ62_PROFILE");
  const std::string profile=raw?raw:"OFF";
  if (profile!="OFF") throw std::invalid_argument("BQ62_PROFILE TARGET requires diagnostic binary");
  raw=std::getenv("BQ62_REPEAT_AUDIT");
  const std::string repeat=raw?raw:"0";
  if (repeat!="0" && repeat!="1") throw std::invalid_argument("BQ62_REPEAT_AUDIT invalid");
  repeat_audit=repeat=="1";
  overlap_decode=head=="OVERLAP_D";
  simd_decode=second=="SIMD_D";
  std::cerr << "BQ62_EFFECTIVE VALIDATE_HEAD=" << head << " SECOND=" << second << " PROFILE=" << profile << std::endl;
}
}
