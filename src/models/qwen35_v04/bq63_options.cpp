#include "bq63_options.h"
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
namespace bq63 {
bool overlap_prefill=false;
void ParseConfiguration() {
  const auto value=[](const char* key) { const char* p=std::getenv(key); return std::string(p?p:"OFF"); };
  const std::string p=value("BQ63_PREFILL_HEAD"),g=value("BQ63_GDN_PREP"),q=value("BQ63_FA_Q");
  if (p!="OFF" && p!="OVERLAP") throw std::invalid_argument("BQ63_PREFILL_HEAD invalid");
  if (g!="OFF" || q!="OFF") throw std::invalid_argument("BQ63 G/Q not implemented in P branch");
  if (std::getenv("BQ63_FAULT")) throw std::invalid_argument("BQ63_FAULT requires fault-only binary");
  overlap_prefill=p=="OVERLAP";
  std::cerr<<"BQ63_EFFECTIVE PREFILL_HEAD="<<p<<" GDN_PREP="<<g<<" FA_Q="<<q<<std::endl;
}
}
