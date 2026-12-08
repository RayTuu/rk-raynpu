#pragma once
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <cstddef>
namespace bq510 {
struct Options {int rec_p=0,rec_d=0;bool gu_p=false,gu_d=false,out_p=false,out_d=false;int z=0;bool ffn_direct=false;bool state_reuse=false;bool state_scan_blocked=false;};
static_assert(sizeof(Options)==20,"BQ5116 hot Options size");
static_assert(offsetof(Options,ffn_direct)==16,"BQ5116 direct offset");
static_assert(offsetof(Options,state_reuse)==17,"BQ5116 reuse offset");
static_assert(offsetof(Options,state_scan_blocked)==18,"BQ5116 scan offset");
extern Options options;
extern bool local_timing;
int Parse(const char* key,const char* a,const char* b,const char* c=nullptr);
void ParseOptions();
bool FfnDirect(std::size_t m, std::size_t pos, bool vision_step = false);
bool Ffn5113Selected();
extern std::size_t init_memory_floor_kib;
std::size_t InitMemoryFloorKiB();
int FfnPrefill5113();
bool FfnPhaseSpecific();
bool FfnDirectP();
bool FfnDirectD();
inline int Rec(std::size_t m){return m==25?options.rec_p:options.rec_d;}
inline bool Merged(std::size_t m){return m==25?options.gu_p:options.gu_d;}
inline bool Out(std::size_t m){return m==25?options.out_p:options.out_d;}
}
