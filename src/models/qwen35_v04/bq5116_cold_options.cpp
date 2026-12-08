#include "bq510_options.h"
#include "q712_vision_schedule.h"
namespace bq510 {
std::size_t init_memory_floor_kib = 6u*1024u*1024u;
namespace { struct ColdOptions { int ffn_prefill_5113=0; bool ffn_5113_selected=false; bool ffn_phase_specific=false,ffn_direct_p=false,ffn_direct_d=false; }; ColdOptions cold; }
int Parse(const char* key,const char* a,const char* b,const char* c){const char* p=std::getenv(key);const std::string v=p?p:a;if(v==a)return 0;if(v==b)return 1;if(c&&v==c)return 2;throw std::invalid_argument(std::string(key)+" invalid value "+v);}
void ParseOptions(){cold=ColdOptions{};options.state_reuse=Parse("BQ511_STATE_POLICY","REFERENCE","REUSE_PRIVATE");options.state_scan_blocked=Parse("BQ511_STATE_SCAN","REFERENCE","BLOCKED");const char* p=std::getenv("BQ5112_FFN_CONSUMER_P");const char* d=std::getenv("BQ5112_FFN_CONSUMER_D");const char* legacy=std::getenv("BQ511_FFN_CONSUMER");const char* selected=std::getenv("BQ5113_FFN_PREFILL");if(selected&&(p||d||legacy))throw std::invalid_argument("BQ5113 FFN_PREFILL conflicts with older consumer parameters");cold.ffn_5113_selected=selected!=nullptr;cold.ffn_prefill_5113=Parse("BQ5113_FFN_PREFILL","MATMUL_COPY","MATMUL_DIRECT","GRAPH");if(cold.ffn_5113_selected&&cold.ffn_prefill_5113!=0&&options.state_scan_blocked)throw std::invalid_argument("BQ5113 FFN candidate requires REFERENCE scan");if((p==nullptr)!=(d==nullptr))throw std::invalid_argument("BQ5112 FFN P/D parameters must be set together");if(p&&legacy)throw std::invalid_argument("BQ5112 FFN P/D conflict with BQ511_FFN_CONSUMER");cold.ffn_phase_specific=p!=nullptr;if(p){cold.ffn_direct_p=Parse("BQ5112_FFN_CONSUMER_P","COPY","DIRECT");cold.ffn_direct_d=Parse("BQ5112_FFN_CONSUMER_D","COPY","DIRECT");options.ffn_direct=false;}else{options.ffn_direct=Parse("BQ511_FFN_CONSUMER","COPY","DIRECT");cold.ffn_direct_p=cold.ffn_direct_d=options.ffn_direct;}options.rec_p=Parse("BQ510_GDN_REC_P","REF","CONTIG128","CONTIG16");options.rec_d=Parse("BQ510_GDN_REC_D","REF","CONTIG128","CONTIG16");options.gu_p=Parse("BQ510_FFN_GU_P","SEPARATE","MERGED");options.gu_d=Parse("BQ510_FFN_GU_D","SEPARATE","MERGED");options.out_p=Parse("BQ510_GDN_OUT_P","SINGLE","N3");options.out_d=Parse("BQ510_GDN_OUT_D","SINGLE","N3");options.z=Parse("BQ510_GDN_Z_ROUTE","BASE","Z_N3","QKVZ_N3");const char* k=std::getenv("QWEN_PREFILL_SPLIT_K");if(k&&std::string(k)!="0")throw std::invalid_argument("Q510 requires Split-K=0; use the existing qualified Q58 entry for Split-K");init_memory_floor_kib=(cold.ffn_5113_selected && cold.ffn_prefill_5113==2) ? 2u*1024u*1024u : 6u*1024u*1024u;}
bool FfnDirect(std::size_t m, std::size_t pos, bool vision_step) {
  if (vision_step) {
    const bool text_pad=std::getenv("Q10_MODE") && std::getenv("Q10_PREFILL_WIDTH") && (std::string(std::getenv("Q10_PREFILL_WIDTH"))=="P25PAD" || std::string(std::getenv("Q10_PREFILL_WIDTH"))=="AUTO20" || std::string(std::getenv("Q10_PREFILL_WIDTH"))=="M8" || std::string(std::getenv("Q10_PREFILL_WIDTH"))=="M16" || std::string(std::getenv("Q10_PREFILL_WIDTH"))=="M16_8") && m>=1 && m<25;
    if (!(q712::ValidStep(pos, m) || text_pad) || !cold.ffn_5113_selected || cold.ffn_prefill_5113 != 2)
      throw std::invalid_argument("Q712 FFN requires a valid stage step and resident P25 Graphs");
    return false;  // M=1 uses the resident merged gate/up COPY path.
  }
  if(cold.ffn_5113_selected){if(m==25&&pos==0){return cold.ffn_prefill_5113==1;}if(m==1&&pos>=25&&pos<=39)return false;throw std::invalid_argument("BQ5113 FFN mode requires P25@0 or D1@25..39");}if(!cold.ffn_phase_specific)return options.ffn_direct;if(m==25 && pos==0)return cold.ffn_direct_p;if(m==1 && pos>=25 && pos<=39)return cold.ffn_direct_d;throw std::invalid_argument("BQ5112 FFN P/D mode requires P25@0 or D1@25..39");}
bool Ffn5113Selected(){return cold.ffn_5113_selected;}
std::size_t InitMemoryFloorKiB(){return init_memory_floor_kib;}
int FfnPrefill5113(){return cold.ffn_prefill_5113;}
bool FfnPhaseSpecific(){return cold.ffn_phase_specific;}
bool FfnDirectP(){return cold.ffn_direct_p;}
bool FfnDirectD(){return cold.ffn_direct_d;}
}
