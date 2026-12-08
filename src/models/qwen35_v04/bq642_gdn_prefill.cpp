#include "bq642_gdn_prefill.h"
#include "q712_vision_schedule.h"
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
namespace bq642 {
bool neon_prefill=false;
void ParseConfiguration() {
  const auto value=[](const char* key,const char* fallback) { const char* p=std::getenv(key); return std::string(p?p:fallback); };
  const auto mode=value("BQ642_GDN_PREFILL","REF");
  if (mode!="REF" && mode!="NEON4") throw std::invalid_argument("BQ642_GDN_PREFILL must be REF or NEON4");
  if (mode=="NEON4" && (value("BQ54_GDN_CPU","ORIGINAL")!="HEADS4" || value("BQ510_GDN_REC_P","REF")!="REF" || value("BQ511_STATE_POLICY","REFERENCE")!="REUSE_PRIVATE" || value("BQ511_STATE_SCAN","REFERENCE")!="REFERENCE"))
    throw std::invalid_argument("BQ642 NEON4 requires HEADS4/REF/REUSE_PRIVATE/REFERENCE");
  neon_prefill=(mode=="NEON4");
  std::cerr << "BQ642_EFFECTIVE GDN_PREFILL=" << mode << std::endl;
}
PrefillView MakePrefillView(const bq622::DecodeView& base, std::size_t m, std::size_t position,
    std::size_t convolved_size, std::size_t a_size, std::size_t b_size,
    std::size_t a_log_size, std::size_t dt_bias_size, std::size_t state_size, std::size_t core_size, bool vision_step) {
  const bool text_pad=std::getenv("Q10_MODE") && std::getenv("Q10_PREFILL_WIDTH") && (std::string(std::getenv("Q10_PREFILL_WIDTH"))=="P25PAD" || std::string(std::getenv("Q10_PREFILL_WIDTH"))=="AUTO20" || std::string(std::getenv("Q10_PREFILL_WIDTH"))=="M8" || std::string(std::getenv("Q10_PREFILL_WIDTH"))=="M16" || std::string(std::getenv("Q10_PREFILL_WIDTH"))=="M16_8");
  if (m==0u || m>25u || (vision_step && !q712::FullChunk(position, m) && !text_pad) || convolved_size!=m*6144u || a_size!=m*16u || b_size!=m*16u ||
      a_log_size!=16u || dt_bias_size!=16u || state_size!=16u*128u*128u || core_size!=m*2048u ||
      !base.convolved || !base.a || !base.b || !base.a_log || !base.dt_bias || !base.state || !base.core)
    throw std::invalid_argument("BQ642 invalid shape or pointer");
  return PrefillView{base,m};
}
void PrefillNeon4Lane(void* opaque, int lane) {
  const auto& p=*static_cast<const PrefillView*>(opaque);
  const std::size_t first=static_cast<std::size_t>(lane)*4u;
  for (std::size_t head=first;head<first+4u;++head) {
    for (std::size_t row=0;row<p.rows;++row) {
      bq622::DecodeView one{p.base.convolved+row*6144u,p.base.a+row*16u,p.base.b+row*16u,
        p.base.a_log,p.base.dt_bias,p.base.state,p.base.core+row*2048u};
      bq622::DecodeNeon4Head(one,head);
    }
  }
}
}
