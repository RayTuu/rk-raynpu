#include "bq510_capture.h"
namespace bq511 {
std::string FfnCellCold(std::size_t layer, std::size_t pos, std::size_t m) {
 if (!((m == 25 && pos == 0) || (m == 1 && (pos == 25 || pos == 39)))) return {};
 return capture_root+"/FFN_L"+std::to_string(layer)+"_"+capture_case+"_"+(m==25?"P25":"D"+std::to_string(pos));
}
}
