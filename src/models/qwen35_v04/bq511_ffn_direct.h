#pragma once
#include <cstddef>

namespace bq511 {
template <class Activation>
inline void ConsumeMergedFfn(const float* combined, std::size_t rows,
                             std::size_t width, float* product, Activation activation) {
  for (std::size_t row = 0; row < rows; ++row) {
    const float* base = combined + row * (2u * width);
    for (std::size_t j = 0; j < width; ++j)
      product[row * width + j] = activation(base[j]) * base[width + j];
  }
}
}
