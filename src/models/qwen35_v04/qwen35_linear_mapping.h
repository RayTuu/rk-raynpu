#pragma once

#include <cstddef>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace models {
namespace qwen35_v04 {
namespace linear_mapping {

// Gather an MxK row-major input into one Split-K child. The child row stride is
// K1-K0, while the parent row stride remains K; this distinction is important
// for M>1.
inline void GatherK(const float* input, std::size_t m, std::size_t k,
                    std::size_t k0, std::size_t k1, float* output) {
  if (!input || !output || m == 0 || k0 >= k1 || k1 > k)
    throw std::invalid_argument("invalid Split-K gather contract");
  const std::size_t child_k = k1 - k0;
  for (std::size_t row = 0; row < m; ++row)
    for (std::size_t col = 0; col < child_k; ++col)
      output[row * child_k + col] = input[row * k + k0 + col];
}

// Stitch child outputs that each cover one output-column interval.
inline void ScatterN(const std::array<std::vector<float>, 3>& children,
                     std::size_t m, std::size_t n,
                     const std::vector<int>& boundaries, float* output) {
  if (!output || m == 0 || boundaries.size() != children.size() + 1 ||
      boundaries.empty() || boundaries.front() != 0 ||
      boundaries.back() != static_cast<int>(n))
    throw std::invalid_argument("invalid N-split scatter contract");
  for (std::size_t lane = 0; lane < children.size(); ++lane) {
    const int n0 = boundaries[lane];
    const int n1 = boundaries[lane + 1];
    if (n0 < 0 || n0 >= n1 || n1 > static_cast<int>(n) ||
        children[lane].size() < m * static_cast<std::size_t>(n1 - n0))
      throw std::invalid_argument("N-split child range or capacity invalid");
    const std::size_t width = static_cast<std::size_t>(n1 - n0);
    for (std::size_t row = 0; row < m; ++row)
      for (std::size_t col = 0; col < width; ++col)
        output[row * n + static_cast<std::size_t>(n0) + col] =
            children[lane][row * width + col];
  }
}

// Copy each element once, validating the first accepted produced value.
inline void ScatterNFinite(const std::array<std::vector<float>, 3>& children,
                           std::size_t m, std::size_t n,
                           const std::vector<int>& boundaries, float* output) {
  if (!output || m == 0 || boundaries.size()!=4 || boundaries.front()!=0 || boundaries.back()!=static_cast<int>(n))
    throw std::invalid_argument("invalid N-split checked scatter contract");
  for (std::size_t lane=0;lane<3;++lane) {
    const int n0=boundaries[lane], n1=boundaries[lane+1];
    if (n0<0 || n0>=n1 || n1>static_cast<int>(n)) throw std::invalid_argument("checked scatter range invalid");
    const std::size_t width=static_cast<std::size_t>(n1-n0);
    if (children[lane].size()<m*width) throw std::invalid_argument("checked scatter capacity invalid");
    for (std::size_t row=0;row<m;++row) for (std::size_t col=0;col<width;++col) {
      const float v=children[lane][row*width+col];
      if (!std::isfinite(v)) throw std::domain_error("nonfinite N-split scatter input");
      output[row*n+static_cast<std::size_t>(n0)+col]=v;
    }
  }
}

// Fixed FP32 reduction order. The second line deliberately fixes association
// as (P0 + P1) + P2, with no partial result publication.
inline void ReduceK3(const std::array<std::vector<float>, 3>& partials,
                     std::size_t count, float* output) {
  if (!output || partials.size() != 3 || count == 0 ||
      partials[0].size() < count || partials[1].size() < count ||
      partials[2].size() < count)
    throw std::invalid_argument("invalid three-way Split-K reduction contract");
  for (std::size_t i = 0; i < count; ++i) {
    const float first = partials[0][i] + partials[1][i];
    output[i] = first + partials[2][i];
  }
}

}  // namespace linear_mapping
}  // namespace qwen35_v04
}  // namespace models
