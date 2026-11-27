#include "tge/matmul.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>

namespace tge {

namespace {

void validate_matmul_shapes(const Tensor& a, const Tensor& b, std::size_t* m, std::size_t* k,
                             std::size_t* n) {
  if (a.rank() != 2 || b.rank() != 2) {
    std::ostringstream msg;
    msg << "matmul: requires rank-2 tensors, got ranks " << a.rank() << " and " << b.rank();
    throw std::invalid_argument(msg.str());
  }
  if (a.shape()[1] != b.shape()[0]) {
    std::ostringstream msg;
    msg << "matmul: inner dimensions must match, got " << a.shape_string() << " and "
        << b.shape_string();
    throw std::invalid_argument(msg.str());
  }
  *m = a.shape()[0];
  *k = a.shape()[1];
  *n = b.shape()[1];
}

}  // namespace

Tensor matmul_naive(const Tensor& a, const Tensor& b) {
  std::size_t m = 0, k = 0, n = 0;
  validate_matmul_shapes(a, b, &m, &k, &n);
  Tensor ac = a.is_contiguous() ? a : a.contiguous_copy();
  Tensor bc = b.is_contiguous() ? b : b.contiguous_copy();
  const float* ad = ac.raw_data();
  const float* bd = bc.raw_data();

  Tensor result(Shape{m, n});
  float* out = result.raw_data();

  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      double acc = 0.0;
      for (std::size_t p = 0; p < k; ++p) {
        acc += static_cast<double>(ad[i * k + p]) * static_cast<double>(bd[p * n + j]);
      }
      out[i * n + j] = static_cast<float>(acc);
    }
  }
  return result;
}

Tensor matmul_blocked(const Tensor& a, const Tensor& b, std::size_t block_size) {
  std::size_t m = 0, k = 0, n = 0;
  validate_matmul_shapes(a, b, &m, &k, &n);
  if (block_size == 0) {
    throw std::invalid_argument("matmul_blocked: block_size must be >= 1");
  }
  Tensor ac = a.is_contiguous() ? a : a.contiguous_copy();
  Tensor bc = b.is_contiguous() ? b : b.contiguous_copy();
  const float* ad = ac.raw_data();
  const float* bd = bc.raw_data();

  Tensor result(Shape{m, n});
  float* out = result.raw_data();
  std::vector<double> acc(m * n, 0.0);

  // Standard i/j/p tiling: process the M x N x K iteration space in
  // block_size^3 cubes so the working set for one cube's worth of
  // a/b/acc fits in cache, instead of streaming whole rows/columns of
  // a K-deep accumulation (the naive loop's access pattern) repeatedly
  // through cache for every (i, j).
  for (std::size_t i0 = 0; i0 < m; i0 += block_size) {
    std::size_t i_max = std::min(i0 + block_size, m);
    for (std::size_t j0 = 0; j0 < n; j0 += block_size) {
      std::size_t j_max = std::min(j0 + block_size, n);
      for (std::size_t p0 = 0; p0 < k; p0 += block_size) {
        std::size_t p_max = std::min(p0 + block_size, k);
        for (std::size_t i = i0; i < i_max; ++i) {
          for (std::size_t p = p0; p < p_max; ++p) {
            double a_val = ad[i * k + p];
            for (std::size_t j = j0; j < j_max; ++j) {
              acc[i * n + j] += a_val * static_cast<double>(bd[p * n + j]);
            }
          }
        }
      }
    }
  }
  for (std::size_t idx = 0; idx < m * n; ++idx) out[idx] = static_cast<float>(acc[idx]);
  return result;
}

Tensor matmul(const Tensor& a, const Tensor& b) { return matmul_blocked(a, b); }

}  // namespace tge
