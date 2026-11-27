#include "tge/ops.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace tge {

Shape broadcast_shape(const Shape& a, const Shape& b) {
  const std::size_t rank = std::max(a.size(), b.size());
  Shape result(rank);
  for (std::size_t i = 0; i < rank; ++i) {
    std::size_t da = (i < rank - a.size()) ? 1 : a[i - (rank - a.size())];
    std::size_t db = (i < rank - b.size()) ? 1 : b[i - (rank - b.size())];
    if (da != db && da != 1 && db != 1) {
      std::ostringstream msg;
      msg << "broadcast: shapes are not compatible (dimension " << i << ": " << da << " vs "
          << db << ")";
      throw std::invalid_argument(msg.str());
    }
    result[i] = std::max(da, db);
  }
  return result;
}

namespace {

template <typename BinOp>
Tensor elementwise_binary(const Tensor& a, const Tensor& b, BinOp op) {
  Shape out_shape = broadcast_shape(a.shape(), b.shape());
  Tensor av = make_broadcast_view(a, out_shape);
  Tensor bv = make_broadcast_view(b, out_shape);

  Tensor result(out_shape);
  float* out = result.raw_data();
  const std::size_t total = numel(out_shape);
  std::vector<std::size_t> index(out_shape.size(), 0);
  for (std::size_t flat = 0; flat < total; ++flat) {
    out[flat] = op(av.at(index), bv.at(index));
    for (std::size_t d = out_shape.size(); d-- > 0;) {
      if (++index[d] < out_shape[d]) break;
      index[d] = 0;
    }
  }
  return result;
}

template <typename UnaryOp>
Tensor elementwise_unary(const Tensor& t, UnaryOp op) {
  Tensor result(t.shape());
  float* out = result.raw_data();
  const std::size_t total = t.numel();
  std::vector<std::size_t> index(t.rank(), 0);
  for (std::size_t flat = 0; flat < total; ++flat) {
    out[flat] = op(t.at(index));
    for (std::size_t d = t.rank(); d-- > 0;) {
      if (++index[d] < t.shape()[d]) break;
      index[d] = 0;
    }
  }
  return result;
}

}  // namespace

Tensor add(const Tensor& a, const Tensor& b) {
  return elementwise_binary(a, b, [](float x, float y) { return x + y; });
}
Tensor sub(const Tensor& a, const Tensor& b) {
  return elementwise_binary(a, b, [](float x, float y) { return x - y; });
}
Tensor mul(const Tensor& a, const Tensor& b) {
  return elementwise_binary(a, b, [](float x, float y) { return x * y; });
}
Tensor div(const Tensor& a, const Tensor& b) {
  return elementwise_binary(a, b, [](float x, float y) { return x / y; });
}

Tensor relu(const Tensor& t) {
  return elementwise_unary(t, [](float x) { return x > 0.0f ? x : 0.0f; });
}

Tensor sigmoid(const Tensor& t) {
  return elementwise_unary(t, [](float x) { return 1.0f / (1.0f + std::exp(-x)); });
}

Tensor sum(const Tensor& t) {
  double total = 0.0;
  Tensor contiguous = t.is_contiguous() ? t : t.contiguous_copy();
  const float* data = contiguous.raw_data();
  for (std::size_t i = 0; i < contiguous.numel(); ++i) total += data[i];
  return Tensor::scalar(static_cast<float>(total));
}

Tensor mean(const Tensor& t) {
  if (t.numel() == 0) {
    throw std::invalid_argument("mean: tensor has no elements");
  }
  Tensor total = sum(t);
  return Tensor::scalar(total.raw_data()[0] / static_cast<float>(t.numel()));
}

Tensor softmax(const Tensor& t) {
  if (t.rank() == 0) {
    throw std::invalid_argument("softmax: requires rank >= 1, got rank 0");
  }
  Tensor contiguous = t.is_contiguous() ? t : t.contiguous_copy();
  const Shape& shape = contiguous.shape();
  const std::size_t last_dim = shape.back();
  const std::size_t rows = contiguous.numel() / last_dim;

  Tensor result(shape);
  const float* in = contiguous.raw_data();
  float* out = result.raw_data();

  for (std::size_t row = 0; row < rows; ++row) {
    const float* row_in = in + row * last_dim;
    float* row_out = out + row * last_dim;
    float row_max = row_in[0];
    for (std::size_t i = 1; i < last_dim; ++i) row_max = std::max(row_max, row_in[i]);
    double row_sum = 0.0;
    for (std::size_t i = 0; i < last_dim; ++i) {
      float e = std::exp(row_in[i] - row_max);
      row_out[i] = e;
      row_sum += e;
    }
    for (std::size_t i = 0; i < last_dim; ++i) {
      row_out[i] = static_cast<float>(row_out[i] / row_sum);
    }
  }
  return result;
}

}  // namespace tge
