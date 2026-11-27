#pragma once

#include "tge/tensor.hpp"

namespace tge {

// Elementwise binary ops with NumPy-style limited broadcasting:
// shapes are aligned from the right, and any dimension is compatible
// if it's equal or one of the two is 1. Unlike NumPy, there is no
// implicit scalar-from-Python-float promotion (use Tensor::scalar())
// and no broadcasting for matmul (see matmul.hpp) -- documented
// limitations, not oversights.
Tensor add(const Tensor& a, const Tensor& b);
Tensor sub(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);
Tensor div(const Tensor& a, const Tensor& b);

// Elementwise unary ops. Always return a fresh contiguous tensor,
// same shape as the input (which may itself be a non-contiguous view).
Tensor relu(const Tensor& t);
Tensor sigmoid(const Tensor& t);

// Full reduction to a rank-0 scalar tensor. There is no axis
// parameter -- a documented limitation, not partial support for
// axis-reduction left unfinished.
Tensor sum(const Tensor& t);
Tensor mean(const Tensor& t);

// Softmax along the last axis. Requires rank >= 1. Numerically
// stable (subtracts the per-row max before exponentiating).
Tensor softmax(const Tensor& t);

// The broadcast result shape for two input shapes, or throws
// std::invalid_argument if they're incompatible. Exposed so graph.cpp
// can validate shapes before running an op.
Shape broadcast_shape(const Shape& a, const Shape& b);

}  // namespace tge
