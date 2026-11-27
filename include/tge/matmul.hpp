#pragma once

#include "tge/tensor.hpp"

namespace tge {

// 2D x 2D matrix multiply only -- no broadcasting, no batched/N-D
// matmul. a.shape() == {M, K}, b.shape() == {K, N}, result {M, N}.
// Throws std::invalid_argument on rank/shape mismatch.
//
// matmul() is the blocked implementation (what graph execution uses);
// matmul_naive() is kept as a separate, deliberately simple baseline
// for correctness cross-checking and the naive-vs-blocked benchmark
// (see benchmarks/bench_matmul.cpp and README "Benchmark
// methodology").
Tensor matmul(const Tensor& a, const Tensor& b);
Tensor matmul_naive(const Tensor& a, const Tensor& b);
Tensor matmul_blocked(const Tensor& a, const Tensor& b, std::size_t block_size = 64);

}  // namespace tge
