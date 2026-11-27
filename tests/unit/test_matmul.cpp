#include "tge/matmul.hpp"

#include <gtest/gtest.h>

using namespace tge;

namespace {

void expect_tensors_near(const Tensor& a, const Tensor& b, float tol = 1e-4f) {
  ASSERT_EQ(a.shape(), b.shape());
  for (std::size_t i = 0; i < a.numel(); ++i) {
    EXPECT_NEAR(a.raw_data()[i], b.raw_data()[i], tol);
  }
}

}  // namespace

TEST(MatMul, TwoByTwoKnownResult) {
  Tensor a(Shape{2, 2}, {1, 2, 3, 4});
  Tensor b(Shape{2, 2}, {5, 6, 7, 8});
  // [[1,2],[3,4]] @ [[5,6],[7,8]] = [[19,22],[43,50]]
  Tensor c = matmul(a, b);
  EXPECT_FLOAT_EQ(c.at({0, 0}), 19.0f);
  EXPECT_FLOAT_EQ(c.at({0, 1}), 22.0f);
  EXPECT_FLOAT_EQ(c.at({1, 0}), 43.0f);
  EXPECT_FLOAT_EQ(c.at({1, 1}), 50.0f);
}

TEST(MatMul, NonSquareShapes) {
  Tensor a(Shape{2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor b(Shape{3, 2}, {7, 8, 9, 10, 11, 12});
  Tensor c = matmul(a, b);
  EXPECT_EQ(c.shape(), Shape({2, 2}));
  // row0: [1*7+2*9+3*11, 1*8+2*10+3*12] = [58, 64]
  EXPECT_FLOAT_EQ(c.at({0, 0}), 58.0f);
  EXPECT_FLOAT_EQ(c.at({0, 1}), 64.0f);
}

TEST(MatMul, InnerDimMismatchThrows) {
  Tensor a(Shape{2, 3});
  Tensor b(Shape{4, 2});
  EXPECT_THROW(matmul(a, b), std::invalid_argument);
}

TEST(MatMul, NonRank2Throws) {
  Tensor a(Shape{2, 2, 2});
  Tensor b(Shape{2, 2});
  EXPECT_THROW(matmul(a, b), std::invalid_argument);
}

TEST(MatMul, IdentityMatrixIsNoOp) {
  Tensor identity(Shape{3, 3}, {1, 0, 0, 0, 1, 0, 0, 0, 1});
  Tensor x(Shape{3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9});
  expect_tensors_near(matmul(identity, x), x);
}

TEST(MatMul, NaiveAndBlockedAgreeOnRandomSizes) {
  // A deterministic (not random-seeded, but varied) set of non-square,
  // non-block-aligned sizes to catch off-by-one errors at tile edges
  // in the blocked implementation.
  struct Case {
    std::size_t m, k, n, block;
  };
  const Case cases[] = {{1, 1, 1, 64}, {5, 7, 3, 2}, {17, 33, 9, 8}, {64, 64, 64, 16},
                         {65, 63, 70, 32}};
  for (const auto& c : cases) {
    Tensor a(Shape{c.m, c.k});
    Tensor b(Shape{c.k, c.n});
    for (std::size_t i = 0; i < a.numel(); ++i) {
      a.raw_data()[i] = static_cast<float>(i % 7) - 3.0f;
    }
    for (std::size_t i = 0; i < b.numel(); ++i) {
      b.raw_data()[i] = static_cast<float>(i % 5) - 2.0f;
    }
    Tensor naive = matmul_naive(a, b);
    Tensor blocked = matmul_blocked(a, b, c.block);
    expect_tensors_near(naive, blocked, 1e-3f);
  }
}

TEST(MatMul, WorksOnTransposedOperand) {
  Tensor a(Shape{2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor b(Shape{2, 3}, {1, 2, 3, 4, 5, 6});
  // a @ b^T: both inputs 2x3, b transposed to 3x2.
  Tensor c = matmul(a, b.transpose());
  EXPECT_EQ(c.shape(), Shape({2, 2}));
  // row0 . row0 = 1+4+9=14, row0 . row1 = 4+10+18=32
  EXPECT_FLOAT_EQ(c.at({0, 0}), 14.0f);
  EXPECT_FLOAT_EQ(c.at({0, 1}), 32.0f);
}

TEST(MatMul, BlockSizeZeroThrows) {
  Tensor a(Shape{2, 2});
  Tensor b(Shape{2, 2});
  EXPECT_THROW(matmul_blocked(a, b, 0), std::invalid_argument);
}
