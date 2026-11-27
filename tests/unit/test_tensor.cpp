#include "tge/tensor.hpp"

#include <gtest/gtest.h>

using namespace tge;

TEST(Tensor, FreshTensorIsZeroInitialized) {
  Tensor t(Shape{2, 3});
  EXPECT_EQ(t.rank(), 2u);
  EXPECT_EQ(t.numel(), 6u);
  for (std::size_t i = 0; i < 2; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      EXPECT_FLOAT_EQ(t.at({i, j}), 0.0f);
    }
  }
}

TEST(Tensor, ConstructFromDataAndReadBack) {
  Tensor t(Shape{2, 2}, {1, 2, 3, 4});
  EXPECT_FLOAT_EQ(t.at({0, 0}), 1.0f);
  EXPECT_FLOAT_EQ(t.at({0, 1}), 2.0f);
  EXPECT_FLOAT_EQ(t.at({1, 0}), 3.0f);
  EXPECT_FLOAT_EQ(t.at({1, 1}), 4.0f);
}

TEST(Tensor, MismatchedDataSizeThrows) {
  EXPECT_THROW(Tensor(Shape{2, 2}, {1, 2, 3}), std::invalid_argument);
}

TEST(Tensor, OutOfRangeIndexThrows) {
  Tensor t(Shape{2, 2}, {1, 2, 3, 4});
  EXPECT_THROW(t.at({2, 0}), std::out_of_range);
}

TEST(Tensor, WrongRankIndexThrows) {
  Tensor t(Shape{2, 2}, {1, 2, 3, 4});
  EXPECT_THROW(t.at({0}), std::invalid_argument);
}

TEST(Tensor, ScalarHasRankZero) {
  Tensor s = Tensor::scalar(42.0f);
  EXPECT_EQ(s.rank(), 0u);
  EXPECT_EQ(s.numel(), 1u);
  EXPECT_FLOAT_EQ(s.at({}), 42.0f);
}

TEST(Tensor, EdgeDimensionsZeroSizedAxis) {
  Tensor t(Shape{0, 5});
  EXPECT_EQ(t.numel(), 0u);
  EXPECT_TRUE(t.is_contiguous());
}

TEST(Tensor, FreshTensorIsContiguous) {
  Tensor t(Shape{2, 3, 4});
  EXPECT_TRUE(t.is_contiguous());
}

TEST(Tensor, ReshapeSharesStorageAndPreservesData) {
  Tensor t(Shape{2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor r = t.reshape(Shape{3, 2});
  EXPECT_EQ(r.shape(), Shape({3, 2}));
  EXPECT_FLOAT_EQ(r.at({0, 0}), 1.0f);
  EXPECT_FLOAT_EQ(r.at({0, 1}), 2.0f);
  EXPECT_FLOAT_EQ(r.at({2, 1}), 6.0f);
  // Shared storage: mutating through the view is visible via the original.
  r.at({0, 0}) = 99.0f;
  EXPECT_FLOAT_EQ(t.at({0, 0}), 99.0f);
}

TEST(Tensor, ReshapeWrongElementCountThrows) {
  Tensor t(Shape{2, 3});
  EXPECT_THROW(t.reshape(Shape{4, 4}), std::invalid_argument);
}

TEST(Tensor, ReshapeAfterTransposeThrowsWithoutCopy) {
  Tensor t(Shape{2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor transposed = t.transpose();
  EXPECT_FALSE(transposed.is_contiguous());
  EXPECT_THROW(transposed.reshape(Shape{6}), std::invalid_argument);
  // But reshape works fine on a materialized contiguous copy.
  Tensor reshaped = transposed.contiguous_copy().reshape(Shape{6});
  EXPECT_EQ(reshaped.numel(), 6u);
}

TEST(Tensor, TransposeSwapsShapeWithoutCopyingData) {
  Tensor t(Shape{2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor tp = t.transpose();
  EXPECT_EQ(tp.shape(), Shape({3, 2}));
  EXPECT_FLOAT_EQ(tp.at({0, 0}), 1.0f);
  EXPECT_FLOAT_EQ(tp.at({1, 0}), 2.0f);
  EXPECT_FLOAT_EQ(tp.at({2, 1}), 6.0f);
}

TEST(Tensor, TransposeOnNonRank2WithoutArgsThrows) {
  Tensor t(Shape{2, 3, 4});
  EXPECT_THROW(t.transpose(), std::invalid_argument);
  Tensor ok = t.transpose(0, 2);
  EXPECT_EQ(ok.shape(), Shape({4, 3, 2}));
}

TEST(Tensor, TransposeOutOfRangeDimThrows) {
  Tensor t(Shape{2, 3});
  EXPECT_THROW(t.transpose(0, 5), std::invalid_argument);
}

TEST(Tensor, ContiguousCopyOfTransposedMatchesLogicalLayout) {
  Tensor t(Shape{2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor copy = t.transpose().contiguous_copy();
  EXPECT_TRUE(copy.is_contiguous());
  EXPECT_EQ(copy.shape(), Shape({3, 2}));
  EXPECT_FLOAT_EQ(copy.at({0, 0}), 1.0f);
  EXPECT_FLOAT_EQ(copy.at({0, 1}), 4.0f);
  EXPECT_FLOAT_EQ(copy.at({2, 1}), 6.0f);
}

TEST(Tensor, ContiguousCopyIsIndependentStorage) {
  Tensor t(Shape{2}, {1, 2});
  Tensor copy = t.contiguous_copy();
  copy.at({0}) = 999.0f;
  EXPECT_FLOAT_EQ(t.at({0}), 1.0f);
}
