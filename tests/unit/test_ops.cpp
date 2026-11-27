#include "tge/ops.hpp"

#include <gtest/gtest.h>

#include <cmath>

using namespace tge;

TEST(Ops, AddSameShape) {
  Tensor a(Shape{2, 2}, {1, 2, 3, 4});
  Tensor b(Shape{2, 2}, {10, 20, 30, 40});
  Tensor c = add(a, b);
  EXPECT_EQ(c.shape(), Shape({2, 2}));
  EXPECT_FLOAT_EQ(c.at({0, 0}), 11.0f);
  EXPECT_FLOAT_EQ(c.at({1, 1}), 44.0f);
}

TEST(Ops, SubMulDiv) {
  Tensor a(Shape{2}, {10, 20});
  Tensor b(Shape{2}, {3, 4});
  EXPECT_FLOAT_EQ(sub(a, b).at({0}), 7.0f);
  EXPECT_FLOAT_EQ(mul(a, b).at({1}), 80.0f);
  EXPECT_FLOAT_EQ(div(a, b).at({0}), 10.0f / 3.0f);
}

TEST(Ops, BroadcastScalarOverMatrix) {
  Tensor a(Shape{2, 2}, {1, 2, 3, 4});
  Tensor b = Tensor::scalar(10.0f);
  Tensor c = add(a, b);
  EXPECT_EQ(c.shape(), Shape({2, 2}));
  EXPECT_FLOAT_EQ(c.at({0, 0}), 11.0f);
  EXPECT_FLOAT_EQ(c.at({1, 1}), 14.0f);
}

TEST(Ops, BroadcastRowVectorOverMatrix) {
  Tensor a(Shape{2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor row(Shape{3}, {10, 20, 30});
  Tensor c = add(a, row);
  EXPECT_EQ(c.shape(), Shape({2, 3}));
  EXPECT_FLOAT_EQ(c.at({0, 0}), 11.0f);
  EXPECT_FLOAT_EQ(c.at({0, 2}), 33.0f);
  EXPECT_FLOAT_EQ(c.at({1, 0}), 14.0f);
  EXPECT_FLOAT_EQ(c.at({1, 2}), 36.0f);
}

TEST(Ops, BroadcastColumnOverMatrix) {
  Tensor a(Shape{2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor col(Shape{2, 1}, {100, 200});
  Tensor c = add(a, col);
  EXPECT_FLOAT_EQ(c.at({0, 0}), 101.0f);
  EXPECT_FLOAT_EQ(c.at({0, 2}), 103.0f);
  EXPECT_FLOAT_EQ(c.at({1, 0}), 204.0f);
}

TEST(Ops, IncompatibleBroadcastShapesThrow) {
  Tensor a(Shape{2, 3});
  Tensor b(Shape{2, 4});
  EXPECT_THROW(add(a, b), std::invalid_argument);
}

TEST(Ops, Relu) {
  Tensor t(Shape{4}, {-2, -0.5f, 0, 3});
  Tensor r = relu(t);
  EXPECT_FLOAT_EQ(r.at({0}), 0.0f);
  EXPECT_FLOAT_EQ(r.at({1}), 0.0f);
  EXPECT_FLOAT_EQ(r.at({2}), 0.0f);
  EXPECT_FLOAT_EQ(r.at({3}), 3.0f);
}

TEST(Ops, ReluOnTransposedView) {
  Tensor t(Shape{2, 2}, {-1, 2, -3, 4});
  Tensor r = relu(t.transpose());
  EXPECT_EQ(r.shape(), Shape({2, 2}));
  EXPECT_FLOAT_EQ(r.at({0, 0}), 0.0f);  // was t[0][0] = -1
  EXPECT_FLOAT_EQ(r.at({1, 0}), 2.0f);  // was t[0][1] = 2
}

TEST(Ops, Sigmoid) {
  Tensor t(Shape{1}, {0.0f});
  Tensor s = sigmoid(t);
  EXPECT_NEAR(s.at({0}), 0.5f, 1e-6f);
}

TEST(Ops, SumAndMean) {
  Tensor t(Shape{2, 2}, {1, 2, 3, 4});
  EXPECT_FLOAT_EQ(sum(t).at({}), 10.0f);
  EXPECT_FLOAT_EQ(mean(t).at({}), 2.5f);
}

TEST(Ops, MeanOfEmptyTensorThrows) {
  Tensor t(Shape{0});
  EXPECT_THROW(mean(t), std::invalid_argument);
}

TEST(Ops, SoftmaxRowsSumToOne) {
  Tensor t(Shape{2, 3}, {1, 2, 3, 1, 1, 1});
  Tensor s = softmax(t);
  float row0 = s.at({0, 0}) + s.at({0, 1}) + s.at({0, 2});
  float row1 = s.at({1, 0}) + s.at({1, 1}) + s.at({1, 2});
  EXPECT_NEAR(row0, 1.0f, 1e-5f);
  EXPECT_NEAR(row1, 1.0f, 1e-5f);
  // Uniform input -> uniform output.
  EXPECT_NEAR(s.at({1, 0}), 1.0f / 3.0f, 1e-5f);
}

TEST(Ops, SoftmaxIsNumericallyStableForLargeInputs) {
  Tensor t(Shape{1, 3}, {1000.0f, 1001.0f, 1002.0f});
  Tensor s = softmax(t);
  float total = s.at({0, 0}) + s.at({0, 1}) + s.at({0, 2});
  EXPECT_NEAR(total, 1.0f, 1e-5f);
  EXPECT_FALSE(std::isnan(s.at({0, 0})));
}

TEST(Ops, SoftmaxOnRankZeroThrows) {
  Tensor t = Tensor::scalar(1.0f);
  EXPECT_THROW(softmax(t), std::invalid_argument);
}
