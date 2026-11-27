// Cross-checks tge's own ops against fixed-seed NumPy reference cases
// recorded in testdata/*.json (see testdata/generate_testdata.py).
// This is deliberately a *second*, independent implementation of the
// same math (NumPy, not this codebase) -- the kind of test a unit
// test asserting tge's own output against itself can never be (see
// the http-proxy-server sibling project's README "What I learned" for
// why that distinction matters).
#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>

#include "tge/matmul.hpp"
#include "tge/ops.hpp"
#include "tge/tensor_json.hpp"

using namespace tge;

namespace {

#ifndef TGE_TESTDATA_DIR
#define TGE_TESTDATA_DIR "testdata"
#endif

struct Case {
  std::string op;
  std::vector<Tensor> inputs;
  Tensor expected;
  float tolerance;
};

Case load_case(const std::string& name) {
  std::ifstream in(std::filesystem::path(TGE_TESTDATA_DIR) / (name + ".json"));
  if (!in) {
    throw std::runtime_error("could not open testdata case: " + name);
  }
  nlohmann::json j;
  in >> j;
  std::string op = j.at("op").get<std::string>();
  std::vector<Tensor> inputs;
  for (const auto& input_json : j.at("inputs")) {
    inputs.push_back(tensor_from_json(input_json));
  }
  Tensor expected = tensor_from_json(j.at("expected"));
  float tolerance = j.at("tolerance").get<float>();
  return Case{std::move(op), std::move(inputs), std::move(expected), tolerance};
}

void expect_matches(const Tensor& actual, const Case& c) {
  ASSERT_EQ(actual.shape(), c.expected.shape());
  Tensor actual_c = actual.is_contiguous() ? actual : actual.contiguous_copy();
  for (std::size_t i = 0; i < actual_c.numel(); ++i) {
    EXPECT_NEAR(actual_c.raw_data()[i], c.expected.raw_data()[i], c.tolerance)
        << "mismatch at flat index " << i << " for case op=" << c.op;
  }
}

}  // namespace

TEST(NumpyReference, Add) {
  Case c = load_case("add_4x5");
  expect_matches(add(c.inputs[0], c.inputs[1]), c);
}

TEST(NumpyReference, Sub) {
  Case c = load_case("sub_4x5");
  expect_matches(sub(c.inputs[0], c.inputs[1]), c);
}

TEST(NumpyReference, Mul) {
  Case c = load_case("mul_4x5");
  expect_matches(mul(c.inputs[0], c.inputs[1]), c);
}

TEST(NumpyReference, Div) {
  Case c = load_case("div_4x5");
  expect_matches(div(c.inputs[0], c.inputs[1]), c);
}

TEST(NumpyReference, AddBroadcastRow) {
  Case c = load_case("add_broadcast_row");
  expect_matches(add(c.inputs[0], c.inputs[1]), c);
}

TEST(NumpyReference, MulBroadcastColumn) {
  Case c = load_case("mul_broadcast_col");
  expect_matches(mul(c.inputs[0], c.inputs[1]), c);
}

TEST(NumpyReference, Relu) {
  Case c = load_case("relu_6x7");
  expect_matches(relu(c.inputs[0]), c);
}

TEST(NumpyReference, Sigmoid) {
  Case c = load_case("sigmoid_6x7");
  expect_matches(sigmoid(c.inputs[0]), c);
}

TEST(NumpyReference, Sum) {
  Case c = load_case("sum_3x8");
  expect_matches(sum(c.inputs[0]), c);
}

TEST(NumpyReference, Mean) {
  Case c = load_case("mean_3x8");
  expect_matches(mean(c.inputs[0]), c);
}

TEST(NumpyReference, Softmax) {
  Case c = load_case("softmax_5x9");
  expect_matches(softmax(c.inputs[0]), c);
}

TEST(NumpyReference, SoftmaxLargeValuesStillMatchesNumpy) {
  Case c = load_case("softmax_large_values");
  expect_matches(softmax(c.inputs[0]), c);
}

TEST(NumpyReference, MatMulNonSquare) {
  Case c = load_case("matmul_8x13x6");
  expect_matches(matmul(c.inputs[0], c.inputs[1]), c);
}

TEST(NumpyReference, MatMul64x64) {
  Case c = load_case("matmul_64x64");
  expect_matches(matmul(c.inputs[0], c.inputs[1]), c);
}
