#include "tge/graph.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>

using namespace tge;

namespace {

Node make_node(std::string id, OpType op, std::vector<std::string> inputs = {},
                std::optional<Tensor> const_value = std::nullopt) {
  Node n;
  n.id = std::move(id);
  n.op = op;
  n.inputs = std::move(inputs);
  n.const_value = std::move(const_value);
  return n;
}

std::size_t position_of(const std::vector<std::string>& order, const std::string& id) {
  return static_cast<std::size_t>(std::find(order.begin(), order.end(), id) - order.begin());
}

}  // namespace

TEST(Graph, DuplicateNodeIdThrows) {
  Graph g;
  g.add_node(make_node("x", OpType::Input));
  EXPECT_THROW(g.add_node(make_node("x", OpType::Input)), std::invalid_argument);
}

TEST(Graph, WrongArityThrows) {
  Graph g;
  g.add_node(make_node("x", OpType::Input));
  // relu expects exactly 1 input.
  EXPECT_THROW(g.add_node(make_node("y", OpType::Relu, {"x", "x"})), std::invalid_argument);
}

TEST(Graph, ConstNodeWithoutValueThrows) {
  Graph g;
  Node n;
  n.id = "c";
  n.op = OpType::Const;
  EXPECT_THROW(g.add_node(n), std::invalid_argument);
}

TEST(Graph, UnknownInputReferenceThrows) {
  Graph g;
  g.add_node(make_node("y", OpType::Relu, {"does_not_exist"}));
  EXPECT_THROW(g.topological_order(), std::invalid_argument);
}

TEST(Graph, SimpleCycleIsDetected) {
  Graph g;
  g.add_node(make_node("a", OpType::Relu, {"b"}));
  g.add_node(make_node("b", OpType::Relu, {"a"}));
  EXPECT_THROW(g.topological_order(), std::invalid_argument);
}

TEST(Graph, LinearChainTopologicalOrderRespectsDependencies) {
  Graph g;
  g.add_node(make_node("x", OpType::Input));
  g.add_node(make_node("y", OpType::Relu, {"x"}));
  g.add_node(make_node("z", OpType::Sigmoid, {"y"}));
  auto order = g.topological_order();
  ASSERT_EQ(order.size(), 3u);
  EXPECT_LT(position_of(order, "x"), position_of(order, "y"));
  EXPECT_LT(position_of(order, "y"), position_of(order, "z"));
}

TEST(Graph, DiamondDependencyExecutesCorrectlyAndEachNodeOnce) {
  // a -> b -> d
  // a -> c -> d   (d depends on both b and c, both of which depend on a)
  Graph g;
  g.add_node(make_node("a", OpType::Input));
  g.add_node(make_node("b", OpType::Relu, {"a"}));
  g.add_node(make_node("c", OpType::Sigmoid, {"a"}));
  g.add_node(make_node("d", OpType::Add, {"b", "c"}));

  auto order = g.topological_order();
  EXPECT_LT(position_of(order, "a"), position_of(order, "b"));
  EXPECT_LT(position_of(order, "a"), position_of(order, "c"));
  EXPECT_LT(position_of(order, "b"), position_of(order, "d"));
  EXPECT_LT(position_of(order, "c"), position_of(order, "d"));

  Tensor input(Shape{1}, {2.0f});
  auto results = g.run({{"a", input}});
  ASSERT_EQ(results.size(), 4u);
  float expected_b = 2.0f;                               // relu(2) = 2
  float expected_c = 1.0f / (1.0f + std::exp(-2.0f));    // sigmoid(2)
  EXPECT_NEAR(results.at("d").at({0}), expected_b + expected_c, 1e-5f);
}

TEST(Graph, MissingFeedThrows) {
  Graph g;
  g.add_node(make_node("x", OpType::Input));
  EXPECT_THROW(g.run({}), std::invalid_argument);
}

TEST(Graph, ConstNodeDoesNotNeedAFeed) {
  Graph g;
  g.add_node(make_node("w", OpType::Const, {}, Tensor(Shape{2}, {1, 2})));
  auto results = g.run({});
  EXPECT_FLOAT_EQ(results.at("w").at({0}), 1.0f);
}

TEST(Graph, MatMulThenReluEndToEnd) {
  Graph g;
  g.add_node(make_node("x", OpType::Input));
  g.add_node(make_node("w", OpType::Const, {}, Tensor(Shape{2, 2}, {1, 2, 3, 4})));
  g.add_node(make_node("y", OpType::MatMul, {"x", "w"}));
  g.add_node(make_node("z", OpType::Relu, {"y"}));

  Tensor x(Shape{2, 2}, {1, -1, -1, 1});
  auto results = g.run({{"x", x}});
  Tensor& z = results.at("z");
  // Hand-verified in the CLI smoke test too: x @ w = [[-2,-2],[2,2]],
  // relu -> [[0,0],[2,2]].
  EXPECT_FLOAT_EQ(z.at({0, 0}), 0.0f);
  EXPECT_FLOAT_EQ(z.at({0, 1}), 0.0f);
  EXPECT_FLOAT_EQ(z.at({1, 0}), 2.0f);
  EXPECT_FLOAT_EQ(z.at({1, 1}), 2.0f);
}

TEST(Graph, OpTypeStringRoundTrip) {
  for (OpType op : {OpType::Input, OpType::Const, OpType::Add, OpType::Sub, OpType::Mul,
                     OpType::Div, OpType::MatMul, OpType::Relu, OpType::Sigmoid, OpType::Sum,
                     OpType::Mean, OpType::Softmax}) {
    EXPECT_EQ(op_type_from_string(to_string(op)), op);
  }
}

TEST(Graph, UnknownOpNameThrows) {
  EXPECT_THROW(op_type_from_string("not_a_real_op"), std::invalid_argument);
}
