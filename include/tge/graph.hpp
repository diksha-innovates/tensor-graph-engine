#pragma once

#include <map>
#include <optional>
#include <string>
#include <vector>

#include "tge/tensor.hpp"

namespace tge {

enum class OpType { Input, Const, Add, Sub, Mul, Div, MatMul, Relu, Sigmoid, Sum, Mean, Softmax };

std::string to_string(OpType op);
OpType op_type_from_string(const std::string& name);  // throws std::invalid_argument if unknown

struct Node {
  std::string id;
  OpType op;
  std::vector<std::string> inputs;       // dependency node ids; order matters for binary ops
  std::optional<Tensor> const_value;     // set iff op == Const
};

// A computation DAG: each node is one op, its inputs are other
// nodes' ids. No autodiff -- this project only implements forward
// execution (see README "Limitations": autodiff would need a
// separate backward-pass graph construction and gradient rules per
// op, which isn't implemented here, so it's documented as
// unsupported rather than half-built).
class Graph {
 public:
  // Throws std::invalid_argument if a node with this id already exists.
  void add_node(Node node);

  // Kahn's algorithm. Throws std::invalid_argument if any node's
  // `inputs` references an id not present in the graph, or if the
  // graph contains a cycle (the topological order would be shorter
  // than the node count -- that's the detection mechanism, not a
  // separate DFS pass).
  std::vector<std::string> topological_order() const;

  // Executes every node in topological order exactly once, using
  // `feeds` to supply the tensor for every Input node. The returned
  // map holds every node's computed output, keyed by id -- so a node
  // referenced as an input by multiple downstream nodes is computed
  // once and the cached Tensor (cheap: shared_ptr-backed storage, see
  // tensor.hpp) is reused for each consumer, not recomputed per edge.
  // Throws std::invalid_argument on a missing feed, wrong input
  // arity for an op, or (propagated from ops.cpp/matmul.cpp) a shape
  // mismatch.
  std::map<std::string, Tensor> run(const std::map<std::string, Tensor>& feeds) const;

  const std::map<std::string, Node>& nodes() const noexcept { return nodes_; }
  const std::vector<std::string>& insertion_order() const noexcept { return insertion_order_; }

 private:
  std::map<std::string, Node> nodes_;
  std::vector<std::string> insertion_order_;
};

}  // namespace tge
