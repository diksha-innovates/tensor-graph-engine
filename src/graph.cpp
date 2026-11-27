#include "tge/graph.hpp"

#include <deque>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "tge/matmul.hpp"
#include "tge/ops.hpp"

namespace tge {

std::string to_string(OpType op) {
  switch (op) {
    case OpType::Input: return "input";
    case OpType::Const: return "const";
    case OpType::Add: return "add";
    case OpType::Sub: return "sub";
    case OpType::Mul: return "mul";
    case OpType::Div: return "div";
    case OpType::MatMul: return "matmul";
    case OpType::Relu: return "relu";
    case OpType::Sigmoid: return "sigmoid";
    case OpType::Sum: return "sum";
    case OpType::Mean: return "mean";
    case OpType::Softmax: return "softmax";
  }
  throw std::invalid_argument("to_string(OpType): unhandled enum value");
}

OpType op_type_from_string(const std::string& name) {
  static const std::unordered_map<std::string, OpType> kByName = {
      {"input", OpType::Input},   {"const", OpType::Const}, {"add", OpType::Add},
      {"sub", OpType::Sub},       {"mul", OpType::Mul},     {"div", OpType::Div},
      {"matmul", OpType::MatMul}, {"relu", OpType::Relu},   {"sigmoid", OpType::Sigmoid},
      {"sum", OpType::Sum},       {"mean", OpType::Mean},   {"softmax", OpType::Softmax},
  };
  auto it = kByName.find(name);
  if (it == kByName.end()) {
    throw std::invalid_argument("unknown graph op: \"" + name + "\"");
  }
  return it->second;
}

namespace {

std::size_t expected_arity(OpType op) {
  switch (op) {
    case OpType::Input:
    case OpType::Const:
      return 0;
    case OpType::Add:
    case OpType::Sub:
    case OpType::Mul:
    case OpType::Div:
    case OpType::MatMul:
      return 2;
    case OpType::Relu:
    case OpType::Sigmoid:
    case OpType::Sum:
    case OpType::Mean:
    case OpType::Softmax:
      return 1;
  }
  throw std::invalid_argument("expected_arity(OpType): unhandled enum value");
}

}  // namespace

void Graph::add_node(Node node) {
  if (nodes_.count(node.id) != 0) {
    throw std::invalid_argument("Graph::add_node: duplicate node id \"" + node.id + "\"");
  }
  std::size_t want = expected_arity(node.op);
  if (node.inputs.size() != want) {
    std::ostringstream msg;
    msg << "Graph::add_node: node \"" << node.id << "\" (" << to_string(node.op) << ") expects "
        << want << " input(s), got " << node.inputs.size();
    throw std::invalid_argument(msg.str());
  }
  if (node.op == OpType::Const && !node.const_value.has_value()) {
    throw std::invalid_argument("Graph::add_node: const node \"" + node.id +
                                 "\" has no const_value");
  }
  insertion_order_.push_back(node.id);
  nodes_.emplace(node.id, std::move(node));
}

std::vector<std::string> Graph::topological_order() const {
  std::unordered_map<std::string, std::size_t> in_degree;
  std::unordered_map<std::string, std::vector<std::string>> dependents;
  for (const auto& id : insertion_order_) {
    in_degree[id] = 0;
  }
  for (const auto& id : insertion_order_) {
    const Node& node = nodes_.at(id);
    for (const auto& dep : node.inputs) {
      if (nodes_.count(dep) == 0) {
        throw std::invalid_argument("Graph: node \"" + id + "\" references unknown input \"" +
                                     dep + "\"");
      }
      dependents[dep].push_back(id);
      in_degree[id] += 1;
    }
  }

  std::deque<std::string> queue;
  for (const auto& id : insertion_order_) {
    if (in_degree[id] == 0) queue.push_back(id);
  }

  std::vector<std::string> order;
  order.reserve(nodes_.size());
  while (!queue.empty()) {
    std::string id = queue.front();
    queue.pop_front();
    order.push_back(id);
    for (const auto& dependent : dependents[id]) {
      if (--in_degree[dependent] == 0) queue.push_back(dependent);
    }
  }

  if (order.size() != nodes_.size()) {
    throw std::invalid_argument("Graph: cycle detected (topological sort could only order " +
                                 std::to_string(order.size()) + " of " +
                                 std::to_string(nodes_.size()) + " nodes)");
  }
  return order;
}

std::map<std::string, Tensor> Graph::run(const std::map<std::string, Tensor>& feeds) const {
  std::vector<std::string> order = topological_order();
  std::map<std::string, Tensor> cache;

  for (const auto& id : order) {
    const Node& node = nodes_.at(id);
    switch (node.op) {
      case OpType::Input: {
        auto it = feeds.find(id);
        if (it == feeds.end()) {
          throw std::invalid_argument("Graph::run: no feed tensor supplied for input \"" + id +
                                       "\"");
        }
        cache.emplace(id, it->second);
        break;
      }
      case OpType::Const:
        cache.emplace(id, *node.const_value);
        break;
      case OpType::Add:
        cache.emplace(id, add(cache.at(node.inputs[0]), cache.at(node.inputs[1])));
        break;
      case OpType::Sub:
        cache.emplace(id, sub(cache.at(node.inputs[0]), cache.at(node.inputs[1])));
        break;
      case OpType::Mul:
        cache.emplace(id, mul(cache.at(node.inputs[0]), cache.at(node.inputs[1])));
        break;
      case OpType::Div:
        cache.emplace(id, div(cache.at(node.inputs[0]), cache.at(node.inputs[1])));
        break;
      case OpType::MatMul:
        cache.emplace(id, matmul(cache.at(node.inputs[0]), cache.at(node.inputs[1])));
        break;
      case OpType::Relu:
        cache.emplace(id, relu(cache.at(node.inputs[0])));
        break;
      case OpType::Sigmoid:
        cache.emplace(id, sigmoid(cache.at(node.inputs[0])));
        break;
      case OpType::Sum:
        cache.emplace(id, sum(cache.at(node.inputs[0])));
        break;
      case OpType::Mean:
        cache.emplace(id, mean(cache.at(node.inputs[0])));
        break;
      case OpType::Softmax:
        cache.emplace(id, softmax(cache.at(node.inputs[0])));
        break;
    }
  }
  return cache;
}

}  // namespace tge
