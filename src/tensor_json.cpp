#include "tge/tensor_json.hpp"

#include <stdexcept>

namespace tge {

nlohmann::json tensor_to_json(const Tensor& t) {
  Tensor contiguous = t.is_contiguous() ? t : t.contiguous_copy();
  nlohmann::json j;
  j["shape"] = contiguous.shape();
  j["data"] = std::vector<float>(contiguous.raw_data(), contiguous.raw_data() + contiguous.numel());
  return j;
}

Tensor tensor_from_json(const nlohmann::json& j) {
  if (!j.contains("shape") || !j.contains("data")) {
    throw std::invalid_argument("tensor_from_json: object must have \"shape\" and \"data\"");
  }
  Shape shape = j.at("shape").get<Shape>();
  std::vector<float> data = j.at("data").get<std::vector<float>>();
  return Tensor(std::move(shape), std::move(data));
}

nlohmann::json feeds_to_json(const std::map<std::string, Tensor>& feeds) {
  nlohmann::json j = nlohmann::json::object();
  for (const auto& [id, tensor] : feeds) {
    j[id] = tensor_to_json(tensor);
  }
  return j;
}

std::map<std::string, Tensor> feeds_from_json(const nlohmann::json& j) {
  std::map<std::string, Tensor> feeds;
  for (auto it = j.begin(); it != j.end(); ++it) {
    feeds.emplace(it.key(), tensor_from_json(it.value()));
  }
  return feeds;
}

GraphFile graph_from_json(const nlohmann::json& j) {
  if (!j.contains("nodes")) {
    throw std::invalid_argument("graph_from_json: object must have a \"nodes\" array");
  }
  GraphFile result;
  for (const auto& node_json : j.at("nodes")) {
    Node node;
    node.id = node_json.at("id").get<std::string>();
    node.op = op_type_from_string(node_json.at("op").get<std::string>());
    if (node_json.contains("inputs")) {
      node.inputs = node_json.at("inputs").get<std::vector<std::string>>();
    }
    if (node.op == OpType::Const) {
      node.const_value = tensor_from_json(node_json);
    }
    result.graph.add_node(std::move(node));
  }
  if (j.contains("outputs")) {
    result.outputs = j.at("outputs").get<std::vector<std::string>>();
  } else {
    result.outputs = result.graph.insertion_order();
  }
  return result;
}

}  // namespace tge
