#pragma once

#include <map>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "tge/graph.hpp"
#include "tge/tensor.hpp"

namespace tge {

// {"shape": [d0, d1, ...], "data": [flat row-major floats]}
nlohmann::json tensor_to_json(const Tensor& t);
Tensor tensor_from_json(const nlohmann::json& j);

// {"x": {"shape": [...], "data": [...]}, "w": {...}, ...}
nlohmann::json feeds_to_json(const std::map<std::string, Tensor>& feeds);
std::map<std::string, Tensor> feeds_from_json(const nlohmann::json& j);

struct GraphFile {
  Graph graph;
  std::vector<std::string> outputs;
};

// {
//   "nodes": [
//     {"id": "x", "op": "input"},
//     {"id": "w", "op": "const", "shape": [2, 2], "data": [1, 2, 3, 4]},
//     {"id": "y", "op": "matmul", "inputs": ["x", "w"]}
//   ],
//   "outputs": ["y"]
// }
// See README "JSON graph format" for the full node-shape reference
// per op. Throws std::invalid_argument (via Graph/OpType/nlohmann::json
// itself) on any malformed input -- there is no silent recovery.
GraphFile graph_from_json(const nlohmann::json& j);

}  // namespace tge
