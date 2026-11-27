#include <fstream>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
#include <string>

#include "tge/tensor_json.hpp"

namespace {

nlohmann::json load_json_file(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("could not open file: " + path);
  }
  nlohmann::json j;
  in >> j;
  return j;
}

void print_usage() {
  std::cerr << "Usage: graph_runner --graph GRAPH.json [--feeds FEEDS.json]\n"
               "  --graph GRAPH.json   graph definition (see README \"JSON graph format\")\n"
               "  --feeds FEEDS.json   tensors for each \"input\" node, keyed by node id\n"
               "                       (omit if the graph has no input nodes)\n"
               "Prints each requested output tensor as JSON to stdout.\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string graph_path;
  std::string feeds_path;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--graph" && i + 1 < argc) {
      graph_path = argv[++i];
    } else if (arg == "--feeds" && i + 1 < argc) {
      feeds_path = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      print_usage();
      return 0;
    } else {
      std::cerr << "error: unknown or incomplete option: " << arg << "\n";
      print_usage();
      return 2;
    }
  }

  if (graph_path.empty()) {
    std::cerr << "error: --graph is required\n";
    print_usage();
    return 2;
  }

  try {
    tge::GraphFile file = tge::graph_from_json(load_json_file(graph_path));
    std::map<std::string, tge::Tensor> feeds =
        feeds_path.empty() ? std::map<std::string, tge::Tensor>{}
                            : tge::feeds_from_json(load_json_file(feeds_path));

    std::map<std::string, tge::Tensor> results = file.graph.run(feeds);

    nlohmann::json out = nlohmann::json::object();
    for (const auto& output_id : file.outputs) {
      out[output_id] = tge::tensor_to_json(results.at(output_id));
    }
    std::cout << out.dump(2) << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
