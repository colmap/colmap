// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/math/spanning_tree.h"

#include <queue>

#include <boost/pending/disjoint_sets.hpp>

namespace colmap {
namespace {

// Build parent pointers from adjacency list using BFS from root.
void BuildParentsFromAdjacencyList(
    const std::vector<std::vector<int>>& adjacency_list,
    int root,
    std::vector<int>& parents) {
  const int num_nodes = static_cast<int>(adjacency_list.size());
  parents.assign(num_nodes, -1);
  parents[root] = root;

  std::vector<char> visited(num_nodes, false);
  visited[root] = true;

  std::queue<int> queue;
  queue.push(root);

  while (!queue.empty()) {
    const int current = queue.front();
    queue.pop();

    for (const int neighbor : adjacency_list[current]) {
      if (!visited[neighbor]) {
        visited[neighbor] = true;
        parents[neighbor] = current;
        queue.push(neighbor);
      }
    }
  }
}

SpanningTree ComputeSpanningTreeInternal(
    int num_nodes,
    const std::vector<std::pair<int, int>>& edges,
    const std::vector<float>& weights,
    int root,
    bool maximize) {
  SpanningTree tree;
  if (num_nodes <= 0) {
    return tree;
  }

  // Keep only edge indices in the priority queue instead of materializing a
  // second, bidirectional copy of the input graph.
  const auto compare = [&weights, maximize](size_t i, size_t j) {
    return maximize ? weights[i] < weights[j] : weights[i] > weights[j];
  };
  std::priority_queue<size_t, std::vector<size_t>, decltype(compare)> queue(
      compare);
  for (size_t i = 0; i < edges.size(); ++i) {
    queue.push(i);
  }

  // Run Kruskal's algorithm, retaining adjacency only for the selected tree.
  boost::disjoint_sets_with_storage<> sets(num_nodes);
  std::vector<std::vector<int>> adjacency_list(num_nodes);
  int num_tree_edges = 0;
  while (!queue.empty() && num_tree_edges < num_nodes - 1) {
    const auto [source, target] = edges[queue.top()];
    queue.pop();
    const auto source_root = sets.find_set(source);
    const auto target_root = sets.find_set(target);
    if (source_root == target_root) {
      continue;
    }
    sets.link(source_root, target_root);
    adjacency_list[source].push_back(target);
    adjacency_list[target].push_back(source);
    ++num_tree_edges;
  }

  // Build parent pointers via BFS from specified root.
  tree.root = root;
  BuildParentsFromAdjacencyList(adjacency_list, tree.root, tree.parents);

  return tree;
}

}  // namespace

SpanningTree ComputeMaximumSpanningTree(
    int num_nodes,
    const std::vector<std::pair<int, int>>& edges,
    const std::vector<float>& weights,
    int root) {
  return ComputeSpanningTreeInternal(num_nodes, edges, weights, root, true);
}

SpanningTree ComputeMinimumSpanningTree(
    int num_nodes,
    const std::vector<std::pair<int, int>>& edges,
    const std::vector<float>& weights,
    int root) {
  return ComputeSpanningTreeInternal(num_nodes, edges, weights, root, false);
}

}  // namespace colmap
