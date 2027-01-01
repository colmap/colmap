// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/math/spanning_tree.h"

#include <algorithm>
#include <array>
#include <cmath>

#include <gtest/gtest.h>

namespace colmap {
namespace {

// Helper to compute total weight of edges in the spanning tree.
float ComputeTreeWeight(const SpanningTree& tree,
                        const std::vector<std::pair<int, int>>& edges,
                        const std::vector<float>& weights) {
  float total = 0;
  for (size_t i = 0; i < edges.size(); ++i) {
    int u = edges[i].first;
    int v = edges[i].second;
    // Check if this edge is in the tree (either direction).
    if (tree.parents[u] == v || tree.parents[v] == u) {
      total += weights[i];
    }
  }
  return total;
}

TEST(SpanningTree, Nominal) {
  // Triangle: edges with weights 1, 2, 3.
  // Max spanning tree uses edges 2+3=5, min uses 1+2=3.
  const std::vector<std::pair<int, int>> edges = {{0, 1}, {1, 2}, {0, 2}};
  const std::vector<float> weights = {1.0f, 2.0f, 3.0f};

  const SpanningTree max_tree = ComputeMaximumSpanningTree(3, edges, weights);
  const SpanningTree min_tree = ComputeMinimumSpanningTree(3, edges, weights);

  EXPECT_EQ(ComputeTreeWeight(max_tree, edges, weights), 5.0f);
  EXPECT_EQ(ComputeTreeWeight(min_tree, edges, weights), 3.0f);
}

TEST(SpanningTree, DisconnectedGraph) {
  // Two components: {0,1} and {2,3}. Only component containing root is
  // included.
  const std::vector<std::pair<int, int>> edges = {{0, 1}, {2, 3}};
  const std::vector<float> weights = {1.0f, 2.0f};

  // Root at 0: includes {0,1}, excludes {2,3}.
  const SpanningTree tree0 = ComputeMaximumSpanningTree(4, edges, weights, 0);
  EXPECT_EQ(tree0.root, 0);
  EXPECT_EQ(tree0.parents[0], 0);
  EXPECT_EQ(tree0.parents[1], 0);
  EXPECT_EQ(tree0.parents[2], -1);
  EXPECT_EQ(tree0.parents[3], -1);

  // Root at 2: includes {2,3}, excludes {0,1}.
  const SpanningTree tree2 = ComputeMaximumSpanningTree(4, edges, weights, 2);
  EXPECT_EQ(tree2.root, 2);
  EXPECT_EQ(tree2.parents[0], -1);
  EXPECT_EQ(tree2.parents[1], -1);
  EXPECT_EQ(tree2.parents[2], 2);
  EXPECT_EQ(tree2.parents[3], 2);
}

TEST(SpanningTree, MaximumPreservesWeightOrdering) {
  const std::array<std::pair<int, int>, 3> edges = {{{0, 1}, {0, 2}, {1, 2}}};
  const std::array<float, 3> weights = {1.0f, 0.1f, std::nextafter(0.1f, 1.0f)};
  std::array<int, 3> order = {0, 1, 2};
  do {
    std::vector<std::pair<int, int>> ordered_edges;
    std::vector<float> ordered_weights;
    for (const int i : order) {
      ordered_edges.push_back(edges[i]);
      ordered_weights.push_back(weights[i]);
    }
    const SpanningTree tree =
        ComputeMaximumSpanningTree(3, ordered_edges, ordered_weights);
    EXPECT_EQ(tree.parents, (std::vector<int>{0, 0, 1}));
  } while (std::next_permutation(order.begin(), order.end()));
}

TEST(SpanningTree, EmptyGraph) {
  const SpanningTree tree = ComputeMaximumSpanningTree(0, {}, {});
  EXPECT_FALSE(tree.IsValid());
}

TEST(SpanningTree, ParallelEdgesAndSelfLoops) {
  const std::vector<std::pair<int, int>> edges = {
      {0, 1}, {0, 1}, {1, 2}, {2, 3}, {3, 0}, {0, 2}, {2, 2}};
  const std::vector<float> weights = {1, 10, -3, 2, 4, 0, 100};

  EXPECT_EQ(ComputeMaximumSpanningTree(4, edges, weights, 2).parents,
            (std::vector<int>{3, 0, 2, 2}));
  EXPECT_EQ(ComputeMinimumSpanningTree(4, edges, weights, 2).parents,
            (std::vector<int>{2, 2, 2, 2}));
}

}  // namespace
}  // namespace colmap
