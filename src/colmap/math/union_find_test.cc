// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/math/union_find.h"

#include "colmap/util/hash_containers.h"

#include <gtest/gtest.h>

namespace colmap {
namespace {

TEST(UnionFind, DefaultConstructor) {
  UnionFind<int> uf;
  // After construction, each element should be its own parent
  EXPECT_EQ(uf.Find(1), 1);
  EXPECT_EQ(uf.Find(2), 2);
  EXPECT_EQ(uf.Find(3), 3);
}

TEST(UnionFind, Reserve) {
  // Test constructor with expected size parameter
  UnionFind<int> uf;
  uf.Reserve(10);
  EXPECT_EQ(uf.Find(1), 1);
  EXPECT_EQ(uf.Find(2), 2);
}

TEST(UnionFind, FindSingleElement) {
  UnionFind<int> uf;
  // Finding an element for the first time should return itself
  EXPECT_EQ(uf.Find(42), 42);
  // Finding it again should still return itself
  EXPECT_EQ(uf.Find(42), 42);
}

TEST(UnionFind, UnionTwoElements) {
  UnionFind<int> uf;
  // Union two elements
  uf.Union(1, 2);
  // Both should have the same root
  EXPECT_EQ(uf.Find(1), uf.Find(2));
}

TEST(UnionFind, UnionMultiplePairs) {
  UnionFind<int> uf;
  // Union multiple pairs
  uf.Union(1, 2);
  uf.Union(3, 4);
  uf.Union(5, 6);

  // Elements in the same set should have the same root
  EXPECT_EQ(uf.Find(1), uf.Find(2));
  EXPECT_EQ(uf.Find(3), uf.Find(4));
  EXPECT_EQ(uf.Find(5), uf.Find(6));

  // Elements in different sets should have different roots
  EXPECT_NE(uf.Find(1), uf.Find(3));
  EXPECT_NE(uf.Find(1), uf.Find(5));
  EXPECT_NE(uf.Find(3), uf.Find(5));
}

TEST(UnionFind, UnionChain) {
  UnionFind<int> uf;
  // Create a chain: 1-2-3-4-5
  uf.Union(1, 2);
  uf.Union(2, 3);
  uf.Union(3, 4);
  uf.Union(4, 5);

  // All elements should have the same root
  const int root = uf.Find(1);
  EXPECT_EQ(uf.Find(2), root);
  EXPECT_EQ(uf.Find(3), root);
  EXPECT_EQ(uf.Find(4), root);
  EXPECT_EQ(uf.Find(5), root);
}

TEST(UnionFind, UnionTwoSets) {
  UnionFind<int> uf;
  // Create two separate sets
  uf.Union(1, 2);
  uf.Union(3, 4);

  // Verify they are separate
  EXPECT_NE(uf.Find(1), uf.Find(3));

  // Union the two sets
  uf.Union(2, 3);

  // Now all elements should have the same root
  const int root = uf.Find(1);
  EXPECT_EQ(uf.Find(2), root);
  EXPECT_EQ(uf.Find(3), root);
  EXPECT_EQ(uf.Find(4), root);
}

TEST(UnionFind, UnionSameElementTwice) {
  UnionFind<int> uf;
  // Union an element with itself
  uf.Union(1, 1);
  EXPECT_EQ(uf.Find(1), 1);

  // Union two elements, then union them again
  uf.Union(2, 3);
  const int root = uf.Find(2);
  uf.Union(2, 3);
  // Should still have the same root
  EXPECT_EQ(uf.Find(2), root);
  EXPECT_EQ(uf.Find(3), root);
}

TEST(UnionFind, PathCompression) {
  UnionFind<int> uf;
  // Create a long chain: 1 -> 2 -> 3 -> 4 -> 5
  uf.Union(1, 2);
  uf.Union(2, 3);
  uf.Union(3, 4);
  uf.Union(4, 5);

  // Finding the tail should compress all intermediate nodes directly to root.
  const int root = uf.Find(1);
  EXPECT_EQ(uf.Parents().size(), 5);
  for (const auto& [elem, parent] : uf.Parents()) {
    EXPECT_EQ(parent, root);
  }
}

TEST(UnionFind, Compress) {
  UnionFind<int> uf;
  uf.Union(1, 2);
  uf.Union(2, 3);

  uf.Compress();

  for (const auto& [elem, parent] : uf.Parents()) {
    EXPECT_EQ(parent, uf.Find(parent));
  }
}

TEST(UnionFind, LargeNumberOfElements) {
  constexpr int kNumElements = 200000;
  UnionFind<int> uf;
  uf.Reserve(kNumElements);
  // Union many elements
  for (int i = 0; i < kNumElements; ++i) {
    uf.Union(i, (i + 1) % kNumElements);
  }

  // All elements should be in the same set
  const int root = uf.Find(0);
  for (int i = 1; i < kNumElements; ++i) {
    EXPECT_EQ(uf.Find(i), root);
  }
}

TEST(UnionFind, MultipleDisjointSets) {
  UnionFind<int> uf;
  // Create multiple disjoint sets
  // Set 1: {1, 2, 3}
  uf.Union(1, 2);
  uf.Union(2, 3);

  // Set 2: {10, 20, 30}
  uf.Union(10, 20);
  uf.Union(20, 30);

  // Set 3: {100, 200, 300}
  uf.Union(100, 200);
  uf.Union(200, 300);

  // Verify elements in the same set have the same root
  EXPECT_EQ(uf.Find(1), uf.Find(2));
  EXPECT_EQ(uf.Find(2), uf.Find(3));
  EXPECT_EQ(uf.Find(10), uf.Find(20));
  EXPECT_EQ(uf.Find(20), uf.Find(30));
  EXPECT_EQ(uf.Find(100), uf.Find(200));
  EXPECT_EQ(uf.Find(200), uf.Find(300));

  // Verify elements in different sets have different roots
  EXPECT_NE(uf.Find(1), uf.Find(10));
  EXPECT_NE(uf.Find(1), uf.Find(100));
  EXPECT_NE(uf.Find(10), uf.Find(100));
}

TEST(UnionFind, StringType) {
  UnionFind<std::string> uf;
  // Test with string type
  uf.Union("apple", "apricot");
  uf.Union("banana", "blueberry");
  uf.Union("apricot", "avocado");

  // Elements in the same set should have the same root
  EXPECT_EQ(uf.Find("apple"), uf.Find("apricot"));
  EXPECT_EQ(uf.Find("apple"), uf.Find("avocado"));
  EXPECT_EQ(uf.Find("banana"), uf.Find("blueberry"));

  // Elements in different sets should have different roots
  EXPECT_NE(uf.Find("apple"), uf.Find("banana"));
}

TEST(UnionFind, StarTopology) {
  UnionFind<int> uf;
  // Create a star topology: center = 0, connected to 1, 2, 3, 4, 5
  for (int i = 1; i <= 5; ++i) {
    uf.Union(0, i);
  }

  // All elements should be in the same set
  for (int i = 1; i <= 5; ++i) {
    EXPECT_EQ(uf.Find(0), uf.Find(i));
  }
}

TEST(UnionFind, ReverseUnion) {
  UnionFind<int> uf;
  // Union in reverse order
  uf.Union(5, 4);
  uf.Union(4, 3);
  uf.Union(3, 2);
  uf.Union(2, 1);

  // All should be in the same set
  const int root = uf.Find(5);
  for (int i = 1; i <= 5; ++i) {
    EXPECT_EQ(uf.Find(i), root);
  }
}

TEST(UnionFind, FindIfExists) {
  UnionFind<int> uf;
  auto missing = uf.FindIfExists(42);
  EXPECT_FALSE(missing.has_value());

  EXPECT_EQ(uf.Find(42), 42);
  auto root = uf.FindIfExists(42);
  EXPECT_TRUE(root.has_value());
  EXPECT_EQ(*root, 42);

  EXPECT_FALSE(uf.FindIfExists(1).has_value());
  EXPECT_FALSE(uf.FindIfExists(2).has_value());
  uf.Union(2, 1);
  EXPECT_TRUE(uf.FindIfExists(1).has_value());
  EXPECT_TRUE(uf.FindIfExists(2).has_value());
}

TEST(UnionFind, FindIfExistsReturnsRootWithoutCompression) {
  UnionFind<int> uf;
  uf.Union(1, 2);
  uf.Union(2, 3);
  const auto parents_before = uf.Parents();
  const UnionFind<int>& lookup = uf;

  EXPECT_EQ(lookup.FindIfExists(1), std::optional<int>(3));
  EXPECT_EQ(lookup.FindIfExists(2), std::optional<int>(3));
  EXPECT_EQ(lookup.FindIfExists(3), std::optional<int>(3));
  EXPECT_FALSE(lookup.FindIfExists(99).has_value());
  EXPECT_EQ(uf.Parents(), parents_before);

  // A subsequent merge must also be visible without mutating or compressing.
  uf.Union(3, 4);
  const auto merged_parents = uf.Parents();
  EXPECT_EQ(lookup.FindIfExists(1), std::optional<int>(4));
  EXPECT_EQ(uf.Parents(), merged_parents);

  // The clustering caller only checks membership, which is unchanged.
  for (int node = 0; node <= 5; ++node) {
    EXPECT_EQ(lookup.FindIfExists(node).has_value(),
              uf.Parents().find(node) != uf.Parents().end());
  }
}

TEST(UnionFind, Parents) {
  UnionFind<int> uf;
  EXPECT_TRUE(uf.Parents().empty());

  uf.Find(1);
  EXPECT_EQ(uf.Parents().size(), 1);
  EXPECT_TRUE(uf.Parents().count(1));

  uf.Union(2, 3);
  EXPECT_EQ(uf.Parents().size(), 3);
  EXPECT_TRUE(uf.Parents().count(2));
  EXPECT_TRUE(uf.Parents().count(3));

  uf.Union(1, 2);
  EXPECT_EQ(uf.Parents().size(), 3);
}

TEST(UnionFind, ParentsGroupByRoot) {
  UnionFind<int> uf;
  uf.Union(1, 2);
  uf.Union(2, 3);
  uf.Union(10, 20);

  uf.Compress();
  NodeHashMap<int, std::vector<int>> groups;
  for (const auto& [elem, parent] : uf.Parents()) {
    groups[parent].push_back(elem);
  }

  EXPECT_EQ(groups.size(), 2);
  EXPECT_EQ(groups[uf.Find(1)].size(), 3);
  EXPECT_EQ(groups[uf.Find(10)].size(), 2);
}

}  // namespace
}  // namespace colmap
