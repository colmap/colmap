// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/retrieval/inverted_file.h"

#include <cmath>

#include <gtest/gtest.h>

namespace colmap {
namespace retrieval {
namespace {

TEST(InvertedFile, IDFCountsImagesInsteadOfEntries) {
  InvertedFile<8> file;
  const Eigen::VectorXf descriptor = Eigen::VectorXf::Zero(8);
  const FeatureGeometry geometry;
  for (const int image_id : {7, 2, 7, 19, 2, 7}) {
    file.AddEntry(image_id, 0, descriptor, geometry);
  }

  const float expected_weight = std::log(10.0 / 3.0);
  file.ComputeIDFWeight(10);
  EXPECT_FLOAT_EQ(file.SquaredIDFWeight(), expected_weight * expected_weight);
  file.SortEntries();
  file.ComputeIDFWeight(10);
  EXPECT_FLOAT_EQ(file.SquaredIDFWeight(), expected_weight * expected_weight);

  // Adding a nonadjacent duplicate invalidates sorting but not the image count.
  file.AddEntry(7, 0, descriptor, geometry);
  file.ComputeIDFWeight(10);
  EXPECT_FLOAT_EQ(file.SquaredIDFWeight(), expected_weight * expected_weight);

  file.AddEntry(0, 0, descriptor, geometry);
  const float updated_weight = std::log(10.0 / 4.0);
  file.ComputeIDFWeight(10);
  EXPECT_FLOAT_EQ(file.SquaredIDFWeight(), updated_weight * updated_weight);
  file.SortEntries();
  file.ComputeIDFWeight(10);
  EXPECT_FLOAT_EQ(file.SquaredIDFWeight(), updated_weight * updated_weight);
}

TEST(InvertedFile, IDFEmptyAndSingleImage) {
  InvertedFile<8> file;
  for (const bool sorted : {false, true}) {
    file.ClearEntries();
    if (sorted) {
      file.SortEntries();
    }
    file.ComputeIDFWeight(10);
    EXPECT_FLOAT_EQ(file.SquaredIDFWeight(), 0);

    const Eigen::VectorXf descriptor = Eigen::VectorXf::Zero(8);
    const FeatureGeometry geometry;
    for (int i = 0; i < 10; ++i) {
      file.AddEntry(0, i, descriptor, geometry);
    }
    if (sorted) {
      file.SortEntries();
    }
    file.ComputeIDFWeight(10);
    const float expected_weight = std::log(10.0);
    EXPECT_FLOAT_EQ(file.SquaredIDFWeight(), expected_weight * expected_weight);
    file.ComputeIDFWeight(1);
    EXPECT_FLOAT_EQ(file.SquaredIDFWeight(), 0);
  }
}

}  // namespace
}  // namespace retrieval
}  // namespace colmap
