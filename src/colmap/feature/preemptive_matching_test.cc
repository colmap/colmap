// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/feature/preemptive_matching.h"

#include "colmap/util/hash_containers.h"

#include <cmath>
#include <limits>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace colmap {
namespace {

Eigen::RowVectorXf BasisVector(int dim, int idx, float sign = 1.0f) {
  Eigen::RowVectorXf v = Eigen::RowVectorXf::Zero(dim);
  v(idx) = sign;
  return v;
}

TEST(PreemptiveMatching, ExtractNormalizedCoarseDescriptors) {
  FeatureKeypoints kps = {
      FeatureKeypoint(0.0f, 0.0f, 1.0f, 0.0f),
      FeatureKeypoint(1.0f, 0.0f, 10.0f, 0.0f),
      FeatureKeypoint(2.0f, 0.0f, 5.0f, 0.0f),
      FeatureKeypoint(3.0f, 0.0f, 10.0f, 0.0f),
      FeatureKeypoint(4.0f, 0.0f, 20.0f, 0.0f),  // zero-norm row, dropped
  };
  FeatureDescriptors desc(FeatureExtractorType::SIFT,
                          FeatureDescriptorsData::Zero(5, 4));
  desc.data.row(0) << 10, 0, 0, 0;
  desc.data.row(1) << 0, 30, 40, 0;  // norm 50 -> (0, 0.6, 0.8, 0)
  desc.data.row(2) << 0, 0, 10, 0;
  desc.data.row(3) << 0, 0, 0, 20;  // norm 20 -> (0, 0, 0, 1)

  // Selecting top 3 by scale picks indices {4 (zero, dropped), 1, 3}.
  const Eigen::RowMajorMatrixXf coarse =
      ExtractNormalizedCoarseDescriptors(kps, desc, /*max_num_features=*/3);
  ASSERT_EQ(coarse.rows(), 2);
  ASSERT_EQ(coarse.cols(), 4);
  EXPECT_NEAR(coarse.row(0).norm(), 1.0f, 1e-5f);
  EXPECT_NEAR(coarse(0, 1), 0.6f, 1e-5f);
  EXPECT_NEAR(coarse(0, 2), 0.8f, 1e-5f);
  EXPECT_NEAR(coarse(1, 3), 1.0f, 1e-5f);
}

TEST(PreemptiveMatching, RatioDuplicatesBoundaryFilterAndCancellation) {
  FlatHashMap<image_t, std::shared_ptr<const FeatureKeypoints>> kp_map;
  FlatHashMap<image_t, std::shared_ptr<const FeatureDescriptors>> desc_map;

  auto add_image = [&](image_t id, const std::vector<Eigen::RowVectorXf>& rows) {
    auto kps = std::make_shared<FeatureKeypoints>(rows.size());
    FeatureDescriptorsFloatData fdata(rows.size(), 16);
    for (size_t r = 0; r < rows.size(); ++r) {
      (*kps)[r] = FeatureKeypoint(1.0f + r, 1.0f, 1.0f, 0.0f);
      fdata.row(r) = rows[r];
    }
    kp_map[id] = kps;
    desc_map[id] = std::make_shared<FeatureDescriptors>(
        FeatureDescriptorsFloat(FeatureExtractorType::ALIKED_N32, fdata)
            .ToBytes());
  };

  const std::vector<image_t> ids = {1, 2, 3, 4, 5, 6};
  add_image(1, {BasisVector(16, 0), BasisVector(16, 1), BasisVector(16, 2),
                BasisVector(16, 3), BasisVector(16, 4), BasisVector(16, 5)});
  add_image(2, {BasisVector(16, 0), BasisVector(16, 1), BasisVector(16, 2),
                BasisVector(16, 3), BasisVector(16, 4)});
  add_image(3, {BasisVector(16, 0), BasisVector(16, 1), BasisVector(16, 10)});
  add_image(4, {BasisVector(16, 0), BasisVector(16, 0)});  // exact duplicate
  add_image(5, {BasisVector(16, 15, -1.0f)});
  add_image(6, {BasisVector(16, 15, 1.0f)});

  PreemptiveFeatureLoader loader = [&](image_t id) {
    return std::make_pair(kp_map.at(id), desc_map.at(id));
  };

  PreemptiveMatchingOptions opts;
  opts.num_coarse_features = 16;
  opts.max_num_neighbors = 1;
  opts.min_num_matches = 4;
  opts.min_num_neighbors = 1;
  opts.max_distance = 2.0;
  opts.block_size = 2;
  opts.num_threads = 2;

  EXPECT_THAT(SelectPreemptiveImagePairs(opts, ids, loader),
              testing::ElementsAre(std::make_pair(1, 2),
                                   std::make_pair(1, 3),
                                   std::make_pair(5, 6)));

  // Filter excludes (1, 2) before consuming image 1's top-1 budget.
  opts.min_num_matches = 1;
  opts.min_num_neighbors = 0;
  opts.max_distance = 0.7;
  auto filter = [](image_t a, image_t b) {
    return !((a == 1 && b == 2) || (a == 2 && b == 1));
  };
  EXPECT_THAT(SelectPreemptiveImagePairs(opts, ids, loader, filter),
              testing::ElementsAre(std::make_pair(1, 3), std::make_pair(2, 3)));

  // Cancellation returns empty immediately.
  EXPECT_TRUE(
      SelectPreemptiveImagePairs(opts, ids, loader, {}, []() { return true; })
          .empty());
}

}  // namespace
}  // namespace colmap
