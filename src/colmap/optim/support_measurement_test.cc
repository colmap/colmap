// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/optim/support_measurement.h"

#include <gtest/gtest.h>

namespace colmap {
namespace {

TEST(InlierSupportMeasurer, Nominal) {
  InlierSupportMeasurer::Support support1;
  EXPECT_EQ(support1.num_inliers, 0);
  EXPECT_EQ(support1.residual_sum, std::numeric_limits<double>::max());
  InlierSupportMeasurer measurer;
  std::vector<double> residuals = {-1.0, 0.0, 1.0, 2.0};
  support1 = measurer.Evaluate(residuals, 1.0);
  EXPECT_EQ(support1.num_inliers, 3);
  EXPECT_EQ(support1.residual_sum, 0.0);
  InlierSupportMeasurer::Support support2;
  support2.num_inliers = 2;
  EXPECT_TRUE(measurer.IsLeftBetter(support1, support2));
  EXPECT_FALSE(measurer.IsLeftBetter(support2, support1));
  support2.residual_sum = support1.residual_sum;
  EXPECT_TRUE(measurer.IsLeftBetter(support1, support2));
  EXPECT_FALSE(measurer.IsLeftBetter(support2, support1));
  support2.num_inliers = support1.num_inliers;
  support2.residual_sum += 0.01;
  EXPECT_TRUE(measurer.IsLeftBetter(support1, support2));
  EXPECT_FALSE(measurer.IsLeftBetter(support2, support1));
  support2.residual_sum -= 0.01;
  EXPECT_FALSE(measurer.IsLeftBetter(support1, support2));
  EXPECT_FALSE(measurer.IsLeftBetter(support2, support1));
  support2.residual_sum -= 0.01;
  EXPECT_FALSE(measurer.IsLeftBetter(support1, support2));
  EXPECT_TRUE(measurer.IsLeftBetter(support2, support1));
}

TEST(UniqueInlierSupportMeasurer, Nominal) {
  UniqueInlierSupportMeasurer::Support support1;
  EXPECT_EQ(support1.num_inliers, 0);
  EXPECT_EQ(support1.num_unique_inliers, 0);
  EXPECT_EQ(support1.residual_sum, std::numeric_limits<double>::max());

  UniqueInlierSupportMeasurer measurer({1, 2, 2, 3});
  const std::vector<double> residuals = {-1.0, 0.0, 1.0, 2.0};
  support1 = measurer.Evaluate(residuals, 1.0);
  EXPECT_EQ(support1.num_inliers, 3);
  EXPECT_EQ(support1.num_unique_inliers, 2);
  EXPECT_EQ(support1.residual_sum, 0.0);

  UniqueInlierSupportMeasurer::Support support2;
  support2.num_unique_inliers = support1.num_unique_inliers - 1;
  EXPECT_TRUE(measurer.IsLeftBetter(support1, support2));
  EXPECT_FALSE(measurer.IsLeftBetter(support2, support1));
  support2.num_inliers = support1.num_inliers + 1;
  EXPECT_TRUE(measurer.IsLeftBetter(support1, support2));
  EXPECT_FALSE(measurer.IsLeftBetter(support2, support1));
  support2.num_inliers = support1.num_inliers;
  EXPECT_TRUE(measurer.IsLeftBetter(support1, support2));
  EXPECT_FALSE(measurer.IsLeftBetter(support2, support1));
  support2.residual_sum = support1.residual_sum - 0.01;
  EXPECT_TRUE(measurer.IsLeftBetter(support1, support2));
  EXPECT_FALSE(measurer.IsLeftBetter(support2, support1));
  support2.residual_sum = support1.residual_sum;
  EXPECT_TRUE(measurer.IsLeftBetter(support1, support2));
  EXPECT_FALSE(measurer.IsLeftBetter(support2, support1));
  support2.num_unique_inliers = support1.num_unique_inliers;
  EXPECT_FALSE(measurer.IsLeftBetter(support1, support2));
  EXPECT_FALSE(measurer.IsLeftBetter(support2, support1));
  support2.residual_sum = support1.residual_sum - 0.01;
  EXPECT_FALSE(measurer.IsLeftBetter(support1, support2));
  EXPECT_TRUE(measurer.IsLeftBetter(support2, support1));
  support2.num_inliers = support1.num_inliers + 1;
  support2.residual_sum = support1.residual_sum + 0.01;
  EXPECT_FALSE(measurer.IsLeftBetter(support1, support2));
  EXPECT_TRUE(measurer.IsLeftBetter(support2, support1));
  support2.num_unique_inliers = support1.num_unique_inliers + 1;
  support2.num_inliers = support1.num_inliers - 1;
  support2.residual_sum = support1.residual_sum + 0.01;
  EXPECT_FALSE(measurer.IsLeftBetter(support1, support2));
  EXPECT_TRUE(measurer.IsLeftBetter(support2, support1));
}

TEST(UniqueInlierSupportMeasurer, SparseIdsAndRepeatedEvaluation) {
  UniqueInlierSupportMeasurer measurer({std::numeric_limits<size_t>::max(),
                                        0,
                                        999,
                                        999,
                                        std::numeric_limits<size_t>::max()});
  for (int repetition = 0; repetition < 2; ++repetition) {
    const auto first = measurer.Evaluate({1, 10, 0.5, 0.25, 10}, 1);
    EXPECT_EQ(first.num_inliers, 3);
    EXPECT_EQ(first.num_unique_inliers, 2);
    EXPECT_EQ(first.residual_sum, 1.75);

    const auto second = measurer.Evaluate({10, 0.5, 10, 10, 10}, 1);
    EXPECT_EQ(second.num_inliers, 1);
    EXPECT_EQ(second.num_unique_inliers, 1);
    EXPECT_EQ(second.residual_sum, 0.5);

    const auto all = measurer.Evaluate({0, 0, 0, 0, 0}, 1);
    EXPECT_EQ(all.num_inliers, 5);
    EXPECT_EQ(all.num_unique_inliers, 3);

    const auto none = measurer.Evaluate({10, 10, 10, 10, 10}, 1);
    EXPECT_EQ(none.num_inliers, 0);
    EXPECT_EQ(none.num_unique_inliers, 0);
    EXPECT_EQ(none.residual_sum, 0);
  }
}

TEST(UniqueInlierSupportMeasurer, Empty) {
  UniqueInlierSupportMeasurer measurer({});
  const auto support = measurer.Evaluate({}, 1);
  EXPECT_EQ(support.num_inliers, 0);
  EXPECT_EQ(support.num_unique_inliers, 0);
  EXPECT_EQ(support.residual_sum, 0);
}

TEST(MEstimatorSupportMeasurer, Nominal) {
  MEstimatorSupportMeasurer::Support support1;
  EXPECT_EQ(support1.num_inliers, 0);
  EXPECT_EQ(support1.score, std::numeric_limits<double>::max());
  MEstimatorSupportMeasurer measurer;
  std::vector<double> residuals = {-1.0, 0.0, 1.0, 2.0};
  support1 = measurer.Evaluate(residuals, 1.0);
  EXPECT_EQ(support1.num_inliers, 3);
  EXPECT_EQ(support1.score, 1.0);
  MEstimatorSupportMeasurer::Support support2 = support1;
  EXPECT_FALSE(measurer.IsLeftBetter(support1, support2));
  EXPECT_FALSE(measurer.IsLeftBetter(support2, support1));
  support2.num_inliers -= 1;
  support2.score += 0.01;
  EXPECT_TRUE(measurer.IsLeftBetter(support1, support2));
  EXPECT_FALSE(measurer.IsLeftBetter(support2, support1));
  support2.score -= 0.01;
  EXPECT_FALSE(measurer.IsLeftBetter(support1, support2));
  EXPECT_FALSE(measurer.IsLeftBetter(support2, support1));
  support2.score -= 0.01;
  EXPECT_FALSE(measurer.IsLeftBetter(support1, support2));
  EXPECT_TRUE(measurer.IsLeftBetter(support2, support1));
}

}  // namespace
}  // namespace colmap
