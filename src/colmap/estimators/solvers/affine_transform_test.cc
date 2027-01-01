// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/solvers/affine_transform.h"

#include "colmap/math/random.h"
#include "colmap/math/random_eigen.h"
#include "colmap/util/eigen_alignment.h"
#include "colmap/util/eigen_matchers.h"

#include <Eigen/Geometry>
#include <gtest/gtest.h>

namespace colmap {
namespace {

std::pair<std::vector<Eigen::Vector2d>, std::vector<Eigen::Vector2d>>
GenerateData(size_t num_inliers,
             size_t num_outliers,
             const Eigen::Matrix2x3d& tgt_from_src) {
  std::vector<Eigen::Vector2d> src;
  std::vector<Eigen::Vector2d> tgt;

  // Generate inlier data.
  for (size_t i = 0; i < num_inliers; ++i) {
    src.emplace_back(i, std::sqrt(i) + 2);
    tgt.push_back(tgt_from_src * src.back().homogeneous());
  }

  // Add some faulty data.
  for (size_t i = 0; i < num_outliers; ++i) {
    src.emplace_back(i, std::sqrt(i) + 2);
    tgt.emplace_back(RandomUniformReal(-3000.0, -2000.0),
                     RandomUniformReal(-4000.0, -3000.0));
  }

  return {std::move(src), std::move(tgt)};
}

void TestEstimateAffine2dWithNumCoords(const size_t num_coords) {
  const Eigen::Matrix2x3d gt_tgt_from_src = RandomEigenMatrixd<2, 3>();
  const auto [src, tgt] = GenerateData(
      /*num_inliers=*/num_coords,
      /*num_outliers=*/0,
      gt_tgt_from_src);

  Eigen::Matrix2x3d tgt_from_src;
  EXPECT_TRUE(EstimateAffine2d(src, tgt, tgt_from_src));
  EXPECT_THAT(tgt_from_src, EigenMatrixNear(gt_tgt_from_src, 1e-6));
}

TEST(Affine2d, EstimateMinimal) { TestEstimateAffine2dWithNumCoords(3); }

TEST(Affine2d, EstimateOverDetermined) {
  TestEstimateAffine2dWithNumCoords(100);
}

TEST(Affine2d, EstimateNonMinimalNoisyLeastSquares) {
  const std::vector<Eigen::Vector2d> src = {{-1, -1}, {-1, 1}, {1, -1}, {1, 1}};
  const std::vector<Eigen::Vector2d> tgt = {
      {0.25, -5.5}, {5.75, 3.5}, {3.75, -6.5}, {10.25, 0.5}};
  Eigen::Matrix2x3d expected_tgt_from_src;
  expected_tgt_from_src << 2, 3, 5, -1, 4, -2;

  // Four points exercise the smallest nonminimal system. The added noise
  // (0.25, -0.5) * x * y is orthogonal to the columns x, y, and 1, so the
  // least-squares solution is the known affine model despite nonzero residuals.
  Eigen::Matrix2x3d tgt_from_src;
  ASSERT_TRUE(EstimateAffine2d(src, tgt, tgt_from_src));
  EXPECT_THAT(tgt_from_src, EigenMatrixNear(expected_tgt_from_src, 1e-12));
}

TEST(Affine2d, EstimateMinimalDegenerate) {
  std::vector<Eigen::Vector2d> degenerate_src_tgt(3, Eigen::Vector2d::Zero());
  Eigen::Matrix2x3d tgt_from_src;
  EXPECT_FALSE(
      EstimateAffine2d(degenerate_src_tgt, degenerate_src_tgt, tgt_from_src));
}

TEST(Affine2d, EstimateNonMinimalDegenerate) {
  const std::vector<Eigen::Vector2d> collinear = {
      {-2, -3}, {-1, -1}, {0, 1}, {1, 3}, {2, 5}};
  Eigen::Matrix2x3d initial;
  initial << 17, -4, 0.25, 9, 13, -11;
  Eigen::Matrix2x3d tgt_from_src = initial;
  EXPECT_FALSE(EstimateAffine2d(collinear, collinear, tgt_from_src));
  EXPECT_THAT(tgt_from_src, EigenMatrixEq(initial));
}

TEST(Affine2d, NonMinimalNumericalRankCutoff) {
  const Eigen::Matrix2x3d initial = Eigen::Matrix2x3d::Constant(-7);
  for (const double height : {1e-15, 2e-15}) {
    const std::vector<Eigen::Vector2d> src = {
        {-1, -height}, {-1, height}, {1, -height}, {1, height}};
    Eigen::Matrix2x3d tgt_from_src = initial;
    const bool success = EstimateAffine2d(src, src, tgt_from_src);
    EXPECT_EQ(success, height > 1.5e-15);
    if (success) {
      // Near the rank cutoff the coefficients are ill-conditioned.
      // Check the fitted points in the original coordinate system.
      for (const auto& point : src) {
        const Eigen::Vector2d fitted = tgt_from_src * point.homogeneous();
        EXPECT_THAT(fitted, EigenMatrixNear(point, 1e-12));
      }
    } else {
      EXPECT_THAT(tgt_from_src, EigenMatrixEq(initial));
    }
  }
}

TEST(Affine2d, EstimateRobust) {
  const size_t num_inliers = 1000;
  const size_t num_outliers = 400;

  const Eigen::Matrix2x3d gt_tgt_from_src = RandomEigenMatrixd<2, 3>();
  const auto [src, tgt] = GenerateData(
      /*num_inliers=*/num_inliers,
      /*num_outliers=*/num_outliers,
      gt_tgt_from_src);

  // Robustly estimate transformation using RANSAC.
  RANSACOptions options;
  options.max_error = 10;
  Eigen::Matrix2x3d tgt_from_src;
  const auto report = EstimateAffine2dRobust(src, tgt, options, tgt_from_src);

  EXPECT_TRUE(report.success);
  EXPECT_GT(report.num_trials, 0);

  // Make sure outliers were detected correctly.
  EXPECT_EQ(report.support.num_inliers, num_inliers);
  for (size_t i = 0; i < num_inliers + num_outliers; ++i) {
    if (i >= num_inliers) {
      EXPECT_FALSE(report.inlier_mask[i]);
    } else {
      EXPECT_TRUE(report.inlier_mask[i]);
    }
  }

  EXPECT_THAT(tgt_from_src, EigenMatrixNear(gt_tgt_from_src, 1e-6));
}

}  // namespace
}  // namespace colmap
