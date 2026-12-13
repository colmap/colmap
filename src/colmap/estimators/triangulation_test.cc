// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/triangulation.h"

#include "colmap/sensor/models.h"

#include <limits>

#include <gtest/gtest.h>

namespace colmap {
namespace {

TEST(TriangulationEstimator, ResidualsWithScale) {
  const Camera camera = Camera::CreateFromModelId(
      1, SimplePinholeCameraModel::model_id, 100.0, 100, 100);
  const Rigid3d cam_from_world;

  // Point (0.04, 0, 2) projects to (52, 50): 2px error (sq_error = 4) vs (50,
  // 50). Point (0, 0, -2) is behind the camera (sq_error = double::max()).
  std::vector<TriangulationEstimator::PointData> point_data(2);
  point_data[0].img_point = Eigen::Vector2d(50.0, 50.0);
  point_data[0].scale = 2.0;
  point_data[1].img_point = Eigen::Vector2d(50.0, 50.0);
  point_data[1].scale = 0.5;

  std::vector<TriangulationEstimator::PoseData> pose_data(
      2,
      TriangulationEstimator::PoseData(
          cam_from_world.ToMatrix(), Eigen::Vector3d::Zero(), &camera));

  TriangulationEstimator estimator(
      /*min_tri_angle=*/0.0,
      TriangulationEstimator::ResidualType::REPROJECTION_ERROR);
  std::vector<double> residuals;

  estimator.Residuals(
      point_data, pose_data, Eigen::Vector3d(0.04, 0.0, 2.0), &residuals);
  ASSERT_EQ(residuals.size(), 2);
  EXPECT_NEAR(residuals[0], 4.0 / (2.0 * 2.0), 1e-9);
  EXPECT_NEAR(residuals[1], 4.0 / (0.5 * 0.5), 1e-9);

  // Behind-camera sentinel stays finite double::max() even when scale < 1.
  estimator.Residuals(
      point_data, pose_data, Eigen::Vector3d(0.0, 0.0, -2.0), &residuals);
  ASSERT_EQ(residuals.size(), 2);
  EXPECT_EQ(residuals[0], std::numeric_limits<double>::max());
  EXPECT_EQ(residuals[1], std::numeric_limits<double>::max());
}

TEST(EstimateTriangulation, ScalesValidation) {
  const Camera camera = Camera::CreateFromModelId(
      1, SimplePinholeCameraModel::model_id, 100.0, 100, 100);
  const std::vector<Eigen::Vector2d> points = {
      Eigen::Vector2d(50.0, 50.0),
      Eigen::Vector2d(50.0, 50.0),
  };
  const std::vector<Rigid3d> cams_from_world = {
      Rigid3d(),
      Rigid3d(Eigen::Quaterniond::Identity(), Eigen::Vector3d(1.0, 0.0, 0.0)),
  };
  const std::vector<Camera const*> cameras = {&camera, &camera};
  std::vector<char> inlier_mask;
  Eigen::Vector3d xyz;

  // Rejects scales when residual_type is ANGULAR_ERROR.
  EstimateTriangulationOptions options;
  options.residual_type = TriangulationEstimator::ResidualType::ANGULAR_ERROR;
  const std::vector<double> valid_scales = {1.0, 1.0};
  EXPECT_THROW(EstimateTriangulation(options,
                                     points,
                                     cams_from_world,
                                     cameras,
                                     &inlier_mask,
                                     &xyz,
                                     &valid_scales),
               std::invalid_argument);

  // Rejects size mismatch.
  options.residual_type =
      TriangulationEstimator::ResidualType::REPROJECTION_ERROR;
  options.ransac_options.max_error = 2.0;
  const std::vector<double> wrong_size = {1.0};
  EXPECT_THROW(EstimateTriangulation(options,
                                     points,
                                     cams_from_world,
                                     cameras,
                                     &inlier_mask,
                                     &xyz,
                                     &wrong_size),
               std::invalid_argument);

  // Rejects non-positive and non-finite scales.
  for (const double bad_scale : {0.0,
                                 -1.0,
                                 std::numeric_limits<double>::quiet_NaN(),
                                 std::numeric_limits<double>::infinity()}) {
    const std::vector<double> bad_scales = {1.0, bad_scale};
    EXPECT_THROW(EstimateTriangulation(options,
                                       points,
                                       cams_from_world,
                                       cameras,
                                       &inlier_mask,
                                       &xyz,
                                       &bad_scales),
                 std::invalid_argument);
  }
}

TEST(EstimateTriangulation, ScalesInlierMask) {
  const Camera camera = Camera::CreateFromModelId(
      1, SimplePinholeCameraModel::model_id, 100.0, 100, 100);
  const Eigen::Vector3d gt_xyz(0.0, 0.0, 4.0);
  const std::vector<Rigid3d> cams_from_world = {
      Rigid3d(Eigen::Quaterniond::Identity(), Eigen::Vector3d(-2.0, 0.0, 0.0)),
      Rigid3d(Eigen::Quaterniond::Identity(), Eigen::Vector3d(0.0, 2.0, 0.0)),
      Rigid3d(Eigen::Quaterniond::Identity(), Eigen::Vector3d(2.0, 0.0, 0.0)),
      Rigid3d(Eigen::Quaterniond::Identity(), Eigen::Vector3d(0.0, -2.0, 0.0)),
  };
  const std::vector<Camera const*> cameras(cams_from_world.size(), &camera);

  std::vector<Eigen::Vector2d> points;
  points.reserve(cams_from_world.size());
  for (const auto& cam_from_world : cams_from_world) {
    points.push_back(camera.ImgFromCam(cam_from_world * gt_xyz).value());
  }
  // Perturb observation 0 by 15px: rejected at max_error=2.0 with unit scale,
  // accepted when its scale is 10.0 (effective threshold 20px).
  points[0].x() += 15.0;

  EstimateTriangulationOptions options;
  options.min_tri_angle = 0.0;
  options.residual_type =
      TriangulationEstimator::ResidualType::REPROJECTION_ERROR;
  options.ransac_options.max_error = 2.0;
  options.ransac_options.random_seed = 0;

  std::vector<char> inlier_mask;
  Eigen::Vector3d xyz;
  ASSERT_TRUE(EstimateTriangulation(
      options, points, cams_from_world, cameras, &inlier_mask, &xyz));
  ASSERT_EQ(inlier_mask.size(), 4);
  EXPECT_FALSE(inlier_mask[0]);
  EXPECT_TRUE(inlier_mask[1]);
  EXPECT_TRUE(inlier_mask[2]);
  EXPECT_TRUE(inlier_mask[3]);

  const std::vector<double> scales = {10.0, 1.0, 1.0, 1.0};
  ASSERT_TRUE(EstimateTriangulation(
      options, points, cams_from_world, cameras, &inlier_mask, &xyz, &scales));
  ASSERT_EQ(inlier_mask.size(), 4);
  EXPECT_TRUE(inlier_mask[0]);
  EXPECT_TRUE(inlier_mask[1]);
  EXPECT_TRUE(inlier_mask[2]);
  EXPECT_TRUE(inlier_mask[3]);
}

}  // namespace
}  // namespace colmap
