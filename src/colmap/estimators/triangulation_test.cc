// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/triangulation.h"

#include "colmap/math/math.h"

#include <gtest/gtest.h>

namespace colmap {
namespace {

TEST(EstimateTriangulation, SkipsFailedUnprojection) {
  const Camera pinhole = Camera::CreateFromModelId(
      1, CameraModelId::kSimplePinhole, 100.0, 400, 400);
  const Camera fisheye = Camera::CreateFromModelId(
      2, CameraModelId::kSimpleFisheye, 100.0, 400, 400);

  const Eigen::Vector2d invalid_pixel(200.0 + 100.0 * DegToRad(95.0), 200.0);
  ASSERT_FALSE(fisheye.CamRayFromImg(invalid_pixel).has_value());

  const std::vector<Eigen::Vector2d> points = {
      {215.0, 200.0}, invalid_pixel, {187.5, 200.0}};
  const std::vector<Rigid3d> cams_from_world = {
      Rigid3d(Eigen::Quaterniond::Identity(), Eigen::Vector3d(0.6, 0.0, 0.0)),
      Rigid3d(Eigen::Quaterniond::Identity(), Eigen::Vector3d(0.0, 0.0, 0.0)),
      Rigid3d(Eigen::Quaterniond::Identity(), Eigen::Vector3d(-0.5, 0.0, 0.0)),
  };
  const std::vector<const Camera*> cameras = {&pinhole, &fisheye, &pinhole};

  EstimateTriangulationOptions options;
  std::vector<char> inlier_mask;
  Eigen::Vector3d xyz;
  ASSERT_TRUE(EstimateTriangulation(
      options, points, cams_from_world, cameras, &inlier_mask, &xyz));
  EXPECT_EQ(inlier_mask, (std::vector<char>{true, false, true}));

  EXPECT_FALSE(EstimateTriangulation(options,
                                     {points[0], points[1]},
                                     {cams_from_world[0], cams_from_world[1]},
                                     {cameras[0], cameras[1]},
                                     &inlier_mask,
                                     &xyz));
}

}  // namespace
}  // namespace colmap
