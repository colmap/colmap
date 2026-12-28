// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/cost_functions/sampson_error.h"

#include "colmap/util/eigen_matchers.h"

#include <Eigen/Geometry>
#include <gtest/gtest.h>

namespace colmap {
namespace {

TEST(SampsonErrorCostFunctor, Nominal) {
  std::unique_ptr<ceres::CostFunction> cost_function(
      SampsonErrorCostFunctor::Create(Eigen::Vector2d(0, 0),
                                      Eigen::Vector2d(0, 0)));
  double cam_from_world[7] = {0, 0, 0, 1, 0, 1, 0};
  double residuals[1];
  const double* parameters[1] = {cam_from_world};
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_EQ(residuals[0], 0);

  cost_function.reset(SampsonErrorCostFunctor::Create(Eigen::Vector2d(0, 0),
                                                      Eigen::Vector2d(1, 0)));
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_NEAR(residuals[0] * residuals[0], 0.5, 1e-6);

  cost_function.reset(SampsonErrorCostFunctor::Create(Eigen::Vector2d(0, 0),
                                                      Eigen::Vector2d(1, 1)));
  EXPECT_TRUE(cost_function->Evaluate(parameters, residuals, nullptr));
  EXPECT_NEAR(residuals[0] * residuals[0], 0.5, 1e-6);
}

TEST(SampsonError, ScalarPointsMatchJetPoints) {
  using Jet = ceres::Jet<double, 7>;
  const Eigen::Quaterniond q(
      Eigen::AngleAxisd(0.7, Eigen::Vector3d(0.2, -1, 0.5).normalized()));
  const Eigen::Vector3d t = Eigen::Vector3d(0.6, -0.3, 1.0).normalized();
  const double pose[7] = {q.x(), q.y(), q.z(), q.w(), t.x(), t.y(), t.z()};
  Jet pose_jets[7];
  for (int i = 0; i < 7; ++i) {
    pose_jets[i] = Jet(pose[i], i);
  }
  const Eigen::Matrix<Jet, 3, 3> E = EssentialMatrixFromPoseParams(pose_jets);

  const Eigen::Vector2d point1(0.3, -0.2);
  const Eigen::Vector2d point2(-0.15, 0.4);
  const Jet err_scalar = SampsonError<Jet>(E, point1, point2);
  const Jet err_jet =
      SampsonError<Jet>(E, point1.cast<Jet>(), point2.cast<Jet>());
  EXPECT_NEAR(err_scalar.a, err_jet.a, 1e-12);
  EXPECT_THAT(err_scalar.v, EigenMatrixNear(err_jet.v, 1e-12));

  const Eigen::Vector3d ray1 = Eigen::Vector3d(0.1, 0.2, 1.0).normalized();
  const Eigen::Vector3d ray2 = Eigen::Vector3d(-0.2, 0.15, 1.0).normalized();
  const Eigen::Matrix3x2d jac1 =
      (Eigen::Matrix3x2d() << 1.0, 0.1, 0.05, 1.0, 0.2, -0.1).finished();
  const Eigen::Matrix3x2d jac2 =
      (Eigen::Matrix3x2d() << 0.9, -0.05, 0.1, 1.1, -0.1, 0.15).finished();
  const Jet tangent_scalar =
      TangentSampsonError<Jet>(E, ray1, jac1, ray2, jac2);
  const Jet tangent_jet = TangentSampsonError<Jet>(E,
                                                   ray1.cast<Jet>(),
                                                   jac1.cast<Jet>(),
                                                   ray2.cast<Jet>(),
                                                   jac2.cast<Jet>());
  EXPECT_NEAR(tangent_scalar.a, tangent_jet.a, 1e-12);
  EXPECT_THAT(tangent_scalar.v, EigenMatrixNear(tangent_jet.v, 1e-12));
}

TEST(RelPoseParamsFromRigid3d, RoundTrip) {
  const Rigid3d pose(Eigen::Quaterniond(Eigen::AngleAxisd(
                         0.7, Eigen::Vector3d(0.2, -1, 0.5).normalized())),
                     Eigen::Vector3d(0.6, -0.3, 1.0));
  const RelPoseParams params = RelPoseParamsFromRigid3d(pose);
  const Eigen::Vector4d quat_coeffs = pose.rotation().normalized().coeffs();
  const Eigen::Vector3d unit_translation = pose.translation().normalized();
  EXPECT_THAT(Eigen::Vector4d(params.head<4>()),
              EigenMatrixNear(quat_coeffs, 1e-12));
  EXPECT_THAT(Eigen::Vector3d(params.tail<3>()),
              EigenMatrixNear(unit_translation, 1e-12));

  const Rigid3d round_trip = Rigid3dFromRelPoseParams(params.data());
  EXPECT_THAT(Eigen::Vector4d(round_trip.rotation().coeffs()),
              EigenMatrixNear(quat_coeffs, 1e-12));
  EXPECT_THAT(Eigen::Vector3d(round_trip.translation()),
              EigenMatrixNear(unit_translation, 1e-12));
}
}  // namespace
}  // namespace colmap
