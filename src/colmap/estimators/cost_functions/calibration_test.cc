// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/cost_functions/calibration.h"

#include "colmap/geometry/essential_matrix.h"
#include "colmap/geometry/rigid3.h"
#include "colmap/math/random.h"
#include "colmap/math/random_eigen.h"

#include <cmath>

#include <gtest/gtest.h>

namespace colmap {
namespace {

Eigen::Matrix3d CalibrationMatrix(double focal_length,
                                  const Eigen::Vector2d& principal_point) {
  Eigen::Matrix3d K;
  K << focal_length, 0, principal_point(0), 0, focal_length, principal_point(1),
      0, 0, 1;
  return K;
}

// Reference implementation of dist^2(A, E) / ||A||_F^2 via the SVD.
double NormalizedEssentialDistanceSq(const Eigen::Matrix3d& F,
                                     double focal_length1,
                                     const Eigen::Vector2d& principal_point1,
                                     double focal_length2,
                                     const Eigen::Vector2d& principal_point2) {
  const Eigen::Matrix3d A =
      CalibrationMatrix(focal_length2, principal_point2).transpose() * F *
      CalibrationMatrix(focal_length1, principal_point1);
  const Eigen::Vector3d s = A.jacobiSvd().singularValues();
  return (s(0) - s(1)) * (s(0) - s(1)) / (2 * (s(0) * s(0) + s(1) * s(1)));
}

TEST(EssentialManifoldFocalLengthCostFunctor, ZeroAtTrueFocalLengths) {
  const double focal_length1 = 1200;
  const double focal_length2 = 800;
  const Eigen::Vector2d principal_point1(640, 480);
  const Eigen::Vector2d principal_point2(400, 300);
  for (int i = 0; i < 100; ++i) {
    const Eigen::Matrix3d F = FundamentalFromEssentialMatrix(
        CalibrationMatrix(focal_length2, principal_point2),
        EssentialMatrixFromPose(
            Rigid3d(RandomEigenQuaterniond(), RandomEigenVectord<3>())),
        CalibrationMatrix(focal_length1, principal_point1));
    const EssentialManifoldFocalLengthCostFunctor cost_functor(
        F, principal_point1, principal_point2);
    EXPECT_LT(cost_functor.Evaluate(focal_length1, focal_length2).norm(), 1e-8);
    EXPECT_GT(cost_functor.Evaluate(1.2 * focal_length1, focal_length2).norm(),
              1e-4);
    EXPECT_GT(cost_functor.Evaluate(focal_length1, 0.8 * focal_length2).norm(),
              1e-4);
  }
}

TEST(EssentialManifoldFocalLengthCostFunctor,
     EqualsNormalizedEssentialDistance) {
  const Eigen::Vector2d principal_point1(640, 480);
  const Eigen::Vector2d principal_point2(400, 300);
  for (int i = 0; i < 100; ++i) {
    // Random rank-2 matrix, which is in general not a fundamental matrix of
    // any calibrated camera pair.
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(
        Eigen::Matrix3d::Random(), Eigen::ComputeFullU | Eigen::ComputeFullV);
    const Eigen::Vector3d singular_values(1, RandomUniformReal(0.01, 1.0), 0);
    const Eigen::Matrix3d F = RandomUniformReal(1e-6, 1e2) * svd.matrixU() *
                              singular_values.asDiagonal() *
                              svd.matrixV().transpose();
    const EssentialManifoldFocalLengthCostFunctor cost_functor(
        F, principal_point1, principal_point2);
    for (int j = 0; j < 10; ++j) {
      const double focal_length1 = RandomUniformReal(100.0, 5000.0);
      const double focal_length2 = RandomUniformReal(100.0, 5000.0);
      EXPECT_NEAR(
          cost_functor.Evaluate(focal_length1, focal_length2).squaredNorm(),
          NormalizedEssentialDistanceSq(F,
                                        focal_length1,
                                        principal_point1,
                                        focal_length2,
                                        principal_point2),
          1e-10);
    }
  }
}

TEST(EssentialManifoldFocalLengthCostFunctor, InvariantToScale) {
  const Eigen::Vector2d principal_point1(640, 480);
  const Eigen::Vector2d principal_point2(400, 300);
  for (int i = 0; i < 10; ++i) {
    const Eigen::Matrix3d F = FundamentalFromEssentialMatrix(
        CalibrationMatrix(800, principal_point2),
        EssentialMatrixFromPose(
            Rigid3d(RandomEigenQuaterniond(), RandomEigenVectord<3>())),
        CalibrationMatrix(1200, principal_point1));
    const EssentialManifoldFocalLengthCostFunctor reference_cost_functor(
        F, principal_point1, principal_point2);
    for (const double scale : {1e-200, 1e-100, 1e100, 1e200}) {
      const EssentialManifoldFocalLengthCostFunctor cost_functor(
          scale * F, principal_point1, principal_point2);
      for (int j = 0; j < 10; ++j) {
        const double focal_length1 = RandomUniformReal(100.0, 5000.0);
        const double focal_length2 = RandomUniformReal(100.0, 5000.0);
        // The residual vector is only defined up to an orthogonal transform
        // that depends on the signs of the null vectors, so compare norms.
        const Eigen::Vector2d residual =
            cost_functor.Evaluate(focal_length1, focal_length2);
        ASSERT_TRUE(residual.allFinite());
        EXPECT_NEAR(
            residual.norm(),
            reference_cost_functor.Evaluate(focal_length1, focal_length2)
                .norm(),
            1e-10);
      }
    }
  }
}

TEST(EssentialManifoldFocalLengthSameCameraCostFunctor, Nominal) {
  const double focal_length = 1000;
  const Eigen::Vector2d principal_point(640, 480);
  for (int i = 0; i < 10; ++i) {
    const Eigen::Matrix3d F = FundamentalFromEssentialMatrix(
        CalibrationMatrix(focal_length, principal_point),
        EssentialMatrixFromPose(
            Rigid3d(RandomEigenQuaterniond(), RandomEigenVectord<3>())),
        CalibrationMatrix(focal_length, principal_point));
    const EssentialManifoldFocalLengthSameCameraCostFunctor cost_functor(
        F, principal_point);
    const EssentialManifoldFocalLengthCostFunctor reference_cost_functor(
        F, principal_point, principal_point);
    for (const double test_focal_length :
         {focal_length, 0.7 * focal_length, 1.3 * focal_length}) {
      const double log_focal_length = std::log(test_focal_length);
      Eigen::Vector2d residual;
      EXPECT_TRUE(cost_functor(&log_focal_length, residual.data()));
      EXPECT_EQ(residual,
                reference_cost_functor.Evaluate(test_focal_length,
                                                test_focal_length));
      if (test_focal_length == focal_length) {
        EXPECT_LT(residual.norm(), 1e-8);
      } else {
        EXPECT_GT(residual.norm(), 1e-4);
      }
    }
  }
}

TEST(PrincipalPointPriorCostFunction, NominalAndJacobian) {
  std::unique_ptr<ceres::CostFunction> cost_function(
      PrincipalPointPriorCostFunction::Create(
          /*num_params=*/8,
          /*cx_idx=*/2,
          /*cy_idx=*/3,
          /*prior_cx=*/500.0,
          /*prior_cy=*/400.0,
          /*stddev=*/25.0));

  std::vector<double> params = {
      1000.0, 1005.0, 512.5, 387.5, 0.01, -0.02, 0.0, 0.0};
  const double* param_ptrs[] = {params.data()};
  Eigen::Vector2d residuals;
  Eigen::Matrix<double, 2, 8, Eigen::RowMajor> jacobian;
  double* jacobian_ptrs[] = {jacobian.data()};

  ASSERT_TRUE(
      cost_function->Evaluate(param_ptrs, residuals.data(), jacobian_ptrs));
  EXPECT_NEAR(residuals[0], (512.5 - 500.0) / 25.0, 1e-12);
  EXPECT_NEAR(residuals[1], (387.5 - 400.0) / 25.0, 1e-12);

  // Verify analytical Jacobian against central finite differences.
  constexpr double kEps = 1e-6;
  for (int j = 0; j < 8; ++j) {
    std::vector<double> params_plus = params;
    std::vector<double> params_minus = params;
    params_plus[j] += kEps;
    params_minus[j] -= kEps;
    const double* plus_ptrs[] = {params_plus.data()};
    const double* minus_ptrs[] = {params_minus.data()};
    Eigen::Vector2d res_plus, res_minus;
    ASSERT_TRUE(cost_function->Evaluate(plus_ptrs, res_plus.data(), nullptr));
    ASSERT_TRUE(cost_function->Evaluate(minus_ptrs, res_minus.data(), nullptr));
    const Eigen::Vector2d fd = (res_plus - res_minus) / (2.0 * kEps);
    EXPECT_NEAR(jacobian(0, j), fd[0], 1e-8);
    EXPECT_NEAR(jacobian(1, j), fd[1], 1e-8);
  }
}

}  // namespace
}  // namespace colmap
