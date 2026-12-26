// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/cost_functions/camera_prior.h"

#include <memory>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

namespace colmap {
namespace {

TEST(CreateCameraExtraParamsPriorCostFunction, EmitsOnlyActiveExtraParamRows) {
  // EUCM has 6 params: [fx, fy, cx, cy, alpha, beta] with neutral (0.0, 1.0).
  const std::vector<bool> is_const = {false, false, true, true, false, false};
  std::unique_ptr<ceres::CostFunction> cost(
      CreateCameraExtraParamsPriorCostFunction(EUCMCameraModel::model_id,
                                               /*width=*/1024,
                                               /*height=*/768,
                                               /*mean_focal_length=*/1000.0,
                                               /*extra_params_weight=*/10.0,
                                               is_const,
                                               /*bounds=*/nullptr));
  ASSERT_NE(cost, nullptr);
  ASSERT_EQ(cost->num_residuals(), 2);
  ASSERT_EQ(cost->parameter_block_sizes(), std::vector<int>{6});

  const std::vector<double> x = {800.0, 1200.0, 512.0, 384.0, 0.25, 1.15};
  Eigen::Vector2d r;
  Eigen::Matrix<double, 2, 6, Eigen::RowMajor> J;
  const double* params[1] = {x.data()};
  double* jacs[1] = {J.data()};
  ASSERT_TRUE(cost->Evaluate(params, r.data(), jacs));

  EXPECT_NEAR(r[0], 2.5, 1e-12);
  EXPECT_NEAR(r[1], 1.5, 1e-12);
  Eigen::Matrix<double, 2, 6, Eigen::RowMajor> J_expected =
      Eigen::Matrix<double, 2, 6, Eigen::RowMajor>::Zero();
  J_expected(0, 4) = 10.0;
  J_expected(1, 5) = 10.0;
  EXPECT_TRUE(J.isApprox(J_expected, 1e-12));
}

TEST(CreateCameraExtraParamsPriorCostFunction, NormalizesSkewedPinholeSkew) {
  const std::vector<bool> is_const(SkewedPinholeCameraModel::num_params, false);
  std::unique_ptr<ceres::CostFunction> cost(
      CreateCameraExtraParamsPriorCostFunction(
          SkewedPinholeCameraModel::model_id,
          /*width=*/1024,
          /*height=*/768,
          /*mean_focal_length=*/1000.0,
          /*extra_params_weight=*/10.0,
          is_const,
          /*bounds=*/nullptr));
  ASSERT_NE(cost, nullptr);
  ASSERT_EQ(cost->num_residuals(), 1);

  const std::vector<double> x = {800.0, 1200.0, 512.0, 384.0, 50.0};
  double r = 0.0;
  Eigen::Matrix<double, 1, 5> J;
  const double* params[1] = {x.data()};
  double* jacs[1] = {J.data()};
  ASSERT_TRUE(cost->Evaluate(params, &r, jacs));
  EXPECT_NEAR(r, 0.5, 1e-12);
  EXPECT_NEAR(J(0, 4), 0.01, 1e-12);
  EXPECT_EQ(J.head<4>().norm(), 0.0);
}

TEST(CreateCameraExtraParamsPriorCostFunction,
     ClampsTargetAndSkipsInactiveModels) {
  // Clamps neutral target into bounds when bounds exclude default.
  CameraParamBounds bounds = CameraModelParamsBounds(
      SimpleRadialCameraModel::model_id, 1024, 768, 0.1, 10.0, 100.0);
  bounds.lower[3] = 0.2;
  bounds.upper[3] = 0.5;
  std::unique_ptr<ceres::CostFunction> cost(
      CreateCameraExtraParamsPriorCostFunction(
          SimpleRadialCameraModel::model_id,
          1024,
          768,
          1000.0,
          5.0,
          {false, true, true, false},
          &bounds));
  ASSERT_NE(cost, nullptr);
  ASSERT_EQ(cost->num_residuals(), 1);
  const std::vector<double> x = {1000.0, 512.0, 384.0, 0.2};
  double r = 1.0;
  const double* params[1] = {x.data()};
  ASSERT_TRUE(cost->Evaluate(params, &r, nullptr));
  EXPECT_DOUBLE_EQ(r, 0.0);

  // Zero weight, no extra params (Pinhole), or all extra params constant ->
  // nullptr.
  EXPECT_EQ(CreateCameraExtraParamsPriorCostFunction(
                SimpleRadialCameraModel::model_id,
                1024,
                768,
                1000.0,
                0.0,
                {false, false, false, false},
                nullptr),
            nullptr);
  EXPECT_EQ(
      CreateCameraExtraParamsPriorCostFunction(PinholeCameraModel::model_id,
                                               1024,
                                               768,
                                               1000.0,
                                               10.0,
                                               {false, false, false, false},
                                               nullptr),
      nullptr);
  EXPECT_EQ(CreateCameraExtraParamsPriorCostFunction(
                SimpleRadialCameraModel::model_id,
                1024,
                768,
                1000.0,
                10.0,
                {false, false, false, true},
                nullptr),
            nullptr);
}

}  // namespace
}  // namespace colmap
