// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/cost_functions/bounds.h"

#include "colmap/estimators/cost_functions/utils.h"

#include <limits>
#include <memory>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

namespace colmap {
namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

TEST(CameraParamBoundsBufferCostFunction, InteriorZeroAndAsymmetricJacobians) {
  // Parameter block of size 4:
  // - idx 0: asymmetric two-sided buffer (lo_slope=40, hi_slope=25)
  // - idx 3: upper-only buffer (lo_buf = -inf, e.g. EUCM alpha = 0)
  const std::vector<CameraParamBoundsBufferCostFunction::Coord> coords = {
      {/*idx=*/0,
       /*lo_buf=*/1.0,
       /*lo_slope=*/40.0,
       /*hi_buf=*/9.0,
       /*hi_slope=*/25.0},
      {/*idx=*/3,
       /*lo_buf=*/-kInf,
       /*lo_slope=*/0.0,
       /*hi_buf=*/0.99,
       /*hi_slope=*/50.0},
  };
  std::unique_ptr<ceres::CostFunction> cost(
      CameraParamBoundsBufferCostFunction::Create(/*num_params=*/4, coords));

  ASSERT_EQ(cost->num_residuals(), 2);
  ASSERT_EQ(cost->parameter_block_sizes(), std::vector<int>{4});

  auto eval = [&](const Eigen::Vector4d& x,
                  Eigen::Vector2d& r,
                  Eigen::Matrix<double, 2, 4, Eigen::RowMajor>& J) {
    const double* params[1] = {x.data()};
    double* jacs[1] = {J.data()};
    ASSERT_TRUE(cost->Evaluate(params, r.data(), jacs));
  };

  Eigen::Vector2d r;
  Eigen::Matrix<double, 2, 4, Eigen::RowMajor> J;

  // Interior, exact buffer edges, and omitted lower side (x[3] = 0.0) are zero.
  for (const Eigen::Vector4d& x : {Eigen::Vector4d(5.0, 42.0, -7.0, 0.0),
                                   Eigen::Vector4d(1.0, 0.0, 0.0, -10.0),
                                   Eigen::Vector4d(9.0, 0.0, 0.0, 0.99)}) {
    eval(x, r, J);
    EXPECT_DOUBLE_EQ(r[0], 0.0);
    EXPECT_DOUBLE_EQ(r[1], 0.0);
    EXPECT_EQ(J.norm(), 0.0);
  }

  // Lower buffer on idx 0 (0.5 < 1.0) and upper buffer on idx 3 (0.995 > 0.99).
  const Eigen::Vector4d x_buf(0.5, 123.0, -456.0, 0.995);
  eval(x_buf, r, J);
  EXPECT_NEAR(r[0], 40.0 * (0.5 - 1.0), 1e-12);
  EXPECT_NEAR(r[1], 50.0 * (0.995 - 0.99), 1e-12);

  // Verify analytical Jacobian against central finite differences.
  constexpr double kEps = 1e-7;
  for (int col = 0; col < 4; ++col) {
    Eigen::Vector4d xp = x_buf;
    Eigen::Vector4d xm = x_buf;
    xp[col] += kEps;
    xm[col] -= kEps;
    Eigen::Vector2d rp, rm;
    const double* pp[1] = {xp.data()};
    const double* pm[1] = {xm.data()};
    ASSERT_TRUE(cost->Evaluate(pp, rp.data(), nullptr));
    double* null_jacs[1] = {nullptr};
    ASSERT_TRUE(cost->Evaluate(pm, rm.data(), null_jacs));
    const Eigen::Vector2d fd = (rp - rm) / (2.0 * kEps);
    EXPECT_TRUE(J.col(col).isApprox(fd, 1e-6)) << "col " << col;
  }
  EXPECT_EQ(J.col(1).norm(), 0.0);
  EXPECT_EQ(J.col(2).norm(), 0.0);
}

TEST(CameraParamBoundsBufferCostFunction, ValidationThrowsOnInvalidInputs) {
  EXPECT_THROW(
      CameraParamBoundsBufferCostFunction(0, {{0, 0.0, 1.0, 1.0, 1.0}}),
      std::exception);
  EXPECT_THROW(CameraParamBoundsBufferCostFunction(2, {}), std::exception);
  EXPECT_THROW(
      CameraParamBoundsBufferCostFunction(2, {{-1, 0.0, 1.0, 1.0, 1.0}}),
      std::exception);
  EXPECT_THROW(
      CameraParamBoundsBufferCostFunction(2, {{2, 0.0, 1.0, 1.0, 1.0}}),
      std::exception);
  EXPECT_THROW(
      CameraParamBoundsBufferCostFunction(2, {{0, -kInf, 0.0, kInf, 0.0}}),
      std::exception);
  EXPECT_THROW(
      CameraParamBoundsBufferCostFunction(2, {{0, 2.0, 1.0, 1.0, 1.0}}),
      std::exception);
  EXPECT_THROW(
      CameraParamBoundsBufferCostFunction(2, {{0, 0.0, 0.0, 1.0, 1.0}}),
      std::exception);
  EXPECT_THROW(
      CameraParamBoundsBufferCostFunction(2, {{0, 0.0, 1.0, 1.0, kInf}}),
      std::exception);
}

TEST(CameraParamBoundsBufferCostFunction,
     CeresOptimizationUnbiasedInteriorAndBufferedWall) {
  // Coord 0: bounds [-1, 1], target 0.2 (interior) -> exact unbiased recovery.
  // Coord 1: bounds [-1, 1], target 5.0 (outside) -> stopped cleanly in buffer.
  Eigen::Vector2d x(0.0, 0.0);
  const Eigen::Vector2d target(0.2, 5.0);

  ceres::Problem problem;
  constexpr double kDataWeight = 100.0;
  problem.AddResidualBlock(
      CreateScaleWeightedCostFunction<NormalPriorCostFunctor<2>>(
          1.0 / kDataWeight, NormalPriorCostFunctor<2>::Create(target)),
      nullptr,
      x.data());

  constexpr double kLo = -1.0;
  constexpr double kHi = 1.0;
  constexpr double kBuf =
      CameraParamBoundsBufferCostFunction::kBufferFrac * (kHi - kLo);
  constexpr double kSlope = CameraParamBoundsBufferCostFunction::kWeight / kBuf;
  problem.AddResidualBlock(CameraParamBoundsBufferCostFunction::Create(
                               2,
                               {{0, kLo + kBuf, kSlope, kHi - kBuf, kSlope},
                                {1, kLo + kBuf, kSlope, kHi - kBuf, kSlope}}),
                           nullptr,
                           x.data());
  for (int i = 0; i < 2; ++i) {
    problem.SetParameterLowerBound(x.data(), i, kLo);
    problem.SetParameterUpperBound(x.data(), i, kHi);
  }

  ceres::Solver::Options solver_options;
  solver_options.function_tolerance = 1e-12;
  solver_options.gradient_tolerance = 1e-12;
  solver_options.parameter_tolerance = 1e-12;
  ceres::Solver::Summary summary;
  ceres::Solve(solver_options, &problem, &summary);

  EXPECT_TRUE(summary.IsSolutionUsable());
  EXPECT_NEAR(x[0], 0.2, 1e-9);
  const double expected_x1 =
      (kDataWeight * kDataWeight * target[1] + kSlope * kSlope * (kHi - kBuf)) /
      (kDataWeight * kDataWeight + kSlope * kSlope);
  EXPECT_GT(x[1], kHi - kBuf);
  EXPECT_LT(x[1], kHi);
  EXPECT_NEAR(x[1], expected_x1, 1e-7);
}

TEST(CameraParamBoundsBufferCostFunction,
     CameraModelFactoryNeutralAndCustomFocalRanges) {
  constexpr size_t kWidth = 1000;
  constexpr size_t kHeight = 800;

  // EUCM: neutral default has alpha = 0 (on lower bound) and beta = 1.
  // Verify alpha=0 stays strictly in the zero-residual interior while upper
  // alpha and focal walls remain active.
  {
    const CameraParamBounds bounds = CameraModelParamsBounds(
        EUCMCameraModel::model_id, kWidth, kHeight, 0.1, 10.0, 100.0);
    const std::vector<bool> is_const(bounds.lower.size(), false);
    std::unique_ptr<ceres::CostFunction> cost(
        CameraParamBoundsBufferCostFunction::Create(
            EUCMCameraModel::model_id, kWidth, kHeight, bounds, is_const));
    ASSERT_NE(cost, nullptr);
    ASSERT_EQ(cost->num_residuals(), 6);

    const std::vector<double> defaults = CameraModelInitializeParams(
        EUCMCameraModel::model_id, 1200.0, kWidth, kHeight);
    std::vector<double> r(cost->num_residuals());
    const double* params[1] = {defaults.data()};
    ASSERT_TRUE(cost->Evaluate(params, r.data(), nullptr));
    for (double ri : r) {
      EXPECT_DOUBLE_EQ(ri, 0.0);
    }

    // Just below upper bound of alpha (idx 4, upper = 1.0) triggers residual,
    // while alpha = 0.0 (lower bound) stays strictly zero.
    std::vector<double> near_hi = defaults;
    near_hi[4] = bounds.upper[4] - 1e-6;
    params[0] = near_hi.data();
    ASSERT_TRUE(cost->Evaluate(params, r.data(), nullptr));
    EXPECT_GT(r[4], 0.0);
  }

  // Custom telephoto [2.0, 5.0], wide-angle [0.1, 0.8], and boundary-adjacent
  // [1.19, 5.0] focal ranges must produce active, well-conditioned two-sided
  // focal buffer walls (not anchored to heuristic 1.2 * max_size).
  for (const auto& [min_ratio, max_ratio] :
       std::vector<std::pair<double, double>>{
           {2.0, 5.0}, {0.1, 0.8}, {1.19, 5.0}}) {
    const CameraParamBounds bounds =
        CameraModelParamsBounds(CameraModelId::kSimplePinhole,
                                kWidth,
                                kHeight,
                                min_ratio,
                                max_ratio,
                                100.0);
    // Refine only focal length (idx 0); principal point constant.
    const std::vector<bool> is_const = {false, true, true};
    std::unique_ptr<ceres::CostFunction> cost(
        CameraParamBoundsBufferCostFunction::Create(
            CameraModelId::kSimplePinhole, kWidth, kHeight, bounds, is_const));
    ASSERT_NE(cost, nullptr);
    ASSERT_EQ(cost->num_residuals(), 1);

    const double lo = bounds.lower[0];
    const double hi = bounds.upper[0];
    const double mid = 0.5 * (lo + hi);
    double r = 0.0;
    double J[3] = {0.0, 0.0, 0.0};
    double* jacs[1] = {J};

    std::vector<double> x = {mid, 500.0, 400.0};
    const double* params[1] = {x.data()};
    ASSERT_TRUE(cost->Evaluate(params, &r, jacs));
    EXPECT_DOUBLE_EQ(r, 0.0);
    EXPECT_DOUBLE_EQ(J[0], 0.0);

    // Near lower bound: active negative residual and finite positive slope.
    x[0] = lo + 1e-6;
    ASSERT_TRUE(cost->Evaluate(params, &r, jacs));
    EXPECT_LT(r, 0.0);
    EXPECT_GT(J[0], 0.0);
    const double expected_b_lo = std::min(
        CameraParamBoundsBufferCostFunction::kBufferFrac * (hi - lo), 0.1 * lo);
    EXPECT_NEAR(J[0],
                CameraParamBoundsBufferCostFunction::kWeight / expected_b_lo,
                1e-9);

    // Near upper bound: active positive residual and finite positive slope.
    x[0] = hi - 1e-6;
    ASSERT_TRUE(cost->Evaluate(params, &r, jacs));
    EXPECT_GT(r, 0.0);
    const double expected_b_hi =
        CameraParamBoundsBufferCostFunction::kBufferFrac * (hi - lo);
    EXPECT_NEAR(J[0],
                CameraParamBoundsBufferCostFunction::kWeight / expected_b_hi,
                1e-9);
  }

  // All-constant camera returns nullptr.
  {
    const CameraParamBounds bounds = CameraModelParamsBounds(
        CameraModelId::kSimplePinhole, kWidth, kHeight, 0.1, 10.0, 100.0);
    EXPECT_EQ(CameraParamBoundsBufferCostFunction::Create(
                  CameraModelId::kSimplePinhole,
                  kWidth,
                  kHeight,
                  bounds,
                  {true, true, true}),
              nullptr);
  }
}

TEST(ClampAndFreezeCameraParamBounds, ClampsFreezesAndValidates) {
  CameraParamBounds bounds;
  bounds.lower = {10.0, -1.0, 0.5};
  bounds.upper = {100.0, 1.0, 0.5};
  std::vector<double> params = {5.0, 2.5, 0.9};
  std::vector<bool> is_const = {false, true, false};

  ClampAndFreezeCameraParamBounds(
      bounds, span<double>(params.data(), params.size()), is_const);
  EXPECT_DOUBLE_EQ(params[0], 10.0);
  EXPECT_DOUBLE_EQ(params[1], 2.5);  // Constant param untouched.
  EXPECT_DOUBLE_EQ(params[2], 0.5);
  EXPECT_FALSE(is_const[0]);
  EXPECT_TRUE(is_const[1]);
  EXPECT_TRUE(is_const[2]);  // Singleton lower == upper freezes parameter.

  // Inverted bounds, NaN bounds, NaN param, and wrong span size throw.
  CameraParamBounds inverted = bounds;
  inverted.lower[0] = 200.0;
  std::vector<bool> free_mask = {false, false, false};
  EXPECT_THROW(
      ClampAndFreezeCameraParamBounds(
          inverted, span<double>(params.data(), params.size()), free_mask),
      std::invalid_argument);

  CameraParamBounds nan_bounds = bounds;
  nan_bounds.lower[0] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(
      ClampAndFreezeCameraParamBounds(
          nan_bounds, span<double>(params.data(), params.size()), free_mask),
      std::invalid_argument);

  std::vector<double> nan_params = {
      std::numeric_limits<double>::quiet_NaN(), 0.0, 0.5};
  EXPECT_THROW(ClampAndFreezeCameraParamBounds(
                   bounds,
                   span<double>(nan_params.data(), nan_params.size()),
                   free_mask),
               std::invalid_argument);

  EXPECT_THROW(ClampAndFreezeCameraParamBounds(
                   bounds, span<double>(params.data(), 2), free_mask),
               std::invalid_argument);
}

}  // namespace
}  // namespace colmap
