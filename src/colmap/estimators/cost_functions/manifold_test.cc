// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/cost_functions/manifold.h"

#include "colmap/estimators/cost_functions/utils.h"

#include <cmath>
#include <limits>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

namespace colmap {
namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

TEST(BoundedParameterManifold, PlusMinusAndFiniteDifferenceJacobians) {
  // Coordinates:
  // 0: interval (-2, 4)
  // 1: constant (marked in constant_params)
  // 2: lower-bounded (0.5, +inf)
  // 3: upper-bounded (-inf, 3.0)
  // 4: singleton (1.5, 1.5) -> automatically constant
  // 5: unbounded (-inf, +inf)
  const std::vector<double> lower = {-2.0, -10.0, 0.5, -kInf, 1.5, -kInf};
  const std::vector<double> upper = {4.0, 10.0, kInf, 3.0, 1.5, kInf};
  const std::vector<int> constant_params = {1};

  auto manifold =
      CreateBoundedParameterManifold(lower, upper, constant_params);

#if CERES_VERSION_MAJOR >= 3 || \
    (CERES_VERSION_MAJOR == 2 && CERES_VERSION_MINOR >= 1)
  ASSERT_EQ(manifold->AmbientSize(), 6);
  ASSERT_EQ(manifold->TangentSize(), 4);

  const Eigen::Matrix<double, 6, 1> x(0.5, 7.0, 2.2, 1.1, 1.5, -3.4);
  const Eigen::Matrix<double, 6, 1> y(2.7, 7.0, 5.1, -1.5, 1.5, 4.2);
  const Eigen::Vector4d delta(0.4, -0.3, 0.25, 1.2);

  // Identity: Plus(x, 0) == x and Minus(x, x) == 0.
  Eigen::Matrix<double, 6, 1> x_out;
  const Eigen::Vector4d zero = Eigen::Vector4d::Zero();
  ASSERT_TRUE(manifold->Plus(x.data(), zero.data(), x_out.data()));
  EXPECT_TRUE(x_out.isApprox(x, 1e-12));

  Eigen::Vector4d d_out;
  ASSERT_TRUE(manifold->Minus(x.data(), x.data(), d_out.data()));
  EXPECT_NEAR(d_out.norm(), 0.0, 1e-12);

  // Round-trip: Plus(x, Minus(y, x)) == y and Minus(Plus(x, delta), x) == delta.
  ASSERT_TRUE(manifold->Minus(y.data(), x.data(), d_out.data()));
  ASSERT_TRUE(manifold->Plus(x.data(), d_out.data(), x_out.data()));
  EXPECT_TRUE(x_out.isApprox(y, 1e-10));

  ASSERT_TRUE(manifold->Plus(x.data(), delta.data(), x_out.data()));
  EXPECT_DOUBLE_EQ(x_out[1], x[1]);
  EXPECT_DOUBLE_EQ(x_out[4], x[4]);
  ASSERT_TRUE(manifold->Minus(x_out.data(), x.data(), d_out.data()));
  EXPECT_TRUE(d_out.isApprox(delta, 1e-10));

  // PlusJacobian matches central finite differences.
  Eigen::Matrix<double, 6, 4, Eigen::RowMajor> J_plus;
  ASSERT_TRUE(manifold->PlusJacobian(x.data(), J_plus.data()));
  constexpr double kEps = 1e-7;
  for (int k = 0; k < 4; ++k) {
    Eigen::Vector4d d_pos = Eigen::Vector4d::Zero();
    Eigen::Vector4d d_neg = Eigen::Vector4d::Zero();
    d_pos[k] = kEps;
    d_neg[k] = -kEps;
    Eigen::Matrix<double, 6, 1> xp, xm;
    ASSERT_TRUE(manifold->Plus(x.data(), d_pos.data(), xp.data()));
    ASSERT_TRUE(manifold->Plus(x.data(), d_neg.data(), xm.data()));
    const Eigen::Matrix<double, 6, 1> fd_col = (xp - xm) / (2.0 * kEps);
    EXPECT_TRUE(J_plus.col(k).isApprox(fd_col, 1e-6)) << "tangent col " << k;
  }

  // MinusJacobian matches central finite differences wrt y at y = x.
  Eigen::Matrix<double, 4, 6, Eigen::RowMajor> J_minus;
  ASSERT_TRUE(manifold->MinusJacobian(x.data(), J_minus.data()));
  for (int i = 0; i < 6; ++i) {
    Eigen::Matrix<double, 6, 1> yp = x;
    Eigen::Matrix<double, 6, 1> ym = x;
    yp[i] += kEps;
    ym[i] -= kEps;
    Eigen::Vector4d dp, dm;
    ASSERT_TRUE(manifold->Minus(yp.data(), x.data(), dp.data()));
    ASSERT_TRUE(manifold->Minus(ym.data(), x.data(), dm.data()));
    const Eigen::Vector4d fd_col = (dp - dm) / (2.0 * kEps);
    EXPECT_TRUE(J_minus.col(i).isApprox(fd_col, 1e-6)) << "ambient col " << i;
  }

  // RightMultiplyByPlusJacobian matches dense A * J_plus.
  Eigen::Matrix<double, 3, 6, Eigen::RowMajor> A;
  A << 1, 2, 3, 4, 5, 6, -1, 0.5, -2, 3, -4, 1.5, 0.2, -0.3, 0.4, -0.5, 0.6,
      -0.7;
  Eigen::Matrix<double, 3, 4, Eigen::RowMajor> AJ;
  ASSERT_TRUE(
      manifold->RightMultiplyByPlusJacobian(x.data(), 3, A.data(), AJ.data()));
  EXPECT_TRUE(AJ.isApprox(A * J_plus, 1e-12));

  // Extreme deltas stay finite and strictly inside open bounds.
  for (const double big : {-1e4, 1e4}) {
    const Eigen::Vector4d big_delta = Eigen::Vector4d::Constant(big);
    ASSERT_TRUE(manifold->Plus(x.data(), big_delta.data(), x_out.data()));
    EXPECT_TRUE(x_out.allFinite());
    EXPECT_GT(x_out[0], -2.0);
    EXPECT_LT(x_out[0], 4.0);
    EXPECT_GT(x_out[2], 0.5);
    EXPECT_LT(x_out[3], 3.0);
  }
#endif
}

TEST(BoundedParameterManifold, ClampToInteriorAndValidation) {
  const std::vector<double> lower = {0.0, -5.0, 0.0, -kInf, 2.0};
  const std::vector<double> upper = {1.0, 5.0, kInf, 3.0, 2.0};
  const std::vector<int> constant_params = {1};
  std::vector<double> params = {0.0, -100.0, -5.0, 100.0, -9.0};

  ClampToBoundedManifoldInterior(
      lower, upper, constant_params, params.data(), /*rel_margin=*/1e-3);
  EXPECT_DOUBLE_EQ(params[0], 1e-3);
  EXPECT_DOUBLE_EQ(params[1], -100.0);  // Constant untouched.
  EXPECT_DOUBLE_EQ(params[2], 1e-3);
  EXPECT_DOUBLE_EQ(params[3], 3.0 - 1e-3);
  EXPECT_DOUBLE_EQ(params[4], 2.0);  // Singleton pinned.

  // Invalid inputs throw.
  EXPECT_THROW(CreateBoundedParameterManifold({1.0}, {0.0}), std::exception);
  EXPECT_THROW(CreateBoundedParameterManifold({0.0, 1.0}, {1.0}),
               std::exception);
  EXPECT_THROW(CreateBoundedParameterManifold({0.0}, {1.0}, {0}),
               std::exception);
}

TEST(BoundedParameterManifold, CeresOptimizationRespectsBounds) {
  // Target is (-10, 5, -5, 10) for bounds:
  // 0: (-1, 1), 1: constant, 2: (0, +inf), 3: (-inf, 2).
  const std::vector<double> lower = {-1.0, -kInf, 0.0, -kInf};
  const std::vector<double> upper = {1.0, kInf, kInf, 2.0};
  const std::vector<int> constant_params = {1};

  Eigen::Vector4d x(0.0, 42.0, 1.0, 0.0);
  const Eigen::Vector4d target(-10.0, 5.0, -5.0, 10.0);

  ceres::Problem problem;
  problem.AddResidualBlock(
      NormalPriorCostFunctor<4>::Create(target), nullptr, x.data());
  SetManifold(&problem,
              x.data(),
              CreateBoundedParameterManifold(lower, upper, constant_params));

  ceres::Solver::Options solver_options;
  solver_options.max_num_iterations = 100;
  ceres::Solver::Summary summary;
  ceres::Solve(solver_options, &problem, &summary);

  EXPECT_TRUE(summary.IsSolutionUsable());
  EXPECT_GT(x[0], -1.0);
  EXPECT_NEAR(x[0], -1.0, 1e-4);
  EXPECT_DOUBLE_EQ(x[1], 42.0);
  EXPECT_GT(x[2], 0.0);
  EXPECT_NEAR(x[2], 0.0, 1e-4);
  EXPECT_LT(x[3], 2.0);
  EXPECT_NEAR(x[3], 2.0, 1e-4);
}

}  // namespace
}  // namespace colmap
