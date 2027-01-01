// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/cost_functions/tiny_sampson_error.h"

#include "colmap/estimators/cost_functions/sampson_error.h"
#include "colmap/geometry/essential_matrix.h"
#include "colmap/geometry/rigid3.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/SVD>
#include <gtest/gtest.h>

namespace colmap {
namespace {

// The batched functor's squared residuals match
// ComputeSquaredTangentSampsonError at several 7-parameter poses.
TEST(TinyTangentSampsonErrorCostFunctor, MatchesSquaredTangentSampsonError) {
  auto make = [](const Eigen::Vector3d& ray, const Eigen::Matrix3x2d& jac) {
    return CamRayWithJac{ray.normalized(), jac};
  };
  const std::vector<CamRayWithJac> cam_rays1_with_jac = {
      make({0.1, 0.2, 1},
           (Eigen::Matrix3x2d() << 1.0, 0.1, 0.05, 1.0, 0.2, -0.1).finished()),
      make(
          {-0.3, 0.1, 1},
          (Eigen::Matrix3x2d() << 0.9, -0.1, 0.15, 1.1, -0.05, 0.2).finished()),
      make({0.2, -0.25, 1},
           (Eigen::Matrix3x2d() << 1.05, 0.0, 0.0, 0.95, 0.1, 0.1).finished())};
  const std::vector<CamRayWithJac> cam_rays2_with_jac = {
      make({0.15, -0.1, 1},
           (Eigen::Matrix3x2d() << 1.0, 0.05, -0.1, 1.0, 0.2, 0.0).finished()),
      make({0.05, 0.3, 1},
           (Eigen::Matrix3x2d() << 0.8, 0.2, 0.1, 1.2, 0.0, -0.15).finished()),
      make({-0.2, -0.15, 1},
           (Eigen::Matrix3x2d() << 1.1, -0.05, 0.05, 0.9, -0.1, 0.1)
               .finished())};

  const TinyTangentSampsonErrorCostFunctor functor(cam_rays1_with_jac,
                                                   cam_rays2_with_jac);

  const Eigen::Quaterniond q0(
      Eigen::AngleAxisd(0.9, Eigen::Vector3d(-1, 0.5, 2).normalized()));
  const Eigen::Vector3d t0 = Eigen::Vector3d(1.0, -2.0, 0.5).normalized();
  const Eigen::Quaterniond q1(
      Eigen::AngleAxisd(0.3, Eigen::Vector3d(0.2, -1, 0.7).normalized()));
  const Eigen::Vector3d t1 = Eigen::Vector3d(-0.4, 0.8, 1.2).normalized();

  const std::array<Eigen::Quaterniond, 2> quaternions = {q0, q1};
  const std::array<Eigen::Vector3d, 2> translations = {t0, t1};

  for (size_t k = 0; k < quaternions.size(); ++k) {
    const Eigen::Quaterniond q = quaternions[k].normalized();
    const Eigen::Vector3d& t = translations[k];
    double cam2_from_cam1[7] = {
        q.x(), q.y(), q.z(), q.w(), t.x(), t.y(), t.z()};

    std::vector<double> residuals(cam_rays1_with_jac.size());
    ASSERT_TRUE(functor(cam2_from_cam1, residuals.data(), nullptr));

    const Eigen::Matrix3d E = EssentialMatrixFromPose(Rigid3d(q, t));
    for (size_t i = 0; i < cam_rays1_with_jac.size(); ++i) {
      const double expected = ComputeSquaredTangentSampsonError(
          cam_rays1_with_jac[i], cam_rays2_with_jac[i], E);
      EXPECT_NEAR(residuals[i] * residuals[i], expected, 1e-9);
    }
  }
}

// The closed-form 7-parameter Jacobian matches central finite differences.
TEST(TinyTangentSampsonErrorCostFunctor, JacobianMatchesFiniteDifference) {
  auto make = [](const Eigen::Vector3d& ray, const Eigen::Matrix3x2d& jac) {
    return CamRayWithJac{ray.normalized(), jac};
  };
  const std::vector<CamRayWithJac> cam_rays1_with_jac = {
      make({0.1, 0.2, 1},
           (Eigen::Matrix3x2d() << 1.0, 0.1, 0.05, 1.0, 0.2, -0.1).finished()),
      make({-0.3, 0.1, 1},
           (Eigen::Matrix3x2d() << 0.9, -0.1, 0.15, 1.1, -0.05, 0.2)
               .finished())};
  const std::vector<CamRayWithJac> cam_rays2_with_jac = {
      make({0.15, -0.1, 1},
           (Eigen::Matrix3x2d() << 1.0, 0.05, -0.1, 1.0, 0.2, 0.0).finished()),
      make({0.05, 0.3, 1},
           (Eigen::Matrix3x2d() << 0.8, 0.2, 0.1, 1.2, 0.0, -0.15).finished())};
  const TinyTangentSampsonErrorCostFunctor functor(cam_rays1_with_jac,
                                                   cam_rays2_with_jac);
  const int n = static_cast<int>(cam_rays1_with_jac.size());

  const Eigen::Quaterniond q(
      Eigen::AngleAxisd(0.7, Eigen::Vector3d(0.2, -1, 0.5).normalized()));
  const Eigen::Vector3d t = Eigen::Vector3d(0.6, -0.3, 1.0).normalized();
  double p[7] = {q.x(), q.y(), q.z(), q.w(), t.x(), t.y(), t.z()};

  std::vector<double> residuals(n), jacobian(n * 7);
  ASSERT_TRUE(functor(p, residuals.data(), jacobian.data()));

  constexpr double kEps = 1e-6;
  for (int l = 0; l < 7; ++l) {
    double p_plus[7], p_minus[7];
    for (int k = 0; k < 7; ++k) {
      p_plus[k] = p[k];
      p_minus[k] = p[k];
    }
    p_plus[l] += kEps;
    p_minus[l] -= kEps;
    std::vector<double> res_plus(n), res_minus(n);
    functor(p_plus, res_plus.data(), nullptr);
    functor(p_minus, res_minus.data(), nullptr);
    for (int i = 0; i < n; ++i) {
      const double finite_diff = (res_plus[i] - res_minus[i]) / (2 * kEps);
      EXPECT_NEAR(jacobian[i + l * n], finite_diff, 1e-5);
    }
  }
}

// The analytic functor agrees with the independent autodiff
// TangentSampsonErrorCostFunctor (the one RefineRelativePose uses) on both the
// residual and the 7-parameter Jacobian, pinning the hand-derived Jacobian to a
// second implementation rather than to finite differences alone.
TEST(TinyTangentSampsonErrorCostFunctor, MatchesAutodiffCostFunctor) {
  auto make = [](const Eigen::Vector3d& ray, const Eigen::Matrix3x2d& jac) {
    return CamRayWithJac{ray.normalized(), jac};
  };
  const std::vector<CamRayWithJac> cam_rays1_with_jac = {
      make({0.1, 0.2, 1},
           (Eigen::Matrix3x2d() << 1.0, 0.1, 0.05, 1.0, 0.2, -0.1).finished()),
      make({-0.3, 0.1, 1},
           (Eigen::Matrix3x2d() << 0.9, -0.1, 0.15, 1.1, -0.05, 0.2)
               .finished())};
  const std::vector<CamRayWithJac> cam_rays2_with_jac = {
      make({0.15, -0.1, 1},
           (Eigen::Matrix3x2d() << 1.0, 0.05, -0.1, 1.0, 0.2, 0.0).finished()),
      make({0.05, 0.3, 1},
           (Eigen::Matrix3x2d() << 0.8, 0.2, 0.1, 1.2, 0.0, -0.15).finished())};
  const TinyTangentSampsonErrorCostFunctor functor(cam_rays1_with_jac,
                                                   cam_rays2_with_jac);
  const int n = static_cast<int>(cam_rays1_with_jac.size());

  const Eigen::Quaterniond q(
      Eigen::AngleAxisd(0.6, Eigen::Vector3d(0.3, -0.7, 0.5).normalized()));
  const Eigen::Vector3d t = Eigen::Vector3d(0.4, 0.9, -0.2).normalized();
  double p[7] = {q.x(), q.y(), q.z(), q.w(), t.x(), t.y(), t.z()};

  std::vector<double> residuals(n), jacobian(n * 7);
  ASSERT_TRUE(functor(p, residuals.data(), jacobian.data()));

  for (int i = 0; i < n; ++i) {
    std::unique_ptr<ceres::CostFunction> cost(
        TangentSampsonErrorCostFunctor::Create(cam_rays1_with_jac[i],
                                               cam_rays2_with_jac[i]));
    double residual_ad = 0.0;
    double jacobian_ad[7] = {};
    double* jacobian_ad_ptrs[] = {jacobian_ad};
    const double* param_ptrs[] = {p};
    ASSERT_TRUE(cost->Evaluate(param_ptrs, &residual_ad, jacobian_ad_ptrs));
    EXPECT_NEAR(residuals[i], residual_ad, 1e-9);
    for (int l = 0; l < 7; ++l) {
      EXPECT_NEAR(jacobian[i + l * n], jacobian_ad[l], 1e-9);
    }
  }
}

// The batched focal functor's residuals match the pixel-space squared Sampson
// error of the fundamental matrix F = diag(1/f, 1/f, 1) * E * diag(1/f, 1/f, 1)
// implied by the pose and shared focal, at several poses and focal lengths.
TEST(TinyFocalSampsonErrorCostFunctor, MatchesSquaredSampsonError) {
  // Principal-point-centered image points (u - cx, v - cy), not calibrated
  // rays.
  const std::vector<Eigen::Vector2d> points1 = {
      {120.0, -45.0}, {-200.0, 80.0}, {33.0, 210.0}};
  const std::vector<Eigen::Vector2d> points2 = {
      {95.0, -60.0}, {-180.0, 100.0}, {50.0, 190.0}};

  const TinyFocalSampsonErrorCostFunctor functor(points1, points2);

  const Eigen::Quaterniond q0(
      Eigen::AngleAxisd(0.7, Eigen::Vector3d(0.3, -1.0, 0.5).normalized()));
  const Eigen::Vector3d t0 = Eigen::Vector3d(1.0, -0.5, 2.0).normalized();
  const Eigen::Quaterniond q1(
      Eigen::AngleAxisd(0.25, Eigen::Vector3d(-0.6, 0.4, 1.0).normalized()));
  const Eigen::Vector3d t1 = Eigen::Vector3d(-0.7, 1.1, 0.3).normalized();

  const std::array<Eigen::Quaterniond, 2> quaternions = {q0, q1};
  const std::array<Eigen::Vector3d, 2> translations = {t0, t1};
  const std::array<double, 2> focals = {900.0, 1500.0};

  for (size_t k = 0; k < quaternions.size(); ++k) {
    const Eigen::Quaterniond q = quaternions[k].normalized();
    const Eigen::Vector3d& t = translations[k];
    const double focal = focals[k];
    double params[8] = {
        q.x(), q.y(), q.z(), q.w(), t.x(), t.y(), t.z(), std::log(focal)};

    std::vector<double> residuals(points1.size());
    ASSERT_TRUE(functor(params, residuals.data()));

    // Independent reference: build the pixel-space fundamental matrix and
    // evaluate the squared Sampson error with a matrix-based implementation.
    const Eigen::Matrix3d E = EssentialMatrixFromPose(Rigid3d(q, t));
    const double inv_f = 1.0 / focal;
    const Eigen::DiagonalMatrix<double, 3> K_inv(inv_f, inv_f, 1.0);
    const Eigen::Matrix3d F = K_inv * E * K_inv;
    std::vector<double> expected_squared;
    ComputeSquaredSampsonError(points1, points2, F, &expected_squared);

    for (size_t i = 0; i < points1.size(); ++i) {
      EXPECT_NEAR(residuals[i] * residuals[i], expected_squared[i], 1e-9);
    }
  }
}

TEST(TinyFocalSampsonErrorCostFunctor, JacobianMatchesAutodiff) {
  const std::vector<Eigen::Vector2d> points1 = {
      {120.0, -45.0}, {-200.0, 80.0}, {0.0, 0.0}, {33.0, 210.0}};
  const std::vector<Eigen::Vector2d> points2 = {
      {-80.0, 130.0}, {100.0, -40.0}, {0.0, 0.0}, {-70.0, 60.0}};
  const TinyFocalSampsonErrorCostFunctor functor(points1, points2);
  TinyFocalSampsonErrorCostFunctor::AutoDiffFunction autodiff(functor);
  const std::array<Eigen::Quaterniond, 2> rotations = {
      Eigen::Quaterniond::Identity(),
      Eigen::Quaterniond(
          Eigen::AngleAxisd(0.7, Eigen::Vector3d(0.2, -1, 0.5).normalized()))};
  const std::array<Eigen::Vector3d, 3> translations = {
      Eigen::Vector3d::Zero(),
      Eigen::Vector3d::UnitZ(),
      Eigen::Vector3d(0.6, -0.3, 1.0).normalized()};
  const int n = static_cast<int>(points1.size());
  std::vector<double> residuals(n), residuals_ad(n), residuals_only(n);
  std::vector<double> jacobian(n * 8), jacobian_ad(n * 8);
  for (const auto& q : rotations) {
    for (const auto& t : translations) {
      for (const double focal : {1.0, 200.0, 1100.0, 10000.0, 1e50, 1e100}) {
        const double p[8] = {
            q.x(), q.y(), q.z(), q.w(), t.x(), t.y(), t.z(), std::log(focal)};
        ASSERT_TRUE(functor(p, residuals.data(), jacobian.data()));
        ASSERT_TRUE(functor(p, residuals_only.data(), nullptr));
        ASSERT_TRUE(autodiff(p, residuals_ad.data(), jacobian_ad.data()));
        for (int i = 0; i < n; ++i) {
          const double tolerance =
              1e-10 * std::max(1.0, std::abs(residuals_ad[i]));
          EXPECT_NEAR(residuals[i], residuals_ad[i], tolerance);
          EXPECT_NEAR(residuals_only[i], residuals_ad[i], tolerance);
        }
        for (int i = 0; i < n * 8; ++i) {
          EXPECT_NEAR(jacobian[i],
                      jacobian_ad[i],
                      1e-10 * std::max(1.0, std::abs(jacobian_ad[i])));
        }
      }
    }
  }
}

TEST(TinyFocalSampsonErrorCostFunctor, JacobianMatchesFiniteDifference) {
  const std::vector<Eigen::Vector2d> points1 = {
      {120.0, -45.0}, {-200.0, 80.0}, {33.0, 210.0}};
  const std::vector<Eigen::Vector2d> points2 = {
      {-80.0, 130.0}, {100.0, -40.0}, {-70.0, 60.0}};
  const TinyFocalSampsonErrorCostFunctor functor(points1, points2);
  const Eigen::Quaterniond q(
      Eigen::AngleAxisd(0.7, Eigen::Vector3d(0.2, -1, 0.5).normalized()));
  const Eigen::Vector3d t = Eigen::Vector3d(0.6, -0.3, 1.0).normalized();
  const std::array<double, 8> p = {
      q.x(), q.y(), q.z(), q.w(), t.x(), t.y(), t.z(), std::log(1100.0)};
  const int n = static_cast<int>(points1.size());
  std::vector<double> residuals(n), jacobian(n * 8);
  ASSERT_TRUE(functor(p.data(), residuals.data(), jacobian.data()));
  constexpr double kEps = 1e-6;
  for (int l = 0; l < 8; ++l) {
    auto p_plus = p;
    auto p_minus = p;
    p_plus[l] += kEps;
    p_minus[l] -= kEps;
    std::vector<double> res_plus(n), res_minus(n);
    ASSERT_TRUE(functor(p_plus.data(), res_plus.data(), nullptr));
    ASSERT_TRUE(functor(p_minus.data(), res_minus.data(), nullptr));
    for (int i = 0; i < n; ++i) {
      const double finite_diff = (res_plus[i] - res_minus[i]) / (2 * kEps);
      EXPECT_NEAR(jacobian[i + l * n], finite_diff, 1e-5);
    }
  }
}

// Centered image points of the uncalibrated view and bearing rays with
// unprojection Jacobians for the calibrated view. The rays deliberately include
// one with z < 0, which no pinhole image plane could represent but a spherical
// camera observes.
std::vector<Eigen::Vector2d> OneSidedFocalTestPoints1() {
  return {{120.0, -45.0}, {-200.0, 80.0}, {33.0, 210.0}};
}

std::vector<CamRayWithJac> OneSidedFocalTestRays2() {
  auto make = [](const Eigen::Vector3d& ray, const Eigen::Matrix3x2d& jac) {
    return CamRayWithJac{ray.normalized(), jac};
  };
  return {make({0.08, -0.05, 1.0},
               (Eigen::Matrix3x2d() << 1.1e-3, 5e-5, -1e-4, 1.2e-3, 2e-4, 0.0)
                   .finished()),
          make({-0.9, 0.4, 0.2},
               (Eigen::Matrix3x2d() << 9e-4, -1e-4, 1.5e-4, 1.1e-3, -5e-5, 2e-4)
                   .finished()),
          make({0.3, 0.7, -0.6},
               (Eigen::Matrix3x2d() << 8e-4, 2e-4, 1e-4, 1.3e-3, 0.0, -1.5e-4)
                   .finished())};
}

// The functor's squared residuals match ComputeSquaredTangentSampsonError under
// M = E * K1inv, with the uncalibrated view's constant measurement Jacobian
// d(x, y, 1)/d(x, y), at several poses and focal lengths.
TEST(TinyOneSidedFocalTangentSampsonErrorCostFunctor,
     MatchesSquaredTangentSampsonError) {
  const std::vector<Eigen::Vector2d> points1 = OneSidedFocalTestPoints1();
  const std::vector<CamRayWithJac> cam_rays2_with_jac =
      OneSidedFocalTestRays2();
  const TinyOneSidedFocalTangentSampsonErrorCostFunctor functor(
      points1, cam_rays2_with_jac);

  const Eigen::Quaterniond q0(
      Eigen::AngleAxisd(0.7, Eigen::Vector3d(0.3, -1.0, 0.5).normalized()));
  const Eigen::Vector3d t0 = Eigen::Vector3d(1.0, -0.5, 2.0).normalized();
  const Eigen::Quaterniond q1(
      Eigen::AngleAxisd(0.25, Eigen::Vector3d(-0.6, 0.4, 1.0).normalized()));
  const Eigen::Vector3d t1 = Eigen::Vector3d(-0.7, 1.1, 0.3).normalized();

  const std::array<Eigen::Quaterniond, 2> quaternions = {q0, q1};
  const std::array<Eigen::Vector3d, 2> translations = {t0, t1};
  const std::array<double, 2> focals1 = {900.0, 1500.0};

  const Eigen::Matrix3x2d J1 =
      (Eigen::Matrix3x2d() << 1, 0, 0, 1, 0, 0).finished();

  for (size_t k = 0; k < quaternions.size(); ++k) {
    const Eigen::Quaterniond q = quaternions[k].normalized();
    const Eigen::Vector3d& t = translations[k];
    const double focal1 = focals1[k];
    double params[8] = {
        q.x(), q.y(), q.z(), q.w(), t.x(), t.y(), t.z(), std::log(focal1)};

    std::vector<double> residuals(points1.size());
    ASSERT_TRUE(functor(params, residuals.data(), nullptr));

    const Eigen::Matrix3d M =
        EssentialMatrixFromPose(Rigid3d(q, t)) *
        Eigen::DiagonalMatrix<double, 3>(1.0 / focal1, 1.0 / focal1, 1.0);
    for (size_t i = 0; i < points1.size(); ++i) {
      const double expected =
          ComputeSquaredTangentSampsonError(points1[i].homogeneous(),
                                            J1,
                                            cam_rays2_with_jac[i].ray,
                                            cam_rays2_with_jac[i].jacobian,
                                            M);
      EXPECT_NEAR(residuals[i] * residuals[i], expected, 1e-9);
    }
  }
}

// The closed-form 8-parameter Jacobian matches central finite differences. This
// covers the log-focal column, whose correctness rests on the unknown focal
// entering only through M and never through a measurement Jacobian.
TEST(TinyOneSidedFocalTangentSampsonErrorCostFunctor,
     JacobianMatchesFiniteDifference) {
  const std::vector<Eigen::Vector2d> points1 = OneSidedFocalTestPoints1();
  const std::vector<CamRayWithJac> cam_rays2_with_jac =
      OneSidedFocalTestRays2();
  const TinyOneSidedFocalTangentSampsonErrorCostFunctor functor(
      points1, cam_rays2_with_jac);
  const int n = static_cast<int>(points1.size());

  const Eigen::Quaterniond q(
      Eigen::AngleAxisd(0.7, Eigen::Vector3d(0.2, -1, 0.5).normalized()));
  const Eigen::Vector3d t = Eigen::Vector3d(0.6, -0.3, 1.0).normalized();
  double p[8] = {
      q.x(), q.y(), q.z(), q.w(), t.x(), t.y(), t.z(), std::log(1100.0)};

  std::vector<double> residuals(n), jacobian(n * 8);
  ASSERT_TRUE(functor(p, residuals.data(), jacobian.data()));

  constexpr double kEps = 1e-6;
  for (int l = 0; l < 8; ++l) {
    double p_plus[8], p_minus[8];
    for (int k = 0; k < 8; ++k) {
      p_plus[k] = p[k];
      p_minus[k] = p[k];
    }
    p_plus[l] += kEps;
    p_minus[l] -= kEps;
    std::vector<double> res_plus(n), res_minus(n);
    functor(p_plus, res_plus.data(), nullptr);
    functor(p_minus, res_minus.data(), nullptr);
    for (int i = 0; i < n; ++i) {
      const double finite_diff = (res_plus[i] - res_minus[i]) / (2 * kEps);
      EXPECT_NEAR(jacobian[i + l * n], finite_diff, 1e-5);
    }
  }
}

// The analytic functor agrees with its own autodiff wrapper on both the
// residual and the 8-parameter Jacobian, pinning the hand-derived Jacobian to a
// second implementation rather than to finite differences alone.
TEST(TinyOneSidedFocalTangentSampsonErrorCostFunctor, MatchesAutodiffFunction) {
  const std::vector<Eigen::Vector2d> points1 = OneSidedFocalTestPoints1();
  const std::vector<CamRayWithJac> cam_rays2_with_jac =
      OneSidedFocalTestRays2();
  const TinyOneSidedFocalTangentSampsonErrorCostFunctor functor(
      points1, cam_rays2_with_jac);
  TinyOneSidedFocalTangentSampsonErrorCostFunctor::AutoDiffFunction autodiff(
      functor);
  const int n = static_cast<int>(points1.size());

  const Eigen::Quaterniond q(
      Eigen::AngleAxisd(0.6, Eigen::Vector3d(0.3, -0.7, 0.5).normalized()));
  const Eigen::Vector3d t = Eigen::Vector3d(0.4, 0.9, -0.2).normalized();
  double p[8] = {
      q.x(), q.y(), q.z(), q.w(), t.x(), t.y(), t.z(), std::log(1250.0)};

  std::vector<double> residuals(n), jacobian(n * 8);
  ASSERT_TRUE(functor(p, residuals.data(), jacobian.data()));

  std::vector<double> residuals_ad(n), jacobian_ad(n * 8);
  ASSERT_TRUE(autodiff(p, residuals_ad.data(), jacobian_ad.data()));

  for (int i = 0; i < n; ++i) {
    EXPECT_NEAR(residuals[i], residuals_ad[i], 1e-9);
    for (int l = 0; l < 8; ++l) {
      EXPECT_NEAR(jacobian[i + l * n], jacobian_ad[i + l * n], 1e-9);
    }
  }
}

// Image points shared by the fundamental matrix functor tests, in the
// normalized frame the refiner solves in.
std::vector<Eigen::Vector2d> FundamentalTestPoints1() {
  return {
      {0.10, 0.20}, {-0.30, 0.10}, {0.20, -0.25}, {-0.15, -0.35}, {0.40, 0.05}};
}

std::vector<Eigen::Vector2d> FundamentalTestPoints2() {
  return {
      {0.15, -0.10}, {0.05, 0.30}, {-0.20, -0.15}, {0.25, 0.35}, {-0.05, 0.45}};
}

Eigen::Matrix3d FundamentalFromParams(const double* params) {
  return TinyFundamentalSampsonErrorCostFunctor::FundamentalFromParams(params);
}

// The factorized parameterization always yields a rank-2 matrix with singular
// values (1, sigma, 0), which is what makes the truncation step of the 8-point
// algorithm unnecessary.
TEST(TinyFundamentalSampsonErrorCostFunctor, ParameterizationIsRankTwo) {
  const Eigen::Quaterniond qU(
      Eigen::AngleAxisd(0.8, Eigen::Vector3d(0.3, -1, 0.5).normalized()));
  const Eigen::Quaterniond qV(
      Eigen::AngleAxisd(-0.4, Eigen::Vector3d(1, 0.2, -0.7).normalized()));
  const double sigma = 0.6;
  const double params[9] = {
      qU.x(), qU.y(), qU.z(), qU.w(), qV.x(), qV.y(), qV.z(), qV.w(), sigma};

  const Eigen::Matrix3d F = FundamentalFromParams(params);
  const Eigen::Vector3d singular_values =
      Eigen::JacobiSVD<Eigen::Matrix3d>(F).singularValues();
  EXPECT_NEAR(singular_values(0), 1.0, 1e-12);
  EXPECT_NEAR(singular_values(1), sigma, 1e-12);
  EXPECT_NEAR(singular_values(2), 0.0, 1e-12);
}

// The batched functor's squared residuals match ComputeSquaredSampsonError at
// several points in the 9-parameter space.
TEST(TinyFundamentalSampsonErrorCostFunctor, MatchesSquaredSampsonError) {
  const std::vector<Eigen::Vector2d> points1 = FundamentalTestPoints1();
  const std::vector<Eigen::Vector2d> points2 = FundamentalTestPoints2();
  const TinyFundamentalSampsonErrorCostFunctor functor(points1, points2);

  const std::array<Eigen::Quaterniond, 2> quaternions_U = {
      Eigen::Quaterniond(
          Eigen::AngleAxisd(0.9, Eigen::Vector3d(-1, 0.5, 2).normalized())),
      Eigen::Quaterniond(
          Eigen::AngleAxisd(0.2, Eigen::Vector3d(0.4, 1, -0.3).normalized()))};
  const std::array<Eigen::Quaterniond, 2> quaternions_V = {
      Eigen::Quaterniond(
          Eigen::AngleAxisd(0.3, Eigen::Vector3d(0.2, -1, 0.7).normalized())),
      Eigen::Quaterniond(
          Eigen::AngleAxisd(-0.6, Eigen::Vector3d(1, 0.1, 0.2).normalized()))};
  const std::array<double, 2> sigmas = {0.85, 0.35};

  for (size_t k = 0; k < sigmas.size(); ++k) {
    const Eigen::Quaterniond qU = quaternions_U[k].normalized();
    const Eigen::Quaterniond qV = quaternions_V[k].normalized();
    const double params[9] = {qU.x(),
                              qU.y(),
                              qU.z(),
                              qU.w(),
                              qV.x(),
                              qV.y(),
                              qV.z(),
                              qV.w(),
                              sigmas[k]};

    std::vector<double> residuals(points1.size());
    ASSERT_TRUE(functor(params, residuals.data(), nullptr));

    std::vector<double> expected;
    ComputeSquaredSampsonError(
        points1, points2, FundamentalFromParams(params), &expected);
    for (size_t i = 0; i < points1.size(); ++i) {
      EXPECT_NEAR(residuals[i] * residuals[i], expected[i], 1e-12);
    }
  }
}

// The closed-form 9-parameter Jacobian matches central finite differences.
TEST(TinyFundamentalSampsonErrorCostFunctor, JacobianMatchesFiniteDifference) {
  const std::vector<Eigen::Vector2d> points1 = FundamentalTestPoints1();
  const std::vector<Eigen::Vector2d> points2 = FundamentalTestPoints2();
  const TinyFundamentalSampsonErrorCostFunctor functor(points1, points2);
  const int n = static_cast<int>(points1.size());

  const Eigen::Quaterniond qU(
      Eigen::AngleAxisd(0.7, Eigen::Vector3d(0.2, -1, 0.5).normalized()));
  const Eigen::Quaterniond qV(
      Eigen::AngleAxisd(0.5, Eigen::Vector3d(-0.6, 0.3, 1).normalized()));
  double p[9] = {
      qU.x(), qU.y(), qU.z(), qU.w(), qV.x(), qV.y(), qV.z(), qV.w(), 0.7};

  std::vector<double> residuals(n), jacobian(n * 9);
  ASSERT_TRUE(functor(p, residuals.data(), jacobian.data()));

  constexpr double kEps = 1e-6;
  for (int l = 0; l < 9; ++l) {
    double p_plus[9], p_minus[9];
    for (int k = 0; k < 9; ++k) {
      p_plus[k] = p[k];
      p_minus[k] = p[k];
    }
    p_plus[l] += kEps;
    p_minus[l] -= kEps;
    std::vector<double> res_plus(n), res_minus(n);
    functor(p_plus, res_plus.data(), nullptr);
    functor(p_minus, res_minus.data(), nullptr);
    for (int i = 0; i < n; ++i) {
      const double finite_diff = (res_plus[i] - res_minus[i]) / (2 * kEps);
      EXPECT_NEAR(jacobian[i + l * n], finite_diff, 1e-5);
    }
  }
}

}  // namespace
}  // namespace colmap
