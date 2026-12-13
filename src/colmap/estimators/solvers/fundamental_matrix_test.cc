// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/solvers/fundamental_matrix.h"

#include "colmap/geometry/essential_matrix.h"
#include "colmap/math/random.h"
#include "colmap/math/random_eigen.h"

#include <numeric>

#include <Eigen/SVD>
#include <gtest/gtest.h>

namespace colmap {
namespace {

Eigen::Matrix3d RandomCalibrationMatrix() {
  return (Eigen::Matrix3d() << RandomUniformReal<double>(800, 1200),
          0,
          RandomUniformReal<double>(400, 600),
          0,
          RandomUniformReal<double>(800, 1200),
          RandomUniformReal<double>(400, 600),
          0,
          0,
          1)
      .finished();
}

void RandomEpipolarCorrespondences(const Rigid3d& cam2_from_cam1,
                                   const Eigen::Matrix3d& K,
                                   size_t num_points,
                                   std::vector<Eigen::Vector2d>& points1,
                                   std::vector<Eigen::Vector2d>& points2) {
  for (size_t i = 0; i < num_points; ++i) {
    points1.push_back(K.topRows<2>() * RandomEigenVectord<2>().homogeneous());
    const double random_depth = RandomUniformReal<double>(0.2, 2.0);
    points2.push_back((K * (cam2_from_cam1 * (random_depth * K.inverse() *
                                              points1.back().homogeneous())))
                          .hnormalized());
  }
}

template <typename Estimator>
void ExpectAtLeastOneValidModel(const Estimator& estimator,
                                const std::vector<Eigen::Vector2d>& points1,
                                const std::vector<Eigen::Vector2d>& points2,
                                Eigen::Matrix3d& expected_F,
                                std::vector<Eigen::Matrix3d>& models,
                                double F_eps = 1e-6,
                                double r_eps = 1e-6) {
  expected_F /= expected_F(2, 2);
  for (size_t i = 0; i < models.size(); ++i) {
    Eigen::Matrix3d F = models[i];
    F /= F(2, 2);
    if (!F.isApprox(expected_F, F_eps)) {
      continue;
    }

    std::vector<double> residuals;
    estimator.Residuals(points1, points2, F, &residuals);
    for (size_t j = 0; j < points1.size(); ++j) {
      EXPECT_LT(residuals[j], r_eps);
    }

    return;
  }
  ADD_FAILURE() << "No fundamental matrix is equal up to scale.";
}

TEST(FundamentalSevenPointEstimator, Reference) {
  const double points1_raw[] = {0.4964,
                                1.0577,
                                0.3650,
                                -0.0919,
                                -0.5412,
                                0.0159,
                                -0.5239,
                                0.9467,
                                0.3467,
                                0.5301,
                                0.2797,
                                0.0012,
                                -0.1986,
                                0.0460};

  const double points2_raw[] = {0.7570,
                                2.7340,
                                0.3961,
                                0.6981,
                                -0.6014,
                                0.7110,
                                -0.7385,
                                2.2712,
                                0.4177,
                                1.2132,
                                0.3052,
                                0.4835,
                                -0.2171,
                                0.5057};

  const size_t kNumPoints = 7;

  std::vector<Eigen::Vector2d> points1(kNumPoints);
  std::vector<Eigen::Vector2d> points2(kNumPoints);
  for (size_t i = 0; i < kNumPoints; ++i) {
    points1[i] = Eigen::Vector2d(points1_raw[2 * i], points1_raw[2 * i + 1]);
    points2[i] = Eigen::Vector2d(points2_raw[2 * i], points2_raw[2 * i + 1]);
  }

  FundamentalMatrixSevenPointEstimator estimator;
  std::vector<Eigen::Matrix3d> models;
  estimator.Estimate(points1, points2, &models);

  ASSERT_EQ(models.size(), 1);
  const Eigen::Matrix3d F = models[0] / models[0](2, 2);

  // Reference values obtained from Matlab.
  EXPECT_NEAR(F(0, 0), 4.81441976, 1e-6);
  EXPECT_NEAR(F(0, 1), -8.16978909, 1e-6);
  EXPECT_NEAR(F(0, 2), 6.73133404, 1e-6);
  EXPECT_NEAR(F(1, 0), 5.16247992, 1e-6);
  EXPECT_NEAR(F(1, 1), 0.19325606, 1e-6);
  EXPECT_NEAR(F(1, 2), -2.87239381, 1e-6);
  EXPECT_NEAR(F(2, 0), -9.92570126, 1e-6);
  EXPECT_NEAR(F(2, 1), 3.64159554, 1e-6);
  EXPECT_NEAR(F(2, 2), 1., 1e-6);
}

TEST(FundamentalSevenPointEstimator, Nominal) {
  const size_t kNumPoints = 7;
  for (size_t k = 0; k < 100; ++k) {
    const Eigen::Matrix3d K = RandomCalibrationMatrix();
    const Rigid3d cam2_from_cam1(RandomEigenQuaterniond(),
                                 RandomEigenVectord<3>());
    Eigen::Matrix3d expected_F = FundamentalFromEssentialMatrix(
        K, EssentialMatrixFromPose(cam2_from_cam1), K);
    std::vector<Eigen::Vector2d> points1;
    std::vector<Eigen::Vector2d> points2;
    RandomEpipolarCorrespondences(
        cam2_from_cam1, K, kNumPoints, points1, points2);

    FundamentalMatrixSevenPointEstimator estimator;
    std::vector<Eigen::Matrix3d> models;
    estimator.Estimate(points1, points2, &models);

    ExpectAtLeastOneValidModel(estimator, points1, points2, expected_F, models);
  }
}

TEST(FundamentalSevenPointEstimator, RectifiedLowerDegreeConstraint) {
  // A valid non-planar scene viewed by a rectified stereo pair. Its seven
  // epipolar equations have rank seven, but the determinant's cubic term
  // vanishes for the null-space basis selected by the QR decomposition.
  const std::vector<Eigen::Vector3d> points3D = {{1, 0, 7},
                                                 {-1, -3, 2},
                                                 {-2, -4, 4},
                                                 {3, -4, 6},
                                                 {3, 0, 9},
                                                 {-4, 3, 3},
                                                 {0, 0, 9}};
  const Rigid3d cam2_from_cam1(Eigen::Quaterniond::Identity(),
                               Eigen::Vector3d(-1, 0, 0));
  std::vector<Eigen::Vector2d> points1;
  std::vector<Eigen::Vector2d> points2;
  for (const auto& point : points3D) {
    points1.push_back(point.hnormalized());
    points2.push_back((cam2_from_cam1 * point).hnormalized());
  }

  FundamentalMatrixSevenPointEstimator estimator;
  std::vector<Eigen::Matrix3d> models;
  estimator.Estimate(points1, points2, &models);
  ASSERT_FALSE(models.empty());
  EXPECT_LE(models.size(), 3);
  const Eigen::Matrix3d expected_F =
      EssentialMatrixFromPose(cam2_from_cam1).normalized();
  bool recovered_expected = false;
  for (const auto& model : models) {
    ASSERT_TRUE(model.allFinite());
    EXPECT_NEAR(model.determinant(), 0, 1e-12);
    for (size_t i = 0; i < points1.size(); ++i) {
      EXPECT_NEAR(
          points2[i].homogeneous().dot(model * points1[i].homogeneous()),
          0,
          1e-12);
    }
    if (std::min((model - expected_F).norm(), (model + expected_F).norm()) <
        1e-8) {
      recovered_expected = true;
      const std::vector<Eigen::Vector3d> held_out_points = {
          {-1, 1, 3}, {2, 4, 7}, {3, -1, 10}};
      for (const auto& point : held_out_points) {
        EXPECT_LT(ComputeSquaredSampsonError(
                      point.hnormalized().homogeneous(),
                      (cam2_from_cam1 * point).hnormalized().homogeneous(),
                      model),
                  1e-14);
      }
    }
  }
  EXPECT_TRUE(recovered_expected);
}

TEST(FundamentalSevenPointEstimator, DegenerateCorrespondences) {
  const std::vector<Eigen::Vector2d> points(7, Eigen::Vector2d::Zero());
  FundamentalMatrixSevenPointEstimator estimator;
  std::vector<Eigen::Matrix3d> models;
  estimator.Estimate(points, points, &models);
  EXPECT_TRUE(models.empty());
}

TEST(FundamentalMatrixEightPointEstimator, Reference) {
  const double points1_raw[] = {1.839035,
                                1.924743,
                                0.543582,
                                0.375221,
                                0.473240,
                                0.142522,
                                0.964910,
                                0.598376,
                                0.102388,
                                0.140092,
                                15.994343,
                                9.622164,
                                0.285901,
                                0.430055,
                                0.091150,
                                0.254594};

  const double points2_raw[] = {
      1.002114,
      1.129644,
      1.521742,
      1.846002,
      1.084332,
      0.275134,
      0.293328,
      0.588992,
      0.839509,
      0.087290,
      1.779735,
      1.116857,
      0.878616,
      0.602447,
      0.642616,
      1.028681,
  };

  const size_t kNumPoints = 8;
  std::vector<Eigen::Vector2d> points1(kNumPoints);
  std::vector<Eigen::Vector2d> points2(kNumPoints);
  for (size_t i = 0; i < kNumPoints; ++i) {
    points1[i] = Eigen::Vector2d(points1_raw[2 * i], points1_raw[2 * i + 1]);
    points2[i] = Eigen::Vector2d(points2_raw[2 * i], points2_raw[2 * i + 1]);
  }

  FundamentalMatrixEightPointEstimator estimator;
  std::vector<Eigen::Matrix3d> models;
  estimator.Estimate(points1, points2, &models);

  ASSERT_EQ(models.size(), 1);
  const auto& F = models[0] / models[0](2, 2);

  // Reference values obtained from Matlab.
  EXPECT_NEAR(F(0, 0), -9.85701, 1e-5);
  EXPECT_NEAR(F(0, 1), 18.97038, 1e-5);
  EXPECT_NEAR(F(0, 2), -1.55224, 1e-5);
  EXPECT_NEAR(F(1, 0), -3.24832, 1e-5);
  EXPECT_NEAR(F(1, 1), 2.04346, 1e-5);
  EXPECT_NEAR(F(1, 2), 0.977619, 1e-5);
  EXPECT_NEAR(F(2, 0), 11.22355, 1e-5);
  EXPECT_NEAR(F(2, 1), -19.43171, 1e-5);
  EXPECT_NEAR(F(2, 2), 1, 1e-5);
}

class FundamentalMatrixEightPointEstimatorTests
    : public ::testing::TestWithParam<size_t> {};

TEST_P(FundamentalMatrixEightPointEstimatorTests, Nominal) {
  const size_t kNumPoints = GetParam();
  for (size_t k = 0; k < 100; ++k) {
    const Eigen::Matrix3d K = RandomCalibrationMatrix();
    const Rigid3d cam2_from_cam1(RandomEigenQuaterniond(),
                                 RandomEigenVectord<3>());
    Eigen::Matrix3d expected_F = FundamentalFromEssentialMatrix(
        K, EssentialMatrixFromPose(cam2_from_cam1), K);
    std::vector<Eigen::Vector2d> points1;
    std::vector<Eigen::Vector2d> points2;
    RandomEpipolarCorrespondences(
        cam2_from_cam1, K, kNumPoints, points1, points2);

    FundamentalMatrixEightPointEstimator estimator;
    std::vector<Eigen::Matrix3d> models;
    estimator.Estimate(points1, points2, &models);

    ExpectAtLeastOneValidModel(estimator, points1, points2, expected_F, models);
  }
}

TEST_P(FundamentalMatrixEightPointEstimatorTests, NumericalStability) {
  const size_t kNumPoints = GetParam();
  constexpr double kCoordinateScale = 1e3;
  for (size_t k = 0; k < 100; ++k) {
    Eigen::Matrix3d K = RandomCalibrationMatrix();
    K(0, 0) *= kCoordinateScale;
    K(1, 1) *= kCoordinateScale;
    K(0, 2) *= kCoordinateScale;
    K(1, 2) *= kCoordinateScale;
    const Rigid3d cam2_from_cam1(RandomEigenQuaterniond(),
                                 RandomEigenVectord<3>());
    Eigen::Matrix3d expected_F = FundamentalFromEssentialMatrix(
        K, EssentialMatrixFromPose(cam2_from_cam1), K);
    std::vector<Eigen::Vector2d> points1;
    std::vector<Eigen::Vector2d> points2;
    RandomEpipolarCorrespondences(
        cam2_from_cam1, K, kNumPoints, points1, points2);

    FundamentalMatrixEightPointEstimator estimator;
    std::vector<Eigen::Matrix3d> models;
    estimator.Estimate(points1, points2, &models);

    ExpectAtLeastOneValidModel(
        estimator, points1, points2, expected_F, models, 1e-4, 1e-4);
  }
}

TEST_P(FundamentalMatrixEightPointEstimatorTests, NoiseStability) {
  const size_t kNumPoints = GetParam();
  constexpr double kNoise = 1e-4;
  for (size_t k = 0; k < 100; ++k) {
    const Eigen::Matrix3d K = RandomCalibrationMatrix();
    const Rigid3d cam2_from_cam1(RandomEigenQuaterniond(),
                                 RandomEigenVectord<3>());
    Eigen::Matrix3d expected_F = FundamentalFromEssentialMatrix(
        K, EssentialMatrixFromPose(cam2_from_cam1), K);
    std::vector<Eigen::Vector2d> points1;
    std::vector<Eigen::Vector2d> points2;
    RandomEpipolarCorrespondences(
        cam2_from_cam1, K, kNumPoints, points1, points2);
    for (size_t i = 0; i < kNumPoints; ++i) {
      points2[i] += RandomEigenVectord<2>() * kNoise;
    }

    FundamentalMatrixEightPointEstimator estimator;
    std::vector<Eigen::Matrix3d> models;
    estimator.Estimate(points1, points2, &models);

    ExpectAtLeastOneValidModel(
        estimator, points1, points2, expected_F, models, 1e-3, 1e-2);
  }
}

INSTANTIATE_TEST_SUITE_P(FundamentalMatrixEightPointEstimator,
                         FundamentalMatrixEightPointEstimatorTests,
                         ::testing::Values(8, 64, 1024));

// Adds isotropic Gaussian pixel noise to both point sets.
void AddNoise(double stddev,
              std::vector<Eigen::Vector2d>& points1,
              std::vector<Eigen::Vector2d>& points2) {
  for (size_t i = 0; i < points1.size(); ++i) {
    points1[i] += Eigen::Vector2d(RandomGaussian<double>(0, stddev),
                                  RandomGaussian<double>(0, stddev));
    points2[i] += Eigen::Vector2d(RandomGaussian<double>(0, stddev),
                                  RandomGaussian<double>(0, stddev));
  }
}

double MeanSquaredSampsonError(const std::vector<Eigen::Vector2d>& points1,
                               const std::vector<Eigen::Vector2d>& points2,
                               const Eigen::Matrix3d& F) {
  std::vector<double> residuals;
  ComputeSquaredSampsonError(points1, points2, F, &residuals);
  return std::accumulate(residuals.begin(), residuals.end(), 0.0) /
         residuals.size();
}

// The exact model is a fixed point on noise-free correspondences: the Sampson
// error is already zero there, so the refinement must not move away from it.
TEST(RefineFundamentalMatrixSampson, IsFixedPointAtOptimum) {
  constexpr size_t kNumPoints = 64;
  for (size_t k = 0; k < 20; ++k) {
    const Eigen::Matrix3d K = RandomCalibrationMatrix();
    const Rigid3d cam2_from_cam1(RandomEigenQuaterniond(),
                                 RandomEigenVectord<3>());
    std::vector<Eigen::Vector2d> points1;
    std::vector<Eigen::Vector2d> points2;
    RandomEpipolarCorrespondences(
        cam2_from_cam1, K, kNumPoints, points1, points2);

    Eigen::Matrix3d F = FundamentalFromEssentialMatrix(
        K, EssentialMatrixFromPose(cam2_from_cam1), K);
    ASSERT_TRUE(RefineFundamentalMatrixSampson(points1, points2, &F));
    EXPECT_LT(MeanSquaredSampsonError(points1, points2, F), 1e-15);
  }
}

// The refined model stays rank 2 by construction, unlike an eight-point fit,
// which has to truncate its smallest singular value.
TEST(RefineFundamentalMatrixSampson, PreservesRankTwo) {
  constexpr size_t kNumPoints = 100;
  const Eigen::Matrix3d K = RandomCalibrationMatrix();
  const Rigid3d cam2_from_cam1(RandomEigenQuaterniond(),
                               RandomEigenVectord<3>());
  std::vector<Eigen::Vector2d> points1;
  std::vector<Eigen::Vector2d> points2;
  RandomEpipolarCorrespondences(
      cam2_from_cam1, K, kNumPoints, points1, points2);
  AddNoise(0.5, points1, points2);

  Eigen::Matrix3d F = FundamentalFromEssentialMatrix(
      K, EssentialMatrixFromPose(cam2_from_cam1), K);
  ASSERT_TRUE(RefineFundamentalMatrixSampson(points1, points2, &F));

  const Eigen::Vector3d singular_values =
      Eigen::JacobiSVD<Eigen::Matrix3d>(F).singularValues();
  EXPECT_LT(singular_values(2), 1e-12 * singular_values(0));
}

// Models that cannot be factorized leave the input untouched, so local
// optimization falls back to the model RANSAC already had.
TEST(RefineFundamentalMatrixSampson, RejectsDegenerateModels) {
  constexpr size_t kNumPoints = 32;
  const Eigen::Matrix3d K = RandomCalibrationMatrix();
  const Rigid3d cam2_from_cam1(RandomEigenQuaterniond(),
                               RandomEigenVectord<3>());
  std::vector<Eigen::Vector2d> points1;
  std::vector<Eigen::Vector2d> points2;
  RandomEpipolarCorrespondences(
      cam2_from_cam1, K, kNumPoints, points1, points2);

  Eigen::Matrix3d zero_F = Eigen::Matrix3d::Zero();
  EXPECT_FALSE(RefineFundamentalMatrixSampson(points1, points2, &zero_F));
  EXPECT_EQ(zero_F, Eigen::Matrix3d::Zero());

  // Rank 1: only one non-zero singular value, so the ratio is undefined.
  Eigen::Matrix3d rank1_F =
      Eigen::Vector3d(1, 2, 3) * Eigen::RowVector3d(4, 5, 6);
  const Eigen::Matrix3d expected_rank1_F = rank1_F;
  EXPECT_FALSE(RefineFundamentalMatrixSampson(points1, points2, &rank1_F));
  EXPECT_EQ(rank1_F, expected_rank1_F);
}

}  // namespace
}  // namespace colmap
