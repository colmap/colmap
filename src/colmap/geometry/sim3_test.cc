// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/geometry/sim3.h"

#include "colmap/math/random.h"
#include "colmap/math/random_eigen.h"
#include "colmap/util/eigen_alignment.h"
#include "colmap/util/eigen_matchers.h"
#include "colmap/util/testing.h"

#include <fstream>

#include <Eigen/Core>
#include <gtest/gtest.h>

namespace colmap {
namespace {

Sim3d TestSim3d() {
  return Sim3d(RandomUniformReal<double>(0.1, 10),
               RandomEigenQuaterniond(),
               RandomEigenVectord<3>());
}

TEST(Sim3d, Default) {
  const Sim3d tform;
  EXPECT_EQ(tform.scale(), 1);
  EXPECT_EQ(tform.rotation().coeffs(), Eigen::Quaterniond::Identity().coeffs());
  EXPECT_EQ(tform.translation(), Eigen::Vector3d::Zero());
}

TEST(Sim3d, Equals) {
  Sim3d tform;
  Sim3d other = tform;
  EXPECT_EQ(tform, other);
  tform.translation().x() = 1;
  EXPECT_NE(tform, other);
  other.translation().x() = 1;
  EXPECT_EQ(tform, other);
}

TEST(Sim3d, Print) {
  Sim3d tform;
  std::ostringstream stream;
  stream << tform;
  EXPECT_EQ(
      stream.str(),
      "Sim3d(scale=1, rotation_xyzw=[0, 0, 0, 1], translation=[0, 0, 0])");
}

TEST(Sim3d, Inverse) {
  const Sim3d b_from_a = TestSim3d();
  const Sim3d a_from_b = Inverse(b_from_a);
  for (int i = 0; i < 100; ++i) {
    const Eigen::Vector3d x_in_a = RandomEigenVectord<3>();
    const Eigen::Vector3d x_in_b = b_from_a * x_in_a;
    EXPECT_THAT(a_from_b * x_in_b, EigenMatrixNear(x_in_a, 1e-6));
  }
}

TEST(Sim3d, ToMatrix) {
  const Sim3d b_from_a = TestSim3d();
  const Eigen::Matrix3x4d b_from_a_mat = b_from_a.ToMatrix();
  for (int i = 0; i < 100; ++i) {
    const Eigen::Vector3d x_in_a = RandomEigenVectord<3>();
    EXPECT_LT((b_from_a * x_in_a - b_from_a_mat * x_in_a.homogeneous()).norm(),
              1e-6);
  }
}

TEST(Sim3d, FromMatrix) {
  const Sim3d b1_from_a = TestSim3d();
  const Sim3d b2_from_a = Sim3d::FromMatrix(b1_from_a.ToMatrix());
  for (int i = 0; i < 100; ++i) {
    const Eigen::Vector3d x_in_a = RandomEigenVectord<3>();
    EXPECT_THAT(b1_from_a * x_in_a, EigenMatrixNear(b2_from_a * x_in_a, 1e-6));
  }
}

TEST(Sim3d, ApplyScaleOnly) {
  const Sim3d b_from_a(
      2, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero());
  EXPECT_LT(
      (b_from_a * Eigen::Vector3d(1, 2, 3) - Eigen::Vector3d(2, 4, 6)).norm(),
      1e-6);
}

TEST(Sim3d, ApplyTranslationOnly) {
  const Sim3d b_from_a(
      1, Eigen::Quaterniond::Identity(), Eigen::Vector3d(1, 2, 3));
  EXPECT_LT(
      (b_from_a * Eigen::Vector3d(1, 2, 3) - Eigen::Vector3d(2, 4, 6)).norm(),
      1e-6);
}

TEST(Sim3d, ApplyRotationOnly) {
  const Sim3d b_from_a(1,
                       Eigen::Quaterniond(Eigen::AngleAxisd(
                           EIGEN_PI / 2, Eigen::Vector3d::UnitX())),
                       Eigen::Vector3d::Zero());
  EXPECT_LT(
      (b_from_a * Eigen::Vector3d(1, 2, 3) - Eigen::Vector3d(1, -3, 2)).norm(),
      1e-6);
}

TEST(Sim3d, ApplyScaleRotationTranslation) {
  const Sim3d b_from_a(2,
                       Eigen::Quaterniond(Eigen::AngleAxisd(
                           EIGEN_PI / 2, Eigen::Vector3d::UnitX())),
                       Eigen::Vector3d(1, 2, 3));
  EXPECT_LT(
      (b_from_a * Eigen::Vector3d(1, 2, 3) - Eigen::Vector3d(3, -4, 7)).norm(),
      1e-6);
}

TEST(Rigid3d, ApplyChain) {
  const Sim3d b_from_a = TestSim3d();
  const Sim3d c_from_b = TestSim3d();
  const Sim3d d_from_c = TestSim3d();
  const Eigen::Vector3d x_in_a = RandomEigenVectord<3>();
  const Eigen::Vector3d x_in_b = b_from_a * x_in_a;
  const Eigen::Vector3d x_in_c = c_from_b * x_in_b;
  const Eigen::Vector3d x_in_d = d_from_c * x_in_c;
  EXPECT_EQ((d_from_c * (c_from_b * (b_from_a * x_in_a))), x_in_d);
}

TEST(Sim3d, Compose) {
  const Sim3d b_from_a = TestSim3d();
  const Sim3d c_from_b = TestSim3d();
  const Sim3d d_from_c = TestSim3d();
  const Sim3d d_from_a = d_from_c * c_from_b * b_from_a;
  const Eigen::Vector3d x_in_a = RandomEigenVectord<3>();
  const Eigen::Vector3d x_in_b = b_from_a * x_in_a;
  const Eigen::Vector3d x_in_c = c_from_b * x_in_b;
  const Eigen::Vector3d x_in_d = d_from_c * x_in_c;
  EXPECT_THAT(d_from_a * x_in_a, EigenMatrixNear(x_in_d, 1e-6));
}

TEST(Sim3d, ToFromFile) {
  const auto path = CreateTestDir() / "file.txt";
  const Sim3d written = TestSim3d();
  written.ToFile(path);
  const Sim3d read = Sim3d::FromFile(path);
  EXPECT_EQ(written.scale(), read.scale());
  EXPECT_EQ(written.rotation().coeffs(), read.rotation().coeffs());
  EXPECT_EQ(written.translation(), read.translation());
}

TEST(Sim3d, FromLegacyMatrixFile) {
  const auto dir = CreateTestDir();
  const auto compact_path = dir / "compact.txt";
  const auto matrix_path = dir / "matrix.txt";
  std::ofstream(compact_path) << "2 0.5 0.5 0.5 0.5 1 -2 3\n";
  const Sim3d compact = Sim3d::FromFile(compact_path);

  for (const char* last_row : {"", "0 0 0 1\n"}) {
    std::ofstream(matrix_path) << "0 0 2 1\n2 0 0 -2\n0 2 0 3\n" << last_row;
    const Sim3d matrix = Sim3d::FromFile(matrix_path);
    EXPECT_THAT(matrix.ToMatrix(), EigenMatrixNear(compact.ToMatrix(), 1e-12));
    EXPECT_THAT(matrix * Eigen::Vector3d(1, 2, 3),
                EigenMatrixNear(Eigen::Vector3d(7, 0, 7), 1e-12));
  }
}

TEST(Sim3d, FromFileRejectsInvalidFormat) {
  const auto path = CreateTestDir() / "transform.txt";
  for (const char* contents : {"1 1 0 0 0 0 0 0 2",
                               "1 1 0 0 0 0 0 0 invalid",
                               "1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 1 0"}) {
    std::ofstream(path) << contents;
    EXPECT_ANY_THROW(Sim3d::FromFile(path)) << contents;
  }
}

}  // namespace
}  // namespace colmap
