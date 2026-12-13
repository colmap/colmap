// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/geometry/pose.h"

#include "colmap/math/math.h"
#include "colmap/math/random.h"
#include "colmap/math/random_eigen.h"
#include "colmap/util/eigen_alignment.h"
#include "colmap/util/eigen_matchers.h"

#include <Eigen/Core>
#include <gtest/gtest.h>

namespace colmap {
namespace {

TEST(ComputeClosestRotationMatrix, Nominal) {
  const Eigen::Matrix3d A = Eigen::Matrix3d::Identity();
  EXPECT_THAT(ComputeClosestRotationMatrix(A), EigenMatrixNear(A, 1e-6));
  EXPECT_THAT(ComputeClosestRotationMatrix(2 * A), EigenMatrixNear(A, 1e-6));
}

TEST(ComputeClosestRotationMatrix, Reflection) {
  const Eigen::Matrix3d identity = Eigen::Matrix3d::Identity();
  for (const Eigen::Vector3d& diagonal : {Eigen::Vector3d(-1, 2, 3),
                                          Eigen::Vector3d(3, -1, 2),
                                          Eigen::Vector3d(3, 2, -1)}) {
    const Eigen::Matrix3d A = diagonal.asDiagonal();
    const Eigen::Matrix3d R = ComputeClosestRotationMatrix(A);
    EXPECT_THAT(R, EigenMatrixNear(identity, 1e-12));
    EXPECT_NEAR((A - R).squaredNorm(), 9.0, 1e-12);
  }
}

TEST(ComputeClosestRotationMatrix, RotatedReflection) {
  const Eigen::Matrix3d R1 = EulerAnglesToRotationMatrix(0.2, -0.3, 0.4);
  const Eigen::Matrix3d R2 = EulerAnglesToRotationMatrix(-0.6, 0.4, 0.8);
  const Eigen::Matrix3d expected_R = R1 * R2.transpose();
  for (const Eigen::Vector3d& diagonal : {Eigen::Vector3d(-1, 2, 3),
                                          Eigen::Vector3d(3, -1, 2),
                                          Eigen::Vector3d(3, 2, -1)}) {
    for (const double scale : {0.25, 1.0, 4.0}) {
      const Eigen::Matrix3d A =
          scale * R1 * diagonal.asDiagonal() * R2.transpose();
      EXPECT_THAT(ComputeClosestRotationMatrix(A),
                  EigenMatrixNear(expected_R, 1e-12));
    }
  }
}

TEST(ComputeClosestRotationMatrix, OrthogonalReflection) {
  const Eigen::Matrix3d identity = Eigen::Matrix3d::Identity();
  for (const Eigen::Vector3d& diagonal : {Eigen::Vector3d(-1, 1, 1),
                                          Eigen::Vector3d(1, -1, 1),
                                          Eigen::Vector3d(1, 1, -1),
                                          Eigen::Vector3d(-1, -1, -1)}) {
    const Eigen::Matrix3d A = diagonal.asDiagonal();
    const Eigen::Matrix3d R = ComputeClosestRotationMatrix(A);
    EXPECT_THAT(R.transpose() * R, EigenMatrixNear(identity, 1e-12));
    EXPECT_NEAR(R.determinant(), 1.0, 1e-12);
    EXPECT_NEAR((A - R).squaredNorm(), 4.0, 1e-12);
  }
}

TEST(ComputeClosestRotationMatrix, PositiveDeterminant) {
  const Eigen::Matrix3d R1 = EulerAnglesToRotationMatrix(0.2, -0.3, 0.4);
  const Eigen::Matrix3d R2 = EulerAnglesToRotationMatrix(-0.6, 0.4, 0.8);
  const Eigen::Matrix3d expected_R = R1 * R2.transpose();
  for (const double scale : {0.25, 1.0, 4.0}) {
    const Eigen::Matrix3d A =
        scale * R1 * Eigen::Vector3d(3, 2, 1).asDiagonal() * R2.transpose();
    EXPECT_THAT(ComputeClosestRotationMatrix(A),
                EigenMatrixNear(expected_R, 1e-12));
  }
}

TEST(DecomposeProjectionMatrix, Nominal) {
  for (int i = 1; i < 100; ++i) {
    Eigen::Matrix3d ref_K = i * Eigen::Matrix3d::Identity();
    ref_K(0, 2) = i;
    ref_K(1, 2) = 2 * i;
    const Rigid3d cam_from_world(RandomEigenQuaterniond(),
                                 RandomEigenVectord<3>());
    const Eigen::Matrix3x4d P = ref_K * cam_from_world.ToMatrix();
    Eigen::Matrix3d K;
    Eigen::Matrix3d R;
    Eigen::Vector3d T;
    DecomposeProjectionMatrix(P, &K, &R, &T);
    EXPECT_THAT(ref_K, EigenMatrixNear(K, 1e-6));
    EXPECT_THAT(cam_from_world.rotation().toRotationMatrix(),
                EigenMatrixNear(R, 1e-6));
    EXPECT_THAT(cam_from_world.translation(), EigenMatrixNear(T, 1e-6));
  }
}

TEST(DecomposeProjectionMatrix, NegativeScale) {
  Eigen::Matrix3d ref_K;
  ref_K << 700, 20, 320, 0, 900, 240, 0, 0, 1;
  const Rigid3d cam_from_world(
      Eigen::Quaterniond(EulerAnglesToRotationMatrix(0.2, -0.3, 0.4)),
      Eigen::Vector3d(1, 2, 3));
  const Eigen::Vector3d expected_T = cam_from_world.translation();
  for (const double scale : {-1.0, -2.0}) {
    const Eigen::Matrix3x4d P = scale * ref_K * cam_from_world.ToMatrix();
    const Eigen::Matrix3d expected_K = -scale * ref_K;
    Eigen::Matrix3d K;
    Eigen::Matrix3d R;
    Eigen::Vector3d T;
    ASSERT_TRUE(DecomposeProjectionMatrix(P, &K, &R, &T));
    EXPECT_THAT(K, EigenMatrixNear(expected_K, 1e-9));
    EXPECT_THAT(
        R,
        EigenMatrixNear(cam_from_world.rotation().toRotationMatrix(), 1e-12));
    EXPECT_THAT(T, EigenMatrixNear(expected_T, 1e-12));
  }
}

TEST(RotationMatrixToAngleAxis, Roundtrip) {
  const Eigen::Matrix3d R = RandomEigenQuaterniond().toRotationMatrix();
  EXPECT_THAT(AngleAxisToRotationMatrix(RotationMatrixToAngleAxis(R)),
              EigenMatrixNear(R, 1e-6));
}

TEST(AngleAxisToRotationMatrix, Roundtrip) {
  const Eigen::AngleAxisd aa(RandomEigenQuaterniond());
  const Eigen::Vector3d w = aa.angle() * aa.axis();
  EXPECT_THAT(RotationMatrixToAngleAxis(AngleAxisToRotationMatrix(w)),
              EigenMatrixNear(w, 1e-6));
}

TEST(EulerAngles, X) {
  const double rx = 0.3;
  const double ry = 0;
  const double rz = 0;
  double rxx, ryy, rzz;

  RotationMatrixToEulerAngles(
      EulerAnglesToRotationMatrix(rx, ry, rz), &rxx, &ryy, &rzz);

  EXPECT_NEAR(rx, rxx, 1e-6);
  EXPECT_NEAR(ry, ryy, 1e-6);
  EXPECT_NEAR(rz, rzz, 1e-6);
}

TEST(EulerAngles, Y) {
  const double rx = 0;
  const double ry = 0.3;
  const double rz = 0;
  double rxx, ryy, rzz;

  RotationMatrixToEulerAngles(
      EulerAnglesToRotationMatrix(rx, ry, rz), &rxx, &ryy, &rzz);

  EXPECT_NEAR(rx, rxx, 1e-6);
  EXPECT_NEAR(ry, ryy, 1e-6);
  EXPECT_NEAR(rz, rzz, 1e-6);
}

TEST(EulerAngles, Z) {
  const double rx = 0;
  const double ry = 0;
  const double rz = 0.3;
  double rxx, ryy, rzz;

  RotationMatrixToEulerAngles(
      EulerAnglesToRotationMatrix(rx, ry, rz), &rxx, &ryy, &rzz);

  EXPECT_NEAR(rx, rxx, 1e-6);
  EXPECT_NEAR(ry, ryy, 1e-6);
  EXPECT_NEAR(rz, rzz, 1e-6);
}

TEST(EulerAngles, XYZ) {
  const double rx = 0.1;
  const double ry = 0.2;
  const double rz = 0.3;
  double rxx, ryy, rzz;

  RotationMatrixToEulerAngles(
      EulerAnglesToRotationMatrix(rx, ry, rz), &rxx, &ryy, &rzz);

  EXPECT_NEAR(rx, rxx, 1e-6);
  EXPECT_NEAR(ry, ryy, 1e-6);
  EXPECT_NEAR(rz, rzz, 1e-6);
}

TEST(EulerAngles, GimbalLock) {
  const double yaw = 0.7;
  for (const double sign : {-1.0, 1.0}) {
    Eigen::Matrix3d R;
    R << 0, -std::sin(yaw), sign * std::cos(yaw), 0, std::cos(yaw),
        sign * std::sin(yaw), -sign, 0, 0;
    double rx, ry, rz;
    RotationMatrixToEulerAngles(R, &rx, &ry, &rz);
    EXPECT_DOUBLE_EQ(rz, 0.0);
    EXPECT_NEAR(ry, sign * DegToRad(90.0), 1e-14);
    EXPECT_THAT(EulerAnglesToRotationMatrix(rx, ry, rz),
                EigenMatrixNear(R, 1e-14));
  }
}

TEST(EulerAngles, NearGimbalLock) {
  for (const double sign : {-1.0, 1.0}) {
    for (const double offset : {1e-4, 1e-8, 1e-12}) {
      const Eigen::Matrix3d R = EulerAnglesToRotationMatrix(
          0.7, sign * (DegToRad(90.0) - offset), 0.3);
      double rx, ry, rz;
      RotationMatrixToEulerAngles(R, &rx, &ry, &rz);
      EXPECT_THAT(EulerAnglesToRotationMatrix(rx, ry, rz),
                  EigenMatrixNear(R, 1e-14));
    }
  }
}

TEST(EulerAngles, NearGimbalLockFromQuaternion) {
  for (const double sign : {-1.0, 1.0}) {
    for (const double offset : {1e-4, 1e-8, 1e-12}) {
      for (const double roll : {-2.0, 0.7, 2.0}) {
        for (const double yaw : {-1.2, 0.3, 1.9}) {
          const Eigen::Quaterniond q =
              Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
              Eigen::AngleAxisd(sign * (DegToRad(90.0) - offset),
                                Eigen::Vector3d::UnitY()) *
              Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX());
          const Eigen::Matrix3d R = q.normalized().toRotationMatrix();
          double rx, ry, rz;
          RotationMatrixToEulerAngles(R, &rx, &ry, &rz);
          EXPECT_THAT(EulerAnglesToRotationMatrix(rx, ry, rz),
                      EigenMatrixNear(R, 1e-14));
        }
      }
    }
  }
}

TEST(AverageQuaternions, Nominal) {
  std::vector<Eigen::Quaterniond> quats;
  std::vector<double> weights;

  quats = {{Eigen::Quaterniond::Identity()}};
  weights = {1.0};
  EXPECT_EQ(AverageQuaternions(quats, weights).coeffs(),
            Eigen::Quaterniond::Identity().coeffs());

  quats = {Eigen::Quaterniond::Identity()};
  weights = {2.0};
  EXPECT_EQ(AverageQuaternions(quats, weights).coeffs(),
            Eigen::Quaterniond::Identity().coeffs());

  quats = {Eigen::Quaterniond::Identity(), Eigen::Quaterniond::Identity()};
  weights = {1.0, 1.0};
  EXPECT_EQ(AverageQuaternions(quats, weights).coeffs(),
            Eigen::Quaterniond::Identity().coeffs());

  quats = {Eigen::Quaterniond::Identity(), Eigen::Quaterniond::Identity()};
  weights = {1.0, 2.0};
  EXPECT_EQ(AverageQuaternions(quats, weights).coeffs(),
            Eigen::Quaterniond::Identity().coeffs());

  quats = {Eigen::Quaterniond::Identity(), Eigen::Quaterniond(2, 0, 0, 0)};
  weights = {1.0, 2.0};
  EXPECT_EQ(AverageQuaternions(quats, weights).coeffs(),
            Eigen::Quaterniond::Identity().coeffs());

  quats = {Eigen::Quaterniond::Identity(), Eigen::Quaterniond(1, 1, 0, 0)};
  weights = {1.0, 1.0};
  EXPECT_THAT(AverageQuaternions(quats, weights).coeffs(),
              EigenMatrixNear(
                  Eigen::Quaterniond(0.92388, 0.382683, 0, 0).coeffs(), 1e-6));

  quats = {Eigen::Quaterniond::Identity(), Eigen::Quaterniond(1, 1, 0, 0)};
  weights = {1.0, 2.0};
  EXPECT_THAT(AverageQuaternions(quats, weights).coeffs(),
              EigenMatrixNear(
                  Eigen::Quaterniond(0.850651, 0.525731, 0, 0).coeffs(), 1e-6));
}

TEST(InterpolateCameraPoses, Nominal) {
  const Rigid3d cam_from_world1(RandomEigenQuaterniond(),
                                RandomEigenVectord<3>());
  const Rigid3d cam_from_world2(RandomEigenQuaterniond(),
                                RandomEigenVectord<3>());

  const Rigid3d interp_cam_from_world1 =
      InterpolateCameraPoses(cam_from_world1, cam_from_world2, 0);
  EXPECT_THAT(interp_cam_from_world1.translation(),
              EigenMatrixNear(cam_from_world1.translation()));

  const Rigid3d interp_cam_from_world2 =
      InterpolateCameraPoses(cam_from_world1, cam_from_world2, 1);
  EXPECT_THAT(interp_cam_from_world2.translation(),
              EigenMatrixNear(cam_from_world2.translation()));

  const Rigid3d interp_cam_from_world3 =
      InterpolateCameraPoses(cam_from_world1, cam_from_world2, 0.5);
  EXPECT_THAT(interp_cam_from_world3.translation(),
              EigenMatrixNear(Eigen::Vector3d((cam_from_world1.translation() +
                                               cam_from_world2.translation()) /
                                              2)));
}

TEST(CheckCheirality, Nominal) {
  const Rigid3d cam2_from_cam1(Eigen::Quaterniond::Identity(),
                               Eigen::Vector3d(1, 0, 0));

  std::vector<Eigen::Vector3d> rays1;
  std::vector<Eigen::Vector3d> rays2;
  std::vector<int> valid_indices;

  rays1.push_back(Eigen::Vector3d(0, 0, 1).normalized());
  rays2.push_back(Eigen::Vector3d(0.1, 0, 1).normalized());
  EXPECT_TRUE(CheckCheirality(cam2_from_cam1, rays1, rays2, &valid_indices));
  EXPECT_EQ(valid_indices.size(), 1);

  rays1.push_back(Eigen::Vector3d(0, 0, 1).normalized());
  rays2.push_back(Eigen::Vector3d(-0.1, 0, 1).normalized());
  EXPECT_TRUE(CheckCheirality(cam2_from_cam1, rays1, rays2, &valid_indices));
  EXPECT_EQ(valid_indices.size(), 1);

  rays2[1][0] = 0.2;
  EXPECT_TRUE(CheckCheirality(cam2_from_cam1, rays1, rays2, &valid_indices));
  EXPECT_EQ(valid_indices.size(), 2);

  rays2[0][0] = -0.2;
  rays2[1][0] = -0.2;
  EXPECT_FALSE(CheckCheirality(cam2_from_cam1, rays1, rays2, &valid_indices));
  EXPECT_EQ(valid_indices.size(), 0);
}

TEST(AverageUnitVectors, Nominal) {
  Eigen::Matrix3Xd vectors(3, 1);
  vectors.col(0) = Eigen::Vector3d::UnitX();
  Eigen::VectorXd avg = AverageUnitVectors(vectors);
  EXPECT_THAT(Eigen::Vector3d(avg),
              EigenMatrixNear(Eigen::Vector3d::UnitX().eval(), 1e-6));

  vectors.resize(3, 2);
  vectors.col(0) = Eigen::Vector3d::UnitZ();
  vectors.col(1) = Eigen::Vector3d::UnitZ();
  avg = AverageUnitVectors(vectors);
  EXPECT_THAT(Eigen::Vector3d(avg),
              EigenMatrixNear(Eigen::Vector3d::UnitZ().eval(), 1e-6));

  vectors.col(0) = Eigen::Vector3d::UnitX();
  vectors.col(1) = Eigen::Vector3d::UnitY();
  avg = AverageUnitVectors(vectors);
  EXPECT_EQ(avg.size(), 3);
  EXPECT_NEAR(avg.norm(), 1.0, 1e-6);

  Eigen::Vector2d weights(3.0, 1.0);
  avg = AverageUnitVectors(vectors, weights);
  EXPECT_GT(avg(0), avg(1));

  vectors.resize(3, 4);
  vectors.col(0) = Eigen::Vector3d(1, 0.1, 0).normalized();
  vectors.col(1) = Eigen::Vector3d(1, -0.1, 0).normalized();
  vectors.col(2) = Eigen::Vector3d(1, 0, 0.1).normalized();
  vectors.col(3) = Eigen::Vector3d(-1, 0, 0);
  avg = AverageUnitVectors(vectors);
  EXPECT_GT(avg(0), 0);

  Eigen::Matrix4Xd vectors4d(4, 2);
  vectors4d.col(0) = Eigen::Vector4d(1, 0, 0, 0);
  vectors4d.col(1) = Eigen::Vector4d(0, 1, 0, 0);
  avg = AverageUnitVectors(vectors4d);
  EXPECT_EQ(avg.size(), 4);
  EXPECT_NEAR(avg.norm(), 1.0, 1e-6);
}

TEST(AverageDirections, Nominal) {
  std::vector<Eigen::Vector3d> vectors = {Eigen::Vector3d(1, 0.1, 0),
                                          Eigen::Vector3d(1, -0.1, 0)};
  Eigen::Vector3d avg = AverageDirections(vectors);
  EXPECT_THAT(avg,
              EigenMatrixNear(Eigen::Vector3d(Eigen::Vector3d::UnitX()), 1e-6));

  std::vector<double> weights = {1.0, 1.0};
  avg = AverageDirections(vectors, weights);
  EXPECT_THAT(avg,
              EigenMatrixNear(Eigen::Vector3d(Eigen::Vector3d::UnitX()), 1e-6));
}

TEST(AverageDirections, ZeroWeights) {
  const std::vector<Eigen::Vector3d> directions = {Eigen::Vector3d::UnitX(),
                                                   -Eigen::Vector3d::UnitX(),
                                                   Eigen::Vector3d::UnitY()};
  EXPECT_THAT(AverageDirections(directions, {3, 1, 0}),
              EigenMatrixNear(Eigen::Vector3d::UnitX().eval(), 1e-12));
  EXPECT_THAT(AverageDirections(directions, {0, 0, 1}),
              EigenMatrixNear(Eigen::Vector3d::UnitY().eval(), 1e-12));
}

TEST(AverageQuaternions, ZeroWeights) {
  const Eigen::Quaterniond rotation(
      Eigen::AngleAxisd(0.7, Eigen::Vector3d::UnitY()));
  const std::vector<Eigen::Quaterniond> quaternions = {
      Eigen::Quaterniond::Identity(), rotation};
  EXPECT_NEAR(AverageQuaternions(quaternions, {0, 1}).angularDistance(rotation),
              0,
              1e-12);
}

TEST(AverageDirections, InvalidWeights) {
  const std::vector<Eigen::Vector3d> directions = {Eigen::Vector3d::UnitX()};
  EXPECT_THROW(AverageDirections(directions, {0}), std::invalid_argument);
  EXPECT_THROW(AverageDirections(directions, {-1}), std::invalid_argument);
  EXPECT_THROW(
      AverageDirections(directions, {std::numeric_limits<double>::infinity()}),
      std::invalid_argument);
  EXPECT_THROW(AverageDirections({directions[0], directions[0]}, {0, 0}),
               std::invalid_argument);
}

TEST(GravityAlignedRotation, Nominal) {
  Eigen::Vector3d gravity = Eigen::Vector3d(0.5, 0.5, 0.5).normalized();
  Eigen::Matrix3d R = GravityAlignedRotation(gravity);
  EXPECT_THAT(Eigen::Vector3d(R.col(1)), EigenMatrixNear(gravity, 1e-6));

  gravity = Eigen::Vector3d::UnitY();
  R = GravityAlignedRotation(gravity);
  EXPECT_THAT(Eigen::Vector3d(R.col(1)),
              EigenMatrixNear(Eigen::Vector3d(Eigen::Vector3d::UnitY()), 1e-6));
  EXPECT_NEAR(R.determinant(), 1.0, 1e-6);

  for (int i = 0; i < 100; ++i) {
    gravity = RandomEigenVectord<3>().normalized();
    R = GravityAlignedRotation(gravity);
    EXPECT_THAT(
        Eigen::Matrix3d(R.transpose() * R),
        EigenMatrixNear(Eigen::Matrix3d(Eigen::Matrix3d::Identity()), 1e-6));
    EXPECT_NEAR(R.determinant(), 1.0, 1e-6);
  }
}

TEST(YAxisAngleFromRotation, Roundtrip) {
  for (int i = 0; i < 100; ++i) {
    const double angle = RandomUniformReal<double>(-M_PI, M_PI);
    const Eigen::Matrix3d R = RotationFromYAxisAngle(angle);
    const double recovered_angle = YAxisAngleFromRotation(R);
    EXPECT_THAT(RotationFromYAxisAngle(recovered_angle),
                EigenMatrixNear(R, 1e-6));
  }
}

TEST(RotationFromYAxisAngle, Nominal) {
  Eigen::Matrix3d R = RotationFromYAxisAngle(0);
  EXPECT_THAT(
      R, EigenMatrixNear(Eigen::Matrix3d(Eigen::Matrix3d::Identity()), 1e-6));
  EXPECT_NEAR(YAxisAngleFromRotation(R), 0.0, 1e-6);

  R = RotationFromYAxisAngle(M_PI / 2);
  EXPECT_THAT(
      Eigen::Vector3d(R * Eigen::Vector3d::UnitX()),
      EigenMatrixNear(Eigen::Vector3d(-Eigen::Vector3d::UnitZ()), 1e-6));
}

TEST(QuaternionFromAngleAxis, Zero) {
  const Eigen::Quaterniond q = QuaternionFromAngleAxis(Eigen::Vector3d::Zero());
  EXPECT_NEAR(q.w(), 1.0, 1e-12);
  EXPECT_NEAR(q.vec().norm(), 0.0, 1e-12);
}

TEST(QuaternionFromAngleAxis, SmallAngle) {
  // Just above and below the threshold — results should be continuous.
  const Eigen::Vector3d axis = Eigen::Vector3d(1, 2, 3).normalized();
  const double theta_small = 1e-11;
  const double theta_medium = 1e-9;
  const Eigen::Quaterniond q_small =
      QuaternionFromAngleAxis(axis * theta_small);
  const Eigen::Quaterniond q_medium =
      QuaternionFromAngleAxis(axis * theta_medium);
  // Both should be near identity but preserve direction.
  EXPECT_NEAR(q_small.angularDistance(q_medium), 0.0, 1e-8);
  // Small angle should NOT snap to identity — it should preserve direction.
  const Eigen::Vector3d recovered =
      Eigen::AngleAxisd(q_small).axis().normalized();
  EXPECT_NEAR(std::abs(recovered.dot(axis)), 1.0, 1e-6);
}

TEST(QuaternionFromAngleAxis, Roundtrip) {
  for (int i = 0; i < 100; ++i) {
    const Eigen::AngleAxisd aa(RandomEigenQuaterniond());
    const Eigen::Vector3d omega = aa.angle() * aa.axis();
    const Eigen::Quaterniond q = QuaternionFromAngleAxis(omega);
    const Eigen::Matrix3d R_expected = aa.toRotationMatrix();
    const Eigen::Matrix3d R_actual = q.toRotationMatrix();
    EXPECT_THAT(R_actual, EigenMatrixNear(R_expected, 1e-10));
  }
}

TEST(LeftJacobianFromAngleAxis, IdentityAtZero) {
  const Eigen::Matrix3d Jl = LeftJacobianFromAngleAxis(Eigen::Vector3d::Zero());
  const Eigen::Matrix3d I = Eigen::Matrix3d::Identity();
  EXPECT_THAT(Jl, EigenMatrixNear(I, 1e-10));
}

TEST(LeftJacobianFromAngleAxis, SmallAngleSeries) {
  const Eigen::Vector3d axis = Eigen::Vector3d(1, -2, 3).normalized();
  for (const double theta : {1e-12, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-4}) {
    const Eigen::Vector3d omega = theta * axis;
    const Eigen::Matrix3d omega_x = CrossProductMatrix(omega);
    // J_l = integral_0^1 Exp(t [omega]_x) dt = sum [omega]_x^k / (k+1)!.
    Eigen::Matrix3d term = Eigen::Matrix3d::Identity();
    Eigen::Matrix3d expected = term;
    for (int k = 1; k <= 8; ++k) {
      term = (term * omega_x / (k + 1)).eval();
      expected += term;
    }
    EXPECT_THAT(LeftJacobianFromAngleAxis(omega),
                EigenMatrixNear(expected, 2e-16))
        << "theta=" << theta;
    EXPECT_THAT(RightJacobianFromAngleAxis(omega),
                EigenMatrixNear(expected.transpose().eval(), 2e-16))
        << "theta=" << theta;
  }
}

TEST(LeftJacobianFromAngleAxis, RelationToRight) {
  // Jr(w) = Jl(-w) for all w.
  for (int i = 0; i < 100; ++i) {
    const Eigen::AngleAxisd aa(RandomEigenQuaterniond());
    const Eigen::Vector3d omega = aa.angle() * aa.axis();
    const Eigen::Matrix3d Jr = RightJacobianFromAngleAxis(omega);
    const Eigen::Matrix3d Jl_neg = LeftJacobianFromAngleAxis(-omega);
    EXPECT_THAT(Jr, EigenMatrixNear(Jl_neg, 1e-10));
  }
}

TEST(RightJacobianFromAngleAxis, SmallAngle) {
  // Near zero, Jr ≈ I - 0.5 * [w]_x.
  const Eigen::Vector3d omega(1e-12, 2e-12, 3e-12);
  const Eigen::Matrix3d Jr = RightJacobianFromAngleAxis(omega);
  Eigen::Matrix3d expected = Eigen::Matrix3d::Identity();
  expected -= 0.5 * CrossProductMatrix(omega);
  EXPECT_THAT(Jr, EigenMatrixNear(expected, 1e-10));
}

TEST(RightJacobianFromAngleAxis, NumericDerivative) {
  // Verify Jr by numeric differentiation of Exp(w + dw) ≈ Exp(w) * Exp(Jr*dw).
  const double eps = 1e-7;
  for (int i = 0; i < 50; ++i) {
    const Eigen::AngleAxisd aa(RandomEigenQuaterniond());
    const Eigen::Vector3d omega = aa.angle() * aa.axis();
    const Eigen::Matrix3d Jr = RightJacobianFromAngleAxis(omega);
    const Eigen::Matrix3d R = AngleAxisToRotationMatrix(omega);
    // Numeric: d/dw_k Exp(w) ≈ (Exp(w + eps*e_k) - Exp(w)) / eps
    Eigen::Matrix3d Jr_numeric;
    for (int k = 0; k < 3; ++k) {
      Eigen::Vector3d dw = Eigen::Vector3d::Zero();
      dw(k) = eps;
      const Eigen::Matrix3d R_perturbed = AngleAxisToRotationMatrix(omega + dw);
      // R_perturbed ≈ R * Exp(Jr * dw), so Exp(Jr*dw) ≈ R^T * R_perturbed
      const Eigen::Matrix3d dR = R.transpose() * R_perturbed;
      const Eigen::Vector3d log_dR = RotationMatrixToAngleAxis(dR);
      Jr_numeric.col(k) = log_dR / eps;
    }
    EXPECT_THAT(Jr, EigenMatrixNear(Jr_numeric, 1e-5));
  }
}

TEST(LeftJacobianFromAngleAxis, NumericDerivative) {
  // Verify Jl by numeric differentiation of Exp(w + dw) ≈ Exp(Jl*dw) * Exp(w).
  const double eps = 1e-7;
  for (int i = 0; i < 50; ++i) {
    const Eigen::AngleAxisd aa(RandomEigenQuaterniond());
    const Eigen::Vector3d omega = aa.angle() * aa.axis();
    const Eigen::Matrix3d Jl = LeftJacobianFromAngleAxis(omega);
    const Eigen::Matrix3d R = AngleAxisToRotationMatrix(omega);
    Eigen::Matrix3d Jl_numeric;
    for (int k = 0; k < 3; ++k) {
      Eigen::Vector3d dw = Eigen::Vector3d::Zero();
      dw(k) = eps;
      const Eigen::Matrix3d R_perturbed = AngleAxisToRotationMatrix(omega + dw);
      // R_perturbed ≈ Exp(Jl * dw) * R, so Exp(Jl*dw) ≈ R_perturbed * R^T.
      const Eigen::Matrix3d dR = R_perturbed * R.transpose();
      const Eigen::Vector3d log_dR = RotationMatrixToAngleAxis(dR);
      Jl_numeric.col(k) = log_dR / eps;
    }
    EXPECT_THAT(Jl, EigenMatrixNear(Jl_numeric, 1e-5));
  }
}

}  // namespace
}  // namespace colmap
