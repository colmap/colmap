// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/estimators/cost_functions/quaternion_utils.h"
#include "colmap/estimators/cost_functions/utils.h"
#include "colmap/geometry/pose.h"

#include <Eigen/Core>
#include <ceres/ceres.h>

namespace colmap {

// Builds the essential matrix E = [t]_x R from a relative pose given in the
// Rigid3d parameter layout [qx, qy, qz, qw, tx, ty, tz]. Templated on the
// scalar so it works under Ceres autodiff.
template <typename T>
Eigen::Matrix<T, 3, 3> EssentialMatrixFromPoseParams(
    const T* const cam2_from_cam1) {
  const Eigen::Matrix<T, 3, 3> R =
      EigenQuaternionMap<T>(cam2_from_cam1).toRotationMatrix();
  // Matrix representation of the cross product t x R.
  Eigen::Matrix<T, 3, 3> t_x;
  t_x << T(0), -cam2_from_cam1[6], cam2_from_cam1[5], cam2_from_cam1[6], T(0),
      -cam2_from_cam1[4], -cam2_from_cam1[5], cam2_from_cam1[4], T(0);
  return t_x * R;
}

// Signed Sampson error under an essential/fundamental matrix. point1/point2 are
// points on the image plane, taken as 2D because the error is not invariant to
// the scale of the homogeneous representative, so only (x, y, 1) is correct
// here. For rays use TangentSampsonError. Returns 0 when the denominator
// vanishes. Accepts plain-scalar points when T is a Jet.
template <typename T, typename Derived1, typename Derived2>
T SampsonError(const Eigen::Matrix<T, 3, 3>& E,
               const Eigen::MatrixBase<Derived1>& point1,
               const Eigen::MatrixBase<Derived2>& point2) {
  const Eigen::Matrix<typename Derived2::Scalar, 3, 1> point2_homogeneous =
      point2.homogeneous();
  const Eigen::Matrix<T, 3, 1> epipolar_line1 = E * point1.homogeneous();
  const T num = point2_homogeneous.dot(epipolar_line1);
  const Eigen::Matrix<T, 4, 1> denom(point2_homogeneous.dot(E.col(0)),
                                     point2_homogeneous.dot(E.col(1)),
                                     epipolar_line1.x(),
                                     epipolar_line1.y());
  const T denom_norm = denom.norm();
  if (denom_norm == static_cast<T>(0)) {
    return static_cast<T>(0);
  }
  return num / denom_norm;
}

// Signed tangent Sampson error of one correspondence under E, in pixels, using
// the unprojection Jacobians J_ray1 = d(ray1)/d(pixel1) and J_ray2. Returns 0
// when the denominator vanishes. See ComputeSquaredTangentSampsonError. Accepts
// plain-scalar rays and Jacobians when T is a Jet.
template <typename T,
          typename Ray1Derived,
          typename Jac1Derived,
          typename Ray2Derived,
          typename Jac2Derived>
T TangentSampsonError(const Eigen::Matrix<T, 3, 3>& E,
                      const Eigen::MatrixBase<Ray1Derived>& cam_ray1,
                      const Eigen::MatrixBase<Jac1Derived>& J_ray1,
                      const Eigen::MatrixBase<Ray2Derived>& cam_ray2,
                      const Eigen::MatrixBase<Jac2Derived>& J_ray2) {
  EIGEN_STATIC_ASSERT_MATRIX_SPECIFIC_SIZE(Jac1Derived, 3, 2);
  EIGEN_STATIC_ASSERT_MATRIX_SPECIFIC_SIZE(Jac2Derived, 3, 2);
  const Eigen::Matrix<T, 3, 1> Eray1 = E * cam_ray1;
  const Eigen::Matrix<T, 3, 1> Etray2 = E.transpose() * cam_ray2;
  const T num = cam_ray2.dot(Eray1);
  Eigen::Matrix<T, 4, 1> denom;
  denom << J_ray1.transpose() * Etray2, J_ray2.transpose() * Eray1;
  const T denom_norm = denom.norm();
  if (denom_norm == static_cast<T>(0)) {
    return static_cast<T>(0);
  }
  return num / denom_norm;
}

// Ambient 7-vector of a relative pose in the Rigid3d parameter layout
// [qx, qy, qz, qw, tx, ty, tz], with the translation on the unit sphere. This
// is the ambient space of the 5-DoF relative pose manifold (rotation on SO(3),
// translation on S^2) that the Sampson refinement drivers optimize over; the
// translation scale is unobservable there.
using RelPoseParams = Eigen::Matrix<double, 7, 1>;

// Pack a relative pose into its ambient 7-vector, projecting onto the manifold:
// the quaternion is normalized to a unit rotation and the translation is
// normalized onto the unit sphere. The input translation scale is intentionally
// discarded, since the essential matrix only constrains the baseline direction.
inline RelPoseParams RelPoseParamsFromRigid3d(const Rigid3d& cam2_from_cam1) {
  RelPoseParams params;
  params.head<4>() = cam2_from_cam1.rotation().normalized().coeffs();
  params.tail<3>() = cam2_from_cam1.translation().normalized();
  return params;
}

// Unpack a relative pose from its ambient 7-vector, normalizing the quaternion
// to a unit rotation. The translation is taken as-is and is expected to
// already be unit length, as maintained by the manifold-constrained solvers
// that produce these vectors.
inline Rigid3d Rigid3dFromRelPoseParams(const double* params) {
  const Eigen::Quaterniond rotation =
      Eigen::Map<const Eigen::Quaterniond>(params).normalized();
  const Eigen::Vector3d translation =
      Eigen::Map<const Eigen::Vector3d>(params + 4);
  return Rigid3d(rotation, translation);
}

// Refines a relative pose by the Sampson error of image-plane point
// correspondences. See SampsonError. The pose is [qx, qy, qz, qw, tx, ty, tz]
// with the translation on the unit sphere, so it needs a SphereManifold on
// tvec. For calibrated rays with unprojection Jacobians use the
// TangentSampsonErrorCostFunctor, which is pixel-accurate for any central
// model.
class SampsonErrorCostFunctor
    : public AutoDiffCostFunctor<SampsonErrorCostFunctor, 1, 7> {
 public:
  SampsonErrorCostFunctor(const Eigen::Vector2d& point1,
                          const Eigen::Vector2d& point2)
      : point1_(point1), point2_(point2) {}

  template <typename T>
  bool operator()(const T* const cam2_from_cam1, T* residuals) const {
    const Eigen::Matrix<T, 3, 3> E =
        EssentialMatrixFromPoseParams(cam2_from_cam1);
    residuals[0] = SampsonError<T>(E, point1_, point2_);
    return true;
  }

 private:
  const Eigen::Vector2d point1_;
  const Eigen::Vector2d point2_;
};

// Refines a relative pose by the pixel-unit tangent Sampson error of calibrated
// ray correspondences with unprojection Jacobians. See TangentSampsonError.
// Pose layout matches SampsonErrorCostFunctor. Pixel-accurate for any central
// model.
class TangentSampsonErrorCostFunctor
    : public AutoDiffCostFunctor<TangentSampsonErrorCostFunctor, 1, 7> {
 public:
  TangentSampsonErrorCostFunctor(const CamRayWithJac& cam_ray1_with_jac,
                                 const CamRayWithJac& cam_ray2_with_jac)
      : cam_ray1_with_jac_(cam_ray1_with_jac),
        cam_ray2_with_jac_(cam_ray2_with_jac) {}

  template <typename T>
  bool operator()(const T* const cam2_from_cam1, T* residuals) const {
    const Eigen::Matrix<T, 3, 3> E =
        EssentialMatrixFromPoseParams(cam2_from_cam1);
    residuals[0] = TangentSampsonError<T>(E,
                                          cam_ray1_with_jac_.ray,
                                          cam_ray1_with_jac_.jacobian,
                                          cam_ray2_with_jac_.ray,
                                          cam_ray2_with_jac_.jacobian);
    return true;
  }

 private:
  const CamRayWithJac cam_ray1_with_jac_;
  const CamRayWithJac cam_ray2_with_jac_;
};

}  // namespace colmap
