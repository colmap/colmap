// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/estimators/cost_functions/quaternion_utils.h"
#include "colmap/estimators/cost_functions/utils.h"
#include "colmap/geometry/rigid3.h"
#include "colmap/sensor/models.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <ceres/ceres.h>
#include <ceres/rotation.h>

namespace colmap {

// Periodic (azimuthal) camera models such as EQUIRECTANGULAR wrap the x image
// coordinate at the ±π seam, so a raw pixel residual can jump by ~width across
// the seam (e.g. an observation at x ≈ 0 whose 3D point reprojects to
// x ≈ width). Wrap the x-residual into [-width/2, width/2) so the
// bundle-adjustment cost stays continuous across the seam. The integer wrap
// count is locally constant, so pose and 3D-point derivatives are unaffected,
// while d(residual[0])/d(width) shifts by -wrap. No-op for non-periodic camera
// models. (Elevation has no wrap, so y is untouched.)
template <typename CameraModel, typename T>
inline void WrapEquirectangularHorizontalSeam(const T* camera_params,
                                              T* residuals,
                                              T* J_params = nullptr) {
  if constexpr (CameraModel::model_id == CameraModelId::kEquirectangular) {
    const T width = camera_params[0];
    const T wrap = ceres::floor(residuals[0] / width + T(0.5));
    residuals[0] -= width * wrap;
    if (J_params != nullptr) {
      J_params[0] -= wrap;
    }
  }
}

// Project a camera-frame point and compute its seam-aware image residual.
// Projection failures produce a zero residual.
template <typename CameraModel, typename T>
inline void ComputeImgReprojError(const T* camera_params,
                                  const Eigen::Matrix<T, 3, 1>& point3D_in_cam,
                                  const Eigen::Vector2d& point2D,
                                  T* residuals) {
  Eigen::Map<Eigen::Matrix<T, 2, 1>> residuals_vec(residuals);
  if (CameraModel::ImgFromCam(camera_params,
                              point3D_in_cam[0],
                              point3D_in_cam[1],
                              point3D_in_cam[2],
                              &residuals[0],
                              &residuals[1])) {
    residuals_vec -= point2D.cast<T>();
    WrapEquirectangularHorizontalSeam<CameraModel>(camera_params, residuals);
  } else {
    residuals_vec.setZero();
  }
}

namespace internal {

inline void ZeroResidualsAndJacobians(const ceres::CostFunction& cost_function,
                                      double* residuals,
                                      double** jacobians) {
  const int num_residuals = cost_function.num_residuals();
  std::fill_n(residuals, num_residuals, 0.0);
  if (jacobians != nullptr) {
    const std::vector<int32_t>& block_sizes =
        cost_function.parameter_block_sizes();
    for (size_t i = 0; i < block_sizes.size(); ++i) {
      if (jacobians[i] != nullptr) {
        std::fill_n(jacobians[i],
                    static_cast<size_t>(num_residuals) * block_sizes[i],
                    0.0);
      }
    }
  }
}

}  // namespace internal

// Full reprojection error cost function with analytical Jacobians.
// Requires camera model to implement ImgFromCamWithJac().
template <typename CameraModel>
class AnalyticalReprojErrorCostFunction
    : public ceres::SizedCostFunction<2, 3, 7, CameraModel::num_params> {
 public:
  explicit AnalyticalReprojErrorCostFunction(const Eigen::Vector2d& point2D)
      : point2D_(point2D) {}

  bool Evaluate(double const* const* parameters,
                double* residuals,
                double** jacobians) const override {
    const double* point3D_in_world = parameters[0];
    const double* cam_from_world = parameters[1];
    const double* camera_params = parameters[2];

    double* J_point = jacobians ? jacobians[0] : nullptr;
    double* J_pose = jacobians ? jacobians[1] : nullptr;
    double* J_params = jacobians ? jacobians[2] : nullptr;

    Eigen::Map<Eigen::Vector2d> residuals_vec(residuals);
    Eigen::Matrix<double, 3, 4, Eigen::RowMajor> J_Rp_quat_mat;
    Eigen::Matrix<double, 2, 3, Eigen::RowMajor> J_uvw_mat;

    const Eigen::Vector3d point3D_in_cam =
        QuaternionRotatePointWithJac(cam_from_world,
                                     point3D_in_world,
                                     J_pose ? J_Rp_quat_mat.data() : nullptr) +
        Eigen::Map<const Eigen::Vector3d>(cam_from_world + 4);

    if (!CameraModel::ImgFromCamWithJac(
            camera_params,
            point3D_in_cam[0],
            point3D_in_cam[1],
            point3D_in_cam[2],
            &residuals[0],
            &residuals[1],
            J_params,
            (J_point || J_pose) ? J_uvw_mat.data() : nullptr)) {
      internal::ZeroResidualsAndJacobians(*this, residuals, jacobians);
      return true;
    }

    residuals_vec -= point2D_;
    WrapEquirectangularHorizontalSeam<CameraModel>(
        camera_params, residuals, J_params);

    if (J_point) {
      Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> J_point_mat(
          J_point);
      J_point_mat =
          J_uvw_mat *
          EigenQuaternionMap<double>(cam_from_world).toRotationMatrix();
    }
    if (J_pose) {
      Eigen::Map<Eigen::Matrix<double, 2, 7, Eigen::RowMajor>> J_pose_mat(
          J_pose);
      J_pose_mat.leftCols<4>() = J_uvw_mat * J_Rp_quat_mat;
      J_pose_mat.rightCols<3>() = J_uvw_mat;
    }

    return true;
  }

 private:
  const Eigen::Vector2d point2D_;
};

// Reprojection error cost function with analytical Jacobians for a fixed camera
// pose (variable point and camera calibration). Analytical counterpart of
// ReprojErrorConstantPoseCostFunctor. Requires camera model to implement
// ImgFromCamWithJac(). As in that functor, the fixed pose is stored as a
// precomputed rotation matrix and translation; besides the faster matrix-vector
// transform, the rotation matrix is reused directly for the point Jacobian,
// avoiding a quaternion-to-matrix conversion on every evaluation.
template <typename CameraModel>
class AnalyticalReprojErrorConstantPoseCostFunction
    : public ceres::SizedCostFunction<2, 3, CameraModel::num_params> {
 public:
  AnalyticalReprojErrorConstantPoseCostFunction(const Eigen::Vector2d& point2D,
                                                const Rigid3d& cam_from_world)
      : point2D_(point2D),
        cam_from_world_rotation_(cam_from_world.rotation().toRotationMatrix()),
        cam_from_world_translation_(cam_from_world.translation()) {}

  bool Evaluate(double const* const* parameters,
                double* residuals,
                double** jacobians) const override {
    const Eigen::Map<const Eigen::Vector3d> point3D_in_world(parameters[0]);
    const double* camera_params = parameters[1];

    double* J_point = jacobians ? jacobians[0] : nullptr;
    double* J_params = jacobians ? jacobians[1] : nullptr;

    Eigen::Map<Eigen::Vector2d> residuals_vec(residuals);
    Eigen::Matrix<double, 2, 3, Eigen::RowMajor> J_uvw_mat;

    const Eigen::Vector3d point3D_in_cam =
        cam_from_world_rotation_ * point3D_in_world +
        cam_from_world_translation_;

    if (!CameraModel::ImgFromCamWithJac(camera_params,
                                        point3D_in_cam[0],
                                        point3D_in_cam[1],
                                        point3D_in_cam[2],
                                        &residuals[0],
                                        &residuals[1],
                                        J_params,
                                        J_point ? J_uvw_mat.data() : nullptr)) {
      internal::ZeroResidualsAndJacobians(*this, residuals, jacobians);
      return true;
    }

    residuals_vec -= point2D_;
    WrapEquirectangularHorizontalSeam<CameraModel>(
        camera_params, residuals, J_params);

    if (J_point) {
      Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> J_point_mat(
          J_point);
      J_point_mat = J_uvw_mat * cam_from_world_rotation_;
    }

    return true;
  }

 private:
  const Eigen::Vector2d point2D_;
  const Eigen::Matrix3d cam_from_world_rotation_;
  const Eigen::Vector3d cam_from_world_translation_;
};

// Reprojection error cost function with analytical Jacobians for a fixed 3D
// point (variable camera pose and calibration). Analytical counterpart of
// ReprojErrorConstantPoint3DCostFunctor.
template <typename CameraModel>
class AnalyticalReprojErrorConstantPoint3DCostFunction
    : public ceres::SizedCostFunction<2, 7, CameraModel::num_params> {
 public:
  AnalyticalReprojErrorConstantPoint3DCostFunction(
      const Eigen::Vector2d& point2D, const Eigen::Vector3d& point3D_in_world)
      : point2D_(point2D), point3D_in_world_(point3D_in_world) {}

  bool Evaluate(double const* const* parameters,
                double* residuals,
                double** jacobians) const override {
    const double* cam_from_world = parameters[0];
    const double* camera_params = parameters[1];

    double* J_pose = jacobians ? jacobians[0] : nullptr;
    double* J_params = jacobians ? jacobians[1] : nullptr;

    Eigen::Map<Eigen::Vector2d> residuals_vec(residuals);
    Eigen::Matrix<double, 3, 4, Eigen::RowMajor> J_Rp_quat_mat;
    Eigen::Matrix<double, 2, 3, Eigen::RowMajor> J_uvw_mat;

    const Eigen::Vector3d point3D_in_cam =
        QuaternionRotatePointWithJac(cam_from_world,
                                     point3D_in_world_.data(),
                                     J_pose ? J_Rp_quat_mat.data() : nullptr) +
        Eigen::Map<const Eigen::Vector3d>(cam_from_world + 4);

    if (!CameraModel::ImgFromCamWithJac(camera_params,
                                        point3D_in_cam[0],
                                        point3D_in_cam[1],
                                        point3D_in_cam[2],
                                        &residuals[0],
                                        &residuals[1],
                                        J_params,
                                        J_pose ? J_uvw_mat.data() : nullptr)) {
      internal::ZeroResidualsAndJacobians(*this, residuals, jacobians);
      return true;
    }

    residuals_vec -= point2D_;
    WrapEquirectangularHorizontalSeam<CameraModel>(
        camera_params, residuals, J_params);

    if (J_pose) {
      Eigen::Map<Eigen::Matrix<double, 2, 7, Eigen::RowMajor>> J_pose_mat(
          J_pose);
      J_pose_mat.leftCols<4>() = J_uvw_mat * J_Rp_quat_mat;
      J_pose_mat.rightCols<3>() = J_uvw_mat;
    }

    return true;
  }

 private:
  const Eigen::Vector2d point2D_;
  const Eigen::Vector3d point3D_in_world_;
};

// Rig bundle adjustment cost function with analytical Jacobians for variable
// 3D point, rig extrinsics (cam_from_rig), rig pose (rig_from_world), and
// camera calibration. Analytical counterpart of RigReprojErrorCostFunctor.
template <typename CameraModel>
class AnalyticalRigReprojErrorCostFunction
    : public ceres::SizedCostFunction<2, 3, 7, 7, CameraModel::num_params> {
 public:
  explicit AnalyticalRigReprojErrorCostFunction(const Eigen::Vector2d& point2D)
      : point2D_(point2D) {}

  bool Evaluate(double const* const* parameters,
                double* residuals,
                double** jacobians) const override {
    const double* point3D_in_world = parameters[0];
    const double* cam_from_rig = parameters[1];
    const double* rig_from_world = parameters[2];
    const double* camera_params = parameters[3];

    double* J_point = jacobians ? jacobians[0] : nullptr;
    double* J_cam_from_rig = jacobians ? jacobians[1] : nullptr;
    double* J_rig_from_world = jacobians ? jacobians[2] : nullptr;
    double* J_params = jacobians ? jacobians[3] : nullptr;

    Eigen::Matrix<double, 3, 4, Eigen::RowMajor> J_Rrig_p_quat_mat;
    Eigen::Matrix<double, 3, 4, Eigen::RowMajor> J_Rcam_prig_quat_mat;
    Eigen::Matrix<double, 2, 3, Eigen::RowMajor> J_uvw_mat;

    const Eigen::Vector3d point3D_in_rig =
        QuaternionRotatePointWithJac(
            rig_from_world,
            point3D_in_world,
            J_rig_from_world ? J_Rrig_p_quat_mat.data() : nullptr) +
        Eigen::Map<const Eigen::Vector3d>(rig_from_world + 4);
    const Eigen::Vector3d point3D_in_cam =
        QuaternionRotatePointWithJac(
            cam_from_rig,
            point3D_in_rig.data(),
            J_cam_from_rig ? J_Rcam_prig_quat_mat.data() : nullptr) +
        Eigen::Map<const Eigen::Vector3d>(cam_from_rig + 4);

    if (!CameraModel::ImgFromCamWithJac(
            camera_params,
            point3D_in_cam[0],
            point3D_in_cam[1],
            point3D_in_cam[2],
            &residuals[0],
            &residuals[1],
            J_params,
            (J_point || J_cam_from_rig || J_rig_from_world) ? J_uvw_mat.data()
                                                            : nullptr)) {
      internal::ZeroResidualsAndJacobians(*this, residuals, jacobians);
      return true;
    }

    Eigen::Map<Eigen::Vector2d>(residuals) -= point2D_;
    WrapEquirectangularHorizontalSeam<CameraModel>(
        camera_params, residuals, J_params);

    if (J_cam_from_rig) {
      Eigen::Map<Eigen::Matrix<double, 2, 7, Eigen::RowMajor>>
          J_cam_from_rig_mat(J_cam_from_rig);
      J_cam_from_rig_mat.leftCols<4>() = J_uvw_mat * J_Rcam_prig_quat_mat;
      J_cam_from_rig_mat.rightCols<3>() = J_uvw_mat;
    }
    if (J_point || J_rig_from_world) {
      const Eigen::Matrix<double, 2, 3, Eigen::RowMajor> J_rig =
          J_uvw_mat *
          EigenQuaternionMap<double>(cam_from_rig).toRotationMatrix();
      if (J_point) {
        Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> J_point_mat(
            J_point);
        J_point_mat =
            J_rig *
            EigenQuaternionMap<double>(rig_from_world).toRotationMatrix();
      }
      if (J_rig_from_world) {
        Eigen::Map<Eigen::Matrix<double, 2, 7, Eigen::RowMajor>>
            J_rig_from_world_mat(J_rig_from_world);
        J_rig_from_world_mat.leftCols<4>() = J_rig * J_Rrig_p_quat_mat;
        J_rig_from_world_mat.rightCols<3>() = J_rig;
      }
    }

    return true;
  }

 private:
  const Eigen::Vector2d point2D_;
};

// Rig bundle adjustment cost function with analytical Jacobians for fixed rig
// extrinsics (cam_from_rig) and variable 3D point, rig pose, and calibration.
// Analytical counterpart of RigReprojErrorConstantRigCostFunctor. Precomputes
// the fixed rig extrinsic rotation matrix to reuse in both forward projection
// and the chain rule.
template <typename CameraModel>
class AnalyticalRigReprojErrorConstantRigCostFunction
    : public ceres::SizedCostFunction<2, 3, 7, CameraModel::num_params> {
 public:
  AnalyticalRigReprojErrorConstantRigCostFunction(
      const Eigen::Vector2d& point2D, const Rigid3d& cam_from_rig)
      : point2D_(point2D),
        cam_from_rig_rotation_(cam_from_rig.rotation().toRotationMatrix()),
        cam_from_rig_translation_(cam_from_rig.translation()) {}

  bool Evaluate(double const* const* parameters,
                double* residuals,
                double** jacobians) const override {
    const double* point3D_in_world = parameters[0];
    const double* rig_from_world = parameters[1];
    const double* camera_params = parameters[2];

    double* J_point = jacobians ? jacobians[0] : nullptr;
    double* J_rig_from_world = jacobians ? jacobians[1] : nullptr;
    double* J_params = jacobians ? jacobians[2] : nullptr;

    Eigen::Matrix<double, 3, 4, Eigen::RowMajor> J_Rrig_p_quat_mat;
    Eigen::Matrix<double, 2, 3, Eigen::RowMajor> J_uvw_mat;

    const Eigen::Vector3d point3D_in_rig =
        QuaternionRotatePointWithJac(
            rig_from_world,
            point3D_in_world,
            J_rig_from_world ? J_Rrig_p_quat_mat.data() : nullptr) +
        Eigen::Map<const Eigen::Vector3d>(rig_from_world + 4);
    const Eigen::Vector3d point3D_in_cam =
        cam_from_rig_rotation_ * point3D_in_rig + cam_from_rig_translation_;

    if (!CameraModel::ImgFromCamWithJac(
            camera_params,
            point3D_in_cam[0],
            point3D_in_cam[1],
            point3D_in_cam[2],
            &residuals[0],
            &residuals[1],
            J_params,
            (J_point || J_rig_from_world) ? J_uvw_mat.data() : nullptr)) {
      internal::ZeroResidualsAndJacobians(*this, residuals, jacobians);
      return true;
    }

    Eigen::Map<Eigen::Vector2d>(residuals) -= point2D_;
    WrapEquirectangularHorizontalSeam<CameraModel>(
        camera_params, residuals, J_params);

    if (J_point || J_rig_from_world) {
      const Eigen::Matrix<double, 2, 3, Eigen::RowMajor> J_rig =
          J_uvw_mat * cam_from_rig_rotation_;
      if (J_point) {
        Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> J_point_mat(
            J_point);
        J_point_mat =
            J_rig *
            EigenQuaternionMap<double>(rig_from_world).toRotationMatrix();
      }
      if (J_rig_from_world) {
        Eigen::Map<Eigen::Matrix<double, 2, 7, Eigen::RowMajor>>
            J_rig_from_world_mat(J_rig_from_world);
        J_rig_from_world_mat.leftCols<4>() = J_rig * J_Rrig_p_quat_mat;
        J_rig_from_world_mat.rightCols<3>() = J_rig;
      }
    }

    return true;
  }

 private:
  const Eigen::Vector2d point2D_;
  const Eigen::Matrix3d cam_from_rig_rotation_;
  const Eigen::Vector3d cam_from_rig_translation_;
};

// Scaled rig bundle adjustment cost function with analytical Jacobians.
// Analytical counterpart of ScaledRigReprojErrorCostFunctor.
template <typename CameraModel>
class AnalyticalScaledRigReprojErrorCostFunction
    : public ceres::SizedCostFunction<2, 3, 7, 8, CameraModel::num_params> {
 public:
  explicit AnalyticalScaledRigReprojErrorCostFunction(
      const Eigen::Vector2d& point2D, bool use_log_scale = true)
      : point2D_(point2D), use_log_scale_(use_log_scale) {}

  bool Evaluate(double const* const* parameters,
                double* residuals,
                double** jacobians) const override {
    const double* point3D_in_world = parameters[0];
    const double* cam_from_rig = parameters[1];
    const double* rig_from_world = parameters[2];
    const double* camera_params = parameters[3];

    double* J_point = jacobians ? jacobians[0] : nullptr;
    double* J_cam_from_rig = jacobians ? jacobians[1] : nullptr;
    double* J_rig_from_world = jacobians ? jacobians[2] : nullptr;
    double* J_params = jacobians ? jacobians[3] : nullptr;

    Eigen::Matrix<double, 3, 4, Eigen::RowMajor> J_Rrig_p_quat_mat;
    Eigen::Matrix<double, 3, 4, Eigen::RowMajor> J_Rcam_prig_quat_mat;
    Eigen::Matrix<double, 2, 3, Eigen::RowMajor> J_uvw_mat;

    const double scale =
        use_log_scale_ ? std::exp(rig_from_world[7]) : rig_from_world[7];
    const Eigen::Vector3d Rrig_p = QuaternionRotatePointWithJac(
        rig_from_world,
        point3D_in_world,
        J_rig_from_world ? J_Rrig_p_quat_mat.data() : nullptr);
    const Eigen::Vector3d point3D_in_rig =
        scale * Rrig_p + Eigen::Map<const Eigen::Vector3d>(rig_from_world + 4);
    const Eigen::Vector3d point3D_in_cam =
        QuaternionRotatePointWithJac(
            cam_from_rig,
            point3D_in_rig.data(),
            J_cam_from_rig ? J_Rcam_prig_quat_mat.data() : nullptr) +
        Eigen::Map<const Eigen::Vector3d>(cam_from_rig + 4);

    if (!CameraModel::ImgFromCamWithJac(
            camera_params,
            point3D_in_cam[0],
            point3D_in_cam[1],
            point3D_in_cam[2],
            &residuals[0],
            &residuals[1],
            J_params,
            (J_point || J_cam_from_rig || J_rig_from_world) ? J_uvw_mat.data()
                                                            : nullptr)) {
      internal::ZeroResidualsAndJacobians(*this, residuals, jacobians);
      return true;
    }

    Eigen::Map<Eigen::Vector2d>(residuals) -= point2D_;
    WrapEquirectangularHorizontalSeam<CameraModel>(
        camera_params, residuals, J_params);

    if (J_cam_from_rig) {
      Eigen::Map<Eigen::Matrix<double, 2, 7, Eigen::RowMajor>>
          J_cam_from_rig_mat(J_cam_from_rig);
      J_cam_from_rig_mat.leftCols<4>() = J_uvw_mat * J_Rcam_prig_quat_mat;
      J_cam_from_rig_mat.rightCols<3>() = J_uvw_mat;
    }
    if (J_point || J_rig_from_world) {
      const Eigen::Matrix<double, 2, 3, Eigen::RowMajor> J_rig =
          J_uvw_mat *
          EigenQuaternionMap<double>(cam_from_rig).toRotationMatrix();
      const Eigen::Matrix<double, 2, 3, Eigen::RowMajor> J_rig_scaled =
          scale * J_rig;
      if (J_point) {
        Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> J_point_mat(
            J_point);
        J_point_mat =
            J_rig_scaled *
            EigenQuaternionMap<double>(rig_from_world).toRotationMatrix();
      }
      if (J_rig_from_world) {
        Eigen::Map<Eigen::Matrix<double, 2, 8, Eigen::RowMajor>>
            J_rig_from_world_mat(J_rig_from_world);
        J_rig_from_world_mat.leftCols<4>() = J_rig_scaled * J_Rrig_p_quat_mat;
        J_rig_from_world_mat.middleCols<3>(4) = J_rig;
        J_rig_from_world_mat.col(7) =
            (use_log_scale_ ? J_rig_scaled : J_rig) * Rrig_p;
      }
    }

    return true;
  }

 private:
  const Eigen::Vector2d point2D_;
  const bool use_log_scale_;
};

// Standard bundle adjustment cost function for variable
// camera pose, calibration, and point parameters.
template <typename CameraModel>
class ReprojErrorCostFunctor
    : public AutoDiffCostFunctor<ReprojErrorCostFunctor<CameraModel>,
                                 2,
                                 3,
                                 7,
                                 CameraModel::num_params> {
 public:
  using AnalyticalCostFunction = AnalyticalReprojErrorCostFunction<CameraModel>;

  explicit ReprojErrorCostFunctor(const Eigen::Vector2d& point2D)
      : point2D_(point2D) {}

  template <typename T>
  bool operator()(const T* const point3D_in_world,
                  const T* const cam_from_world,
                  const T* const camera_params,
                  T* residuals) const {
    const Eigen::Matrix<T, 3, 1> point3D_in_cam =
        EigenQuaternionMap<T>(cam_from_world) *
            EigenVector3Map<T>(point3D_in_world) +
        EigenVector3Map<T>(cam_from_world + 4);
    ComputeImgReprojError<CameraModel>(
        camera_params, point3D_in_cam, point2D_, residuals);
    return true;
  }

 private:
  const Eigen::Vector2d point2D_;
};

// Bundle adjustment cost function for variable camera calibration and point
// parameters, and fixed camera pose. Since the pose is constant, it is stored
// as a precomputed rotation matrix and translation rather than a quaternion:
// applying a fixed rotation as a matrix-vector product is faster than a
// quaternion rotation on every evaluation.
template <typename CameraModel>
class ReprojErrorConstantPoseCostFunctor
    : public AutoDiffCostFunctor<
          ReprojErrorConstantPoseCostFunctor<CameraModel>,
          2,
          3,
          CameraModel::num_params> {
 public:
  using AnalyticalCostFunction =
      AnalyticalReprojErrorConstantPoseCostFunction<CameraModel>;

  // The pose is fixed, so precompute and store the rotation as a 3x3 matrix
  // instead of a quaternion: rotating a point with a matrix is faster than
  // quaternion rotation, and the conversion is done once here rather than on
  // every evaluation. (The analytical variant reuses this matrix directly as
  // the point Jacobian, which additionally avoids a quaternion-to-matrix
  // conversion there.)
  ReprojErrorConstantPoseCostFunctor(const Eigen::Vector2d& point2D,
                                     const Rigid3d& cam_from_world)
      : point2D_(point2D),
        cam_from_world_rotation_(cam_from_world.rotation().toRotationMatrix()),
        cam_from_world_translation_(cam_from_world.translation()) {}

  template <typename T>
  bool operator()(const T* const point3D_in_world,
                  const T* const camera_params,
                  T* residuals) const {
    const Eigen::Matrix<T, 3, 1> point3D_in_cam =
        cam_from_world_rotation_.cast<T>() *
            EigenVector3Map<T>(point3D_in_world) +
        cam_from_world_translation_.cast<T>();
    ComputeImgReprojError<CameraModel>(
        camera_params, point3D_in_cam, point2D_, residuals);
    return true;
  }

 private:
  const Eigen::Vector2d point2D_;
  const Eigen::Matrix3d cam_from_world_rotation_;
  const Eigen::Vector3d cam_from_world_translation_;
};

// Bundle adjustment cost function for variable
// camera pose and calibration parameters, and fixed point.
template <typename CameraModel>
class ReprojErrorConstantPoint3DCostFunctor
    : public AutoDiffCostFunctor<
          ReprojErrorConstantPoint3DCostFunctor<CameraModel>,
          2,
          7,
          CameraModel::num_params> {
 public:
  using AnalyticalCostFunction =
      AnalyticalReprojErrorConstantPoint3DCostFunction<CameraModel>;

  ReprojErrorConstantPoint3DCostFunctor(const Eigen::Vector2d& point2D,
                                        const Eigen::Vector3d& point3D_in_world)
      : point3D_in_world_(point3D_in_world), reproj_cost_(point2D) {}

  template <typename T>
  bool operator()(const T* const cam_from_world,
                  const T* const camera_params,
                  T* residuals) const {
    const Eigen::Matrix<T, 3, 1> point3D_in_world = point3D_in_world_.cast<T>();
    return reproj_cost_(
        point3D_in_world.data(), cam_from_world, camera_params, residuals);
  }

 private:
  const Eigen::Vector3d point3D_in_world_;
  const ReprojErrorCostFunctor<CameraModel> reproj_cost_;
};

// Rig bundle adjustment cost function for variable camera pose and calibration
// and point parameters. Different from the standard bundle adjustment function,
// this cost function is suitable for camera rigs with consistent relative poses
// of the cameras within the rig. The cost function first projects points into
// the local system of the camera rig and then into the local system of the
// camera within the rig.
template <typename CameraModel>
class RigReprojErrorCostFunctor
    : public AutoDiffCostFunctor<RigReprojErrorCostFunctor<CameraModel>,
                                 2,
                                 3,
                                 7,
                                 7,
                                 CameraModel::num_params> {
 public:
  using AnalyticalCostFunction =
      AnalyticalRigReprojErrorCostFunction<CameraModel>;

  explicit RigReprojErrorCostFunctor(const Eigen::Vector2d& point2D)
      : point2D_(point2D) {}

  template <typename T>
  bool operator()(const T* const point3D_in_world,
                  const T* const cam_from_rig,
                  const T* const rig_from_world,
                  const T* const camera_params,
                  T* residuals) const {
    const Eigen::Matrix<T, 3, 1> point3D_in_cam =
        EigenQuaternionMap<T>(cam_from_rig) *
            (EigenQuaternionMap<T>(rig_from_world) *
                 EigenVector3Map<T>(point3D_in_world) +
             EigenVector3Map<T>(rig_from_world + 4)) +
        EigenVector3Map<T>(cam_from_rig + 4);
    ComputeImgReprojError<CameraModel>(
        camera_params, point3D_in_cam, point2D_, residuals);
    return true;
  }

 private:
  const Eigen::Vector2d point2D_;
};

// Rig bundle adjustment cost function for variable camera pose and camera
// calibration and point parameters but fixed rig extrinsic poses.
template <typename CameraModel>
class RigReprojErrorConstantRigCostFunctor
    : public AutoDiffCostFunctor<
          RigReprojErrorConstantRigCostFunctor<CameraModel>,
          2,
          3,
          7,
          CameraModel::num_params> {
 public:
  using AnalyticalCostFunction =
      AnalyticalRigReprojErrorConstantRigCostFunction<CameraModel>;

  RigReprojErrorConstantRigCostFunctor(const Eigen::Vector2d& point2D,
                                       const Rigid3d& cam_from_rig)
      : cam_from_rig_(cam_from_rig), reproj_cost_(point2D) {}

  template <typename T>
  bool operator()(const T* const point3D_in_world,
                  const T* const rig_from_world,
                  const T* const camera_params,
                  T* residuals) const {
    const Eigen::Matrix<T, 7, 1> cam_from_rig = cam_from_rig_.params.cast<T>();
    return reproj_cost_(point3D_in_world,
                        cam_from_rig.data(),
                        rig_from_world,
                        camera_params,
                        residuals);
  }

 private:
  const Rigid3d cam_from_rig_;
  const RigReprojErrorCostFunctor<CameraModel> reproj_cost_;
};

// Rig bundle adjustment cost function with a similarity rig_from_world
// transform, parameterized as [qx, qy, qz, qw, tx, ty, tz, s] like Sim3d,
// except that the scale s is by default stored as log(s), so that an
// unconstrained optimization keeps it positive.
template <typename CameraModel>
class ScaledRigReprojErrorCostFunctor
    : public AutoDiffCostFunctor<ScaledRigReprojErrorCostFunctor<CameraModel>,
                                 2,
                                 3,
                                 7,
                                 8,
                                 CameraModel::num_params> {
 public:
  using AnalyticalCostFunction =
      AnalyticalScaledRigReprojErrorCostFunction<CameraModel>;

  explicit ScaledRigReprojErrorCostFunctor(const Eigen::Vector2d& point2D,
                                           bool use_log_scale = true)
      : point2D_(point2D), use_log_scale_(use_log_scale) {}

  template <typename T>
  bool operator()(const T* const point3D_in_world,
                  const T* const cam_from_rig,
                  const T* const rig_from_world,
                  const T* const camera_params,
                  T* residuals) const {
    const T rig_from_world_scale =
        use_log_scale_ ? ceres::exp(rig_from_world[7]) : rig_from_world[7];
    const Eigen::Matrix<T, 3, 1> point3D_in_rig =
        rig_from_world_scale * (EigenQuaternionMap<T>(rig_from_world) *
                                EigenVector3Map<T>(point3D_in_world)) +
        EigenVector3Map<T>(rig_from_world + 4);
    const Eigen::Matrix<T, 3, 1> point3D_in_cam =
        EigenQuaternionMap<T>(cam_from_rig) * point3D_in_rig +
        EigenVector3Map<T>(cam_from_rig + 4);
    ComputeImgReprojError<CameraModel>(
        camera_params, point3D_in_cam, point2D_, residuals);
    return true;
  }

 private:
  const Eigen::Vector2d point2D_;
  const bool use_log_scale_;
};

namespace internal {

template <typename CostFunctor, typename = void>
struct HasAnalyticalCostFunction : std::false_type {};

template <typename CostFunctor>
struct HasAnalyticalCostFunction<
    CostFunctor,
    std::void_t<typename CostFunctor::AnalyticalCostFunction>>
    : std::true_type {};

// Dispatches to CostFunctor<CameraModel>::AnalyticalCostFunction when declared
// and supported by the camera model, without instantiating the analytical class
// for models that lack ImgFromCamWithJac().
template <template <typename> class CostFunctor,
          typename CameraModel,
          typename... Args>
ceres::CostFunction* CreateCameraCostFunctionImpl(Args&&... args) {
  if constexpr (HasAnalyticalCostFunction<CostFunctor<CameraModel>>::value &&
                CameraModel::has_img_from_cam_with_jac) {
    return new typename CostFunctor<CameraModel>::AnalyticalCostFunction(
        std::forward<Args>(args)...);
  } else {
    return CostFunctor<CameraModel>::Create(std::forward<Args>(args)...);
  }
}

}  // namespace internal

template <template <typename> class CostFunctor, typename... Args>
ceres::CostFunction* CreateCameraCostFunction(
    const CameraModelId camera_model_id, Args&&... args) {
  // NOLINTBEGIN(bugprone-macro-parentheses)
  switch (camera_model_id) {
#define CAMERA_MODEL_CASE(CameraModel)                                       \
  case CameraModel::model_id:                                                \
    return internal::CreateCameraCostFunctionImpl<CostFunctor, CameraModel>( \
        std::forward<Args>(args)...);

    CAMERA_MODEL_SWITCH_CASES

#undef CAMERA_MODEL_CASE
  }
  // NOLINTEND(bugprone-macro-parentheses)
}

// Same as CreateCameraCostFunction, but whitens the result. The weight is a
// separate parameter so that the inner cost function is still built from the
// unwrapped functor, which keeps the analytical jacobian for camera models
// that provide one.
template <template <typename> class CostFunctor,
          typename Covariance,
          typename... Args>
ceres::CostFunction* CreateCovarianceWeightedCameraCostFunction(
    const CameraModelId camera_model_id,
    const Covariance& covariance,
    Args&&... args) {
  // NOLINTBEGIN(bugprone-macro-parentheses)
  switch (camera_model_id) {
#define CAMERA_MODEL_CASE(CameraModel)                                       \
  case CameraModel::model_id:                                                \
    return CreateCovarianceWeightedCostFunction<CostFunctor<CameraModel>>(   \
        covariance,                                                          \
        CreateCameraCostFunction<CostFunctor>(camera_model_id,               \
                                              std::forward<Args>(args)...)); \
    break;

    CAMERA_MODEL_SWITCH_CASES

#undef CAMERA_MODEL_CASE
  }
  // NOLINTEND(bugprone-macro-parentheses)
}

template <template <typename> class CostFunctor,
          typename Stddev,
          typename... Args>
ceres::CostFunction* CreateScaleWeightedCameraCostFunction(
    const CameraModelId camera_model_id, const Stddev& stddev, Args&&... args) {
  // NOLINTBEGIN(bugprone-macro-parentheses)
  switch (camera_model_id) {
#define CAMERA_MODEL_CASE(CameraModel)                                       \
  case CameraModel::model_id:                                                \
    return CreateScaleWeightedCostFunction<CostFunctor<CameraModel>>(        \
        stddev,                                                              \
        CreateCameraCostFunction<CostFunctor>(camera_model_id,               \
                                              std::forward<Args>(args)...)); \
    break;

    CAMERA_MODEL_SWITCH_CASES

#undef CAMERA_MODEL_CASE
  }
  // NOLINTEND(bugprone-macro-parentheses)
}

}  // namespace colmap
