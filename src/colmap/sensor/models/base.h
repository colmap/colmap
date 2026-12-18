// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Shared machinery for the camera models: model id enum,
// declaration/registration macros, depth guard, and CRTP base classes.
// Per-model structs live in the other sensor/models/ headers.

#include "colmap/util/eigen_alignment.h"
#include "colmap/util/enum_utils.h"
#include "colmap/util/types.h"

#include <array>
#include <cfloat>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/LU>
#include <ceres/jet.h>

namespace colmap {

// Type trait to detect ceres::Jet types.
template <typename T>
struct IsJet : std::false_type {};

template <typename T, int N>
struct IsJet<ceres::Jet<T, N>> : std::true_type {};

// Helper to extract scalar value from Jet or scalar types.
template <typename T>
inline double GetScalarValue(const T& x) {
  return static_cast<double>(x);
}

template <typename T, int N>
inline double GetScalarValue(const ceres::Jet<T, N>& x) {
  return static_cast<double>(x.a);
}

// Per-parameter lower and upper bounds for a camera model.
struct CameraParamBounds {
  std::vector<double> lower;
  std::vector<double> upper;
};

MAKE_ENUM_CLASS_OVERLOAD_STREAM(CameraModelId,
                                -1,
                                kInvalid,                 // = -1
                                kSimplePinhole,           // = 0
                                kPinhole,                 // = 1
                                kSimpleRadial,            // = 2
                                kRadial,                  // = 3
                                kOpenCV,                  // = 4
                                kOpenCVFisheye,           // = 5
                                kFullOpenCV,              // = 6
                                kFOV,                     // = 7
                                kSimpleRadialFisheye,     // = 8
                                kRadialFisheye,           // = 9
                                kThinPrismFisheye,        // = 10
                                kRadTanThinPrismFisheye,  // = 11
                                kSimpleDivision,          // = 12
                                kDivision,                // = 13
                                kSimpleFisheye,           // = 14
                                kFisheye,                 // = 15
                                kEUCM,                    // = 16
                                kEquirectangular,         // = 17
                                kSkewedPinhole            // = 18
);

// Builds a consecutive parameter index array {Offset, ..., Offset + N - 1}.
// Camera model parameters are stored consecutively by group (focal length,
// principal point, extra), so the group index arrays are derived from the
// group sizes passed to the model definition macros below.
namespace internal {
template <size_t N, size_t Offset>
constexpr std::array<size_t, N> IotaArray() {
  std::array<size_t, N> idxs{};
  for (size_t i = 0; i < N; ++i) {
    idxs[i] = Offset + i;
  }
  return idxs;
}
}  // namespace internal

// Definitions shared by all camera models (perspective and spherical alike).
#ifndef CAMERA_MODEL_SHARED_DEFINITIONS
#define CAMERA_MODEL_SHARED_DEFINITIONS(model_id_val,                  \
                                        model_name_val,                \
                                        params_info_val,               \
                                        num_params_val,                \
                                        has_img_from_cam_with_jac_val) \
  static constexpr size_t num_params = num_params_val;                 \
  static constexpr bool has_img_from_cam_with_jac =                    \
      has_img_from_cam_with_jac_val;                                   \
  static constexpr CameraModelId model_id = model_id_val;              \
  static inline const std::string model_name = model_name_val;         \
  static inline const std::string params_info = params_info_val;       \
  template <bool Enable = has_img_from_cam_with_jac,                   \
            typename std::enable_if<Enable, int>::type = 0>            \
  static inline bool ImgFromCamWithJac(const double* params,           \
                                       const double& u,                \
                                       const double& v,                \
                                       const double& w,                \
                                       double* x,                      \
                                       double* y,                      \
                                       double* J_params,               \
                                       double* J_uvw,                  \
                                       bool check_cheirality = true);
#endif

// Parameter groups specific to perspective camera models: focal length,
// principal point, and extra (distortion) parameters.
#ifndef PERSPECTIVE_CAMERA_MODEL_PARAM_DEFINITIONS
#define PERSPECTIVE_CAMERA_MODEL_PARAM_DEFINITIONS(                           \
    num_focal_params_val, num_pp_params_val, num_extra_params_val)            \
  static constexpr size_t num_focal_params = num_focal_params_val;            \
  static constexpr size_t num_pp_params = num_pp_params_val;                  \
  static constexpr size_t num_extra_params = num_extra_params_val;            \
  static constexpr std::array<size_t, (num_focal_params_val)>                 \
      focal_length_idxs = internal::IotaArray<(num_focal_params_val), 0>();   \
  static constexpr std::array<size_t, (num_pp_params_val)>                    \
      principal_point_idxs =                                                  \
          internal::IotaArray<(num_pp_params_val), (num_focal_params_val)>(); \
  static constexpr std::array<size_t, (num_extra_params_val)>                 \
      extra_params_idxs =                                                     \
          internal::IotaArray<(num_extra_params_val),                         \
                              (num_focal_params_val) + (num_pp_params_val)>();
#endif

// Parameter group specific to spherical (omnidirectional) camera models: the
// metadata parameters (e.g., image dimensions).
#ifndef SPHERICAL_CAMERA_MODEL_PARAM_DEFINITIONS
#define SPHERICAL_CAMERA_MODEL_PARAM_DEFINITIONS(num_metadata_params_val) \
  static constexpr size_t num_metadata_params = num_metadata_params_val;  \
  static constexpr std::array<size_t, (num_metadata_params_val)>          \
      metadata_idxs = internal::IotaArray<(num_metadata_params_val), 0>();
#endif

// Convenience composition macros used in the model class declarations.
#ifndef PERSPECTIVE_CAMERA_MODEL_DEFINITIONS
#define PERSPECTIVE_CAMERA_MODEL_DEFINITIONS(model_id_val,                   \
                                             model_name_val,                 \
                                             params_info_val,                \
                                             num_focal_params_val,           \
                                             num_pp_params_val,              \
                                             num_extra_params_val,           \
                                             has_img_from_cam_with_jac_val)  \
  CAMERA_MODEL_SHARED_DEFINITIONS(                                           \
      model_id_val,                                                          \
      model_name_val,                                                        \
      params_info_val,                                                       \
      (num_focal_params_val) + (num_pp_params_val) + (num_extra_params_val), \
      has_img_from_cam_with_jac_val)                                         \
  PERSPECTIVE_CAMERA_MODEL_PARAM_DEFINITIONS(                                \
      num_focal_params_val, num_pp_params_val, num_extra_params_val)
#endif

#ifndef SPHERICAL_CAMERA_MODEL_DEFINITIONS
#define SPHERICAL_CAMERA_MODEL_DEFINITIONS(model_id_val,                  \
                                           model_name_val,                \
                                           params_info_val,               \
                                           num_metadata_params_val,       \
                                           has_img_from_cam_with_jac_val) \
  CAMERA_MODEL_SHARED_DEFINITIONS(model_id_val,                           \
                                  model_name_val,                         \
                                  params_info_val,                        \
                                  num_metadata_params_val,                \
                                  has_img_from_cam_with_jac_val)          \
  SPHERICAL_CAMERA_MODEL_PARAM_DEFINITIONS(num_metadata_params_val)
#endif

#ifndef PERSPECTIVE_CAMERA_MODEL_CASES
#define PERSPECTIVE_CAMERA_MODEL_CASES              \
  CAMERA_MODEL_CASE(SimplePinholeCameraModel)       \
  CAMERA_MODEL_CASE(PinholeCameraModel)             \
  CAMERA_MODEL_CASE(SimpleRadialCameraModel)        \
  CAMERA_MODEL_CASE(SimpleRadialFisheyeCameraModel) \
  CAMERA_MODEL_CASE(RadialCameraModel)              \
  CAMERA_MODEL_CASE(RadialFisheyeCameraModel)       \
  CAMERA_MODEL_CASE(OpenCVCameraModel)              \
  CAMERA_MODEL_CASE(OpenCVFisheyeCameraModel)       \
  CAMERA_MODEL_CASE(FullOpenCVCameraModel)          \
  CAMERA_MODEL_CASE(FOVCameraModel)                 \
  CAMERA_MODEL_CASE(ThinPrismFisheyeCameraModel)    \
  CAMERA_MODEL_CASE(RadTanThinPrismFisheyeModel)    \
  CAMERA_MODEL_CASE(SimpleDivisionCameraModel)      \
  CAMERA_MODEL_CASE(DivisionCameraModel)            \
  CAMERA_MODEL_CASE(SimpleFisheyeCameraModel)       \
  CAMERA_MODEL_CASE(FisheyeCameraModel)             \
  CAMERA_MODEL_CASE(EUCMCameraModel)                \
  CAMERA_MODEL_CASE(SkewedPinholeCameraModel)
#endif

#ifndef SPHERICAL_CAMERA_MODEL_CASES
#define SPHERICAL_CAMERA_MODEL_CASES \
  CAMERA_MODEL_CASE(EquirectangularCameraModel)
#endif

#ifndef CAMERA_MODEL_CASES
#define CAMERA_MODEL_CASES       \
  PERSPECTIVE_CAMERA_MODEL_CASES \
  SPHERICAL_CAMERA_MODEL_CASES
#endif

#ifndef CAMERA_MODEL_SWITCH_CASES
#define CAMERA_MODEL_SWITCH_CASES         \
  CAMERA_MODEL_CASES                      \
  default:                                \
    CAMERA_MODEL_DOES_NOT_EXIST_EXCEPTION \
    break;
#endif

#define CAMERA_MODEL_DOES_NOT_EXIST_EXCEPTION \
  throw std::domain_error("Camera model does not exist");

// Fisheye camera model macros
#ifndef PERSPECTIVE_FISHEYE_CAMERA_MODEL_CASES
#define PERSPECTIVE_FISHEYE_CAMERA_MODEL_CASES      \
  CAMERA_MODEL_CASE(SimpleRadialFisheyeCameraModel) \
  CAMERA_MODEL_CASE(RadialFisheyeCameraModel)       \
  CAMERA_MODEL_CASE(OpenCVFisheyeCameraModel)       \
  CAMERA_MODEL_CASE(ThinPrismFisheyeCameraModel)    \
  CAMERA_MODEL_CASE(RadTanThinPrismFisheyeModel)    \
  CAMERA_MODEL_CASE(SimpleFisheyeCameraModel)       \
  CAMERA_MODEL_CASE(FisheyeCameraModel)
#endif

// Depth guard shared by the models' `ImgFromCam`. Rejects points at or behind
// the camera plane if `check_cheirality`, otherwise only points on the plane,
// where the projection diverges.
template <typename T>
inline bool HasProjectableDepth(const T& w, const bool check_cheirality) {
  return check_cheirality ? w >= std::numeric_limits<T>::epsilon()
                          : ceres::abs(w) >= std::numeric_limits<T>::epsilon();
}

// The "Curiously Recurring Template Pattern" (CRTP) is used throughout the
// camera model hierarchy so that shared functionality can be reused across
// models. The hierarchy is:
//
//   BaseCameraModel                            (shared by all camera models)
//     - BasePerspectiveCameraModel             (focal length, image plane)
//         - BasePerspectivePinholeCameraModel  (pinhole projection)
//             - Pinhole models
//         - BasePerspectiveFisheyeCameraModel  (fisheye projection)
//             - Fisheye models
//     - BaseSphericalCameraModel               (spherical/omnidirectional)
//        - EquirectangularCameraModel
//
// Whether a model is perspective, and whether its projection is pinhole or
// fisheye, is derived from its position in this hierarchy (see
// CameraModelIsPerspective, CameraModelIsPerspectivePinhole and
// CameraModelIsPerspectiveFisheye), rather than from a separate flag.
template <typename CameraModel>
struct BaseCameraModel {
 private:
  BaseCameraModel() = default;
  friend CameraModel;
};

// Base model for perspective camera models, i.e. models with a finite pinhole
// image plane and a focal length. Provides the shared focal-length / principal-
// point validity checks, the focal-length-based pixel threshold conversion,
// iterative undistortion, and the default forward-hemisphere ray unprojection.
template <typename CameraModel>
struct BasePerspectiveCameraModel : public BaseCameraModel<CameraModel> {
  template <typename T>
  static inline bool HasBogusParams(const std::vector<T>& params,
                                    const size_t width,
                                    const size_t height,
                                    const T min_focal_length_ratio,
                                    const T max_focal_length_ratio,
                                    const T max_extra_param) {
    return CameraModel::HasBogusPrincipalPoint(params, width, height) ||
           CameraModel::HasBogusFocalLength(params,
                                            width,
                                            height,
                                            min_focal_length_ratio,
                                            max_focal_length_ratio) ||
           CameraModel::HasBogusExtraParams(params, max_extra_param);
  }

  template <typename T>
  static inline bool HasBogusFocalLength(const std::vector<T>& params,
                                         const size_t width,
                                         const size_t height,
                                         const T min_focal_length_ratio,
                                         const T max_focal_length_ratio) {
    const size_t max_size = std::max(width, height);
    if (max_size == 0) {
      return true;
    }
    const T min_focal_length = min_focal_length_ratio * T(max_size);
    const T max_focal_length = max_focal_length_ratio * T(max_size);
    for (const size_t idx : CameraModel::focal_length_idxs) {
      // Negated range check, so that NaN values read as bogus.
      if (!(std::isfinite(GetScalarValue(params[idx])) &&
            params[idx] >= min_focal_length &&
            params[idx] <= max_focal_length)) {
        return true;
      }
    }

    return false;
  }

  template <typename T>
  static inline bool HasBogusPrincipalPoint(const std::vector<T>& params,
                                            const size_t width,
                                            const size_t height) {
    const T cx = params[CameraModel::principal_point_idxs[0]];
    const T cy = params[CameraModel::principal_point_idxs[1]];
    // Negated range check, so that NaN coordinates read as bogus.
    return !(cx >= 0 && cx <= width && cy >= 0 && cy <= height);
  }

  template <typename T>
  static inline bool HasBogusExtraParams(const std::vector<T>& params,
                                         const T max_extra_param) {
    for (const size_t idx : CameraModel::extra_params_idxs) {
      // Negated bound check, so that NaN parameters read as bogus.
      if (!(std::abs(params[idx]) <= max_extra_param)) {
        return true;
      }
    }

    return false;
  }

  // Lower and upper bounds for the parameters, consistent with HasBogusParams:
  // a parameter vector inside these bounds is never bogus. Unconstrained
  // parameters are bounded by +/- infinity. Note that the converse does not
  // hold for every model, i.e. a non-bogus parameter vector may lie outside
  // the bounds when a closed box cannot express a strict inequality or a
  // parameter-coupled constraint.
  static inline CameraParamBounds ParamsBounds(
      const size_t width,
      const size_t height,
      const double min_focal_length_ratio,
      const double max_focal_length_ratio,
      const double max_extra_param) {
    CameraParamBounds bounds;
    bounds.lower.assign(CameraModel::num_params,
                        -std::numeric_limits<double>::infinity());
    bounds.upper.assign(CameraModel::num_params,
                        std::numeric_limits<double>::infinity());

    const double max_size = std::max(width, height);
    if (max_size == 0) {
      // HasBogusFocalLength rejects all zero-sized cameras; mark focal-length
      // bounds infeasible so no parameter vector lies inside the box.
      for (const size_t idx : CameraModel::focal_length_idxs) {
        bounds.lower[idx] = 1.0;
        bounds.upper[idx] = 0.0;
      }
    } else {
      for (const size_t idx : CameraModel::focal_length_idxs) {
        bounds.lower[idx] = min_focal_length_ratio * max_size;
        bounds.upper[idx] = max_focal_length_ratio * max_size;
      }
    }

    bounds.lower[CameraModel::principal_point_idxs[0]] = 0;
    bounds.upper[CameraModel::principal_point_idxs[0]] = width;
    bounds.lower[CameraModel::principal_point_idxs[1]] = 0;
    bounds.upper[CameraModel::principal_point_idxs[1]] = height;

    for (const size_t idx : CameraModel::extra_params_idxs) {
      bounds.lower[idx] = -max_extra_param;
      bounds.upper[idx] = max_extra_param;
    }

    return bounds;
  }

  template <typename T>
  static inline T CamFromImgThreshold(const T* params, const T threshold) {
    T mean_focal_length = 0;
    for (const size_t idx : CameraModel::focal_length_idxs) {
      mean_focal_length += params[idx];
    }
    mean_focal_length /= CameraModel::focal_length_idxs.size();
    return threshold / mean_focal_length;
  }

  // Unproject a pixel to a unit bearing vector in the camera frame.
  //
  // Default implementation: delegates to CameraModel::CamFromImg and
  // normalizes the resulting homogeneous coordinate. Correct for perspective
  // and fisheye-with-FOV<=180° cameras — the returned ray always has rz > 0.
  template <typename T>
  static inline bool CamRayFromImg(
      const T* params, const T& x, const T& y, T* rx, T* ry, T* rz) {
    T u(0);
    T v(0);
    if (!CameraModel::CamFromImg(params, x, y, &u, &v)) {
      return false;
    }
    const T norm = ceres::sqrt(u * u + v * v + T(1.0));
    *rx = u / norm;
    *ry = v / norm;
    *rz = T(1.0) / norm;
    return true;
  }

  // Rescale the parameters in-place for a new image resolution, given the
  // per-axis scale factors. A single shared focal length scales by the mean
  // factor; separate fx/fy scale independently. The principal point follows
  // the image dimensions. Extra (distortion) parameters are resolution
  // independent and left untouched.
  static inline void Rescale(double scale_x,
                             double scale_y,
                             std::vector<double>* params) {
    if constexpr (CameraModel::num_focal_params == 1) {
      (*params)[CameraModel::focal_length_idxs[0]] *= 0.5 * (scale_x + scale_y);
    } else {
      (*params)[CameraModel::focal_length_idxs[0]] *= scale_x;
      (*params)[CameraModel::focal_length_idxs[1]] *= scale_y;
    }
    (*params)[CameraModel::principal_point_idxs[0]] *= scale_x;
    (*params)[CameraModel::principal_point_idxs[1]] *= scale_y;
  }

  // Compose the calibration matrix from the focal length and principal point
  // parameters, excluding distortion parameters. A single shared focal length
  // is used for both axes. Models with a skew parameter override this to fill
  // K(0, 1).
  static inline Eigen::Matrix3d CalibrationMatrix(
      const std::vector<double>& params) {
    Eigen::Matrix3d K = Eigen::Matrix3d::Identity();
    K(0, 0) = params[CameraModel::focal_length_idxs[0]];
    if constexpr (CameraModel::num_focal_params == 1) {
      K(1, 1) = K(0, 0);
    } else {
      K(1, 1) = params[CameraModel::focal_length_idxs[1]];
    }
    K(0, 2) = params[CameraModel::principal_point_idxs[0]];
    K(1, 2) = params[CameraModel::principal_point_idxs[1]];
    return K;
  }

 protected:
  // Undistorts coordinates with proper Jacobian propagation for auto-diff.
  // This is the key function that enables CamFromImg to work with Ceres Jets.
  //
  // On input: (u, v) are distorted normalized coordinates (can be Jets)
  // On output: (u, v) are undistorted normalized coordinates (with correct
  //            Jacobians if Jets)
  // extra_params: distortion parameters (can be Jets)
  //
  // For scalar types, this just calls IterativeUndistortionScalar.
  // For Jet types, this uses implicit function theorem to compute Jacobians:
  //   d(u_undist, v_undist) / d(u_dist, v_dist) = J^(-1)
  //   d(u_undist, v_undist) / d(extra_params) = -J^(-1) *
  //   d(Distortion)/d(extra_params)
  template <typename T>
  static inline bool IterativeUndistortion(const T* extra_params, T* u, T* v) {
    constexpr size_t N = CameraModel::num_extra_params;
    static_assert(
        N > 0, "IterativeUndistortion requires extra distortion parameters.");
    double extra_params_scalar[N];
    for (size_t i = 0; i < N; ++i) {
      extra_params_scalar[i] = GetScalarValue(extra_params[i]);
    }
    double u_scalar = GetScalarValue(*u);
    double v_scalar = GetScalarValue(*v);

    Eigen::Matrix2d J;
    if (!IterativeUndistortionScalar(
            extra_params_scalar, &u_scalar, &v_scalar, &J)) {
      return false;
    }

    if constexpr (!IsJet<T>::value) {
      *u = static_cast<T>(u_scalar);
      *v = static_cast<T>(v_scalar);
    } else {
      const Eigen::Matrix2d J_inv = J.inverse();

      Eigen::Matrix<double, 2, N> dD_dparams;
      {
        ceres::Jet<double, N> params_jet[N];
        for (size_t i = 0; i < N; ++i) {
          params_jet[i].a = extra_params_scalar[i];
          params_jet[i].v.setZero();
          params_jet[i].v[i] = 1.0;
        }
        ceres::Jet<double, N> u_jet(u_scalar);
        ceres::Jet<double, N> v_jet(v_scalar);
        ceres::Jet<double, N> du_jet, dv_jet;
        CameraModel::Distortion(params_jet, u_jet, v_jet, &du_jet, &dv_jet);
        for (size_t i = 0; i < N; ++i) {
          dD_dparams(0, i) = du_jet.v[i];
          dD_dparams(1, i) = dv_jet.v[i];
        }
      }

      const Eigen::Matrix<double, 2, N> dUV_dparams = -J_inv * dD_dparams;

      u->a = u_scalar;
      v->a = v_scalar;

      const auto du_in = u->v.eval();
      const auto dv_in = v->v.eval();
      u->v = J_inv(0, 0) * du_in + J_inv(0, 1) * dv_in;
      v->v = J_inv(1, 0) * du_in + J_inv(1, 1) * dv_in;
      for (size_t i = 0; i < N; ++i) {
        u->v += dUV_dparams(0, i) * extra_params[i].v;
        v->v += dUV_dparams(1, i) * extra_params[i].v;
      }
    }

    return true;
  }

 private:
  static inline bool IterativeUndistortionScalar(
      const double* extra_params,
      double* u,
      double* v,
      Eigen::Matrix2d* J_out = nullptr) {
    // Parameters for Newton iteration. 100 iterations should be enough for
    // complex camera models with higher order terms.
    constexpr size_t kNumIterations = 100;
    constexpr double kMinStepSquaredNorm = 1e-10;
    // Trust region: step_x.norm() <= max(x.norm() * kRelStepRadius,
    // kStepRadius)
    constexpr double kRelStepRadius = 0.1;
    constexpr double kStepRadius = 0.1;

    Eigen::Matrix2d J;
    const Eigen::Vector2d x0(*u, *v);
    Eigen::Vector2d x(*u, *v);
    Eigen::Vector2d dx;

    ceres::Jet<double, 2> extra_params_jet[CameraModel::num_extra_params];
    for (size_t i = 0; i < CameraModel::num_extra_params; ++i) {
      extra_params_jet[i] = ceres::Jet<double, 2>(extra_params[i]);
    }
    for (size_t i = 0; i < kNumIterations; ++i) {
      // Get Jacobian
      ceres::Jet<double, 2> x_jet[2];
      x_jet[0] = ceres::Jet<double, 2>(x(0), 0);
      x_jet[1] = ceres::Jet<double, 2>(x(1), 1);
      ceres::Jet<double, 2> dx_jet[2];
      CameraModel::Distortion(
          extra_params_jet, x_jet[0], x_jet[1], &dx_jet[0], &dx_jet[1]);
      dx[0] = dx_jet[0].a;
      dx[1] = dx_jet[1].a;
      J(0, 0) = dx_jet[0].v[0] + 1;
      J(0, 1) = dx_jet[0].v[1];
      J(1, 0) = dx_jet[1].v[0];
      J(1, 1) = dx_jet[1].v[1] + 1;

      // Update
      Eigen::Vector2d step_x = J.partialPivLu().solve(x + dx - x0);
      const double radius_sqr =
          std::max(x.squaredNorm() * kRelStepRadius * kRelStepRadius,
                   kStepRadius * kStepRadius);
      const double step_x_norm_sqr = step_x.squaredNorm();
      if (step_x_norm_sqr > radius_sqr) {
        step_x *= std::sqrt(radius_sqr / step_x_norm_sqr);
      }
      x -= step_x;
      if (step_x.squaredNorm() < kMinStepSquaredNorm) {
        *u = x(0);
        *v = x(1);
        if (J_out) *J_out = J;
        return true;
      }
    }

    *u = x(0);
    *v = x(1);
    if (J_out) *J_out = J;

    return false;
  }

  BasePerspectiveCameraModel() = default;
  friend CameraModel;
};

template <typename CameraModel>
struct BaseSphericalCameraModel : public BaseCameraModel<CameraModel> {
  // Spherical models have no plausibility bounds on their metadata parameters
  // (see HasBogusParams), so all parameters are unbounded.
  static inline CameraParamBounds ParamsBounds(
      const size_t /*width*/,
      const size_t /*height*/,
      const double /*min_focal_length_ratio*/,
      const double /*max_focal_length_ratio*/,
      const double /*max_extra_param*/) {
    CameraParamBounds bounds;
    bounds.lower.assign(CameraModel::num_params,
                        -std::numeric_limits<double>::infinity());
    bounds.upper.assign(CameraModel::num_params,
                        std::numeric_limits<double>::infinity());
    return bounds;
  }

  // Rescale the parameters in-place for a new image resolution. Only the image
  // dimensions (w, h), carried by the metadata group, track the rescaled image;
  // any extra parameters are resolution independent and left untouched.
  static inline void Rescale(double scale_x,
                             double scale_y,
                             std::vector<double>* params) {
    (*params)[CameraModel::metadata_idxs[0]] *= scale_x;
    (*params)[CameraModel::metadata_idxs[1]] *= scale_y;
  }

 private:
  BaseSphericalCameraModel() = default;
  friend CameraModel;
};

// Base model for perspective pinhole camera models, i.e. models that project
// onto the normalized plane as x = X / Z and then apply a deformation of that
// plane. Their calibration therefore acts projectively on the rays, so a
// calibration matrix K describes the projection exactly in the zero-distortion
// limit and remains the exact linearization at the optical axis otherwise.
template <typename CameraModel>
struct BasePerspectivePinholeCameraModel
    : public BasePerspectiveCameraModel<CameraModel> {
 private:
  BasePerspectivePinholeCameraModel() = default;
  friend CameraModel;
};

// Base model for perspective fisheye camera models.
template <typename CameraModel>
struct BasePerspectiveFisheyeCameraModel
    : public BasePerspectiveCameraModel<CameraModel> {
  template <typename T>
  static inline void FisheyeFromNormal(const T& u, const T& v, T* uu, T* vv) {
    *uu = u;
    *vv = v;
    const T r = ceres::sqrt(u * u + v * v);
    if (r > T(std::numeric_limits<double>::epsilon())) {
      const T theta = ceres::atan(r);
      *uu *= theta / r;
      *vv *= theta / r;
    }
  }

  template <typename T>
  static inline bool NormalFromFisheye(const T uu, const T vv, T* u, T* v) {
    const T theta = ceres::sqrt(uu * uu + vv * vv);
    // Perspective models only unproject rays in the forward hemisphere.
    // Reject the horizon, back-facing rays, and non-finite angles.
    if (!(theta < T(EIGEN_PI / 2.0))) {
      return false;
    }
    *u = uu;
    *v = vv;
    if (theta > T(std::numeric_limits<double>::epsilon())) {
      const T scale = ceres::sin(theta) / (theta * ceres::cos(theta));
      *u *= scale;
      *v *= scale;
    }
    return true;
  }

 private:
  BasePerspectiveFisheyeCameraModel() = default;
  friend CameraModel;
};

}  // namespace colmap
