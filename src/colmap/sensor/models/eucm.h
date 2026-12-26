// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/sensor/models/base.h"

namespace colmap {

// EUCM camera model
//
// This camera model is described in
//
//      "An Enhanced Unified Camera Model",
//      Bogdan Khomutenko, Gaetan Garcia, Philippe Martinet,  2018
//
//   Parameter list is expected in the following order:
//
//      fx, fy, cx, cy, alpha, beta
//
struct EUCMCameraModel
    : public BasePerspectivePinholeCameraModel<EUCMCameraModel> {
  PERSPECTIVE_CAMERA_MODEL_DEFINITIONS(CameraModelId::kEUCM,
                                       "EUCM",
                                       "fx, fy, cx, cy, alpha, beta",
                                       2,
                                       2,
                                       2,
                                       true)

  template <typename T>
  static inline bool HasBogusExtraParams(const std::vector<T>& params,
                                         const T max_extra_param) {
    const T alpha = params[4];
    const T beta = params[5];
    // Alpha must lie in [0, 1] and beta > 0; deviations from the pinhole
    // neutral point (alpha = 0, beta = 1) are bounded by max_extra_param.
    // Compare against (1 - max_extra_param, 1 + max_extra_param) directly to
    // match ParamsBounds without IEEE-754 subtraction rounding mismatch.
    // Negated range check so that NaN values read as bogus.
    return !(alpha >= T(0) && alpha <= T(1) && alpha <= max_extra_param &&
             beta > T(0) && beta >= T(1) - max_extra_param &&
             beta <= T(1) + max_extra_param);
  }

  static inline CameraParamBounds ParamsBounds(
      const size_t width,
      const size_t height,
      const double min_focal_length_ratio,
      const double max_focal_length_ratio,
      const double max_extra_param) {
    CameraParamBounds bounds =
        BasePerspectiveCameraModel<EUCMCameraModel>::ParamsBounds(
            width,
            height,
            min_focal_length_ratio,
            max_focal_length_ratio,
            max_extra_param);
    // Alpha is restricted to [0, min(1, max_extra_param)] and beta to
    // (0, 1 + max_extra_param] intersected with |beta - 1| <= max_extra_param.
    // A box constraint cannot express the strict beta > 0, so beta is bounded
    // from below by a small positive floor.
    constexpr double kMinBeta = 1e-6;
    bounds.lower[4] = 0.0;
    bounds.upper[4] = std::min(1.0, max_extra_param);
    bounds.lower[5] = std::max(kMinBeta, 1.0 - max_extra_param);
    bounds.upper[5] = 1.0 + max_extra_param;
    return bounds;
  }

  static inline std::vector<double> InitializeParams(const double focal_length,
                                                     const size_t width,
                                                     const size_t height) {
    return {focal_length, focal_length, width / 2.0, height / 2.0, 0.0, 1.0};
  }

  template <typename T>
  static inline bool ImgFromCam(const T* params,
                                const T& u,
                                const T& v,
                                const T& w,
                                T* x,
                                T* y,
                                const bool check_cheirality = true) {
    if (!HasProjectableDepth(w, check_cheirality)) {
      return false;
    }

    const T f1 = params[0];
    const T f2 = params[1];
    const T c1 = params[2];
    const T c2 = params[3];

    const T alpha = params[4];
    const T beta = params[5];

    const T rho2 = beta * (u * u + v * v) + w * w;
    if (rho2 < T(0)) {
      return false;
    }
    const T rho = ceres::sqrt(rho2);
    const T den = alpha * rho + (1.0 - alpha) * w;
    if (!HasProjectableDepth(den, check_cheirality)) {
      return false;
    }
    *x = u / den;
    *y = v / den;

    // Transform to image coordinates
    *x = f1 * *x + c1;
    *y = f2 * *y + c2;

    return true;
  }

  template <typename T>
  static inline bool CamFromImg(
      const T* params, const T& x, const T& y, T* u, T* v) {
    const T f1 = params[0];
    const T f2 = params[1];
    const T c1 = params[2];
    const T c2 = params[3];

    const T alpha = params[4];
    const T beta = params[5];

    // Lift points to normalized plane
    *u = (x - c1) / f1;
    *v = (y - c2) / f2;

    const T r2 = *u * *u + *v * *v;
    const T gamma = T(1.0) - alpha;
    const T radicand = T(1.0) - (alpha - gamma) * beta * r2;
    if (radicand < T(0.0)) {
      return false;
    }
    const T helper_den = alpha * ceres::sqrt(radicand) + gamma;
    if (helper_den < T(std::numeric_limits<double>::epsilon())) {
      return false;
    }
    const T helper = (T(1.0) - alpha * alpha * beta * r2) / helper_den;
    if (helper < T(std::numeric_limits<double>::epsilon())) {
      return false;
    }

    *u /= helper;
    *v /= helper;

    return true;
  }
};

}  // namespace colmap
