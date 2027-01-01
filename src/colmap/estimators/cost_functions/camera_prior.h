// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/sensor/models.h"
#include "colmap/util/logging.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include <ceres/ceres.h>
#include <ceres/normal_prior.h>

namespace colmap {

struct CameraExtraParamPrior {
  int idx;
  double weight;
  double target;
};

// Computes the active Gaussian (L2) prior entries over the variable extra
// parameters of a perspective camera. Each active coordinate pulls toward the
// camera model's neutral default (not toward a user-provided initial
// calibration). For SkewedPinhole, the skew parameter is normalized by
// |mean_focal_length| (frozen pre-BA so the prior gradient does not couple into
// fx/fy). When bounds are provided, each neutral target is clamped into
// [lower, upper].
inline std::vector<CameraExtraParamPrior> ComputeCameraExtraParamPriors(
    CameraModelId model_id,
    size_t width,
    size_t height,
    double mean_focal_length,
    double extra_params_weight,
    const std::vector<bool>& is_const,
    const CameraParamBounds* bounds) {
  std::vector<CameraExtraParamPrior> active;
  if (!std::isfinite(extra_params_weight) || extra_params_weight <= 0.0 ||
      !CameraModelIsPerspective(model_id)) {
    return active;
  }

  const span<const size_t> extra_idxs = CameraModelExtraParamsIdxs(model_id);
  if (extra_idxs.empty()) {
    return active;
  }

  const size_t num_params = CameraModelNumParams(model_id);
  THROW_CHECK_EQ(is_const.size(), num_params);
  if (bounds != nullptr) {
    THROW_CHECK_EQ(bounds->lower.size(), num_params);
    THROW_CHECK_EQ(bounds->upper.size(), num_params);
  }

  const bool is_skewed_pinhole = model_id == SkewedPinholeCameraModel::model_id;
  const double abs_mean_f = std::abs(mean_focal_length);
  const std::vector<double> default_params =
      CameraModelInitializeParams(model_id, mean_focal_length, width, height);

  active.reserve(extra_idxs.size());
  for (const size_t idx : extra_idxs) {
    if (is_const[idx]) {
      continue;
    }
    double weight = extra_params_weight;
    if (is_skewed_pinhole) {
      if (!std::isfinite(abs_mean_f) || abs_mean_f <= 0.0) {
        continue;
      }
      weight = extra_params_weight / abs_mean_f;
    }
    double target = default_params[idx];
    if (bounds != nullptr) {
      target = std::clamp(target, bounds->lower[idx], bounds->upper[idx]);
    }
    active.push_back(
        CameraExtraParamPrior{static_cast<int>(idx), weight, target});
  }
  return active;
}

// Builds an analytic Gaussian (L2) prior over the variable extra parameters of
// a perspective camera using ceres::NormalPrior(A, b), emitting one residual
// row per active coordinate (no autodiff instantiation and no zero rows for
// unconstrained focal, principal-point, or frozen slots). Returns nullptr if no
// coordinate qualifies.
inline ceres::CostFunction* CreateCameraExtraParamsPriorCostFunction(
    CameraModelId model_id,
    size_t width,
    size_t height,
    double mean_focal_length,
    double extra_params_weight,
    const std::vector<bool>& is_const,
    const CameraParamBounds* bounds) {
  const std::vector<CameraExtraParamPrior> active =
      ComputeCameraExtraParamPriors(model_id,
                                    width,
                                    height,
                                    mean_focal_length,
                                    extra_params_weight,
                                    is_const,
                                    bounds);
  if (active.empty()) {
    return nullptr;
  }

  const size_t num_params = CameraModelNumParams(model_id);
  ceres::Matrix A =
      ceres::Matrix::Zero(static_cast<int>(active.size()), num_params);
  ceres::Vector b = ceres::Vector::Zero(num_params);
  for (size_t row = 0; row < active.size(); ++row) {
    A(static_cast<int>(row), active[row].idx) = active[row].weight;
    b(active[row].idx) = active[row].target;
  }
  return new ceres::NormalPrior(A, b);
}

}  // namespace colmap
