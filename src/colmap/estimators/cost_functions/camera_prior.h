// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/sensor/models.h"
#include "colmap/util/logging.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include <ceres/ceres.h>

namespace colmap {

// Analytic L2 (Gaussian) prior on a subset of camera parameters. Emits one
// residual row per active coordinate — no autodiff template instantiation and
// no dummy zero rows for unconstrained focal, principal-point, or frozen slots.
//
// Each active coordinate contributes residual weight * (x[idx] - target) and
// Jacobian entry weight at column idx.
class CameraExtraParamsPriorCostFunction : public ceres::CostFunction {
 public:
  struct Coord {
    int idx;
    double weight;
    double target;
  };

  CameraExtraParamsPriorCostFunction(int num_params, std::vector<Coord> coords)
      : num_params_(num_params), coords_(std::move(coords)) {
    THROW_CHECK_GT(num_params_, 0);
    THROW_CHECK(!coords_.empty());
    for (const Coord& c : coords_) {
      THROW_CHECK_GE(c.idx, 0);
      THROW_CHECK_LT(c.idx, num_params_);
      THROW_CHECK(std::isfinite(c.weight) && c.weight > 0.0);
      THROW_CHECK(std::isfinite(c.target));
    }
    set_num_residuals(static_cast<int>(coords_.size()));
    mutable_parameter_block_sizes()->push_back(num_params_);
  }

  static ceres::CostFunction* Create(int num_params,
                                     std::vector<Coord> coords) {
    return new CameraExtraParamsPriorCostFunction(num_params,
                                                  std::move(coords));
  }

  // Builds a Gaussian prior over the variable extra parameters of a perspective
  // camera, or returns nullptr if no coordinate qualifies.
  //
  // For SkewedPinhole, the skew parameter is normalized by |mean_focal_length|
  // (frozen pre-BA so the prior gradient does not couple into fx/fy). When
  // bounds are provided, each neutral target is clamped into [lower, upper].
  static ceres::CostFunction* Create(CameraModelId model_id,
                                     size_t width,
                                     size_t height,
                                     double mean_focal_length,
                                     double extra_params_weight,
                                     const std::vector<bool>& is_const,
                                     const CameraParamBounds* bounds) {
    if (!std::isfinite(extra_params_weight) || extra_params_weight <= 0.0 ||
        !CameraModelIsPerspective(model_id)) {
      return nullptr;
    }

    const span<const size_t> extra_idxs = CameraModelExtraParamsIdxs(model_id);
    if (extra_idxs.empty()) {
      return nullptr;
    }

    const size_t num_params = CameraModelNumParams(model_id);
    THROW_CHECK_EQ(is_const.size(), num_params);
    if (bounds != nullptr) {
      THROW_CHECK_EQ(bounds->lower.size(), num_params);
      THROW_CHECK_EQ(bounds->upper.size(), num_params);
    }

    const bool is_skewed_pinhole =
        model_id == SkewedPinholeCameraModel::model_id;
    const double abs_mean_f = std::abs(mean_focal_length);
    const std::vector<double> default_params =
        CameraModelInitializeParams(model_id, mean_focal_length, width, height);

    std::vector<Coord> coords;
    coords.reserve(extra_idxs.size());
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
      coords.push_back(Coord{static_cast<int>(idx), weight, target});
    }

    if (coords.empty()) {
      return nullptr;
    }
    return Create(static_cast<int>(num_params), std::move(coords));
  }

  bool Evaluate(double const* const* parameters,
                double* residuals,
                double** jacobians) const override {
    const double* x = parameters[0];
    double* J = (jacobians != nullptr && jacobians[0] != nullptr) ? jacobians[0]
                                                                  : nullptr;
    if (J != nullptr) {
      std::fill(J, J + coords_.size() * num_params_, 0.0);
    }
    for (size_t r = 0; r < coords_.size(); ++r) {
      const Coord& c = coords_[r];
      residuals[r] = c.weight * (x[c.idx] - c.target);
      if (J != nullptr) {
        J[r * num_params_ + c.idx] = c.weight;
      }
    }
    return true;
  }

 private:
  const int num_params_;
  const std::vector<Coord> coords_;
};

}  // namespace colmap
