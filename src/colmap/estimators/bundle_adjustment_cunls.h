// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/estimators/bundle_adjustment.h"
#include "colmap/estimators/ceres_loss_function.h"
#include "colmap/math/math.h"

#include <cmath>
#include <string>

namespace colmap {

struct CuNLSBundleAdjustmentOptions {
  // Loss function types: Trivial (non-robust) and robust loss functions.
  CeresLossFunctionType loss_function_type = CeresLossFunctionType::TRIVIAL;

  // Scaling factor determines residual at which robustification takes place.
  double loss_function_scale = 1.0;

  // Multiplier applied to the loss function output.
  double loss_function_weight = 1.0;

  // Loss function applied to camera position priors.
  CeresLossFunctionType prior_position_loss_function_type =
      CeresLossFunctionType::TRIVIAL;

  // Scaling factor for the camera position prior loss function.
  double prior_position_loss_scale = std::sqrt(kChiSquare95ThreeDof);

  // CUDA device index ("-1" selects the best available CUDA device).
  std::string gpu_index = "-1";
  int max_num_iterations = 50;

  bool Check() const;
};

// GPU bundle adjustment backed by NVIDIA cuNLS. Supports all COLMAP camera
// models, variable and constant sensor_from_rig extrinsics, camera parameter
// bounds, camera position priors, and all COLMAP robust loss functions.
std::unique_ptr<BundleAdjuster> CreateDefaultCuNLSBundleAdjuster(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction,
    const BundleAdjustmentPriors& priors = {});

}  // namespace colmap
