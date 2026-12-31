// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/estimators/bundle_adjustment.h"
#include "colmap/estimators/ceres_loss_function.h"

#include <string>

namespace colmap {

struct CuNLSBundleAdjustmentOptions {
  // Loss function types: Trivial (non-robust) and robust loss functions.
  CeresLossFunctionType loss_function_type = CeresLossFunctionType::TRIVIAL;

  // Scaling factor determines residual at which robustification takes place.
  double loss_function_scale = 1.0;

  // Multiplier applied to the loss function output.
  double loss_function_weight = 1.0;

  // CUDA device index ("-1" selects the best available CUDA device).
  std::string gpu_index = "-1";
  int max_num_iterations = 50;

  bool Check() const;
};

// GPU bundle adjustment backed by NVIDIA cuNLS. Supports all COLMAP camera
// models, constant sensor_from_rig extrinsics, camera parameter bounds, and
// all COLMAP robust loss functions.
std::unique_ptr<BundleAdjuster> CreateDefaultCuNLSBundleAdjuster(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction);

}  // namespace colmap
