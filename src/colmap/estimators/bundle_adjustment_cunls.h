// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/estimators/bundle_adjustment.h"

#include <string>

namespace colmap {

struct CuNLSBundleAdjustmentOptions {
  // CUDA device index ("-1" selects the best available CUDA device).
  std::string gpu_index = "-1";
  int max_num_iterations = 50;

  bool Check() const;
};

// Standalone BA on a complete set of registered single-camera frames with
// SIMPLE_RADIAL intrinsics. Uses the squared reprojection loss.
std::unique_ptr<BundleAdjuster> CreateDefaultCuNLSBundleAdjuster(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction);

}  // namespace colmap
