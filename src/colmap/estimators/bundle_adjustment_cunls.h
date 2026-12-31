// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/estimators/bundle_adjustment.h"

namespace colmap {

struct CuNLSBundleAdjustmentOptions {
  int gpu_index = 0;
  int max_num_iterations = 50;
};

#ifdef COLMAP_CUNLS_ENABLED
// Standalone BA on a complete set of registered single-camera frames with
// SIMPLE_RADIAL intrinsics. Uses the squared reprojection loss.
std::unique_ptr<BundleAdjuster> CreateDefaultCuNLSBundleAdjuster(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction);
#endif

}  // namespace colmap
