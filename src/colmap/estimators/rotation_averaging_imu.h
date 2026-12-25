// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/inertial/imu_edges.h"
#include "colmap/scene/imu.h"
#include "colmap/scene/reconstruction.h"
#include "colmap/util/types.h"

#include <cstddef>
#include <unordered_map>
#include <vector>

namespace ceres {
class Problem;
}  // namespace ceres

namespace colmap {

// Adds an inertial rotation residual (InertialRigRotationCostFunctor) for every
// IMU edge between two frames whose rotation blocks,
// frame.RigFromWorld().rotation().coeffs().data(), are in the problem of the
// Ceres rotation averager (see RotationEstimatorOptions::add_ceres_residuals).
//
// A gyro bias per state frame is estimated jointly with the rotations. The
// states are taken from `imu_states` or created there at the linearization
// bias of the frame's first edge. The edges and the states must outlive the
// problem. The other state components are held constant.
//
// The whitened residuals are put on the scale of the unwhitened
// relative-rotation residuals (radians), which are taken to have a standard
// deviation of 1 degree, and multiplied by sqrt(weight). Returns the number of
// added residuals.
size_t AddImuRotationAveragingResiduals(
    const std::vector<RigImuEdges>& rig_imu_edges,
    double weight,
    Reconstruction& reconstruction,
    std::unordered_map<frame_t, ImuState>& imu_states,
    ceres::Problem& problem);

}  // namespace colmap
