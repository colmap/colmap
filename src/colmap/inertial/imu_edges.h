// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/geometry/rigid3.h"
#include "colmap/inertial/preintegration.h"
#include "colmap/scene/imu.h"
#include "colmap/util/types.h"

#include <memory>
#include <vector>

#include <Eigen/Core>

namespace colmap {

// Select the frames that carry an IMU state. Of `frame_ids`, keeps the frames
// with a timestamp in `imu_data`, sorted by time, and thins them so that
// consecutive selected frames are at least `state_time_step` seconds apart. A
// frame counts as far enough if it is within 1% of `state_time_step`, so that a
// step of 0.2 s keeps every 6th frame of a 30 Hz camera despite timestamp
// rounding. A step of 0 keeps every frame. Frames with the same timestamp as
// the previously kept frame are always skipped.
std::vector<frame_t> SelectImuStateFrames(const ImuData& imu_data,
                                          const std::vector<frame_t>& frame_ids,
                                          double state_time_step);

// Preintegrated IMU measurement between two frames that carry an IMU state.
struct ImuEdge {
  frame_t frame_id1 = kInvalidFrameId;
  frame_t frame_id2 = kInvalidFrameId;
  // Preintegrated data, consumed by the cost functions by pointer.
  PreintegratedImuData data;
  // The integrator that produced `data`. It keeps the raw measurements, so that
  // `data` can be re-integrated at new bias estimates, e.g. by
  // ImuReintegrationCallback.
  std::shared_ptr<ImuPreintegrator> integrator;
};

// The preintegrated IMU edges between the frames of one rig, with the metric
// pose of the IMU on the rig.
struct RigImuEdges {
  rig_t rig_id = kInvalidRigId;
  Rigid3d imu_from_rig;
  std::vector<ImuEdge> edges;
};

// Preintegrate the IMU between consecutive frames of `state_frame_ids`, which
// must be sorted by time (e.g. the output of SelectImuStateFrames). The window
// of an edge is [t1, t2] on the IMU clock, with t = t_cam + time_offset. Pairs
// whose window is not covered by the measurements, e.g. at the start or end of
// the recording, get no edge.
std::vector<ImuEdge> PreintegrateImuEdges(
    const ImuData& imu_data,
    const std::vector<frame_t>& state_frame_ids,
    const ImuPreintegrationOptions& options,
    const Eigen::Vector6d& linearization_biases = Eigen::Vector6d::Zero());

// Composes the preintegrations of two consecutive intervals (the second starts
// where the first ends) at the same linearization biases into one over both.
// The deltas are exact; the covariance and the bias Jacobians are composed to
// first order, including the effect of the bias error of the first interval on
// the second.
PreintegratedImuData ComposePreintegratedImuData(
    const PreintegratedImuData& first, const PreintegratedImuData& second);

}  // namespace colmap
