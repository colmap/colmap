// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/estimators/global_positioning.h"
#include "colmap/inertial/imu_edges.h"
#include "colmap/scene/imu.h"
#include "colmap/scene/pose_graph.h"
#include "colmap/scene/reconstruction.h"
#include "colmap/util/types.h"

#include <cstddef>
#include <ostream>
#include <unordered_map>
#include <vector>

#include <Eigen/Core>

namespace colmap {

struct GlobalPositioningImuOptions {
  // Multiplies the squared, whitened IMU residuals.
  double imu_weight = 1.0;

  // Assumed standard deviation [rad] of the unwhitened point-to-camera
  // residuals of global positioning, which are roughly angular errors. Without
  // observation whitening (GlobalPositionerOptions::
  // experimental_observation_stddev unset), the whitened IMU residuals are
  // multiplied by it so that both terms are in units of their standard
  // deviations. Ignored with whitened observations.
  double direction_stddev = 0.005;

  // Cauchy loss scale on the whitened IMU residuals, e.g. std::sqrt(16.919)
  // (chi2 with 9 DoF, 95%). Disabled if <= 0: with a robust loss, wrong loop
  // closures can tear the trajectory apart at a single IMU edge.
  double loss_scale = 0;

  // Whether to estimate an accelerometer bias per state frame. The gyro bias
  // is kept at the linearization bias of the edges.
  bool estimate_accel_bias = true;

  // Standard deviation [m/s^2] of a zero-mean prior on each accelerometer
  // bias. Disabled if <= 0.
  double accel_bias_prior_stddev = 0.1;

  // Maximum condition number of the sqrt-information of the position,
  // velocity and accelerometer bias block of the preintegration covariance.
  double max_condition_number = 1e12;

  // Minimum number of IMU edges between positioned frames. With fewer, global
  // positioning with IMU fails.
  int min_num_edges = 10;

  // The inertial initialization fits the scale and gravity direction over
  // windows of consecutive edges of at least this duration [s]. Between
  // consecutive frames, the displacement can be as small as the noise of the
  // vision-only frame centers, which biases the scale towards zero. Disabled
  // if <= 0.
  double init_window_duration = 3.0;

  // Run an inertial-only refinement of gravity, velocities and biases (scale
  // and frame centers fixed) between the initialization and the joint solve.
  bool inertial_only_refinement = true;

  // Relative function tolerance of the joint solve. The IMU terms are a small
  // part of the total cost, so the default tolerance of global positioning
  // stops before they have propagated. Ignored if larger than the tolerance of
  // GlobalPositionerOptions::solver_options.
  double joint_function_tolerance = 1e-8;

  // Maximum number of iterations of the vision-only and the joint solve. If
  // > 0, it replaces GlobalPositionerOptions::solver_options.
  // max_num_iterations for these solves: the joint solve converges more
  // slowly than vision-only global positioning, and stopping it early can
  // leave the trajectory bent at false loop closures.
  int max_num_iterations = 500;

  // Rescale the reconstruction to metric units after the solve and mark it as
  // metric (Reconstruction::HasMetricScale).
  bool apply_metric_scale = true;
};

struct GlobalPositioningImuSummary {
  // IMU edges in total and between frames positioned by global positioning.
  size_t num_edges = 0;
  size_t num_used_edges = 0;
  // Number of frames with an IMU state.
  size_t num_imu_frames = 0;
  // Of these, frames without observations that were positioned from their
  // neighbors by the IMU after the joint solve.
  size_t num_propagated_frames = 0;
  // Metric scale of the vision-only solution after the inertial
  // initialization and after the joint solve.
  double init_scale = -1;
  double scale = -1;
  // Gravity direction in the world frame of the reconstruction.
  Eigen::Vector3d gravity_direction = Eigen::Vector3d::Zero();
  // RMS of the metric position residuals of the IMU edges [m] after the
  // initialization and after the joint solve. Large values after the solve
  // indicate a trajectory that vision and IMU do not agree on.
  double position_rmse_init = -1;
  double position_rmse_final = -1;
  // Iterations of the vision-only and of the joint solve, and whether the
  // joint solve converged.
  int num_vision_only_iterations = 0;
  int num_joint_iterations = 0;
  bool joint_converged = false;
};

std::ostream& operator<<(std::ostream& stream,
                         const GlobalPositioningImuSummary& summary);

// Global positioning with the preintegrated IMU edges between the frames of
// rigs with an IMU, at the frame rotations of rotation averaging:
//
// 1. Vision-only global positioning.
// 2. Inertial initialization of scale, gravity direction and velocities from
//    the vision-only frame centers at fixed frame poses, started from unit
//    scale (nonlinear, with the residuals of VisualCentricImuPreintegration).
// 3. Optionally, inertial-only refinement with fixed frame centers.
// 4. Joint solve of the point-to-camera and the IMU residuals
//    (InertialGlobalPositioningCostFunctor) over frame centers, points, scale,
//    gravity direction, velocities and accelerometer biases.
// 5. Frames without observations, which are not part of the solves, are
//    positioned from their neighbors by the IMU.
//
// Returns false if the problem cannot be solved, there are fewer than
// min_num_edges usable edges, or the initialization fails. If given,
// `imu_states` receives the velocities (in the units of the output
// reconstruction) and biases of the frames with an IMU state.
bool RunGlobalPositioningWithImu(
    const GlobalPositionerOptions& options,
    const GlobalPositioningImuOptions& imu_options,
    const PoseGraph& pose_graph,
    const std::vector<RigImuEdges>& rig_imu_edges,
    Reconstruction& reconstruction,
    std::unordered_map<frame_t, ImuState>* imu_states = nullptr,
    GlobalPositioningImuSummary* summary = nullptr);

}  // namespace colmap
