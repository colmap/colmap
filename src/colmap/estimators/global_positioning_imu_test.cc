// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/global_positioning_imu.h"

#include "colmap/estimators/imu_test_utils.h"
#include "colmap/math/math.h"
#include "colmap/math/random.h"
#include "colmap/scene/pose_graph.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include <gtest/gtest.h>

namespace colmap {
namespace {

using imu_testing::ComputeScaleStats;
using imu_testing::CreateSyntheticImuScene;
using imu_testing::ImuTrajectory;
using imu_testing::RotationsOnly;
using imu_testing::ScaleStats;
using imu_testing::SyntheticImuScene;
using imu_testing::SyntheticImuSceneOptions;

GlobalPositionerOptions TestPositionerOptions() {
  GlobalPositionerOptions options;
  options.use_gpu = false;
  options.random_seed = 42;
  options.refine_sensor_from_rig = false;
  options.solver_options.max_num_iterations = 200;
  return options;
}

SyntheticImuSceneOptions DriftingSceneOptions() {
  // Short tracks and noisy directions: vision-only global positioning drifts
  // in scale by several percent along the corridor.
  SyntheticImuSceneOptions options;
  options.pixel_noise = 2;
  options.max_view_distance = 4;
  options.num_points = 3000;
  return options;
}

// 5 s segments and 10 s baselines.
constexpr int kSegmentLength = 25;
constexpr int kBaselineLength = 50;

double AngleToDownDeg(const Eigen::Vector3d& gravity_direction) {
  return RadToDeg(std::acos(
      std::clamp(gravity_direction.dot(-Eigen::Vector3d::UnitZ()), -1.0, 1.0)));
}

TEST(GlobalPositioningImu, RecoversMetricScaleAndReducesScaleDrift) {
  const SyntheticImuScene scene =
      CreateSyntheticImuScene(DriftingSceneOptions());

  Reconstruction vision_only = RotationsOnly(scene.gt);
  ASSERT_TRUE(
      RunGlobalPositioning(TestPositionerOptions(), PoseGraph(), vision_only));
  EXPECT_FALSE(vision_only.HasMetricScale());
  const ScaleStats vision_stats =
      ComputeScaleStats(vision_only, scene.gt, kSegmentLength, kBaselineLength);

  Reconstruction with_imu = RotationsOnly(scene.gt);
  std::unordered_map<frame_t, ImuState> imu_states;
  GlobalPositioningImuSummary summary;
  ASSERT_TRUE(RunGlobalPositioningWithImu(TestPositionerOptions(),
                                          GlobalPositioningImuOptions(),
                                          PoseGraph(),
                                          {scene.rig_imu_edges},
                                          with_imu,
                                          &imu_states,
                                          &summary));
  EXPECT_EQ(summary.num_edges, scene.rig_imu_edges.edges.size());
  EXPECT_EQ(summary.num_used_edges, scene.rig_imu_edges.edges.size());
  EXPECT_EQ(summary.num_imu_frames, scene.frame_ids.size());
  EXPECT_EQ(imu_states.size(), scene.frame_ids.size());
  EXPECT_TRUE(with_imu.HasMetricScale());
  // The nonlinear initialization starts from unit scale and lands close to
  // the final scale (up to the scale drift of the vision-only solution).
  EXPECT_NEAR(summary.init_scale / summary.scale, 1.0, 0.2);
  EXPECT_LT(summary.position_rmse_final, summary.position_rmse_init);
  // The constant, metric rig calibration is kept.
  EXPECT_EQ(with_imu.Rig(1)
                .SensorFromRig(with_imu.Camera(2).SensorId())
                .translation(),
            scene.gt.Rig(1)
                .SensorFromRig(scene.gt.Camera(2).SensorId())
                .translation());

  const ScaleStats imu_stats =
      ComputeScaleStats(with_imu, scene.gt, kSegmentLength, kBaselineLength);
  // Metric scale and gravity along -Z of the ground truth.
  EXPECT_NEAR(imu_stats.global_scale, 1.0, 0.01);
  EXPECT_LT(AngleToDownDeg(summary.gravity_direction), 0.5);
  // With the IMU, the scale drifts by less than 1.5 % over 10 s baselines.
  // How much the vision-only scale drifts depends on the noise of the scene
  // (0.2 to 10 % over random seeds); if it drifts, the IMU removes most of it.
  EXPECT_LT(imu_stats.baseline_scale_rms_error, 0.015);
  EXPECT_LT(imu_stats.baseline_scale_max_error, 0.04);
  EXPECT_LT(imu_stats.segment_scale_spread, 0.05);
  if (vision_stats.baseline_scale_rms_error > 0.02) {
    EXPECT_LT(imu_stats.baseline_scale_rms_error,
              0.5 * vision_stats.baseline_scale_rms_error);
  }

  // Metric velocities.
  const ImuTrajectory trajectory;
  const SyntheticImuSceneOptions scene_options = DriftingSceneOptions();
  std::vector<double> velocity_errors;
  for (size_t i = 0; i < scene.frame_ids.size(); ++i) {
    velocity_errors.push_back(
        (imu_states.at(scene.frame_ids[i]).velocity() -
         trajectory.Velocity(i * scene_options.frame_interval))
            .norm());
  }
  std::nth_element(velocity_errors.begin(),
                   velocity_errors.begin() + velocity_errors.size() / 2,
                   velocity_errors.end());
  EXPECT_LT(velocity_errors[velocity_errors.size() / 2], 0.05);
}

TEST(GlobalPositioningImu, RobustToRotationNoise) {
  const SyntheticImuScene scene =
      CreateSyntheticImuScene(DriftingSceneOptions());
  for (const double rotation_noise_deg : {0.1, 0.3}) {
    SetPRNGSeed(2);
    const Reconstruction noisy_rotations =
        RotationsOnly(scene.gt, rotation_noise_deg);
    Reconstruction vision_only = noisy_rotations;
    ASSERT_TRUE(RunGlobalPositioning(
        TestPositionerOptions(), PoseGraph(), vision_only));
    const ScaleStats vision_stats = ComputeScaleStats(
        vision_only, scene.gt, kSegmentLength, kBaselineLength);
    Reconstruction with_imu = noisy_rotations;
    ASSERT_TRUE(RunGlobalPositioningWithImu(TestPositionerOptions(),
                                            GlobalPositioningImuOptions(),
                                            PoseGraph(),
                                            {scene.rig_imu_edges},
                                            with_imu));
    const ScaleStats imu_stats =
        ComputeScaleStats(with_imu, scene.gt, kSegmentLength, kBaselineLength);
    // Independent per-frame rotation errors act like accelerometer noise of
    // about 9.81 m/s^2 * error, so the accuracy drops with the noise.
    EXPECT_NEAR(imu_stats.global_scale, 1.0, 0.03);
    EXPECT_LT(imu_stats.baseline_scale_rms_error, 0.025);
    if (vision_stats.baseline_scale_rms_error > 0.02) {
      EXPECT_LT(imu_stats.baseline_scale_rms_error,
                0.5 * vision_stats.baseline_scale_rms_error);
    }
  }
}

TEST(GlobalPositioningImu, RobustLoss) {
  SyntheticImuSceneOptions scene_options;
  scene_options.duration = 20;
  scene_options.num_points = 1500;
  const SyntheticImuScene scene = CreateSyntheticImuScene(scene_options);
  GlobalPositioningImuOptions imu_options;
  imu_options.loss_scale = std::sqrt(16.919);
  Reconstruction reconstruction = RotationsOnly(scene.gt);
  GlobalPositioningImuSummary summary;
  ASSERT_TRUE(RunGlobalPositioningWithImu(TestPositionerOptions(),
                                          imu_options,
                                          PoseGraph(),
                                          {scene.rig_imu_edges},
                                          reconstruction,
                                          nullptr,
                                          &summary));
  EXPECT_NEAR(ComputeScaleStats(reconstruction, scene.gt, 25, 25).global_scale,
              1.0,
              0.01);
  EXPECT_LT(AngleToDownDeg(summary.gravity_direction), 1.0);
}

TEST(GlobalPositioningImu, WithoutMetricScale) {
  SyntheticImuSceneOptions scene_options;
  scene_options.duration = 10;
  scene_options.num_points = 1000;
  // The accelerometer bias is not estimated here.
  scene_options.accel_bias = Eigen::Vector3d::Zero();
  const SyntheticImuScene scene = CreateSyntheticImuScene(scene_options);
  GlobalPositioningImuOptions imu_options;
  imu_options.apply_metric_scale = false;
  imu_options.inertial_only_refinement = false;
  imu_options.estimate_accel_bias = false;
  Reconstruction reconstruction = RotationsOnly(scene.gt);
  std::unordered_map<frame_t, ImuState> imu_states;
  GlobalPositioningImuSummary summary;
  ASSERT_TRUE(RunGlobalPositioningWithImu(TestPositionerOptions(),
                                          imu_options,
                                          PoseGraph(),
                                          {scene.rig_imu_edges},
                                          reconstruction,
                                          &imu_states,
                                          &summary));
  EXPECT_FALSE(reconstruction.HasMetricScale());
  // The scale maps the output to metric units.
  EXPECT_NEAR(ComputeScaleStats(reconstruction, scene.gt, 25, 25).global_scale /
                  summary.scale,
              1.0,
              0.02);
  for (const auto& [_, imu_state] : imu_states) {
    EXPECT_EQ(imu_state.bias_accel(), Eigen::Vector3d::Zero());
  }
}

TEST(GlobalPositioningImu, PropagatesUnobservedFrames) {
  SyntheticImuSceneOptions scene_options;
  scene_options.duration = 20;
  scene_options.num_points = 2500;
  const SyntheticImuScene scene = CreateSyntheticImuScene(scene_options);
  Reconstruction reconstruction = RotationsOnly(scene.gt);
  // The first frame (backward), two consecutive ones and a single one.
  const std::vector<size_t> unobserved = {0, 18, 19, 60};
  for (const size_t i : unobserved) {
    for (const data_t& data_id :
         reconstruction.Frame(scene.frame_ids[i]).ImageIds()) {
      const point2D_t num_points2D =
          reconstruction.Image(data_id.id).NumPoints2D();
      for (point2D_t idx = 0; idx < num_points2D; ++idx) {
        if (reconstruction.Image(data_id.id).Point2D(idx).HasPoint3D()) {
          reconstruction.DeleteObservation(data_id.id, idx);
        }
      }
    }
  }

  std::unordered_map<frame_t, ImuState> imu_states;
  GlobalPositioningImuSummary summary;
  ASSERT_TRUE(RunGlobalPositioningWithImu(TestPositionerOptions(),
                                          GlobalPositioningImuOptions(),
                                          PoseGraph(),
                                          {scene.rig_imu_edges},
                                          reconstruction,
                                          &imu_states,
                                          &summary));
  EXPECT_EQ(summary.num_propagated_frames, unobserved.size());
  EXPECT_EQ(summary.num_imu_frames, scene.frame_ids.size());
  EXPECT_EQ(imu_states.size(), scene.frame_ids.size());

  const auto center = [&](const Reconstruction& rec, size_t i) {
    return rec.Frame(scene.frame_ids[i]).RigFromWorld().TgtOriginInSrc();
  };
  const ImuTrajectory trajectory;
  for (const size_t i : unobserved) {
    // Relative to an observed neighbor, in the metric world frame whose
    // rotation is the one of the ground truth.
    const size_t j = i == 0 ? 1 : (i == 19 ? 20 : i - 1);
    const Eigen::Vector3d offset =
        center(reconstruction, i) - center(reconstruction, j);
    const Eigen::Vector3d gt_offset = center(scene.gt, i) - center(scene.gt, j);
    EXPECT_LT((offset - gt_offset).norm(), 0.02);
    EXPECT_LT((imu_states.at(scene.frame_ids[i]).velocity() -
               trajectory.Velocity(i * scene_options.frame_interval))
                  .norm(),
              0.1);
  }
}

TEST(GlobalPositioningImu, FailsWithTooFewEdges) {
  SyntheticImuSceneOptions scene_options;
  scene_options.duration = 4;
  scene_options.num_points = 500;
  const SyntheticImuScene scene = CreateSyntheticImuScene(scene_options);
  GlobalPositioningImuOptions imu_options;
  imu_options.min_num_edges = scene.rig_imu_edges.edges.size() + 1;
  Reconstruction reconstruction = RotationsOnly(scene.gt);
  GlobalPositioningImuSummary summary;
  EXPECT_FALSE(RunGlobalPositioningWithImu(TestPositionerOptions(),
                                           imu_options,
                                           PoseGraph(),
                                           {scene.rig_imu_edges},
                                           reconstruction,
                                           nullptr,
                                           &summary));
  EXPECT_EQ(summary.num_used_edges, scene.rig_imu_edges.edges.size());
  EXPECT_FALSE(reconstruction.HasMetricScale());
  EXPECT_FALSE(RunGlobalPositioningWithImu(TestPositionerOptions(),
                                           GlobalPositioningImuOptions(),
                                           PoseGraph(),
                                           {},
                                           reconstruction));
}

}  // namespace
}  // namespace colmap
