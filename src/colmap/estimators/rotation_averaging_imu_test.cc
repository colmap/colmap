// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/rotation_averaging_imu.h"

#include "colmap/estimators/cost_functions/manifold.h"
#include "colmap/estimators/imu_test_utils.h"
#include "colmap/geometry/pose.h"
#include "colmap/math/math.h"

#include <ceres/ceres.h>
#include <gtest/gtest.h>

namespace colmap {
namespace {

using imu_testing::CreateSyntheticImuScene;
using imu_testing::SyntheticImuScene;
using imu_testing::SyntheticImuSceneOptions;

SyntheticImuScene CreateTestScene() {
  SyntheticImuSceneOptions options;
  options.duration = 4;
  options.num_points = 100;
  options.gyro_bias = Eigen::Vector3d(0.01, -0.02, 0.015);
  return CreateSyntheticImuScene(options);
}

double* RotationBlock(Reconstruction& reconstruction, frame_t frame_id) {
  return reconstruction.Frame(frame_id)
      .RigFromWorld()
      .rotation()
      .coeffs()
      .data();
}

TEST(AddImuRotationAveragingResiduals, SkipsFramesOutsideProblem) {
  const SyntheticImuScene scene = CreateTestScene();
  Reconstruction reconstruction = scene.gt;
  ceres::Problem problem;
  for (const frame_t frame_id : scene.frame_ids) {
    if (frame_id != scene.frame_ids[5]) {
      problem.AddParameterBlock(RotationBlock(reconstruction, frame_id), 4);
    }
  }
  std::unordered_map<frame_t, ImuState> imu_states;
  const size_t num_edges = scene.rig_imu_edges.edges.size();
  ASSERT_EQ(num_edges, scene.frame_ids.size() - 1);
  EXPECT_EQ(AddImuRotationAveragingResiduals({scene.rig_imu_edges},
                                             /*weight=*/1.0,
                                             reconstruction,
                                             imu_states,
                                             problem),
            num_edges - 2);
  EXPECT_EQ(problem.NumResidualBlocks(), num_edges - 2);
  EXPECT_EQ(imu_states.size(), scene.frame_ids.size() - 1);
  EXPECT_EQ(imu_states.count(scene.frame_ids[5]), 0);
}

TEST(AddImuRotationAveragingResiduals, RecoversRotationAndGyroBias) {
  const SyntheticImuScene scene = CreateTestScene();
  Reconstruction reconstruction = scene.gt;
  // Perturb one frame and fix the others: the gyro bias is observable from
  // the fixed rotations and the perturbed frame is constrained only by IMU.
  const frame_t perturbed_frame_id = scene.frame_ids[7];
  Frame& perturbed_frame = reconstruction.Frame(perturbed_frame_id);
  perturbed_frame.RigFromWorld().rotation() =
      Eigen::Quaterniond(Eigen::AngleAxisd(
          DegToRad(5.0), Eigen::Vector3d(1, 2, 3).normalized())) *
      perturbed_frame.RigFromWorld().rotation();
  ceres::Problem problem;
  for (const frame_t frame_id : scene.frame_ids) {
    double* rotation = RotationBlock(reconstruction, frame_id);
    problem.AddParameterBlock(rotation, 4);
    SetManifold(&problem, rotation, CreateEigenQuaternionManifold());
    if (frame_id != perturbed_frame_id) {
      problem.SetParameterBlockConstant(rotation);
    }
  }
  // The edges and states must outlive the problem.
  const std::vector<RigImuEdges> rig_imu_edges = {scene.rig_imu_edges};
  std::unordered_map<frame_t, ImuState> imu_states;
  ASSERT_GT(AddImuRotationAveragingResiduals(rig_imu_edges,
                                             /*weight=*/1.0,
                                             reconstruction,
                                             imu_states,
                                             problem),
            0);
  for (const auto& [_, imu_state] : imu_states) {
    EXPECT_EQ(imu_state.bias_gyro(), Eigen::Vector3d::Zero());
  }

  ceres::Solver::Options solver_options;
  solver_options.max_num_iterations = 100;
  ceres::Solver::Summary summary;
  ceres::Solve(solver_options, &problem, &summary);
  ASSERT_TRUE(summary.IsSolutionUsable());

  EXPECT_LT(RadToDeg(reconstruction.Frame(perturbed_frame_id)
                         .RigFromWorld()
                         .rotation()
                         .angularDistance(scene.gt.Frame(perturbed_frame_id)
                                              .RigFromWorld()
                                              .rotation())),
            0.1);
  // Velocities and accelerometer biases are held constant.
  for (const auto& [frame_id, imu_state] : imu_states) {
    EXPECT_EQ(imu_state.velocity(), Eigen::Vector3d::Zero());
    EXPECT_EQ(imu_state.bias_accel(), Eigen::Vector3d::Zero());
    if (frame_id != scene.frame_ids.back()) {
      EXPECT_LT(
          (imu_state.bias_gyro() - Eigen::Vector3d(0.01, -0.02, 0.015)).norm(),
          0.005);
    }
  }
}

}  // namespace
}  // namespace colmap
