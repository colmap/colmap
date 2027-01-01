// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/rotation_averaging_imu.h"

#include "colmap/estimators/cost_functions/manifold.h"
#include "colmap/inertial/preintegration_cost.h"
#include "colmap/math/math.h"

#include <cmath>

#include <ceres/ceres.h>

namespace colmap {

size_t AddImuRotationAveragingResiduals(
    const std::vector<RigImuEdges>& rig_imu_edges,
    const double weight,
    Reconstruction& reconstruction,
    std::unordered_map<frame_t, ImuState>& imu_states,
    ceres::Problem& problem) {
  THROW_CHECK_GE(weight, 0);
  const double residual_scale = std::sqrt(weight) * DegToRad(1.0);
  size_t num_residuals = 0;
  for (const RigImuEdges& rig_edges : rig_imu_edges) {
    const Eigen::Quaterniond& imu_from_rig = rig_edges.imu_from_rig.rotation();
    for (const ImuEdge& edge : rig_edges.edges) {
      if (edge.frame_id1 == edge.frame_id2 ||
          !reconstruction.ExistsFrame(edge.frame_id1) ||
          !reconstruction.ExistsFrame(edge.frame_id2)) {
        continue;
      }
      double* rig1_from_world = reconstruction.Frame(edge.frame_id1)
                                    .RigFromWorld()
                                    .rotation()
                                    .coeffs()
                                    .data();
      double* rig2_from_world = reconstruction.Frame(edge.frame_id2)
                                    .RigFromWorld()
                                    .rotation()
                                    .coeffs()
                                    .data();
      if (!problem.HasParameterBlock(rig1_from_world) ||
          !problem.HasParameterBlock(rig2_from_world)) {
        continue;
      }
      double* states[2];
      for (int k = 0; k < 2; ++k) {
        const frame_t frame_id = k == 0 ? edge.frame_id1 : edge.frame_id2;
        auto [it, inserted] = imu_states.try_emplace(frame_id);
        if (inserted) {
          it->second.bias_gyro() = edge.data.biases.head<3>();
          it->second.bias_accel() = edge.data.biases.tail<3>();
        }
        states[k] = it->second.params.data();
        if (!problem.HasParameterBlock(states[k])) {
          problem.AddParameterBlock(states[k], 9);
          SetManifold(&problem, states[k], CreateImuStateGyroOnlyManifold());
        }
      }
      problem.AddResidualBlock(InertialRigRotationCostFunctor::Create(
                                   &edge.data, imu_from_rig, residual_scale),
                               /*loss_function=*/nullptr,
                               rig1_from_world,
                               states[0],
                               rig2_from_world,
                               states[1]);
      ++num_residuals;
    }
  }
  return num_residuals;
}

}  // namespace colmap
